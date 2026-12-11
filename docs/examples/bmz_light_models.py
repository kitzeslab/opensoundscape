"""How the bioacoustics model zoo (BMZ) can define models on `opensoundscape.models`

Each class below is a few lines of configuration on top of `FrozenModel`; none
needs PyTorch (a light OpenSoundscape install plus the runtime for the model file format):

  BirdNET        TFLite, using intermediate tensors   pip install opensoundscape ai-edge-litert
  Perch2LiteRT   TFLite with a signature              pip install opensoundscape ai-edge-litert
  Perch2ONNX     ONNX                                 pip install opensoundscape onnxruntime
  PerchV1TF      TensorFlow SavedModel (wraps a fn)   pip install opensoundscape tensorflow

Training a head on the embeddings (`model.fit_head(...)`) is the only operation that needs
PyTorch (`pip install opensoundscape[ml]`); predicting with a trained head, saving and loading
do not.

Run this file to try a model on an audio file:

    python bmz_light_models.py birdnet  MODEL.tflite LABELS.txt  audio.wav
    python bmz_light_models.py perch    perch_v2.tflite labels.csv audio.wav
    python bmz_light_models.py perch_onnx perch_v2_embedding_only.onnx labels.csv audio.wav

Only BirdNET, Perch2LiteRT and Perch2ONNX were run against real model files; PerchV1TF shows the
pattern for TensorFlow models and was not run (TensorFlow is not installed in the test environment).
"""

import shutil
import sys
from pathlib import Path

import numpy as np

from opensoundscape import ONNXModel
from opensoundscape.preprocess.pipeline import audio_preprocessor
from opensoundscape.models import (
    FrozenModel,
    Backbone,
    CallableBackbone,
    LiteRTModel,
    register_backbone,
)


def _download(repo_id, filename):
    """download (and cache) a file from the Hugging Face Hub; huggingface_hub is a small
    pure-python package, or use urllib to fetch the same URL"""
    import huggingface_hub

    return huggingface_hub.hf_hub_download(repo_id=repo_id, filename=filename)


# ---------------------------------------------------------------------------------------------
# 1. TFLite, custom access to the interpreter: BirdNET
#    BirdNET's embedding is an intermediate tensor (the layer before the classifier), which is not
#    a signature output, so we write a small Backbone using the interpreter's tensor API.
# ---------------------------------------------------------------------------------------------
@register_backbone  # lets model.save() store the .tflite file in the package and load() recreate it
class BirdNETBackbone(Backbone):
    """BirdNET TFLite model: outputs "embedding" (1024) and "logits" (6522 classes)"""

    kind = "bmz.birdnet_tflite"
    output_names = ["embedding", "logits"]

    def __init__(self, tflite_model, num_threads=1):
        from ai_edge_litert import interpreter as tflite

        # intermediate tensors are only reliable without the default (XNNPACK) delegate
        kwargs = dict(
            num_threads=num_threads,
            experimental_op_resolver_type=tflite.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        )
        self.num_threads = num_threads
        self._bytes, self._path = None, None
        if isinstance(tflite_model, (bytes, bytearray)):
            self._bytes = bytes(tflite_model)
            self.interpreter = tflite.Interpreter(model_content=self._bytes, **kwargs)
        else:
            self._path = str(tflite_model)
            self.interpreter = tflite.Interpreter(model_path=self._path, **kwargs)
        self.interpreter.allocate_tensors()
        self._input_index = self.interpreter.get_input_details()[0]["index"]
        self._logits_index = self.interpreter.get_output_details()[0]["index"]
        self._embedding_index = self._logits_index - 1  # layer before the classifier

    def forward(self, waveforms):
        it = self.interpreter
        it.resize_tensor_input(self._input_index, list(waveforms.shape))
        it.allocate_tensors()
        it.set_tensor(self._input_index, waveforms.astype(np.float32))
        it.invoke()
        return {  # copy: the interpreter reuses these buffers on the next call
            "embedding": it.get_tensor(self._embedding_index).copy(),
            "logits": it.get_tensor(self._logits_index).copy(),
        }

    def save_files(self, directory):
        """copy the .tflite file into the model package (keeping its name)"""
        name = Path(self._path).name if self._path else "model.tflite"
        target = Path(directory) / name
        if self._path:
            shutil.copyfile(self._path, target)
        else:
            target.write_bytes(self._bytes)
        return [name]

    def get_config(self):
        """settings needed, besides the file, to re-create the backbone"""
        return dict(num_threads=self.num_threads)

    @classmethod
    def from_files(cls, directory, files, config):
        """re-create from the package: the file is opened in place, not read into memory"""
        return cls(Path(directory) / files[0], **config)


class BirdNET(FrozenModel):
    """BirdNET v2.4 global bird classifier (TFLite)

    Args:
        tflite_path, label_path: local files; by default downloaded from the Hugging Face Hub
        num_tflite_threads: CPU threads for the interpreter
    """

    def __init__(self, tflite_path=None, label_path=None, num_tflite_threads=1):
        repo = "sammlapp/BirdNET_v2.4"
        tflite_path = tflite_path or _download(
            repo, "V2.4/BirdNET_GLOBAL_6K_V2.4_Model_FP16.tflite"
        )
        label_path = label_path or _download(
            repo, "V2.4/BirdNET_GLOBAL_6K_V2.4_Labels.txt"
        )
        classes = [line.strip() for line in open(label_path) if line.strip()]
        super().__init__(
            backbone=BirdNETBackbone(tflite_path, num_threads=num_tflite_threads),
            sample_rate=48000,
            sample_duration=3,
            classes=classes,
            class_output="logits",
            embedding_output="embedding",
        )


# ---------------------------------------------------------------------------------------------
# 2. TFLite with a signature: Perch v2. The generic LiteRTModel does everything.
# ---------------------------------------------------------------------------------------------
class Perch2LiteRT(LiteRTModel):
    """Perch v2 (TFLite): outputs embedding, label, spatial_embedding, spectrogram"""

    def __init__(self, model_path=None, classes=None, num_tflite_threads=1):
        model_path = model_path or _download(
            "justinchuby/Perch-onnx", "perch_v2.tflite"
        )
        super().__init__(
            model_path,
            sample_rate=32000,
            sample_duration=5,
            classes=classes,
            class_output="label",
            embedding_output="embedding",
            num_threads=num_tflite_threads,
            max_batch_size=None,  # the signature accepts any batch size
            # preprocessing used by Perch: polyphase resampling, peak-normalize to 0.25
            preprocessor=audio_preprocessor(
                sample_duration=5,
                sample_rate=32000,
                resample_type="polyphase",
                peak_level=0.25,
            ),
        )


# ---------------------------------------------------------------------------------------------
# 3. ONNX: Perch v2 (embedding only). The generic ONNXModel does everything.
# ---------------------------------------------------------------------------------------------
class Perch2ONNX(ONNXModel):
    """Perch v2 ONNX model without its classifier (embeddings only: use fit_head to classify)"""

    def __init__(self, model_path=None, execution_providers=("CPUExecutionProvider",)):
        model_path = model_path or _download(
            "sammlapp/Perch_v2_headless", "perch_v2_embedding_only.onnx"
        )
        super().__init__(
            model_path,
            sample_rate=32000,
            sample_duration=5.0,
            classes=[],
            embedding_output="embedding",
            execution_providers=execution_providers,
            add_channel_dim=False,  # this model takes (batch, samples)
            preprocessor=audio_preprocessor(
                sample_duration=5,
                sample_rate=32000,
                resample_type="polyphase",
                peak_level=0.25,
            ),
        )


# ---------------------------------------------------------------------------------------------
# 4. TensorFlow SavedModel: any function that maps a numpy batch to arrays is a backbone.
#    (Pattern only: not run in the test environment.)
# ---------------------------------------------------------------------------------------------
class PerchV1TF(FrozenModel):
    """Perch v1 / bird-vocalization-classifier as a TensorFlow SavedModel"""

    def __init__(self, saved_model_dir, classes=None):
        import tensorflow as tf  # TensorFlow is only needed for this class

        tf_model = tf.saved_model.load(str(saved_model_dir))

        def run(waveforms):
            outs = tf_model.infer_tf(waveforms)
            return {k: np.asarray(v) for k, v in outs.items() if v is not None}

        super().__init__(
            # output names are discovered from the first call when not given
            backbone=CallableBackbone(run, output_names=["label", "embedding"]),
            sample_rate=32000,
            sample_duration=5,
            classes=classes,
            class_output="label",
            embedding_output="embedding",
            preprocessor=audio_preprocessor(
                sample_duration=5,
                sample_rate=32000,
                resample_type="polyphase",
                peak_level=0.25,
            ),
        )
        # a CallableBackbone cannot be embedded in a file: save(include_backbone=False) and
        # load(path, backbone=...) with the same function.


if __name__ == "__main__":
    kind, *paths = sys.argv[1:]
    if kind == "birdnet":
        model = BirdNET(paths[0], paths[1])
        audio = paths[2]
    elif kind == "perch":
        import pandas as pd

        model = Perch2LiteRT(
            paths[0], classes=pd.read_csv(paths[1]).iloc[:, 0].tolist()
        )
        audio = paths[2]
    elif kind == "perch_onnx":
        model = Perch2ONNX(paths[0])
        audio = paths[2]
    else:
        raise SystemExit(__doc__)
    print(model)
    emb = model.embed([audio])
    print("embeddings", emb.shape)
    if model.classes:
        scores = model.predict([audio], activation="sigmoid").to_pandas()
        print(scores.iloc[0].sort_values(ascending=False).head(3))
    print("torch imported:", "torch" in sys.modules)
