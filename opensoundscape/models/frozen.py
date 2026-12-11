"""Models with a frozen backbone and trainable heads, run without PyTorch

`FrozenModel` runs a frozen *backbone* (an ONNX or TFLite model, or any Python function) on audio
clips and returns its named outputs (embeddings, class scores, ...) as `Scores` and `Features`
containers. Small classification *heads* can be trained on the embeddings (`fit_head`, which
needs PyTorch) and are then evaluated with numpy, so trained models run with a light install.
"""

import json
import os
import warnings

import numpy as np
import pandas as pd

from opensoundscape.audio import Audio
from opensoundscape.data import Features, Scores
from opensoundscape.models._loop import run_batches, to_clips, wrap_output
from opensoundscape.models.backends import LiteRTBackbone, ONNXBackbone
from opensoundscape.models.heads import MLPHead
from opensoundscape.models.info import ModelInfo, OutputSpec
from opensoundscape.preprocess.pipeline import audio_preprocessor

# prefix of the names of head outputs in `run()`: "head:<name>"
HEAD_PREFIX = "head:"


class FrozenModel:
    """A frozen (not trainable) backbone model with optional trainable classification heads

    This is the pattern of an *embedding model* such as Perch or BirdNET, or of a model exported
    to ONNX: the backbone maps audio clips to named outputs (embeddings, class logits, ...) and
    cannot be modified. Small classification heads can be trained on its embeddings to detect
    your own classes (`fit_head`); a model can hold several heads.

    Needs only numpy to run: the backbone runs with onnxruntime / ai-edge-litert (see
    `ONNXBackbone`, `LiteRTBackbone`, `CallableBackbone`) and the heads with numpy. Training a
    head needs PyTorch (`pip install opensoundscape[ml]`).

    Outputs are `Scores` (one value per clip and class) and `Features` (any other per-clip
    array); convert to pandas with `.to_pandas()`.

    Args:
        backbone: a `Backbone` object, see opensoundscape.models.backends
        sample_rate: sample rate (Hz) the backbone expects (audio is resampled to it)
        sample_duration: clip length (seconds) the backbone expects
        classes: names of the backbone's own classification outputs (if it has any)
        class_output: name of the backbone output with class logits
        embedding_output: name of the backbone output with embeddings
        preprocessor: a `Preprocessor` (clip -> `Audio`) controlling audio loading; by default
            one is created from sample_rate and sample_duration
        heads: optional dict {name: MLPHead}
        active_head: name of the head that `predict()` uses by default (None: the backbone's
            own classes)

    Example:
    ```python
    model = ONNXModel("model.onnx")            # or any FrozenModel
    scores = model.predict(["a.wav", "b.wav"]) # a Scores object (the backbone's own classes)
    emb = model.embed(["a.wav", "b.wav"])      # a Features object

    model.fit_head(train_df, validation_df, hidden_layer_sizes=(128,))  # needs torch
    model.predict(test_df)                     # now predicts train_df's classes
    model.save("my_project")                   # a folder: backbone + heads + settings
    model = load("my_project")                 # no torch needed
    ```
    """

    def __init__(
        self,
        backbone,
        sample_rate,
        sample_duration,
        classes=None,
        class_output=None,
        embedding_output=None,
        preprocessor=None,
        heads=None,
        active_head=None,
    ):
        # store the components and the settings the backbone expects of its input audio
        self.backbone = backbone
        self.sample_rate = sample_rate
        self.sample_duration = sample_duration
        self._backbone_classes = None if classes is None else list(classes)
        self.class_output = class_output
        self.embedding_output = embedding_output
        # default audio loading: load, resample, and trim/extend clips to sample_duration
        self.preprocessor = preprocessor or audio_preprocessor(
            sample_duration, sample_rate
        )
        # attach the heads, if any
        self._heads = {}
        self._active_head = None
        for name, head in (heads or {}).items():
            self.add_head(name, head, activate=False)
        if active_head is not None:
            self.active_head = active_head

    # ------------------------------------------------------------------ description
    @property
    def info(self):
        """a `ModelInfo` describing the audio the model takes and the outputs of `run()`"""
        outputs = {}
        # the backbone's outputs: class logits are scores, everything else is features
        for name in self.backbone.output_names:
            if name == self.class_output:
                outputs[name] = OutputSpec("scores", self._backbone_classes)
            else:
                outputs[name] = OutputSpec("features")
        # each head adds a scores output
        for name, head in self._heads.items():
            outputs[HEAD_PREFIX + name] = OutputSpec("scores", head.classes)
        return ModelInfo(self.sample_rate, self.sample_duration, outputs)

    @property
    def classes(self):
        """names of the outputs of predict(): the active head's classes if there is one,
        otherwise the backbone's own classes"""
        if self._active_head is not None:
            return self._heads[self._active_head].classes
        return self._backbone_classes

    @property
    def backbone_classes(self):
        """names of the backbone's own classification outputs"""
        return self._backbone_classes

    def __repr__(self):
        return (
            f"<{type(self).__name__}(backbone={type(self.backbone).__name__}, "
            f"sample_rate={self.sample_rate}, sample_duration={self.sample_duration}, "
            f"heads={list(self._heads)}, active_head={self._active_head!r})>"
        )

    # ------------------------------------------------------------------ heads
    @property
    def heads(self):
        """dict {name: MLPHead} of the model's heads (a copy; use add_head / remove_head)"""
        return dict(self._heads)

    @property
    def active_head(self):
        """name of the head used by `predict()` by default, or None"""
        return self._active_head

    @active_head.setter
    def active_head(self, name):
        # None selects the backbone's own classes
        if name is not None and name not in self._heads:
            raise KeyError(f"no head named {name!r}; heads: {list(self._heads)}")
        self._active_head = name

    def add_head(self, name, head, classes=None, activate=True):
        """add a classification head

        Args:
            name: name of the head, used to select it in `predict()` and in saved models
            head: MLPHead (or a torch MLPClassifier, which is converted)
            classes: names of the head's outputs (default: head.classes)
            activate: if True, predict() uses this head by default from now on
        """
        # a torch head is converted to a numpy MLPHead; for an MLPHead only update the classes
        if not isinstance(head, MLPHead) and hasattr(head, "modules"):
            head = MLPHead.from_torch(head, classes=classes)
        elif classes is not None:
            head.classes = list(classes)
        # predictions are labeled by class, so the class names must be known
        if head.classes is None:
            raise ValueError(
                "the head's classes are unknown; pass `classes=` or set head.classes"
            )
        # the head reads an embedding of the backbone: remember which one
        if head.reads is None:
            head.reads = self.embedding_output
        self._heads[name] = head
        if activate:
            self._active_head = name

    def remove_head(self, name):
        """delete the head called `name` (predict() uses the backbone's classes if it was active)"""
        del self._heads[name]
        if self._active_head == name:
            self._active_head = None

    # ------------------------------------------------------------------ inference
    def _load_clip(self, clip):
        """load and preprocess one clip

        Args:
            clip: an Audio object or a `(file, start, end)` tuple

        Returns:
            float32 waveform array of length sample_rate * sample_duration
        """
        audio = self.preprocessor(clip)
        return np.asarray(audio.samples, dtype=np.float32)

    def run(
        self,
        samples,
        outputs=None,
        batch_size=64,
        num_workers=0,
        progress_bar=False,
        on_error="raise",
        overlap_fraction=None,
        clip_overlap=None,
        clip_step=None,
        final_clip="extend",
    ):
        """run the model on audio and return the requested outputs

        Args:
            samples: audio to process, one of:
                - a path or list of paths: each file is split into consecutive clips of
                  `sample_duration`
                - a `Clips` object, or a DataFrame with a (file, start_time, end_time) index
                - an Audio object or list of Audio objects
            outputs: names of outputs to return: any of the backbone's `output_names` and
                "head:<name>" for a head's logits. Default: all backbone outputs and the
                active head
            batch_size: number of clips per call of the backbone
            num_workers: number of threads that load audio ahead of the backbone
            progress_bar: show a progress bar (requires tqdm)
            on_error: "raise" or "nan"; "nan" warns about clips that could not be loaded and
                returns NaN outputs for them
            overlap_fraction, clip_overlap, clip_step, final_clip: how files are split into
                clips, see `Clips.from_files` [default: consecutive clips, extending the
                last one with silence]

        Returns:
            dict {output name: `Scores` or `Features`} with one row per clip
        """
        # turn the input into clips (the rows of every output)
        clips, items = to_clips(
            samples,
            self.sample_duration,
            raise_on_error=(on_error == "raise"),
            overlap_fraction=overlap_fraction,
            clip_overlap=clip_overlap,
            clip_step=clip_step,
            final_clip=final_clip,
        )
        # decide which outputs to compute
        info = self.info
        if outputs is None:
            outputs = list(self.backbone.output_names)
            if self._active_head is not None:
                outputs.append(HEAD_PREFIX + self._active_head)
        outputs = list(outputs)
        unknown = [o for o in outputs if o not in info.outputs]
        if unknown:
            raise KeyError(
                f"unknown outputs {unknown}; available: {list(info.outputs)}"
            )
        # head outputs are computed from the embeddings that each head reads, so the
        # backbone is asked for those embeddings as well as the backbone outputs requested
        head_names = [
            o[len(HEAD_PREFIX) :] for o in outputs if o.startswith(HEAD_PREFIX)
        ]
        backbone_outputs = [o for o in outputs if not o.startswith(HEAD_PREFIX)]
        for h in head_names:
            key = self._heads[h].reads
            if key is None:
                raise ValueError("embedding_output must be set to use a head")
            if key not in backbone_outputs:
                backbone_outputs.append(key)

        def forward(waveforms):
            """backbone outputs for a batch of waveforms, plus the heads' outputs"""
            result = self.backbone(waveforms, outputs=backbone_outputs)
            for h in head_names:
                result[HEAD_PREFIX + h] = self._heads[h](result[self._heads[h].reads])
            return result

        # shared loop: load clips in batches, run the model, assemble NaN-padded arrays
        arrays = run_batches(
            items,
            self._load_clip,
            forward,
            outputs,
            batch_size=batch_size,
            num_workers=num_workers,
            progress_bar=progress_bar,
            on_error=on_error,
        )
        # put each array in the container for its kind
        return {
            name: wrap_output(arrays[name], clips, info.outputs[name])
            for name in outputs
        }

    @staticmethod
    def _activate(scores, activation):
        """apply "sigmoid" or "softmax" (or None: no change) to the logits of a Scores object

        Args:
            scores: `Scores` of logits
            activation: None, "sigmoid" or "softmax"

        Returns:
            `Scores` of the same shape (the input itself if activation is None)
        """
        if activation is None:
            return scores
        values = scores.values
        if activation == "sigmoid":
            out = 1.0 / (1.0 + np.exp(-values))
        elif activation == "softmax":
            # subtract the maximum for numerical stability
            e = np.exp(values - np.nanmax(values, axis=-1, keepdims=True))
            out = e / e.sum(axis=-1, keepdims=True)
        else:
            raise ValueError("activation must be None, 'sigmoid', or 'softmax'")
        return Scores(scores.clips, out, scores.classes, scores.frame_hop)

    def predict(self, samples, activation=None, head=None, **run_kwargs):
        """class scores for audio clips

        Args:
            samples: see `run()`
            activation: None (logits), "sigmoid" or "softmax"
            head: which classes to predict: the name of a head, False for the backbone's own
                classes, or None (default) for the active head if there is one and otherwise
                the backbone's own classes
            **run_kwargs: batch_size, num_workers, progress_bar, on_error, and the clip
                arguments overlap_fraction etc. (see `run()`)

        Returns:
            `Scores` with one row per clip and one column per class
        """
        # choose the output holding the class scores
        if head is None:
            head = self._active_head if self._active_head is not None else False
        if head is False:
            key = self.class_output
            if key is None:
                raise ValueError(
                    "this model has no head and no class_output, so it cannot "
                    "predict classes. Train a head with fit_head() or use embed()/run()."
                )
        else:
            key = HEAD_PREFIX + head
        # compute only that output, then apply the activation
        scores = self.run(samples, outputs=[key], **run_kwargs)[key]
        return self._activate(scores, activation)

    def embed(self, samples, **run_kwargs):
        """embeddings of audio clips (the backbone's `embedding_output`)

        Returns:
            `Features` with one row per clip
        """
        # the backbone output that holds embeddings must be known
        key = self.embedding_output
        if key is None:
            raise ValueError("embedding_output is not set; use run(outputs=[...])")
        return self.run(samples, outputs=[key], **run_kwargs)[key]

    # ------------------------------------------------------------------ training a head
    def fit_head(
        self,
        train_df,
        validation_df=None,
        name="default",
        hidden_layer_sizes=(),
        classes=None,
        steps=1000,
        batch_size=128,
        optimizer=None,
        criterion=None,
        device=None,
        embedding_batch_size=64,
        embedding_num_workers=0,
        activate=True,
        **fit_kwargs,
    ):
        """train a classification head on the backbone's embeddings (requires PyTorch)

        Embeds the training (and validation) clips with the frozen backbone once, trains a
        `MLPClassifier` on the embeddings with PyTorch, converts it to a numpy `MLPHead`,
        and adds it to the model, so that `predict()` returns scores for your classes.
        (Provisional: this becomes `model.train(...)` returning a `TrainingRun` in the torch
        training milestone.)

        Args:
            train_df: DataFrame (or `Scores`) with a (file, start_time, end_time) index and one
                column per class containing 0/1 labels (NaN are weak negatives, see
                `MLPClassifier.fit`)
            validation_df: optional, same format; enables early stopping
            name: name of the head to create (an existing head of this name is replaced)
            hidden_layer_sizes: sizes of hidden layers of the head, () for a linear classifier
            classes: names of the classes [default: columns of train_df]
            steps, batch_size, optimizer, criterion, device, **fit_kwargs: see
                `opensoundscape.ml.shallow_classifier.MLPClassifier.fit`
            embedding_batch_size, embedding_num_workers: batch size and loading threads used
                while embedding
            activate: if True, the new head becomes the active head

        Returns:
            self
        """
        # training needs torch (the only part of this class that does): give an install hint
        try:
            import torch

            from opensoundscape.ml.shallow_classifier import MLPClassifier
        except ImportError as exc:
            raise ImportError(
                "fit_head requires PyTorch; install it with `pip install opensoundscape[ml]`. "
                "(Prediction with a trained head does not need it.)"
            ) from exc
        if self.embedding_output is None:
            raise ValueError("embedding_output must be set to fit a head")
        # labels as DataFrames (a Scores object is converted)
        if isinstance(train_df, Scores):
            train_df = train_df.to_pandas()
        if isinstance(validation_df, Scores):
            validation_df = validation_df.to_pandas()
        classes = list(train_df.columns) if classes is None else list(classes)
        # embed the training (and validation) clips once with the frozen backbone
        embed_kwargs = dict(
            batch_size=embedding_batch_size,
            num_workers=embedding_num_workers,
            on_error="raise",
        )
        train_x = self.embed(train_df, **embed_kwargs).values
        val_x = (
            None
            if validation_df is None
            else self.embed(validation_df, **embed_kwargs).values
        )
        # train a torch MLP on the embeddings
        clf = MLPClassifier(
            input_size=train_x.shape[1],
            output_size=len(classes),
            hidden_layer_sizes=hidden_layer_sizes,
            classes=classes,
        )
        clf.fit(
            train_x,
            train_df[classes].values,
            val_x,
            None if validation_df is None else validation_df[classes].values,
            batch_size=batch_size,
            steps=steps,
            optimizer=optimizer,
            criterion=criterion,
            device=torch.device("cpu") if device is None else device,
            **fit_kwargs,
        )
        # convert the trained head to numpy and add it to the model
        clf.to("cpu")
        head = MLPHead.from_torch(
            clf,
            classes=classes,
            reads=self.embedding_output,
            metadata=dict(n_training_clips=int(len(train_x)), steps=int(steps)),
        )
        self.add_head(name, head, activate=activate)
        return self

    # ------------------------------------------------------------------ saving
    def save(self, path, include_backbone=True, overwrite=False):
        """save the model as a folder with the backbone's files, the heads and the settings

        See `opensoundscape.models.package` for the layout. Backbones that cannot be saved
        (such as `CallableBackbone`) need `include_backbone=False`; give the backbone to `load()`.

        Args:
            path: folder to write
            include_backbone: if False, only the settings and heads are saved
            overwrite: if True, an existing non-empty folder is replaced
        """
        from opensoundscape.models.package import save_model

        save_model(self, path, include_backbone=include_backbone, overwrite=overwrite)

    @classmethod
    def load(cls, path, backbone=None, verify=True):
        """load a model saved with `save()`

        Args:
            path: folder written by `save()`
            backbone: a Backbone to use instead of the one stored in the folder (required if
                the model was saved with include_backbone=False)
            verify: check the sizes and sha256 hashes of the stored files

        Returns:
            the loaded model (of the class this method is called on)
        """
        from opensoundscape.models.package import load_model

        return load_model(path, backbone=backbone, verify=verify, cls=cls)


# ----------------------------------------------------------------------------------------
# models for specific file formats
# ----------------------------------------------------------------------------------------
def _read_onnx_metadata(meta, **given):
    """fill in model settings that were not given from ONNX custom metadata

    Metadata written by `embed_onnx_metadata` is a JSON string under the key "opensoundscape";
    OpenSoundscape 0.13 stored each setting under its own key (sample_rate, sample_duration,
    classes, class_outputs_key, embedding_outputs_key), which is also understood.

    Args:
        meta: dict of strings stored in the ONNX file
        **given: settings the user provided explicitly (these take precedence); any of
            sample_rate, sample_duration, classes, class_output, embedding_output

    Returns:
        dict with those five settings

    Raises:
        ValueError if sample_rate, sample_duration or classes are neither given nor in meta
    """
    values = dict(given)
    # flatten the namespaced json blob and the flat 0.13 keys into one dict of parsed values
    stored = {}
    for key, parse in (
        ("sample_rate", int),
        ("sample_duration", float),
        ("classes", json.loads),
    ):
        if key in meta:
            try:
                stored[key] = parse(meta[key])
            except Exception:
                pass
    stored["class_output"] = meta.get("class_outputs_key")
    stored["embedding_output"] = meta.get("embedding_outputs_key")
    if "opensoundscape" in meta:
        stored.update(json.loads(meta["opensoundscape"]))
    # explicit arguments take precedence over stored metadata
    missing = []
    for key in ("sample_rate", "sample_duration", "classes"):
        if values.get(key) is None:
            if stored.get(key) is None:
                missing.append(key)
            else:
                values[key] = stored[key]
    # the output names are optional
    for key in ("class_output", "embedding_output"):
        if values.get(key) is None:
            values[key] = stored.get(key)
    # tell the user which required settings they need to provide
    if missing:
        raise ValueError(
            f"ONNX model metadata is missing required model information: {missing}. "
            "Please provide these arguments when initializing the model."
        )
    return values


def embed_onnx_metadata(model_path, out_path, **info):
    """write model settings into the metadata of an ONNX file (requires `onnx`)

    The settings are stored as one JSON string under the key "opensoundscape", so that
    `ONNXModel(out_path)` needs no other arguments.

    Args:
        model_path: ONNX file to read
        out_path: ONNX file to write (may be the same path)
        **info: settings to store: any of sample_rate, sample_duration, classes, class_output,
            embedding_output
    """
    import onnx

    model = onnx.load(model_path)
    # replace an existing entry of ours, keep all other metadata
    entries = [p for p in model.metadata_props if p.key != "opensoundscape"]
    del model.metadata_props[:]
    model.metadata_props.extend(entries)
    prop = model.metadata_props.add()
    prop.key = "opensoundscape"
    prop.value = json.dumps(info)
    onnx.save(model, out_path)


class ONNXModel(FrozenModel):
    """Run a model exported to ONNX (requires onnxruntime: `pip install opensoundscape[onnx]`)

    A `FrozenModel` with an `ONNXBackbone`. Models exported by OpenSoundscape
    (`SpectrogramClassifier.save_onnx()`) store their settings in the file, so
    `ONNXModel("model.onnx")` is enough; for other ONNX models pass the arguments.

    The backbone is frozen. To classify your own classes with an ONNX embedding model, train a
    head with `fit_head()` and save the model.

    Args:
        onnx_model_path: path to an ONNX file, its bytes, or an onnxruntime InferenceSession
        sample_rate: sample rate (Hz) the model expects. If None, read from model metadata
        sample_duration: clip length (seconds) the model expects. If None, read from metadata
        classes: names of the class outputs. If None, read from metadata
        class_output: name of the model output with class logits (default: from metadata)
        embedding_output: name of the output with embeddings (default: from metadata)
        execution_providers: onnxruntime providers, e.g. ("CUDAExecutionProvider",
            "CPUExecutionProvider")
        add_channel_dim: whether the model expects input shape (batch, 1, samples) [default] or
            (batch, samples)
        **kwargs: other `FrozenModel` arguments (preprocessor=...)
    """

    def __init__(
        self,
        onnx_model_path,
        sample_rate=None,
        sample_duration=None,
        classes=None,
        class_output=None,
        embedding_output=None,
        execution_providers=("CPUExecutionProvider",),
        add_channel_dim=True,
        **kwargs,
    ):
        backbone = ONNXBackbone(
            onnx_model_path,
            providers=execution_providers,
            add_channel_dim=add_channel_dim,
        )
        # settings not given as arguments are read from the model file's metadata
        s = _read_onnx_metadata(
            backbone.metadata,
            sample_rate=sample_rate,
            sample_duration=sample_duration,
            classes=classes,
            class_output=class_output,
            embedding_output=embedding_output,
        )
        super().__init__(backbone=backbone, **s, **kwargs)

    @property
    def ort_session(self):
        """the onnxruntime InferenceSession"""
        return self.backbone.session

    @classmethod
    def from_spectrogram_classifier(
        cls,
        model,
        execution_providers=("CPUExecutionProvider",),
        **save_onnx_kwargs,
    ):
        """Export a `SpectrogramClassifier` (PyTorch) and create an ONNXModel from it

        Requires that the model's preprocessor is a `TorchSpectrogramPreprocessor`
        (see `SpectrogramClassifier.save_onnx`). The result is frozen: train a head on its
        embeddings with `fit_head()`.

        Args:
            model: a SpectrogramClassifier object
            execution_providers: onnxruntime execution providers
            **save_onnx_kwargs: passed to model.save_onnx(): activation_layer,
                include_preprocessor_output, include_embedding_output, include_classifier_output

        Example:
        ```python
        model = CNN("efficientnet_b0", classes=[0, 1], sample_duration=3, sample_rate=32000,
                    preprocessor_cls=preprocessors.TorchSpectrogramPreprocessor)
        onnx_model = ONNXModel.from_spectrogram_classifier(model)
        onnx_model.predict(audio_file_list)
        ```
        """
        # export the PyTorch model to an in-memory ONNX program and use it as the backbone
        program = model.save_onnx(path=None, **save_onnx_kwargs)
        program.optimize()
        return cls(
            program.model_proto.SerializeToString(),
            sample_rate=model.preprocessor.sample_rate,
            sample_duration=model.preprocessor.sample_duration,
            classes=model.classes,
            class_output="classifier",
            embedding_output="embedding",
            execution_providers=execution_providers,
        )


class LiteRTModel(FrozenModel):
    """Run a TFLite / LiteRT model (requires ai-edge-litert: `pip install opensoundscape[tflite]`)

    A `FrozenModel` with a `LiteRTBackbone`, for example Perch v2 or BirdNET exported to TFLite.

    Args:
        model_path: path to a .tflite file (or its bytes)
        sample_rate: sample rate (Hz) the model expects
        sample_duration: clip length (seconds) the model expects
        classes: names of the model's class outputs (optional)
        class_output: name of the signature output with class logits
        embedding_output: name of the signature output with embeddings
        num_threads: CPU threads used by the interpreter
        signature, input_name, max_batch_size: see `LiteRTBackbone`
        **kwargs: other `FrozenModel` arguments (preprocessor=...)
    """

    def __init__(
        self,
        model_path,
        sample_rate,
        sample_duration,
        classes=None,
        class_output=None,
        embedding_output=None,
        num_threads=1,
        signature="serving_default",
        input_name=None,
        max_batch_size=1,
        **kwargs,
    ):
        # the TFLite interpreter that runs the model
        backbone = LiteRTBackbone(
            model_path,
            num_threads=num_threads,
            signature=signature,
            input_name=input_name,
            max_batch_size=max_batch_size,
        )
        super().__init__(
            backbone=backbone,
            sample_rate=sample_rate,
            sample_duration=sample_duration,
            classes=classes,
            class_output=class_output,
            embedding_output=embedding_output,
            **kwargs,
        )
