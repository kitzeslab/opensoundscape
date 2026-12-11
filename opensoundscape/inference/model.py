"""Inference with frozen backbone models, optionally with a trainable classification head"""

import io
import json
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import opensoundscape
from opensoundscape.audio import Audio
from opensoundscape.inference.backbones import (
    BACKBONE_TYPES,
    Backbone,
    LiteRTBackbone,
    ONNXBackbone,
)
from opensoundscape.preprocess._io import NumpyTypeDecoder, NumpyTypeEncoder
from opensoundscape.preprocess.pipeline import (
    Preprocessor,
    audio_preprocessor,
)
from opensoundscape.inference.heads import MLPHead
from opensoundscape.utils import make_clip_df

BUNDLE_FORMAT = "opensoundscape-frozen-backbone-classifier"
BUNDLE_VERSION = 1
_INDEX_NAMES = ["file", "start_time", "end_time"]


def _waveform(audio):
    """the samples of an Audio object as a float32 array, the input format of backbones"""
    return np.asarray(audio.samples, dtype=np.float32)


class FrozenBackboneClassifier:
    """A frozen (not trainable) backbone model with an optional trainable classification head

    This is the pattern of an *embedding model* such as Perch or BirdNET, or of a model exported
    to ONNX: the backbone maps audio clips to named outputs (embeddings, class logits, ...) and
    cannot be modified. A small classification head can be trained on its embeddings to detect
    your own classes (`fit_head`).

    The class needs only numpy: inference runs the backbone (see `ONNXBackbone`,
    `LiteRTBackbone`, `CallableBackbone`) and the head (`MLPHead`) without PyTorch. Training
    a head uses PyTorch (`pip install opensoundscape[ml]`), then converts it to a numpy head.

    Outputs are indexed like `SpectrogramClassifier.predict`: a DataFrame with index
    (file, start_time, end_time).

    Args:
        backbone: a `Backbone` object, see opensoundscape.inference.backbones
        sample_rate: sample rate (Hz) the backbone expects (audio is resampled to it)
        sample_duration: clip length (seconds) the backbone expects
        classes: names of the backbone's own classification outputs (if it has any)
        class_outputs_key: name of the backbone output with class logits
        embedding_outputs_key: name of the backbone output with embeddings
        head: optional `MLPHead` (or object with the same interface); used for predict()
            instead of the backbone's class outputs when set
        preprocessor: a `Preprocessor` (clip -> `Audio`) controlling audio loading; by default one is created from
            sample_rate and sample_duration

    Attributes:
        backbone, preprocessor, head: the components
        use_head: whether `predict` uses the head (True) or the backbone's classes (False)
        classes: names of the outputs of `predict`

    Example:
    ```python
    model = ONNXModel("model.onnx")            # or any FrozenBackboneClassifier
    scores = model.predict(["a.wav", "b.wav"]) # the backbone's own classes
    emb = model.embed(["a.wav", "b.wav"])

    model.fit_head(train_df, validation_df, hidden_layer_sizes=(128,))  # needs torch
    model.predict(test_df)                     # now predicts train_df's classes
    model.save("my_model.opso")                # one file: backbone + head + settings
    model = FrozenBackboneClassifier.load("my_model.opso")  # no torch needed
    ```
    """

    def __init__(
        self,
        backbone,
        sample_rate,
        sample_duration,
        classes=None,
        class_outputs_key=None,
        embedding_outputs_key=None,
        head=None,
        preprocessor=None,
    ):
        # store the components and the settings the backbone expects of its input audio
        self.backbone = backbone
        self.sample_rate = sample_rate
        self.sample_duration = sample_duration
        self._backbone_classes = None if classes is None else list(classes)
        self.class_outputs_key = class_outputs_key
        self.embedding_outputs_key = embedding_outputs_key
        # default audio loading: load, resample, and trim/extend clips to sample_duration
        self.preprocessor = preprocessor or audio_preprocessor(
            sample_duration, sample_rate
        )
        # optionally attach a classification head
        self._head = None
        self.use_head = False
        if head is not None:
            self.set_head(head)

    # ------------------------------------------------------------------ properties
    @property
    def head(self):
        """the trained classification head (MLPHead), or None"""
        return self._head

    @property
    def classes(self):
        """names of the outputs of predict(): the head's classes if the head is used,
        otherwise the backbone's own classes"""
        if self.use_head:
            return self._head.classes
        return self._backbone_classes

    @property
    def backbone_classes(self):
        """names of the backbone's own classification outputs"""
        return self._backbone_classes

    def set_head(self, head, classes=None, use=True):
        """attach a classification head

        Args:
            head: MLPHead (or a torch MLPClassifier, which is converted)
            classes: names of the head's outputs (default: head.classes)
            use: if True, predict() uses the head from now on
        """
        # convert a trained torch head to a numpy MLPHead; or just update the class names
        if not isinstance(head, MLPHead) and hasattr(head, "modules"):
            head = MLPHead.from_torch(head, classes=classes)
        elif classes is not None:
            head.classes = list(classes)
        # predictions are labeled by class, so the class names must be known
        if head.classes is None:
            raise ValueError(
                "the head's classes are unknown; pass `classes=` or set head.classes"
            )
        self._head = head
        self.use_head = bool(use)

    def remove_head(self):
        """delete the head; predict() returns the backbone's own classes again"""
        self._head = None
        self.use_head = False

    def __repr__(self):
        return (
            f"<{type(self).__name__}(backbone={type(self.backbone).__name__}, "
            f"sample_rate={self.sample_rate}, sample_duration={self.sample_duration}, "
            f"n_classes={None if self.classes is None else len(self.classes)}, "
            f"head={'yes' if self._head is not None else 'no'}"
            f"{'' if self.use_head or self._head is None else ' (unused)'})>"
        )

    # ------------------------------------------------------------------ inputs
    def clip_df(self, files, **kwargs):
        """DataFrame of consecutive `sample_duration` clips of audio files, as predict() input

        Args:
            files: list of audio file paths
            **kwargs: see `opensoundscape.utils.make_clip_df` (e.g. overlap_fraction)

        Returns:
            DataFrame with a (file, start_time, end_time) index, one row per clip
        """
        return make_clip_df(files, clip_duration=self.sample_duration, **kwargs)

    def _clip_index(self, samples, raise_on_error=True, **clip_kwargs):
        """convert predict()-style input to a list of (file, start_time, end_time) or Audio

        Files without start and end times are split into consecutive clips of
        `sample_duration` (see `opensoundscape.utils.make_clip_df`, whose arguments
        `overlap_fraction`, `clip_overlap`, `clip_step` and `final_clip` are in clip_kwargs).

        Returns:
            tuple `(clips, index)`: a list with one `(file, start, end)` tuple or Audio object per
            clip, and the index (pandas) that labels the rows of the outputs
        """
        # a single path or Audio object is treated as a list of one
        if isinstance(samples, Audio):
            samples = [samples]
        if isinstance(samples, (str, bytes)) or hasattr(samples, "__fspath__"):
            samples = [samples]
        # get the index describing the clips: from a DataFrame/Index, or from a list of items
        if isinstance(samples, (pd.DataFrame, pd.Index)):
            index = samples.index if isinstance(samples, pd.DataFrame) else samples
        else:
            samples = list(samples)
            # Audio objects are processed as they are, labeled by position
            if len(samples) > 0 and isinstance(samples[0], Audio):
                return samples, pd.RangeIndex(len(samples))
            index = pd.Index([str(s) for s in samples])
        # clips are given explicitly as (file, start_time, end_time); otherwise (only file
        # paths) split each file into consecutive clips
        if isinstance(index, pd.MultiIndex) and index.nlevels == 3:
            index = index.set_names(_INDEX_NAMES)
        else:  # only file paths: split the files into clips
            clip_df = make_clip_df(
                [str(f) for f in index],
                clip_duration=self.sample_duration,
                raise_exceptions=raise_on_error,
                **clip_kwargs,
            )
            index = clip_df.index
        clips = [(f, s, e) for f, s, e in index]
        return clips, index

    def _load_clip(self, clip):
        """load and preprocess one clip

        Args:
            clip: an Audio object or a `(file, start, end)` tuple

        Returns:
            float32 waveform array of length sample_rate * sample_duration
        """
        # Audio objects skip file loading but are still resampled/trimmed
        if isinstance(clip, Audio):
            return _waveform(self.preprocessor(clip))
        file, start, end = clip
        return _waveform(self.preprocessor((file, start, end)))

    # ------------------------------------------------------------------ inference
    def run(
        self,
        samples,
        outputs=None,
        batch_size=64,
        num_workers=0,
        progress_bar=False,
        on_error="raise",
        return_dfs=True,
        overlap_fraction=None,
        clip_overlap=None,
        clip_step=None,
        final_clip="extend",
    ):
        """run the model on audio clips and return the requested outputs

        Args:
            samples: audio to process, one of:
                - list of file paths (or a single path), or a DataFrame whose index is file
                    paths: each file is split into consecutive clips of `sample_duration`
                - DataFrame (or MultiIndex) with index (file, start_time, end_time): those clips
                    (see `clip_df()` to create one)
                - an Audio object or list of Audio objects
            outputs: names of outputs to return: any of the backbone's `output_names`, and
                "head" for the head's logits (when a head is set). Default: all of them
            batch_size: number of clips per call of the backbone
            num_workers: number of threads that load audio ahead of the backbone
            progress_bar: show a progress bar (requires tqdm)
            on_error: "raise" or "nan"; "nan" warns about clips that could not be loaded and
                returns NaN outputs for them
            return_dfs: if True, 2d outputs are returned as DataFrames with the clips' index;
                otherwise (and for outputs with other shapes) as numpy arrays
            overlap_fraction, clip_overlap, clip_step, final_clip: how files are split into
                clips, see `opensoundscape.utils.generate_clip_times_df`
                [default: consecutive clips, extending the last one with silence]

        Returns:
            dict of output name -> DataFrame or numpy array, with one row per clip
        """
        if on_error not in ("raise", "nan"):
            raise ValueError("on_error must be 'raise' or 'nan'")
        # turn the input into a list of clips and the index that labels the outputs
        clips, index = self._clip_index(
            samples,
            raise_on_error=(on_error == "raise"),
            overlap_fraction=overlap_fraction,
            clip_overlap=clip_overlap,
            clip_step=clip_step,
            final_clip=final_clip,
        )

        # decide which outputs to compute; "head" is computed here from the embeddings
        # rather than by the backbone, so the backbone is asked for the embeddings in that case
        if outputs is None:
            outputs = list(self.backbone.output_names)
            if self._head is not None:
                outputs.append("head")
        outputs = list(outputs)
        want_head = "head" in outputs
        if want_head and self._head is None:
            raise ValueError("outputs includes 'head' but the model has no head")
        backbone_outputs = [o for o in outputs if o != "head"]
        if want_head:
            if self.embedding_outputs_key is None:
                raise ValueError("embedding_outputs_key must be set to use a head")
            if self.embedding_outputs_key not in backbone_outputs:
                backbone_outputs.append(self.embedding_outputs_key)

        batches = []  # list of (positions of loaded clips, dict of arrays)
        errors = []
        # start position of each batch of clips
        starts = range(0, len(clips), batch_size)
        if progress_bar:
            from tqdm.auto import tqdm

            starts = tqdm(starts, desc="batches")

        def load_batch(start):
            """load the clips of one batch; clips that fail are recorded (or raise)"""
            waveforms, positions = [], []
            for i in range(start, min(start + batch_size, len(clips))):
                try:
                    waveforms.append(self._load_clip(clips[i]))
                    positions.append(i)
                except Exception as exc:
                    if on_error == "raise":
                        raise
                    errors.append((clips[i], exc))
            return positions, waveforms

        def run_loaded(loaded):
            """run the backbone (and head) on one loaded batch and store the outputs"""
            positions, waveforms = loaded
            # every clip of the batch failed to load
            if len(positions) == 0:
                return
            result = self.backbone(np.stack(waveforms), outputs=backbone_outputs)
            if want_head:
                result["head"] = self._head(result[self.embedding_outputs_key])
            batches.append((positions, {k: result[k] for k in outputs}))

        # process the batches in order; with workers, audio loading runs ahead in threads
        if num_workers and num_workers > 0:
            with ThreadPoolExecutor(max_workers=num_workers) as pool:
                futures = [pool.submit(load_batch, s) for s in starts]
                for (
                    fut
                ) in futures:  # keeps order; loading proceeds ahead of the backbone
                    run_loaded(fut.result())
        else:
            for s in starts:
                run_loaded(load_batch(s))

        # report clips that could not be loaded (on_error="nan")
        if errors:
            warnings.warn(
                f"{len(errors)} clip(s) could not be loaded and have NaN outputs; "
                f"first error: {errors[0][1]!r} (clip {errors[0][0]})"
            )

        # assemble full-length arrays, with NaN rows for clips that failed to load
        n = len(clips)
        results = {}
        for name in outputs:
            parts = [(pos, out[name]) for pos, out in batches]
            # no clip could be processed: empty output
            if not parts:
                results[name] = np.zeros((n, 0), dtype=np.float32)
                continue
            # allocate an array of NaN, then fill in the rows of the clips that were processed
            trailing = parts[0][1].shape[1:]
            full = np.full((n,) + trailing, np.nan, dtype=np.float32)
            for pos, arr in parts:
                full[pos] = arr
            results[name] = full

        # convert 2-d outputs to DataFrames labeled by clip, with class names as columns
        # where the names are known (head classes or the backbone's classes)
        if return_dfs:
            for name, arr in results.items():
                if arr.ndim != 2:
                    continue
                columns = None
                if name == "head":
                    columns = self._head.classes
                elif name == self.class_outputs_key:
                    columns = self._backbone_classes
                if columns is not None and len(columns) != arr.shape[1]:
                    columns = None
                results[name] = pd.DataFrame(arr, index=index, columns=columns)
        return results

    @staticmethod
    def _activate(scores, activation):
        """apply "sigmoid" or "softmax" (or None: no change) to logits

        Args:
            scores: DataFrame or 2-d array of logits
            activation: None, "sigmoid" or "softmax"

        Returns:
            scores of the same type and shape
        """
        if activation is None:
            return scores
        values = scores.values if isinstance(scores, pd.DataFrame) else scores
        if activation == "sigmoid":
            out = 1.0 / (1.0 + np.exp(-values))
        elif activation == "softmax":
            e = np.exp(values - np.nanmax(values, axis=1, keepdims=True))
            out = e / e.sum(axis=1, keepdims=True)
        else:
            raise ValueError("activation must be None, 'sigmoid', or 'softmax'")
        if isinstance(scores, pd.DataFrame):
            return pd.DataFrame(out, index=scores.index, columns=scores.columns)
        return out

    def predict(self, samples, activation=None, **run_kwargs):
        """class scores for audio clips

        Uses the head if `use_head` is True, otherwise the backbone's own class outputs.

        Args:
            samples: see `run()`
            activation: None (logits), "sigmoid" or "softmax"
            **run_kwargs: batch_size, num_workers, progress_bar, on_error, and the clip
                arguments overlap_fraction etc. (see `run()`)

        Returns:
            DataFrame with index (file, start_time, end_time) and one column per class
        """
        # choose the output holding the class scores: the head's, or the backbone's own
        if self.use_head:
            key = "head"
        else:
            key = self.class_outputs_key
            if key is None:
                raise ValueError(
                    "this model has no head and no class_outputs_key, so it cannot "
                    "predict classes. Train a head with fit_head() or use embed()/run()."
                )
        # compute only that output, then apply the activation
        scores = self.run(samples, outputs=[key], return_dfs=True, **run_kwargs)[key]
        return self._activate(scores, activation)

    def embed(self, samples, **run_kwargs):
        """embeddings of audio clips (the backbone's `embedding_outputs_key` output)

        Returns:
            DataFrame with index (file, start_time, end_time) and one column per feature
        """
        # the backbone output that holds embeddings must be known
        key = self.embedding_outputs_key
        if key is None:
            raise ValueError("embedding_outputs_key is not set; use run(outputs=[...])")
        return self.run(samples, outputs=[key], return_dfs=True, **run_kwargs)[key]

    # ------------------------------------------------------------------ training a head
    def fit_head(
        self,
        train_df,
        validation_df=None,
        hidden_layer_sizes=(),
        classes=None,
        steps=1000,
        batch_size=128,
        optimizer=None,
        criterion=None,
        device=None,
        embedding_batch_size=64,
        embedding_num_workers=0,
        **fit_kwargs,
    ):
        """train a classification head on the backbone's embeddings (requires PyTorch)

        Embeds the training (and validation) clips with the frozen backbone once, trains a
        `MLPClassifier` on the embeddings with PyTorch, converts it to a numpy `MLPHead`,
        and sets it as the head, so that `predict()` returns scores for your classes.

        Args:
            train_df: DataFrame with index (file, start_time, end_time) and one column per class
                containing 0/1 labels (NaN are weak negatives, see `MLPClassifier.fit`)
            validation_df: optional, same format; enables early stopping
            hidden_layer_sizes: sizes of hidden layers of the head, () for a linear classifier
            classes: names of the classes [default: columns of train_df]
            steps, batch_size, optimizer, criterion, device, **fit_kwargs: see
                `opensoundscape.ml.shallow_classifier.MLPClassifier.fit`
            embedding_batch_size, embedding_num_workers: batch size and loading threads used
                while embedding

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
        if self.embedding_outputs_key is None:
            raise ValueError("embedding_outputs_key must be set to fit a head")
        classes = list(train_df.columns) if classes is None else list(classes)
        # embed the training (and validation) clips once with the frozen backbone
        embed_kwargs = dict(
            batch_size=embedding_batch_size,
            num_workers=embedding_num_workers,
            on_error="raise",
        )
        train_x = self.embed(train_df, **embed_kwargs)
        val_x = (
            None if validation_df is None else self.embed(validation_df, **embed_kwargs)
        )
        # train a torch MLP on the embeddings
        clf = MLPClassifier(
            input_size=train_x.shape[1],
            output_size=len(classes),
            hidden_layer_sizes=hidden_layer_sizes,
            classes=classes,
        )
        clf.fit(
            train_x.values,
            train_df[classes].values,
            None if val_x is None else val_x.values,
            None if validation_df is None else validation_df[classes].values,
            batch_size=batch_size,
            steps=steps,
            optimizer=optimizer,
            criterion=criterion,
            device=torch.device("cpu") if device is None else device,
            **fit_kwargs,
        )
        # convert the trained head to numpy and use it for predict()
        clf.to("cpu")
        self.set_head(MLPHead.from_torch(clf, classes=classes))
        return self

    # ------------------------------------------------------------------ saving
    def save(self, path, include_backbone=True):
        """save the model (backbone file, head, and settings) as a single file

        The file is a zip archive containing `config.json`, `head.npz` and the backbone's model
        file. Backbones that cannot be saved (such as `CallableBackbone`) are not stored: pass
        `include_backbone=False` and provide `backbone=` to `load()`.

        Args:
            path: file path to write, e.g. "my_model.opso"
            include_backbone: if False, only the head and settings are saved
        """
        # the settings needed to rebuild the model (the preprocessor is stored as a dict)
        config = dict(
            format=BUNDLE_FORMAT,
            format_version=BUNDLE_VERSION,
            opensoundscape_version=opensoundscape.__version__,
            sample_rate=self.sample_rate,
            sample_duration=self.sample_duration,
            backbone_classes=_jsonable(self._backbone_classes),
            class_outputs_key=self.class_outputs_key,
            embedding_outputs_key=self.embedding_outputs_key,
            preprocessor=self.preprocessor.to_dict(),
            use_head=self.use_head,
            head_classes=None if self._head is None else _jsonable(self._head.classes),
            backbone=None,
        )
        # ask the backbone for its settings and model file, unless the user opted out
        backbone_bytes = None
        if include_backbone:
            backbone_config, backbone_bytes = self.backbone.to_bundle()
            config["backbone"] = dict(
                type=self.backbone.type_name,
                config=backbone_config,
                file="backbone.bin",
            )
        # write config, backbone file and head weights into one zip file
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(
                "config.json", json.dumps(config, indent=2, cls=NumpyTypeEncoder)
            )
            if backbone_bytes is not None:
                z.writestr("backbone.bin", backbone_bytes)
            if self._head is not None:
                buf = io.BytesIO()
                np.savez(buf, **self._head.to_arrays())
                z.writestr("head.npz", buf.getvalue())

    @classmethod
    def load(cls, path, backbone=None):
        """load a model saved with `save()`

        Args:
            path: file saved by `save()`
            backbone: a Backbone to use instead of the one stored in the file (required if
                the model was saved with include_backbone=False)

        Returns:
            the loaded model (of the class this method is called on)
        """
        # raise an error unless the file is a zip archive written by save()
        try:
            archive = zipfile.ZipFile(path)
        except zipfile.BadZipFile as exc:
            raise ValueError(f"{path} is not a saved FrozenBackboneClassifier") from exc
        with archive as z:
            if "config.json" not in z.namelist():
                raise ValueError(f"{path} is not a saved FrozenBackboneClassifier")
            config = json.loads(z.read("config.json"), cls=NumpyTypeDecoder)
            # refuse files of another format, or from a newer version of this package
            if config.get("format") != BUNDLE_FORMAT:
                raise ValueError(f"{path} is not a saved FrozenBackboneClassifier")
            if config["format_version"] > BUNDLE_VERSION:
                raise ValueError(
                    f"model file version {config['format_version']} is newer than this "
                    f"version of OpenSoundscape supports ({BUNDLE_VERSION})"
                )
            # warn (only) if the file was written by a different version of opensoundscape
            if config["opensoundscape_version"] != opensoundscape.__version__:
                warnings.warn(
                    f"Model was saved with OpenSoundscape version "
                    f"{config['opensoundscape_version']}, but you are using "
                    f"{opensoundscape.__version__}."
                )
            # re-create the backbone from the stored file unless one was provided
            if backbone is None:
                spec = config["backbone"]
                if spec is None:
                    raise ValueError(
                        "this model file does not include its backbone; pass `backbone=`"
                    )
                backbone = BACKBONE_TYPES[spec["type"]].from_bundle(
                    spec["config"], z.read(spec["file"])
                )
            # re-create the head, if one was saved
            head = None
            if "head.npz" in z.namelist():
                with np.load(io.BytesIO(z.read("head.npz")), allow_pickle=False) as f:
                    arrays = {k: f[k] for k in f.files}
                head = MLPHead.from_arrays(arrays, classes=config["head_classes"])

        # build the model from the stored settings (bypassing subclasses' __init__, which take
        # different arguments)
        model = cls.__new__(cls)
        FrozenBackboneClassifier.__init__(
            model,
            backbone=backbone,
            sample_rate=config["sample_rate"],
            sample_duration=config["sample_duration"],
            classes=config["backbone_classes"],
            class_outputs_key=config["class_outputs_key"],
            embedding_outputs_key=config["embedding_outputs_key"],
            preprocessor=Preprocessor.from_dict(config["preprocessor"]),
        )
        if head is not None:
            model.set_head(head, use=config["use_head"])
        return model


def _jsonable(classes):
    """class names as a list of plain python values that can be written to json

    Args:
        classes: list of class names (possibly numpy values), or None

    Returns:
        list, or None if classes is None
    """
    if classes is None:
        return None
    return [c.item() if hasattr(c, "item") else c for c in classes]


def _read_onnx_metadata(meta, **given):
    """fill in model settings that were not given from ONNX custom metadata

    Args:
        meta: dict of strings stored in the ONNX file
        **given: settings the user provided explicitly (these take precedence); any of
            sample_rate, sample_duration, classes, class_outputs_key, embedding_outputs_key

    Returns:
        dict with those five settings

    Raises:
        ValueError if sample_rate, sample_duration or classes are neither given nor in meta
    """
    values = dict(given)
    missing = []
    # required settings are stored as strings: parse them into numbers / a list
    parsers = dict(sample_rate=int, sample_duration=float, classes=json.loads)
    for key, parse in parsers.items():
        if values.get(key) is None:
            try:
                values[key] = parse(meta[key])
            except Exception:
                missing.append(key)
    # the output names are optional
    for key in ("class_outputs_key", "embedding_outputs_key"):
        if values.get(key) is None:
            values[key] = meta.get(key)
    # tell the user which required settings they need to provide
    if missing:
        raise ValueError(
            f"ONNX model metadata is missing required model information: {missing}. "
            "Please provide these arguments when initializing the model."
        )
    return values


class ONNXModel(FrozenBackboneClassifier):
    """Run a model exported to ONNX (requires onnxruntime: `pip install opensoundscape[onnx]`)

    A `FrozenBackboneClassifier` with an `ONNXBackbone`. Models exported by OpenSoundscape
    (`SpectrogramClassifier.save_onnx()`) store their settings in the file, so
    `ONNXModel("model.onnx")` is enough; for other ONNX models pass the arguments.

    The backbone is frozen. To classify your own classes with an ONNX embedding model, train a
    head with `fit_head()` and save the model.

    Args:
        onnx_model_path: path to an ONNX file, its bytes, or an onnxruntime InferenceSession
        sample_rate: sample rate (Hz) the model expects. If None, read from model metadata
        sample_duration: clip length (seconds) the model expects. If None, read from metadata
        classes: names of the class outputs. If None, read from metadata
        class_outputs_key: name of the model output with class logits (default: from metadata)
        embedding_outputs_key: name of the output with embeddings (default: from metadata)
        execution_providers: onnxruntime providers, e.g. ("CUDAExecutionProvider",
            "CPUExecutionProvider")
        add_channel_dim: whether the model expects input shape (batch, 1, samples) [default] or
            (batch, samples)
        **kwargs: other `FrozenBackboneClassifier` arguments (preprocessor=...)
    """

    def __init__(
        self,
        onnx_model_path,
        sample_rate=None,
        sample_duration=None,
        classes=None,
        class_outputs_key=None,
        embedding_outputs_key=None,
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
            class_outputs_key=class_outputs_key,
            embedding_outputs_key=embedding_outputs_key,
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
            class_outputs_key="classifier",
            embedding_outputs_key="embedding",
            execution_providers=execution_providers,
        )


class LiteRTModel(FrozenBackboneClassifier):
    """Run a TFLite / LiteRT model (requires ai-edge-litert: `pip install opensoundscape[tflite]`)

    A `FrozenBackboneClassifier` with a `LiteRTBackbone`, for example Perch v2 or BirdNET exported
    to TFLite.

    Args:
        model_path: path to a .tflite file (or its bytes)
        sample_rate: sample rate (Hz) the model expects
        sample_duration: clip length (seconds) the model expects
        classes: names of the model's class outputs (optional)
        class_outputs_key: name of the signature output with class logits
        embedding_outputs_key: name of the signature output with embeddings
        num_threads: CPU threads used by the interpreter
        signature, input_name, max_batch_size: see `LiteRTBackbone`
        **kwargs: other `FrozenBackboneClassifier` arguments (preprocessor=...)
    """

    def __init__(
        self,
        model_path,
        sample_rate,
        sample_duration,
        classes=None,
        class_outputs_key=None,
        embedding_outputs_key=None,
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
            class_outputs_key=class_outputs_key,
            embedding_outputs_key=embedding_outputs_key,
            **kwargs,
        )
