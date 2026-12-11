"""Frozen backbones: models that map batches of audio waveforms to named output arrays

A backbone is any object that is called with a float32 array of audio clips with shape
(n_clips, n_samples) and returns a dictionary of numpy arrays, one per named output, each with
n_clips as its first dimension (for example `{"embedding": (n, d), "logits": (n, n_classes)}`).
Backbones are not trainable and need no deep learning framework in this package: ONNX models
run with onnxruntime and TFLite / LiteRT models with ai-edge-litert.

To use a model from any other framework, wrap a function with `CallableBackbone` or
subclass `Backbone`.
"""

import os
import shutil
import warnings

import numpy as np


class Backbone:
    """Base class of frozen backbones

    Subclasses implement `forward()` (batch of waveforms -> dict of arrays) and set
    `output_names`. To be saved in a model package, they also implement `save_files()`,
    `get_config()` and `from_files()`, and are registered with `register_backbone`.

    Attributes:
        output_names: list of names of the arrays returned by `forward`
        max_batch_size: if not None, larger batches are split into chunks of this size
            (for models compiled with a fixed or limited batch size)
        kind: name under which the class is registered; saved in model packages
    """

    output_names = ()
    max_batch_size = None
    kind = None

    def forward(self, waveforms):
        """run the model on one batch (implemented by subclasses)

        Args:
            waveforms: float32 array with shape (n_clips, n_samples)

        Returns:
            dict of output name -> array with n_clips as the first dimension
        """
        raise NotImplementedError

    def __call__(self, waveforms, outputs=None):
        """run the backbone

        Args:
            waveforms: array with shape (n_clips, n_samples)
            outputs: names of outputs to return; None returns all

        Returns:
            dict of output name -> numpy array with n_clips as the first dimension
        """
        waveforms = np.asarray(waveforms, dtype=np.float32)
        n = len(waveforms)
        # run the model in batches of at most max_batch_size clips
        step = self.max_batch_size or max(n, 1)
        chunks = [self.forward(waveforms[i : i + step]) for i in range(0, n, step)]
        if len(chunks) == 0:  # no clips
            return {}
        # select the requested outputs (default: all), raising an error for unknown names
        keys = chunks[0].keys() if outputs is None else outputs
        missing = [k for k in keys if k not in chunks[0]]
        if missing:
            raise KeyError(
                f"Requested outputs {missing} not found in backbone outputs "
                f"{list(chunks[0].keys())}"
            )
        # join the batches back together, one array per output
        return {k: np.concatenate([np.asarray(c[k]) for c in chunks]) for k in keys}

    # --- saving in a model package ---------------------------------------------------
    def save_files(self, directory):
        """copy the model file(s) of this backbone into a directory (implemented by subclasses)

        Args:
            directory: existing directory to write to

        Returns:
            list of the names (relative to `directory`) of the files written
        """
        raise NotImplementedError(
            f"{type(self).__name__} cannot be saved in a model package. Save the model with "
            "`include_backbone=False` and pass `backbone=` when loading it instead."
        )

    def get_config(self):
        """the settings needed to re-create this backbone from its files, as a JSON-friendly dict"""
        raise NotImplementedError

    @classmethod
    def from_files(cls, directory, files, config):
        """re-create a backbone from files written by `save_files()`

        Args:
            directory: directory containing the files
            files: the list of file names returned by `save_files()`
            config: the dict returned by `get_config()`
        """
        raise NotImplementedError


class CallableBackbone(Backbone):
    """wrap a function (or any callable) as a backbone

    Args:
        fn: function that takes a float32 array of shape (n_clips, n_samples) and returns
            a dict of arrays, or a single array (named by `output_names[0]`)
        output_names: names of outputs. Required if fn returns an array; if None and fn returns a
            dict, names are read from the first call.
        max_batch_size: split larger batches into chunks of this size
    """

    def __init__(self, fn, output_names=None, max_batch_size=None):
        self.fn = fn
        self.output_names = list(output_names) if output_names is not None else []
        self.max_batch_size = max_batch_size

    def forward(self, waveforms):
        """call the wrapped function and return its outputs as a dict of arrays"""
        out = self.fn(waveforms)
        # a function that returns a single array gets that array named by output_names
        if not isinstance(out, dict):
            if len(self.output_names) != 1:
                raise ValueError(
                    "fn returned an array, so `output_names` must contain exactly one name"
                )
            out = {self.output_names[0]: out}
        # learn the output names from the first result if they were not given
        if not self.output_names:
            self.output_names = list(out.keys())
        return out


class ONNXBackbone(Backbone):
    """run an ONNX model with onnxruntime (`pip install opensoundscape[onnx]`)

    The model must take audio waveforms as its first input. Models exported with
    `SpectrogramClassifier.save_onnx()` include preprocessing (spectrogram creation) in the
    graph, so they take raw audio samples.

    Args:
        model: path to an .onnx file, the bytes of an ONNX file, or an onnxruntime
            InferenceSession
        providers: onnxruntime execution providers, e.g. ("CPUExecutionProvider",) or
            ("CUDAExecutionProvider", "CPUExecutionProvider")
        add_channel_dim: if True, waveforms are passed with shape (n_clips, 1, n_samples);
            if False, (n_clips, n_samples)
        max_batch_size: split larger batches into chunks of this size (None for no limit)
    """

    kind = "onnx"

    def __init__(
        self,
        model,
        providers=("CPUExecutionProvider",),
        add_channel_dim=True,
        max_batch_size=None,
    ):
        # onnxruntime is optional: give an installation hint if it is missing
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required to run ONNX models. Install it with "
                "`pip install onnxruntime` or `pip install opensoundscape[onnx]`."
            ) from exc

        self.providers = tuple(providers)
        self._model_bytes = None
        self._model_path = None
        # create the inference session from a ready session, the bytes of a model, or a file path
        if isinstance(model, ort.InferenceSession):
            self.session = model
        elif isinstance(model, (bytes, bytearray)):
            self._model_bytes = bytes(model)
            self.session = ort.InferenceSession(
                self._model_bytes, providers=self.providers
            )
        else:
            self._model_path = str(model)
            self.session = ort.InferenceSession(
                self._model_path, providers=self.providers
            )
        self.add_channel_dim = add_channel_dim
        self.max_batch_size = max_batch_size
        # read the names of the model's input (the waveforms) and outputs from the model
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    @property
    def metadata(self):
        """dictionary of custom metadata stored in the ONNX file (strings)

        Models exported by OpenSoundscape store sample_rate, sample_duration, classes,
        class_outputs_key and embedding_outputs_key here.
        """
        return dict(self.session.get_modelmeta().custom_metadata_map)

    def forward(self, waveforms):
        """run the ONNX model on a batch of waveforms; returns {output name: array}"""
        # add a channel axis if the model expects (batch, channel, samples)
        x = waveforms[:, np.newaxis, :] if self.add_channel_dim else waveforms
        outs = self.session.run(None, {self.input_name: x})
        return dict(zip(self.output_names, outs))

    def save_files(self, directory):
        """copy the ONNX file into `directory` (written as "model.onnx" if created from bytes)"""
        return _copy_model_file(
            self._model_path, self._model_bytes, directory, "model.onnx"
        )

    def get_config(self):
        """settings that, with the model file, re-create this backbone"""
        return dict(
            providers=list(self.providers),
            add_channel_dim=self.add_channel_dim,
            max_batch_size=self.max_batch_size,
        )

    @classmethod
    def from_files(cls, directory, files, config):
        """re-create from files written by `save_files()` (the file is opened in place)"""
        return cls(os.path.join(directory, files[0]), **config)


class LiteRTBackbone(Backbone):
    """run a TFLite / LiteRT model with ai-edge-litert (`pip install ai-edge-litert`)

    Inputs are passed through the model's signature runner (default "serving_default"),
    so the model must have a signature with an audio input. The batch size is set by
    `max_batch_size`: models with a fixed batch dimension of 1 (common for exported
    models) are run one clip at a time.

    Args:
        model: path to a .tflite file or the bytes of one
        num_threads: number of CPU threads for inference
        signature: name of the signature to run
        input_name: name of the input tensor in the signature (default: the first)
        max_batch_size: maximum clips per call to the interpreter [default: 1]
    """

    kind = "litert"

    def __init__(
        self,
        model,
        num_threads=1,
        signature="serving_default",
        input_name=None,
        max_batch_size=1,
    ):
        # ai-edge-litert is optional: give an installation hint if it is missing
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError as exc:
            raise ImportError(
                "ai-edge-litert is required to run TFLite models. Install it with "
                "`pip install ai-edge-litert` or `pip install opensoundscape[tflite]`."
            ) from exc

        self.num_threads = num_threads
        self.signature = signature
        self._model_bytes = None
        self._model_path = None
        # create the interpreter from the bytes of a model or from a file path
        if isinstance(model, (bytes, bytearray)):
            self._model_bytes = bytes(model)
            self.interpreter = Interpreter(
                model_content=self._model_bytes, num_threads=num_threads
            )
        else:
            self._model_path = str(model)
            self.interpreter = Interpreter(
                model_path=self._model_path, num_threads=num_threads
            )
        # prepare the interpreter and get a runner for the requested signature
        self.interpreter.allocate_tensors()
        self._runner = self.interpreter.get_signature_runner(signature)
        # read the signature's input and output names, and the input data type, from the model
        sigs = self.interpreter.get_signature_list()[signature]
        self.input_name = input_name or sigs["inputs"][0]
        self.output_names = list(sigs["outputs"])
        self.input_dtype = self.interpreter.get_input_details()[0]["dtype"]
        self.max_batch_size = max_batch_size

    def forward(self, waveforms):
        """run the model on a batch of waveforms; returns {output name: array}"""
        outs = self._runner(**{self.input_name: waveforms.astype(self.input_dtype)})
        return {k: np.asarray(v) for k, v in outs.items()}

    def save_files(self, directory):
        """copy the .tflite file into `directory` (written as "model.tflite" if created from bytes)"""
        return _copy_model_file(
            self._model_path, self._model_bytes, directory, "model.tflite"
        )

    def get_config(self):
        """settings that, with the model file, re-create this backbone"""
        return dict(
            num_threads=self.num_threads,
            signature=self.signature,
            input_name=self.input_name,
            max_batch_size=self.max_batch_size,
        )

    @classmethod
    def from_files(cls, directory, files, config):
        """re-create from files written by `save_files()` (the file is opened in place)"""
        return cls(os.path.join(directory, files[0]), **config)


def _copy_model_file(path, model_bytes, directory, default_name):
    """write a backbone's model file into a directory

    Args:
        path: path of the model file, or None if the backbone was created from bytes
        model_bytes: the bytes of the model file (used if there is no path)
        directory: directory to write to
        default_name: file name to use when writing bytes

    Returns:
        list with the name of the file written (the original file name is kept when copying)
    """
    # copy the original file, keeping its name
    if path is not None:
        name = os.path.basename(path)
        shutil.copyfile(path, os.path.join(directory, name))
    # no file on disk (created from bytes): write the bytes
    elif model_bytes is not None:
        name = default_name
        with open(os.path.join(directory, name), "wb") as f:
            f.write(model_bytes)
    else:
        raise ValueError(
            "this backbone was created from an object that has no model file to save "
            "(e.g. an onnxruntime InferenceSession). Create it from a path or bytes."
        )
    return [name]


BACKBONE_KINDS = {cls.kind: cls for cls in (ONNXBackbone, LiteRTBackbone)}
"""backbone classes that can be saved in and loaded from model packages, by kind"""


def register_backbone(cls):
    """class decorator: allow models using this Backbone subclass to be saved and loaded

    The class must define a unique `kind` string and implement `save_files()`, `get_config()`
    and `from_files()`. Packages that define their own backbones (such as the bioacoustics
    model zoo) use this so that `model.save()` stores the backbone's files and `load()` can
    re-create it.

    Example:
    ```python
    @register_backbone
    class MyBackbone(Backbone):
        kind = "my_package.my_backbone"
        ...
    ```

    Args:
        cls: the Backbone subclass

    Returns:
        the same class (so that this can be used as a decorator)
    """
    # the kind is how a saved model says which class to re-create
    if not cls.kind:
        raise ValueError("a registered Backbone class must define `kind`")
    # warn if this replaces a different class registered under the same kind
    existing = BACKBONE_KINDS.get(cls.kind)
    if existing is not None and existing is not cls:
        warnings.warn(f"replacing the registered backbone kind {cls.kind!r}")
    BACKBONE_KINDS[cls.kind] = cls
    return cls
