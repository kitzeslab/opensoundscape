"""Frozen backbones: models that map batches of audio waveforms to named output arrays

A backbone is any object that is called with a float32 array of audio clips with shape
(n_clips, n_samples) and returns a dictionary of numpy arrays, one per named output, each with
n_clips as its first dimension (for example `{"embedding": (n, d), "logits": (n, n_classes)}`).
Backbones are not trainable and need no deep learning framework in this package: ONNX models
run with onnxruntime and TFLite / LiteRT models with ai-edge-litert.

To use a model from any other framework, wrap a function with `CallableBackbone` or
subclass `Backbone`.
"""

import warnings

import numpy as np


class Backbone:
    """Base class of frozen backbones

    Subclasses implement `forward()` (batch of waveforms -> dict of arrays) and set
    `output_names`. To be saved inside a model bundle, they also implement `to_bundle()`
    and `from_bundle()` and are registered in `BACKBONE_TYPES`.

    Attributes:
        output_names: list of names of the arrays returned by `forward`
        max_batch_size: if not None, larger batches are split into chunks of this size
            (for models compiled with a fixed or limited batch size)
    """

    output_names = ()
    max_batch_size = None
    type_name = None  # key used in saved bundles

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

    # --- saving inside a model bundle -------------------------------------------------
    def to_bundle(self):
        """describe this backbone for storing in a saved model (implemented by subclasses)

        Returns:
            tuple `(config, model_bytes)`: a JSON-friendly dict of the settings needed to
            re-create the backbone, and the bytes of the model file (or None)
        """
        raise NotImplementedError(
            f"{type(self).__name__} cannot be saved in a model bundle. Pass "
            "`backbone=` when loading the model instead."
        )

    @classmethod
    def from_bundle(cls, config, model_bytes):
        """re-create a backbone from the values returned by `to_bundle()`"""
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

    type_name = "onnx"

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

    def to_bundle(self):
        """settings and model file bytes for storing this backbone in a saved model"""
        # read the model file if we do not already have its bytes
        if self._model_bytes is None:
            path = getattr(self, "_model_path", None)
            if path is None:
                raise ValueError(
                    "This ONNXBackbone was created from an InferenceSession, whose model file "
                    "is not available to save. Create it from a path or bytes."
                )
            with open(path, "rb") as f:
                self._model_bytes = f.read()
        config = dict(
            providers=list(self.providers),
            add_channel_dim=self.add_channel_dim,
            max_batch_size=self.max_batch_size,
        )
        return config, self._model_bytes

    @classmethod
    def from_bundle(cls, config, model_bytes):
        """re-create from the values returned by `to_bundle()`"""
        return cls(model_bytes, **config)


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

    type_name = "litert"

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

    def to_bundle(self):
        """settings and model file bytes for storing this backbone in a saved model"""
        # read the model file if we do not already have its bytes
        if self._model_bytes is None:
            with open(self._model_path, "rb") as f:
                self._model_bytes = f.read()
        config = dict(
            num_threads=self.num_threads,
            signature=self.signature,
            input_name=self.input_name,
            max_batch_size=self.max_batch_size,
        )
        return config, self._model_bytes

    @classmethod
    def from_bundle(cls, config, model_bytes):
        """re-create from the values returned by `to_bundle()`"""
        return cls(model_bytes, **config)


BACKBONE_TYPES = {cls.type_name: cls for cls in (ONNXBackbone, LiteRTBackbone)}
"""backbone classes that can be saved in and loaded from model bundles, by type name"""


def register_backbone_type(cls):
    """class decorator: allow models using this Backbone subclass to be saved and loaded

    The class must define a unique `type_name` string and implement `to_bundle()` and
    `from_bundle()`. Packages that define their own backbones (such as the bioacoustics model
    zoo) use this so that `model.save()` embeds the backbone file and
    `FrozenBackboneClassifier.load()` can recreate it.

    Example:
    ```python
    @register_backbone_type
    class MyBackbone(Backbone):
        type_name = "my_package.my_backbone"
        ...
    ```

    Args:
        cls: the Backbone subclass

    Returns:
        the same class (so that this can be used as a decorator)
    """
    # the type name is how a saved model says which class to re-create
    if not cls.type_name:
        raise ValueError("a registered Backbone class must define `type_name`")
    # warn if this replaces a different class registered under the same name
    existing = BACKBONE_TYPES.get(cls.type_name)
    if existing is not None and existing is not cls:
        warnings.warn(f"replacing the registered backbone type {cls.type_name!r}")
    BACKBONE_TYPES[cls.type_name] = cls
    return cls
