"""Machine learning with OpenSoundscape (advanced API namespace)

The classes and functions listed in `__all__` are re-exported here for convenience;
the submodules (`cnn`, `cnn_architectures`, `datasets`, `dataloaders`, `loss`, `cam`,
`shallow_classifier`, `song_space`, `lightning`, `onnx_model`, `export`, `sampling`,
`schedulers`, `utils`) are also public and can be imported directly, e.g.
`from opensoundscape.ml.cnn_architectures import resnet18`.

Submodules are imported lazily on first attribute access, so
`import opensoundscape.ml` is cheap and importing it has no global side effects.
"""

import importlib
from typing import TYPE_CHECKING

# Static analyzers can't follow the lazy `__getattr__` below; show them ordinary
# imports. Never executed at runtime. Keep in sync with _EXPORTS and _SUBMODULES
# (tests/test_public_api.py checks this).
if TYPE_CHECKING:
    from . import (
        cam,
        cnn,
        cnn_architectures,
        dataloaders,
        datasets,
        export,
        lightning,
        loss,
        onnx_model,
        sampling,
        schedulers,
        shallow_classifier,
        song_space,
        utils,
    )
    from .cnn import SpectrogramClassifier, CNN, load_model
    from .datasets import AudioFileDataset
    from .dataloaders import SafeAudioDataloader
    from .lightning import LightningSpectrogramModule
    from .shallow_classifier import MLPClassifier
    from .song_space import SongSpace
    from .onnx_model import ONNXModel

# re-exported names -> submodule that defines them
_EXPORTS = {
    "SpectrogramClassifier": "cnn",
    "CNN": "cnn",
    "load_model": "cnn",
    "AudioFileDataset": "datasets",
    "SafeAudioDataloader": "dataloaders",
    "LightningSpectrogramModule": "lightning",
    "MLPClassifier": "shallow_classifier",
    "SongSpace": "song_space",
    "ONNXModel": "onnx_model",
}

_SUBMODULES = [
    "cam",
    "cnn",
    "cnn_architectures",
    "dataloaders",
    "datasets",
    "export",
    "lightning",
    "loss",
    "onnx_model",
    "sampling",
    "schedulers",
    "shallow_classifier",
    "song_space",
    "utils",
]

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    if name in _EXPORTS:
        value = getattr(importlib.import_module(f"{__name__}.{_EXPORTS[name]}"), name)
        globals()[name] = value  # cache so __getattr__ isn't called again
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(__all__) | set(_SUBMODULES))
