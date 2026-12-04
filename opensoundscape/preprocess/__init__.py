"""Audio and spectrogram preprocessing (advanced API namespace)

The names listed in `__all__` are re-exported here for convenience; the submodules
(`actions`, `action_functions`, `preprocessors`, `overlay`, `img_augment`,
`tensor_augment`, `utils`) are also public and can be imported directly, e.g.
`from opensoundscape.preprocess.preprocessors import SpectrogramPreprocessor`.
"""

import importlib
from typing import TYPE_CHECKING

# Static analyzers can't follow the lazy `__getattr__` below; show them ordinary
# imports. Never executed at runtime. Keep in sync with _EXPORTS and _SUBMODULES
# (tests/test_public_api.py checks this).
if TYPE_CHECKING:
    from . import (
        action_functions,
        actions,
        img_augment,
        overlay,
        preprocessors,
        tensor_augment,
        utils,
    )
    from .actions import Action
    from .preprocessors import AudioPreprocessor, SpectrogramPreprocessor
    from .utils import show_tensor, show_tensor_grid

_EXPORTS = {
    "Action": "actions",
    "AudioPreprocessor": "preprocessors",
    "SpectrogramPreprocessor": "preprocessors",
    "show_tensor": "utils",
    "show_tensor_grid": "utils",
}

_SUBMODULES = [
    "action_functions",
    "actions",
    "img_augment",
    "overlay",
    "preprocessors",
    "tensor_augment",
    "utils",
]

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    if name in _EXPORTS:
        value = getattr(importlib.import_module(f"{__name__}.{_EXPORTS[name]}"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(__all__) | set(_SUBMODULES))
