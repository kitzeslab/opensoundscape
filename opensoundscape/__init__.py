"""OpenSoundscape: open source, scalable bioacoustic analysis in Python

API tiers
---------
1. **Public**: the names in ``opensoundscape.__all__`` (``opso.Audio``,
   ``opso.SpectrogramClassifier``, ...). These are the stable entry points that the
   documentation and tutorials focus on.
2. **Advanced**: modules you import explicitly, for example
   ``opensoundscape.signal_processing``, ``opensoundscape.metrics`` or
   ``opensoundscape.data_selection``, and the namespaces ``opensoundscape.ml``,
   ``opensoundscape.preprocess``, ``opensoundscape.localization`` and
   ``opensoundscape.annotations`` (also available as ``opso.ml``, etc.). Any name that
   does not start with an underscore and is defined in one of these modules is
   advanced API: it may change in a minor release, with a deprecation warning where
   practical.
3. **Private**: anything whose module or name starts with an underscore (for example
   ``opensoundscape.ml._utils``). No guarantees.

See the "API stability" page of the documentation for details.
"""

__version__ = "0.13.3"

import importlib as _importlib
import sys as _sys
import warnings as _warnings
from typing import TYPE_CHECKING as _TYPE_CHECKING

# --- Tier 1: public names -------------------------------------------------------
# The core (audio, spectrograms, annotations, RIBBIT, visualization) needs only
# numpy, scipy, pandas, soundfile, soxr and matplotlib. The names that need the machine
# learning stack (torch etc.; `pip install opensoundscape[ml]`) are imported lazily on
# first access, see `_LAZY_ML_NAMES` below.
from .audio import Audio
from .spectrogram import Spectrogram, MelSpectrogram
from .annotations import BoxedAnnotations, CategoricalLabels
from .inference import FrozenBackboneClassifier, ONNXModel
from .utils import set_seed
from .signal_processing import ribbit
from .sample_data import birds, birds_path
from .visualization import inspect, explore_features, explore_histogram

__all__ = [
    "Audio",
    "Spectrogram",
    "MelSpectrogram",
    "SpectrogramClassifier",
    "CNN",
    "load_model",
    "MLPClassifier",
    "SongSpace",
    "FrozenBackboneClassifier",
    "ONNXModel",
    "Action",
    "SpectrogramPreprocessor",
    "AudioPreprocessor",
    "BoxedAnnotations",
    "CategoricalLabels",
    "set_seed",
    "ribbit",
    "show_tensor",
    "birds",
    "birds_path",
    "inspect",
    "explore_features",
    "explore_histogram",
    "__version__",
]

# `opensoundscape.ribbit` used to be a module and is now the RIBBIT function (its code
# lives in `signal_processing`). Keep `from opensoundscape.ribbit import <name>` working
# through a forwarding stand-in in sys.modules; no real module file may exist at that
# path, or importing it would overwrite the `ribbit` function attribute above.
# Not supported: `opso.ribbit.<name>` and `import opensoundscape.ribbit as r`.
from ._deprecation import register_moved_module as _register_moved_module

_register_moved_module("opensoundscape.ribbit", "opensoundscape.signal_processing")

# --- Lazy / deprecated attribute access (PEP 562) -----------------------------------
# Submodules are no longer imported automatically. Python still sets
# `opensoundscape.<submodule>` as a side effect of any import of that submodule, so
# attribute access to an already-imported module works silently; the deprecation
# warnings below only fire for modules that happened not to be imported yet.

# advanced-API namespaces: lazy, no warning (reachable as opso.ml, etc.)
_NAMESPACES = ("annotations", "inference", "ml", "preprocess", "localization")

# Static analyzers (Pylance, mypy) can't follow the lazy `__getattr__` below, so show
# them the namespaces as ordinary imports. Never executed at runtime.
# Keep in sync with _NAMESPACES (tests/test_public_api.py checks this).
if _TYPE_CHECKING:
    from . import annotations, inference, ml, preprocess, localization
    from .ml.cnn import SpectrogramClassifier, CNN, load_model
    from .ml.shallow_classifier import MLPClassifier
    from .ml.song_space import SongSpace
    from .preprocess.actions import Action
    from .preprocess.preprocessors import SpectrogramPreprocessor, AudioPreprocessor
    from .preprocess.utils import show_tensor

# tier 1 names that require the machine learning dependencies (`opensoundscape[ml]`);
# imported on first access so that `import opensoundscape` works without torch
_LAZY_ML_NAMES = {
    "SpectrogramClassifier": "opensoundscape.ml.cnn",
    "CNN": "opensoundscape.ml.cnn",
    "load_model": "opensoundscape.ml.cnn",
    "MLPClassifier": "opensoundscape.ml.shallow_classifier",
    "SongSpace": "opensoundscape.ml.song_space",
    "Action": "opensoundscape.preprocess.actions",
    "SpectrogramPreprocessor": "opensoundscape.preprocess.preprocessors",
    "AudioPreprocessor": "opensoundscape.preprocess.preprocessors",
    "show_tensor": "opensoundscape.preprocess.utils",
}

# legacy attribute -> module that should be imported explicitly instead
_DEPRECATED_MODULES = {
    "audio": "opensoundscape.audio",
    "data_selection": "opensoundscape.data_selection",
    "logging": None,  # private now; no public replacement
    "metrics": "opensoundscape.metrics",
    "sample": "opensoundscape.sample",
    "sample_data": "opensoundscape.sample_data",
    "signal_processing": "opensoundscape.signal_processing",
    "spectrogram": "opensoundscape.spectrogram",
    "utils": "opensoundscape.utils",
    "vector_database": "opensoundscape.vector_database",
    "visualization": "opensoundscape.visualization",
    "cnn": "opensoundscape.ml.cnn",
    "cnn_architectures": "opensoundscape.ml.cnn_architectures",
    "shallow_classifier": "opensoundscape.ml.shallow_classifier",
    "song_space": "opensoundscape.ml.song_space",
    "preprocessors": "opensoundscape.preprocess.preprocessors",
    "actions": "opensoundscape.preprocess.actions",
}

# names that used to be tier 1 -> module they live in now
_DEPRECATED_NAMES = {
    "LightningSpectrogramModule": "opensoundscape.ml.lightning",
    "AudioFileDataset": "opensoundscape.ml.datasets",
    "AudioSample": "opensoundscape.sample",
    "show_tensor_grid": "opensoundscape.preprocess.utils",
    "annotate": "opensoundscape.visualization",
    "GetRecordingStartTimeError": "opensoundscape.data_selection",
    "select_files_in_date_range": "opensoundscape.data_selection",
    "select_files_in_time_range": "opensoundscape.data_selection",
    "SpatialEvent": "opensoundscape.localization",
    "SynchronizedRecorderArray": "opensoundscape.localization",
}


def _called_by_import_system():
    """True if the attribute lookup comes from `from opensoundscape import <module>`

    The import system probes `hasattr(package, "<module>")` before importing a
    submodule, which is a legitimate way to import an advanced-API module and must
    not warn. Direct attribute access (`opso.ribbit`) comes from user code.
    """
    caller = _sys._getframe(2)
    return caller.f_globals.get("__name__", "").startswith("importlib.")


def _import_ml(module_name, requested):
    """import a module that needs the ML dependencies, with a helpful error if missing"""
    try:
        return _importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name is not None and exc.name.split(".")[0] != "opensoundscape":
            raise ImportError(
                f"`{requested}` requires the machine learning dependencies, but the package "
                f"'{exc.name}' is not installed. Install them with "
                "`pip install opensoundscape[ml]`."
            ) from exc
        raise


def __getattr__(name):
    if name in _NAMESPACES:
        if name in ("ml", "preprocess"):
            return _import_ml(f"{__name__}.{name}", f"opensoundscape.{name}")
        return _importlib.import_module(f"{__name__}.{name}")
    if name in _LAZY_ML_NAMES:
        value = getattr(_import_ml(_LAZY_ML_NAMES[name], name), name)
        globals()[name] = value  # cache so that __getattr__ is not called again
        return value
    if name in _DEPRECATED_MODULES:
        target = _DEPRECATED_MODULES[name]
        module = _importlib.import_module(target or f"{__name__}._{name}")
        advice = (
            f"use `import {target}` instead"
            if target
            else "it is now private and has no public replacement"
        )
        if not _called_by_import_system():
            _warnings.warn(
                f"`opensoundscape.{name}` is no longer imported automatically; "
                f"{advice}.",
                DeprecationWarning,
                stacklevel=2,
            )
        return module
    if name in _DEPRECATED_NAMES:
        module_name = _DEPRECATED_NAMES[name]
        # `from opensoundscape import X` probes hasattr first, then fetches X: warn once
        if not _called_by_import_system():
            _warnings.warn(
                f"`opensoundscape.{name}` is no longer part of the top-level API; "
                f"use `from {module_name} import {name}` instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        return getattr(_importlib.import_module(module_name), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(__all__) | set(_NAMESPACES))
