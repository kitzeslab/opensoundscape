"""Deprecated import path: this module moved to `opensoundscape.preprocess._io` (private).

Kept so that old imports and old pickled models keep working."""

from opensoundscape._deprecation import alias_module

alias_module("opensoundscape.preprocess.io", "opensoundscape.preprocess._io")
