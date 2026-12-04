"""Deprecated import path: this module moved to `opensoundscape.ml._base_model` (private).

Kept so that old imports and old pickled models keep working."""

from opensoundscape._deprecation import alias_module

alias_module("opensoundscape.ml.base_model", "opensoundscape.ml._base_model")
