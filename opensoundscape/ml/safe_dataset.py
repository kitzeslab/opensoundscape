"""Deprecated import path: this module moved to `opensoundscape.ml._safe_dataset` (private).

Kept so that old imports and old pickled models keep working."""

from opensoundscape._deprecation import alias_module

alias_module("opensoundscape.ml.safe_dataset", "opensoundscape.ml._safe_dataset")
