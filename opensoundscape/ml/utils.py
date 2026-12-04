"""Public helpers for building datasets and dataloaders with `opensoundscape.ml`

Other helpers that used to live here are private (`opensoundscape.ml._utils`).
Accessing them through this module still works but emits a DeprecationWarning.
"""

from opensoundscape._deprecation import moved_names_getattr
from opensoundscape.ml._utils import (
    cas_dataloader,
    check_labels,
    collate_audio_samples_to_tensors,
)

__all__ = ["cas_dataloader", "check_labels", "collate_audio_samples_to_tensors"]

__getattr__ = moved_names_getattr(
    __name__,
    {
        name: "opensoundscape.ml._utils"
        for name in [
            "apply_activation_layer",
            "get_batch",
        ]
    },
)
