"""Acoustic localization (advanced API namespace)

The names listed in `__all__` are re-exported here for convenience; the submodules
(`localization_algorithms`, `spatial_event`, `position_estimate`,
`synchronized_recorder_array`, `audiomoth_sync`) are also public.
"""

from .synchronized_recorder_array import SynchronizedRecorderArray
from .spatial_event import SpatialEvent, events_to_df, df_to_events
from .localization_algorithms import (
    localize,
    gillette_localize,
    soundfinder_localize,
    least_squares_localize,
    SPEED_OF_SOUND,
)
from .position_estimate import PositionEstimate

from . import audiomoth_sync

__all__ = [
    "SynchronizedRecorderArray",
    "SpatialEvent",
    "events_to_df",
    "df_to_events",
    "localize",
    "gillette_localize",
    "soundfinder_localize",
    "least_squares_localize",
    "SPEED_OF_SOUND",
    "PositionEstimate",
]
