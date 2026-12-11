"""Core data containers (advanced API namespace; provisional)

Array-based containers for the data that OpenSoundscape processes, with conversion to
pandas DataFrames at the edges:

 - `Clips`: time spans of audio files (the successor of `clip_df`)
 - `Scores`: per-clip (or per-frame) scores or labels for classes
 - `Features`: per-clip feature arrays (embeddings, spectrograms, hand-crafted features, ...)
 - `Events`: labeled time-frequency boxes (annotations and detections)

See docs/v1_architecture.md for the design.
"""

from opensoundscape.data.arrays import Features, Scores
from opensoundscape.data.clips import Clips
from opensoundscape.data.events import Events

__all__ = ["Clips", "Scores", "Features", "Events"]
