"""Scores and Features: per-clip arrays of model outputs or features"""

import numpy as np
import pandas as pd

from opensoundscape.data.clips import Clips


class _ClipArray:
    """base class: a `Clips` object and an array with one entry (first axis) per clip"""

    def __init__(self, clips, values):
        if not isinstance(clips, Clips):
            raise TypeError(f"clips must be a Clips object, got {type(clips).__name__}")
        values = np.asarray(values)
        if values.ndim < 2:
            raise ValueError("values must have at least 2 dimensions (clips, ...)")
        if values.shape[0] != len(clips):
            raise ValueError(
                f"values has {values.shape[0]} rows but there are {len(clips)} clips"
            )
        self.clips = clips
        self.values = values

    @property
    def shape(self):
        return self.values.shape

    def __len__(self):
        return len(self.clips)

    def to_numpy(self):
        """the array of values, with shape (n_clips, ...)"""
        return self.values

    def _columns(self):
        raise NotImplementedError

    def to_pandas(self):
        """DataFrame indexed by `(file, start_time, end_time)` (only for 2-dimensional values)"""
        if self.values.ndim != 2:
            raise ValueError(
                f"only 2-dimensional values can be converted to a DataFrame; this has shape "
                f"{self.values.shape}. Use .to_numpy()."
            )
        return pd.DataFrame(
            self.values, index=self.clips.to_index(), columns=self._columns()
        )


class Scores(_ClipArray):
    """Scores (or labels) for each clip and class

    Args:
        clips: `Clips`
        values: array with shape `(n_clips, n_classes)`, or `(n_clips, n_frames, n_classes)` for
            frame-level outputs of models that score time frames within each clip
        classes: list of class names, one per entry of the last axis
        frame_hop: for frame-level values, the time (seconds) between frames

    Example:
    ```python
    scores = Scores.from_pandas(model.predict(files))   # DataFrame with a (file, start, end) index
    scores.to_pandas()
    ```
    """

    def __init__(self, clips, values, classes, frame_hop=None):
        super().__init__(clips, values)
        if self.values.ndim not in (2, 3):
            raise ValueError(
                "Scores values must have shape (n_clips, [n_frames,] n_classes)"
            )
        self.classes = list(classes)
        if len(self.classes) != self.values.shape[-1]:
            raise ValueError(
                f"{len(self.classes)} classes but values have {self.values.shape[-1]} on the last axis"
            )
        self.frame_hop = frame_hop

    def _columns(self):
        return self.classes

    @classmethod
    def from_pandas(cls, df):
        """create from a DataFrame with a `(file, start_time, end_time)` index (one column per class)"""
        return cls(Clips.from_index(df), df.to_numpy(), list(df.columns))

    def __getitem__(self, key):
        """a slice, integer array or boolean mask of clips gives a new Scores"""
        return Scores(self.clips[key], self.values[key], self.classes, self.frame_hop)

    def __repr__(self):
        return f"<Scores(shape={self.shape}, classes={len(self.classes)})>"


class Features(_ClipArray):
    """Features of each clip: any per-clip array

    Deep embeddings `(n_clips, d)`, spatial embeddings `(n_clips, 16, 4, 1536)`, spectrograms
    `(n_clips, 500, 128)`, or hand-crafted (non-deep-learning) features such as spectral
    centroids; anything with one entry per clip along the first axis.

    Args:
        clips: `Clips`
        values: array with shape `(n_clips, ...)`
        columns: optional names of the features for 2-dimensional values
        axis_names: optional names of the axes after the clip axis, e.g. ("time", "frequency")
    """

    def __init__(self, clips, values, columns=None, axis_names=None):
        super().__init__(clips, values)
        if columns is not None:
            columns = list(columns)
            if self.values.ndim != 2 or len(columns) != self.values.shape[1]:
                raise ValueError("columns must have one name per feature of 2-d values")
        self.columns = columns
        if axis_names is not None and len(axis_names) != self.values.ndim - 1:
            raise ValueError(
                "axis_names must have one name per axis after the clip axis"
            )
        self.axis_names = None if axis_names is None else tuple(axis_names)

    def _columns(self):
        return self.columns

    @classmethod
    def from_pandas(cls, df):
        """create from a DataFrame with a `(file, start_time, end_time)` index"""
        columns = (
            list(df.columns) if not isinstance(df.columns, pd.RangeIndex) else None
        )
        return cls(Clips.from_index(df), df.to_numpy(), columns=columns)

    def __getitem__(self, key):
        return Features(
            self.clips[key], self.values[key], self.columns, self.axis_names
        )

    def __repr__(self):
        return f"<Features(shape={self.shape})>"
