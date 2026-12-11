"""Scores and Features: per-clip arrays of model outputs or features"""

import numpy as np
import pandas as pd

from opensoundscape.data.clips import Clips


class _ClipArray:
    """base class: a `Clips` object and an array with one entry (first axis) per clip"""

    def __init__(self, clips, values):
        # check that the inputs fit together: Clips object, an array with a clip axis and
        # features/classes, and one row of values per clip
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
        """shape of the values array: (n_clips, ...)"""
        return self.values.shape

    def __len__(self):
        """number of clips"""
        return len(self.clips)

    def to_numpy(self):
        """the array of values, with shape (n_clips, ...)"""
        return self.values

    def _columns(self):
        """names of the columns of `to_pandas()`; defined by subclasses"""
        raise NotImplementedError

    def to_pandas(self):
        """convert to a DataFrame indexed by `(file, start_time, end_time)`

        Returns:
            DataFrame with one row per clip and one column per class/feature

        Raises:
            ValueError if the values have more than 2 dimensions (use `to_numpy()`)
        """
        # only (clips x columns) tables can be represented as a DataFrame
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
        # values are (clips, classes) or (clips, frames, classes)
        if self.values.ndim not in (2, 3):
            raise ValueError(
                "Scores values must have shape (n_clips, [n_frames,] n_classes)"
            )
        # one class name per entry of the last axis
        self.classes = list(classes)
        if len(self.classes) != self.values.shape[-1]:
            raise ValueError(
                f"{len(self.classes)} classes but values have {self.values.shape[-1]} on the last axis"
            )
        self.frame_hop = frame_hop

    def _columns(self):
        """the class names (columns of `to_pandas()`)"""
        return self.classes

    @classmethod
    def from_pandas(cls, df):
        """create Scores from a DataFrame

        Args:
            df: DataFrame with a `(file, start_time, end_time)` index and one column per class

        Returns:
            Scores
        """
        # the index defines the clips, the columns the classes
        return cls(Clips.from_index(df), df.to_numpy(), list(df.columns))

    def __getitem__(self, key):
        """select clips: a slice, integer array or boolean mask gives a new Scores"""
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
        # optional names for the features of a 2-d table
        if columns is not None:
            columns = list(columns)
            if self.values.ndim != 2 or len(columns) != self.values.shape[1]:
                raise ValueError("columns must have one name per feature of 2-d values")
        self.columns = columns
        # optional names for each axis after the clip axis
        if axis_names is not None and len(axis_names) != self.values.ndim - 1:
            raise ValueError(
                "axis_names must have one name per axis after the clip axis"
            )
        self.axis_names = None if axis_names is None else tuple(axis_names)

    def _columns(self):
        """the feature names (columns of `to_pandas()`), or None"""
        return self.columns

    @classmethod
    def from_pandas(cls, df):
        """create Features from a DataFrame

        Args:
            df: DataFrame with a `(file, start_time, end_time)` index and one column per feature

        Returns:
            Features (column names are kept unless the columns are just 0..n-1)
        """
        # keep column names only if they are meaningful (not the default integer range)
        columns = (
            list(df.columns) if not isinstance(df.columns, pd.RangeIndex) else None
        )
        return cls(Clips.from_index(df), df.to_numpy(), columns=columns)

    def __getitem__(self, key):
        """select clips: a slice, integer array or boolean mask gives a new Features"""
        return Features(
            self.clips[key], self.values[key], self.columns, self.axis_names
        )

    def __repr__(self):
        return f"<Features(shape={self.shape})>"
