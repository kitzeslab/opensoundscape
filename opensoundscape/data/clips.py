"""Clips: which time spans of which audio files were processed (the successor of `clip_df`)"""

import os

import numpy as np
import pandas as pd

INDEX_NAMES = ["file", "start_time", "end_time"]


class Clips:
    """A table of audio clips: time spans (start, end) of audio files

    This is the array-based counterpart of the `clip_df` of v0.13 (a DataFrame with a
    `(file, start_time, end_time)` MultiIndex). The file paths are stored once, and each clip
    refers to its file by an integer id, so millions of clips take little memory and
    operations such as selecting the clips of a file are fast.

    Clips are immutable by convention: indexing and `concat` return new objects.

    Args:
        file_ids: integer array, the position in `files` of each clip's file
        start: array of start times (seconds)
        end: array of end times (seconds)
        files: list of file paths (str or path-like), each file once

    Example:
    ```python
    clips = Clips.from_files(["a.wav", "b.wav"], clip_duration=5)   # like make_clip_df
    clips.to_index()          # (file, start_time, end_time) MultiIndex, as in v0.13
    clips[clips.file_paths == "a.wav"]   # boolean selection
    ```
    """

    __slots__ = ("file_ids", "start", "end", "files")

    def __init__(self, file_ids, start, end, files):
        self.file_ids = np.asarray(file_ids, dtype=np.int32)
        self.start = np.asarray(start, dtype=np.float64)
        self.end = np.asarray(end, dtype=np.float64)
        self.files = [os.fspath(f) for f in files]
        if not (self.file_ids.ndim == self.start.ndim == self.end.ndim == 1):
            raise ValueError("file_ids, start and end must be 1-dimensional")
        if not (len(self.file_ids) == len(self.start) == len(self.end)):
            raise ValueError("file_ids, start and end must have the same length")
        if len(self.file_ids) and (
            self.file_ids.min() < 0 or self.file_ids.max() >= len(self.files)
        ):
            raise ValueError("file_ids must index into `files`")

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_arrays(cls, files, start, end):
        """create from one file path per clip (the paths may repeat), and arrays of times"""
        files = np.asarray([os.fspath(f) if f == f else f for f in files], dtype=object)
        codes, unique_files = pd.factorize(files)
        if (codes < 0).any():
            raise ValueError("clips must have a file (found missing file names)")
        return cls(codes, start, end, list(unique_files))

    @classmethod
    def from_index(cls, index):
        """create from a `(file, start_time, end_time)` MultiIndex, or a DataFrame with one"""
        if isinstance(index, pd.DataFrame):
            index = index.index
        if not isinstance(index, pd.MultiIndex) or index.nlevels != 3:
            raise ValueError(
                "expected a (file, start_time, end_time) MultiIndex or DataFrame with one"
            )
        return cls.from_arrays(
            index.get_level_values(0),
            np.asarray(index.get_level_values(1), dtype=float),
            np.asarray(index.get_level_values(2), dtype=float),
        )

    @classmethod
    def from_files(cls, files, clip_duration, **kwargs):
        """consecutive clips covering each audio file

        Wraps `opensoundscape.utils.make_clip_df`; see it for the keyword arguments
        (clip_overlap, overlap_fraction, clip_step, final_clip, audio_root, ...).
        Files whose duration cannot be read get one clip with NaN start and end
        (`raise_exceptions=True` raises instead).
        """
        from opensoundscape.utils import make_clip_df

        if kwargs.get("return_invalid_samples"):
            raise ValueError(
                "return_invalid_samples is not supported by Clips.from_files"
            )
        return cls.from_index(
            make_clip_df(files, clip_duration=clip_duration, **kwargs)
        )

    @classmethod
    def concat(cls, clips_list):
        """concatenate several Clips (files are merged, each kept once)"""
        clips_list = list(clips_list)
        if not clips_list:
            return cls([], [], [], [])
        return cls.from_arrays(
            np.concatenate([c.file_paths for c in clips_list]),
            np.concatenate([c.start for c in clips_list]),
            np.concatenate([c.end for c in clips_list]),
        )

    # ------------------------------------------------------------------ conversion
    def to_index(self):
        """`(file, start_time, end_time)` MultiIndex, the index used by DataFrames of v0.13"""
        return pd.MultiIndex.from_arrays(
            [self.file_paths, self.start, self.end], names=INDEX_NAMES
        )

    def to_pandas(self):
        """DataFrame with columns file, start_time, end_time"""
        return pd.DataFrame(
            {"file": self.file_paths, "start_time": self.start, "end_time": self.end}
        )

    # ------------------------------------------------------------------ access
    @property
    def file_paths(self):
        """object array with the file path of each clip"""
        return np.asarray(self.files, dtype=object)[self.file_ids]

    @property
    def duration(self):
        """array of clip durations (seconds)"""
        return self.end - self.start

    def __len__(self):
        return len(self.file_ids)

    def __getitem__(self, key):
        """an integer gives a `(file, start, end)` tuple; a slice, integer array or boolean mask
        gives a new Clips (sharing the same file list)"""
        if isinstance(key, (int, np.integer)):
            return (self.files[self.file_ids[key]], self.start[key], self.end[key])
        return Clips(self.file_ids[key], self.start[key], self.end[key], self.files)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def compact(self):
        """drop files that no clip refers to (after selecting a subset)"""
        used, new_ids = np.unique(self.file_ids, return_inverse=True)
        return Clips(new_ids, self.start, self.end, [self.files[i] for i in used])

    def equals(self, other):
        """True if `other` has the same clips (file path, start and end) in the same order"""
        return (
            isinstance(other, Clips)
            and len(self) == len(other)
            and np.array_equal(self.start, other.start, equal_nan=True)
            and np.array_equal(self.end, other.end, equal_nan=True)
            and bool(np.all(self.file_paths == other.file_paths))
        )

    __eq__ = equals
    __hash__ = None

    def __repr__(self):
        return f"<Clips(n={len(self)}, files={len(self.files)})>"
