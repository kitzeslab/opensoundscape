"""Events: time-frequency boxes with labels, for annotations and detections"""

import os

import numpy as np
import pandas as pd

from opensoundscape.data._intervals import match_intervals
from opensoundscape.data.arrays import Scores
from opensoundscape.data.clips import Clips

# columns that Events stores as arrays; any others are kept in `extra`
_CORE_COLUMNS = (
    "audio_file",
    "annotation",
    "start_time",
    "end_time",
    "low_f",
    "high_f",
)


class Events:
    """A table of events: labeled boxes in time and frequency within audio files

    Used for annotations (ground truth) and for detections (model or DSP detector output,
    which also have a `score`): the two differ only by the optional score column.

    Columns are stored as numpy arrays: file paths and labels are stored once and referred to
    by integer ids (-1 means missing), so large tables are compact and fast to process.
    The pandas layout is the `df` of `BoxedAnnotations`: columns `audio_file`, `annotation`,
    `start_time`, `end_time`, `low_f`, `high_f`, optionally `score`, plus any other columns,
    which are kept as they are.

    Args:
        file_ids: integer array, position in `files` of each event's audio file (-1: none)
        start, end: arrays of start and end times (seconds)
        low_f, high_f: arrays of frequency bounds (Hz); NaN if not applicable
        label_ids: integer array, position in `labels` of each event's label (-1: none)
        files: list of audio file paths
        labels: list of label (class) names
        score: optional array of detection scores
        extra: optional dict of additional columns (arrays of the same length)
    """

    def __init__(
        self,
        file_ids,
        start,
        end,
        low_f,
        high_f,
        label_ids,
        files,
        labels,
        score=None,
        extra=None,
        column_order=None,
    ):
        # store each column as a numpy array of a compact dtype
        self.file_ids = np.asarray(file_ids, dtype=np.int32)
        self.start = np.asarray(start, dtype=np.float64)
        self.end = np.asarray(end, dtype=np.float64)
        self.low_f = np.asarray(low_f, dtype=np.float64)
        self.high_f = np.asarray(high_f, dtype=np.float64)
        self.label_ids = np.asarray(label_ids, dtype=np.int32)
        self.files = [os.fspath(f) for f in files]
        self.labels = list(labels)
        self.score = None if score is None else np.asarray(score, dtype=np.float64)
        self.extra = (
            {} if extra is None else {k: np.asarray(v) for k, v in extra.items()}
        )
        # raise errors if the columns are inconsistent: all must be 1-d with one entry per event,
        # and file/label ids must point into the `files` / `labels` lists (or be -1 for missing)
        n = len(self.file_ids)
        arrays = [self.start, self.end, self.low_f, self.high_f, self.label_ids]
        arrays += [] if self.score is None else [self.score]
        arrays += list(self.extra.values())
        if any(a.shape != (n,) for a in arrays):
            raise ValueError("all columns must be 1-dimensional with the same length")
        if n and (self.file_ids.max() >= len(self.files) or self.file_ids.min() < -1):
            raise ValueError("file_ids must index into `files` (or be -1)")
        if n and (
            self.label_ids.max() >= len(self.labels) or self.label_ids.min() < -1
        ):
            raise ValueError("label_ids must index into `labels` (or be -1)")
        # remember the original DataFrame column order, so that to_pandas() can reproduce it
        self._column_order = None if column_order is None else list(column_order)

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_pandas(cls, df, score_col="score"):
        """create from a DataFrame with the columns of `BoxedAnnotations.df`

        Missing core columns are filled with NaN; columns other than the core ones and
        `score_col` are kept in `.extra`.

        Args:
            df: DataFrame with columns like `BoxedAnnotations.df`
            score_col: name of the column with detection scores, if present

        Returns:
            Events
        """
        n = len(df)

        def column(name, default=np.nan):
            """the column as an array, or an array of `default` if the column is missing"""
            return df[name].to_numpy() if name in df else np.full(n, default)

        # give each distinct file and label an integer id (-1 for missing values)
        files = pd.Series(column("audio_file", None), dtype=object)
        file_codes, unique_files = pd.factorize(files.where(files.notna(), None))
        label_codes, unique_labels = pd.factorize(pd.Series(column("annotation", None)))
        # columns that are not part of the core layout are kept as they are
        extra_cols = [
            c for c in df.columns if c not in _CORE_COLUMNS and c != score_col
        ]
        return cls(
            file_codes,
            column("start_time").astype(float),
            column("end_time").astype(float),
            column("low_f").astype(float),
            column("high_f").astype(float),
            label_codes,
            list(unique_files),
            list(unique_labels),
            score=df[score_col].to_numpy() if score_col in df else None,
            extra={c: df[c].to_numpy() for c in extra_cols},
            column_order=list(df.columns),
        )

    # ------------------------------------------------------------------ conversion
    @property
    def file_paths(self):
        """object array with the audio file of each event (None where missing)"""
        # append None so that id -1 (missing) selects it
        paths = np.asarray(self.files + [None], dtype=object)
        return paths[self.file_ids]

    @property
    def label_names(self):
        """object array with the label of each event (None where missing)"""
        # append None so that id -1 (missing) selects it
        names = np.asarray(self.labels + [None], dtype=object)
        return names[self.label_ids]

    def to_pandas(self):
        """convert to a DataFrame in the layout of `BoxedAnnotations.df` (default integer index)

        Returns:
            DataFrame with one row per event; missing files and labels are NaN
        """
        # expand file and label ids back to values
        files = pd.Series(self.file_paths, dtype=object)
        labels = pd.Series(self.label_names, dtype=object)
        # core columns first, then the optional score and any extra columns
        cols = {
            "audio_file": files.where(files.notna(), np.nan).to_numpy(),
            "annotation": labels.where(labels.notna(), np.nan).to_numpy(),
            "start_time": self.start,
            "end_time": self.end,
            "low_f": self.low_f,
            "high_f": self.high_f,
        }
        if self.score is not None:
            cols["score"] = self.score
        cols.update(self.extra)
        df = pd.DataFrame(cols)
        # restore the original column order when the set of columns is unchanged
        if self._column_order is not None and set(self._column_order) == set(
            df.columns
        ):
            df = df[self._column_order]
        return df

    # ------------------------------------------------------------------ access
    @property
    def duration(self):
        """array of event durations (seconds)"""
        return self.end - self.start

    def __len__(self):
        """number of events"""
        return len(self.file_ids)

    def __getitem__(self, key):
        """select events: a slice, integer array, boolean mask or single position gives a new
        Events (sharing the file and label lists)"""
        # a single position is returned as a table of one event
        if isinstance(key, (int, np.integer)):
            key = slice(key, key + 1 if key != -1 else None)
        return Events(
            self.file_ids[key],
            self.start[key],
            self.end[key],
            self.low_f[key],
            self.high_f[key],
            self.label_ids[key],
            self.files,
            self.labels,
            score=None if self.score is None else self.score[key],
            extra={k: v[key] for k, v in self.extra.items()},
            column_order=self._column_order,
        )

    @classmethod
    def concat(cls, events_list):
        """concatenate several Events tables into one

        Args:
            events_list: iterable of Events

        Returns:
            Events with all events in order (empty if the list is empty)
        """
        events_list = list(events_list)
        if not events_list:
            return cls.from_pandas(pd.DataFrame())
        # go through DataFrames so that files and labels are merged and renumbered
        df = pd.concat([e.to_pandas() for e in events_list], ignore_index=True)
        return cls.from_pandas(df)

    def equals(self, other):
        """True if the two tables have identical content (compared through `to_pandas()`)"""
        # compare as DataFrames, which treats missing values and column order consistently
        if not isinstance(other, Events) or len(self) != len(other):
            return False
        try:
            pd.testing.assert_frame_equal(self.to_pandas(), other.to_pandas())
        except AssertionError:
            return False
        return True

    __eq__ = equals
    __hash__ = None

    def __repr__(self):
        return f"<Events(n={len(self)}, files={len(self.files)}, labels={len(self.labels)})>"

    # ------------------------------------------------------------------ operations
    def to_clip_labels(
        self, clips, min_label_overlap, min_label_fraction=None, classes=None
    ):
        """multi-hot labels of clips from the events that overlap them

        An event labels a clip if they are in the same file, overlap in time by more than 0
        seconds, and the overlap is at least `min_label_overlap` seconds or, if
        `min_label_fraction` is given, at least that fraction of the event's duration (the
        same criteria as `BoxedAnnotations.labels_on_index`, which this reproduces much faster).
        Events without a label or file are ignored.

        Args:
            clips: `Clips` to label
            min_label_overlap: minimum overlap in seconds
            min_label_fraction: optional minimum fraction of the event that overlaps
            classes: list of classes for the columns; default: the labels of this table in
                order of first appearance

        Returns:
            `Scores` with boolean values of shape (n_clips, n_classes)
        """
        # default classes: the labels used by events, in order of first appearance
        if classes is None:
            used = np.unique(self.label_ids[self.label_ids >= 0])
            first = {i: np.flatnonzero(self.label_ids == i)[0] for i in used}
            classes = [self.labels[i] for i in sorted(used, key=first.get)]
        # raise an error if a class is listed twice, since its column would be ambiguous
        classes = list(classes)
        class_index = pd.Index(classes)
        if not class_index.is_unique:
            raise ValueError("classes must not contain duplicates")
        # class position of each event (-1 if its label is not in `classes`)
        label_to_class = class_index.get_indexer(self.labels)
        event_class = np.where(self.label_ids >= 0, label_to_class[self.label_ids], -1)
        # code of each event's file in clips.files (-1: no clips for that file)
        file_to_code = pd.Index(clips.files).get_indexer(self.files)
        event_codes = np.where(self.file_ids >= 0, file_to_code[self.file_ids], -1)

        # find all (event, clip) pairs that overlap enough, ignoring events whose label is
        # not one of the classes
        keep = event_class >= 0
        ann_pos, clip_pos = match_intervals(
            clips.file_ids,
            clips.start,
            clips.end,
            event_codes[keep],
            self.start[keep],
            self.end[keep],
            min_label_overlap,
            min_label_fraction,
        )
        # mark each matching (clip, class) as positive
        hits = np.zeros((len(clips), len(classes)), dtype=bool)
        hits[clip_pos, event_class[keep][ann_pos]] = True
        return Scores(clips, hits, classes)
