"""Tests of the array-based data containers in opensoundscape.data"""

import time

import numpy as np
import pandas as pd
import pytest
from test_labels_on_index_equivalence import make_inputs

from opensoundscape import BoxedAnnotations
from opensoundscape.data import Clips, Events, Features, Scores
from opensoundscape.utils import make_clip_df

WAV = "tests/audio/veryshort.wav"
WAV2 = "tests/audio/aru_4.wav"


# --------------------------------------------------------------------------------- Clips
def test_clips_round_trip_with_clip_df():
    clip_df = make_clip_df([WAV, WAV2], clip_duration=0.5)
    clips = Clips.from_index(clip_df)
    assert len(clips) == len(clip_df)
    assert clips.to_index().equals(clip_df.index)
    assert clips.files == [WAV, WAV2]
    np.testing.assert_allclose(clips.duration, 0.5)
    pd.testing.assert_frame_equal(
        clips.to_pandas().set_index(["file", "start_time", "end_time"]).iloc[:, :0],
        clip_df.iloc[:, :0],
    )
    assert Clips.from_files([WAV, WAV2], 0.5).equals(clips)


def test_clips_validation():
    with pytest.raises(ValueError, match="same length"):
        Clips([0, 0], [0.0], [1.0], ["a.wav"])
    with pytest.raises(ValueError, match="index into"):
        Clips([1], [0.0], [1.0], ["a.wav"])
    with pytest.raises(ValueError, match="MultiIndex"):
        Clips.from_index(pd.DataFrame(index=["a"]))
    with pytest.raises(ValueError, match="missing file"):
        Clips.from_arrays(["a.wav", np.nan], [0, 1], [1, 2])


def test_clips_indexing_and_helpers():
    clips = Clips.from_arrays(["a", "b", "a", "c"], [0, 0, 5, 0], [5, 5, 10, 5])
    assert clips.files == ["a", "b", "c"]  # in order of first appearance, each once
    assert clips[2] == ("a", 5.0, 10.0)
    sub = clips[clips.file_paths == "a"]
    assert len(sub) == 2 and sub.files == clips.files  # shares the file list
    assert sub.compact().files == ["a"]
    assert list(clips[[3, 1]].file_paths) == ["c", "b"]
    assert len(clips[1:3]) == 2
    assert [c[0] for c in clips] == ["a", "b", "a", "c"]
    both = Clips.concat([clips[:2], clips[2:]])
    assert both.equals(clips)
    assert not clips.equals(clips[:3]) and clips != clips[::-1]
    assert Clips.concat([]).files == []
    assert "n=4" in repr(clips)


def test_clips_keep_rows_of_unreadable_files():
    clips = Clips.from_files([WAV, "tests/audio/not_a_file.wav"], 1.0)
    assert np.isnan(clips.start).sum() == 1
    assert clips.equals(clips[:])  # NaN positions compare equal


def test_clips_are_compact_for_many_clips():
    n, n_files = 1_000_000, 20_000
    rng = np.random.default_rng(0)
    files = np.array(
        [f"/data/site/rec_{i:06d}.wav" for i in range(n_files)], dtype=object
    )
    t = time.time()
    clips = Clips(rng.integers(0, n_files, n), rng.random(n) * 3600, rng.random(n) * 3600, list(files))  # fmt: skip
    assert time.time() - t < 2
    assert clips.file_ids.nbytes + clips.start.nbytes + clips.end.nbytes < 25e6
    assert len(clips[clips.file_ids == 5]) > 0


# ---------------------------------------------------------------------- Scores / Features
def make_scores_df(n=6, classes=("a", "b", "c")):
    idx = make_clip_df([WAV, WAV2], clip_duration=0.25).index[:n]
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.random((len(idx), len(classes)), dtype=np.float32), index=idx, columns=list(classes))  # fmt: skip


def test_scores_round_trip_and_slicing():
    df = make_scores_df()
    scores = Scores.from_pandas(df)
    assert scores.classes == ["a", "b", "c"] and scores.shape == (len(df), 3)
    pd.testing.assert_frame_equal(scores.to_pandas(), df)
    sub = scores[scores.values[:, 0] > 0.5]
    assert len(sub) == len(sub.clips) == (scores.values[:, 0] > 0.5).sum()
    assert sub.classes == scores.classes and "Scores" in repr(sub)


def test_scores_validation_and_frame_level():
    clips = Clips.from_arrays(["a", "a"], [0, 5], [5, 10])
    with pytest.raises(ValueError, match="rows"):
        Scores(clips, np.zeros((3, 2)), ["x", "y"])
    with pytest.raises(ValueError, match="classes"):
        Scores(clips, np.zeros((2, 2)), ["x"])
    with pytest.raises(TypeError):
        Scores(clips.to_index(), np.zeros((2, 2)), ["x", "y"])
    frames = Scores(clips, np.zeros((2, 10, 2)), ["x", "y"], frame_hop=0.5)
    assert frames.shape == (2, 10, 2) and frames.frame_hop == 0.5
    with pytest.raises(ValueError, match="2-dimensional"):
        frames.to_pandas()
    assert frames.to_numpy().shape == (2, 10, 2)


def test_features_any_shape():
    clips = Clips.from_arrays(["a", "a", "b"], [0, 5, 0], [5, 10, 5])
    emb = Features(clips, np.zeros((3, 8), dtype=np.float32))
    assert emb.to_pandas().shape == (3, 8)
    spatial = Features(clips, np.zeros((3, 16, 4, 12)), axis_names=("h", "w", "d"))
    assert spatial.shape == (3, 16, 4, 12) and spatial[:2].shape == (2, 16, 4, 12)
    with pytest.raises(ValueError):
        spatial.to_pandas()
    with pytest.raises(ValueError, match="axis_names"):
        Features(clips, np.zeros((3, 8)), axis_names=("a", "b"))
    named = Features.from_pandas(pd.DataFrame(np.ones((3, 2)), index=clips.to_index(), columns=["f1", "f2"]))  # fmt: skip
    assert named.columns == ["f1", "f2"]
    pd.testing.assert_frame_equal(
        Features.from_pandas(emb.to_pandas()).to_pandas(), emb.to_pandas()
    )


# --------------------------------------------------------------------------------- Events
def test_events_round_trip_with_annotation_tables():
    ann, _ = make_inputs(0)
    ann["comment"] = [f"c{i}" for i in range(len(ann))]  # extra columns are kept
    ev = Events.from_pandas(ann)
    assert len(ev) == len(ann) and "comment" in ev.extra
    pd.testing.assert_frame_equal(ev.to_pandas(), ann)
    assert ev.label_ids[3] == -1  # the annotation without a label
    assert ev.equals(Events.from_pandas(ev.to_pandas()))


def test_events_with_missing_files_and_scores():
    ann, _ = make_inputs(1, with_nan_files=True)
    ann["score"] = np.linspace(0, 1, len(ann))
    ev = Events.from_pandas(ann)
    assert ev.file_ids[7] == -1 and ev.file_paths[7] is None
    pd.testing.assert_frame_equal(ev.to_pandas(), ann)
    np.testing.assert_allclose(ev.score, ann["score"])


def test_events_indexing_and_concat():
    ann, _ = make_inputs(2)
    ev = Events.from_pandas(ann)
    sub = ev[ev.duration > 1]
    assert len(sub) == (ann.end_time - ann.start_time > 1).sum()
    pd.testing.assert_frame_equal(
        sub.to_pandas().reset_index(drop=True),
        ann[(ann.end_time - ann.start_time) > 1].reset_index(drop=True),
    )
    assert len(ev[0]) == 1 and len(ev[-1]) == 1
    both = Events.concat([ev[:10], ev[10:]])
    pd.testing.assert_frame_equal(both.to_pandas(), ann)
    assert ev != ev[:5] and "Events" in repr(ev)


def test_events_validation():
    with pytest.raises(ValueError, match="same length"):
        Events([0, 0], [0.0], [1.0], [0, 0], [0, 0], [0, 0], ["a"], ["x"])
    with pytest.raises(ValueError, match="index into"):
        Events([2], [0.0], [1.0], [0], [0], [0], ["a"], ["x"])


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize(
    "params",
    [
        dict(min_label_overlap=0.25),
        dict(min_label_overlap=1.0, min_label_fraction=0.5),
        dict(min_label_overlap=0.1, classes=["c", "a", "never_annotated"]),
    ],
)
def test_events_to_clip_labels_matches_boxed_annotations(seed, params):
    ann, clip_df = make_inputs(seed, shuffle_clips=bool(seed % 2))
    ba = BoxedAnnotations(ann, audio_files=list(ann["audio_file"].unique()))
    kwargs = dict(params)
    classes = kwargs.pop("classes", None)
    expected = ba.labels_on_index(clip_df, class_subset=classes, **kwargs)
    scores = Events.from_pandas(ann).to_clip_labels(
        Clips.from_index(clip_df), classes=classes, **kwargs
    )
    assert scores.classes == list(expected.columns.drop("extra"))
    assert scores.values.dtype == bool
    got = scores.to_pandas()
    pd.testing.assert_frame_equal(got, expected.drop(columns="extra"))


def test_events_to_clip_labels_scales():
    rng = np.random.default_rng(0)
    n_files, per_file = 5000, 60
    files = [f"/d/f{i:05d}.wav" for i in range(n_files)]
    clips = Clips(
        np.repeat(np.arange(n_files), per_file),
        np.tile(np.arange(0, 300, 5.0), n_files),
        np.tile(np.arange(5, 305, 5.0), n_files),
        files,
    )
    n_ann = 100_000
    start = rng.uniform(0, 295, n_ann)
    ev = Events(
        rng.integers(0, n_files, n_ann), start, start + rng.uniform(0.1, 3, n_ann),
        np.full(n_ann, np.nan), np.full(n_ann, np.nan),
        rng.integers(0, 30, n_ann), files, [str(i) for i in range(30)],
    )  # fmt: skip
    t = time.time()
    scores = ev.to_clip_labels(clips, 0.1)
    assert (
        time.time() - t < 5 and scores.shape == (len(clips), 30) and scores.values.any()
    )


def test_boxed_annotations_conversion_to_and_from_events():
    ann, _ = make_inputs(3)
    ba = BoxedAnnotations(ann, audio_files=list(ann["audio_file"].unique()))
    events = ba.to_events()
    assert isinstance(events, Events) and len(events) == len(ba.df)
    back = BoxedAnnotations.from_events(events)
    pd.testing.assert_frame_equal(back.df, ba.df)
