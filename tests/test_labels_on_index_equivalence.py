"""BoxedAnnotations.labels_on_index must give the same results as the original row-by-row algorithm

`_reference_labels_on_index` is a frozen copy of the implementation used through v0.13.4
(slow: it scans the whole clip_df for every annotation). The tests compare it with the current
(vectorized) method on randomized inputs covering all return types and options.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from opensoundscape.annotations import BoxedAnnotations, CategoricalLabels
from opensoundscape.utils import overlap, overlap_fraction


# ---------------------------------------------------------------------------------------
# frozen reference implementation (v0.13.4)
# ---------------------------------------------------------------------------------------
def _reference_find_overlapping_idxs(
    file,
    annotation_start,
    annotation_end,
    clip_df,
    min_label_overlap,
    min_label_fraction=None,
):
    clip_df = clip_df.loc[clip_df.index.get_level_values(0) == file]
    clip_df = clip_df.loc[clip_df.index.get_level_values(1) < annotation_end]
    clip_df = clip_df.loc[clip_df.index.get_level_values(2) > annotation_start]
    clip_df["overlap"] = [
        overlap([annotation_start, annotation_end], [row[1], row[2]])
        for row in clip_df.index
    ]
    clip_df = clip_df[clip_df["overlap"] > 0]
    clip_df["overlap_fraction"] = [
        overlap_fraction([annotation_start, annotation_end], [row[1], row[2]])
        for row in clip_df.index
    ]
    if min_label_fraction is None:
        clip_df = clip_df[clip_df["overlap"] >= min_label_overlap]
    else:
        clip_df = clip_df[
            (clip_df["overlap"] >= min_label_overlap)
            | (clip_df["overlap_fraction"] >= min_label_fraction)
        ]
    return clip_df.index


def _reference_labels_on_index(
    ann_df,
    clip_df,
    min_label_overlap,
    min_label_fraction=None,
    class_subset=None,
    return_type="multihot",
    keep_duplicates=False,
    warn_no_annotations=False,
):
    df = ann_df.dropna(subset=["annotation"])
    if class_subset is None:
        classes = list(df["annotation"].unique())
    else:
        classes = list(class_subset)
        df = df[df["annotation"].isin(classes)]

    if warn_no_annotations:
        all_files = clip_df.index.get_level_values(0).unique()
        for file in all_files:
            if not file == file:
                file_df = df[df["audio_file"].isnull()]
            else:
                file_df = df[df["audio_file"] == file]
            if len(file_df) == 0:
                warnings.warn(
                    f"No annotations matched the file {file}. "
                    " There will be no positive labels for this file."
                )

    output_df = clip_df.copy()
    if return_type == "multihot":
        output_df[classes] = False
        for class_name in classes:
            class_annotations = df[df["annotation"] == class_name]
            for _, row in class_annotations.iterrows():
                df_idxs = _reference_find_overlapping_idxs(
                    row["audio_file"],
                    row["start_time"],
                    row["end_time"],
                    clip_df,
                    min_label_overlap,
                    min_label_fraction,
                )
                if len(df_idxs) > 0:
                    output_df.loc[df_idxs, class_name] = True
        return output_df
    else:
        output_df["labels"] = [[] for _ in range(len(output_df))]
        for class_idx, class_name in enumerate(classes):
            class_annotations = df[df["annotation"] == class_name]
            for _, row in class_annotations.iterrows():
                df_idxs = _reference_find_overlapping_idxs(
                    row["audio_file"],
                    row["start_time"],
                    row["end_time"],
                    clip_df,
                    min_label_overlap,
                    min_label_fraction,
                )
                for idx in df_idxs:
                    if return_type == "classes":
                        if keep_duplicates or (
                            class_name not in output_df.at[idx, "labels"]
                        ):
                            output_df.at[idx, "labels"].append(class_name)
                    else:
                        if keep_duplicates or (
                            class_idx not in output_df.at[idx, "labels"]
                        ):
                            output_df.at[idx, "labels"].append(class_idx)
        if return_type == "CategoricalLabels":
            return CategoricalLabels.from_categorical_labels_df(
                df=output_df.reset_index(), classes=classes, integer_labels=True
            )
        return output_df, classes


# ---------------------------------------------------------------------------------------
# random inputs
# ---------------------------------------------------------------------------------------
def make_inputs(seed, n_files=6, shuffle_clips=False, with_nan_files=False):
    rng = np.random.default_rng(seed)
    files = [f"/data/rec_{i}.wav" for i in range(n_files)]
    clip_rows = []
    for f in files[: n_files - 1]:  # the last file has annotations but no clips
        dur = float(rng.choice([2.0, 3.0, 5.0]))
        step = float(rng.choice([dur, dur / 2, dur * 0.75]))
        total = float(rng.uniform(10, 40))
        starts = np.arange(0, total, step)
        clip_rows += [(f, float(s), float(s) + dur) for s in starts]
    clip_df = pd.DataFrame(clip_rows, columns=["file", "start_time", "end_time"])
    if shuffle_clips:
        clip_df = clip_df.sample(frac=1, random_state=seed)
    clip_df = clip_df.set_index(["file", "start_time", "end_time"])
    clip_df["extra"] = 7  # extra columns are retained in the output

    n_ann = 60
    ann_files = list(
        rng.choice(files[: n_files - 2] + [files[-1], "/data/not_in_clips.wav"], n_ann)
    )
    start = rng.uniform(-2, 45, n_ann)
    length = rng.choice([0.0, 0.05, 0.3, 1.0, 4.0, 9.0], n_ann) * rng.uniform(
        0.5, 1.5, n_ann
    )
    ann = pd.DataFrame(
        dict(
            audio_file=ann_files,
            annotation=rng.choice(list("abcdef"), n_ann),
            start_time=start,
            end_time=start + length,
            low_f=100.0,
            high_f=900.0,
        )
    )
    ann.loc[3, "annotation"] = np.nan  # annotations without a label are dropped
    ann.loc[5, "annotation"] = "z"  # a class with a single annotation
    if with_nan_files:
        ann.loc[7, "audio_file"] = np.nan
    return ann, clip_df


PARAMS = [
    dict(min_label_overlap=0.25),
    dict(min_label_overlap=0.01),
    dict(min_label_overlap=1.0, min_label_fraction=0.5),
    dict(min_label_overlap=3.0, min_label_fraction=1.0),
    dict(min_label_overlap=0.25, class_subset=["c", "a", "never_annotated"]),
    dict(min_label_overlap=0.1, class_subset=["f", "z"]),
]


def assert_same(new, ref, return_type):
    if return_type == "multihot":
        pd.testing.assert_frame_equal(new, ref)
    elif return_type == "CategoricalLabels":
        assert list(new.classes) == list(ref.classes)
        pd.testing.assert_frame_equal(new.df, ref.df)
    else:
        new_df, new_classes = new
        ref_df, ref_classes = ref
        assert list(new_classes) == list(ref_classes)
        pd.testing.assert_frame_equal(new_df, ref_df)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("params", PARAMS)
@pytest.mark.parametrize(
    "return_type", ["multihot", "integers", "classes", "CategoricalLabels"]
)
def test_matches_reference(seed, params, return_type):
    ann, clip_df = make_inputs(seed, shuffle_clips=bool(seed % 2))
    ba = BoxedAnnotations(ann, audio_files=list(ann["audio_file"].unique()))
    for keep_duplicates in (False, True):
        if return_type == "multihot" and keep_duplicates:
            continue
        kwargs = dict(params, return_type=return_type, keep_duplicates=keep_duplicates)
        new = ba.labels_on_index(clip_df, **kwargs)
        ref = _reference_labels_on_index(ann, clip_df, **kwargs)
        assert_same(new, ref, return_type)


def test_annotations_with_missing_file_names():
    ann, clip_df = make_inputs(1, with_nan_files=True)
    ba = BoxedAnnotations(ann)
    for rt in ("multihot", "classes"):
        assert_same(
            ba.labels_on_index(clip_df, 0.25, return_type=rt),
            _reference_labels_on_index(ann, clip_df, 0.25, return_type=rt),
            rt,
        )


def test_no_matching_annotations_and_empty_cases():
    ann, clip_df = make_inputs(2)
    ba = BoxedAnnotations(ann)
    # nothing overlaps enough
    assert_same(
        ba.labels_on_index(clip_df, 100.0),
        _reference_labels_on_index(ann, clip_df, 100.0),
        "multihot",
    )
    # an annotations table without annotations
    empty = BoxedAnnotations(ann.iloc[:0])
    out = empty.labels_on_index(clip_df, 0.25, class_subset=["a"])
    assert out["a"].dtype == bool and not out["a"].any()


@pytest.mark.parametrize("return_type", ["multihot", "classes"])
def test_warn_no_annotations_matches_reference(return_type):
    ann, clip_df = make_inputs(3, with_nan_files=True)
    ba = BoxedAnnotations(ann)

    def collect(fn):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            fn()
        return sorted(
            str(x.message) for x in w if "No annotations matched" in str(x.message)
        )

    new = collect(
        lambda: ba.labels_on_index(
            clip_df, 0.25, return_type=return_type, warn_no_annotations=True
        )
    )
    ref = collect(
        lambda: _reference_labels_on_index(
            ann, clip_df, 0.25, return_type=return_type, warn_no_annotations=True
        )
    )
    assert new == ref and len(new) > 0


def test_clip_labels_unchanged(tmp_path):
    """clip_labels (which wraps labels_on_index) still works end to end"""
    ann, _ = make_inputs(0)
    ba = BoxedAnnotations(ann, audio_files=list(ann["audio_file"].unique()))
    out = ba.clip_labels(clip_duration=5.0, min_label_overlap=0.25, full_duration=40.0)
    assert out.shape[0] == len(ann["audio_file"].unique()) * 8
    assert set(out.columns) >= {"a", "b"}


def test_scales_to_many_clips():
    """regression test for the quadratic scaling: 30k clips and 12k annotations take seconds, not minutes"""
    import time

    rng = np.random.default_rng(0)
    n_files = 500
    files = [f"/d/f{i:04d}.wav" for i in range(n_files)]
    clip_df = pd.DataFrame(
        [(f, float(s), float(s) + 5) for f in files for s in range(0, 300, 5)],
        columns=["file", "start_time", "end_time"],
    ).set_index(["file", "start_time", "end_time"])
    n_ann = 12_000
    start = rng.uniform(0, 295, n_ann)
    ann = pd.DataFrame(
        dict(
            audio_file=rng.choice(files, n_ann),
            annotation=rng.choice([str(i) for i in range(30)], n_ann),
            start_time=start,
            end_time=start + rng.uniform(0.1, 3, n_ann),
        )
    )
    t = time.time()
    out = BoxedAnnotations(ann).labels_on_index(clip_df, 0.1)
    elapsed = time.time() - t
    assert out.shape[0] == len(clip_df) and out.drop(columns=[]).values.any()
    assert elapsed < 20, f"labels_on_index took {elapsed:.1f}s for {len(clip_df)} clips"
