"""crowsetta annotation formats <-> annotation DataFrames

Adapter for the optional package `crowsetta` (`pip install crowsetta`), which reads many
annotation formats. Imported lazily: importing this module without crowsetta installed works,
calling its functions raises a helpful ImportError.

`BoxedAnnotations.from_crowsetta` / `.to_crowsetta` call these functions.
"""

import pandas as pd

try:
    import crowsetta
except ImportError:  # optional dependency
    crowsetta = None


def check_crowsetta_installed():
    """raise helpful error if optional dependency not installed"""
    if crowsetta is None:
        raise ImportError(
            "This function requires the optional dependency `crowsetta` which is not "
            "installed in the current python environment. Use `pip install crowsetta` "
            "to install it."
        )


def bbox_to_df(bbox, audio_file, annotation_file):
    """convert a crowsetta.BBox to an annotation DataFrame

    Args:
        bbox: crowsetta.BBox object
        audio_file: path of the annotated audio file
        annotation_file: path of the file the annotation came from

    Returns:
        DataFrame with one row and the standard annotation columns
    """
    return pd.DataFrame(
        {
            "audio_file": audio_file,
            "annotation_file": annotation_file,
            "annotation": bbox.label,
            "start_time": bbox.onset,
            "end_time": bbox.offset,
            "low_f": bbox.low_freq,
            "high_f": bbox.high_freq,
        },
        index=[0],
    )


def sequence_to_df(seq, audio_file, annotation_file):
    """annotation DataFrame from a crowsetta.Sequence (low_f and high_f are None)

    Retains the Sequence's `.onset_samples` and `.offset_samples` as columns
    `onset_sample` and `offset_sample`.

    Args:
        seq: crowsetta.Sequence object
        audio_file: path of the annotated audio file
        annotation_file: path of the file the annotation came from

    Returns:
        DataFrame with one row per element of the sequence
    """
    return pd.DataFrame(
        {
            "audio_file": audio_file,
            "annotation_file": annotation_file,
            "annotation": seq.labels,
            "start_time": seq.onsets_s,
            "end_time": seq.offsets_s,
            "low_f": None,
            "high_f": None,
            "onset_sample": seq.onset_samples,
            "offset_sample": seq.offset_samples,
        }
    )


def annotations_to_df(annotations):
    """annotation DataFrame from a crowsetta.Annotation or list of them

    See `BoxedAnnotations.from_crowsetta`.

    Args:
        annotations: crowsetta.Annotation or list of them

    Returns:
        DataFrame with the standard annotation columns plus `annotation_id` (position of the
        Annotation in the list) and, for sequences, `sequence_id`; an empty table with the
        standard columns if there are no annotations
    """
    check_crowsetta_installed()
    # a single Annotation is treated as a list of one
    if type(annotations) == crowsetta.Annotation:
        annotations = [annotations]
    # convert each Annotation's boxes or sequences to rows, then combine them
    dfs = []
    for ann_i, ann in enumerate(annotations):
        assert (
            type(ann) == crowsetta.Annotation
        ), f"`annotations` must be a list of crowsetta.Annotations objects, got {type(ann)}"
        # an Annotation has either bounding boxes (time-frequency) or sequences (time only)
        if hasattr(ann, "bboxes"):
            for bbox in ann.bboxes:
                d = bbox_to_df(bbox, ann.notated_path, ann.annot_path)
                d["annotation_id"] = ann_i  # keep record of annotation number
                dfs.append(d)
        else:  # ann.seq is a Sequence or a list of them
            seqs = [ann.seq] if type(ann.seq) == crowsetta.Sequence else ann.seq
            for seq_i, seq in enumerate(seqs):
                d = sequence_to_df(seq, ann.notated_path, ann.annot_path)
                d["sequence_id"] = seq_i  # keep record of sequence number
                d["annotation_id"] = ann_i
                dfs.append(d)
    # no annotations: return an empty table that still has the standard columns
    if not dfs:
        return pd.DataFrame(
            columns=[
                "audio_file",
                "annotation_file",
                "annotation",
                "start_time",
                "end_time",
                "low_f",
                "high_f",
            ]
        )
    return pd.concat(dfs).reset_index(drop=True)


def df_to_annotations(
    df, mode="bbox", ignore_annotation_id=False, ignore_sequence_id=False
):
    """convert an annotation DataFrame to crowsetta.Annotation objects

    See `BoxedAnnotations.to_crowsetta` for details of the arguments.

    Args:
        df: annotation DataFrame with columns audio_file, annotation_file, annotation,
            start_time, end_time, low_f, high_f
        mode: "bbox" or "sequence"
        ignore_annotation_id, ignore_sequence_id: see `BoxedAnnotations.to_crowsetta`

    Returns:
        list of crowsetta.Annotation objects, one per unique combination of audio file,
        annotation file and (unless ignored) annotation_id
    """
    check_crowsetta_installed()  # raise helpful error if optional dependency not installed
    assert mode in ("bbox", "sequence"), "invalid mode, choose 'bbox' or 'sequence'"

    ann_objects = []  # the crowsetta.Annotation objects to return

    # iterate through each unique combination of audio file and annotation file
    for aud_file, ann_file in list(
        df.groupby(["audio_file", "annotation_file"]).groups.keys()
    ):
        subset = df[
            (df["audio_file"] == aud_file) & (df["annotation_file"] == ann_file)
        ].copy()

        # if `annotation_id` column is present, make one Annotation per unique value
        # (unless user passes `ignore_annotation_id=True`)
        # otherwise, just make one Annotation with all rows
        if not "annotation_id" in subset.columns or ignore_annotation_id:
            subset["annotation_id"] = 0

        for ann_id in subset["annotation_id"].unique():
            ann_labels = subset[subset["annotation_id"] == ann_id]

            # create crowsetta Annotation object
            seq = None
            bboxes = None
            if mode == "bbox":
                bboxes = df_to_crowsetta_bboxes(ann_labels)

            else:
                # create Sequences:
                # if `sequence_id` column is present,
                # (and user has not passed ignore_sequence_id=True),
                # make one Annotation per unique value
                # otherwise, just make one Annotation using all rows
                if "sequence_id" in ann_labels.columns and (not ignore_sequence_id):
                    seq = []  # one per `annotation_id` value
                    for seq_id in ann_labels["sequence_id"].unique():
                        seq_labels = ann_labels[ann_labels["sequence_id"] == seq_id]
                        seq.append(df_to_crowsetta_sequence(seq_labels))
                else:
                    seq = df_to_crowsetta_sequence(ann_labels)

            ann_objects.append(
                crowsetta.Annotation(
                    annot_path=ann_file,
                    notated_path=aud_file,
                    seq=seq,
                    bboxes=bboxes,
                )
            )
    return ann_objects


def df_to_crowsetta_sequence(df):
    """convert annotation rows to a crowsetta.Sequence

    Args:
        df: annotation DataFrame (the rows of one sequence)

    Returns:
        crowsetta.Sequence with onsets/offsets in seconds, labels, and sample onsets/offsets
        if the columns `onset_sample` / `offset_sample` exist
    """
    check_crowsetta_installed()  # raise helpful error if optional dependency not installed
    return crowsetta.Sequence.from_dict(
        {
            "onset_samples": (
                df["onset_sample"].values if "onset_sample" in df.columns else None
            ),
            "offset_samples": (
                df["offset_sample"].values if "offset_sample" in df.columns else None
            ),
            "onsets_s": df["start_time"].astype(float).values,
            "offsets_s": df["end_time"].astype(float).values,
            "labels": df["annotation"].values,
        }
    )


def df_to_crowsetta_bboxes(df):
    """convert annotation rows to crowsetta.BBox objects

    Args:
        df: annotation DataFrame (the rows of one Annotation)

    Returns:
        list of crowsetta.BBox, one per row
    """
    check_crowsetta_installed()  # raise helpful error if optional dependency not installed
    # ensure we have a unique index
    df = df.reset_index(drop=True)

    # one BBox per row
    return [
        crowsetta.BBox(
            label=df.at[i, "annotation"],
            onset=df.at[i, "start_time"],
            offset=df.at[i, "end_time"],
            low_freq=df.at[i, "low_f"],
            high_freq=df.at[i, "high_f"],
        )
        for i in df.index
    ]
