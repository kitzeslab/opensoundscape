"""Matching annotations (time intervals in files) to clips (time intervals in files)"""

import numpy as np


def match_intervals(
    clip_codes,
    clip_starts,
    clip_ends,
    ann_codes,
    ann_starts,
    ann_ends,
    min_label_overlap,
    min_label_fraction=None,
    max_matrix_elements=4_000_000,
):
    """find which clips each annotation overlaps enough to label, for all annotations at once

    An annotation labels a clip if they are in the same file, overlap in time by more than 0
    seconds, and the overlap is at least `min_label_overlap` seconds or, if `min_label_fraction`
    is given, at least that fraction of the annotation's duration.

    The comparison is vectorized per file, so the cost grows with the number of annotations times
    the number of clips *within a file*, not with all annotations times all clips.

    Args:
        clip_codes, ann_codes: integer arrays with a code for the file of each clip / annotation
            (the same code means the same file; negative codes never match)
        clip_starts, clip_ends, ann_starts, ann_ends: arrays of times in seconds
        min_label_overlap, min_label_fraction: criteria described above
        max_matrix_elements: limits memory: the annotations of a file are processed in chunks so
            that (annotations in chunk x clips of the file) <= this number

    Returns:
        (ann_pos, clip_pos): integer arrays with the position of the annotation and of the clip
        for each matching pair
    """
    # the result to return when nothing can match (two empty index arrays)
    no_matches = np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    clip_codes = np.asarray(clip_codes)
    ann_codes = np.asarray(ann_codes)
    if len(clip_codes) == 0 or len(ann_codes) == 0:
        return no_matches
    # work with float arrays of times
    clip_starts = np.asarray(clip_starts, dtype=float)
    clip_ends = np.asarray(clip_ends, dtype=float)
    ann_starts = np.asarray(ann_starts, dtype=float)
    ann_ends = np.asarray(ann_ends, dtype=float)

    # sort clips and annotations by file, so that each file's rows are one contiguous block
    clip_order = np.argsort(clip_codes, kind="stable")
    sorted_clip_codes = clip_codes[clip_order]
    ann_order = np.argsort(ann_codes, kind="stable")
    sorted_ann_codes = ann_codes[ann_order]
    # the files that have annotations (negative codes mean "no file" and never match)
    codes = np.unique(sorted_ann_codes[sorted_ann_codes >= 0])
    # for each such file: the block of its clips and the block of its annotations
    clip_lo = np.searchsorted(sorted_clip_codes, codes, side="left")
    clip_hi = np.searchsorted(sorted_clip_codes, codes, side="right")
    ann_lo = np.searchsorted(sorted_ann_codes, codes, side="left")
    ann_hi = np.searchsorted(sorted_ann_codes, codes, side="right")

    # compare the annotations of each file with the clips of the same file
    matched_ann, matched_clip = [], []
    for c_lo, c_hi, a_lo, a_hi in zip(clip_lo, clip_hi, ann_lo, ann_hi):
        clips = clip_order[c_lo:c_hi]  # positions of this file's clips
        # a file with annotations but no clips has nothing to label
        if len(clips) == 0:
            continue
        anns = ann_order[a_lo:a_hi]  # positions of this file's annotations
        c_start, c_end = clip_starts[clips], clip_ends[clips]
        # process the annotations in chunks so the (annotations x clips) matrices stay small
        chunk = max(1, max_matrix_elements // len(clips))
        for i in range(0, len(anns), chunk):
            sub = anns[i : i + chunk]
            a_start = ann_starts[sub][:, None]
            a_end = ann_ends[sub][:, None]
            # seconds of overlap between each annotation and each clip (> 0: they overlap)
            overlap_s = np.minimum(a_end, c_end[None, :]) - np.maximum(
                a_start, c_start[None, :]
            )
            # an annotation labels a clip only if they overlap at all, and enough: by at
            # least min_label_overlap seconds (or, if given, min_label_fraction of the annotation)
            keep = overlap_s > 0
            if min_label_fraction is None:
                keep &= overlap_s >= min_label_overlap
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    fraction = overlap_s / (a_end - a_start)
                keep &= (overlap_s >= min_label_overlap) | (
                    fraction >= min_label_fraction
                )
            # record the matching (annotation, clip) pairs as positions in the input arrays
            ann_hit, clip_hit = np.nonzero(keep)
            matched_ann.append(sub[ann_hit])
            matched_clip.append(clips[clip_hit])

    # combine the pairs found for all files
    if len(matched_ann) == 0:
        return no_matches
    return np.concatenate(matched_ann), np.concatenate(matched_clip)
