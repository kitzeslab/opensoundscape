"""Raven Pro/Lite selection tables: read and write as pandas DataFrames

Adapter between Raven's tab-separated selection table format and the annotation table
convention (columns `audio_file`, `annotation_file`, `annotation`, `start_time`, `end_time`,
`low_f`, `high_f`, plus any extra columns). Needs only pandas, so it works in the light install.

`BoxedAnnotations.from_raven_files` / `.to_raven_files` call these functions.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLS = ["annotation", "start_time", "end_time"]
STANDARD_COLS = [
    "audio_file",
    "annotation_file",
    "annotation",
    "start_time",
    "end_time",
    "low_f",
    "high_f",
]


def read_selection_tables(
    raven_files,
    annotation_column,
    audio_files=None,
    keep_extra_columns=True,
    column_mapping_dict=None,
    warn_no_annotations=False,
):
    """load Raven selection tables (.txt) into one annotation DataFrame

    See `BoxedAnnotations.from_raven_files` for the arguments (same meaning).

    Returns:
        pandas.DataFrame with one row per annotation, with the standard annotation columns
        (audio_file, annotation_file, annotation, start_time, end_time, low_f, high_f) and,
        depending on `keep_extra_columns`, the other columns of the Raven files

    Raises:
        KeyError/IndexError if the annotation column or a required Raven column is not found
    """
    # check the types of raven_files and audio_files, and convert a single path to a list
    if isinstance(raven_files, (str, Path)):
        raven_files = [raven_files]
    else:
        assert len(raven_files) > 0, "raven_files must be a non-empty list or iterable"
        assert isinstance(
            raven_files[0], (str, Path)
        ), f"raven_files must be an iterable of string or pathlib.Path, or a single string or pathlib.Path. Got type: {type(raven_files)}"

    if isinstance(audio_files, (str, Path)):
        audio_files = [audio_files]
    else:
        if audio_files is not None:
            assert isinstance(
                audio_files[0], (str, Path)
            ), f"audio_files must be an iterable of string or pathlib.Path, or a single string or pathlib.Path. Got type: {type(audio_files)}"

    # each Raven file needs the audio file that it annotates
    if audio_files is not None:
        assert len(audio_files) == len(raven_files), """
        `audio_files` and `raven_files` lists must have one-to-one correspondence,
        but their lengths did not match.
        """

    assert isinstance(
        annotation_column, (str, int, type(None), list, tuple)
    ), "Annotation column index has to be a string, integer, list, tuple, or None."

    # one DataFrame per Raven file, combined at the end
    all_file_dfs = []

    # mapping of Raven file columns to standard opensoundscape names
    # key: Raven file; value: opensoundscape name
    user_mapping = column_mapping_dict
    column_mapping_dict = {
        "Begin Time (s)": "start_time",
        "End Time (s)": "end_time",
        "Low Freq (Hz)": "low_f",
        "High Freq (Hz)": "high_f",
    }
    # update defaults with any user-specified mappings
    column_mapping_dict.update(user_mapping or {})

    # read each selection table and convert it to the standard annotation columns
    for i, raven_file in enumerate(raven_files):
        df = pd.read_csv(raven_file, delimiter="\t")
        # skip files without annotations (optionally warning about them)
        if df.empty and warn_no_annotations:
            warnings.warn(f"{raven_file} has zero rows.")
            continue

        # find the column that holds the annotations (label of each box) and name it
        # "annotation"; the column is given by name, by position, as a list of candidate
        # names, or None (no annotation column)
        if isinstance(annotation_column, str):
            # annotation_column is a string that is present in the annotation file's header
            try:
                df = df.rename(
                    columns={
                        annotation_column: "annotation",
                    },
                    errors="raise",
                )
            except KeyError as e:
                raise KeyError(
                    f"Specified column name, {annotation_column}, does not match any of the column names in the annotation file: "
                    f"{list(df.columns)}. "
                    f"Please provide an annotation column name that exists or None!"
                ) from e

        elif isinstance(annotation_column, int):
            # using the column number to specify which column contains annotations
            # first column is 1, second is 2, etc
            if not 0 <= annotation_column < len(df.columns):
                # ensure column number is within bounds
                raise IndexError(
                    f"""Specified annotation column index ({annotation_column}) is out of bounds
                    of the columns in the annotation file. Please provide a number between 0 and
                    {len(df.columns)-1}! Please keep in mind Python uses zero-based indexing,
                    meaning the column numbers start at 0."""
                )
            df = df.rename(
                columns={
                    df.columns[annotation_column]: "annotation",
                },
                errors="raise",
            )
        elif isinstance(annotation_column, (list, tuple)):
            annotation_column = list(annotation_column)
            # make sure exactly one value from annotation_column is in the df.columns
            matching_cols = [col for col in annotation_column if col in df.columns]
            if len(matching_cols) == 0:
                raise KeyError(
                    f"None of the specified annotation columns, {annotation_column}, "
                    f"match any of the column names in the annotation file: {list(df.columns)} "
                    f"when attempting to load {raven_file}. "
                    f"Please ensure all raven files contain one of the specified annotation_column values."
                )
            elif len(matching_cols) > 1:
                raise KeyError(
                    f"Multiple columns in the annotation file match the specified annotation columns: "
                    f"{matching_cols}. when attempting to load {raven_file}. "
                    "Please ensure only one column in each raven file matches a value listed in annotation_columns"
                )
            else:
                # rename the column to 'annotation'
                df = df.rename(
                    columns={
                        matching_cols[0]: "annotation",
                    },
                    errors="raise",
                )

        else:
            # None was passed to annotation_column
            # we'll create an empty `annotation` column
            df["annotation"] = pd.Series(dtype="object")

        # rename Raven columns to standard opensoundscape names
        try:
            df = df.rename(
                columns=column_mapping_dict,
                errors="raise",
            )
        except KeyError as e:
            raise KeyError(
                "Raven file is missing a required column. "
                "Raven files must have columns matching the following names: "
                f"{column_mapping_dict.keys()}"
            ) from e

        # add column containing the raven file path
        df["annotation_file"] = raven_file

        # add audio file column
        if audio_files is not None:
            df["audio_file"] = audio_files[i]
        else:
            df["audio_file"] = np.nan

        # subset and re-order columns
        if hasattr(keep_extra_columns, "__iter__"):
            # keep the desired columns
            # if values in keep_extra_columns are missing, fill with nan
            df = df.reindex(
                columns=STANDARD_COLS + list(keep_extra_columns),
                fill_value=np.nan,
            )
        elif not keep_extra_columns:
            # only keep required columns
            df = df.reindex(columns=STANDARD_COLS)
        else:
            # keep all columns
            pass

        all_file_dfs.append(df)

    if len(all_file_dfs) > 0:
        # we drop the original index from the Raven annotations when we combine tables
        # if the dataframes have different columns, we fill missing columns with nan values
        # and keep all unique columns
        all_annotations_df = pd.concat(all_file_dfs).reset_index(drop=True)

    else:
        all_annotations_df = pd.DataFrame(columns=REQUIRED_COLS)
    return all_annotations_df


def write_selection_tables(df, save_dir, audio_files):
    """save an annotation DataFrame as one Raven selection table per audio file

    See `BoxedAnnotations.to_raven_files` for details.

    Args:
        df: annotation DataFrame (with an `audio_file` column)
        save_dir: existing directory
        audio_files: files to write a table for (files without annotations get an empty table)

    Raises:
        ValueError if `audio_files` is None; Exception if two audio files have the same name
        (their tables would overwrite each other)
    """
    assert Path(save_dir).exists(), f"Output directory {save_dir} does not exist"

    # one table is written per audio file, so the list of files is required
    if audio_files is None:
        raise ValueError(
            "`audio_files` must be specified: this function creates one annotation "
            "file per item in `audio_files`."
        )

    df = df.copy()  # avoid modifying df of original object

    # rename columns to match Raven defaults
    df = df.rename(
        columns={
            "start_time": "Begin Time (s)",
            "end_time": "End Time (s)",
            "low_f": "Low Freq (Hz)",
            "high_f": "High Freq (Hz)",
        }
    )

    # warn user if df has audio files not in `audio_files`
    # because these won't make it into any of the output files
    if audio_files is not None:
        if len(set(df["audio_file"].unique()) - set(audio_files)) > 0:
            warnings.warn("""
                Some audio files in df['audio_file'] are not in `audio_files`.
                Annotations from these files will not be saved to Raven files.

                Consider passing `audio_files=ba.df['audio_file'].unique()` if 
                you want to save an annotation file for each file in `.df`.
                """)

    # make list of unique files, while retaining order
    # we will create one selection table for each file
    # this list may contain NaN, which we handle below
    unique_files = [] if audio_files is None else list(dict.fromkeys(audio_files))

    # If file names are not unique, raise an Exception
    # otherwise, multiple selection table files with the same name would be
    # written to one directory
    file_stems = set([Path(f).stem for f in unique_files])
    if len(file_stems) < len(unique_files):  # TODO write test for this exception
        raise Exception("""
            File names were not unique! Some files in different folders have the same name.
            This is not allowed since we plan to save each file's annotations to a
            selection table with the same name in `save_dir`.  

            Consider subsetting `.df` to avoid this issue. 
            """)

    # save each file's annotations to a separate raven-formatted txt file
    for file in unique_files:
        # for NaN values of file, call the output file "unspecified_audio.selections.txt"
        if not file == file:
            file_df = df[df["audio_file"].isnull()]
            fname = "unspecified_audio.selections.txt"
        else:
            # subset to annotations for this file
            file_df = df[df["audio_file"] == file]
            fname = f"{Path(file).stem}.selections.txt"
        file_df.to_csv(f"{save_dir}/{fname}", sep="\t", index=False)
