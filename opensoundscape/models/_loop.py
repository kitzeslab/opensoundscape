"""The shared run loop of models: audio sources -> clips -> batches -> outputs

`run_batches` implements `run()` once for every model that processes audio in fixed-length
clips: it turns the input into `Clips`, loads and preprocesses the audio of each batch (in worker
threads if requested), calls a model-specific function on each batch of waveforms, and assembles
the outputs into `Scores` / `Features` containers, with NaN rows for clips that could not be
loaded.
"""

import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from opensoundscape.audio import Audio
from opensoundscape.data import Clips, Features, Scores


def to_clips(samples, sample_duration, raise_on_error=True, **clip_kwargs):
    """convert the audio sources given to `run()` into clips

    Args:
        samples: one of
            - a path, or list of paths: each file is split into consecutive clips of
              `sample_duration` (see `Clips.from_files`)
            - a `Clips` object, or a DataFrame / MultiIndex with a `(file, start_time, end_time)`
              index: those clips
            - a DataFrame whose index holds file paths: treated like a list of paths
            - an Audio object or a list of them: one clip each
        sample_duration: length in seconds of the windows the model takes
        raise_on_error: if False, files whose duration cannot be read get a clip with NaN times
            (which later produces NaN outputs) instead of raising an error
        **clip_kwargs: how to split files into clips (overlap_fraction, clip_overlap, clip_step,
            final_clip); None values are ignored

    Returns:
        tuple `(clips, items)`: a `Clips` object, and a list with one entry per clip: a
        `(file, start, end)` tuple, or the Audio object for Audio input
    """
    # a single path or Audio object is treated as a list of one
    if isinstance(samples, (str, bytes, Audio)) or hasattr(samples, "__fspath__"):
        samples = [samples]
    # clips that are already defined
    if isinstance(samples, Clips):
        return samples, list(samples)
    if isinstance(samples, pd.DataFrame):
        samples = samples.index
    if isinstance(samples, pd.MultiIndex) and samples.nlevels == 3:
        clips = Clips.from_index(samples)
        return clips, list(clips)
    samples = list(samples)
    # Audio objects are processed as they are, and identified by position
    if len(samples) > 0 and isinstance(samples[0], Audio):
        clips = Clips.from_arrays(
            [f"audio_{i}" for i in range(len(samples))],
            np.zeros(len(samples)),
            [a.duration for a in samples],
        )
        return clips, samples
    # files: split each into consecutive clips
    kwargs = {k: v for k, v in clip_kwargs.items() if v is not None}
    clips = Clips.from_files(
        [str(Path(f)) if hasattr(f, "__fspath__") else str(f) for f in samples],
        clip_duration=sample_duration,
        raise_exceptions=raise_on_error,
        **kwargs,
    )
    return clips, list(clips)


def wrap_output(array, clips, spec):
    """put a model output array in the container for its kind

    Args:
        array: output array with one entry per clip along the first axis
        clips: the `Clips` the rows correspond to
        spec: the `OutputSpec` of the output, or None

    Returns:
        `Scores` for "scores" outputs of shape (clips, classes) or (clips, frames, classes);
        otherwise `Features`
    """
    if spec is not None and spec.kind == "scores" and array.ndim in (2, 3):
        # class names if known, else numbered classes
        classes = spec.columns
        if classes is None or len(classes) != array.shape[-1]:
            classes = list(range(array.shape[-1]))
        return Scores(clips, array, classes)
    # features: a 2-d table can name its columns
    columns = None
    if spec is not None and spec.columns is not None and array.ndim == 2:
        columns = spec.columns if len(spec.columns) == array.shape[1] else None
    return Features(clips, array if array.ndim >= 2 else array[:, None], columns)


def run_batches(
    items,
    load_clip,
    forward,
    output_names,
    batch_size=64,
    num_workers=0,
    progress_bar=False,
    on_error="raise",
):
    """run `forward` on batches of loaded clips and assemble the outputs

    Args:
        items: list of clips to process (anything `load_clip` accepts)
        load_clip: function that takes one item and returns a 1d float32 waveform
        forward: function that takes a float32 array (n_clips, n_samples) and returns a dict
            {output name: array with n_clips rows} containing at least `output_names`
        output_names: names of the outputs to assemble
        batch_size: number of clips per call of `forward`
        num_workers: number of threads that load audio ahead of `forward` (0: no threads)
        progress_bar: show a progress bar over the batches (requires tqdm)
        on_error: "raise" or "nan": with "nan", clips that fail to load produce NaN rows
            and one warning at the end

    Returns:
        dict {output name: float32 array with one row per item}
    """
    if on_error not in ("raise", "nan"):
        raise ValueError("on_error must be 'raise' or 'nan'")
    n = len(items)
    batches = []  # list of (positions of the clips that loaded, dict of arrays)
    errors = []  # (item, exception) of the clips that failed to load

    # the start position of each batch
    starts = range(0, n, batch_size)
    if progress_bar:
        from tqdm.auto import tqdm

        starts = tqdm(starts, desc="batches")

    def load_batch(start):
        """load the clips of one batch; clips that fail are recorded (or raise)"""
        waveforms, positions = [], []
        for i in range(start, min(start + batch_size, n)):
            try:
                waveforms.append(load_clip(items[i]))
                positions.append(i)
            except Exception as exc:
                if on_error == "raise":
                    raise
                errors.append((items[i], exc))
        return positions, waveforms

    def run_loaded(loaded):
        """run the model on one loaded batch and keep the outputs"""
        positions, waveforms = loaded
        # every clip of the batch failed to load
        if len(positions) == 0:
            return
        result = forward(np.stack(waveforms))
        batches.append((positions, {k: np.asarray(result[k]) for k in output_names}))

    # process the batches in order; with workers, audio loading runs ahead in threads
    if num_workers and num_workers > 0:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = [pool.submit(load_batch, s) for s in starts]
            for fut in futures:
                run_loaded(fut.result())
    else:
        for s in starts:
            run_loaded(load_batch(s))

    # report clips that could not be loaded
    if errors:
        warnings.warn(
            f"{len(errors)} clip(s) could not be loaded and have NaN outputs; "
            f"first error: {errors[0][1]!r} (clip {errors[0][0]})"
        )

    # assemble full-length arrays, with NaN rows for clips that failed to load
    results = {}
    for name in output_names:
        parts = [(pos, out[name]) for pos, out in batches]
        # no clip could be processed: an empty output
        if not parts:
            results[name] = np.zeros((n, 0), dtype=np.float32)
            continue
        # allocate an array of NaN, then fill in the rows of the clips that were processed
        trailing = parts[0][1].shape[1:]
        full = np.full((n,) + trailing, np.nan, dtype=np.float32)
        for pos, arr in parts:
            full[pos] = arr
        results[name] = full
    return results
