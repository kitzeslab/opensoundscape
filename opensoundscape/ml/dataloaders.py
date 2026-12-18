import torch
import numpy as np
import pandas as pd
import warnings

from opensoundscape.ml.datasets import AudioFileDataset
from opensoundscape.annotations import CategoricalLabels
from opensoundscape.utils import identity


class SafeAudioDataloader(torch.utils.data.DataLoader):
    """DataLoader of AudioSamples that safely handles samples that fail to preprocess

    By default, iterating yields batches containing only samples that were successfully
    preprocessed ("valid" samples). Invalid samples are dropped and batches are topped up
    with subsequent samples, so all batches except the last have `batch_size` samples.
    Code that iterates the dataloader does not need to check for invalid samples, but must
    not assume that the Nth sample yielded is the Nth row of `.dataset.label_df`: instead,
    use the sample's `.key`, its index value in `.dataset.label_df`.

    To keep one item per input sample (e.g. to produce one row of output per input), opt in
    to receiving invalid samples, which have `.data=None`, with
    `keep_invalid_samples=True`, then separate them with `filter_to_valid(batch)`:

    ```python
    for batch in SafeAudioDataloader(..., keep_invalid_samples=True):
        valid, is_valid = filter_to_valid(batch)
    ```

    Either way, `.report()` lists the samples that failed to preprocess.

    Note: `len(dataloader)` is the number of batches of the full dataset. When dropping invalid
    samples (the default), fewer batches may be produced, so `len()` is an upper bound that can
    overestimate the number of batches (for example, progress bars may end early). With
    `keep_invalid_samples=True`, the number of batches is always `len(dataloader)`.

    Contains an AudioFileDataset as its .dataset attribute.

    During inference, we allow the user to pass any of these formatas for `samples`:
    - list of file paths
    - Dataframe with file as index
    - Dataframe with (file, start_time, end_time) of clips as MultiIndex
    - Dataframe with (file, start_time, end_time) as columns
    - Dataframe with (file, start_time) as column
    - Dataframe with (file) as column
    - CategoricalLabels object

    If start_times are not specified, it will automatically determine the number of clips that can
    be created from the file (with overlap between subsequent clips based on overlap_fraction)

    Args:
        samples: any of the following:
            - list of file paths
            - Dataframe with file, start_time, end_time of clips as index
            - Dataframe with (file, start_time, end_time) as columns
            - Dataframe with (file, start_time) as columns
            - Dataframe with file as index
            - Dataframe with (file) as column
            - CategoricalLabels object
        preprocessor: preprocessor object, eg AudioPreprocessor or SpectrogramPreprocessor
        overlap_fraction, clip_overlap, clip_step, final_clip:
            see `opensoundscape.utils.generate_clip_times_df`
        bypass_augmentations: if True, don't apply any augmentations [default: True]
        raise_errors: if True, raises an error if a sample fails to preprocess. If False
            [default], handles invalid samples as described above.
        keep_invalid_samples: if False [default], drops samples that fail to preprocess.
            If True, batches include invalid samples (.data=None) and are not topped up, so
            the number of batches always equals len(dataloader). A custom `collate_fn`
            must then be able to handle invalid samples.
        collate_fn: function to collate list of AudioSample objects into batches
            (applied in the main process, after dropping invalid samples)
            if None, uses collate_fn=collate_audio_samples to return
                a tuple of (data, labels) tensors
            default is identity, which returns list of AudioSample objects (no collation)
        audio_root: optionally pass a root directory (pathlib.Path or str)
            - `audio_root` is prepended to each file path
            - if None (default), samples must contain full paths to files
        **kwargs: any arguments to torch.utils.data.DataLoader
            - note that Lightning also passes some kwargs such as `dataset`
            which is handled explicitly

    Returns:
        DataLoader that returns lists of AudioSample objects when iterated
        (if collate_fn is identity)
    """

    def __init__(
        self,
        samples,
        preprocessor,
        clip_overlap=None,
        overlap_fraction=None,
        clip_step=None,
        final_clip="extend",
        bypass_augmentations=True,
        raise_errors=False,
        collate_fn=identity,
        audio_root=None,
        keep_invalid_samples=False,
        **kwargs,
        # TODO: persistent_workers=True?
    ):

        assert type(samples) in (list, np.ndarray, pd.DataFrame, CategoricalLabels), (
            "`samples` must be either: "
            "(a) list or np.array of files, or DataFrame with (b) file as Index, "
            "(c) (file,start_time,end_time) as MultiIndex, or with these as columns, or "
            "(d) CategoricalLabels object"
        )

        # if (file,start_time,end_time) are in the columns, convert to MultiIndex
        if isinstance(samples, pd.DataFrame):
            if all(
                col in samples.columns for col in ["file", "start_time", "end_time"]
            ):
                samples.set_index(["file", "start_time", "end_time"], inplace=True)
        # if (file)

        if isinstance(samples, CategoricalLabels):
            # extract sparse multihot label df
            samples = samples.mutihot_df_sparse

        if collate_fn is None:
            collate_fn = collate_audio_samples

        # setting these attributes seems to be necessary when using Lightning,
        # even though we don't need them as attributes in the DataLoader
        # this could be confusing because user should not modify dl.preprocessor,
        # it is used to initialize self.dataset only
        self.samples = samples
        """do not override or modify this attribute, as it will have no effect"""
        self.preprocessor = preprocessor
        """do not override or modify this attribute, as it will have no effect"""

        # Lightning also uses this attribute to re-create the dataloader
        self.keep_invalid_samples = keep_invalid_samples
        """if True, batches include samples that failed to preprocess (with .data=None)"""

        if "invalid_sample_behavior" in kwargs:
            # support the argument used through v0.13
            behavior = kwargs.pop("invalid_sample_behavior")
            warnings.warn(
                "`invalid_sample_behavior` is deprecated and will be removed in a future "
                "version. Use `raise_errors` and `keep_invalid_samples` instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            raise_errors = raise_errors or behavior == "raise"

        # When Lightning replaces the sampler, it re-creates the dataloader, passing the
        # existing dataset. Re-use it, since Lightning does not pass the arguments that
        # were used to create it (eg clip_overlap, bypass_augmentations, raise_errors)
        dataset = kwargs.pop("dataset", None)
        if dataset is not None and collate_fn is identity:
            # Lightning reads `.collate_fn` from the old dataloader, which is always `identity`
            # (see below); recover the user's collate_fn, remembered on the dataset
            collate_fn = getattr(dataset, "_batch_collate_fn", identity)
        if dataset is None:
            dataset = AudioFileDataset(
                samples=samples,
                preprocessor=preprocessor,
                clip_overlap=clip_overlap,
                overlap_fraction=overlap_fraction,
                clip_step=clip_step,
                final_clip=final_clip,
                audio_root=audio_root,
                bypass_augmentations=bypass_augmentations,
                raise_errors=raise_errors,
            )

        if len(dataset) < 1:
            warnings.warn(
                "prediction_dataset has zero samples. No predictions will be generated."
            )

        # initialize the pytorch.utils.data.DataLoader
        # worker processes return lists of samples. We apply the user's collate_fn in the
        # main process, in __iter__, because it might not handle invalid samples
        super().__init__(dataset=dataset, collate_fn=identity, **kwargs)
        self.batch_collate_fn = collate_fn
        dataset._batch_collate_fn = collate_fn  # survives re-creation by Lightning

    def _iter_with_invalid(self):
        """generator of batches including any samples that failed to preprocess

        Yields:
            lists of AudioSample, without applying collate_fn. Samples that failed to
            preprocess have .data=None; use filter_to_valid(batch) to separate them.
        """
        for batch in super().__iter__():
            for sample in batch:
                if sample.data is None:
                    # keep record for .report(). Recorded here rather than in
                    # dataset.__getitem__, which may run in worker processes
                    self.dataset.preprocessing_failures[sample.key] = (
                        sample.preprocessing_exception
                    )
            yield batch

    def _iter_valid(self):
        """generator of lists of valid samples, topped up to batch_size samples per batch"""
        pending = []
        for batch in self._iter_with_invalid():
            # filter batch to valid samples, dropping invalid
            pending.extend(filter_to_valid(batch)[0])
            if self.batch_size is None:
                # using a custom batch_sampler: don't move samples between batches
                # instead return any valid samples from one upstream batch
                if len(pending) > 0:
                    yield pending
                    pending = []
            # wait until we have enough valid samples to form a full batch
            # then return it; keep any leftover valid samples for the next batch
            elif len(pending) >= self.batch_size:
                yield pending[: self.batch_size]
                pending = pending[self.batch_size :]
        if len(pending) > 0 and not self.drop_last:
            yield pending  # final, possibly incomplete batch

    def __iter__(self):
        """iterate batches; drops invalid samples unless self.keep_invalid_samples is True"""
        batches = (
            self._iter_with_invalid()
            if self.keep_invalid_samples
            else self._iter_valid()
        )
        for batch in batches:
            yield self.batch_collate_fn(batch)

    def report(self, log=None):
        """list samples that failed to preprocess; warns if there are any

        Only includes samples that have been loaded by iterating the dataloader

        Args:
            log: optional file path, saves a csv of the failed samples if there are any

        Returns:
            DataFrame with the same index as the failed samples in self.dataset.label_df
            and a column "error" describing the error
        """
        failures = self.dataset.preprocessing_failures
        index = self.dataset.label_df.index
        if isinstance(index, pd.MultiIndex):
            index = pd.MultiIndex.from_tuples(list(failures), names=index.names)
        else:
            index = pd.Index(list(failures), name=index.name)
        invalid_samples = pd.DataFrame(
            {"error": list(failures.values())}, index=index, dtype=object
        )

        if len(invalid_samples) > 0:
            msg = (
                f"{len(invalid_samples)} sample(s) failed to preprocess. "
                f"First error: {invalid_samples['error'].iloc[0]}."
            )
            if log is not None:
                invalid_samples.to_csv(log)
                msg += f" The invalid samples are logged in {log}"
            warnings.warn(msg)
        return invalid_samples


def filter_to_valid(batch):
    """separate the valid samples in a batch from those that failed to preprocess

    Args:
        batch: list of AudioSample, from SafeAudioDataloader with keep_invalid_samples=True

    Returns:
        (valid, is_valid): list of the AudioSamples that were preprocessed successfully,
            and list of bool with one value per sample in `batch`
    """
    is_valid = [sample.data is not None for sample in batch]
    return [s for s, ok in zip(batch, is_valid) if ok], is_valid


def collate_audio_samples_to_dict(samples):
    """
    generate batched tensors of data and labels (in a dictionary).
    returns collated samples: a dictionary with keys "samples" and "labels"

    assumes that s.data is a Tensor and s.labels is a list/array
    for each sample S, and that every sample has labels for the same classes.

    Args:

        samples: iterable of AudioSample objects (or other objects
        with attributes .data as Tensor and .labels as list/array)

    Returns:
        dictionary of {
            "samples":batched tensor of samples,
            "labels": batched tensor of labels,
        }
    """
    return {
        "samples": torch.stack([s.data for s in samples]),
        "labels": torch.Tensor(np.vstack([s.labels.values for s in samples])),
    }


def collate_audio_samples(samples):
    """
    generate batched tensors of data and labels from list of AudioSample

    assumes that s.data is a Tensor and s.labels is a list/array
    for each item in samples, and that every sample has labels for the same classes.

    Args:
        samples: iterable of AudioSample objects (or other objects
            with attributes .data as Tensor and .labels as list/array)

    Returns:
        (samples, labels) tensors of shape (batch_size, *) & (batch_size, n_classes)
    """
    return (
        torch.stack([s.data for s in samples]),
        torch.Tensor(np.vstack([s.labels.values for s in samples])),
    )
