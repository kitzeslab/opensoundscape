"""Logging interfaces and helpers for exporting content."""

import json
from abc import ABC, abstractmethod
from datetime import datetime
from functools import wraps
from importlib.util import find_spec
from pathlib import Path
from typing import Any
import warnings

import pandas as pd
from opensoundscape.audio import Audio
from opensoundscape.spectrogram import Spectrogram


class BaseLogger(ABC):
    """Base class for logging metrics from OpenSoundscape models."""

    def setup(self, model=None, stage=None, **kwargs) -> None:
        """Prepare the logger for a model operation."""

    @abstractmethod
    def log(self, metrics: dict[str, Any], step: int | None = None, **kwargs) -> None:
        """Log a mapping of metric names to values."""

    def update_config(self, values: dict[str, Any]) -> None:
        """Update run configuration when the logger supports it."""

    def log_samples(self, name: str, dataset, **kwargs) -> None:
        """Log a sample table when the logger supports tables."""

    def log_predictions(self, scores, model) -> None:
        """Log prediction tables when the logger supports them."""

    def finish(self, model=None, stage=None, **kwargs) -> None:
        """Finish a model operation."""


def _module_hook_mappings(model):
    """Snapshot hook IDs so logger cleanup can leave user hooks untouched."""
    if model is None or not hasattr(model, "network"):
        return []

    hook_attributes = (
        "_forward_hooks",
        "_forward_pre_hooks",
        "_backward_hooks",
        "_backward_pre_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_pre_hooks_with_kwargs",
        "_forward_hooks_always_called",
    )
    mappings = []
    for module in model.network.modules():
        for attribute in hook_attributes:
            hooks = getattr(module, attribute, None)
            if isinstance(hooks, dict):
                mappings.append((module, attribute, set(hooks)))
        for parameter in module.parameters(recurse=False):
            hooks = getattr(parameter, "_backward_hooks", None)
            mappings.append(
                (
                    parameter,
                    "_backward_hooks",
                    set(hooks) if isinstance(hooks, dict) else set(),
                )
            )
    return mappings


def _new_hook_mappings(model, previous_mappings):
    """Find hooks added since a snapshot, including hooks on parameters."""
    previous = {
        (id(owner), attribute): hook_ids
        for owner, attribute, hook_ids in previous_mappings
    }
    return [
        (
            owner,
            attribute,
            hook_ids.difference(previous.get((id(owner), attribute), set())),
        )
        for owner, attribute, hook_ids in _module_hook_mappings(model)
        if hook_ids.difference(previous.get((id(owner), attribute), set()))
    ]


class FileLogger(BaseLogger):
    """Append timestamped metric records to a text file."""

    def __init__(self, log_file):
        self.log_file = Path(log_file)

    def log(self, metrics, step=None, **kwargs):
        record = dict(metrics)
        if step is not None:
            record.setdefault("step", step)
        record.update(kwargs)
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        with self.log_file.open("a", encoding="utf-8") as file:
            file.write(f"{timestamp} {json.dumps(record, default=str)}\n")


class WandBLogger(BaseLogger):
    """Log OpenSoundscape metrics, sample tables, and model hooks to W&B."""

    def __init__(
        self,
        run,
        *,
        watch_freq=10,
        log_graph=False,
        n_preview_samples=8,
        top_samples_classes=None,
        n_top_samples=3,
        gradcam=True,
    ):
        if not callable(getattr(run, "log", None)):
            raise TypeError("run must provide a callable .log() method")
        self.run = run
        self.watch_freq = watch_freq
        self.log_graph = log_graph
        self.n_preview_samples = n_preview_samples
        self.top_samples_classes = top_samples_classes
        self.n_top_samples = n_top_samples
        self.gradcam = gradcam
        self._hook_mappings = []
        self._watch_requested = False

    def setup(self, model=None, stage=None, **kwargs):
        if model is not None and hasattr(model, "_generate_wandb_config"):
            self.update_config(model._generate_wandb_config())
        if stage != "train" or self.watch_freq is None:
            return

        previous_mappings = _module_hook_mappings(model)
        self._watch_requested = True
        try:
            self.run.watch(
                model.network,
                log="all",
                log_freq=self.watch_freq,
                log_graph=self.log_graph,
            )
        except Exception:
            self._hook_mappings = _new_hook_mappings(model, previous_mappings)
            self._remove_watch_hooks(model)
            raise
        else:
            self._hook_mappings = _new_hook_mappings(model, previous_mappings)

    def update_config(self, values):
        config = getattr(self.run, "config", None)
        if config is not None and callable(getattr(config, "update", None)):
            config.update(values)

    def log(self, metrics, step=None, **kwargs):
        self.run.log(metrics, step=step, **kwargs)

    def log_samples(self, name, dataset, **kwargs):
        self.log(
            {
                name: wandb_table(
                    dataset,
                    n=self.n_preview_samples,
                    **kwargs,
                )
            }
        )

    def log_predictions(self, scores, model):
        from opensoundscape.ml.datasets import AudioFileDataset

        classes = self.top_samples_classes
        if classes is None:
            classes = model.classes[:5]
        for class_name in classes:
            top_samples = scores.nlargest(n=self.n_top_samples, columns=[class_name])
            dataset = AudioFileDataset(
                samples=top_samples,
                preprocessor=model.preprocessor,
                bypass_augmentations=True,
            )
            self.log_samples(
                f"Top_scoring_{class_name.replace(' ', '_')}",
                dataset,
                classes_to_extract=[class_name],
                drop_labels=True,
                gradcam_model=model if self.gradcam else None,
            )

    def _remove_watch_hooks(self, model):
        try:
            unwatch = getattr(self.run, "unwatch", None)
            if callable(unwatch):
                unwatch(model.network)
        finally:
            for owner, attribute, hook_ids in self._hook_mappings:
                hooks = getattr(owner, attribute, None)
                if isinstance(hooks, dict):
                    for hook_id in hook_ids:
                        hooks.pop(hook_id, None)
            self._hook_mappings = []
            self._watch_requested = False

    def finish(self, model=None, stage=None, **kwargs):
        if not self._watch_requested:
            return
        self._remove_watch_hooks(model)


def logger_lifecycle(stage):
    """Run setup and cleanup once around possibly nested model operations."""

    def decorate(method):
        @wraps(method)
        def wrapped(self, *args, **kwargs):
            logger = getattr(self, "logger", None)
            if logger is None:
                return method(self, *args, **kwargs)
            if not isinstance(logger, BaseLogger):
                raise TypeError("model.logger must be an instance of BaseLogger")

            depth = getattr(self, "_logger_operation_depth", 0)
            if depth == 0:
                self._active_logger = logger
                self._logger_operation_stage = stage
                try:
                    logger.setup(model=self, stage=stage)
                except Exception:
                    del self._active_logger
                    del self._logger_operation_stage
                    raise
            self._logger_operation_depth = depth + 1
            try:
                return method(self, *args, **kwargs)
            finally:
                depth = self._logger_operation_depth - 1
                self._logger_operation_depth = depth
                if depth == 0:
                    active_logger = self._active_logger
                    active_stage = self._logger_operation_stage
                    del self._active_logger
                    del self._logger_operation_stage
                    active_logger.finish(model=self, stage=active_stage)

        return wrapped

    return decorate


def wandb_table(
    dataset,
    n=None,
    classes_to_extract=(),
    random_state=None,
    raise_exceptions=False,
    drop_labels=False,
    gradcam_model=None,
):
    """Generate a wandb Table visualizing n random samples from a sample_df

    Args:
        dataset: object to generate samples, eg AudioFileDataset or AudioSplittingDataset
        n: number of samples to generate (randomly selected from df)
            - if None, does not subsample or change order
        bypass_augmentations: if True, augmentations in Preprocessor are skipped
        classes_to_extract: tuple of classes - will create columns containing the scores/labels
        random_state: default None; if integer provided, used for reproducible random sample
        drop_labels: if True, does not include 'label' column in Table
        gradcam_model: if not None, will generate GradCAMs for each sample using gradcam_model.get_cams()
            - requires optional dependency `pip install grad-cam`

    Returns: a W&B Table of preprocessed samples with labels and playable audio

    """
    import wandb

    # select which clips to generate
    if n is None or len(dataset) < n:
        # if not enough samples to make n, just use all of them (don't complain)
        pass
    else:
        # randomly choose entire files from the table of labels
        dataset = dataset.sample(n=n, random_state=random_state)

    # set up columns for WandB display table
    table_columns = [
        "audio",
        "tensor",
        "labels",
        "path",
        "clip start time",
        "clip duration",
    ]
    for c in classes_to_extract:
        table_columns.append(c)

    sample_table = pd.DataFrame(columns=table_columns)
    for i in range(len(dataset)):
        try:
            # generate the content for a new row of the table
            sample = dataset[i]
            audio = Audio.from_file(
                sample.source, offset=sample.start_time, duration=sample.duration
            )

            # use .data as image if image-like; otherwise make spec
            try:
                image = wandb.Image(sample.data * -1)
            except ValueError:
                # the sample is not image-like. Make a spectrogram
                array = Spectrogram.from_audio(audio).to_image(return_type="np")
                image = wandb.Image(array * -1)

            # add contents to this row of the table
            row_info = [
                wandb.Audio(audio.samples, audio.sample_rate),  # audio object
                image,  # spectrogram image
                sample.categorical_labels,
                str(sample.source),
                sample.start_time,
                sample.duration,
            ]
            for c in classes_to_extract:
                row_info += [sample.labels[c]]

            # add new row to wandb Table
            sample_table.loc[len(sample_table)] = row_info

        except:  # by default, ignore exceptions
            if raise_exceptions:
                raise

    # add GradCAMs to table
    if gradcam_model is not None:
        grad_cam_available = find_spec("pytorch_grad_cam") is not None
        if not grad_cam_available:
            # cannot generate CAMs without grad-cam dependency, but this is an optional feature so just warn and skip
            warnings.warn(
                "Generating GradCAMs for the wandb table requires the optional 'grad-cam' dependency. "
                "Install it with `pip install opensoundscape[grad-cam]` or `pip install grad-cam` to enable this feature."
            )
        if grad_cam_available:
            for c in classes_to_extract:
                samples = dataset.label_df
                samples = gradcam_model.generate_cams(samples, classes=[c])
                cam_images = []
                for s in samples:
                    array = s.cam.create_rgb_heatmaps(class_subset=[c])
                    cam_images.append(wandb.Image(array))
                sample_table[f"{c} GradCAM"] = cam_images

    if drop_labels:
        sample_table = sample_table.drop(columns=["labels"])

    return wandb.Table(dataframe=sample_table)
