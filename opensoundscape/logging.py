"""Logging interfaces and helpers for exporting content."""

import json
import warnings
from abc import ABC, abstractmethod
from datetime import datetime
from functools import wraps
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import pandas as pd

from opensoundscape.audio import Audio
from opensoundscape.spectrogram import Spectrogram


class BaseLogger(ABC):
    """Base interface for logging OpenSoundscape model operations."""

    def setup(self, model=None, stage=None, **kwargs) -> None:
        """Prepare to log one outermost model operation.

        Args:
            model: model that will be trained or used for inference.
            stage: operation name, such as ``"train"`` or ``"predict"``.
            **kwargs: logger-specific setup options.
        """

    @abstractmethod
    def log(self, message: str, step: int | None = None, **kwargs: Any) -> None:
        """Log a text message or event.

        Args:
            message: status, note, or other human-readable event message.
            step: optional model step associated with the message.
            **kwargs: additional structured fields associated with the event.
        """

    @abstractmethod
    def log_metrics(
        self, metrics: dict[str, Any], step: int | None = None, **kwargs: Any
    ) -> None:
        """Log a mapping of metric names to values.

        Args:
            metrics: metric names and their scalar or structured values.
            step: optional model step associated with the metrics.
            **kwargs: additional logger-specific logging options.
        """

    def update_config(self, values: dict[str, Any]) -> None:
        """Update run configuration when supported by the logger.

        Args:
            values: configuration names and values to record.
        """

    def log_samples(self, name: str, dataset, **kwargs) -> None:
        """Log a sample table when supported by the logger.

        Args:
            name: key under which the sample table is recorded.
            dataset: dataset from which the table is generated.
            **kwargs: options passed to the logger's table implementation.
        """

    def log_predictions(self, scores, model) -> None:
        """Log prediction summaries when supported by the logger.

        Args:
            scores: prediction scores indexed by sample and class.
            model: model that generated the predictions.
        """

    def finish(self, model=None, stage=None, **kwargs) -> None:
        """Release resources after a model operation.

        Args:
            model: model that completed the operation.
            stage: operation name passed to :meth:`setup`.
            **kwargs: logger-specific finish options.
        """


def _module_hook_mappings(model):
    """Capture module and parameter hooks currently attached to a model.

    The snapshot lets :class:`WandBLogger` remove hooks added by ``watch``
    without disturbing hooks that were already present.

    Args:
        model: model whose network hooks should be captured.

    Returns:
        Tuples of hook owner, hook mapping name, and existing hook IDs.
    """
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
    """Find module and parameter hooks added since a previous snapshot.

    Args:
        model: model whose network hooks should be inspected.
        previous_mappings: hook snapshot returned by
            :func:`_module_hook_mappings` before the operation.

    Returns:
        Tuples of hook owner, hook mapping name, and newly added hook IDs.
    """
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
    """Append timestamped messages, metrics, and training config to a file."""

    def __init__(self, log_file: str | Path):
        """Create a file logger.

        Args:
            log_file: file to which timestamped records are appended.
        """
        self.log_file = Path(log_file)

    def setup(self, model=None, stage=None, **kwargs):
        """Write model training configuration when a training operation starts.

        Args:
            model: model being trained or evaluated.
            stage: operation name, such as ``"train"`` or ``"predict"``.
            **kwargs: ignored file logger setup options.
        """
        if model is None or stage != "train":
            return
        config_fn = getattr(model, "_generate_training_cfg_dict", None)
        if callable(config_fn):
            self.log("Training configuration", stage=stage, config=config_fn())

    def log(self, message: str, step: int | None = None, **kwargs: Any) -> None:
        """Append a timestamped text or event record.

        Args:
            message: human-readable status or event message.
            step: optional model step associated with the message.
            **kwargs: structured fields included with the message.
        """
        record = dict(kwargs)
        record["message"] = message
        if step is not None:
            record["step"] = step
        self._write_record(record)

    def log_metrics(
        self, metrics: dict[str, Any], step: int | None = None, **kwargs: Any
    ) -> None:
        """Append a timestamped metric record.

        Args:
            metrics: metric names and values to append.
            step: optional model step associated with the metrics.
            **kwargs: additional structured fields included in the record.
        """
        record = dict(metrics)
        if step is not None:
            record.setdefault("step", step)
        record.update(kwargs)
        self._write_record(record)

    def _write_record(self, record: dict[str, Any]) -> None:
        """Append one record with the established local timestamp format.

        Args:
            record: JSON-serializable fields to append.
        """
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        with self.log_file.open("a", encoding="utf-8") as file:
            file.write(f"{timestamp} {json.dumps(record, default=str)}\n")


class WandBLogger(BaseLogger):
    """Log messages, metrics, sample tables, and watched hooks to W&B."""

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
        """Create a logger around an existing W&B run.

        Args:
            run: active Weights & Biases run with ``log`` and optional ``watch``.
            watch_freq: number of steps between gradient/parameter logs, or None
                to disable ``watch``.
            log_graph: whether W&B should log the model graph.
            n_preview_samples: maximum number of examples in logged sample tables.
            top_samples_classes: classes to include in prediction tables; defaults
                to the first five model classes.
            n_top_samples: number of highest-scoring examples per class.
            gradcam: whether to include GradCAM images when the dependency exists.
        """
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
        """Record model configuration and install training watch hooks.

        Args:
            model: model whose configuration and network are logged.
            stage: operation name; hooks are installed for ``"train"`` only.
            **kwargs: ignored W&B setup options.
        """
        if model is not None and hasattr(model, "_generate_training_cfg_dict"):
            self.update_config(model._generate_training_cfg_dict())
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
        """Update the active run's configuration when it supports updates.

        Args:
            values: configuration names and values to record.
        """
        config = getattr(self.run, "config", None)
        if config is not None and callable(getattr(config, "update", None)):
            config.update(values)

    def log(self, message: str, step: int | None = None, **kwargs: Any) -> None:
        """Log a text event to the active W&B run.

        Args:
            message: human-readable status or event message.
            step: optional model step associated with the message.
            **kwargs: additional fields included with the event.
        """
        values = dict(kwargs)
        values["message"] = message
        self.run.log(values, step=step)

    def log_metrics(
        self, metrics: dict[str, Any], step: int | None = None, **kwargs: Any
    ) -> None:
        """Log metrics to the active W&B run.

        Args:
            metrics: metric names and values to send to W&B.
            step: optional model step associated with the metrics.
            **kwargs: additional W&B logging options.
        """
        self.run.log(metrics, step=step, **kwargs)

    def log_samples(self, name, dataset, **kwargs):
        """Log a sample table to W&B.

        Args:
            name: key under which the table is recorded.
            dataset: dataset sampled to build the table.
            **kwargs: options passed to :func:`wandb_table`.
        """
        self.log_metrics(
            {
                name: wandb_table(
                    dataset,
                    n=self.n_preview_samples,
                    **kwargs,
                )
            }
        )

    def log_predictions(self, scores, model):
        """Log top-scoring samples for configured classes.

        Args:
            scores: prediction scores indexed by sample and class.
            model: model that generated the predictions.
        """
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
                f"Top_scoring_{str(class_name).replace(' ', '_')}",
                dataset,
                classes_to_extract=[class_name],
                drop_labels=True,
                gradcam_model=model if self.gradcam else None,
            )

    def _remove_watch_hooks(self, model):
        """Remove only hooks added by this logger's W&B watch call.

        Args:
            model: model whose network was watched.
        """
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
        """Remove watch hooks at the end of a training operation.

        Args:
            model: model whose network was watched.
            stage: operation name passed to :meth:`setup`.
            **kwargs: ignored W&B finish options.
        """
        if not self._watch_requested:
            return
        self._remove_watch_hooks(model)


def logger_lifecycle(stage: str):
    """Wrap an operation with one logger setup/finish pair.

    Only the outermost decorated call owns the logger lifecycle. Nested calls
    (for example, validation calling ``predict`` during ``train``) run inside
    that lifecycle and retain its stage. An active flag prevents re-entry from
    starting another setup/finish pair and is cleared even when setup, the
    operation, or finish raises.

    Args:
        stage: operation name passed to the logger, such as ``"train"`` or
            ``"predict"``. A nested operation retains the outer stage.
    """

    def decorate(method):
        @wraps(method)
        def wrapped(self, *args, **kwargs):
            if getattr(self, "_logger_operation_active", False):
                return method(self, *args, **kwargs)

            logger = getattr(self, "model_logger", None)
            if logger is None:
                return method(self, *args, **kwargs)
            if not isinstance(logger, BaseLogger):
                raise TypeError("model.model_logger must be an instance of BaseLogger")

            # Mark setup active first so a logger that re-enters a decorated
            # model method cannot recursively start another setup cycle.
            self._logger_operation_active = True
            try:
                logger.setup(model=self, stage=stage)
            except Exception:
                del self._logger_operation_active
                raise

            try:
                return method(self, *args, **kwargs)
            finally:
                try:
                    logger.finish(model=self, stage=stage)
                finally:
                    del self._logger_operation_active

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
    """Create a W&B table with audio, spectrograms, labels, and optional GradCAMs.

    Args:
        dataset: dataset that yields audio samples, such as AudioFileDataset.
        n: maximum number of randomly selected samples; None keeps all samples.
        classes_to_extract: classes whose labels or scores are included as columns.
        random_state: optional seed for reproducible subsampling.
        raise_exceptions: if True, propagate sample preprocessing errors.
        drop_labels: if True, omit the labels column.
        gradcam_model: optional model used to generate GradCAM images. Requires
            the optional ``grad-cam`` package.

    Returns:
        A W&B Table containing the selected sample data.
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
