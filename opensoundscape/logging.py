"""Logging interfaces and helpers for exporting content."""

import json
import random
import warnings
from abc import ABC, abstractmethod
from collections.abc import Mapping
from contextlib import contextmanager
from datetime import datetime
from functools import wraps
from importlib.util import find_spec
from inspect import signature
from numbers import Integral
from pathlib import Path
from threading import RLock, get_ident
from typing import Any

import pandas as pd
import numpy as np
import torch

from opensoundscape.audio import Audio
from opensoundscape.spectrogram import Spectrogram

_operation_lock = RLock()
_active_models: dict[int, tuple[Any, int]] = {}
_active_loggers: dict[int, tuple[Any, Any]] = {}


class _LoggerBusyError(RuntimeError):
    """A lifecycle request would interfere with another active operation."""


def _validate_log_interval(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError("log_interval must be a positive integer")
    return int(value)


def _add_cleanup_note(operation_error, cleanup_error):
    # User interrupts must survive even when an ordinary operation already failed.
    if isinstance(cleanup_error, KeyboardInterrupt) and not isinstance(
        operation_error, KeyboardInterrupt
    ):
        raise cleanup_error from operation_error
    if not isinstance(cleanup_error, Exception) and isinstance(
        operation_error, Exception
    ):
        raise cleanup_error from operation_error
    note = (
        "Logger cleanup also failed with "
        f"{type(cleanup_error).__name__}: {cleanup_error}"
    )
    add_note = getattr(operation_error, "add_note", None)
    if callable(add_note):
        add_note(note)
    else:
        if cleanup_error.__context__ is operation_error:
            cleanup_error.__context__ = operation_error.__context__
        operation_error.__context__ = cleanup_error


@contextmanager
def _preserve_random_state():
    """Keep preview preprocessing from changing subsequent training samples."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = (
        list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    )
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _normalize_wandb_value(value):
    """Convert nested mapping keys to strings for W&B JSON serialization."""
    if isinstance(value, Mapping):
        normalized = {}
        for key, item in value.items():
            name = str(key)
            if name in normalized:
                raise ValueError(
                    f"Mapping keys collide after conversion to strings: {name!r}"
                )
            normalized[name] = _normalize_wandb_value(item)
        return normalized
    if isinstance(value, list):
        return [_normalize_wandb_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_normalize_wandb_value(item) for item in value)
    return value


class BaseLogger(ABC):
    """Base interface for logging OpenSoundscape model operations."""

    log_interval = 50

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
    root = model if callable(getattr(model, "modules", None)) else model.network
    for module in root.modules():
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


def _clear_model_hooks(model):
    """Clear hooks on a detached save copy, including hook registration mode."""
    for owner, attribute, _ in _module_hook_mappings(model):
        hooks = getattr(owner, attribute, None)
        if isinstance(hooks, dict):
            hooks.clear()
        if isinstance(owner, torch.nn.Module):
            owner._is_full_backward_hook = None
            owner.__dict__.pop("_wandb_watch_called", None)
            owner.__dict__.pop("_wandb_hook_names", None)


class FileLogger(BaseLogger):
    """Append timestamped messages, metrics, and training config to a file."""

    def __init__(self, log_file: str | Path, *, log_interval: int = 50):
        """Create a file logger.

        Args:
            log_file: file to which timestamped records are appended.
            log_interval: training batches between metric records.
        """
        self.log_file = Path(log_file)
        self.log_interval = _validate_log_interval(log_interval)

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

    def update_config(self, values: dict[str, Any]) -> None:
        """Append a configuration update as a structured record.

        Args:
            values: configuration names and values to append.
        """
        self.log("Configuration updated", config=values)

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
    """Log messages, metrics, sample tables, and watched hooks to W&B.

    This logger wraps an already-active W&B run; the caller owns run creation
    and closure. W&B's implicit run step is the sole history-step counter.
    OpenSoundscape model steps are recorded as the ``model_step`` metric.
    """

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
        log_interval=50,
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
            log_interval: training batches between metric records.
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
        self.log_interval = _validate_log_interval(log_interval)
        self._hook_mappings = []
        self._watch_requested = False
        self._watch_model = None
        self._watch_metadata: list[tuple[Any, str, bool, Any]] = []

    def _ensure_run_active(self):
        # SDKs otherwise warn and discard log calls made after finish().
        if getattr(self.run, "_is_finished", False) is True:
            raise RuntimeError("The W&B run is finished; create a new run and logger")

    def setup(self, model=None, stage=None, **kwargs):
        """Record model configuration and install training watch hooks.

        Args:
            model: model whose configuration and network are logged.
            stage: operation name; hooks are installed for ``"train"`` only.
            **kwargs: ignored W&B setup options.
        """
        self._ensure_run_active()
        with _operation_lock:
            if self._watch_requested:
                raise _LoggerBusyError("WandBLogger already watches an active model")
        if model is not None and hasattr(model, "_generate_training_cfg_dict"):
            self.update_config(model._generate_training_cfg_dict())
        if stage != "train" or self.watch_freq is None:
            return

        watch = getattr(self.run, "watch", None)
        if not callable(watch):
            return

        modules = list(model.network.modules())
        if any(
            getattr(module, "_wandb_hook_names", None)
            or getattr(module, "_wandb_watch_called", False)
            for module in modules
        ):
            raise _LoggerBusyError("The model already has an external W&B watch")
        previous_mappings = _module_hook_mappings(model)
        with _operation_lock:
            if self._watch_requested:
                raise _LoggerBusyError("WandBLogger already watches an active model")
            self._watch_requested = True
            self._watch_model = model
            self._watch_metadata = []
            for module in modules:
                for attribute in ("_wandb_watch_called", "_wandb_hook_names"):
                    value = vars(module).get(attribute)
                    self._watch_metadata.append(
                        (
                            module,
                            attribute,
                            attribute in vars(module),
                            list(value) if isinstance(value, list) else value,
                        )
                    )
        try:
            watch(
                model.network,
                log="all",
                log_freq=self.watch_freq,
                log_graph=self.log_graph,
            )
        except BaseException as error:
            self._hook_mappings = _new_hook_mappings(model, previous_mappings)
            try:
                self._remove_watch_hooks(model)
            except BaseException as cleanup_error:
                _add_cleanup_note(error, cleanup_error)
            raise
        else:
            self._hook_mappings = _new_hook_mappings(model, previous_mappings)

    def update_config(self, values):
        """Update the active run's configuration when it supports updates.

        Args:
            values: configuration names and values to record.
        """
        self._ensure_run_active()
        config = getattr(self.run, "config", None)
        if config is not None and callable(getattr(config, "update", None)):
            config.update(_normalize_wandb_value(values), allow_val_change=True)

    def log(self, message: str, step: int | None = None, **kwargs: Any) -> None:
        """Log a text event to the active W&B run.

        Args:
            message: human-readable status or event message.
            step: optional model step associated with the message.
            **kwargs: additional fields included with the event.
        """
        values = dict(kwargs)
        values["message"] = message
        if step is not None:
            values["model_step"] = step
        self._ensure_run_active()
        self.run.log(_normalize_wandb_value(values))

    def log_metrics(
        self, metrics: dict[str, Any], step: int | None = None, **kwargs: Any
    ) -> None:
        """Log metrics to the active W&B run.

        Args:
            metrics: metric names and values to send to W&B.
            step: optional model step associated with the metrics.
            **kwargs: reserved for future options; W&B ``commit`` is managed by
                this logger and cannot be overridden.
        """
        if "commit" in kwargs:
            raise ValueError(
                "WandBLogger owns history-step commits; do not pass commit explicitly"
            )
        self._ensure_run_active()
        values = dict(metrics)
        if step is not None:
            values["model_step"] = step
        self.run.log(_normalize_wandb_value(values), **kwargs)

    def log_samples(self, name, dataset, **kwargs):
        """Log a sample table to W&B.

        Args:
            name: key under which the table is recorded.
            dataset: dataset sampled to build the table.
            **kwargs: options passed to :func:`wandb_table`.
        """
        with _preserve_random_state():
            self.log_metrics(
                {
                    name: wandb_table(
                        dataset,
                        n=self.n_preview_samples,
                        **kwargs,
                    )
                }
            )

    def log_predictions(self, scores, model, audio_root=None):
        """Log top-scoring samples for configured classes.

        Args:
            scores: prediction scores indexed by sample and class.
            model: model that generated the predictions.
            audio_root: optional root prepended to relative audio paths.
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
                audio_root=audio_root,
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
            for module, attribute, existed, value in self._watch_metadata:
                if existed:
                    setattr(module, attribute, value)
                else:
                    module.__dict__.pop(attribute, None)
            self._watch_metadata = []
            self._watch_requested = False
            self._watch_model = None

    def finish(self, model=None, stage=None, **kwargs):
        """Remove watch hooks at the end of a training operation.

        Args:
            model: model whose network was watched.
            stage: operation name passed to :meth:`setup`.
            **kwargs: ignored W&B finish options.
        """
        if not self._watch_requested:
            return
        if self._watch_model is not model:
            raise _LoggerBusyError("Only the watched model can finish this logger")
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
        method_signature = signature(method)
        has_legacy_session = "wandb_session" in method_signature.parameters

        @wraps(method)
        def wrapped(self, *args, **kwargs):
            if getattr(self, "_logger_operation_active", False):
                return method(self, *args, **kwargs)

            temporary_logger = False
            original_logger = getattr(self, "model_logger", None)
            if has_legacy_session:
                bound = method_signature.bind_partial(self, *args, **kwargs)
                legacy_session = bound.arguments.get("wandb_session")
                if legacy_session is not None:
                    warnings.warn(
                        "wandb_session is deprecated; assign the logger to "
                        "model.logger (or model.model_logger for Lightning models).",
                        DeprecationWarning,
                        stacklevel=2,
                    )
                    current_logger = getattr(self, "model_logger", None)
                    if isinstance(legacy_session, BaseLogger):
                        legacy_logger = legacy_session
                    else:
                        legacy_logger = WandBLogger(legacy_session)
                    same_wandb_run = (
                        isinstance(current_logger, WandBLogger)
                        and current_logger.run is legacy_session
                    )
                    if (
                        current_logger is not None
                        and current_logger is not legacy_logger
                        and not same_wandb_run
                    ):
                        raise ValueError(
                            "wandb_session cannot be combined with a different "
                            "model logger; assign one logger to the model instead"
                        )
                    if current_logger is None:
                        self.model_logger = legacy_logger
                        temporary_logger = True

            logger = getattr(self, "model_logger", None)
            if logger is None:
                return method(self, *args, **kwargs)
            if not isinstance(logger, BaseLogger):
                raise TypeError("model.model_logger must be an instance of BaseLogger")

            with _operation_lock:
                if id(logger) in _active_loggers:
                    if temporary_logger:
                        self.model_logger = original_logger
                    raise _LoggerBusyError(
                        "Concurrent or overlapping operations must use separate loggers"
                    )
                _active_loggers[id(logger)] = (logger, self)

            # Mark setup active first so a logger that re-enters a decorated
            # model method cannot recursively start another setup cycle.
            self._logger_operation_active = True
            operation_error = None
            setup_denied = False
            try:
                try:
                    logger.setup(model=self, stage=stage)
                except _LoggerBusyError:
                    setup_denied = True
                    raise
                return method(self, *args, **kwargs)
            except BaseException as error:
                operation_error = error
                raise
            finally:
                try:
                    if not setup_denied:
                        logger.finish(model=self, stage=stage)
                except BaseException as cleanup_error:
                    if operation_error is None:
                        raise
                    _add_cleanup_note(operation_error, cleanup_error)
                finally:
                    with _operation_lock:
                        _active_loggers.pop(id(logger), None)
                    self.__dict__.pop("_logger_operation_active", None)
                    if temporary_logger:
                        self.model_logger = original_logger

        @wraps(method)
        def guarded(self, *args, **kwargs):
            # Keep locks outside model/logger state so saved models and spawned
            # DataLoader workers never need to pickle a threading lock.
            with _operation_lock:
                active = _active_models.get(id(self))
                if active is not None and active[1] != get_ident():
                    raise _LoggerBusyError(
                        "Concurrent operations on the same model are not supported"
                    )
                outermost = active is None
                if outermost:
                    _active_models[id(self)] = (self, get_ident())
            try:
                return wrapped(self, *args, **kwargs)
            finally:
                if outermost:
                    with _operation_lock:
                        _active_models.pop(id(self), None)

        return guarded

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
        table_columns.append(str(c))

    if len(set(table_columns)) != len(table_columns):
        raise ValueError("Table columns must be unique after conversion to strings")
    sample_table = pd.DataFrame(columns=table_columns)
    successful_indices = []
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
            successful_indices.append(i)

        except Exception:  # optionally skip samples that fail to preprocess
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
                samples = dataset.label_df.iloc[successful_indices].copy()
                samples = gradcam_model.generate_cams(
                    samples,
                    classes=[c],
                    audio_root=getattr(dataset, "audio_root", None),
                )
                cam_images = []
                for s in samples:
                    array = s.cam.create_rgb_heatmaps(class_subset=[c])
                    cam_images.append(wandb.Image(array))
                sample_table[f"{c} GradCAM"] = cam_images

    if drop_labels:
        sample_table = sample_table.drop(columns=["labels"])

    return wandb.Table(dataframe=sample_table)
