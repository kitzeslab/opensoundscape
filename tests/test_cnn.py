import importlib.util
import builtins
import sys
from pathlib import Path
import types
import json
import re

import numpy as np
import pandas as pd
import pytest
import shutil
import torch
import torchmetrics

import warnings

import torchmetrics.classification

from opensoundscape.preprocess.preprocessors import SpectrogramPreprocessor
from opensoundscape.ml.datasets import AudioFileDataset
from opensoundscape.ml.loss import ResampleLoss
from opensoundscape.ml import cnn
from opensoundscape.preprocess.utils import PreprocessingError

from opensoundscape.ml.cnn_architectures import alexnet, resnet18
from opensoundscape.ml import cnn_architectures
from opensoundscape.ml.shallow_classifier import MLPClassifier

from opensoundscape.sample import AudioSample
from opensoundscape.ml.cam import CAM
from opensoundscape.logging import BaseLogger, FileLogger, WandBLogger
from opensoundscape import logging as os_logging

from opensoundscape.utils import make_clip_df, identity


class _RecordingLogger(BaseLogger):
    def __init__(self):
        self.events = []
        self.messages = []
        self.metrics = []

    def setup(self, model=None, stage=None, **kwargs):
        self.events.append(("setup", stage))

    def log(self, message, step=None, **kwargs):
        self.messages.append((message, step, kwargs))

    def log_metrics(self, metrics, step=None, **kwargs):
        self.metrics.append((metrics, step))

    def finish(self, model=None, stage=None, **kwargs):
        self.events.append(("finish", stage))


@pytest.fixture(autouse=True)
def _use_untrained_architectures_by_default(monkeypatch, request):
    if request.node.get_closest_marker("network") is not None:
        return

    original_init = cnn.SpectrogramModule.__init__

    def init_without_download(self, *args, **kwargs):
        if kwargs.get("arch_weights", "DEFAULT") == "DEFAULT":
            kwargs["arch_weights"] = None
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(cnn.SpectrogramModule, "__init__", init_without_download)


def test_file_logger_writes_timestamped_records(tmp_path):
    log_file = tmp_path / "logs" / "training.log"
    logger = FileLogger(log_file)

    logger.log_metrics({"loss": 0.25}, step=4)

    line = log_file.read_text(encoding="utf-8").strip()
    timestamp, record = line.split(" ", maxsplit=1)
    assert re.match(r"\d{4}-\d\d-\d\dT", timestamp)
    assert json.loads(record) == {"loss": 0.25, "step": 4}


def test_file_logger_writes_timestamped_messages(tmp_path):
    log_file = tmp_path / "training.log"
    FileLogger(log_file).log("loss plateaued", step=4, action="reduce_lr")

    timestamp, record = log_file.read_text(encoding="utf-8").strip().split(" ", 1)
    assert re.match(r"\d{4}-\d\d-\d\dT", timestamp)
    assert json.loads(record) == {
        "message": "loss plateaued",
        "step": 4,
        "action": "reduce_lr",
    }


def test_file_logger_writes_training_config(tmp_path):
    class Model:
        def _generate_training_cfg_dict(self):
            return {"architecture": "resnet18", "classes": ["bird"]}

    log_file = tmp_path / "training.log"
    FileLogger(log_file).setup(model=Model(), stage="train")

    record = json.loads(log_file.read_text(encoding="utf-8").split(" ", 1)[1])
    assert record == {
        "message": "Training configuration",
        "stage": "train",
        "config": {"architecture": "resnet18", "classes": ["bird"]},
    }


def test_model_logger_alias_is_consistent():
    model = cnn.CNN(
        architecture="resnet18", classes=[0, 1], sample_duration=5.0, sample_rate=22050
    )
    logger = FileLogger("unused.log")

    assert model.logger is model.model_logger is None
    model.model_logger = logger
    assert model.logger is logger
    model.logger = None
    assert model.model_logger is None


@pytest.fixture()
def model_save_path(request, tmp_path):
    """Fixture providing a temporary model save path with proper cleanup.

    Uses pytest's tmp_path fixture to create isolated temporary directories
    for each test, ensuring no conflicts between parallel test runs.
    """
    path = tmp_path / "temp.model"

    # Cleanup function to remove the file if it exists
    def fin():
        if path.exists():
            path.unlink()

    request.addfinalizer(fin)

    return path


@pytest.fixture()
def onnx_save_path(request, tmp_path):
    """Fixture providing a temporary ONNX model save path with proper cleanup.

    Uses pytest's tmp_path fixture to create isolated temporary directories
    for each test, ensuring no conflicts between parallel test runs.
    """
    path = tmp_path / "temp.onnx"

    # Cleanup function to remove the file if it exists
    def fin():
        if path.exists():
            path.unlink()

    request.addfinalizer(fin)

    return path


@pytest.fixture()
def temp_model_dir(request, tmp_path):
    """Fixture providing a temporary directory for model saving with proper cleanup.

    This fixture is used for tests that need to save models to a directory
    rather than a specific file path.
    """
    model_dir = tmp_path / "models"
    model_dir.mkdir(exist_ok=True)

    # Cleanup function to remove the directory and its contents
    def fin():
        if model_dir.exists():
            import shutil

            shutil.rmtree(model_dir)

    request.addfinalizer(fin)

    return model_dir


@pytest.fixture()
def train_df():
    return pd.DataFrame(
        index=["tests/audio/silence_10s.mp3", "tests/audio/silence_10s.mp3"],
        data=[[0, 1], [1, 0]],
    )


@pytest.fixture()
def silence10s_path():
    return "tests/audio/silence_10s.mp3"


@pytest.fixture()
def train_df_clips(train_df):
    clip_df = make_clip_df(train_df.index.values, clip_duration=1.0)
    clip_df[0] = np.random.choice([0, 1], size=len(clip_df))
    clip_df[1] = np.random.choice([0, 1], size=len(clip_df))
    return clip_df


@pytest.fixture()
def train_df_relative():
    clip_df = make_clip_df(
        ["silence_10s.mp3", "silence_10s.mp3"],
        clip_duration=1.0,
        audio_root="tests/audio/",
    )
    clip_df[0] = np.random.choice([0, 1], size=len(clip_df))
    clip_df[1] = np.random.choice([0, 1], size=len(clip_df))
    return clip_df


@pytest.fixture()
def test_df():
    return pd.DataFrame(index=["tests/audio/silence_10s.mp3"])


@pytest.fixture()
def test_sample_tuple():
    return ("tests/audio/silence_10s.mp3", 0)


@pytest.fixture()
def short_file_df():
    return pd.DataFrame(index=["tests/audio/veryshort.wav"])


@pytest.fixture()
def missing_file_df():
    return pd.DataFrame(index=["tests/audio/not_a_file.wav"])


@pytest.fixture()
def onemin_wav_df():
    return pd.DataFrame(index=["tests/audio/1min.wav"])


def assert_state_dicts_equal(a, b):
    """structurally compare (possibly nested) state dicts, e.g. optimizer/scheduler state

    Much faster and stricter than comparing str() of the dicts: str(tensor)
    pretty-prints (and elides the middle of) large tensors, and includes device.
    """
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor)
        assert torch.equal(a.cpu(), b.cpu())
    elif isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys()
        for k in a:
            assert_state_dicts_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_state_dicts_equal(x, y)
    else:
        assert a == b


def are_state_dicts_close(sd1, sd2):
    if sd1.keys() != sd2.keys():
        return False
    return all(torch.allclose(sd1[k], sd2[k]) for k in sd1)


def test_init_with_str():
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )


def test_save_load(model_save_path):
    classes = [0, 1]
    arch = resnet18(2, weights=None, num_channels=1)
    m = cnn.SpectrogramClassifier(
        architecture=arch,
        classes=classes,
        sample_duration=3,
        sample_rate=22050,
        arch_weights=None,
        device="cpu",
    )
    m.save(model_save_path)
    m2 = cnn.SpectrogramClassifier.load(model_save_path, device="cpu")
    assert m2.classes == classes
    assert type(m2) == cnn.SpectrogramClassifier
    assert m2.preprocessor.sample_duration == 3

    # use class name and class look-up dictionary to re-create the correct class from saved model
    # and "class" key
    m3 = cnn.load_model(model_save_path)
    assert m3.classes == classes
    assert type(m3) == cnn.SpectrogramClassifier
    assert m3.preprocessor.sample_duration == 3

    # check that the weights are equivalent
    assert are_state_dicts_close(m.network.state_dict(), m2.network.state_dict())


def test_unpickled_save_skips_deepcopy_and_preserves_live_logger_and_hooks(
    model_save_path, tmp_path, monkeypatch
):
    model = cnn.CNN(
        architecture="resnet18", classes=[0, 1], sample_duration=5.0, sample_rate=22050
    )
    logger = FileLogger(tmp_path / "training.log")
    model.logger = logger
    forward_hook = model.network.register_forward_hook(
        lambda module, inputs, output: None
    )
    parameter_hook = next(model.network.parameters()).register_hook(
        lambda gradient: gradient
    )

    original_deepcopy = cnn.copy.deepcopy

    def fail_model_deepcopy(value, *args, **kwargs):
        if hasattr(value, "network"):
            pytest.fail("save(pickle=False) must not deep-copy the model")
        return original_deepcopy(value, *args, **kwargs)

    monkeypatch.setattr(cnn.copy, "deepcopy", fail_model_deepcopy)
    model.save(model_save_path, pickle=False)

    assert model.logger is model.model_logger is logger
    assert forward_hook.id in model.network._forward_hooks
    assert parameter_hook.id in next(model.network.parameters())._backward_hooks


def test_save_drops_logger_without_mutating_original_hooks(model_save_path):
    model = cnn.CNN(
        architecture="resnet18", classes=[0, 1], sample_duration=5.0, sample_rate=22050
    )
    logger = FileLogger(model_save_path.parent / "training.log")
    model.logger = logger
    model._logger_operation_active = True
    handle = model.network.register_forward_hook(lambda module, inputs, output: None)
    parameter_handle = next(model.network.parameters()).register_hook(
        lambda gradient: gradient
    )
    hook_registry = model.network._forward_hooks

    model.save(model_save_path, pickle=True)

    assert model.logger is logger
    assert model._logger_operation_active is True
    assert model.network._forward_hooks is hook_registry
    assert handle.id in model.network._forward_hooks
    assert parameter_handle.id in next(model.network.parameters())._backward_hooks
    loaded = cnn.load_model(model_save_path)
    assert loaded.logger is None
    assert not hasattr(loaded, "_logger_operation_active")
    assert not loaded.network._forward_hooks
    assert not next(loaded.network.parameters())._backward_hooks


def test_save_leaves_hooks_unchanged_when_copy_fails(model_save_path, monkeypatch):
    model = cnn.CNN(
        architecture="resnet18", classes=[0, 1], sample_duration=5.0, sample_rate=22050
    )
    logger = FileLogger(model_save_path.parent / "training.log")
    model.logger = logger
    handle = model.network.register_forward_hook(lambda module, inputs, output: None)
    hook_registry = model.network._forward_hooks

    def fail_copy(_):
        raise RuntimeError("deepcopy failed")

    monkeypatch.setattr(cnn.copy, "deepcopy", fail_copy)
    with pytest.raises(RuntimeError, match="deepcopy failed"):
        model.save(model_save_path, pickle=True)

    assert model.logger is logger
    assert model.network._forward_hooks is hook_registry
    assert handle.id in model.network._forward_hooks


def test_save_load_pickel(train_df, model_save_path, temp_model_dir):
    """when saving with pickle, can resume training and have the same optimizer state"""
    classes = [0, 1]
    m = cnn.SpectrogramClassifier(
        architecture="resnet18",
        classes=classes,
        sample_duration=3,
        sample_rate=22050,
        arch_weights=None,
    )
    m.train(
        train_df,
        train_df,
        save_path=temp_model_dir,
        steps=1,
        batch_size=2,
        save_interval=10,
        num_workers=0,
    )
    # No need to manually remove directory - fixture handles cleanup
    m.save(model_save_path, pickle=True)
    m2 = cnn.SpectrogramClassifier.load(model_save_path)
    assert m2.classes == classes
    assert type(m2) == cnn.SpectrogramClassifier
    assert_state_dicts_equal(m.scheduler.state_dict(), m2.scheduler.state_dict())
    assert_state_dicts_equal(m.optimizer.state_dict(), m2.optimizer.state_dict())
    assert m2.preprocessor.sample_duration == 3


def test_train_single_target(train_df, temp_model_dir):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        single_target=True,
        arch_weights=None,
    )
    model.train(
        train_df,
        train_df,
        save_path=temp_model_dir,
        steps=1,
        batch_size=2,
        save_interval=10,
        num_workers=0,
    )
    # No need to manually remove directory - fixture handles cleanup


def test_train_wandb(train_df, temp_model_dir):
    # Use disabled mode so this test never depends on network/credentials.
    try:
        import wandb

        session = wandb.init(mode="disabled", reinit=True)
    except Exception:
        pytest.skip("Could not init wandb session")

    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=None,
        arch_weights=None,
    )
    model.logger = WandBLogger(session)
    model.train(
        train_df,
        train_df,
        save_path=temp_model_dir,
        steps=1,
        batch_size=2,
        save_interval=10,
        num_workers=0,
    )
    session.finish()

    # clean up wandb files
    shutil.rmtree("wandb", ignore_errors=True)


def test_base_logger_lifecycle_for_train_and_predict(train_df, temp_model_dir):
    model = cnn.CNN(
        architecture="resnet18", classes=[0, 1], sample_duration=5.0, sample_rate=22050
    )
    logger = _RecordingLogger()
    model.logger = logger

    model.train(
        train_df,
        train_df,
        save_path=temp_model_dir,
        steps=1,
        batch_size=2,
        num_workers=0,
        progress_bar=False,
        invalid_samples_log=None,
    )

    assert logger.events == [("setup", "train"), ("finish", "train")]
    assert any("loss" in metrics and step == 0 for metrics, step in logger.metrics)
    assert any("Step:" in message for message, _, _ in logger.messages)

    logger.events.clear()
    model.predict(
        train_df,
        batch_size=2,
        num_workers=0,
        progress_bar=False,
        invalid_samples_log=None,
    )

    assert logger.events == [("setup", "predict"), ("finish", "predict")]
    assert any("progress" in metrics and step == 0 for metrics, step in logger.metrics)


def test_train_uses_logger_log_interval_and_keeps_legacy_alias(
    train_df, temp_model_dir
):
    model = cnn.CNN(
        architecture="resnet18", classes=[0, 1], sample_duration=5.0, sample_rate=22050
    )
    logger = _RecordingLogger()
    logger.log_interval = 2
    model.logger = logger
    model.train(
        train_df,
        steps=3,
        validation_interval=10,
        save_path=temp_model_dir,
        batch_size=2,
        progress_bar=False,
        invalid_samples_log=None,
    )

    loss_steps = [step for metrics, step in logger.metrics if "loss" in metrics]
    assert loss_steps == [0, 2]

    legacy_model = cnn.CNN(
        architecture="resnet18", classes=[0, 1], sample_duration=5.0, sample_rate=22050
    )
    legacy_logger = _RecordingLogger()
    legacy_logger.log_interval = 10
    legacy_model.logger = legacy_logger
    with pytest.warns(
        DeprecationWarning, match=r"train\(log_interval=\.\.\.\) is deprecated"
    ):
        legacy_model.train(
            train_df,
            steps=2,
            validation_interval=10,
            save_path=temp_model_dir,
            batch_size=2,
            log_interval=1,
            progress_bar=False,
            invalid_samples_log=None,
        )
    legacy_loss_steps = [
        step for metrics, step in legacy_logger.metrics if "loss" in metrics
    ]
    assert legacy_loss_steps == [0, 1]


def test_logger_finish_when_train_raises(train_df):
    class FailingLogger(_RecordingLogger):
        def log_metrics(self, metrics, step=None, **kwargs):
            if "loss" in metrics:
                raise RuntimeError("training log failed")
            super().log_metrics(metrics, step=step, **kwargs)

    model = cnn.CNN(
        architecture="resnet18", classes=[0, 1], sample_duration=5.0, sample_rate=22050
    )
    logger = FailingLogger()
    model.logger = logger

    with pytest.raises(RuntimeError, match="training log failed"):
        model.train(
            train_df,
            train_df,
            steps=1,
            batch_size=2,
            num_workers=0,
            progress_bar=False,
            invalid_samples_log=None,
        )

    assert logger.events == [("setup", "train"), ("finish", "train")]


def test_model_logger_is_used_by_embed(train_df, tmp_path):
    model = cnn.CNN(
        architecture="resnet18", classes=[0, 1], sample_duration=5.0, sample_rate=22050
    )
    log_file = tmp_path / "embeddings.log"
    model.logger = FileLogger(log_file)

    embeddings = model.embed(train_df, batch_size=2, num_workers=0, progress_bar=False)

    assert not embeddings.empty
    assert "progress" in json.loads(
        log_file.read_text(encoding="utf-8").splitlines()[0].split(" ", 1)[1]
    )


def test_logger_finish_when_predict_raises(train_df, monkeypatch):
    model = cnn.CNN(
        architecture="resnet18", classes=[0, 1], sample_duration=5.0, sample_rate=22050
    )
    logger = _RecordingLogger()
    model.logger = logger

    def raise_error(*args, **kwargs):
        raise RuntimeError("prediction failed")

    monkeypatch.setattr(cnn, "_check_classes_inference", raise_error)
    with pytest.raises(RuntimeError, match="prediction failed"):
        model.predict(train_df, progress_bar=False)

    assert logger.events == [("setup", "predict"), ("finish", "predict")]


def test_logger_must_implement_base_logger():
    class DuckLogger:
        def __init__(self):
            self.metrics = []

        def log(self, metrics):
            self.metrics.append(metrics)

    model = cnn.CNN(
        architecture="resnet18", classes=[0, 1], sample_duration=5.0, sample_rate=22050
    )
    model.logger = DuckLogger()
    with pytest.raises(TypeError, match="model.model_logger must be an instance"):
        model.predict([])


def test_logger_lifecycle_nests_and_cleans_up_after_errors():
    logger = _RecordingLogger()

    class Model:
        model_logger = logger

        @os_logging.logger_lifecycle("train")
        def train(self, fail=False):
            return self.predict(fail=fail)

        @os_logging.logger_lifecycle("predict")
        def predict(self, fail=False):
            if fail:
                raise RuntimeError("operation failed")
            return "done"

    model = Model()
    assert model.train() == "done"
    assert logger.events == [("setup", "train"), ("finish", "train")]
    assert not hasattr(model, "_logger_operation_active")

    logger.events.clear()
    with pytest.raises(RuntimeError, match="operation failed"):
        model.train(fail=True)
    assert logger.events == [("setup", "train"), ("finish", "train")]
    assert not hasattr(model, "_logger_operation_active")


def test_logger_lifecycle_cleans_state_when_setup_fails():
    class SetupFailure(_RecordingLogger):
        def setup(self, model=None, stage=None, **kwargs):
            raise RuntimeError("setup failed")

    class Model:
        model_logger = SetupFailure()

        @os_logging.logger_lifecycle("train")
        def train(self):
            raise AssertionError("method should not run")

    model = Model()
    with pytest.raises(RuntimeError, match="setup failed"):
        model.train()
    assert model.model_logger.events == [("finish", "train")]
    assert not hasattr(model, "_logger_operation_active")


def test_legacy_wandb_session_alias_runs_logger_lifecycle():
    logger = _RecordingLogger()

    class Model:
        model_logger = None

        @os_logging.logger_lifecycle("train")
        def train(self, wandb_session=None):
            return self.model_logger

    model = Model()
    with pytest.warns(DeprecationWarning, match="wandb_session is deprecated"):
        assert model.train(wandb_session=logger) is logger

    assert logger.events == [("setup", "train"), ("finish", "train")]


def test_logger_lifecycle_preserves_keyboard_interrupt_and_recovers():
    class FailingFinish(_RecordingLogger):
        fail_finish = True

        def finish(self, model=None, stage=None, **kwargs):
            super().finish(model=model, stage=stage, **kwargs)
            if self.fail_finish:
                self.fail_finish = False
                raise ConnectionResetError("cleanup connection reset")

    logger = FailingFinish()

    class Model:
        model_logger = logger

        @os_logging.logger_lifecycle("train")
        def train(self, interrupt=False):
            if interrupt:
                raise KeyboardInterrupt("interrupted")
            return "recovered"

    model = Model()
    with pytest.raises(KeyboardInterrupt, match="interrupted") as error:
        model.train(interrupt=True)
    notes = getattr(error.value, "__notes__", [])
    if notes:
        assert any("ConnectionResetError" in note for note in notes)
    assert not hasattr(model, "_logger_operation_active")

    assert model.train() == "recovered"
    assert not hasattr(model, "_logger_operation_active")


def test_wandb_watch_hooks_are_removed_after_training(
    train_df, temp_model_dir, monkeypatch
):
    class Config:
        def __init__(self):
            self.values = []

        def update(self, values, **kwargs):
            self.values.append((values, kwargs))

    class Run:
        def __init__(self):
            self.config = Config()
            self.metrics = []
            self.watched = []
            self.unwatched = []
            self.fail_on_loss = False

        def log(self, metrics, **kwargs):
            if self.fail_on_loss and "loss" in metrics:
                raise RuntimeError("training log failed")
            self.metrics.append((metrics, kwargs))

        def watch(self, model, **kwargs):
            self.watched.append((model, kwargs))
            model.register_forward_hook(lambda module, inputs, output: None)
            next(model.parameters()).register_hook(lambda gradient: gradient)

        def unwatch(self, model):
            self.unwatched.append(model)

    monkeypatch.setattr(os_logging, "wandb_table", lambda *args, **kwargs: "table")
    model = cnn.CNN(
        architecture="resnet18", classes=[0, 1], sample_duration=5.0, sample_rate=22050
    )
    run = Run()
    model.logger = WandBLogger(run)
    preexisting_hook = model.network.register_forward_hook(
        lambda module, inputs, output: None
    )

    model.train(
        train_df,
        train_df,
        save_path=temp_model_dir,
        steps=1,
        batch_size=2,
        num_workers=0,
        progress_bar=False,
        invalid_samples_log=None,
    )

    assert run.watched and run.unwatched == [model.network]
    assert all(
        options == {"allow_val_change": True} for _, options in run.config.values
    )
    configs = [values for values, _ in run.config.values]
    assert any("lr_scheduler_params" in config for config in configs)
    assert all("lr_sheculer_params" not in config for config in configs)
    assert run.metrics
    assert all(
        set(module._forward_hooks)
        == ({preexisting_hook.id} if module is model.network else set())
        for module in model.network.modules()
    )
    assert all(
        not parameter._backward_hooks
        for module in model.network.modules()
        for parameter in module.parameters(recurse=False)
    )
    assert (temp_model_dir / "best.pickle").exists()

    model.save(temp_model_dir / "after_training.pickle", pickle=True)

    failed_model = cnn.CNN(
        architecture="resnet18", classes=[0, 1], sample_duration=5.0, sample_rate=22050
    )
    failed_run = Run()
    failed_run.fail_on_loss = True
    failed_model.logger = WandBLogger(failed_run)
    with pytest.raises(RuntimeError, match="training log failed"):
        failed_model.train(
            train_df,
            train_df,
            steps=1,
            batch_size=2,
            num_workers=0,
            progress_bar=False,
            invalid_samples_log=None,
        )

    assert failed_run.watched and failed_run.unwatched == [failed_model.network]
    assert all(not module._forward_hooks for module in failed_model.network.modules())
    assert all(
        not parameter._backward_hooks
        for module in failed_model.network.modules()
        for parameter in module.parameters(recurse=False)
    )


def test_wandb_watch_hooks_are_removed_when_setup_fails(train_df):
    class Run:
        def __init__(self):
            self.config = types.SimpleNamespace(update=lambda values, **kwargs: None)

        def log(self, metrics, **kwargs):
            pass

        def watch(self, network, **kwargs):
            network.register_forward_hook(lambda module, inputs, output: None)
            next(network.parameters()).register_hook(lambda gradient: gradient)
            raise RuntimeError("watch failed")

        def unwatch(self, network):
            raise ConnectionResetError("cleanup connection reset")

    model = cnn.CNN(
        architecture="resnet18", classes=[0, 1], sample_duration=5.0, sample_rate=22050
    )
    preexisting_hook = model.network.register_forward_hook(
        lambda module, inputs, output: None
    )
    logger = WandBLogger(Run())
    model.logger = logger

    with pytest.raises(RuntimeError, match="watch failed") as error:
        model.train(train_df, train_df, steps=1, progress_bar=False)

    notes = getattr(error.value, "__notes__", [])
    if notes:
        assert any("ConnectionResetError" in note for note in notes)

    assert set(model.network._forward_hooks) == {preexisting_hook.id}
    assert all(
        not parameter._backward_hooks
        for module in model.network.modules()
        for parameter in module.parameters(recurse=False)
    )
    assert not logger._watch_requested


def test_wandb_logger_handles_integer_class_names(monkeypatch, tmp_path):
    class Run:
        def __init__(self):
            self.records = []

        def log(self, values, **kwargs):
            self.records.append((values, kwargs))

    class Model:
        classes = [0]
        preprocessor = SpectrogramPreprocessor(sample_duration=1.0, sample_rate=22050)

    created_datasets = []

    class AudioDataset:
        def __init__(self, samples, preprocessor, audio_root=None, **kwargs):
            created_datasets.append(audio_root)

    monkeypatch.setattr("opensoundscape.ml.datasets.AudioFileDataset", AudioDataset)

    monkeypatch.setattr(os_logging, "wandb_table", lambda *args, **kwargs: "table")
    run = Run()
    logger = WandBLogger(run)
    scores = pd.DataFrame({0: [0.9]}, index=["tests/audio/silence_10s.mp3"])

    logger.log_predictions(scores, Model(), audio_root=tmp_path)

    assert run.records[0][0] == {"Top_scoring_0": "table"}
    assert created_datasets == [tmp_path]


def test_cnn_audio_root_reaches_training_and_prediction_tables(
    train_df, temp_model_dir, monkeypatch
):
    relative_df = train_df.copy()
    relative_df.index = ["silence_10s.mp3"] * len(relative_df)
    table_roots = []

    class Run:
        config = types.SimpleNamespace(update=lambda values, **kwargs: None)

        def log(self, values, **kwargs):
            pass

    monkeypatch.setattr(
        os_logging,
        "wandb_table",
        lambda dataset, **kwargs: table_roots.append(dataset.audio_root) or "table",
    )
    model = cnn.CNN(
        architecture="resnet18", classes=[0, 1], sample_duration=1.0, sample_rate=22050
    )
    model.logger = WandBLogger(Run(), watch_freq=None, gradcam=False, log_interval=1)

    model.train(
        relative_df,
        relative_df,
        audio_root="tests/audio",
        save_path=temp_model_dir,
        steps=1,
        batch_size=2,
        num_workers=0,
        progress_bar=False,
        invalid_samples_log=None,
        reload_best_at_end=False,
    )
    model.predict(
        relative_df,
        audio_root="tests/audio",
        batch_size=2,
        progress_bar=False,
        invalid_samples_log=None,
    )

    assert len(table_roots) >= 6
    assert all(root == "tests/audio" for root in table_roots)


def test_keyboard_interrupt_offline_run_can_retrain_same_model(
    train_df, temp_model_dir, tmp_path, monkeypatch
):
    import wandb

    run = wandb.init(mode="offline", reinit=True, dir=str(tmp_path))
    try:
        model = cnn.CNN(
            architecture="resnet18",
            classes=[0, 1],
            sample_duration=5.0,
            sample_rate=22050,
        )
        logger = WandBLogger(run, watch_freq=None, gradcam=False, log_interval=1)
        model.logger = logger
        original_training_step = model.training_step
        calls = 0

        def interrupt_once(batch, step):
            nonlocal calls
            if calls == 0:
                calls += 1
                raise KeyboardInterrupt("simulated notebook interrupt")
            return original_training_step(batch, step)

        monkeypatch.setattr(model, "training_step", interrupt_once)
        with pytest.raises(KeyboardInterrupt, match="simulated notebook interrupt"):
            model.train(
                train_df,
                train_df,
                steps=1,
                batch_size=2,
                save_path=temp_model_dir,
                progress_bar=False,
                invalid_samples_log=None,
            )

        assert not hasattr(model, "_logger_operation_active")
        first_run_step = run.step
        monkeypatch.setattr(model, "training_step", original_training_step)
        model.train(
            train_df,
            train_df,
            steps=1,
            batch_size=2,
            save_path=temp_model_dir,
            progress_bar=False,
            invalid_samples_log=None,
        )

        assert model.logger is logger
        assert not hasattr(model, "_logger_operation_active")
        assert run.step > first_run_step
    finally:
        run.finish()


onnx_deps = pytest.mark.skipif(
    not all(
        importlib.util.find_spec(pkg) is not None
        for pkg in ("onnx", "onnxruntime", "onnxscript")
    ),
    reason="onnx, onnxruntime, or onnxscript not installed",
)

grad_cam_deps = pytest.mark.skipif(
    importlib.util.find_spec("pytorch_grad_cam") is None,
    reason="pytorch_grad_cam not installed",
)


def test_train_on_clip_df(train_df_clips, temp_model_dir):
    """
    test training a model when Audio files are long/unsplit
    and a dataframe provides clip-level labels. Training
    should internally load a relevant clip from the audio
    file and get its labels from the dataframe
    """
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=1.0,
        sample_rate=22050,
        arch_weights=None,
    )
    model.train(
        train_df_clips,
        train_df_clips,
        save_path=temp_model_dir,
        steps=1,
        batch_size=2,
        save_interval=10,
        num_workers=0,
    )
    # No need to manually remove directory - fixture handles cleanup


def test_train_dataloader_with_audio_root(train_df_relative):
    """training dataloader finds files relative to audio_root and gets clip-level labels

    (input handling happens in the dataloader; the optimization step is covered by
    test_train_on_clip_df)
    """
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=1.0,
        sample_rate=22050,
        arch_weights=None,
    )
    loader = model.train_dataloader(
        train_df_relative, batch_size=2, num_workers=0, audio_root="tests/audio"
    )
    batch = next(iter(loader))
    assert len(batch) == 2
    assert isinstance(batch[0], AudioSample)
    assert len(batch[0].labels) == 2


def test_classifier_custom_lr(train_df, temp_model_dir):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    model.optimizer_params["kwargs"]["lr"] = 0.001
    model.optimizer_params["classifier_lr"] = 0.02
    model.train(
        train_df,
        train_df,
        save_path=temp_model_dir,
        steps=0,
    )
    # note: when using CosineAnnealingWithWarmupScheduler, 'lr' is the starting lr (very small), while 'initial_lr' is actually the peak lr after warmup
    assert model.optimizer.param_groups[0]["initial_lr"] == 0.001
    assert next(model.network.parameters()) in model.optimizer.param_groups[0]["params"]
    assert model.optimizer.param_groups[1]["initial_lr"] == 0.02
    assert (
        next(model.classifier.parameters()) in model.optimizer.param_groups[1]["params"]
    )


def test_reset_or_keep_optimizer_and_scheduler(train_df, temp_model_dir):
    import copy
    from opensoundscape.utils import set_seed

    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    set_seed(0)
    model.train(
        train_df,
        train_df,
        save_path=temp_model_dir,
        steps=1,
        batch_size=2,
        save_interval=10,
        num_workers=0,
    )

    model.train(
        train_df,
        train_df,
        save_path=temp_model_dir,
        steps=0,
        batch_size=2,
        save_interval=10,
        num_workers=0,
    )
    opt1 = copy.deepcopy(model.optimizer)

    # test that default (reset_optimzer=False, restart_scheduler=False)
    # retains optimizer and scheduler state from previous .train()
    # rather than re-initializing with random values
    model.train(
        train_df,
        train_df,
        save_path=temp_model_dir,
        steps=0,
        batch_size=2,
        save_interval=10,
        num_workers=0,
        reset_optimizer=False,
        restart_scheduler=False,
    )

    # assert (model.optimizer.state_dict() == opt1.state_dict()).all()
    # check optimizer state dict equality
    assert_state_dicts_equal(model.optimizer.state_dict(), opt1.state_dict())
    assert model.scheduler.state_dict()["last_epoch"] == 1
    assert model.scheduler.state_dict()["_step_count"] == 2

    # test that reset_optimizer=True, restart_scheduler=False
    # resets the optimizer to the initial state
    set_seed(0)
    model.train(
        train_df,
        train_df,
        save_path=temp_model_dir,
        steps=0,
        batch_size=2,
        save_interval=10,
        num_workers=0,
        reset_optimizer=True,
        restart_scheduler=True,
    )

    assert model.optimizer.state_dict()["state"] == {}
    assert model.scheduler.state_dict()["last_epoch"] == 0
    assert model.scheduler.state_dict()["_step_count"] == 1

    # No need to manually remove directory - fixture handles cleanup


def test_train_amp_cpu(train_df, temp_model_dir):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    # first test with cpu
    model.device = "cpu"
    model.use_amp = True
    model.train(
        train_df,
        train_df,
        save_path=temp_model_dir,
        steps=1,
        batch_size=2,
        save_interval=10,
        num_workers=0,
    )
    model.predict(train_df)
    # No need to manually remove directory - fixture handles cleanup


@pytest.mark.gpu
def test_train_amp_cuda(train_df, temp_model_dir):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    # if cuda is available, test with cuda
    if torch.cuda.is_available():
        assert model.device.type == "cuda"
    else:
        return  # cannot test cuda
    model.use_amp = True
    model.train(
        train_df,
        train_df,
        save_path=temp_model_dir,
        steps=1,
        batch_size=2,
        save_interval=10,
        num_workers=0,
    )
    model.predict(train_df)
    # No need to manually remove directory - fixture handles cleanup


@pytest.mark.gpu
def test_train_amp_mps(train_df, temp_model_dir):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    if torch.mps.is_available():
        assert model.device.type == "mps"
    else:
        return  # cannot test mps on this machine
    model.use_amp = True
    model.train(
        train_df,
        train_df,
        save_path=temp_model_dir,
        steps=1,
        batch_size=2,
        save_interval=10,
        num_workers=0,
    )
    model.predict(train_df)
    # No need to manually remove directory - fixture handles cleanup


def test_train_resample_loss(train_df, temp_model_dir):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    cnn.use_resample_loss(model, train_df=train_df)
    model.train(
        train_df,
        train_df,
        save_path=temp_model_dir,
        steps=1,
        batch_size=2,
        save_interval=10,
        num_workers=0,
    )
    # No need to manually remove directory - fixture handles cleanup


def test_train_one_class(train_df, temp_model_dir):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    model.train(
        train_df[[0]],
        train_df[[0]],
        save_path=temp_model_dir,
        steps=1,
        batch_size=2,
        save_interval=10,
        num_workers=0,
    )
    # No need to manually remove directory - fixture handles cleanup


def test_single_target_setter():
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    assert model.single_target is False
    assert model._single_target == False
    assert isinstance(model.loss_fn, torch.nn.BCEWithLogitsLoss)
    assert isinstance(
        model.torch_metrics["map"],
        torchmetrics.classification.MultilabelAveragePrecision,
    )
    # use setter of property
    model.single_target = True
    assert model.single_target is True
    assert model._single_target == True
    assert isinstance(model.loss_fn, torch.nn.CrossEntropyLoss)
    assert isinstance(
        model.torch_metrics["map"],
        torchmetrics.classification.MulticlassAveragePrecision,
    )
    # switch back to multi-target
    model.single_target = False
    assert model.single_target is False
    assert model._single_target == False
    assert isinstance(model.loss_fn, torch.nn.BCEWithLogitsLoss)
    assert isinstance(
        model.torch_metrics["map"],
        torchmetrics.classification.MultilabelAveragePrecision,
    )


def test_single_target_prediction(train_df_clips):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=1.0,
        sample_rate=22050,
        arch_weights=None,
    )
    model.single_target = True
    scores = model.predict(train_df_clips)
    assert len(scores) == 20
    model.eval(train_df_clips.values, scores.values)


def test_predict_on_list_of_files(test_df):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    scores = model.predict(test_df.index.values)
    assert len(scores) == 2


def test_predict_with_audio_root():
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    scores = model.predict(["silence_10s.mp3"], audio_root="tests/audio/")
    assert len(scores) == 2


def test_predict_and_embed_on_df_with_file_index(train_df):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    scores = model.predict(train_df)
    emb = model.embed(train_df)
    assert len(scores) == 4
    assert len(emb) == 4


def test_predict_on_empty_list():
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    scores = model.predict([])
    expected = ["file", "start_time", "end_time", 0, 1]
    assert list(scores.reset_index().columns) == expected


ALL_ARCHS = cnn_architectures.list_architectures()
# one architecture from each family; CAMs are run end-to-end on these, while
# test_all_arch_cam_layer_resolves checks every registered architecture
CAM_ARCH_FAMILIES = [
    a
    for a in (
        "resnet18",
        "alexnet",
        "vgg11_bn",
        "squeezenet1_0",
        "densenet121",
        "efficientnet_b0",
    )
    if a in ALL_ARCHS
]


def _build_model(arch_name, channels=1, classes=(0, 1)):
    model = cnn.CNN(
        architecture=arch_name,
        classes=list(classes),
        sample_duration=5.0,
        sample_rate=22050,
        channels=channels,
        arch_weights=None,
    )
    if arch_name in ("alexnet", "vgg11_bn") and model.device.type == "mps":
        # adaptive pooling implementation gap on MPS as of April 2026
        model.device = "cpu"
    return model


@pytest.mark.parametrize("arch_name", ALL_ARCHS)
def test_all_arch_predict_embed_and_modify(arch_name, test_df):
    """every registered architecture can predict, embed, freeze, and swap its classifier

    Replaces separate per-architecture sweeps (predict, embed, freeze_feature_extractor,
    change_classes, change_classifier) so each architecture is built only once.
    """
    model = _build_model(arch_name)

    # freeze_feature_extractor: only the classifier layer has requires_grad=True
    model.freeze_feature_extractor()
    clf_params = set(id(x) for x in model.classifier.parameters())
    for p in model.network.parameters():
        assert p.requires_grad == (id(p) in clf_params)

    if arch_name != "squeezenet1_0":  # squeezenet has conv2d classifier: unsupported
        # change_classes: updates the classes attribute and output layer
        model.change_classes([0, 1, 2])
        assert model.classes == [0, 1, 2]
        assert model.classifier.out_features == 3

        # change_classifier: Linear layer, then MLPClassifier
        x = torch.randn(1, 1, 224, 224)
        new_clf = torch.nn.Linear(model.classifier.in_features, 3)
        model.change_classifier(new_clf, classes=[0, 1, 2])
        assert model.classes == [0, 1, 2]
        assert model.classifier.out_features == 3
        assert model.network(x).shape == (1, 3)

        model.change_classifier(
            MLPClassifier(
                input_size=model.classifier.in_features,
                output_size=3,
                hidden_layer_sizes=(),
                classes=[0, 1, 2],
            ),
            classes=[0, 1, 2],
        )
        assert model.classes == [0, 1, 2]
        assert model.classifier.out_features == 3
        assert model.network(x).shape == (1, 3)

    # predict (2 clips) and embed
    scores = model.predict(test_df.index.values, progress_bar=False)
    assert len(scores) == 2
    embeddings = model.embed(samples=test_df, avgpool=True, progress_bar=False)
    assert embeddings.shape[0] == 2
    assert len(embeddings.shape) == 2
    assert isinstance(embeddings, pd.DataFrame)


@pytest.mark.parametrize("arch_name", ALL_ARCHS)
def test_all_arch_predict_4ch(arch_name, test_df):
    """every architecture can be modified to accept a 4-channel input"""
    model = _build_model(arch_name, channels=4)
    scores = model.predict(test_df.index.values, progress_bar=False)
    assert len(scores) == 2


@pytest.mark.parametrize("arch_name", ALL_ARCHS)
def test_all_arch_cam_layer_resolves(arch_name):
    """default CAM target layer exists in every architecture"""
    model = _build_model(arch_name)
    layer = model.network.get_submodule(model.network.cam_layer)
    assert isinstance(layer, torch.nn.Module)


@grad_cam_deps
@pytest.mark.parametrize("arch_name", CAM_ARCH_FAMILIES)
def test_generate_cam_architecture_families(arch_name, test_df):
    _ = _build_model(arch_name).generate_cams(test_df.head(1), progress_bar=False)


def test_predict_on_clip_df(test_df):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=1.0,
        sample_rate=22050,
        arch_weights=None,
    )
    clip_df = make_clip_df(test_df.index.values[0:1], clip_duration=1.0)
    scores = model.predict(clip_df)
    assert len(scores) == 10


def test_prediction_overlap(test_df):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=None,
        arch_weights=None,
    )
    model.single_target = True
    scores = model.predict(test_df, overlap_fraction=0.5, final_clip=None)

    assert len(scores) == 3


def test_predict_on_one_file(test_df):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=10,
        sample_rate=22050,
        arch_weights=None,
    )
    p = test_df.index.values[0]
    scores = model.predict(p)
    assert len(scores) == 1
    scores = model.predict(Path(p))
    assert len(scores) == 1


def test_multi_target_prediction(train_df, test_df):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    scores = model.predict(test_df)

    assert len(scores) == 2


def test_predict_missing_file_is_invalid_sample(missing_file_df, test_df):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )

    with pytest.raises(FileNotFoundError):
        # first file is bad, will give ValueError
        model.predict(missing_file_df)

    good_then_bad_df = pd.concat([test_df.head(1), missing_file_df])

    scores, invalid_samples = model.predict(
        good_then_bad_df, return_invalid_samples=True
    )
    assert (
        len(scores) == 3
    )  # should have second row with nan values for the invalid sample
    isnan = lambda x: x != x
    assert np.all([isnan(score) for score in scores.iloc[2].values])
    assert len(invalid_samples) == 1

    # repeat for embedding
    emb = model.embed(good_then_bad_df)
    assert len(emb) == 3  # should have one row with nan values for the invalid sample
    assert np.all([isnan(e) for e in emb.iloc[2].values])

    # and for embedding without avg pool
    emb = model.embed(good_then_bad_df, avgpool=False)
    assert (~np.isnan(emb[0:1, ::])).all()
    assert (np.isnan(emb[2, ::])).all()


@pytest.mark.multiprocess
def test_predict_missing_file_with_dataloader_workers(missing_file_df, test_df):
    """repeat with num_workers > 0 (issue #1180)

    the only test of a real multiprocess prediction DataLoader; predict() and
    embed() share the same __call__/dataloader code, so one call suffices.
    Slow on macOS/Windows (spawn start method) - deselect with `-m "not multiprocess"`
    """
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    good_then_bad_df = pd.concat([test_df.head(1), missing_file_df])
    scores, invalid_samples = model.predict(
        good_then_bad_df,
        return_invalid_samples=True,
        num_workers=1,
    )
    assert (
        len(scores) == 3
    )  # should have one row with nan values for the invalid sample
    assert np.all([score != score for score in scores.iloc[2].values])
    assert len(invalid_samples) == 1


def test_predict_wrong_input_error(test_df):
    """cannot pass a preprocessor or dataset to predict. only file paths as list or df"""
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    pre = SpectrogramPreprocessor(2.0, sample_rate=22050)
    with pytest.raises(AssertionError):
        model.predict(pre)
    with pytest.raises(AssertionError):
        ds = AudioFileDataset(test_df, pre)
        model.predict(ds)


def test_profile(train_df):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    profile = model.profile(
        train_df,
        batch_size=2,
        num_workers=0,
    )
    assert "preprocess_profile" in profile
    assert "preprocess_time_per_sample" in profile
    assert "backward_time_per_batch" in profile


def test_train_predict_architecture(train_df):
    """test passing architecture object to CNN class

    should internally update `channels` to match architecture (3 channels)
    """
    for num_channels in (1, 3):
        arch = resnet18(num_classes=2, weights=None, num_channels=num_channels)
        model = cnn.CNN(
            architecture=arch, classes=[0, 1], sample_duration=2, sample_rate=22050
        )
        model.predict(train_df, num_workers=0)
        assert model.preprocessor.channels == num_channels


def test_train_bad_index(train_df, temp_model_dir):
    """
    AssertionError catches case where index is not one of the allowed formats
    """
    model = cnn.CNN(
        "resnet18", [0, 1], sample_duration=2, sample_rate=22050, arch_weights=None
    )
    # reset the index so that train_df index is integers (not an allowed format)
    train_df = make_clip_df(train_df.index.values, clip_duration=2).reset_index()
    train_df[0] = np.random.choice([0, 1], size=10)
    train_df[1] = np.random.choice([0, 1], size=10)
    with pytest.raises(AssertionError):
        model.train(
            train_df,
            train_df,
            save_path=temp_model_dir,
            steps=1,
            batch_size=2,
            save_interval=10,
            num_workers=0,
        )


def test_predict_splitting_short_file(short_file_df):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        scores = model.predict(short_file_df, final_clip=None)
        assert len(scores) == 0
        all_warnings = ""
        for wi in w:
            all_warnings += str(wi.message)
        assert "prediction_dataset" in all_warnings
        scores = model.predict(short_file_df)
        assert len(scores) == 1  # default mode now extend


def test_train_early_stopping(train_df, temp_model_dir):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    model.early_stopping_config.update(
        {"patience": 2, "min_delta": 0.01, "enabled": True}
    )
    assert model.early_stopping_config["enabled"] is True
    model.train(
        train_df,
        train_df,
        save_path=temp_model_dir,
        steps=20,
        batch_size=2,
        save_interval=-1,
        num_workers=0,
        validation_interval=1,
    )
    assert hasattr(model, "_best_score_early_stopping")
    assert model._best_step_early_stopping < 20


def test_train_revert_to_best_epoch(train_df, temp_model_dir):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    model.train(
        train_df,
        train_df,
        save_path=temp_model_dir,
        steps=5,
        batch_size=2,
        save_interval=1,
        num_workers=0,
        validation_interval=1,
        reload_best_at_end=True,
    )
    # check that we reverted to best epoch at the end of training
    best_weights = torch.load(
        f"{temp_model_dir}/best.pickle", map_location=model.device, weights_only=False
    ).network.state_dict()
    assert are_state_dicts_close(model.network.state_dict(), best_weights)


def test_save_and_load_model(model_save_path):
    classes = [0, 1]
    cnn.CNN(
        architecture="alexnet",
        classes=classes,
        sample_duration=1.0,
        sample_rate=22050,
        arch_weights=None,
    ).save(model_save_path)
    m = cnn.load_model(model_save_path)
    assert m.classes == classes
    assert type(m) == cnn.CNN
    m == cnn.CNN.load(model_save_path)
    assert m.classes == classes
    assert type(m) == cnn.CNN


def test_save_and_load_model_custom_arch(model_save_path):
    # using a custom architecture: define a generator function that takes
    # num_classes and num_channels as arguments and returns the architecture
    # then register it with the cnn_architectures ARCH_DICT
    classes = [0, 1]

    @cnn_architectures.register_arch
    def my_alexnet_generator(
        num_classes, num_channels, weights=None, freeze_feature_extractor=False
    ):
        # for example, we ignore the freeze_feature_extractor argument in the generator
        return alexnet(num_classes, num_channels=num_channels, weights=weights)

    arch = my_alexnet_generator(2, 1, weights=None)
    arch.constructor_name = "my_alexnet_generator"
    assert arch.constructor_name in cnn_architectures.ARCH_DICT
    m = cnn.CNN(
        architecture=arch, classes=classes, sample_duration=1.0, sample_rate=22050
    )
    m.save(model_save_path)
    m2 = cnn.load_model(model_save_path)
    assert type(m2.network) == type(arch)

    # remove the custom architecture from the ARCH_DICT when done
    del cnn_architectures.ARCH_DICT["my_alexnet_generator"]


def test_init_positional_args():
    cnn.CNN("resnet18", [0, 1], 0, 22050, arch_weights=None)


def test_save_load_and_train_model_resample_loss(
    train_df, model_save_path, temp_model_dir
):
    arch = resnet18(2, weights=None)
    classes = [0, 1]

    m = cnn.CNN(
        architecture=arch, classes=classes, sample_duration=1.0, sample_rate=22050
    )
    cnn.use_resample_loss(m, train_df)
    m.save(model_save_path, pickle=True)
    m2 = cnn.load_model(model_save_path)
    assert m2.classes == classes
    assert type(m2) == cnn.CNN
    assert isinstance(m2.loss_fn, ResampleLoss)
    # make sure it still trains ok after reloading w/resample loss
    m2.train(
        train_df,
        train_df,
        save_path=temp_model_dir,
        steps=1,
        batch_size=2,
        save_interval=10,
        num_workers=0,
    )

    # No need to manually remove directory - fixture handles cleanup


def test_prediction_warns_different_classes(train_df):
    model = cnn.CNN(
        architecture="resnet18",
        classes=["a", "b"],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        # raises warning bc test_df columns != model.classes
        model.predict(train_df)
        all_warnings = ""
        for wi in w:
            all_warnings += str(wi.message)
        assert "classes" in all_warnings

    # also for embed()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        # raises warning bc test_df columns != model.classes
        model.embed(train_df)
        all_warnings = ""
        for wi in w:
            all_warnings += str(wi.message)
        assert "classes" in all_warnings


def test_train_raises_wrong_class_list(train_df):
    model = cnn.CNN(
        architecture="resnet18",
        classes=["different"],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    with pytest.raises(AssertionError):
        # raises AssertionError bc test_df columns != model.classes
        model.train(train_df, steps=1)


def test_train_raises_labels_outside_range(train_df):
    model = cnn.CNN(
        "resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    train_df.iat[0, 0] = 2
    with pytest.raises(AssertionError):
        # raises AssertionError bc values outside [0,1] not allowed
        model.train(train_df, steps=1)


def test_prediction_returns_consistent_values(train_df):
    model = cnn.CNN(
        architecture="resnet18",
        classes=["a", "b"],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    a = model.predict(train_df)
    b = model.predict(train_df)
    assert np.allclose(a.values, b.values, 1e-6)


def test_save_and_load_weights(model_save_path):
    arch = resnet18(2, weights=None, num_channels=1)
    model = cnn.CNN(
        architecture="resnet18",
        classes=["a", "b"],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    model.save_weights(model_save_path)
    model1 = cnn.CNN(arch, classes=["a", "b"], sample_duration=5.0, sample_rate=22050)
    model1.load_weights(model_save_path)
    assert np.array_equal(
        model.network.to("cpu").state_dict()["conv1.weight"].numpy(),
        model1.network.to("cpu").state_dict()["conv1.weight"].numpy(),
    )


def test_eval(train_df):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=2,
        sample_rate=22050,
        arch_weights=None,
    )
    scores = np.random.uniform(0, 1, (len(train_df), 2))
    model.eval(train_df.values, scores)


def test_eval_raises_bad_labels(train_df):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=2,
        sample_rate=22050,
        arch_weights=None,
    )
    scores = np.random.uniform(0, 1, (len(train_df), 2))
    train_df.iat[0, 0] = 2
    with pytest.raises(AssertionError):
        # raises AssertionError bc values outside [0,1] not allowed
        model.eval(train_df.values, scores)


def test_train_no_validation(train_df, temp_model_dir):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=2,
        sample_rate=22050,
        arch_weights=None,
    )
    model.train(train_df, save_path=temp_model_dir, steps=2)
    # No need to manually remove directory - fixture handles cleanup


def test_train_raise_errors(short_file_df, missing_file_df):
    files_df = pd.concat(
        [short_file_df, missing_file_df]
    )  # use 2 files. 1 file wrong is manually caught and userwarning raised
    files_df["class"] = [0, 1]  # add labels for training
    model = cnn.CNN(
        "resnet18",
        classes=["class"],
        sample_duration=2,
        sample_rate=22050,
        arch_weights=None,
    )
    with pytest.raises(PreprocessingError):
        model.train(files_df, raise_errors=True, steps=2)


def test_predict_raise_errors(short_file_df, onemin_wav_df):
    files_df = pd.concat(
        [short_file_df, onemin_wav_df]
    )  # use 2 files. 1 file wrong is manually caught and userwarning raised
    model = cnn.CNN(
        architecture="resnet18",
        classes=["class"],
        sample_duration=30,
        sample_rate=22050,
        arch_weights=None,
    )
    model.preprocessor.pipeline.bandpass.bypass = False  # ensure bandpass happens
    # add a bad param. this should be min_f
    model.preprocessor.pipeline.bandpass.params["low"] = 1

    with pytest.raises(PreprocessingError):
        model.predict(files_df, raise_errors=True)


@grad_cam_deps
def test_generate_cams(test_df):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    samples = model.generate_cams(test_df)
    assert len(samples) == 2
    assert type(samples[0]) == AudioSample
    assert type(samples[0].cam) == CAM
    assert type(samples[0].cam.activation_maps) == pd.Series
    assert samples[0].cam.gbp_maps is None

    samples = model.generate_cams(test_df, guided_backprop=True, method=None)
    assert type(samples[0].cam.gbp_maps) == pd.Series
    assert samples[0].cam.activation_maps is None


def test_generate_samples(test_df):
    """should return list of AudioSample objects"""
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    samples = model.generate_samples(test_df)
    assert len(samples) == 2
    assert type(samples[0]) == AudioSample
    assert type(samples[0].data) == torch.Tensor
    assert type(samples[0].labels) == pd.Series


@grad_cam_deps
def test_generate_cams_batch_size(test_df):
    """smoke test for batch size > 1"""
    model = cnn.CNN(
        "resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    _ = model.generate_cams(test_df, batch_size=2)


@grad_cam_deps
def test_generate_cams_forwards_num_workers(test_df, monkeypatch):
    """num_workers is passed through to the dataloader

    The DataLoader itself is exercised with real worker processes in
    test_predict_missing_file_with_dataloader_workers; here we only check forwarding
    (and avoid spawning worker processes)
    """
    model = cnn.CNN(
        "resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    seen = {}
    original = model.predict_dataloader

    def spy(samples, **kwargs):
        seen.update(kwargs)
        return original(samples, **{**kwargs, "num_workers": 0})

    monkeypatch.setattr(model, "predict_dataloader", spy)
    _ = model.generate_cams(test_df, num_workers=2)
    assert seen["num_workers"] == 2


@grad_cam_deps
def test_generate_cams_methods(test_df):
    """test each supported method by string name, and a method passed as a class

    Each method runs once. ScoreCAM and AblationCAM do one forward pass per channel
    of the target layer (very slow on cpu), so they use resnet18's 64-channel `layer1`
    rather than the default 512-channel layer. ScoreCAM also guards the device
    mismatch in pytorch_grad_cam <1.5.0.
    """
    model = cnn.CNN(
        "resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    import pytorch_grad_cam

    slow_methods = ("scorecam", "ablationcam")
    for method_str in [
        "gradcam",
        "hirescam",
        "scorecam",
        "gradcam++",
        "ablationcam",
        "xgradcam",
        "eigencam",
        "eigengradcam",
        "layercam",
        "fullgrad",
        "gradcamelementwise",
    ]:
        kwargs = (
            dict(target_layers=[model.network.layer1])
            if method_str in slow_methods
            else {}
        )
        _ = model.generate_cams(test_df, method=method_str, **kwargs)

    # passing the class rather than the string
    _ = model.generate_cams(test_df, method=pytorch_grad_cam.GradCAM)


@grad_cam_deps
def test_generate_cams_target_layers(test_df):
    """specify multiple target layers for cam"""
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    _ = model.generate_cams(
        test_df, target_layers=[model.network.layer3, model.network.layer4]
    )


def test_generate_cams_missing_grad_cam_error(monkeypatch, test_df):
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )

    original_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "pytorch_grad_cam" or name.startswith("pytorch_grad_cam."):
            raise ModuleNotFoundError("No module named 'pytorch_grad_cam'")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.delitem(sys.modules, "pytorch_grad_cam", raising=False)
    monkeypatch.delitem(
        sys.modules, "pytorch_grad_cam.utils.model_targets", raising=False
    )
    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(ImportError, match=r"opensoundscape\[grad-cam\]"):
        model.generate_cams(test_df)


def test_train_dataloader_with_posixpath(train_df):
    """test that training dataloader works with pathlib.Path objects in the index"""
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    train_df.index = [Path(p) for p in train_df.index]
    loader = model.train_dataloader(train_df, batch_size=2, num_workers=0)
    batch = next(iter(loader))
    assert len(batch) == 2
    assert isinstance(batch[0], AudioSample)


def test_predict_posixpath_missing_files(missing_file_df, test_df):
    """Test that predict works with pathlib.Path objects"""
    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )

    missing_file_df.index = [Path(p) for p in missing_file_df.index]
    test_df.index = [Path(p) for p in test_df.index]
    with pytest.raises(FileNotFoundError):
        # if first sample's file not found, raises FileNotFoundError
        model.predict(missing_file_df)

    scores, invalid_samples = model.predict(
        pd.concat([test_df.head(1), missing_file_df]), return_invalid_samples=True
    )
    assert (
        len(scores) == 3
    )  # should have one row with nan values for the invalid sample
    isnan = lambda x: x != x
    assert np.all([isnan(score) for score in scores.iloc[2].values])
    assert len(invalid_samples) == 1
    assert (
        missing_file_df.index.values[0] in invalid_samples.reset_index()["file"].values
    )


def test_embed_no_avgpool(test_df):
    # returns arrays rather than dataframes
    m = cnn.SpectrogramClassifier(
        classes=[0, 1],
        single_target=False,
        architecture="resnet18",
        sample_duration=5,
        sample_rate=22050,
        arch_weights=None,
    )
    embeddings = m.embed(
        samples=test_df,
        avgpool=False,
        progress_bar=False,
        target_layer=m.network.layer4,
    )
    # was (2, 512, 7, 7) when spec shape = 224,224
    assert embeddings.shape == (2, 512, 9, 14)


def test_embed_return_array(test_df):
    # returns arrays rather than dataframes
    m = cnn.SpectrogramClassifier(
        classes=[0, 1],
        single_target=False,
        architecture="resnet18",
        sample_duration=5,
        sample_rate=22050,
        arch_weights=None,
    )
    embeddings = m.embed(
        samples=test_df,
        progress_bar=False,
        target_layer=m.network.layer4,
        return_dfs=False,
    )
    assert embeddings.shape == (2, 512)
    assert isinstance(embeddings, np.ndarray)


def test_embed_one_sample(train_df):
    m = cnn.SpectrogramClassifier(
        classes=[0, 1, 2],
        single_target=False,
        architecture="resnet18",
        sample_duration=10,
        sample_rate=22050,
        arch_weights=None,
    )
    embeddings = m.embed(samples=train_df.head(1), avgpool=True, progress_bar=False)
    assert embeddings.shape == (1, 512)


def test_call_with_targets(test_df):
    """test that passing intermediate_layers to SpectrogramClassifier.__call__ returns tensors of expected shape"""
    model = cnn.SpectrogramClassifier(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    dl = model.predict_dataloader(test_df)
    outs = model(dl, targets=[model.network.layer1, model.network.layer4])
    assert len(outs.keys()) == 2
    assert np.shape(outs[model.network.layer1]) == (2, 64)
    assert np.shape(outs[model.network.layer4]) == (2, 512)
    outs = model(dl, targets=[model.network.layer4], avgpool_intermediates=False)
    assert np.shape(outs[model.network.layer4]) == (2, 512, 9, 14)  # (2, 512, 7, 7)


def test_batch_forward_returns_requested_targets():
    """Verify batch_forward() returns outputs for all requested layer targets.

    The batch_forward() method accepts a list of target layers and returns a dictionary
    with outputs from each target. This test verifies that intermediate layer outputs
    have correct shapes and that the special key -1 represents the final model output.
    Includes testing with and without average pooling applied to intermediate outputs.
    """
    model = cnn.SpectrogramClassifier(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        arch_weights=None,
        sample_rate=None,
    )
    model.device = "cpu"

    labels = pd.Series([1, 0], index=[0, 1], name=("tests/audio/silence_10s.mp3", 0, 5))
    sample1 = AudioSample(
        source="tests/audio/silence_10s.mp3",
        start_time=0,
        duration=5,
        labels=labels,
    )
    sample2 = AudioSample(
        source="tests/audio/silence_10s.mp3",
        start_time=5,
        duration=5,
        labels=labels,
    )
    sample1.data = torch.randn(1, 224, 224)
    sample2.data = torch.randn(1, 224, 224)

    outs = model.batch_forward(
        [sample1, sample2], targets=[-1, model.network.layer4], avgpool=False
    )
    assert set(outs.keys()) == {-1, model.network.layer4}
    assert np.shape(outs[-1]) == (2, 2)
    assert np.shape(outs[model.network.layer4]) == (2, 512, 7, 7)


def test_call_returns_nan_for_invalid_samples():
    """__call__() should give nan outputs for samples that failed to preprocess"""
    model = cnn.SpectrogramClassifier(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        arch_weights=None,
        sample_rate=None,
    )
    model.device = "cpu"

    labels = pd.Series([1, 0], index=[0, 1], name=("tests/audio/silence_10s.mp3", 0, 5))
    sample1 = AudioSample(
        source="tests/audio/silence_10s.mp3",
        start_time=0,
        duration=5,
        labels=labels,
    )
    sample2 = AudioSample(
        source="tests/audio/silence_10s.mp3",
        start_time=5,
        duration=5,
        labels=labels,
    )
    sample1.data = torch.randn(1, 224, 224)
    sample2.data = None  # indicates failed preprocessing

    dataloader = torch.utils.data.DataLoader(
        [sample1, sample2], batch_size=2, collate_fn=identity
    )
    outs = model(dataloader, targets=[-1], progress_bar=False)
    assert np.isfinite(outs[-1][0]).all()
    assert np.isnan(outs[-1][1]).all()


def test_freeze_layers_except_and_unfreeze():
    model = cnn.SpectrogramClassifier(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=5.0,
        sample_rate=22050,
        arch_weights=None,
    )
    model.freeze_layers_except()
    for param in model.network.parameters():
        assert not param.requires_grad

    model.unfreeze()
    for param in model.network.parameters():
        assert param.requires_grad

    model.freeze_layers_except(model.network.layer1)
    for name, param in model.network.named_parameters():
        if "layer1" in name:
            assert param.requires_grad
        else:
            assert not param.requires_grad

    # should also work when the weights were previously frozen
    model.freeze_layers_except()
    model.freeze_layers_except(model.network.layer1)
    for name, param in model.network.named_parameters():
        if "layer1" in name:
            assert param.requires_grad
        else:
            assert not param.requires_grad


def test_change_classes_mlp_classifier():
    """Test change_classes method with MLPClassifier hidden layers"""
    # Create a CNN model with standard linear classifier
    model = cnn.CNN(
        architecture="resnet18",
        classes=["class_a", "class_b"],
        sample_duration=5.0,
        sample_rate=22050,
        channels=1,
        arch_weights=None,
    )

    # Store original classifier type and input features
    original_in_features = model.classifier.in_features
    assert isinstance(model.classifier, torch.nn.Linear)

    # Test 1: Change to MLPClassifier with single hidden layer
    new_classes = ["bird", "frog", "insect"]
    hidden_layers = [128]

    model.change_classes(new_classes, hidden_layers=hidden_layers)

    # Verify the classifier was replaced with MLPClassifier
    assert isinstance(model.classifier, MLPClassifier)
    assert model.classes == new_classes
    assert model.classifier.in_features == original_in_features
    assert model.classifier.out_features == len(new_classes)
    assert model.classifier.hidden_layer_sizes == tuple(hidden_layers)
    assert model.classifier.classes == new_classes

    # Test forward pass works
    dummy_input = torch.randn(
        2, 1, 224, 224
    )  # batch_size=2, channels=1, height=224, width=224
    output = model.network(dummy_input)
    assert output.shape == (2, len(new_classes))


def test_change_classes_mlp_multiple_hidden_layers():
    """Test change_classes with MLPClassifier having multiple hidden layers"""
    model = cnn.CNN(
        architecture="resnet18",
        classes=["a", "b"],
        sample_duration=5.0,
        sample_rate=22050,
        channels=1,
        arch_weights=None,
    )

    original_in_features = model.classifier.in_features

    # Test with multiple hidden layers
    new_classes = ["dog", "cat", "bird", "other"]
    hidden_layers = [256, 128, 64]

    model.change_classes(new_classes, hidden_layers=hidden_layers)

    assert isinstance(model.classifier, MLPClassifier)
    assert model.classes == new_classes
    assert model.classifier.in_features == original_in_features
    assert model.classifier.out_features == len(new_classes)
    assert model.classifier.hidden_layer_sizes == tuple(hidden_layers)
    assert model.classifier.classes == new_classes

    # Test forward pass
    dummy_input = torch.randn(3, 1, 224, 224)
    output = model.network(dummy_input)
    assert output.shape == (3, len(new_classes))


def test_change_classes_mlp_no_hidden_layers():
    """Test change_classes with empty tuple for hidden layers (creates MLPClassifier with no hidden layers)"""
    model = cnn.CNN(
        architecture="resnet18",
        classes=["x", "y"],
        sample_duration=5.0,
        sample_rate=22050,
        channels=1,
        arch_weights=None,
    )

    original_in_features = model.classifier.in_features

    # Test with empty tuple - should create MLPClassifier with no hidden layers
    new_classes = ["noise", "signal"]
    hidden_layers = ()

    model.change_classes(new_classes, hidden_layers=hidden_layers)

    assert isinstance(model.classifier, MLPClassifier)
    assert model.classes == new_classes
    assert model.classifier.in_features == original_in_features
    assert model.classifier.out_features == len(new_classes)
    assert model.classifier.hidden_layer_sizes == ()
    assert model.classifier.classes == new_classes

    # Test forward pass
    dummy_input = torch.randn(1, 1, 224, 224)
    output = model.network(dummy_input)
    assert output.shape == (1, len(new_classes))


def test_change_classes_back_to_linear():
    """Test changing from MLPClassifier back to torch.nn.Linear"""
    model = cnn.CNN(
        architecture="resnet18",
        classes=["a", "b"],
        sample_duration=5.0,
        sample_rate=22050,
        channels=1,
        arch_weights=None,
    )

    original_in_features = model.classifier.in_features

    # First change to MLPClassifier
    model.change_classes(["x", "y", "z"], hidden_layers=[64])
    assert isinstance(model.classifier, MLPClassifier)

    # Then change back to Linear (hidden_layers=None)
    new_classes = ["final_a", "final_b"]
    model.change_classes(new_classes, hidden_layers=None)

    assert isinstance(model.classifier, torch.nn.Linear)
    assert model.classes == new_classes
    assert model.classifier.in_features == original_in_features
    assert model.classifier.out_features == len(new_classes)

    # Test forward pass
    dummy_input = torch.randn(2, 1, 224, 224)
    output = model.network(dummy_input)
    assert output.shape == (2, len(new_classes))


def test_change_classes_mlp_from_existing_mlp():
    """Test changing classes when starting with MLPClassifier"""
    model = cnn.CNN(
        architecture="resnet18",
        classes=["a", "b"],
        sample_duration=5.0,
        sample_rate=22050,
        channels=1,
        arch_weights=None,
    )

    # First create an MLPClassifier
    model.change_classes(["x", "y"], hidden_layers=[32])
    original_in_features = model.classifier.in_features
    assert isinstance(model.classifier, MLPClassifier)

    # Now change to a different MLPClassifier configuration
    new_classes = ["class1", "class2", "class3", "class4"]
    new_hidden_layers = [128, 64]

    model.change_classes(new_classes, hidden_layers=new_hidden_layers)

    assert isinstance(model.classifier, MLPClassifier)
    assert model.classes == new_classes
    assert model.classifier.in_features == original_in_features
    assert model.classifier.out_features == len(new_classes)
    assert model.classifier.hidden_layer_sizes == tuple(new_hidden_layers)
    assert model.classifier.classes == new_classes

    # Test forward pass
    dummy_input = torch.randn(1, 1, 224, 224)
    output = model.network(dummy_input)
    assert output.shape == (1, len(new_classes))


def test_change_classes_invalid_hidden_layers():
    """Test change_classes with invalid hidden_layers parameter"""
    model = cnn.CNN(
        architecture="resnet18",
        classes=["a", "b"],
        sample_duration=5.0,
        sample_rate=22050,
        channels=1,
        arch_weights=None,
    )

    # Test with invalid hidden_layers type
    with pytest.raises(ValueError, match="hidden_layers must be None"):
        model.change_classes(["x", "y"], hidden_layers="invalid")

    with pytest.raises(ValueError, match="hidden_layers must be None"):
        model.change_classes(["x", "y"], hidden_layers=123)


def test_change_classes_single_hidden_layer_list():
    """Test change_classes with single hidden layer specified as list"""
    model = cnn.CNN(
        architecture="resnet18",
        classes=["a", "b"],
        sample_duration=5.0,
        sample_rate=22050,
        channels=1,
        arch_weights=None,
    )

    # Test with list instead of tuple
    new_classes = ["bird", "noise"]
    hidden_layers = [100]  # List instead of tuple

    model.change_classes(new_classes, hidden_layers=hidden_layers)

    assert isinstance(model.classifier, MLPClassifier)
    assert model.classifier.hidden_layer_sizes == (100,)  # Should be converted to tuple
    assert model.classifier.classes == list(new_classes)


def test_change_classes_preserves_device():
    """Test that change_classes preserves model device"""
    model = cnn.CNN(
        architecture="resnet18",
        classes=["a", "b"],
        sample_duration=5.0,
        sample_rate=22050,
        channels=1,
        arch_weights=None,
    )

    # Move model to CPU
    model.device = "cpu"  # setter converts to torch.device('cpu')

    # Change classes with MLPClassifier
    model.change_classes(["x", "y", "z"], hidden_layers=[64])

    # Check that new classifier is on the same device
    assert next(model.classifier.parameters()).device == torch.device("cpu")

    # Test forward pass on same device
    dummy_input = torch.randn(1, 1, 224, 224).to(model.device)
    output = model.network(dummy_input)
    assert output.device == model.device


def test_embed_to_hoplite_db_inserts_embeddings_and_commits(monkeypatch):
    """Verify embed_to_hoplite_db() inserts batch embeddings and commits progress to DB."""

    class FakeDataset(torch.utils.data.Dataset):
        def __init__(self, label_df):
            self.label_df = label_df
            self._samples = [
                types.SimpleNamespace(
                    source="tests/audio/silence_10s.mp3", start_time=0.0, duration=1.0
                ),
                types.SimpleNamespace(
                    source="tests/audio/silence_10s.mp3", start_time=1.0, duration=1.0
                ),
            ]

        def __len__(self):
            return len(self._samples)

        def __getitem__(self, idx):
            return self._samples[idx]

    class FakeDB:
        def __init__(self):
            self.commits = 0
            self._deployments = []

        def get_all_deployments(self, filter=None):
            return self._deployments

        def insert_deployment(self, name, project=""):
            self._deployments.append(
                types.SimpleNamespace(id=42, name=name, project=project)
            )
            return 42

        def get_all_recordings(self, filter=None):
            return []

        def commit(self):
            self.commits += 1

    inserted_batches = []

    def fake_insert_embeddings(
        db,
        batch_samples,
        batch_embeddings,
        overflow_mode,
        file_to_id,
        file_to_datetime=None,
        audio_root=None,
        deployment_id=None,
    ):
        inserted_batches.append(
            (len(batch_samples), batch_embeddings.shape[0], deployment_id)
        )
        # return window_ids, failed_to_insert
        return list(range(len(batch_samples))), []

    def fake_load_or_create(db, embedding_dim=None, cfg=None):
        return db

    def fake_handle_existing_windows(
        db,
        clips,
        embedding_exists_mode,
        deployment_id=None,
        deployment_name=None,
        project=None,
        rounding_precision=6,
    ):
        return None

    monkeypatch.setattr(cnn, "_require_hoplite", lambda: None)
    monkeypatch.setattr(cnn, "_check_or_set_model_id", lambda db, model_id: None)

    import opensoundscape.vector_database as vector_db

    monkeypatch.setattr(
        vector_db, "load_or_create_hoplite_usearch_db", fake_load_or_create
    )
    monkeypatch.setattr(
        vector_db, "_handle_existing_windows", fake_handle_existing_windows
    )
    monkeypatch.setattr(vector_db, "_insert_embeddings", fake_insert_embeddings)

    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=1.0,
        sample_rate=22050,
        arch_weights=None,
    )
    label_df = pd.DataFrame(
        {0: [1, 0], 1: [0, 1]},
        index=pd.MultiIndex.from_tuples(
            [
                ("tests/audio/silence_10s.mp3", 0.0, 1.0),
                ("tests/audio/silence_10s.mp3", 1.0, 2.0),
            ],
            names=["file", "start_time", "end_time"],
        ),
    )

    dataloader = torch.utils.data.DataLoader(
        FakeDataset(label_df), batch_size=1, collate_fn=identity
    )
    # like SafeAudioDataloader.report()
    dataloader.report = lambda log=None: pd.DataFrame(columns=["error"])
    model.predict_dataloader = lambda *args, **kwargs: dataloader
    model._check_or_get_default_embedding_layer = lambda target_layer=None: "fake_layer"
    model.batch_forward = lambda batch_samples, targets, avgpool=True: {
        "fake_layer": np.ones((len(batch_samples), 2), dtype=np.float32)
    }

    db = FakeDB()
    out_db, info = model.embed_to_hoplite_db(
        samples=label_df,
        db=db,
        deployment="dep-1",
        batch_size=1,
        commit_frequency_batches=1,
        progress_bar=False,
    )

    assert out_db is db
    assert len(inserted_batches) == 2
    assert all(item[0] == 1 for item in inserted_batches)
    assert db.commits >= 2
    assert "insertion_failures" in info


def test_similarity_search_hoplite_db_returns_compiled_results(monkeypatch):
    """Verify similarity_search_hoplite_db() embeds queries and wraps vector-db search results."""
    monkeypatch.setattr(cnn, "_require_hoplite", lambda: None)

    model = cnn.CNN(
        architecture="resnet18",
        classes=[0, 1],
        sample_duration=1.0,
        arch_weights=None,
        sample_rate=22050,
    )

    emb_df = pd.DataFrame(
        [[0.1, 0.2], [0.3, 0.4]],
        index=pd.MultiIndex.from_tuples(
            [("q1.wav", 0.0, 1.0), ("q2.wav", 1.0, 2.0)],
            names=["file", "start_time", "end_time"],
        ),
    )
    model.embed = lambda query_samples, audio_root=None, **kwargs: emb_df

    import opensoundscape.vector_database as vector_db

    monkeypatch.setattr(
        vector_db,
        "similarity_search_hoplite_db",
        lambda **kwargs: [
            {
                "file": "m.wav",
                "window_id": 9,
                "sort_score": 0.9,
                "start_time": 0.0,
                "end_time": 1.0,
            }
        ],
    )

    results = model.similarity_search_hoplite_db(
        query_samples=["q1.wav", "q2.wav"],
        db=object(),
        num_results=1,
        audio_root="/audio",
    )

    assert len(results) == 2
    assert results.at[0, "query_file"] == "q1.wav"
    assert results.at[0, "window_id"] == 9
    assert results.at[0, "sort_score"] == 0.9
    assert results.at[0, "start_time"] == 0.0
    assert results.at[1, "query_file"] == "q2.wav"


@onnx_deps
def test_save_onnx(onnx_save_path, test_sample_tuple):
    from opensoundscape import CNN, preprocessors

    model = CNN(
        architecture="efficientnet_b0",
        classes=[0, 1, 2, 3],
        sample_duration=3,
        preprocessor_cls=preprocessors.TorchSpectrogramPreprocessor,
        sample_rate=32000,
        arch_weights=None,
    )
    original_sample_shape = model.preprocessor.forward(test_sample_tuple).data.shape
    onnx_program = model.save_onnx(onnx_save_path)

    # Using the saved model for inference with onnx runtime:

    import onnx, onnxruntime
    import numpy as np

    combined_model = onnx.load(onnx_save_path)
    output_names = [node.name for node in combined_model.graph.output]

    onnx.checker.check_model(combined_model)

    EP_list = [
        "CPUExecutionProvider"
    ]  # ["CUDAExecutionProvider", "CPUExecutionProvider"]
    ort_session = onnxruntime.InferenceSession(onnx_save_path, providers=EP_list)

    # make up some random inputs
    audio_samples_per_input = (
        combined_model.graph.input[0].type.tensor_type.shape.dim[2].dim_value
    )
    batch_size = 3
    input_batched = np.random.rand(batch_size, 1, audio_samples_per_input).astype(
        np.float32
    )

    # compute ONNX Runtime output prediction
    ort_inputs = {ort_session.get_inputs()[0].name: input_batched}
    ort_outs = ort_session.run(None, ort_inputs)

    # restore the name-value dictionary mapping of outputs
    outs_dict = {name: ort_outs[i] for i, name in enumerate(output_names)}
    assert outs_dict["classifier"].shape == (batch_size, 4)
    assert outs_dict["embedding"].shape == (batch_size, 1280)
    assert outs_dict["sample"].shape == tuple(
        [batch_size] + list(original_sample_shape)
    )

    # Example 2: Exporting a model with customized preprocessing transforms
    model = CNN(
        architecture="resnet18",
        classes=[0, 1, 2, 3],
        sample_duration=3,
        preprocessor_cls=preprocessors.TorchSpectrogramPreprocessor,
        sample_rate=32000,
        bandpass_range=(3000, 10000),
        lower_dB_range=-30,
        rescale_mean_sd=(-30, 20),
        spec_nfft=512,
        spec_window_length=512,
        spec_hop_length=128,
        # resize_ft=(200, 512), # using resize_ft breaks serialization for json save/load!
        n_mels=64,
        arch_weights=None,
    )
    onnx_program = model.save_onnx(onnx_save_path)

    # Example 3: Writing a custom list of preprocessing transforms
    import torchaudio
    from opensoundscape import CNN, preprocessors

    model = CNN(
        "resnet18", classes=[0], sample_duration=5, arch_weights=None, sample_rate=32000
    )
    # custom list of torchaudio and torchvision transforms
    my_transforms = [
        torchaudio.transforms.Spectrogram(
            n_fft=512,
            win_length=512,
            hop_length=128,
            center=False,
        ),
        torchaudio.transforms.AmplitudeToDB(top_db=80),
    ]
    model.preprocessor = preprocessors.TorchSpectrogramPreprocessor(
        sample_rate=32000,
        sample_duration=model.preprocessor.sample_duration,
        torch_transforms=my_transforms,
    )
    onnx_program = model.save_onnx(onnx_save_path)
