"""Fault injection verifies exception priority and post-failure state."""

from types import SimpleNamespace

import pytest
import torch

from opensoundscape.logging import (
    FileLogger,
    WandBLogger,
    logger_lifecycle,
    wandb_table,
)
from test_pr1295_regressions import make_model


@pytest.mark.parametrize("stage", ["setup", "operation", "finish"])
@pytest.mark.parametrize(
    "error_type", [TimeoutError, ConnectionResetError, KeyboardInterrupt, SystemExit]
)
def test_failures_clear_active_state_and_allow_reuse(tmp_path, stage, error_type):
    class Logger(FileLogger):
        fail = True

        def setup(self, **kwargs):
            if self.fail and stage == "setup":
                raise error_type("injected")

        def finish(self, **kwargs):
            if self.fail and stage == "finish":
                raise error_type("injected")

    logger = Logger(tmp_path / "fault.log")

    class Model:
        model_logger = logger

        @logger_lifecycle("train")
        def outer(self):
            return self.inner()

        @logger_lifecycle("predict")
        def inner(self):
            if logger.fail and stage == "operation":
                raise error_type("injected")
            return "recovered"

    model = Model()
    with pytest.raises(error_type, match="injected"):
        model.outer()
    assert not getattr(model, "_logger_operation_active", False)
    logger.fail = False
    assert model.outer() == "recovered"


@pytest.mark.parametrize("cleanup_type", [TimeoutError, ConnectionResetError])
def test_primary_error_not_replaced_by_ordinary_cleanup(tmp_path, cleanup_type):
    class Logger(FileLogger):
        def finish(self, **kwargs):
            raise cleanup_type("cleanup")

    class Model:
        model_logger = Logger(tmp_path / "error.log")

        @logger_lifecycle("train")
        def operate(self):
            raise ValueError("primary")

    model = Model()
    with pytest.raises(ValueError, match="primary") as caught:
        model.operate()
    if callable(getattr(caught.value, "add_note", None)):
        assert "cleanup" in " ".join(caught.value.__notes__)
    else:
        assert isinstance(caught.value.__context__, cleanup_type)
        assert str(caught.value.__context__) == "cleanup"
    assert not getattr(model, "_logger_operation_active", False)


@pytest.mark.parametrize(
    "error_type", [TimeoutError, ConnectionResetError, KeyboardInterrupt, SystemExit]
)
def test_watch_partial_registration_failure_removes_only_new_hooks(error_type):
    model = make_model()
    original = model.network.register_forward_hook(lambda *args: None)
    parameter = next(model.network.parameters())
    original_parameter = parameter.register_hook(lambda grad: grad)

    class Run:
        def log(self, *args, **kwargs):
            pass

        def watch(self, network, **kwargs):
            network.register_forward_hook(lambda *args: None)
            parameter.register_hook(lambda grad: grad)
            raise error_type("watch failed")

        def unwatch(self, network):
            raise ConnectionResetError("unwatch failed")

    logger = WandBLogger(Run())
    with pytest.raises(error_type, match="watch failed"):
        logger.setup(model, stage="train")
    assert set(model.network._forward_hooks) == {original.id}
    assert set(parameter._backward_hooks) == {original_parameter.id}
    assert logger._hook_mappings == [] and logger._watch_requested is False
    logger.finish(model, stage="train")


def test_pickle_roundtrip_hooks_and_failed_save_leave_original_usable(
    tmp_path, monkeypatch
):
    model = make_model()
    hook = model.network.register_forward_hook(lambda *args: None)
    parameter = next(model.network.parameters())
    back = parameter.register_hook(lambda grad: grad)
    x = torch.randn(2, 3, 32, 32)
    before = model.network(x).detach().clone()
    model.save(tmp_path / "model.pt", pickle=True)
    loaded = torch.load(tmp_path / "model.pt", weights_only=False)
    assert not loaded.network._forward_hooks
    assert not next(loaded.network.parameters())._backward_hooks
    assert torch.equal(before, loaded.network(x).detach())
    assert hook.id in model.network._forward_hooks
    assert back.id in parameter._backward_hooks
    model.network(x).sum().backward()
    assert parameter.grad is not None

    def fail(*args, **kwargs):
        raise OSError("disk failure")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(RuntimeError):
        model.save(tmp_path / "failed.pt", pickle=True)
    assert torch.equal(before, model.network(x).detach())
    assert hook.id in model.network._forward_hooks


@pytest.mark.parametrize("error_type", [TimeoutError, KeyboardInterrupt, SystemExit])
def test_table_error_policy_does_not_hide_control_flow(error_type):
    class Dataset:
        def __len__(self):
            return 1

        def __getitem__(self, index):
            raise error_type("table failure")

    if error_type is TimeoutError:
        assert len(wandb_table(Dataset()).data) == 0
        with pytest.raises(TimeoutError):
            wandb_table(Dataset(), raise_exceptions=True)
    else:
        with pytest.raises(error_type):
            wandb_table(Dataset())


@pytest.mark.parametrize("value", [0, -1, True, False, 1.5, "2", None])
def test_log_interval_rejects_invalid_values(tmp_path, value):
    with pytest.raises(ValueError, match="positive integer"):
        FileLogger(tmp_path / "invalid.log", log_interval=value)
    with pytest.raises(ValueError, match="positive integer"):
        WandBLogger(
            SimpleNamespace(log=lambda *args, **kwargs: None), log_interval=value
        )


def test_file_config_repeated_updates_are_retained(tmp_path):
    import json

    logger = FileLogger(tmp_path / "config.log", log_interval=1)
    for count in [1, 2]:
        logger.update_config({"batch_size": count})
    records = [
        json.loads(line.split(" ", 1)[1])
        for line in logger.log_file.read_text().splitlines()
    ]
    assert [r["config"]["batch_size"] for r in records] == [1, 2]


def test_nested_key_collision_is_rejected_instead_of_losing_data():
    logger = WandBLogger(
        SimpleNamespace(
            log=lambda *args, **kwargs: pytest.fail("ambiguous mapping reached run")
        )
    )
    with pytest.raises(ValueError, match="collide"):
        logger.log_metrics({"scores": {1: 0.2, "1": 0.9}})


def test_pickle_warn_falls_back_to_dictionary_as_documented(tmp_path, monkeypatch):
    model = make_model()
    saved = []

    def save(value, path):
        saved.append(value)
        if len(saved) == 1:
            raise TypeError("not picklable")

    monkeypatch.setattr(torch, "save", save)
    with pytest.warns(UserWarning):
        model.save(tmp_path / "fallback.pt", pickle=True, error="warn")
    assert len(saved) == 2
    assert "weights" in saved[1]
    assert "opensoundscape_version" in saved[1]
