"""Independent regressions for the final PR1295 audit (no online services)."""

import inspect
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from opensoundscape import CNN
from opensoundscape.logging import FileLogger, logger_lifecycle
from opensoundscape.ml.lightning import LightningSpectrogramModule


def tiny_network():
    return torch.nn.Sequential(
        torch.nn.Conv2d(3, 2, 1),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(2, 2),
    )


def make_model(cls=CNN):
    return cls(
        architecture=tiny_network(),
        classes=[0, 1],
        sample_duration=1,
        sample_rate=16000,
        height=32,
        width=32,
    )


@pytest.mark.parametrize(
    "method,expected",
    [
        (
            CNN.__call__,
            ["self", "dataloader", "progress_bar", "targets", "avgpool_intermediates"],
        ),
        (
            CNN.predict,
            [
                "self",
                "samples",
                "batch_size",
                "num_workers",
                "activation_layer",
                "clip_overlap",
                "overlap_fraction",
                "clip_step",
                "final_clip",
                "bypass_augmentations",
                "invalid_samples_log",
                "raise_errors",
                "return_invalid_samples",
                "progress_bar",
                "audio_root",
                "output_size_warning",
            ],
        ),
        (
            CNN.train,
            [
                "self",
                "train_df",
                "validation_df",
                "steps",
                "batch_size",
                "num_workers",
                "save_path",
                "save_interval",
                "log_interval",
                "validation_interval",
                "reset_optimizer",
                "restart_scheduler",
                "invalid_samples_log",
                "raise_errors",
                "progress_bar",
                "audio_root",
                "reload_best_at_end",
            ],
        ),
        (
            CNN.embed_to_hoplite_db,
            [
                "self",
                "samples",
                "db",
                "deployment",
                "project",
                "file_to_datetime",
                "target_layer",
                "progress_bar",
                "audio_root",
                "embedding_exists_mode",
                "commit_frequency_batches",
                "overflow_mode",
                "embedding_dim",
                "strict_matching",
            ],
        ),
    ],
)
def test_original_positional_layout(method, expected):
    params = inspect.signature(method).parameters
    assert [
        n for n, p in params.items() if p.kind == p.POSITIONAL_OR_KEYWORD
    ] == expected
    assert params["wandb_session"].kind == inspect.Parameter.KEYWORD_ONLY


def test_legacy_logger_is_temporary_and_recovers(tmp_path):
    class Model:
        model_logger = None

        @logger_lifecycle("train")
        def operate(self, *, wandb_session=None, fail=False):
            if fail:
                raise TimeoutError("operation")
            return self.model_logger

    model = Model()
    for i in range(2):
        logger = FileLogger(tmp_path / f"{i}.log")
        with pytest.warns(DeprecationWarning):
            assert model.operate(wandb_session=logger) is logger
        assert model.model_logger is None
        assert model.operate() is None
        with pytest.warns(DeprecationWarning), pytest.raises(TimeoutError):
            model.operate(wandb_session=logger, fail=True)
        assert model.model_logger is None
        assert not getattr(model, "_logger_operation_active", False)


def test_cleanup_interrupt_takes_priority_over_operation_exception(tmp_path):
    class InterruptLogger(FileLogger):
        def finish(self, **kwargs):
            raise KeyboardInterrupt("cleanup interrupt")

    class Model:
        model_logger = InterruptLogger(tmp_path / "log")

        @logger_lifecycle("train")
        def operate(self):
            raise ValueError("primary error")

    model = Model()
    with pytest.raises(KeyboardInterrupt, match="cleanup interrupt") as error:
        model.operate()
    assert isinstance(error.value.__cause__, ValueError)
    assert not getattr(model, "_logger_operation_active", False)


def test_outer_lightning_hooks_not_saved(tmp_path, monkeypatch):
    model = make_model(LightningSpectrogramModule)
    handle = model.register_forward_hook(lambda *args: None)
    seen = []

    class Trainer:
        def __init__(self):
            self.strategy = SimpleNamespace(connect=lambda model: seen.append(model))

        def save_checkpoint(self, *args, **kwargs):
            assert not seen[0]._forward_hooks
            assert seen[0].model_logger is None
            assert seen[0]._trainer is None

    monkeypatch.setattr("opensoundscape.ml.lightning.L.Trainer", Trainer)
    model.save(tmp_path / "model.ckpt")
    assert handle.id in model._forward_hooks


def test_fit_with_trainer_consumes_legacy_session():
    parameter = inspect.signature(
        LightningSpectrogramModule.fit_with_trainer
    ).parameters.get("wandb_session")
    assert parameter is not None
    assert parameter.kind == inspect.Parameter.KEYWORD_ONLY


def test_old_pickle_without_logger_field_still_predicts(tmp_path):
    model = make_model()
    del model._model_logger
    path = tmp_path / "legacy.pt"
    torch.save(model, path)
    loaded = CNN.load(path, device="cpu")
    assert loaded.logger is None
    assert loaded(torch.utils.data.DataLoader([]), False) == {
        loaded.class_outputs_key: []
    }


def test_lightning_empty_prediction():
    model = make_model(LightningSpectrogramModule)
    assert model.predict_with_trainer([]).shape == (0, 2)


def test_lightning_forward_masks_invalid_samples():
    model = make_model(LightningSpectrogramModule)
    samples = [
        SimpleNamespace(
            data=None if invalid else torch.ones(3, 32, 32),
            labels=pd.Series([1, 0]),
        )
        for invalid in [False, True]
    ]
    output = model(samples)
    assert torch.isfinite(output[0]).all()
    assert torch.isnan(output[1]).all()
