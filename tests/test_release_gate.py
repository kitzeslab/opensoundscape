"""Regressions for logger integration with the current development branch."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import wandb

from accountless_support import offline_snapshot, tiny_model, wave_data
from opensoundscape import logging
from opensoundscape.logging import FileLogger, WandBLogger
from opensoundscape.ml.lightning import LightningSpectrogramModule


def test_logger_interval_independent_of_training_evaluation_interval(tmp_path):
    root, frame = wave_data(tmp_path)
    model = tiny_model()
    model.logger = FileLogger(tmp_path / "training.log", log_interval=2)
    model.train(
        frame,
        steps=3,
        batch_size=2,
        audio_root=root,
        save_path=tmp_path / "models",
        validation_interval=1,
        reload_best_at_end=False,
        invalid_samples_log=None,
        progress_bar=False,
    )
    assert len(model.loss_hist) == 3 and np.isfinite(model.loss_hist).all()
    assert len(model.train_metrics) == 3
    records = model.logger.log_file.read_text(encoding="utf8").splitlines()
    loss_rows = [
        json.loads(line.split(" ", 1)[1]) for line in records if '"loss"' in line
    ]
    assert [row["step"] for row in loss_rows] == [0, 2]


@pytest.mark.parametrize("engine", ["cnn", "lightning"])
def test_real_offline_logger_with_invalid_audio_and_repeated_prediction(
    tmp_path, engine
):
    root, frame = wave_data(tmp_path)
    model = tiny_model(LightningSpectrogramModule if engine == "lightning" else None)
    frame.index = [frame.index[0], "missing.wav"]
    run = wandb.init(
        mode="offline", dir=str(tmp_path), project="release-gate", reinit=True
    )
    directory = Path(run.dir).parent
    model.model_logger = WandBLogger(
        run, watch_freq=None, gradcam=False, n_preview_samples=2
    )
    try:
        for _ in range(2):
            if engine == "cnn":
                scores, invalid = model.predict(
                    frame,
                    audio_root=root,
                    return_invalid_samples=True,
                    progress_bar=False,
                )
            else:
                scores, invalid = model.predict_with_trainer(
                    frame,
                    audio_root=root,
                    return_invalid_samples=True,
                    lightning_trainer_kwargs={
                        "logger": False,
                        "accelerator": "cpu",
                        "enable_progress_bar": False,
                        "enable_model_summary": False,
                    },
                )
            assert scores.shape == (2, 2)
            assert np.isfinite(scores.iloc[0]).all() and scores.iloc[1].isna().all()
            assert len(invalid) == 1 and "error" in invalid.columns
            assert not getattr(model, "_logger_operation_active", False)
    finally:
        run.finish()
    snapshot = offline_snapshot(directory)
    assert snapshot["record_kinds"]["exit"] == 1
    assert any(
        any(
            isinstance(value, dict) and value.get("_type") == "table-file"
            for value in row.values()
        )
        for row in snapshot["history"]
    )


def test_lightning_logger_without_validation_preserves_callbacks_and_can_repeat(
    tmp_path,
):
    root, frame = wave_data(tmp_path)
    model = tiny_model(LightningSpectrogramModule)
    model.model_logger = FileLogger(tmp_path / "lightning.log", log_interval=1)
    callbacks = ()
    gradients = []
    hook = next(model.network.parameters()).register_hook(
        lambda grad: gradients.append(float(grad.norm()))
    )
    for operation in range(2):
        before = len(gradients)
        model.fit_with_trainer(
            frame,
            epochs=1,
            batch_size=2,
            audio_root=root,
            save_path=tmp_path / str(operation),
            logger=False,
            callbacks=callbacks,
            accelerator="cpu",
            enable_progress_bar=False,
            enable_model_summary=False,
            invalid_samples_log=None,
        )
        assert len(gradients) > before
        assert hook.id in next(model.network.parameters())._backward_hooks
        assert callbacks == ()
        assert not getattr(model, "_logger_operation_active", False)


def test_distinct_server_runs_with_same_path_have_distinct_identities(tmp_path):
    from opensoundscape.ml.lightning import _same_wandb_run

    runs, directories = [], []
    # The SDK rejects simultaneous runs with the same ID, even for different
    # servers. Create them sequentially and retain their real Run metadata.
    for port in (19001, 19002):
        directory = tmp_path / str(port)
        directory.mkdir()
        run = wandb.init(
            mode="offline",
            project="release-gate",
            entity="accountless",
            id="same-path",
            dir=str(directory),
            reinit=True,
            settings=wandb.Settings(base_url=f"http://127.0.0.1:{port}"),
        )
        runs.append(run)
        directories.append(Path(run.dir).parent)
        try:
            WandBLogger(run, watch_freq=None).log_metrics({"server_port": port})
        finally:
            run.finish()
    assert runs[0].path == runs[1].path
    assert not _same_wandb_run(*runs)
    for port, directory in zip((19001, 19002), directories):
        assert [
            row["server_port"] for row in offline_snapshot(directory)["history"]
        ] == [port]


@pytest.mark.parametrize("engine", ["cnn", "lightning"])
def test_empty_validation_rejects_before_training_and_releases_watch(tmp_path, engine):
    root, frame = wave_data(tmp_path)
    model = tiny_model(LightningSpectrogramModule if engine == "lightning" else None)
    gradients = []
    parameter = next(model.network.parameters())
    user_hook = parameter.register_hook(
        lambda gradient: gradients.append(gradient.norm().item())
    )
    before = {name: value.clone() for name, value in model.network.state_dict().items()}
    run = wandb.init(
        mode="offline", project="logger-validation", dir=str(tmp_path), reinit=True
    )
    directory = Path(run.dir).parent
    model.model_logger = WandBLogger(
        run, watch_freq=1, gradcam=False, log_interval=1, n_preview_samples=1
    )

    def train(validation):
        if engine == "cnn":
            model.train(
                frame,
                validation,
                steps=1,
                batch_size=2,
                audio_root=root,
                save_path=tmp_path / "models",
                validation_interval=1,
                reload_best_at_end=False,
                invalid_samples_log=None,
                progress_bar=False,
            )
        else:
            model.fit_with_trainer(
                frame,
                validation,
                epochs=1,
                batch_size=2,
                audio_root=root,
                save_path=tmp_path / "models",
                logger=False,
                accelerator="cpu",
                enable_progress_bar=False,
                enable_model_summary=False,
                num_sanity_val_steps=0,
                invalid_samples_log=None,
            )

    try:
        with pytest.raises(ValueError):
            train(frame.iloc[:0])
        assert not gradients
        assert all(
            torch.equal(before[name], value)
            for name, value in model.network.state_dict().items()
        )
        assert not getattr(model, "_logger_operation_active", False)
        assert not logging._active_models and not logging._active_loggers
        assert not model.model_logger._watch_requested
        assert user_hook.id in parameter._backward_hooks
        train(frame)
        assert gradients and np.isfinite(gradients).all()
        assert any(
            not torch.equal(before[name], value)
            for name, value in model.network.state_dict().items()
        )
        assert user_hook.id in parameter._backward_hooks
        assert not model.model_logger._watch_requested
        assert not logging._active_models and not logging._active_loggers
    finally:
        run.finish()
    snapshot = offline_snapshot(directory)
    assert snapshot["record_kinds"]["exit"] == 1
    assert any("loss" in row or "train_loss_step" in row for row in snapshot["history"])
