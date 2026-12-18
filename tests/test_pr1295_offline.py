"""Real SDK offline history, generated audio, and Lightning integration."""

import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch
import wandb
from lightning.pytorch.loggers import WandbLogger as LightningWandbLogger
from wandb.proto import wandb_internal_pb2

from opensoundscape.logging import WandBLogger, wandb_table
from opensoundscape.ml.datasets import AudioFileDataset
from opensoundscape.ml.lightning import (
    LightningSpectrogramModule,
    _OpenSoundscapeLightningLogger,
)
from test_pr1295_regressions import make_model


def read_records(run_dir):
    """Decode persisted W&B LevelDB records, including fragmented messages."""
    data = next(Path(run_dir).glob("*.wandb")).read_bytes()
    assert data[:4] == b":W&B"
    offset, fragments, records = 7, [], []
    while offset < len(data):
        remaining = 32768 - offset % 32768
        if remaining < 7:
            offset += remaining
            continue
        _, length, kind = struct.unpack("<IHB", data[offset : offset + 7])
        offset += 7
        if kind == 0:
            offset += remaining - 7
            continue
        fragment = data[offset : offset + length]
        assert len(fragment) == length
        offset += length
        if kind in (1, 2):
            fragments = [fragment]
        else:
            assert kind in (3, 4)
            fragments.append(fragment)
        if kind in (1, 4):
            record = wandb_internal_pb2.Record()
            record.ParseFromString(b"".join(fragments))
            records.append(record)
    return records


def read_history(run_dir):
    rows = []
    for record in read_records(run_dir):
        if record.WhichOneof("record_type") == "history":
            row = {}
            for item in record.history.item:
                keys = list(item.nested_key) or [item.key]
                target = row
                for key in keys[:-1]:
                    target = target.setdefault(key, {})
                target[keys[-1]] = json.loads(item.value_json)
            rows.append(row)
    return rows


@pytest.fixture
def audio_data(tmp_path):
    root = tmp_path / "nested audio"
    root.mkdir()
    for i in range(2):
        t = np.arange(16000) / 16000
        sf.write(
            root / f"sample{i}.wav",
            np.sin(2 * np.pi * (300 + i * 100) * t) * 0.1,
            16000,
        )
    frame = pd.DataFrame(
        [[1, 0], [0, 1]], columns=[0, 1], index=["sample0.wav", "sample1.wav"]
    )
    return root, frame


def test_durable_history_mixed_steps_tables_config_and_restart(tmp_path, audio_data):
    root, frame = audio_data
    model = make_model()
    for operation in range(2):
        run = wandb.init(mode="offline", dir=str(tmp_path), reinit=True)
        run_dir = Path(run.dir).parent
        try:
            logger = WandBLogger(run, watch_freq=None, gradcam=False)
            logger.update_config({"batch_size": 1})
            logger.update_config({"batch_size": 2})
            assert run.config["batch_size"] == 2
            dataset = AudioFileDataset(
                frame, model.preprocessor, audio_root=root, bypass_augmentations=True
            )
            table = wandb_table(dataset, classes_to_extract=[0], raise_exceptions=True)
            assert len(table.data) == 2
            for index, step in enumerate([9, 2, 2, 100]):
                logger.log_metrics(
                    {"event": index, "nested": {0: {1: index}}}, step=step
                )
                if index == 1:
                    logger.log_metrics({"samples": table})
            with pytest.raises(ValueError):
                logger.log_metrics({"must_not_exist": 1}, commit=False)
            assert run.step == 5
        finally:
            run.finish()
        rows = read_history(run_dir)
        assert [r["_step"] for r in rows] == list(range(5))
        assert [r["model_step"] for r in rows if "model_step" in r] == [9, 2, 2, 100]
        assert [r["event"] for r in rows if "event" in r] == list(range(4))
        assert sum("samples" in r for r in rows) == 1
        assert not any("must_not_exist" in r for r in rows)
        table_file = (
            run_dir
            / "files"
            / next(r["samples"]["path"] for r in rows if "samples" in r)
        )
        stored = json.loads(table_file.read_text())
        assert len(stored["data"]) == 2
        assert stored["columns"][-1] == "0"
        # Table media are persisted in offline artifact staging by recent SDKs.
        entries = [
            entry
            for record in read_records(run_dir)
            if record.WhichOneof("record_type") == "artifact"
            for entry in record.artifact.manifest.contents
        ]
        for prefix in ("media/audio/", "media/images/"):
            media = [entry for entry in entries if entry.path.startswith(prefix)]
            assert media
            assert all(
                Path(entry.local_path).stat().st_size == entry.size > 0
                for entry in media
            )
        (run_dir / "decoded-history.json").write_text(json.dumps(rows, indent=2))


@pytest.mark.parametrize(
    "initialization",
    ["lazy", "initialized", "two_lazy", "different_run", "bridge_and_native"],
)
def test_real_lightning_same_run_dedup_and_scheduler(
    tmp_path, audio_data, initialization
):
    from packaging.version import Version

    if initialization == "different_run" and Version(wandb.__version__) < Version(
        "0.19.9"
    ):
        pytest.skip("W&B before 0.19.9 does not support concurrent create_new runs")
    root, frame = audio_data
    model = make_model(LightningSpectrogramModule)
    other = None
    if initialization == "different_run":
        other = wandb.init(mode="offline", dir=str(tmp_path), reinit=True)
    run = wandb.init(
        mode="offline", dir=str(tmp_path), reinit="create_new" if other else True
    )
    run_dir = Path(run.dir).parent
    try:
        wrapped_run = other or run
        model.model_logger = WandBLogger(
            wrapped_run,
            watch_freq=None,
            gradcam=False,
            n_preview_samples=1,
            n_top_samples=1,
            log_interval=1,
        )
        # For a distinct run case both loggers are already explicitly bound.
        logger = LightningWandbLogger(
            experiment=(
                run if initialization in ("initialized", "different_run") else None
            )
        )
        if initialization in ("lazy", "two_lazy"):
            assert logger._experiment is None
        loggers = (
            [logger, LightningWandbLogger()] if initialization == "two_lazy" else logger
        )
        if initialization == "bridge_and_native":
            loggers = [_OpenSoundscapeLightningLogger(model.model_logger), logger]
        callbacks = []
        model.lr_scheduler_params = {
            "class": torch.optim.lr_scheduler.StepLR,
            "kwargs": {"step_size": 1, "gamma": 0.5},
        }
        trainer = model.fit_with_trainer(
            frame,
            frame,
            batch_size=1,
            epochs=1,
            audio_root=root,
            save_path=tmp_path / "checkpoints",
            logger=loggers,
            callbacks=callbacks,
            accelerator="cpu",
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            invalid_samples_log=None,
        )
        assert callbacks == []
        assert len(trainer.loggers) == (2 if other else 1)
        assert sum(
            isinstance(x, _OpenSoundscapeLightningLogger) for x in trainer.loggers
        ) == (1 if other else 0)
        assert (
            trainer.lr_scheduler_configs[0].scheduler.last_epoch
            == trainer.global_step
            == 2
        )
        assert trainer.optimizers[0].param_groups[0]["lr"] == pytest.approx(
            0.001 * 0.5**2
        )
        assert not getattr(model, "_logger_operation_active", False)
    finally:
        run.finish()
        if other:
            other.finish()
    rows = read_history(run_dir)
    training = [r for r in rows if "train_loss_step" in r]
    assert len(training) == 2
    assert len({r["trainer/global_step"] for r in training}) == 2
    assert [r["_step"] for r in rows] == list(range(len(rows)))
    (run_dir / "decoded-history.json").write_text(json.dumps(rows, indent=2))


def test_generated_audio_cnn_and_lightning_old_api_paths(tmp_path, audio_data):
    root, frame = audio_data
    model = make_model()
    model.train(
        frame,
        frame,
        steps=2,
        batch_size=2,
        audio_root=root,
        save_path=tmp_path / "cnn",
        validation_interval=1,
        reload_best_at_end=False,
        invalid_samples_log=None,
        progress_bar=False,
    )
    loader = model.predict_dataloader(frame, audio_root=root, batch_size=2)
    # Actual old positional call; the second parameter still means progress_bar.
    outputs = model(loader, False)
    assert outputs[model.class_outputs_key].shape == (2, 2)
    preds = model.predict(frame, audio_root=root, progress_bar=False)
    assert preds.shape == (2, 2) and np.isfinite(preds).all().all()
    absolute = frame.copy()
    absolute.index = [str(root / p) for p in frame.index]
    assert np.allclose(model.predict(absolute, progress_bar=False), preds)
    lm = make_model(LightningSpectrogramModule)
    trainer = lm.fit_with_trainer(
        frame,
        epochs=1,
        batch_size=2,
        audio_root=root,
        logger=False,
        save_path=tmp_path / "lightning",
        accelerator="cpu",
        enable_progress_bar=False,
        enable_model_summary=False,
        invalid_samples_log=None,
    )
    assert trainer.global_step == 1
    predicted = lm.predict_with_trainer(
        frame,
        audio_root=root,
        lightning_trainer_kwargs={
            "accelerator": "cpu",
            "logger": False,
            "enable_progress_bar": False,
        },
    )
    assert predicted.shape == (2, 2) and np.isfinite(predicted).all().all()
    missing = frame.copy()
    missing.index = ["missing0.wav", "missing1.wav"]
    # Dataset construction intentionally validates the first path immediately.
    with pytest.raises(FileNotFoundError):
        model.predict(missing, audio_root=root, progress_bar=False)
    mixed = frame.copy()
    mixed.index = [frame.index[0], "missing1.wav"]
    result, invalid = model.predict(
        mixed, audio_root=root, return_invalid_samples=True, progress_bar=False
    )
    assert np.isfinite(result.iloc[0]).all()
    assert result.iloc[1].isna().all() and len(invalid) == 1


def test_legacy_fit_session_is_temporary_with_real_offline_runs(tmp_path, audio_data):
    root, frame = audio_data
    model = make_model(LightningSpectrogramModule)
    options = dict(
        epochs=1,
        batch_size=2,
        audio_root=root,
        logger=False,
        save_path=tmp_path / "checkpoints",
        accelerator="cpu",
        enable_progress_bar=False,
        enable_model_summary=False,
        invalid_samples_log=None,
    )
    for index in range(2):
        run = wandb.init(mode="offline", dir=str(tmp_path), reinit=True)
        try:
            # Wrap the run to keep this test focused on the compatibility entry.
            logger = WandBLogger(
                run, watch_freq=None, gradcam=False, n_preview_samples=1, log_interval=1
            )
            with pytest.warns(DeprecationWarning, match="wandb_session"):
                trainer = model.fit_with_trainer(frame, wandb_session=logger, **options)
            assert trainer.global_step == 1
            assert model.model_logger is None
        finally:
            run.finish()
        assert model.model_logger is None
        if index == 0:
            model.fit_with_trainer(frame, **options)
            assert model.model_logger is None


def test_gradcam_table_retains_audio_root_for_successful_rows(
    tmp_path, audio_data, monkeypatch
):
    from types import SimpleNamespace
    from opensoundscape import logging

    root, frame = audio_data
    model = make_model()
    dataset = AudioFileDataset(
        frame, model.preprocessor, audio_root=root, bypass_augmentations=True
    )
    received = []

    def generate(samples, classes, audio_root):
        received.append((len(samples), classes, audio_root))
        return [
            SimpleNamespace(
                cam=SimpleNamespace(
                    create_rgb_heatmaps=lambda **kwargs: np.zeros(
                        (32, 32, 3), dtype=np.uint8
                    )
                )
            )
            for _ in samples.index
        ]

    monkeypatch.setattr(logging, "find_spec", lambda name: object())
    table = wandb_table(
        dataset,
        classes_to_extract=[0],
        gradcam_model=SimpleNamespace(generate_cams=generate),
        raise_exceptions=True,
    )
    assert received == [(2, [0], root)]
    assert len(table.data) == 2
    assert table.columns[-1] == "0 GradCAM"
