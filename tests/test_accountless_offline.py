"""Independent persistent-data checks using real Offline SDK and WAV files."""

import base64
import hashlib
import json
import random
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
import wandb
from lightning.pytorch.loggers import WandbLogger as NativeWandbLogger

from accountless_support import (
    offline_snapshot,
    read_verified_records,
    tiny_model,
    wave_data,
)
from opensoundscape import logging
from opensoundscape.logging import FileLogger, WandBLogger, wandb_table
from opensoundscape.ml.datasets import AudioFileDataset
from opensoundscape.ml.lightning import LightningSpectrogramModule


def test_continuous_tables_metrics_config_and_fragment_integrity(tmp_path):
    root, frame = wave_data(tmp_path)
    model = tiny_model()
    run = wandb.init(
        mode="offline", dir=str(tmp_path), project="accountless", reinit=True
    )
    directory = Path(run.dir).parent
    logger = WandBLogger(run, watch_freq=None, gradcam=False)
    try:
        for value in (1, 2, 3):
            logger.update_config(
                {"config_revision": value, "nested_cfg": {0: {"value": value}}}
            )
        dataset = AudioFileDataset(
            frame, model.preprocessor, audio_root=root, bypass_augmentations=True
        )
        expected = []
        for index, step in enumerate([9, 2, 2, 100, -3]):
            if index < 3:
                logger.log_metrics(
                    {
                        "event_id": f"table-{index}",
                        "samples": wandb_table(
                            dataset, classes_to_extract=[0], raise_exceptions=True
                        ),
                    },
                    step=step,
                )
                expected.append(f"table-{index}")
            logger.log_metrics(
                {
                    "event_id": f"metric-{index}",
                    "metric_value": index,
                    "nested": {0: {1: index}},
                },
                step=step,
            )
            expected.append(f"metric-{index}")
        logger.log_metrics(
            {"event_id": "fragmented", "large_payload": "x" * 70000}, step=0
        )
        expected.append("fragmented")
        assert run.step == len(expected)
    finally:
        run.finish()
    snapshot = offline_snapshot(directory)
    rows = snapshot["history"]
    assert [row["event_id"] for row in rows] == expected
    assert len(rows) == len({row["event_id"] for row in rows}) == 9
    assert [row["metric_value"] for row in rows if "metric_value" in row] == list(
        range(5)
    )
    assert rows[-1]["large_payload"] == "x" * 70000
    assert snapshot["config"]["config_revision"] == 3
    assert snapshot["config"]["nested_cfg"] == {"0": {"value": 3}}
    assert snapshot["fragment_count"] > sum(snapshot["record_kinds"].values())
    assert snapshot["record_kinds"].get("exit", 0) == 1
    for entry_index, entry in enumerate(snapshot["artifacts"]):
        path = Path(entry["local_path"])
        content = path.read_bytes()
        assert len(content) == entry["size"]
        assert (
            base64.b64encode(hashlib.md5(content).digest()).decode() == entry["digest"]
        )
        destination = (
            directory / "verified-artifacts" / str(entry_index) / entry["path"]
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        if entry["path"].endswith(".wav"):
            assert sf.info(path).frames == 16000 and sf.info(path).samplerate == 16000
        if entry["path"].endswith(".table.json"):
            table = json.loads(content)
            assert len(table["data"]) == 2 and table["columns"][-1] == "0"
            assert table["data"][0][0]["_type"] == "audio-file"
            assert table["data"][0][1]["_type"] == "image-file"
    (tmp_path / "expectations.json").write_text(
        json.dumps(
            {"event_ids": expected, "record_count": len(rows), "config_revision": 3},
            indent=2,
        )
    )
    damaged = tmp_path / "damaged"
    damaged.mkdir()
    raw = next(directory.glob("*.wandb")).read_bytes()
    corrupted = bytearray(raw)
    corrupted[20] ^= 1
    (damaged / "run.wandb").write_bytes(corrupted)
    with pytest.raises(AssertionError):
        read_verified_records(damaged)


@pytest.mark.parametrize("kind", ["cnn", "lightning"])
def test_actual_audio_training_validation_prediction_and_durable_records(
    tmp_path, kind
):
    root, frame = wave_data(tmp_path)
    model = tiny_model(LightningSpectrogramModule if kind == "lightning" else None)
    gradients = []
    handle = next(model.network.parameters()).register_hook(
        lambda gradient: gradients.append(float(gradient.norm()))
    )
    run = wandb.init(
        mode="offline", project="accountless", dir=str(tmp_path), reinit=True
    )
    directory = Path(run.dir).parent
    logger = WandBLogger(
        run,
        watch_freq=1,
        gradcam=False,
        n_preview_samples=1,
        n_top_samples=1,
        log_interval=1,
    )
    model.model_logger = logger
    before = {name: value.clone() for name, value in model.network.state_dict().items()}
    try:
        if kind == "cnn":
            model.train(
                frame,
                frame,
                steps=2,
                batch_size=2,
                audio_root=root,
                save_path=tmp_path / "models",
                validation_interval=1,
                reload_best_at_end=False,
                invalid_samples_log=None,
                progress_bar=False,
            )
            predictions = model.predict(frame, audio_root=root, progress_bar=False)
        else:
            model.fit_with_trainer(
                frame,
                frame,
                epochs=1,
                batch_size=1,
                audio_root=root,
                save_path=tmp_path / "models",
                logger=False,
                accelerator="cpu",
                enable_progress_bar=False,
                enable_model_summary=False,
                num_sanity_val_steps=0,
                invalid_samples_log=None,
            )
            predictions = model.predict_with_trainer(
                frame,
                audio_root=root,
                lightning_trainer_kwargs={
                    "logger": False,
                    "accelerator": "cpu",
                    "enable_progress_bar": False,
                    "enable_model_summary": False,
                },
            )
        assert predictions.shape == (2, 2) and np.isfinite(predictions).all().all()
        assert gradients and all(np.isfinite(gradients))
        assert any(
            not torch.equal(before[name], value)
            for name, value in model.network.state_dict().items()
        )
        assert handle.id in next(model.network.parameters())._backward_hooks
        assert not logger._watch_requested and not getattr(
            model, "_logger_operation_active", False
        )
        logger.log_metrics({"completed_audio_flow": kind})
    finally:
        run.finish()
    snapshot = offline_snapshot(directory)
    assert (
        sum(row.get("completed_audio_flow") == kind for row in snapshot["history"]) == 1
    )
    assert any(
        any(key.startswith("train") or key == "training" for key in row)
        for row in snapshot["history"]
    )
    assert any(any("val" in key for key in row) for row in snapshot["history"])
    assert (
        sum(
            any(
                isinstance(value, dict) and value.get("_type") == "table-file"
                for value in row.values()
            )
            for row in snapshot["history"]
        )
        >= 4
    )
    assert snapshot["config"]["batch_size"] in (1, 2)
    with pytest.raises(RuntimeError, match="finished"):
        logger.log_metrics({"must_not_appear": 1})
    assert not logging._active_models and not logging._active_loggers


@pytest.mark.parametrize("logger_kind", ["none", "file", "wandb"])
def test_lightning_training_weights_independent_of_logging(tmp_path, logger_kind):
    root, frame = wave_data(tmp_path)
    results = []
    run = (
        wandb.init(
            mode="offline", project="accountless", dir=str(tmp_path), reinit=True
        )
        if logger_kind == "wandb"
        else None
    )
    try:
        for with_logger in (False, True):
            random.seed(707)
            np.random.seed(707)
            torch.manual_seed(707)
            model = tiny_model(LightningSpectrogramModule)
            if with_logger and logger_kind == "file":
                model.model_logger = FileLogger(
                    tmp_path / "metrics.log", log_interval=1
                )
            if with_logger and logger_kind == "wandb":
                model.model_logger = WandBLogger(
                    run,
                    watch_freq=None,
                    gradcam=False,
                    n_preview_samples=1,
                    log_interval=1,
                )
            model.fit_with_trainer(
                frame,
                frame,
                epochs=1,
                batch_size=2,
                audio_root=root,
                save_path=tmp_path / str(with_logger),
                logger=False,
                accelerator="cpu",
                enable_progress_bar=False,
                enable_model_summary=False,
                num_sanity_val_steps=0,
                invalid_samples_log=None,
            )
            results.append(
                {
                    name: value.detach().clone()
                    for name, value in model.network.state_dict().items()
                }
            )
        for name in results[0]:
            torch.testing.assert_close(
                results[0][name], results[1][name], rtol=1e-7, atol=1e-8
            )
    finally:
        if run:
            run.finish()


@pytest.mark.parametrize(
    "variant", ["lazy", "two_lazy", "native_and_bridge", "distinct_runs"]
)
def test_lightning_native_metrics_have_no_duplicate_in_actual_history(
    tmp_path, variant
):
    from opensoundscape.ml.lightning import _OpenSoundscapeLightningLogger

    root, frame = wave_data(tmp_path)
    first = wandb.init(
        mode="offline", project="accountless", dir=str(tmp_path), reinit=True
    )
    second = (
        wandb.init(
            mode="offline",
            project="accountless",
            dir=str(tmp_path),
            reinit="create_new",
        )
        if variant == "distinct_runs"
        else None
    )
    model = tiny_model(LightningSpectrogramModule)
    model.model_logger = WandBLogger(
        second or first,
        watch_freq=None,
        gradcam=False,
        n_preview_samples=1,
        log_interval=1,
    )
    native = NativeWandbLogger(experiment=first if second else None)
    if second is None:
        assert native._experiment is None
    loggers = [native]
    if variant == "two_lazy":
        loggers.append(NativeWandbLogger())
    if variant == "native_and_bridge":
        loggers.insert(0, _OpenSoundscapeLightningLogger(model.model_logger))
    directories = [Path(first.dir).parent] + (
        [Path(second.dir).parent] if second else []
    )
    try:
        trainer = model.fit_with_trainer(
            frame,
            frame,
            epochs=1,
            batch_size=1,
            audio_root=root,
            save_path=tmp_path / "models",
            logger=loggers,
            accelerator="cpu",
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            invalid_samples_log=None,
        )
        assert native.experiment is first
        assert len(trainer.loggers) == (2 if second else 1)
    finally:
        if second:
            second.finish()
        first.finish()
    for directory in directories:
        rows = offline_snapshot(directory)["history"]
        training = [row for row in rows if "train_loss_step" in row]
        assert len(training) == 2
        assert (
            len(
                {
                    row.get("trainer/global_step", row.get("model_step"))
                    for row in training
                }
            )
            == 2
        )
