import shutil
import json

import pandas as pd
import pytest
import torch

import opensoundscape
from opensoundscape.logging import FileLogger, WandBLogger
from opensoundscape import logging as os_logging
from opensoundscape.ml import lightning
from opensoundscape.utils import make_clip_df


@pytest.fixture()
def train_df():
    return pd.DataFrame(
        index=["tests/audio/silence_10s.mp3", "tests/audio/silence_10s.mp3"],
        data=[[0, 1], [1, 0]],
    )


@pytest.fixture()
def train_df_clips(train_df):
    clip_df = make_clip_df(train_df.index.values, clip_duration=1.0)
    clip_df["class0"] = [0] * 10 + [1] * 10
    return clip_df


@pytest.fixture()
def model(train_df_clips):
    model = lightning.LightningSpectrogramModule(
        architecture="resnet18",
        classes=train_df_clips.columns,
        sample_duration=1.0,
        sample_rate=22050,
        arch_weights=None,
    )
    return model


@pytest.fixture()
def model_save_dir(request, tmp_path):
    path = tmp_path / "lightning_ckpts"
    path.mkdir()

    def fin():
        # lightning logs to a folder in the current dir by default
        # might want to change this to log to save_dir instead?
        # ignore_errors: other pytest-xdist workers may be using this folder
        shutil.rmtree("lightning_logs", ignore_errors=True)

    request.addfinalizer(fin)

    return path


def test_lightning_spectrogram_module_init(model):
    assert model.hparams["architecture"] == "resnet18"
    assert model.hparams["classes"] == ["class0"]
    assert model.hparams["sample_duration"] == 1.0
    assert model.model_logger is None
    assert model.logger is None


def test_lightning_spectrogram_module_save_load(model, model_save_dir):
    p = f"{model_save_dir}/temp.ptl"
    model.preprocessor.sample_duration = 5
    model.save(p)
    m2 = lightning.LightningSpectrogramModule.load_from_checkpoint(
        p, weights_only=False
    )
    assert m2.preprocessor.sample_duration == 5


def test_lightning_save_detaches_logger_lifecycle_and_hooks(
    model, model_save_dir, tmp_path
):
    logger = FileLogger(tmp_path / "training.log")
    model.model_logger = logger
    forward_hook = model.network.register_forward_hook(
        lambda module, inputs, output: None
    )
    parameter = next(model.network.parameters())
    backward_hook = parameter.register_hook(lambda gradient: gradient)
    model._logger_operation_active = True

    checkpoint = model_save_dir / "detached.ckpt"
    model.save(checkpoint)
    restored = lightning.LightningSpectrogramModule.load_from_checkpoint(
        checkpoint, weights_only=False
    )

    assert model.model_logger is logger
    assert model._logger_operation_active is True
    assert forward_hook.id in model.network._forward_hooks
    assert backward_hook.id in parameter._backward_hooks
    assert restored.model_logger is None
    assert not hasattr(restored, "_logger_operation_active")
    assert not restored.network._forward_hooks
    assert not next(restored.network.parameters())._backward_hooks

    del model._logger_operation_active


def test_lighting_spectrogram_module_from_cnn(tmp_path):
    cnn = opensoundscape.ml.cnn.SpectrogramClassifier(
        architecture="resnet18",
        classes=["class0"],
        sample_duration=1.0,
        sample_rate=22050,
        arch_weights=None,
    )
    logger = FileLogger(tmp_path / "training.log")
    cnn.logger = logger
    model = lightning.LightningSpectrogramModule.from_model(cnn)
    assert model.preprocessor.sample_duration == 1.0
    assert model.preprocessor.to_dict() == cnn.preprocessor.to_dict()
    assert model.classes == cnn.classes
    assert model.model_logger is logger
    assert model.logger is None
    # compare state dict
    for k, v in model.network.state_dict().items():
        assert (v == cnn.network.state_dict()[k]).all()


def test_lightning_spectrogram_module_train(model, train_df_clips, model_save_dir):
    log_file = model_save_dir / "training.log"
    model.model_logger = FileLogger(log_file)
    model.fit_with_trainer(
        train_df=train_df_clips,
        validation_df=train_df_clips,
        epochs=1,
        batch_size=8,
        accelerator="cpu",
        save_path=model_save_dir,
    )
    log_text = log_file.read_text(encoding="utf-8")
    assert "Training configuration" in log_text
    records = [
        json.loads(line.split(" ", maxsplit=1)[1]) for line in log_text.splitlines()
    ]
    assert any("Configuration updated" == record.get("message") for record in records)
    assert any(
        any(key.startswith("train") or key.startswith("val") for key in record)
        for record in records
    )
    # remove saved checkpoints after test
    for f in model_save_dir.glob("*.*"):
        f.unlink()
    assert model.logger is not model.model_logger


def test_lightning_legacy_log_interval_maps_to_trainer(model, monkeypatch, tmp_path):
    class Trainer:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def fit(self, *args, **kwargs):
            pass

    monkeypatch.setattr(lightning.L, "Trainer", Trainer)
    model.model_logger = FileLogger(tmp_path / "training.log", log_interval=7)
    train_df = pd.DataFrame(
        index=["tests/audio/silence_10s.mp3"], data=[[1]], columns=["class0"]
    )

    with pytest.warns(
        DeprecationWarning,
        match=r"fit_with_trainer\(log_interval=\.\.\.\) is deprecated",
    ):
        trainer = model.fit_with_trainer(
            train_df=train_df,
            validation_df=train_df,
            epochs=1,
            batch_size=1,
            log_interval=2,
            save_path=".",
            invalid_samples_log=None,
        )

    assert trainer.kwargs["log_every_n_steps"] == 2
    assert len(trainer.kwargs["logger"]) == 1


def test_lightning_does_not_duplicate_metrics_for_same_wandb_run(
    model, train_df_clips, monkeypatch, tmp_path
):
    class Config:
        def update(self, values, **kwargs):
            pass

    class Run:
        config = Config()

        def log(self, values, **kwargs):
            pass

    class TrainerLogger:
        def __init__(self, experiment):
            self._experiment = experiment

    class Trainer:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def fit(self, *args, **kwargs):
            pass

    monkeypatch.setattr(lightning.L, "Trainer", Trainer)
    monkeypatch.setattr(os_logging, "wandb_table", lambda *args, **kwargs: "table")
    run = Run()
    trainer_logger = TrainerLogger(run)
    model.model_logger = WandBLogger(run, watch_freq=None, gradcam=False)

    trainer = model.fit_with_trainer(
        train_df=train_df_clips,
        validation_df=train_df_clips,
        epochs=1,
        batch_size=2,
        logger=trainer_logger,
        save_path=tmp_path,
        invalid_samples_log=None,
    )

    assert trainer.kwargs["logger"] == [trainer_logger]


def test_lightning_offline_metrics_tables_and_audio_root(model, tmp_path, monkeypatch):
    import wandb

    train_df = pd.DataFrame(
        index=["silence_10s.mp3", "silence_10s.mp3"],
        data=[[0], [1]],
        columns=["class0"],
    )
    run = wandb.init(mode="offline", reinit=True, dir=str(tmp_path))
    original_log = run.log
    original_table = os_logging.wandb_table
    calls = []
    table_roots = []

    def record(data, **kwargs):
        calls.append((data, kwargs))
        return original_log(data, **kwargs)

    def record_table(dataset, *args, **kwargs):
        table_roots.append(dataset.audio_root)
        return original_table(dataset, *args, **kwargs)

    run.log = record
    monkeypatch.setattr(os_logging, "wandb_table", record_table)
    model.model_logger = WandBLogger(
        run, watch_freq=None, gradcam=False, log_interval=1
    )
    try:
        trainer = model.fit_with_trainer(
            train_df=train_df,
            validation_df=train_df,
            epochs=1,
            batch_size=2,
            audio_root="tests/audio",
            accelerator="cpu",
            enable_progress_bar=False,
            save_path=tmp_path,
        )

        assert trainer.logger is not model.model_logger
        assert run.step == len(calls)
        assert run.step > 0
        assert all("step" not in kwargs for _, kwargs in calls)
        tables = [
            data[key]
            for data, _ in calls
            for key in (
                "training_samples",
                "training_samples_no_aug",
                "validation_samples",
            )
            if key in data
        ]
        assert len(tables) == 3
        assert all(isinstance(table, wandb.Table) for table in tables)
        assert all(table.columns[0] == "audio" for table in tables)
        assert all(len(table.data) == 8 for table in tables)
        assert table_roots == ["tests/audio"] * 3
        assert any(
            key.startswith("train") or key.startswith("val")
            for data, _ in calls
            for key in data
        )
    finally:
        run.finish()


def test_lightning_prediction_tables_receive_audio_root(model, monkeypatch, tmp_path):
    samples = pd.DataFrame(index=["silence_10s.mp3"], data=[[1]], columns=["class0"])
    table_roots = []

    class Run:
        def log(self, values, **kwargs):
            pass

    class Trainer:
        def __init__(self, **kwargs):
            pass

        def predict(self, module, dataloader):
            return [torch.ones((len(dataloader.dataset), len(module.classes)))]

    monkeypatch.setattr(lightning.L, "Trainer", Trainer)
    monkeypatch.setattr(
        os_logging,
        "wandb_table",
        lambda dataset, **kwargs: table_roots.append(dataset.audio_root) or "table",
    )
    model.model_logger = WandBLogger(
        Run(), watch_freq=None, gradcam=False, n_top_samples=1
    )

    predictions = model.predict_with_trainer(
        samples, batch_size=2, audio_root="tests/audio"
    )

    assert not predictions.empty
    assert table_roots == ["tests/audio", "tests/audio"]


def test_lightning_spectrogram_module_train_wandb(
    model, train_df_clips, model_save_dir
):
    # Use disabled mode so this test is hermetic in CI.
    try:
        import wandb

        session = wandb.init(mode="disabled", reinit=True)
    except Exception:
        pytest.skip("Could not init wandb session")

    model.model_logger = WandBLogger(session)
    model.fit_with_trainer(
        train_df=train_df_clips,
        validation_df=train_df_clips,
        epochs=1,
        batch_size=8,
        accelerator="cpu",
        save_path=model_save_dir,
    )
    session.finish()

    # clean up wandb files
    shutil.rmtree("wandb", ignore_errors=True)


def test_lightning_spectrogram_module_predict(model, train_df_clips):
    preds = model.predict_with_trainer(
        samples=train_df_clips,
        num_workers=0,  # worker processes are tested in test_cnn (slow to spawn)
        batch_size=8,
        lightning_trainer_kwargs=dict(accelerator="cpu"),
    )
    assert preds.shape == (20, 1)
