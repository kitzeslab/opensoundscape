import json
from types import SimpleNamespace

import pandas as pd
import pytest

from opensoundscape.logging import FileLogger, WandBLogger, wandb_table
from opensoundscape.ml.datasets import AudioFileDataset
from opensoundscape.preprocess.preprocessors import SpectrogramPreprocessor


@pytest.fixture()
def dataset_df():
    paths = ["tests/audio/silence_10s.mp3", "tests/audio/silence_10s.mp3"]
    labels = [[1, 0], [0, 1]]
    return pd.DataFrame(index=paths, data=labels, columns=[0, 1])


@pytest.fixture()
def pre():
    return SpectrogramPreprocessor(sample_duration=2.0, sample_rate=22050)


def test_wandb_table_files(dataset_df, pre):
    """smoke test: does it make a wandb table?"""
    dataset = AudioFileDataset(dataset_df, pre)
    wandb_table(dataset, n=2, raise_exceptions=True)


def test_wandb_table_clips(dataset_df, pre):
    """smoke test: does it make a wandb table?"""
    dataset = AudioFileDataset(dataset_df, pre)
    wandb_table(dataset, n=2, raise_exceptions=True)


def test_wandb_table_no_labels(dataset_df, pre):
    """smoke test: does it make a wandb table?"""
    dataset = AudioFileDataset(dataset_df, pre)
    wandb_table(dataset, n=2, raise_exceptions=True, drop_labels=False)


def test_wandb_logger_separates_messages_and_metrics():
    class Run:
        def __init__(self):
            self.records = []

        def log(self, values, **kwargs):
            self.records.append((values, kwargs))

    run = Run()
    logger = WandBLogger(run)

    logger.log("loss plateaued", step=7, action="reduce_lr")
    logger.log_metrics({"f1": 0.9}, step=7)

    assert run.records == [
        (
            {
                "message": "loss plateaued",
                "action": "reduce_lr",
                "model_step": 7,
            },
            {},
        ),
        ({"f1": 0.9, "model_step": 7}, {}),
    ]


def test_wandb_logger_updates_config_with_managed_values():
    class Config:
        def __init__(self):
            self.updates = []

        def update(self, values, *, allow_val_change):
            self.updates.append((values, allow_val_change))

    class Run:
        def __init__(self):
            self.config = Config()

        def log(self, values, **kwargs):
            pass

    run = Run()
    logger = WandBLogger(run)
    logger.update_config({"batch_size": 4})

    assert run.config.updates == [({"batch_size": 4}, True)]


def test_wandb_logger_normalizes_nested_integer_keys():
    class Run:
        def __init__(self):
            self.records = []

        def log(self, values, **kwargs):
            self.records.append((values, kwargs))

    run = Run()
    WandBLogger(run).log_metrics({"training": {0: {"auroc": 0.9}}}, step=3)

    assert run.records == [({"training": {"0": {"auroc": 0.9}}, "model_step": 3}, {})]


def test_wandb_logger_rejects_external_commit_control():
    class Run:
        def log(self, values, **kwargs):
            pytest.fail("commit override must not reach the W&B run")

    with pytest.raises(ValueError, match="owns history-step commits"):
        WandBLogger(Run()).log_metrics({"loss": 0.5}, commit=False)


def test_wandb_watch_is_optional():
    class Run:
        def log(self, values, **kwargs):
            pass

    logger = WandBLogger(Run())
    logger.setup(model=object(), stage="train")
    assert not logger._watch_requested


def test_file_logger_persists_config_updates(tmp_path):
    log_file = tmp_path / "training.jsonl"
    FileLogger(log_file).update_config({"epochs": 3})

    timestamp, record = log_file.read_text(encoding="utf-8").strip().split(" ", 1)
    assert timestamp
    assert json.loads(record) == {
        "message": "Configuration updated",
        "config": {"epochs": 3},
    }


def test_wandb_table_does_not_swallow_keyboard_interrupt(monkeypatch):
    class Dataset:
        def __len__(self):
            return 1

        def __getitem__(self, index):
            return SimpleNamespace(
                source="sample.wav",
                start_time=0,
                duration=1,
                data=None,
                categorical_labels=[],
                labels={},
            )

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("opensoundscape.logging.Audio.from_file", interrupt)
    with pytest.raises(KeyboardInterrupt):
        wandb_table(Dataset(), raise_exceptions=False)


def test_wandb_offline_logs_metrics_and_tables_with_monotonic_sdk_steps(
    tmp_path, dataset_df, pre
):
    import wandb

    run = wandb.init(mode="offline", reinit=True, dir=str(tmp_path))
    try:
        original_log = run.log
        calls = []

        def record(data, **kwargs):
            calls.append((data, kwargs))
            return original_log(data, **kwargs)

        run.log = record
        logger = WandBLogger(run, watch_freq=None, gradcam=False)
        logger.update_config({"batch_size": 2})
        logger.log_metrics({"loss": 0.25}, step=9)
        logger.log_samples("training_samples", AudioFileDataset(dataset_df, pre))
        logger.log_metrics({"accuracy": 0.75}, step=2)
        logger.log_metrics({"training": {0: {"auroc": 0.8}}}, step=1)

        assert len(calls) == 4
        assert all("step" not in kwargs for _, kwargs in calls)
        assert calls[0][0] == {"loss": 0.25, "model_step": 9}
        assert calls[2][0] == {"accuracy": 0.75, "model_step": 2}
        assert calls[3][0] == {
            "training": {"0": {"auroc": 0.8}},
            "model_step": 1,
        }
        assert run.config["batch_size"] == 2
        table = calls[1][0]["training_samples"]
        assert isinstance(table, wandb.Table)
        assert len(table.data) == 8
        assert table.columns == [
            "audio",
            "tensor",
            "labels",
            "path",
            "clip start time",
            "clip duration",
        ]
        assert run.step == 4
    finally:
        run.finish()


def test_wandb_offline_prediction_table_stringifies_integer_class_columns(
    tmp_path, pre
):
    import wandb

    dataset_df = pd.DataFrame(
        index=["tests/audio/silence_10s.mp3"], data=[[1, 0]], columns=[0, 1]
    )
    dataset = AudioFileDataset(dataset_df, pre)
    run = wandb.init(mode="offline", reinit=True, dir=str(tmp_path))
    try:
        table = wandb_table(
            dataset,
            classes_to_extract=[0],
            n=1,
            raise_exceptions=True,
        )
        assert table.columns[-1] == "0"
        run.log({"predictions": table})
    finally:
        run.finish()
