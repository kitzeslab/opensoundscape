import pandas as pd
import pytest

from opensoundscape.logging import WandBLogger, wandb_table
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
        ({"message": "loss plateaued", "action": "reduce_lr"}, {"step": 7}),
        ({"f1": 0.9}, {"step": 7}),
    ]
