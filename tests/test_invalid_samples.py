"""test handling of audio samples that fail to preprocess

across the dataset, dataloader, and all of the CNN methods that use them
"""

import numpy as np
import pandas as pd
import pytest
import torch

from opensoundscape.ml import cnn
from opensoundscape.ml.dataloaders import SafeAudioDataloader, filter_to_valid
from opensoundscape.ml.datasets import AudioFileDataset
from opensoundscape.ml.lightning import LightningSpectrogramModule
from opensoundscape.ml.utils import _infinite_dataloader
from opensoundscape.ml.shallow_classifier import fit_classifier_on_embeddings
from opensoundscape.preprocess.preprocessors import (
    AudioPreprocessor,
    SpectrogramPreprocessor,
)
from opensoundscape.preprocess.utils import PreprocessingError

GOOD = "tests/audio/1min.wav"


@pytest.fixture()
def make_df(tmp_path):
    """create clip df from string with "g" for each good clip and "x" for each bad clip

    bad clips are from a file that exists but is not audio. Every clip has a distinct
    start time, so that we can check that outputs match the correct clip.
    """
    bad = tmp_path / "bad.wav"
    bad.write_text("this is not audio")

    def _make_df(pattern):
        index = pd.MultiIndex.from_tuples(
            [
                (GOOD if c == "g" else str(bad), i * 0.5, i * 0.5 + 0.5)
                for i, c in enumerate(pattern)
            ],
            names=["file", "start_time", "end_time"],
        )
        labels = [[i % 2, (i + 1) % 2] for i in range(len(pattern))]
        return pd.DataFrame(labels, index=index, columns=["a", "b"])

    return _make_df


@pytest.fixture()
def pre():
    return SpectrogramPreprocessor(
        sample_duration=0.5, sample_rate=22050, height=64, width=64
    )


def make_model(cls=cnn.SpectrogramClassifier):
    torch.manual_seed(0)
    model = cls(
        architecture="resnet18",
        classes=["a", "b"],
        sample_duration=0.5,
        sample_rate=22050,
        arch_weights=None,
        height=64,
        width=64,
    )
    if cls is cnn.SpectrogramClassifier:
        model.device = "cpu"
    return model


@pytest.fixture()
def model():
    return make_model()


def is_bad(pattern):
    return np.array([c == "x" for c in pattern])


# bad samples at: start, middle, batch boundaries, entire batches, end; and no bad samples
PATTERNS = ["gggg", "xxggg", "gxg", "ggxxggggggg", "gxxxxxg", "ggxx", "ggggx", "xgxgx"]


### Dataset ###


def test_dataset_raises_by_default(make_df, pre):
    with pytest.raises(PreprocessingError):
        AudioFileDataset(make_df("gx"), pre)[1]


def test_dataset_returns_invalid_sample(make_df, pre):
    df = make_df("gx")
    sample = AudioFileDataset(df, pre, raise_errors=False)[1]
    assert sample.data is None
    assert sample.key == df.index[1]
    assert sample.start_time == 0.5
    # describes the underlying error rather than a generic PreprocessingError
    assert isinstance(sample.preprocessing_exception, str)
    assert not "PreprocessingError" in sample.preprocessing_exception
    with pytest.raises(IndexError):  # doesn't hide errors other than preprocessing
        AudioFileDataset(df, pre, raise_errors=False)[2]


def test_dataset_dataset_deprecated(make_df, pre):
    dataset = AudioFileDataset(make_df("g"), pre)
    with pytest.warns(DeprecationWarning):
        assert dataset.dataset is dataset


### Dataloader ###


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_dataloader_drops_invalid_and_fills_batches(make_df, pre, pattern, batch_size):
    df = make_df(pattern)
    dl = SafeAudioDataloader(df, pre, batch_size=batch_size)
    batches = list(dl)
    samples = [s for b in batches for s in b]
    # all good samples in original order
    assert [s.key for s in samples] == list(df.index[~is_bad(pattern)])
    assert all(isinstance(s.data, torch.Tensor) for s in samples)
    # all batches full except last
    assert all(len(b) == batch_size for b in batches[:-1])
    assert 0 < len(batches[-1]) <= batch_size


@pytest.mark.parametrize("pattern", PATTERNS + ["xxx"])
def test_dataloader_opt_in_to_invalid(make_df, pre, pattern):
    df = make_df(pattern)
    dl = SafeAudioDataloader(df, pre, batch_size=2)
    dl_keep = SafeAudioDataloader(df, pre, batch_size=2, keep_invalid_samples=True)
    for batches in (list(dl._iter_with_invalid()), list(dl_keep)):
        assert len(batches) == len(dl)
        samples = [s for b in batches for s in b]
        assert [s.key for s in samples] == list(df.index)
        assert [s.data is None for s in samples] == list(is_bad(pattern))
        valid, mask = filter_to_valid(samples)
        assert (~np.array(mask) == is_bad(pattern)).all()
        assert len(valid) == sum(mask)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(batch_size=2),
        dict(batch_size=3, drop_last=True),
        dict(batch_size=2, collate_fn=None),
        dict(batch_sampler=[[0, 1], [2]]),
        pytest.param(dict(batch_size=2, num_workers=2), marks=pytest.mark.multiprocess),
    ],
)
def test_dataloader_all_invalid(make_df, pre, kwargs):
    """yields no batches (rather than an empty batch), and reports all samples"""
    df = make_df("xxx")
    dl = SafeAudioDataloader(df, pre, **kwargs)
    assert list(dl) == []
    with pytest.warns(UserWarning, match="3 sample"):
        assert set(dl.report().index) == set(df.index)


def test_dataloader_drop_last(make_df, pre):
    dl = SafeAudioDataloader(make_df("ggxgggx"), pre, batch_size=3, drop_last=True)
    assert [len(b) for b in dl] == [3]


def test_dataloader_batch_sampler(make_df, pre):
    """custom batches lose invalid samples but are not merged"""
    dl = SafeAudioDataloader(make_df("gxgxg"), pre, batch_sampler=[[0, 1], [3], [2, 4]])
    assert [len(b) for b in dl] == [1, 2]


def test_dataloader_custom_collate_fn(make_df, pre):
    """user's collate_fn never receives invalid samples; None gives tensors"""
    dl = SafeAudioDataloader(make_df("gxxgg"), pre, batch_size=2, collate_fn=len)
    assert list(dl) == [2, 1]
    dl = SafeAudioDataloader(make_df("gxxgg"), pre, batch_size=2, collate_fn=None)
    assert [tuple(x.shape) for x, _ in dl] == [(2, 1, 64, 64), (1, 1, 64, 64)]


def test_dataloader_recreated_by_lightning_keeps_collate_fn(make_df, pre):
    """Lightning re-creates dataloaders from their attributes (e.g. to replace the sampler)"""
    from lightning.pytorch.utilities.data import _update_dataloader

    dl = SafeAudioDataloader(make_df("gxg"), pre, batch_size=2, collate_fn=len)
    new = _update_dataloader(dl, torch.utils.data.SequentialSampler(dl.dataset))
    assert new.dataset is dl.dataset and list(new) == [2]


def test_dataloader_report(make_df, pre, tmp_path):
    df = make_df("gxg")
    dl = SafeAudioDataloader(df, pre)
    assert len(dl.report()) == 0  # nothing loaded yet
    list(dl)
    list(dl)  # repeated iteration shouldn't duplicate the reported samples
    log = tmp_path / "log.csv"
    with pytest.warns(UserWarning, match="failed to preprocess"):
        report = dl.report(log=log)
    assert list(report.index) == [df.index[1]]
    assert report.index.names == df.index.names
    assert len(report["error"].iloc[0]) > 0
    assert len(pd.read_csv(log)) == 1


def test_dataloader_raise_errors(make_df, pre):
    with pytest.raises(PreprocessingError):
        list(SafeAudioDataloader(make_df("gx"), pre, raise_errors=True))
    with pytest.warns(DeprecationWarning):
        dl = SafeAudioDataloader(make_df("gx"), pre, invalid_sample_behavior="raise")
    with pytest.raises(PreprocessingError):
        list(dl)


@pytest.mark.multiprocess
def test_dataloader_workers(make_df, pre):
    """same behavior when preprocessing in worker processes"""
    df = make_df("xgxxg")
    dl = SafeAudioDataloader(df, pre, batch_size=2, num_workers=2)
    assert [[s.key for s in b] for b in dl] == [[df.index[1], df.index[4]]]
    report = dl.report()
    assert set(report.index) == set(df.index[is_bad("xgxxg")])
    assert not report["error"].str.contains("PreprocessingError").any()


def test_infinite_dataloader_all_invalid(make_df, pre):
    """should raise an error rather than looping forever"""
    dl = SafeAudioDataloader(make_df("xx"), pre)
    with pytest.raises(RuntimeError):
        next(_infinite_dataloader(dl))


### CNN ###


@pytest.mark.parametrize("pattern", PATTERNS)
def test_predict_and_embed(make_df, model, pattern):
    """outputs have nan rows for invalid samples, others identical to good samples alone"""
    df = make_df(pattern)
    bad = is_bad(pattern)
    for fn in (model.predict, model.embed):
        out = fn(df, batch_size=2)
        assert out.index.equals(df.index)
        assert out[bad].isna().all(axis=None)
        expected = fn(df[~bad], batch_size=2)
        np.testing.assert_allclose(out[~bad].values, expected.values, atol=1e-5)


def test_predict_returns_invalid_samples(make_df, model):
    df = make_df("xgx")
    _, invalid = model.predict(df, return_invalid_samples=True)
    assert list(invalid.index) == list(df.index[[0, 2]])


def test_predict_all_invalid(make_df, model):
    df = make_df("xxx")
    scores, invalid = model.predict(df, batch_size=2, return_invalid_samples=True)
    assert scores.index.equals(df.index)
    assert list(scores.columns) == ["a", "b"]
    assert scores.isna().all(axis=None)
    assert list(invalid.index) == list(df.index)
    # the size of the embedding is not known, so there is a row per sample but no columns
    emb = model.embed(df)
    assert emb.index.equals(df.index)
    assert emb.shape == (3, 0)


def test_predict_audio_samples_with_integer_outputs(make_df, model):
    """models with Audio samples (like many in the model zoo), and outputs that can't be nan"""
    model.preprocessor = AudioPreprocessor(sample_duration=0.5, sample_rate=22050)
    model.batch_forward = lambda samples, targets, avgpool: {
        -1: np.array([[round(s.start_time * 2)] * 2 for s in samples])
    }
    scores = model.predict(make_df("xgxgg"), batch_size=2)
    np.testing.assert_array_equal(scores["a"], [np.nan, 1, np.nan, 3, 4])


def test_train(make_df, model, tmp_path):
    log = tmp_path / "invalid.csv"
    df = make_df("xgxggggx")
    model.train(
        df,
        validation_df=df,  # should evaluate on the valid samples
        steps=3,
        batch_size=2,
        save_path=tmp_path,
        invalid_samples_log=log,
    )
    assert np.isfinite(model.loss_hist).all()
    assert len(pd.read_csv(log)) == 3
    val_metrics = list(model.valid_metrics.values())[0]
    assert np.isfinite(val_metrics[model.score_metric])


def test_train_all_invalid(make_df, model, tmp_path):
    with pytest.raises(RuntimeError, match="failed to preprocess"):
        model.train(make_df("xx"), steps=1, save_path=tmp_path)
    with pytest.raises(ValueError, match="All validation samples failed"):
        model.train(
            make_df("gg"),
            validation_df=make_df("xx"),
            steps=1,
            batch_size=2,
            save_path=tmp_path,
        )


def test_run_evaluation_ignores_invalid(make_df, model):
    df = make_df("gxggx")
    expected = model.run_evaluation(df[~is_bad("gxggx")])
    assert model.run_evaluation(df)["a"] == expected["a"]
    with pytest.raises(ValueError):
        model.run_evaluation(make_df("xx"))


def test_generate_samples_cams_and_profile(make_df, model):
    df = make_df("gxg")
    good = list(df.index[[0, 2]])
    samples, invalid = model.generate_samples(df, return_invalid_samples=True)
    assert [s.key for s in samples] == good
    assert len(invalid) == 1
    assert [s.key for s in model.generate_cams(df, batch_size=2)] == good
    model.profile(df)


def test_generate_samples_cams_and_profile_all_invalid(make_df, model):
    df = make_df("xx")
    samples, invalid = model.generate_samples(df, return_invalid_samples=True)
    assert samples == []
    assert list(invalid.index) == list(df.index)
    assert model.generate_cams(df) == []
    with pytest.raises(PreprocessingError):  # nothing to profile
        model.profile(df)


def test_fit_classifier_on_embeddings(make_df, model):
    """should not use nan embeddings, which would make all weights nan"""
    df = make_df("gxggx")
    x, y, x_val, _, _ = fit_classifier_on_embeddings(
        model, model.classifier, df, df, steps=2
    )
    assert len(x) == len(y) == len(x_val) == 3
    assert all(p.isfinite().all() for p in model.classifier.parameters())


@pytest.mark.parametrize("n_augmentation_variants", [0, 2])
def test_fit_classifier_on_embeddings_all_invalid(
    make_df, model, n_augmentation_variants
):
    good, bad = make_df("gg"), make_df("xx")
    for train_df, val_df, name in [(bad, good, "training"), (good, bad, "validation")]:
        with pytest.raises(ValueError, match=f"All {name} samples failed"):
            fit_classifier_on_embeddings(
                model,
                model.classifier,
                train_df,
                val_df,
                steps=1,
                n_augmentation_variants=n_augmentation_variants,
            )


def test_embed_to_hoplite_db_all_invalid(make_df, model, tmp_path):
    pytest.importorskip("perch_hoplite")
    df = make_df("xx")
    db, info = model.embed_to_hoplite_db(
        df, db=tmp_path / "db", deployment="d", batch_size=2, embedding_dim=512
    )
    assert db.count_embeddings() == 0
    assert len(info["window_id"]) == 0
    assert list(info["preprocessing_failures"].index) == list(df.index)
    # add an embedding, so that there is something to search
    model.embed_to_hoplite_db(make_df("g"), db=db, deployment="d", embedding_dim=512)
    with pytest.raises(ValueError, match="All query samples failed"):
        model.similarity_search_hoplite_db(df, db, num_results=1)


def test_embed_to_hoplite_db(make_df, model, tmp_path):
    pytest.importorskip("perch_hoplite")
    df = make_df("xgxgg")
    db, info = model.embed_to_hoplite_db(
        df, db=tmp_path / "db", deployment="d", batch_size=2, embedding_dim=512
    )
    assert db.count_embeddings() == 3
    assert len(info["window_id"]) == 3
    assert list(info["preprocessing_failures"].index) == list(df.index[is_bad("xgxgg")])
    # a query that failed to preprocess should not have any results
    results = model.similarity_search_hoplite_db(df.iloc[:2], db, num_results=1)
    assert list(results["query_start_time"]) == [0.5]


### Lightning ###

TRAINER_KWARGS = dict(accelerator="cpu", logger=False, enable_progress_bar=False)


# "ggxxgg" with batch_size 2 has an entire batch of invalid samples
@pytest.mark.parametrize("pattern", ["xgxgg", "ggxxgg", "xxx"])
def test_lightning_predict(make_df, pattern):
    model = make_model(LightningSpectrogramModule)
    df = make_df(pattern)
    scores, invalid = model.predict_with_trainer(
        df,
        batch_size=2,
        return_invalid_samples=True,
        lightning_trainer_kwargs=TRAINER_KWARGS,
    )
    assert scores.index.equals(df.index)
    np.testing.assert_array_equal(scores.isna().all(axis=1), is_bad(pattern))
    assert not scores[~is_bad(pattern)].isna().any(axis=None)
    assert len(invalid) == is_bad(pattern).sum()


def test_lightning_fit(make_df, tmp_path):
    """should complete and should run validation, which Lightning skips if there are fewer
    batches than len(dataloader)"""
    model = make_model(LightningSpectrogramModule)
    df = make_df("ggxxgggx")
    trainer = model.fit_with_trainer(
        df,
        df,
        epochs=1,
        batch_size=2,
        save_path=tmp_path,
        invalid_samples_log=tmp_path / "invalid.csv",
        **TRAINER_KWARGS,
    )
    assert np.isfinite(float(trainer.callback_metrics["val0_loss"]))
    assert len(pd.read_csv(tmp_path / "invalid.csv")) == 3


@pytest.mark.parametrize(
    "train,val,name",
    [("xxx", "gggg", "training"), ("gggg", "xxx", "validation")],
)
def test_lightning_fit_all_invalid(make_df, tmp_path, train, val, name):
    """should raise an informative error rather than 'succeeding' without training"""
    model = make_model(LightningSpectrogramModule)
    with pytest.raises(RuntimeError, match=f"All {name} samples failed"):
        model.fit_with_trainer(
            make_df(train),
            make_df(val),
            epochs=1,
            batch_size=2,
            save_path=tmp_path,
            **TRAINER_KWARGS,
        )


def test_lightning_predict_overlapping_clips():
    """Lightning re-creates the dataloader, and should use the same clips"""
    model = make_model(LightningSpectrogramModule)
    scores = model.predict_with_trainer(
        ["tests/audio/silence_10s.mp3"],
        clip_overlap=0.25,
        batch_size=16,
        lightning_trainer_kwargs=TRAINER_KWARGS,
    )
    starts = scores.reset_index()["start_time"].values
    np.testing.assert_allclose(np.diff(starts), 0.25)
