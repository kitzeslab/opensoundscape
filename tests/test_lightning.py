import shutil

import pandas as pd
import pytest

import opensoundscape
from opensoundscape.logging import FileLogger, WandBLogger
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
    assert "Training configuration" in log_file.read_text(encoding="utf-8")
    # remove saved checkpoints after test
    for f in model_save_dir.glob("*.*"):
        f.unlink()
    assert model.logger is not model.model_logger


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
