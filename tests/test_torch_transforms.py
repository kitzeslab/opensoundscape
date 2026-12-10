"""Tests of the torch preprocessing transforms that replaced torchaudio's

`TorchSpectrogram`, `MelScale` and `TorchAmplitudeToDB` in opensoundscape.preprocess.actions
reproduce `torchaudio.transforms.{Spectrogram, MelScale, AmplitudeToDB}`, which are compared
against when torchaudio is installed (it is no longer a dependency).
"""

import subprocess
import sys
import textwrap

import pytest

torch = pytest.importorskip("torch")

from opensoundscape.preprocess import actions


@pytest.fixture(scope="module")
def waveform():
    torch.manual_seed(0)
    return torch.randn(3, 16000)  # batch of 3 signals


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(n_fft=512, win_length=512, hop_length=128, center=False),
        dict(n_fft=400),  # torchaudio defaults: centered, reflect padded
        dict(n_fft=512, win_length=300, hop_length=100, power=1.0, center=False),
        dict(n_fft=256, power=None),
        dict(n_fft=256, normalized=True, pad=10, center=False),
        dict(n_fft=256, normalized="frame_length", center=False),
        dict(n_fft=256, window_fn=torch.hamming_window, center=False),
        dict(n_fft=256, window_fn=torch.kaiser_window, wkwargs=dict(periodic=True, beta=6.0), center=False),  # fmt: skip
        dict(n_fft=256, onesided=False, center=True, pad_mode="constant"),
    ],
)
def test_spectrogram_matches_torchaudio(waveform, kwargs):
    torchaudio = pytest.importorskip("torchaudio")
    ref = torchaudio.transforms.Spectrogram(**kwargs)(waveform)
    new = actions.TorchSpectrogram(**kwargs)(waveform)
    assert new.shape == ref.shape and new.dtype == ref.dtype
    torch.testing.assert_close(new, ref)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(n_mels=64, sample_rate=32000, n_stft=257),
        dict(n_mels=40, sample_rate=22050, n_stft=201, f_min=100.0, f_max=9000.0),
        dict(n_mels=32, sample_rate=16000, n_stft=129, norm="slaney", mel_scale="slaney"),
    ],
)  # fmt: skip
def test_melscale_matches_torchaudio(kwargs):
    torchaudio = pytest.importorskip("torchaudio")
    spec = torch.rand(2, 1, kwargs["n_stft"], 50)
    ref_t = torchaudio.transforms.MelScale(**kwargs)
    new_t = actions.MelScale(**kwargs)
    assert new_t.n_stft == kwargs["n_stft"]
    torch.testing.assert_close(new_t.fb, ref_t.fb, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(new_t(spec), ref_t(spec), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("top_db", [None, 80, 20])
@pytest.mark.parametrize("stype", ["power", "magnitude"])
@pytest.mark.parametrize("shape", [(40, 50), (1, 40, 50), (3, 1, 40, 50)])
def test_amplitude_to_db_matches_torchaudio(top_db, stype, shape):
    torchaudio = pytest.importorskip("torchaudio")
    x = torch.rand(*shape) * 100
    ref = torchaudio.transforms.AmplitudeToDB(stype=stype, top_db=top_db)(x)
    new = actions.TorchAmplitudeToDB(stype=stype, top_db=top_db)(x)
    torch.testing.assert_close(new, ref)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        actions.TorchAmplitudeToDB(top_db=-1)
    with pytest.raises(ValueError):
        actions.TorchSpectrogram(normalized="bad")
    with pytest.raises(ValueError):
        actions.MelScale(f_min=100, f_max=50)


def test_serialization_round_trip():
    transforms = [
        actions.TorchSpectrogram(n_fft=256, hop_length=64, center=False),
        actions.MelScale(
            n_mels=20, sample_rate=16000, n_stft=129, f_min=50, f_max=7000
        ),
        actions.TorchAmplitudeToDB(top_db=70),
    ]
    x = torch.rand(1, 8000)
    out = x
    for t in transforms:
        out = t(out)
    out2 = x
    for t in transforms:
        out2 = actions.deserialize_transform(actions.serialize_transform(t))(out2)
    torch.testing.assert_close(out, out2)


def test_legacy_torchaudio_class_paths_load_without_torchaudio():
    """JSON saved before torchaudio was removed refers to torchaudio.transforms classes"""
    legacy = [
        {
            "module": "torchaudio.transforms._transforms",
            "class": "Spectrogram",
            "params": dict(
                n_fft=256, win_length=256, hop_length=128, pad=0, power=2.0,
                normalized=False, center=False, pad_mode="reflect", onesided=True,
            ),
        },
        {
            "module": "opensoundscape.preprocess.actions",
            "class": "MelScale",
            "params": dict(
                n_mels=16, sample_rate=16000, f_min=0.0, f_max=8000.0, n_stft=129,
                norm=None, mel_scale="htk",
            ),
        },
        {
            "module": "torchaudio.transforms._transforms",
            "class": "AmplitudeToDB",
            "params": dict(stype="power", top_db=80.0, extra_unknown_param=1),
        },
    ]  # fmt: skip
    transforms = [actions.deserialize_transform(d) for d in legacy]
    assert isinstance(transforms[0], actions.TorchSpectrogram)
    assert isinstance(transforms[1], actions.MelScale)
    assert isinstance(transforms[2], actions.TorchAmplitudeToDB)
    out = torch.rand(1, 8000)
    for t in transforms:
        out = t(out)
    assert out.shape == (1, 16, 61)


def test_ml_workflow_without_torchaudio():
    """TorchSpectrogramPreprocessor, CNN prediction, and saving/loading need no torchaudio"""
    code = textwrap.dedent("""
        import sys, importlib.abc, tempfile, os

        class _Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] == "torchaudio":
                    raise ModuleNotFoundError("blocked for test", name=name)
        sys.meta_path.insert(0, _Blocker())

        from opensoundscape import CNN
        from opensoundscape.preprocess import preprocessors

        model = CNN("resnet18", classes=["a", "b"], sample_duration=1, sample_rate=16000,
                    preprocessor_cls=preprocessors.TorchSpectrogramPreprocessor,
                    arch_weights=None)
        scores = model.predict(
            [os.path.join("tests", "audio", "veryshort.wav")], batch_size=1, num_workers=0
        )
        assert scores.shape[1] == 2
        with tempfile.TemporaryDirectory() as d:
            model.save(os.path.join(d, "m.model"))
            CNN.load(os.path.join(d, "m.model"))
        assert "torchaudio" not in sys.modules
        print("ok")
        """)
    r = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True
    )
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr
