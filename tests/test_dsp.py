"""Tests of the numpy/scipy/soxr/soundfile routines in opensoundscape._dsp

These replaced torch, torchaudio and librosa. Where those packages are installed, the results
are compared against them (the comparisons are skipped otherwise); the remaining tests check
properties that do not need them.
"""

import numpy as np
import pytest
import scipy.signal
import soundfile

from opensoundscape import Audio, MelSpectrogram, Spectrogram
from opensoundscape import _dsp

AUDIO_DIR = "tests/audio"


@pytest.fixture(scope="module")
def samples():
    rng = np.random.default_rng(0)
    return rng.standard_normal(32000 * 3).astype(np.float32)


@pytest.fixture()
def audio(samples):
    return Audio(samples, 32000)


# ------------------------------------------------------------------ STFT
@pytest.mark.parametrize(
    "win,hop,nfft",
    [
        (512, 256, None),
        (1000, 333, None),
        (256, 128, 1024),
        (257, 100, 600),
        (64, 64, None),
    ],
)
def test_power_spectrogram_matches_torchaudio(samples, win, hop, nfft):
    torch = pytest.importorskip("torch")
    torchaudio = pytest.importorskip("torchaudio")
    ref = torchaudio.transforms.Spectrogram(
        n_fft=nfft or win, win_length=win, hop_length=hop, power=2, center=False
    )(torch.tensor(samples)).numpy()
    new = _dsp.power_spectrogram(samples, win, hop, fft_size=nfft)
    assert new.shape == ref.shape and new.dtype == np.float32
    np.testing.assert_allclose(new, ref, rtol=1e-4, atol=1e-5 * ref.max())


@pytest.mark.parametrize(
    "scipy_name,torch_name",
    [
        ("hamming", "hamming_window"),
        ("blackman", "blackman_window"),
        ("bartlett", "bartlett_window"),
    ],
)
def test_window_matches_torch_periodic_windows(scipy_name, torch_name):
    torch = pytest.importorskip("torch")
    ref = getattr(torch, torch_name)(300).numpy()
    np.testing.assert_allclose(_dsp.get_window(300, scipy_name), ref, atol=1e-6)
    np.testing.assert_allclose(
        _dsp.get_window(300, getattr(torch, torch_name)), ref, atol=1e-6
    )


def test_window_options():
    w = np.arange(8.0)
    np.testing.assert_array_equal(_dsp.get_window(8, w), w)
    np.testing.assert_array_equal(_dsp.get_window(8, np.ones), np.ones(8))
    np.testing.assert_allclose(
        _dsp.get_window(8, None), scipy.signal.get_window("hann", 8)
    )
    with pytest.raises(ValueError, match="shape"):
        _dsp.get_window(9, w)


def test_power_spectrogram_chunking_does_not_change_result(samples, monkeypatch):
    full = _dsp.power_spectrogram(samples, 512, 200)
    monkeypatch.setattr(_dsp, "_STFT_CHUNK_ELEMENTS", 512 * 7)  # 7 frames per chunk
    chunked = _dsp.power_spectrogram(samples, 512, 200)
    # not bit-identical: float32 FFT rounding depends on how frames are batched
    np.testing.assert_allclose(full, chunked, rtol=1e-4, atol=1e-4)
    # with a transform applied per chunk
    fb = _dsp.mel_filterbank(257, 0, 16000, 20, 32000)
    mel_chunked = _dsp.power_spectrogram(
        samples, 512, 200, transform=lambda p: fb.T @ p
    )
    np.testing.assert_allclose(mel_chunked, fb.T @ full, rtol=1e-4, atol=1e-3)


def test_power_spectrogram_dtypes_and_errors(samples):
    assert (
        _dsp.power_spectrogram(samples.astype(np.float64), 256, 128).dtype == np.float64
    )
    assert (
        _dsp.power_spectrogram((samples * 1000).astype(np.int16), 256, 128).dtype
        == np.float32
    )
    with pytest.raises(ValueError, match="shorter than one window"):
        _dsp.power_spectrogram(samples[:100], 256, 128)
    with pytest.raises(ValueError, match="fft_size"):
        _dsp.power_spectrogram(samples, 256, 128, fft_size=128)


# ------------------------------------------------------------------ mel
@pytest.mark.parametrize("mel_scale", ["htk", "slaney"])
@pytest.mark.parametrize("norm", [None, "slaney"])
def test_mel_filterbank_matches_torchaudio(mel_scale, norm):
    torchaudio = pytest.importorskip("torchaudio")
    ref = torchaudio.functional.melscale_fbanks(
        n_freqs=257, f_min=50.0, f_max=12000.0, n_mels=40, sample_rate=32000,
        norm=norm, mel_scale=mel_scale,
    ).numpy()  # fmt: skip
    new = _dsp.mel_filterbank(257, 50.0, 12000.0, 40, 32000, mel_scale, norm)
    np.testing.assert_allclose(new, ref, atol=1e-5)


@pytest.mark.parametrize("mel_scale", ["htk", "slaney"])
def test_mel_frequencies_match_librosa(mel_scale):
    librosa = pytest.importorskip("librosa")
    ref = librosa.filters.mel_frequencies(
        n_mels=64, fmin=0, fmax=16000, htk=mel_scale == "htk"
    )
    np.testing.assert_allclose(
        _dsp.mel_frequencies(64, 0, 16000, mel_scale), ref, rtol=1e-12
    )


def test_mel_invalid_arguments():
    with pytest.raises(ValueError, match="mel_scale"):
        _dsp.mel_filterbank(257, 0, 16000, 40, 32000, mel_scale="bad")
    with pytest.raises(ValueError, match="norm"):
        _dsp.mel_filterbank(257, 0, 16000, 40, 32000, norm="bad")


def test_melspectrogram_matches_torchaudio_pipeline(audio):
    torch = pytest.importorskip("torch")
    torchaudio = pytest.importorskip("torchaudio")
    mel = MelSpectrogram.from_audio(audio, window_samples=512, n_mels=48, f_min=100, mel_scale="slaney", norm="slaney")  # fmt: skip
    lin = Spectrogram.from_audio(audio, window_samples=512)
    fb = torchaudio.transforms.MelScale(
        n_mels=48, sample_rate=32000, f_min=100, f_max=16000, n_stft=257,
        mel_scale="slaney", norm="slaney",
    )  # fmt: skip
    ref = fb(torch.tensor(lin.power_spectrogram)).numpy()
    assert mel.power_spectrogram.dtype == np.float32
    np.testing.assert_allclose(
        mel.power_spectrogram, ref, rtol=1e-4, atol=1e-6 * ref.max()
    )
    assert len(mel.frequencies) == 48 and mel.shape[0] == 48


# ------------------------------------------------------------------ PCEN
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        dict(gain=0.8, bias=3, power=0.3, time_constant=0.2, eps=1e-4),
        dict(b=0.05),
        dict(power=0),
    ],
)
def test_pcen_matches_librosa(audio, kwargs):
    librosa = pytest.importorskip("librosa")
    S = Spectrogram.from_audio(audio, window_samples=512).power_spectrogram
    ref = librosa.pcen(S=S, sr=32000, hop_length=256, **kwargs)
    np.testing.assert_allclose(
        _dsp.pcen(S, 32000, 256, **kwargs), ref, rtol=1e-6, atol=1e-9
    )


def test_pcen_falls_back_to_librosa_for_other_arguments(audio):
    librosa = pytest.importorskip("librosa")
    spec = Spectrogram.from_audio(audio, window_samples=512)
    out = spec.pcen(max_size=3)
    ref = librosa.pcen(S=spec.power_spectrogram, sr=32000, hop_length=256, max_size=3)
    np.testing.assert_allclose(out, ref)


def test_pcen_validates_arguments(audio):
    S = Spectrogram.from_audio(audio).power_spectrogram
    with pytest.raises(ValueError):
        _dsp.pcen(S, 32000, 256, gain=-1)
    with pytest.raises(ValueError):
        _dsp.pcen(S, 32000, 256, time_constant=0)


# ------------------------------------------------------------------ resize
@pytest.mark.parametrize("size", [(224, 224), (128, 700), (300, 90), (257, 624)])
def test_resize_bilinear_matches_torch(size):
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    img = np.random.default_rng(1).random((3, 257, 624)).astype(np.float32)
    ref = F.interpolate(torch.tensor(img)[None], size=size, mode="bilinear", align_corners=False)[0].numpy()  # fmt: skip
    new = _dsp.resize_bilinear(img, *size)
    assert new.dtype == np.float32
    np.testing.assert_allclose(new, ref, atol=1e-4)


def test_to_image_return_types(audio):
    spec = Spectrogram.from_audio(audio)
    assert spec.to_image(shape=(40, 50), return_type="np").shape == (1, 40, 50)
    assert spec.to_image(shape=(40, 50), channels=3, return_type="np").shape == (
        3,
        40,
        50,
    )
    assert spec.to_image(shape=(40, 50), channels=3, colormap="viridis").size == (
        50,
        40,
    )
    img = spec.to_image(shape=(40, 50), return_type="np")
    assert img.dtype == np.float32 and img.min() >= 0 and img.max() <= 1
    torch = pytest.importorskip("torch")
    t = spec.to_image(shape=(40, 50), return_type="torch")
    assert isinstance(t, torch.Tensor) and t.shape == (1, 40, 50)
    np.testing.assert_array_equal(t.numpy(), img)


# ------------------------------------------------------------------ resampling and loading
@pytest.mark.parametrize("target", [8000, 16000, 22050, 44100, 48000])
@pytest.mark.parametrize("res_type", ["soxr_hq", "soxr_vhq", "soxr_lq"])
def test_resample_matches_librosa(samples, target, res_type):
    librosa = pytest.importorskip("librosa")
    ref = librosa.resample(samples, orig_sr=32000, target_sr=target, res_type=res_type)
    new = _dsp.resample(samples, 32000, target, res_type)
    assert new.shape == ref.shape and new.dtype == ref.dtype
    np.testing.assert_array_equal(new, ref)


def test_resample_multichannel_and_noop(samples):
    stereo = np.stack([samples, samples * 0.5])
    out = _dsp.resample(stereo, 32000, 16000)
    assert out.shape == (2, 48000)
    np.testing.assert_allclose(out[0], _dsp.resample(samples, 32000, 16000))
    assert _dsp.resample(samples, 32000, 32000) is samples


def test_resample_other_res_types_use_librosa(samples):
    librosa = pytest.importorskip("librosa")
    np.testing.assert_array_equal(
        _dsp.resample(samples, 32000, 16000, "polyphase"),
        librosa.resample(samples, orig_sr=32000, target_sr=16000, res_type="polyphase"),
    )


@pytest.mark.parametrize(
    "path", ["veryshort.wav", "silence_10s.mp3", "aru_4.wav", "empty_2c.wav"]
)
@pytest.mark.parametrize("sample_rate", [None, 22050])
@pytest.mark.parametrize("mono", [True, False])
def test_load_samples_matches_librosa(path, sample_rate, mono):
    librosa = pytest.importorskip("librosa")
    path = f"{AUDIO_DIR}/{path}"
    ref, ref_sr = librosa.load(
        path, sr=sample_rate, mono=mono, dtype=None, res_type="soxr_hq"
    )
    new, new_sr = _dsp.load_samples(path, sample_rate=sample_rate, mono=mono)
    assert new_sr == ref_sr
    assert new.shape == ref.shape
    np.testing.assert_array_equal(new, ref)


@pytest.mark.parametrize(
    "offset,duration", [(0, 0.5), (0.25, 0.1), (0.1, None), (0, 100)]
)
def test_load_samples_offset_duration_matches_librosa(offset, duration):
    librosa = pytest.importorskip("librosa")
    path = f"{AUDIO_DIR}/veryshort.wav"
    ref, _ = librosa.load(path, sr=None, offset=offset, duration=duration, dtype=None)
    new, _ = _dsp.load_samples(path, offset=offset, duration=duration)
    np.testing.assert_array_equal(new, ref)


def test_get_duration_matches_soundfile_and_librosa():
    path = f"{AUDIO_DIR}/silence_10s.mp3"
    assert _dsp.get_duration(path) == soundfile.info(path).duration
    librosa = pytest.importorskip("librosa")
    assert _dsp.get_duration(path) == pytest.approx(librosa.get_duration(path=path))


# ------------------------------------------------------------------ Spectrogram integration
def test_spectrogram_window_arguments_are_equivalent(audio):
    ref = Spectrogram.from_audio(audio, window_samples=256, window="hamming")
    by_array = Spectrogram.from_audio(
        audio, window_samples=256, window=_dsp.get_window(256, "hamming")
    )
    by_callable = Spectrogram.from_audio(
        audio,
        window_samples=256,
        window=lambda n: scipy.signal.get_window("hamming", n),
    )
    by_window_fn = Spectrogram.from_audio(audio, window_samples=256, window_fn=lambda n: scipy.signal.get_window("hamming", n))  # fmt: skip
    for other in (by_array, by_callable, by_window_fn):
        np.testing.assert_allclose(
            other.power_spectrogram, ref.power_spectrogram, rtol=1e-5
        )
    assert not np.allclose(
        ref.power_spectrogram,
        Spectrogram.from_audio(audio, window_samples=256).power_spectrogram,
    )


def test_spectrogram_window_fn_with_wkwargs_and_torch_window(audio):
    torch = pytest.importorskip("torch")
    spec = Spectrogram.from_audio(audio, window_samples=256, window_fn=torch.kaiser_window, wkwargs={"periodic": True, "beta": 8.0})  # fmt: skip
    ref = Spectrogram.from_audio(audio, window_samples=256, window=("kaiser", 8.0))
    # torch.kaiser_window is periodic by default, as is scipy's fftbins=True
    np.testing.assert_allclose(
        spec.power_spectrogram, ref.power_spectrogram, rtol=1e-4, atol=1e-8
    )


def test_spectrogram_rejects_unsupported_kwargs(audio):
    with pytest.raises(TypeError, match="normalized"):
        Spectrogram.from_audio(audio, normalized=True)


def test_spectrogram_too_short_audio_raises(audio):
    with pytest.raises(ValueError, match="shorter than one window"):
        Spectrogram.from_audio(audio.trim(0, 0.001), window_samples=512)


def test_spectrogram_times_and_frequencies(audio):
    spec = Spectrogram.from_audio(audio, window_samples=512, hop_samples=256)
    assert spec.frequencies[0] == 0 and spec.frequencies[-1] == 16000
    assert spec.times[0] == pytest.approx(256 / 32000)
    np.testing.assert_allclose(np.diff(spec.times), 256 / 32000)


def test_audio_from_file_resampling_and_dtype():
    a = Audio.from_file(f"{AUDIO_DIR}/veryshort.wav", sample_rate=16000)
    assert a.samples.dtype == np.float32 and a.sample_rate == 16000  # Audio is float32
    b = Audio.from_file(f"{AUDIO_DIR}/veryshort.wav")
    assert len(a.samples) == int(np.ceil(len(b.samples) * 16000 / b.sample_rate))
