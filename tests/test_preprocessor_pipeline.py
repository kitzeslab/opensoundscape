"""the list-of-actions `Preprocessor` (v1 design): behavior, JSON round trip, parity with the legacy classes"""

import json
import sys

import numpy as np
import pytest

from opensoundscape.audio import Audio
from opensoundscape.preprocess import pipeline as pl
from opensoundscape.preprocess.pipeline import (
    Action,
    Preprocessor,
    audio_preprocessor,
    load_audio,
    trim_to_duration,
)
from opensoundscape.preprocess.utils import PreprocessingError

WAV = "tests/audio/veryshort.wav"
LONG = "tests/audio/1min.wav"


def test_pipeline_module_needs_no_torch():
    import subprocess

    out = subprocess.run(
        [sys.executable, "-c", "import opensoundscape.preprocess.pipeline, sys; print('torch' in sys.modules)"],
        capture_output=True, text=True,
    )  # fmt: skip
    assert out.stdout.strip() == "False", out.stderr


def test_clip_inputs_and_audio_input():
    pre = audio_preprocessor(2.0, 22050, peak_level=0.5)
    a = pre((LONG, 10.0, 12.0))
    assert isinstance(a, Audio) and a.sample_rate == 22050
    assert np.isclose(a.duration, 2.0) and np.isclose(
        np.abs(a.samples).max(), 0.5, atol=1e-4
    )
    np.testing.assert_array_equal(
        pre((LONG, 10.0)).samples, a.samples
    )  # end from `duration`
    # an Audio object skips loading and is resampled to the preprocessor's rate
    src = Audio.from_file(LONG, sample_rate=32000, offset=10, duration=2)
    b = pre(src)
    assert b.sample_rate == 22050 and np.isclose(b.duration, 2.0)
    assert pre.sample_rate == 22050 and pre.sample_duration == 2.0


def test_matches_legacy_audio_preprocessor():
    from opensoundscape.preprocess.preprocessors import AudioPreprocessor
    from opensoundscape.sample import AudioSample

    old = AudioPreprocessor(sample_duration=3.0, sample_rate=32000)
    new = audio_preprocessor(3.0, 32000)
    new_peak = audio_preprocessor(3.0, 32000, peak_level=0.25)
    for path, start in [(WAV, 0), (LONG, 5.0)]:
        ref = old.forward(AudioSample(path, start_time=start, duration=3.0)).data
        np.testing.assert_array_equal(new((path, start)).samples, ref.samples)
        # peak normalization is the legacy output normalized by Audio.normalize
        np.testing.assert_array_equal(
            new_peak((path, start)).samples, ref.normalize(peak_level=0.25).samples
        )


def test_immutable_editing():
    pre = audio_preprocessor(2.0, 22050)
    pre2 = pre.replace("trim_to_duration", duration=1.0)
    assert pre.sample_duration == 2.0 and pre2.sample_duration == 1.0
    pre3 = pre.insert_after(
        "trim_to_duration", Action(Audio.apply_gain, dB=-6, name="gain")
    )
    assert pre3.names == ["load_audio", "trim_to_duration", "gain"] and len(pre) == 2
    assert pre3.remove("gain").names == pre.names
    with pytest.raises(KeyError):
        pre.replace("nope", x=1)
    with pytest.raises(ValueError):
        Preprocessor([pre[0], pre[0]])  # duplicate names


def test_augmentation_flag_and_trace():
    pre = audio_preprocessor(2.0, 22050).insert_after(
        "trim_to_duration",
        Action(Audio.apply_gain, name="gain", dB=-20, augmentation=True),
    )
    plain = pre.without_augmentations()
    assert plain.names == ["load_audio", "trim_to_duration"]
    loud, quiet = plain((WAV, 0)), pre((WAV, 0))
    assert np.abs(quiet.samples).max() < np.abs(loud.samples).max()
    tr = pre((WAV, 0), trace=True)
    assert list(tr) == pre.names and tr["gain"] is not None


def test_argument_validation_and_errors():
    with pytest.raises(TypeError):
        Action(trim_to_duration)  # missing duration
    with pytest.raises(TypeError):
        Action(trim_to_duration, duration=1, durations=2)  # unknown argument
    with pytest.raises(PreprocessingError):
        Preprocessor([Action(load_audio, source=True)])("nonexistent.wav")
    with pytest.raises(PreprocessingError):
        audio_preprocessor(5.0, 22050, extend_short_clips=False)((WAV, 0))


def test_json_round_trip(tmp_path):
    pre = audio_preprocessor(2.0, 22050, peak_level=0.3).insert_after(
        "trim_to_duration",
        Action(
            "opensoundscape.preprocess.action_functions.adaptive_random_noise",
            augmentation=True,
        ),
    )
    for fname in ("p.json", "p.yaml"):
        pre.save(tmp_path / fname)
        loaded = Preprocessor.load(tmp_path / fname)
        assert loaded.names == pre.names
        # (json turns tuples into lists)
        as_json = lambda p: [
            json.loads(json.dumps(a.params, cls=pl._io.NumpyTypeEncoder)) for a in p
        ]
        assert as_json(loaded) == as_json(pre)
        np.testing.assert_array_equal(
            loaded.without_augmentations()((WAV, 0)).samples,
            pre.without_augmentations()((WAV, 0)).samples,
        )
    assert (
        json.load(open(tmp_path / "p.json"))["format"] == "opensoundscape.Preprocessor"
    )


def test_unsaveable_functions_raise_but_run():
    pre = Preprocessor(
        [Action(load_audio, source=True), Action(lambda a: a.apply_gain(-3), name="g")]
    )
    assert isinstance(pre(WAV), Audio)
    with pytest.raises(ValueError, match="cannot be saved"):
        pre.to_dict()


class Scale:
    """a stateful action: needs get_config / from_config"""

    def __init__(self, factor):
        self.factor = factor

    def __call__(self, audio, offset=0.0):
        return audio.apply_gain(dB=20 * np.log10(self.factor) + offset)

    def get_config(self):
        return dict(factor=self.factor)

    @classmethod
    def from_config(cls, config):
        return cls(**config)


def test_callable_object_actions_round_trip():
    pre = Preprocessor(
        [Action(load_audio, source=True), Action(Scale(0.5), name="scale")]
    )
    again = Preprocessor.from_dict(
        json.loads(
            json.dumps(pre.to_dict(), cls=pl._io.NumpyTypeEncoder),
            cls=pl._io.NumpyTypeDecoder,
        )
    )
    np.testing.assert_allclose(again(WAV).samples, pre(WAV).samples)


def test_legacy_conversion_audio_and_spectrogram():
    torch = pytest.importorskip("torch")
    from opensoundscape.preprocess.preprocessors import (
        SpectrogramPreprocessor,
        AudioPreprocessor,
    )
    from opensoundscape.sample import AudioSample

    old = SpectrogramPreprocessor(
        sample_duration=2.0, sample_rate=22050, height=64, width=96
    )
    new = pl.from_legacy_dict(old.to_dict())
    assert "overlay" not in new.names  # bypassed in the legacy preprocessor
    ref = old.forward(
        AudioSample(LONG, start_time=3.0, duration=2.0), bypass_augmentations=True
    ).data
    out = new.without_augmentations()((LONG, 3.0))
    assert out.shape == ref.shape == (1, 64, 96)
    torch.testing.assert_close(out, ref)
    # and it survives a save / load
    again = Preprocessor.from_dict(
        json.loads(
            json.dumps(new.to_dict(), cls=pl._io.NumpyTypeEncoder),
            cls=pl._io.NumpyTypeDecoder,
        )
    )
    torch.testing.assert_close(again.without_augmentations()((LONG, 3.0)), ref)
    with pytest.raises(NotImplementedError):
        pl.from_legacy_dict(
            dict(
                attributes={},
                pipeline={
                    "x": dict(**{"class": "a.b.Overlay"}, params={}, bypass=False)
                },
            )
        )


def test_overlay_action(tmp_path):
    pre = Preprocessor(
        [
            Action(load_audio, source=True, sample_rate=22050, duration=2.0),
            Action(trim_to_duration, duration=2.0),
            Action(pl.Overlay([LONG, (LONG, 20.0, 22.0)], weight=0.5, prob=1.0), name="overlay", augmentation=True),
        ]
    )  # fmt: skip
    plain, mixed = pre.without_augmentations()((WAV, 0)), pre((WAV, 0))
    assert mixed.sample_rate == 22050 and len(mixed.samples) == len(plain.samples)
    assert not np.array_equal(mixed.samples, plain.samples)
    # the action survives a save / load
    pre.save(tmp_path / "o.json")
    again = Preprocessor.load(tmp_path / "o.json")
    assert again["overlay"].fn.sources == pre["overlay"].fn.sources
    assert again((WAV, 0)).sample_rate == 22050
