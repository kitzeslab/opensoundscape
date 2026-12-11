"""The lightweight core must work without the optional / machine learning dependencies

Each test runs in a fresh interpreter in which importing any of the "heavy" packages raises
ImportError (as if they were not installed). This guards the promise that
`pip install opensoundscape` (without extras) supports audio, spectrograms, and annotations.
"""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

BLOCKED = [
    "torch", "torchaudio", "torchvision", "lightning", "pytorch_lightning", "librosa",
    "numba", "llvmlite", "sklearn", "skimage", "wandb", "pywt", "IPython", "ipywidgets",
    "plotly", "noisereduce", "tqdm", "huggingface_hub", "onnxruntime", "tensorflow",
]  # fmt: skip

PRELUDE = textwrap.dedent(f"""
    import sys, importlib.abc
    ALLOWED = []

    class _Blocker(importlib.abc.MetaPathFinder):
        blocked = [m for m in {BLOCKED!r} if m not in ALLOWED]
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in self.blocked:
                raise ModuleNotFoundError(f"blocked for test: {{name}}", name=name)

    sys.meta_path.insert(0, _Blocker())
    import matplotlib
    matplotlib.use("Agg")
    """)

AUDIO_PATH = str(Path(__file__).parent / "audio" / "veryshort.wav")


def run_blocked(code, allow=()):
    """run code in a fresh interpreter where the heavy packages (except `allow`) cannot be imported"""
    prelude = PRELUDE.replace("ALLOWED = []", f"ALLOWED = {list(allow)!r}")
    r = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", prelude + textwrap.dedent(code)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"
    return r.stdout


def test_import_does_not_load_heavy_packages():
    """importing opensoundscape must not even attempt to import the blocked packages"""
    out = run_blocked("""
        import opensoundscape as opso
        loaded = [m for m in sys.modules if m.split(".")[0] in _Blocker.blocked]
        assert not loaded, loaded
        """)


def test_audio_spectrogram_workflow_without_heavy_packages():
    run_blocked(f"""
        import numpy as np, pandas as pd, tempfile, os
        import opensoundscape as opso
        from opensoundscape import Audio, Spectrogram, MelSpectrogram

        a = Audio.from_file({AUDIO_PATH!r}, sample_rate=22050)
        assert a.sample_rate == 22050
        a = a.trim(0, 0.5).bandpass(1000, 8000).resample(16000).normalize()
        assert a.sample_rate == 16000

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.wav")
            a.save(path)
            b = Audio.from_file(path)
            assert abs(b.duration - a.duration) < 1e-3
            clips = Audio.from_file(path).split(clip_duration=0.1)

        spec = Spectrogram.from_audio(a, window_samples=256, overlap_fraction=0.5)
        mel = MelSpectrogram.from_audio(a, n_mels=32)
        assert mel.shape[0] == 32
        spec.pcen()
        assert spec.to_image(shape=(64, 64), return_type="np").shape == (1, 64, 64)
        assert spec.to_image(shape=(64, 64), channels=3, colormap="jet").size == (64, 64)
        spec.plot()
        mel.plot()
        opso.set_seed(0)
        assert len(opso.birds.samples) > 0
        """)


def test_data_containers_without_heavy_packages():
    run_blocked(f"""
        import numpy as np
        from opensoundscape.data import Clips, Events, Features, Scores

        clips = Clips.from_files([{AUDIO_PATH!r}], clip_duration=0.05)
        scores = Scores(clips, np.zeros((len(clips), 2)), ["a", "b"])
        assert scores.to_pandas().shape == (len(clips), 2)
        assert Features(clips, np.zeros((len(clips), 3, 4))).shape[1:] == (3, 4)
        ev = Events([0], [0.0], [0.1], [np.nan], [np.nan], [0], [{AUDIO_PATH!r}], ["a"])
        assert ev.to_clip_labels(clips, 0.01).values.any()
        """)


def test_annotations_without_heavy_packages():
    run_blocked(f"""
        import pandas as pd
        from opensoundscape import BoxedAnnotations, CategoricalLabels

        df = pd.DataFrame(dict(
            annotation=["a", "b", "a"], start_time=[0, 1, 2], end_time=[1, 2, 3],
            low_f=[100, 200, 300], high_f=[1000, 2000, 3000],
        ))
        ba = BoxedAnnotations(df, audio_files=[{AUDIO_PATH!r}] * 3)
        labels = ba.clip_labels(clip_duration=0.5, min_label_overlap=0.1)
        assert set(labels.columns) >= {{"a", "b"}}
        ba.to_csv  # attribute exists
        cl = CategoricalLabels(
            files=["f.wav", "f.wav"], start_times=[0, 1], end_times=[1, 2],
            labels=[["a"], ["b"]], classes=["a", "b"],
        )
        assert cl.multihot_dense.shape == (2, 2)
        """)


def test_localization_and_signal_processing_without_heavy_packages():
    run_blocked("""
        import numpy as np
        from opensoundscape.signal_processing import gcc
        from opensoundscape import localization

        x = np.random.default_rng(0).standard_normal(4000)
        cc = gcc(x, np.roll(x, 5), cc_filter="phat")
        assert abs(int(np.argmax(cc)) - (len(x) - 1) + 5) <= 0
        """)


def test_ml_names_raise_helpful_error_without_ml_dependencies():
    out = run_blocked("""
        import opensoundscape as opso
        for name in ["CNN", "SpectrogramClassifier", "SongSpace"]:
            try:
                getattr(opso, name)
            except ImportError as e:
                assert "opensoundscape[ml]" in str(e), str(e)
            else:
                raise AssertionError(name + " imported without torch")
        try:
            opso.ml
        except ImportError as e:
            assert "opensoundscape[ml]" in str(e)
        # the audio-only preprocessing pipeline needs no torch
        for name in ["Action", "AudioPreprocessor", "SpectrogramPreprocessor"]:
            getattr(opso, name)
        assert "torch" not in sys.modules
        print("ok")
        """)
    assert "ok" in out


def test_ribbit_works_and_cwt_raises_helpful_error_without_pywavelets():
    run_blocked("""
        import opensoundscape as opso
        from opensoundscape.signal_processing import cwt_peaks

        # RIBBIT is spectrogram-based and needs no optional dependencies
        spec = opso.Spectrogram.from_audio(opso.birds)
        scores = opso.ribbit(spec, signal_band=[2000, 4000], pulse_rate_range=[5, 10],
                             clip_duration=2)
        assert len(scores) > 0

        # wavelet-based functions need PyWavelets (`opensoundscape[ribbit]`)
        try:
            cwt_peaks(opso.birds, center_frequency=3000)
        except ImportError as e:
            assert "PyWavelets" in str(e), str(e)
        else:
            raise AssertionError("cwt_peaks ran without pywt")
        """)


def test_onnx_inference_with_head_without_heavy_packages(tmp_path):
    """ONNXModel: predict, embed, attach a numpy head, save, and reload with no torch"""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import toy_onnx

    onnx_path = tmp_path / "toy.onnx"
    onnx_path.write_bytes(toy_onnx.make_toy_onnx_bytes())
    out = run_blocked(
        f"""
        import numpy as np
        import opensoundscape as opso
        from opensoundscape import ONNXModel
        from opensoundscape.models import MLPHead

        model = ONNXModel({str(onnx_path)!r})
        scores = model.predict([{AUDIO_PATH!r}])
        emb = model.embed([{AUDIO_PATH!r}])
        assert scores.shape[1] == 3 and emb.shape[1] == 4

        model.add_head("pq", MLPHead([np.eye(4, 2)], [np.zeros(2)], classes=["p", "q"]))
        model.save({str(tmp_path / "m")!r})
        loaded = ONNXModel.load({str(tmp_path / "m")!r})
        assert loaded.classes == ["p", "q"]
        np.testing.assert_allclose(loaded.predict([{AUDIO_PATH!r}]).values, emb.values[:, :2], rtol=1e-6)
        try:
            loaded.fit_head(loaded.predict([{AUDIO_PATH!r}]).to_pandas().assign(a=1)[["a"]])
        except ImportError as e:
            assert "opensoundscape[ml]" in str(e)
        else:
            raise AssertionError("fit_head ran without torch")
        print("ok")
        """,
        allow=["onnxruntime"],
    )
    assert "ok" in out
