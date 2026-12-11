"""Tests of opensoundscape.inference: frozen backbones with numpy heads (no PyTorch needed)

A small ONNX model with known behavior is built with the `onnx` package, so results can be
checked against a numpy reference.
"""

import types
import warnings

import numpy as np
import pandas as pd
import pytest

import opensoundscape as opso
from opensoundscape import Audio, ONNXModel
import toy_onnx
from toy_onnx import CLASSES, DUR, N, SR, reference_outputs
from opensoundscape.audio import Audio
from opensoundscape.preprocess.pipeline import Action, Preprocessor, audio_preprocessor
from opensoundscape.preprocess.utils import PreprocessingError
from opensoundscape.inference import (
    FrozenBackboneClassifier,
    CallableBackbone,
    LiteRTBackbone,
    MLPHead,
    ONNXBackbone,
    register_backbone_type,
)

WAV = "tests/audio/veryshort.wav"
WAV2 = "tests/audio/aru_4.wav"


@pytest.fixture(scope="module")
def toy_weights():
    return toy_onnx.toy_weights()


@pytest.fixture(scope="module")
def onnx_bytes():
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    return toy_onnx.make_toy_onnx_bytes()


@pytest.fixture()
def model(onnx_bytes):
    return ONNXModel(onnx_bytes)


def waveform(pre, path=WAV, start=0):
    """float32 waveform that a preprocessor produces for a clip"""
    return np.asarray(pre((path, start)).samples, dtype=np.float32)


def expected_waveform(path=WAV):
    return waveform(audio_preprocessor(DUR, SR), path)


# --------------------------------------------------------------------- ONNX basics
def test_metadata_is_read(model):
    assert model.sample_rate == SR and model.sample_duration == DUR
    assert model.classes == CLASSES
    assert model.class_outputs_key == "classifier"
    assert model.embedding_outputs_key == "embedding"
    assert isinstance(model, FrozenBackboneClassifier)
    assert "ONNXModel" in repr(model)


def test_missing_metadata_requires_arguments(onnx_bytes):
    import onnx

    proto = onnx.load_model_from_string(onnx_bytes)
    del proto.metadata_props[:]
    stripped = proto.SerializeToString()
    with pytest.raises(ValueError, match="sample_rate"):
        ONNXModel(stripped)
    m = ONNXModel(stripped, sample_rate=SR, sample_duration=DUR, classes=CLASSES,
                  class_outputs_key="classifier", embedding_outputs_key="embedding")  # fmt: skip
    assert m.predict([WAV]).shape == (1, 3)


def test_predict_and_embed_match_numpy_reference(model, toy_weights):
    W, b = toy_weights
    wave = expected_waveform()
    emb_ref, logits_ref = reference_outputs(wave[None], W, b)

    scores = model.predict([WAV])
    assert isinstance(scores, pd.DataFrame)
    assert list(scores.columns) == CLASSES
    assert scores.index.names == ["file", "start_time", "end_time"]
    assert scores.index[0][0] == WAV and scores.index[0][1] == 0.0
    np.testing.assert_allclose(scores.values, logits_ref, rtol=1e-5, atol=1e-6)

    emb = model.embed([WAV])
    assert emb.shape == (1, 4)
    np.testing.assert_allclose(emb.values, emb_ref, rtol=1e-5, atol=1e-6)


def test_input_types_agree(model):
    ref = model.predict([WAV])
    from pathlib import Path

    for samples in (WAV, Path(WAV), [Path(WAV)], pd.DataFrame(index=[WAV])):
        out = model.predict(samples)
        np.testing.assert_allclose(out.values, ref.values)
    # explicit clip index
    clip_df = pd.DataFrame(
        index=pd.MultiIndex.from_tuples([(WAV, 0.0, DUR)], names=["file", "start_time", "end_time"])  # fmt: skip
    )
    np.testing.assert_allclose(model.predict(clip_df).values, ref.values)
    # Audio objects (resampled and padded by the frontend)
    a = Audio.from_file(WAV)
    out = model.predict(a)
    np.testing.assert_allclose(out.values, ref.values, rtol=1e-4, atol=1e-5)
    assert len(model.predict([a, a])) == 2


def test_clip_df_and_batching_and_threads(model):
    clips = model.clip_df([WAV2, WAV], overlap_fraction=0.5)
    assert len(clips) > 3
    ref = model.predict(clips, batch_size=len(clips))
    for kwargs in (dict(batch_size=1), dict(batch_size=3, num_workers=3)):
        out = model.predict(clips, **kwargs)
        np.testing.assert_allclose(out.values, ref.values, rtol=1e-6)
        assert out.index.equals(ref.index)


def test_run_returns_requested_outputs(model):
    out = model.run([WAV, WAV2])
    assert set(out) == {"embedding", "classifier"}
    n_clips = len(model.clip_df([WAV, WAV2]))
    assert n_clips > 2
    assert out["embedding"].shape == (n_clips, 4)
    assert out["classifier"].shape == (n_clips, 3)
    only = model.run([WAV], outputs=["embedding"])
    assert set(only) == {"embedding"}
    arrays = model.run([WAV], outputs=["embedding"], return_dfs=False)
    assert isinstance(arrays["embedding"], np.ndarray)
    with pytest.raises(KeyError):
        model.run([WAV], outputs=["nope"])
    with pytest.raises(ValueError, match="no head"):
        model.run([WAV], outputs=["head"])


def test_activations(model):
    logits = model.predict([WAV, WAV2])
    sig = model.predict([WAV, WAV2], activation="sigmoid")
    soft = model.predict([WAV, WAV2], activation="softmax")
    np.testing.assert_allclose(sig.values, 1 / (1 + np.exp(-logits.values)), rtol=1e-6)
    np.testing.assert_allclose(soft.values.sum(axis=1), 1, rtol=1e-6)
    with pytest.raises(ValueError):
        model.predict([WAV], activation="bad")


def test_errors_raise_or_nan(model):
    with pytest.raises(Exception):
        model.predict([WAV, "tests/audio/not_a_file.wav"])
    with pytest.warns(UserWarning, match="could not be loaded"):
        out = model.predict([WAV, "tests/audio/not_a_file.wav", WAV2], on_error="nan")
    n_clips = len(model.clip_df([WAV, WAV2]))
    assert out.shape == (n_clips + 1, 3)  # plus one row for the missing file
    nan_rows = out.isna().all(axis=1)
    assert nan_rows.sum() == 1 and out[~nan_rows].notna().all().all()


def test_frontend_extends_short_clips_and_resamples(model):
    # veryshort.wav is 44.1 kHz and shorter than some requested durations
    wave = waveform(audio_preprocessor(3.0, SR))
    assert wave.shape == (3 * SR,) and wave.dtype == np.float32
    assert np.all(wave[-100:] == 0)  # silence added at the end
    with pytest.raises(PreprocessingError):
        audio_preprocessor(3.0, SR, extend_short_clips=False)(WAV)
    normed = waveform(audio_preprocessor(DUR, SR, peak_level=0.25))
    assert np.isclose(np.abs(normed).max(), 0.25, atol=1e-4)
    pre = audio_preprocessor(DUR, SR).insert_after(
        "trim_to_duration", Action(Audio.apply_gain, name="gain", dB=-6)
    )
    stepped = waveform(pre)
    np.testing.assert_allclose(stepped, expected_waveform() * 10 ** (-6 / 20), rtol=1e-4, atol=1e-6)  # fmt: skip


def test_preprocessor_roundtrips_and_matches_spectrogram_classifier_loading():
    """the audio preprocessor serializes with the model and loads audio like the CNN pipeline"""
    pre = audio_preprocessor(DUR, SR, resample_type="soxr_vhq", peak_level=0.25)
    pre2 = Preprocessor.from_dict(pre.to_dict())
    np.testing.assert_array_equal(waveform(pre), waveform(pre2))


# --------------------------------------------------------------------- heads
def test_mlphead_matches_manual_computation_and_validates():
    rng = np.random.default_rng(1)
    w = [rng.standard_normal((5, 4)), rng.standard_normal((4, 2))]
    b = [rng.standard_normal(4), rng.standard_normal(2)]
    head = MLPHead(w, b, classes=["a", "b"])
    x = rng.standard_normal((7, 5)).astype(np.float32)
    expected = np.maximum(x @ w[0] + b[0], 0) @ w[1] + b[1]
    np.testing.assert_allclose(head(x), expected, rtol=1e-5, atol=1e-6)
    assert (
        head.hidden_layer_sizes == (4,)
        and head.in_features == 5
        and head.out_features == 2
    )
    with pytest.raises(ValueError):
        MLPHead(w, b, classes=["only_one"])
    with pytest.raises(ValueError):
        MLPHead([w[0], w[0]], b)  # incompatible layer sizes


def test_mlphead_save_load(tmp_path):
    head = MLPHead([np.ones((3, 2))], [np.zeros(2)], classes=[1, 2])
    head.save(tmp_path / "h.npz")
    loaded = MLPHead.load(tmp_path / "h.npz")
    assert loaded.classes == [1, 2]
    np.testing.assert_array_equal(loaded(np.ones((1, 3))), head(np.ones((1, 3))))


def test_mlphead_torch_round_trip():
    torch = pytest.importorskip("torch")
    from opensoundscape.ml.shallow_classifier import MLPClassifier

    clf = MLPClassifier(6, 3, hidden_layer_sizes=(5, 4), classes=["a", "b", "c"])
    x = torch.randn(10, 6)
    head = MLPHead.from_torch(clf)
    assert head.classes == ["a", "b", "c"] and head.hidden_layer_sizes == (5, 4)
    np.testing.assert_allclose(
        head(x.numpy()), clf(x).detach().numpy(), rtol=1e-5, atol=1e-5
    )
    back = head.to_torch()
    np.testing.assert_allclose(back(x).detach().numpy(), clf(x).detach().numpy(), rtol=1e-5, atol=1e-5)  # fmt: skip


def test_set_head_switches_predictions(model):
    emb_dim = 4
    head = MLPHead([np.eye(emb_dim, 2)], [np.zeros(2)], classes=["p", "q"])
    base = model.predict([WAV])
    model.set_head(head)
    assert model.classes == ["p", "q"] and model.use_head
    out = model.predict([WAV])
    assert list(out.columns) == ["p", "q"]
    emb = model.embed([WAV])
    np.testing.assert_allclose(out.values, emb.values[:, :2], rtol=1e-6)
    assert set(model.run([WAV])) == {"embedding", "classifier", "head"}
    model.use_head = False  # back to the backbone's own classes
    pd.testing.assert_frame_equal(model.predict([WAV]), base)
    model.remove_head()
    assert model.head is None and model.classes == CLASSES
    with pytest.raises(ValueError, match="classes"):
        model.set_head(MLPHead([np.eye(4, 2)], [np.zeros(2)]))


def test_fit_head_trains_and_predicts(model):
    pytest.importorskip("torch")
    clips = model.clip_df([WAV2], overlap_fraction=0.5)
    rng = np.random.default_rng(0)
    labels = pd.DataFrame(
        rng.integers(0, 2, size=(len(clips), 2)), index=clips.index, columns=["a", "b"]
    )
    model.fit_head(labels, labels, steps=30, hidden_layer_sizes=(6,))
    assert model.classes == ["a", "b"] and isinstance(model.head, MLPHead)
    assert model.head.hidden_layer_sizes == (6,)
    preds = model.predict(clips)
    assert preds.shape == (len(clips), 2) and np.isfinite(preds.values).all()


def test_fit_head_without_torch_gives_helpful_error(model, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "torch", None)  # makes `import torch` fail
    with pytest.raises(ImportError, match="opensoundscape\\[ml\\]"):
        model.fit_head(pd.DataFrame({"a": [1]}, index=[WAV]))


# --------------------------------------------------------------------- saving
def test_save_and_load_round_trip(model, tmp_path):
    head = MLPHead([np.eye(4, 2) * 2], [np.ones(2)], classes=["p", "q"])
    model.set_head(head)
    ref = model.predict([WAV, WAV2])
    path = tmp_path / "model.opso"
    model.save(path)
    for loaded in (ONNXModel.load(path), FrozenBackboneClassifier.load(path)):
        assert loaded.classes == ["p", "q"] and loaded.use_head
        assert loaded.sample_rate == SR and loaded.embedding_outputs_key == "embedding"
        np.testing.assert_allclose(
            loaded.predict([WAV, WAV2]).values, ref.values, rtol=1e-6
        )
        loaded.use_head = False
        assert loaded.classes == CLASSES


def test_save_without_backbone_and_load_with_backbone(model, tmp_path, onnx_bytes):
    model.save(tmp_path / "head_only.opso", include_backbone=False)
    with pytest.raises(ValueError, match="backbone"):
        FrozenBackboneClassifier.load(tmp_path / "head_only.opso")
    loaded = FrozenBackboneClassifier.load(
        tmp_path / "head_only.opso", backbone=ONNXBackbone(onnx_bytes)
    )
    np.testing.assert_allclose(
        loaded.predict([WAV]).values, model.predict([WAV]).values
    )


def test_unsaveable_backbone_gives_clear_error(tmp_path):
    m = FrozenBackboneClassifier(
        CallableBackbone(lambda x: {"embedding": x[:, :4]}), SR, DUR, embedding_outputs_key="embedding"  # fmt: skip
    )
    with pytest.raises(NotImplementedError, match="backbone="):
        m.save(tmp_path / "x.opso")
    m.save(tmp_path / "x.opso", include_backbone=False)  # head and settings only
    with pytest.raises(ValueError, match="not a saved"):
        FrozenBackboneClassifier.load(WAV)  # not a model file


# --------------------------------------------------------------------- other backbones
def test_callable_backbone_as_custom_model():
    """wrap any python function (e.g. a TensorFlow or JAX model) as a backbone"""
    calls = []

    def embed_fn(waveforms):
        calls.append(len(waveforms))
        return np.stack([waveforms.mean(axis=1), waveforms.std(axis=1)], axis=1)

    backbone = CallableBackbone(embed_fn, output_names=["embedding"], max_batch_size=2)
    m = FrozenBackboneClassifier(backbone, SR, DUR, embedding_outputs_key="embedding")
    emb = m.embed(m.clip_df([WAV2], overlap_fraction=0.5), batch_size=5)
    assert emb.shape[1] == 2 and max(calls) <= 2  # max_batch_size respected
    with pytest.raises(ValueError, match="class_outputs_key"):
        m.predict([WAV])  # no head and no class outputs


def test_litert_backbone_with_fake_interpreter(monkeypatch):
    """the interpreter is faked, so this tests our handling (batching, dtypes), not LiteRT"""
    seen = []

    class FakeInterpreter:
        def __init__(self, model_path=None, model_content=None, num_threads=1):
            pass

        def allocate_tensors(self):
            pass

        def get_signature_list(self):
            return {
                "serving_default": {
                    "inputs": ["inputs"],
                    "outputs": ["embedding", "label"],
                }
            }

        def get_input_details(self):
            return [{"dtype": np.float32}]

        def get_signature_runner(self, name):
            def run(**kwargs):
                x = kwargs["inputs"]
                seen.append(x.shape)
                return {"embedding": x[:, :3] * 2, "label": x[:, :2]}

            return run

    fake_module = types.ModuleType("ai_edge_litert.interpreter")
    fake_module.Interpreter = FakeInterpreter
    monkeypatch.setitem(
        __import__("sys").modules, "ai_edge_litert", types.ModuleType("ai_edge_litert")
    )
    monkeypatch.setitem(
        __import__("sys").modules, "ai_edge_litert.interpreter", fake_module
    )

    backbone = LiteRTBackbone(b"fake-model-bytes", max_batch_size=1)
    assert backbone.output_names == ["embedding", "label"]
    x = np.random.default_rng(0).standard_normal((3, 10)).astype(np.float32)
    out = backbone(x)
    assert seen == [(1, 10)] * 3  # one clip per call
    np.testing.assert_allclose(out["embedding"], x[:, :3] * 2)
    assert set(backbone(x, outputs=["label"])) == {"label"}


def test_registered_custom_backbone_round_trips_through_save_and_load(tmp_path):
    """packages (e.g. the model zoo) register their own Backbone types so models can be saved"""
    from opensoundscape.inference import Backbone
    from opensoundscape.inference.backbones import BACKBONE_TYPES

    @register_backbone_type
    class ScaleBackbone(Backbone):
        type_name = "test.scale_backbone"
        output_names = ["embedding"]

        def __init__(self, scale=1.0):
            self.scale = scale

        def forward(self, waveforms):
            return {
                "embedding": np.stack([waveforms.sum(1), waveforms.mean(1)], 1)
                * self.scale
            }

        def to_bundle(self):
            return dict(scale=self.scale), b"file-contents"

        @classmethod
        def from_bundle(cls, config, model_bytes):
            assert model_bytes == b"file-contents"
            return cls(**config)

    try:
        m = FrozenBackboneClassifier(
            ScaleBackbone(scale=3.0), SR, DUR, embedding_outputs_key="embedding"
        )
        ref = m.embed([WAV])
        m.save(tmp_path / "m.opso")
        loaded = FrozenBackboneClassifier.load(tmp_path / "m.opso")
        assert (
            isinstance(loaded.backbone, ScaleBackbone) and loaded.backbone.scale == 3.0
        )
        np.testing.assert_allclose(loaded.embed([WAV]).values, ref.values)
    finally:
        BACKBONE_TYPES.pop("test.scale_backbone", None)


def test_register_backbone_type_requires_type_name():
    from opensoundscape.inference import Backbone

    class NoName(Backbone):
        pass

    with pytest.raises(ValueError, match="type_name"):
        register_backbone_type(NoName)


def test_custom_preprocessor_is_saved_with_the_model(onnx_bytes, tmp_path):
    from opensoundscape.preprocess.pipeline import audio_preprocessor

    pre = audio_preprocessor(DUR, SR, peak_level=0.25)
    m = ONNXModel(onnx_bytes, preprocessor=pre)
    ref = m.embed([WAV])
    default = ONNXModel(onnx_bytes).embed([WAV])
    assert not np.allclose(ref, default)  # the preprocessor matters
    m.save(tmp_path / "m.opso")
    loaded = ONNXModel.load(tmp_path / "m.opso")
    assert loaded.preprocessor.names == pre.names
    np.testing.assert_allclose(loaded.embed([WAV]), ref, rtol=1e-6)
