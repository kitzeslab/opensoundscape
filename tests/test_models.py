"""Tests of opensoundscape.models: frozen models with numpy heads and the model package (no PyTorch needed)

A small ONNX model with known behavior is built with the `onnx` package, so results can be
checked against a numpy reference.
"""

import json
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
from opensoundscape.data import Clips, Features, Scores
from opensoundscape.preprocess.pipeline import Action, Preprocessor, audio_preprocessor
from opensoundscape.preprocess.utils import PreprocessingError
from opensoundscape.models import (
    FrozenModel,
    ModelInfo,
    embed_onnx_metadata,
    load_model,
    CallableBackbone,
    LiteRTBackbone,
    MLPHead,
    ONNXBackbone,
    register_backbone,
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
def clips_of(files, overlap_fraction=0.5):
    """consecutive clips of the files, as the model's run() would create them"""
    return Clips.from_files(files, clip_duration=DUR, overlap_fraction=overlap_fraction)


def test_metadata_is_read(model):
    assert model.sample_rate == SR and model.sample_duration == DUR
    assert model.classes == CLASSES
    assert model.class_output == "classifier"
    assert model.embedding_output == "embedding"
    assert isinstance(model, FrozenModel)
    assert "ONNXModel" in repr(model)
    # the model describes what it takes and returns
    info = model.info
    assert isinstance(info, ModelInfo) and info.sample_rate == SR
    assert info.outputs["classifier"].kind == "scores"
    assert info.outputs["classifier"].columns == CLASSES
    assert info.outputs["embedding"].kind == "features"


def test_missing_metadata_requires_arguments(onnx_bytes):
    import onnx

    proto = onnx.load_model_from_string(onnx_bytes)
    del proto.metadata_props[:]
    stripped = proto.SerializeToString()
    with pytest.raises(ValueError, match="sample_rate"):
        ONNXModel(stripped)
    m = ONNXModel(stripped, sample_rate=SR, sample_duration=DUR, classes=CLASSES,
                  class_output="classifier", embedding_output="embedding")  # fmt: skip
    assert m.predict([WAV]).shape == (1, 3)


def test_embedded_namespaced_metadata_is_read(onnx_bytes, tmp_path):
    """settings written by embed_onnx_metadata (one json entry) need no other arguments"""
    import onnx

    proto = onnx.load_model_from_string(onnx_bytes)
    del proto.metadata_props[:]
    onnx.save(proto, tmp_path / "bare.onnx")
    embed_onnx_metadata(
        tmp_path / "bare.onnx", tmp_path / "with_meta.onnx",
        sample_rate=SR, sample_duration=DUR, classes=CLASSES,
        class_output="classifier", embedding_output="embedding",
    )  # fmt: skip
    m = ONNXModel(tmp_path / "with_meta.onnx")
    assert m.classes == CLASSES and m.class_output == "classifier"
    # arguments take precedence over embedded metadata
    assert (
        ONNXModel(tmp_path / "with_meta.onnx", sample_duration=7.0).sample_duration
        == 7.0
    )


def test_predict_and_embed_match_numpy_reference(model, toy_weights):
    W, b = toy_weights
    wave = expected_waveform()
    emb_ref, logits_ref = reference_outputs(wave[None], W, b)

    scores = model.predict([WAV])
    assert isinstance(scores, Scores)
    assert scores.classes == CLASSES
    assert scores.clips[0] == (WAV, 0.0, DUR)
    np.testing.assert_allclose(scores.values, logits_ref, rtol=1e-5, atol=1e-6)
    # conversion to pandas gives the clip index of v0.13
    df = scores.to_pandas()
    assert list(df.columns) == CLASSES
    assert df.index.names == ["file", "start_time", "end_time"]

    emb = model.embed([WAV])
    assert isinstance(emb, Features) and emb.shape == (1, 4)
    np.testing.assert_allclose(emb.values, emb_ref, rtol=1e-5, atol=1e-6)


def test_input_types_agree(model):
    ref = model.predict([WAV])
    from pathlib import Path

    for samples in (WAV, Path(WAV), [Path(WAV)], pd.DataFrame(index=[WAV])):
        out = model.predict(samples)
        np.testing.assert_allclose(out.values, ref.values)
    # explicit clips, as a Clips object or a DataFrame with the v0.13 index
    clips = Clips.from_arrays([WAV], [0.0], [DUR])
    np.testing.assert_allclose(model.predict(clips).values, ref.values)
    np.testing.assert_allclose(model.predict(clips.to_pandas().set_index(["file", "start_time", "end_time"])).values, ref.values)  # fmt: skip
    # Audio objects (resampled and padded by the preprocessor)
    a = Audio.from_file(WAV)
    out = model.predict(a)
    np.testing.assert_allclose(out.values, ref.values, rtol=1e-4, atol=1e-5)
    assert len(model.predict([a, a])) == 2


def test_batching_and_threads(model):
    clips = clips_of([WAV2, WAV])
    assert len(clips) > 3
    ref = model.predict(clips, batch_size=len(clips))
    for kwargs in (dict(batch_size=1), dict(batch_size=3, num_workers=3)):
        out = model.predict(clips, **kwargs)
        np.testing.assert_allclose(out.values, ref.values, rtol=1e-6)
        assert out.clips.equals(ref.clips)


def test_run_returns_requested_outputs(model):
    out = model.run([WAV, WAV2])
    assert set(out) == {"embedding", "classifier"}
    n_clips = len(clips_of([WAV, WAV2], overlap_fraction=0))
    assert n_clips > 2
    assert isinstance(out["embedding"], Features) and out["embedding"].shape == (
        n_clips,
        4,
    )
    assert isinstance(out["classifier"], Scores) and out["classifier"].shape == (n_clips, 3)  # fmt: skip
    only = model.run([WAV], outputs=["embedding"])
    assert set(only) == {"embedding"}
    with pytest.raises(KeyError):
        model.run([WAV], outputs=["nope"])
    with pytest.raises(KeyError):
        model.run([WAV], outputs=["head:nope"])


def test_activations(model):
    logits = model.predict([WAV, WAV2])
    sig = model.predict([WAV, WAV2], activation="sigmoid")
    soft = model.predict([WAV, WAV2], activation="softmax")
    np.testing.assert_allclose(sig.values, 1 / (1 + np.exp(-logits.values)), rtol=1e-6)
    np.testing.assert_allclose(soft.values.sum(axis=1), 1, rtol=1e-6)
    assert sig.classes == logits.classes and sig.clips.equals(logits.clips)
    with pytest.raises(ValueError):
        model.predict([WAV], activation="bad")


def test_errors_raise_or_nan(model):
    with pytest.raises(Exception):
        model.predict([WAV, "tests/audio/not_a_file.wav"])
    with pytest.warns(UserWarning, match="could not be loaded"):
        out = model.predict([WAV, "tests/audio/not_a_file.wav", WAV2], on_error="nan")
    n_clips = len(clips_of([WAV, WAV2], overlap_fraction=0))
    assert out.shape == (n_clips + 1, 3)  # plus one row for the missing file
    nan_rows = np.isnan(out.values).all(axis=1)
    assert nan_rows.sum() == 1 and not np.isnan(out.values[~nan_rows]).any()


def test_preprocessor_extends_short_clips_and_resamples(model):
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


def test_preprocessor_roundtrips():
    """the audio preprocessor serializes (it is saved with the model)"""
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


def test_mlphead_save_load_safetensors(tmp_path):
    head = MLPHead([np.ones((3, 2))], [np.zeros(2)], classes=[1, 2], reads="emb", metadata={"n": 5})  # fmt: skip
    head.save(tmp_path / "h")
    assert (tmp_path / "h" / "head.json").exists()
    assert (tmp_path / "h" / "weights.safetensors").exists()
    loaded = MLPHead.load(tmp_path / "h")
    assert loaded.classes == [1, 2] and loaded.reads == "emb" and loaded.metadata == {"n": 5}  # fmt: skip
    np.testing.assert_array_equal(loaded(np.ones((1, 3))), head(np.ones((1, 3))))
    with pytest.raises(ValueError, match="not a saved"):
        (tmp_path / "bad").mkdir()
        (tmp_path / "bad" / "head.json").write_text("{}")
        MLPHead.load(tmp_path / "bad")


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


def test_several_heads_and_switching(model):
    head_pq = MLPHead([np.eye(4, 2)], [np.zeros(2)], classes=["p", "q"])
    head_r = MLPHead([np.ones((4, 1))], [np.zeros(1)], classes=["r"])
    base = model.predict([WAV])
    model.add_head("pq", head_pq)
    assert model.classes == ["p", "q"] and model.active_head == "pq"
    assert head_pq.reads == "embedding"  # records which embedding it reads
    out = model.predict([WAV])
    assert out.classes == ["p", "q"]
    emb = model.embed([WAV])
    np.testing.assert_allclose(out.values, emb.values[:, :2], rtol=1e-6)
    # a second head, selected by name; the first stays active
    model.add_head("r", head_r, activate=False)
    assert model.active_head == "pq" and set(model.heads) == {"pq", "r"}
    np.testing.assert_allclose(model.predict([WAV], head="r").values, emb.values.sum(1, keepdims=True), rtol=1e-5)  # fmt: skip
    assert set(model.run([WAV])) == {"embedding", "classifier", "head:pq"}
    assert set(model.run([WAV], outputs=["head:pq", "head:r"])) == {"head:pq", "head:r"}
    # head=False: the backbone's own classes
    np.testing.assert_allclose(model.predict([WAV], head=False).values, base.values)
    model.active_head = None
    assert model.classes == CLASSES
    model.remove_head("pq")
    assert list(model.heads) == ["r"]
    with pytest.raises(KeyError):
        model.active_head = "nope"
    with pytest.raises(ValueError, match="classes"):
        model.add_head("x", MLPHead([np.eye(4, 2)], [np.zeros(2)]))


def test_fit_head_trains_and_predicts(model):
    pytest.importorskip("torch")
    clips = clips_of([WAV2])
    rng = np.random.default_rng(0)
    labels = pd.DataFrame(
        rng.integers(0, 2, size=(len(clips), 2)), index=clips.to_index(), columns=["a", "b"]  # fmt: skip
    )
    model.fit_head(labels, labels, name="mine", steps=30, hidden_layer_sizes=(6,))
    assert model.classes == ["a", "b"] and isinstance(model.heads["mine"], MLPHead)
    assert model.heads["mine"].hidden_layer_sizes == (6,)
    assert model.heads["mine"].metadata["n_training_clips"] == len(clips)
    preds = model.predict(clips)
    assert preds.shape == (len(clips), 2) and np.isfinite(preds.values).all()


def test_fit_head_without_torch_gives_helpful_error(model, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "torch", None)  # makes `import torch` fail
    with pytest.raises(ImportError, match="opensoundscape\\[ml\\]"):
        model.fit_head(pd.DataFrame({"a": [1]}, index=[WAV]))


# --------------------------------------------------------------------- the model package
def test_save_and_load_round_trip(model, tmp_path):
    model.add_head("pq", MLPHead([np.eye(4, 2) * 2], [np.ones(2)], classes=["p", "q"]))
    model.add_head("r", MLPHead([np.ones((4, 1))], [np.zeros(1)], classes=["r"]), activate=False)  # fmt: skip
    ref = model.predict([WAV, WAV2])
    path = tmp_path / "project"
    model.save(path)
    # the folder layout
    assert (path / "model.json").is_file()
    assert list((path / "backbone").iterdir())  # the backbone file
    for name in ("pq", "r"):
        assert (path / "heads" / name / "head.json").is_file()
        assert (path / "heads" / name / "weights.safetensors").is_file()
    settings = json.loads((path / "model.json").read_text())
    assert settings["active_head"] == "pq" and settings["heads"] == ["pq", "r"]
    assert settings["backbone"]["files"][0]["sha256"]
    # load as the specific class, the base class, and with the function
    for loaded in (ONNXModel.load(path), FrozenModel.load(path), load_model(path)):
        assert loaded.classes == ["p", "q"] and loaded.active_head == "pq"
        assert set(loaded.heads) == {"pq", "r"}
        assert loaded.sample_rate == SR and loaded.embedding_output == "embedding"
        np.testing.assert_allclose(
            loaded.predict([WAV, WAV2]).values, ref.values, rtol=1e-6
        )
        loaded.active_head = None
        assert loaded.classes == CLASSES
    # an existing folder is not overwritten silently
    with pytest.raises(FileExistsError):
        model.save(path)
    model.save(path, overwrite=True)


def test_load_verifies_backbone_files(model, tmp_path):
    model.save(tmp_path / "p")
    settings_path = tmp_path / "p" / "model.json"
    original = json.loads(settings_path.read_text())

    def with_recorded(**changes):
        """rewrite model.json as if the backbone file had a different size or hash"""
        edited = json.loads(json.dumps(original))
        edited["backbone"]["files"][0].update(changes)
        settings_path.write_text(json.dumps(edited))

    with_recorded(size=original["backbone"]["files"][0]["size"] + 1)
    with pytest.raises(ValueError, match="size"):
        FrozenModel.load(tmp_path / "p")
    with_recorded(sha256="0" * 64)
    with pytest.raises(ValueError, match="sha256"):
        FrozenModel.load(tmp_path / "p")
    FrozenModel.load(tmp_path / "p", verify=False)  # skipping the check loads it


def test_save_without_backbone_and_load_with_backbone(model, tmp_path, onnx_bytes):
    model.save(tmp_path / "head_only", include_backbone=False)
    assert not (tmp_path / "head_only" / "backbone").exists()
    with pytest.raises(ValueError, match="backbone"):
        FrozenModel.load(tmp_path / "head_only")
    loaded = FrozenModel.load(tmp_path / "head_only", backbone=ONNXBackbone(onnx_bytes))
    np.testing.assert_allclose(
        loaded.predict([WAV]).values, model.predict([WAV]).values
    )


def test_unsaveable_backbone_gives_clear_error(tmp_path):
    m = FrozenModel(
        CallableBackbone(lambda x: {"embedding": x[:, :4]}), SR, DUR, embedding_output="embedding"  # fmt: skip
    )
    with pytest.raises(NotImplementedError, match="backbone="):
        m.save(tmp_path / "x")
    m.save(tmp_path / "y", include_backbone=False)  # heads and settings only
    with pytest.raises(ValueError, match="not a saved"):
        FrozenModel.load(tmp_path)  # a folder that is not a model


def test_backbone_file_names_are_kept(onnx_bytes, tmp_path):
    """a backbone created from a file path is copied under its own name"""
    (tmp_path / "my_embedding_model.onnx").write_bytes(onnx_bytes)
    m = ONNXModel(tmp_path / "my_embedding_model.onnx")
    m.save(tmp_path / "project")
    assert [p.name for p in (tmp_path / "project" / "backbone").iterdir()] == ["my_embedding_model.onnx"]  # fmt: skip
    # the loaded model opens the file in the folder in place
    loaded = load_model(tmp_path / "project")
    assert loaded.backbone._model_path.endswith("my_embedding_model.onnx")


# --------------------------------------------------------------------- other backbones
def test_callable_backbone_as_custom_model():
    """wrap any python function (e.g. a TensorFlow or JAX model) as a backbone"""
    calls = []

    def embed_fn(waveforms):
        calls.append(len(waveforms))
        return np.stack([waveforms.mean(axis=1), waveforms.std(axis=1)], axis=1)

    backbone = CallableBackbone(embed_fn, output_names=["embedding"], max_batch_size=2)
    m = FrozenModel(backbone, SR, DUR, embedding_output="embedding")
    emb = m.embed(clips_of([WAV2]), batch_size=5)
    assert emb.shape[1] == 2 and max(calls) <= 2  # max_batch_size respected
    with pytest.raises(ValueError, match="class_output"):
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
    """packages (e.g. the model zoo) register their own Backbone kinds so models can be saved"""
    from opensoundscape.models import Backbone
    from opensoundscape.models.backends import BACKBONE_KINDS

    @register_backbone
    class ScaleBackbone(Backbone):
        kind = "test.scale_backbone"
        output_names = ["embedding"]

        def __init__(self, scale=1.0):
            self.scale = scale

        def forward(self, waveforms):
            return {
                "embedding": np.stack([waveforms.sum(1), waveforms.mean(1)], 1)
                * self.scale
            }

        def save_files(self, directory):
            (tmp_path / "unused").write_text(
                ""
            )  # (a real backbone copies its model file)
            with open(f"{directory}/weights.bin", "wb") as f:
                f.write(b"file-contents")
            return ["weights.bin"]

        def get_config(self):
            return dict(scale=self.scale)

        @classmethod
        def from_files(cls, directory, files, config):
            assert open(f"{directory}/{files[0]}", "rb").read() == b"file-contents"
            return cls(**config)

    try:
        m = FrozenModel(ScaleBackbone(scale=3.0), SR, DUR, embedding_output="embedding")
        ref = m.embed([WAV])
        m.save(tmp_path / "m")
        loaded = FrozenModel.load(tmp_path / "m")
        assert (
            isinstance(loaded.backbone, ScaleBackbone) and loaded.backbone.scale == 3.0
        )
        np.testing.assert_allclose(loaded.embed([WAV]).values, ref.values)
    finally:
        BACKBONE_KINDS.pop("test.scale_backbone", None)


def test_register_backbone_requires_kind():
    from opensoundscape.models import Backbone

    class NoName(Backbone):
        pass

    with pytest.raises(ValueError, match="kind"):
        register_backbone(NoName)


def test_custom_preprocessor_is_saved_with_the_model(onnx_bytes, tmp_path):
    pre = audio_preprocessor(DUR, SR, peak_level=0.25)
    m = ONNXModel(onnx_bytes, preprocessor=pre)
    ref = m.embed([WAV])
    default = ONNXModel(onnx_bytes).embed([WAV])
    assert not np.allclose(ref.values, default.values)  # the preprocessor matters
    m.save(tmp_path / "m")
    loaded = ONNXModel.load(tmp_path / "m")
    assert loaded.preprocessor.names == pre.names
    np.testing.assert_allclose(loaded.embed([WAV]).values, ref.values, rtol=1e-6)
