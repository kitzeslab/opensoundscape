"""ONNXModel with models exported from PyTorch (needs torch, onnx, onnxscript, onnxruntime)

Tests of the inference classes that do not need PyTorch are in test_inference.py
"""

import importlib.util

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

import opensoundscape as opso
from opensoundscape import CNN, ONNXModel
from opensoundscape.data import Clips
from opensoundscape.preprocess import preprocessors

needs_onnxscript = pytest.mark.skipif(
    importlib.util.find_spec("onnxscript") is None, reason="onnxscript not installed"
)


@needs_onnxscript
def test_real_onnx_export_and_inference_roundtrip(tmp_path):
    onnx_path = tmp_path / "roundtrip.onnx"

    # Create and export a real ONNX model with metadata.
    model = CNN(
        architecture="resnet18",
        classes=["c0", "c1"],
        sample_duration=1,
        preprocessor_cls=preprocessors.TorchSpectrogramPreprocessor,
        sample_rate=8000,
        arch_weights=None,
    )
    torch_onnx_model = model.save_onnx(onnx_path)
    assert isinstance(torch_onnx_model, torch.onnx.ONNXProgram)
    assert onnx_path.exists()

    # settings are read from the metadata stored in the file
    onnx_model = ONNXModel(onnx_path)
    assert onnx_model.sample_rate == 8000 and onnx_model.sample_duration == 1
    assert onnx_model.classes == ["c0", "c1"]

    scores = onnx_model.predict(["tests/audio/veryshort.wav"])
    assert scores.shape == (1, 2)
    assert scores.classes == ["c0", "c1"]
    assert np.isfinite(scores.values).all()


@needs_onnxscript
def test_from_spectrogram_classifier_similar_values():
    model = CNN(
        architecture="efficientnet_b0",
        classes=[0, 1, 2, 3],
        sample_duration=3,
        preprocessor_cls=preprocessors.TorchSpectrogramPreprocessor,
        sample_rate=32000,
        arch_weights=None,
    )
    om = ONNXModel.from_spectrogram_classifier(model)
    assert isinstance(om, ONNXModel)

    embs = model.embed(opso.birds_path)
    logits = model.predict(opso.birds_path)
    om_embs = om.embed(opso.birds_path)
    om_logits = om.predict(opso.birds_path)

    assert embs.shape == om_embs.shape
    assert logits.shape == om_logits.shape
    assert np.allclose(embs, om_embs.values, atol=1)  # sometimes differences ~0.3!
    assert np.allclose(
        logits, om_logits.values, atol=0.1
    )  # sometimes differences ~0.03


@needs_onnxscript
def test_train_head_on_exported_model_and_run_without_torch(tmp_path):
    """export a CNN, train a head on its embeddings, save, and reload the file"""
    import pandas as pd

    model = CNN(
        architecture="resnet18",
        classes=["c0", "c1"],
        sample_duration=1,
        preprocessor_cls=preprocessors.TorchSpectrogramPreprocessor,
        sample_rate=8000,
        arch_weights=None,
    )
    om = ONNXModel.from_spectrogram_classifier(model)
    clips = Clips.from_files(
        ["tests/audio/veryshort.wav"],
        clip_duration=om.sample_duration,
        overlap_fraction=0,
    )
    labels = pd.DataFrame(
        {"a": np.arange(len(clips)) % 2, "b": (np.arange(len(clips)) + 1) % 2},
        index=clips.to_index(),
    )
    om.fit_head(labels, labels, steps=5, hidden_layer_sizes=(8,))
    assert om.classes == ["a", "b"]
    scores = om.predict(clips)
    assert scores.shape == (len(clips), 2)

    path = tmp_path / "m"
    om.save(path)
    reloaded = ONNXModel.load(path)
    assert isinstance(reloaded, ONNXModel)
    np.testing.assert_allclose(reloaded.predict(clips).values, scores.values, rtol=1e-5)
