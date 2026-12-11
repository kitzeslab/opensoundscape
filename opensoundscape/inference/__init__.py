"""Inference with frozen models, without PyTorch (advanced API namespace; provisional)

Provisional: this package is planned to be replaced by `opensoundscape.models` in 1.0 (see docs/v1_architecture.md).

A `FrozenBackboneClassifier` runs a frozen *backbone* (an ONNX or TFLite / LiteRT model, or any
Python function) on audio clips, returning embeddings and class scores as DataFrames. A small
classification *head* can be trained on the embeddings (`fit_head`, which needs PyTorch) and is
then evaluated with numpy, so trained models can be deployed with a light install:

```python
from opensoundscape.inference import ONNXModel

model = ONNXModel("model.onnx")
scores = model.predict(["recording.wav"])
```

Components:
 - `FrozenBackboneClassifier`: backbone + audio front end + optional head; predict, embed, run,
   fit_head, save, load
 - `ONNXModel`, `LiteRTModel`: convenience classes for ONNX and TFLite files
 - `ONNXBackbone`, `LiteRTBackbone`, `CallableBackbone`, `Backbone`: the frozen model
   (`register_backbone_type` registers custom backbones so models can be saved and loaded)
 - `MLPHead`: numpy classification head (convertible to and from `MLPClassifier`)
 - `AudioFrontend`: loads, resamples, and pads/trims audio clips
"""

from opensoundscape.inference.backbones import (
    BACKBONE_TYPES,
    Backbone,
    CallableBackbone,
    LiteRTBackbone,
    ONNXBackbone,
    register_backbone_type,
)
from opensoundscape.inference.frontend import AudioFrontend
from opensoundscape.inference.heads import MLPHead
from opensoundscape.inference.model import (
    FrozenBackboneClassifier,
    LiteRTModel,
    ONNXModel,
)

__all__ = [
    "FrozenBackboneClassifier",
    "ONNXModel",
    "LiteRTModel",
    "Backbone",
    "ONNXBackbone",
    "LiteRTBackbone",
    "CallableBackbone",
    "register_backbone_type",
    "MLPHead",
    "AudioFrontend",
]
