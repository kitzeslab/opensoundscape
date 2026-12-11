"""Models that map audio to named outputs (advanced API namespace; provisional)

A model takes audio and returns a dictionary of named outputs, each a `Scores` or `Features`
container (see `opensoundscape.data`). `FrozenModel` runs a frozen *backbone* (an ONNX or
TFLite / LiteRT model, or any Python function) and can hold trained classification *heads*; it
needs only numpy, so trained models run with a light install:

```python
from opensoundscape.models import ONNXModel

model = ONNXModel("model.onnx")
scores = model.predict(["recording.wav"])      # a Scores object
scores.to_pandas()                             # a DataFrame
```

Components:
 - `FrozenModel`: backbone + audio preprocessor + named heads; run, predict, embed, fit_head,
   save, load. `ONNXModel` and `LiteRTModel` are convenience classes for ONNX and TFLite files
 - `Backbone` and its subclasses `ONNXBackbone`, `LiteRTBackbone`, `CallableBackbone`: the
   frozen model (`register_backbone` registers custom ones so models can be saved and loaded)
 - `MLPHead`: numpy classification head, convertible to and from `MLPClassifier`
 - `ModelInfo`, `OutputSpec`: what audio a model takes and what each output is
 - `save_model` / `load_model` (also `FrozenModel.save` / `.load`): the model package, a folder
 - audio loading uses a `Preprocessor` from `opensoundscape.preprocess.pipeline` (needs no torch)
"""

from opensoundscape.models.backends import (
    BACKBONE_KINDS,
    Backbone,
    CallableBackbone,
    LiteRTBackbone,
    ONNXBackbone,
    register_backbone,
)
from opensoundscape.models.frozen import (
    FrozenModel,
    LiteRTModel,
    ONNXModel,
    embed_onnx_metadata,
)
from opensoundscape.models.heads import MLPHead
from opensoundscape.models.info import ModelInfo, OutputSpec
from opensoundscape.models.package import load_model, save_model

__all__ = [
    "FrozenModel",
    "ONNXModel",
    "LiteRTModel",
    "Backbone",
    "ONNXBackbone",
    "LiteRTBackbone",
    "CallableBackbone",
    "register_backbone",
    "MLPHead",
    "ModelInfo",
    "OutputSpec",
    "load_model",
    "save_model",
    "embed_onnx_metadata",
]
