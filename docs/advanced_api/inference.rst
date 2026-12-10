Inference with frozen models
============================

Run frozen backbones (ONNX or TFLite / LiteRT models, or any Python function) on audio and train
classification heads on their embeddings, without PyTorch for inference. The namespace
``opensoundscape.inference`` re-exports the classes below; see the module docstring for an overview.

These modules are part of the **advanced API**: import them explicitly (see :doc:`../api_stability`).

opensoundscape.inference
------------------------

.. automodule:: opensoundscape.inference

opensoundscape.inference.model
------------------------------

.. automodule:: opensoundscape.inference.model
   :members:
   :show-inheritance:

opensoundscape.inference.backbones
----------------------------------

.. automodule:: opensoundscape.inference.backbones
   :members:
   :show-inheritance:

opensoundscape.inference.heads
------------------------------

.. automodule:: opensoundscape.inference.heads
   :members:
   :show-inheritance:

opensoundscape.inference.frontend
---------------------------------

.. automodule:: opensoundscape.inference.frontend
   :members:
   :show-inheritance:

