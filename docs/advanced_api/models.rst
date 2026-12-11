Models
======

Models map audio to named outputs (``Scores`` and ``Features`` containers). ``FrozenModel`` runs a frozen
backbone (an ONNX or TFLite / LiteRT model, or any Python function) and holds trained classification heads,
without PyTorch for inference. Models are saved as a folder (see ``docs/v1_architecture.md`` section 7).
The namespace ``opensoundscape.models`` re-exports the classes below; see the module docstring for an overview.

These modules are part of the **advanced API**: import them explicitly (see :doc:`../api_stability`).

opensoundscape.models
---------------------

.. automodule:: opensoundscape.models

opensoundscape.models.frozen
----------------------------

.. automodule:: opensoundscape.models.frozen
   :members:
   :show-inheritance:

opensoundscape.models.backends
------------------------------

.. automodule:: opensoundscape.models.backends
   :members:
   :show-inheritance:

opensoundscape.models.heads
---------------------------

.. automodule:: opensoundscape.models.heads
   :members:
   :show-inheritance:

opensoundscape.models.info
--------------------------

.. automodule:: opensoundscape.models.info
   :members:
   :show-inheritance:

opensoundscape.models.package
-----------------------------

.. automodule:: opensoundscape.models.package
   :members:
