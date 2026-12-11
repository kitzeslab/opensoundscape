Integrations (adapters)
=======================

Adapters between OpenSoundscape's core data types and external packages or file formats. Each module
imports its external package lazily; the core package never imports from here at import time
(see ``docs/v1_architecture.md`` in the repository). ``BoxedAnnotations.from_raven_files``,
``to_raven_files``, ``from_crowsetta`` and ``to_crowsetta`` call these functions.

These modules are part of the **advanced API**: import them explicitly (see :doc:`../api_stability`).

opensoundscape.integrations
---------------------------

.. automodule:: opensoundscape.integrations

opensoundscape.integrations.raven
---------------------------------

.. automodule:: opensoundscape.integrations.raven
   :members:

opensoundscape.integrations.crowsetta
-------------------------------------

.. automodule:: opensoundscape.integrations.crowsetta
   :members:
