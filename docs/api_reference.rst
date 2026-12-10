API Reference
=============

These names are importable directly from ``opensoundscape`` (e.g. ``from opensoundscape import Audio``)
and form the **public API**: the stable entry points that the tutorials use. Everything else
is in the :doc:`advanced_api/index` (import explicitly) or private. See :doc:`api_stability`
for the stability guarantees of each tier.

.. currentmodule:: opensoundscape

Audio and spectrograms
----------------------

.. autoclass:: Audio
   :members:
   :show-inheritance:

.. autoclass:: Spectrogram
   :members:
   :show-inheritance:

.. autoclass:: MelSpectrogram
   :members:
   :show-inheritance:

.. autofunction:: ribbit

Models
------

.. autoclass:: SpectrogramClassifier
   :members:
   :show-inheritance:

.. autoclass:: CNN
   :members:
   :show-inheritance:

.. autofunction:: load_model

.. autoclass:: MLPClassifier
   :members:
   :show-inheritance:

.. autoclass:: SongSpace
   :members:
   :show-inheritance:

.. autoclass:: FrozenBackboneClassifier
   :members:
   :show-inheritance:

.. autoclass:: ONNXModel
   :members:
   :show-inheritance:

Preprocessing
-------------

.. autoclass:: SpectrogramPreprocessor
   :members:
   :show-inheritance:

.. autoclass:: AudioPreprocessor
   :members:
   :show-inheritance:

.. autoclass:: Action
   :members:
   :show-inheritance:

.. autofunction:: show_tensor

Annotations
-----------

.. autoclass:: BoxedAnnotations
   :members:
   :show-inheritance:

.. autoclass:: CategoricalLabels
   :members:
   :show-inheritance:

Visualization
-------------

.. autofunction:: inspect

.. autofunction:: explore_features

.. autofunction:: explore_histogram

Utilities and sample data
-------------------------

.. autofunction:: set_seed

- ``opensoundscape.birds``: a 10 second example recording of birds (an :class:`Audio` object).
- ``opensoundscape.birds_path``: ``pathlib.Path`` to the example recording bundled with OpenSoundscape.
