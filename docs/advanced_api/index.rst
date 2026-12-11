Advanced API
============

The advanced API consists of modules you import explicitly, for example
``from opensoundscape.signal_processing import ...``, plus the namespaces
``opensoundscape.data``, ``opensoundscape.integrations``, ``opensoundscape.inference``, ``opensoundscape.ml``, ``opensoundscape.preprocess``, ``opensoundscape.localization`` and
``opensoundscape.annotations``. Names defined in these modules (and not starting with an
underscore) can change in a minor release; see :doc:`../api_stability`. The most commonly
used names are available at the top level and documented in the :doc:`../api_reference`.

.. toctree::
   :maxdepth: 1

   audio_spectrograms
   annotations_data
   data
   integrations
   inference
   ml
   preprocessing
   localization
   utilities
