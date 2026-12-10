"""Generate serialization back-compat fixtures.

Run this ONLY with a release you want future versions to remain compatible with
(it was first run on v0.13.2 code). Commit the outputs; tests/test_serialization_compat.py
loads them with the current code. Do not regenerate to "fix" a failing test: a failure means
a saved model/preprocessor from an older release no longer loads.

    python tests/fixtures/compat/generate_fixtures.py
"""

import json
from pathlib import Path

import opensoundscape as opso
from opensoundscape import SpectrogramClassifier
from opensoundscape.preprocess.preprocessors import SpectrogramPreprocessor

out = Path(__file__).parent
classes = ["a", "b"]

m = SpectrogramClassifier(
    architecture="squeezenet1_0",
    classes=classes,
    sample_duration=2.0,
    sample_rate=22050,
    arch_weights=None,  # random init; avoids downloading pretrained weights
    device="cpu",
)
m.save(out / f"model_v{opso.__version__}.model", pickle=False)
m.save(out / f"model_v{opso.__version__}_pickled.model", pickle=True)

pre = SpectrogramPreprocessor(sample_duration=2.0, sample_rate=22050)
pre.save_json(out / f"preprocessor_v{opso.__version__}.json")

# a legacy-spectrogram preprocessor (exercises scipy_legacy_spectrogram paths)
pre_legacy = SpectrogramPreprocessor(
    sample_duration=2.0, sample_rate=22050, use_legacy_spectrogram=True
)
pre_legacy.save_json(out / f"preprocessor_legacy_spectrogram_v{opso.__version__}.json")

# ground truth for sanity checks
(out / f"expected_v{opso.__version__}.json").write_text(
    json.dumps(
        {
            "classes": classes,
            "pipeline_keys": list(pre.pipeline.index),
            "pipeline_classes": [
                type(a).__module__ + "." + type(a).__qualname__
                for a in pre.pipeline.values
            ],
        },
        indent=2,
    )
)
