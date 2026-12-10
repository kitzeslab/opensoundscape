"""Shared pytest configuration for the opensoundscape test suite.

Markers (registered in pyproject.toml):
    network      test is allowed to download from the internet (pretrained weights, URLs)
    multiprocess test spawns real worker processes (slow on macOS/Windows where "spawn" is used)
    gpu          test uses the default accelerator (cuda/mps) even if OPSO_TEST_FORCE_CPU=1

Select with e.g. ``pytest -m "not network and not multiprocess"``.
"""

import os
import urllib.request

import pytest

try:  # the core (audio, spectrograms, annotations) works without torch
    import torch
except ImportError:  # pragma: no cover
    torch = None


# test modules for the machine learning stack (`pip install opensoundscape[ml]`); they are not
# collected when torch is not installed, so the core can be tested in a lightweight environment
ML_TEST_MODULES = [
    "test_actions.py", "test_base_model.py", "test_cam.py", "test_cnn.py",
    "test_cnn_architectures.py", "test_dataloaders.py", "test_datasets.py",
    "test_export.py", "test_img_augment.py", "test_lightning.py", "test_logging.py",
    "test_loss.py", "test_ml_utils.py", "test_onnx_model.py", "test_preprocess_utils.py",
    "test_preprocessors.py", "test_safe_dataset.py", "test_serialization_compat.py",
    "test_shallow_classifier.py", "test_song_space.py",
]  # fmt: skip


def pytest_ignore_collect(collection_path, config):
    if torch is None and collection_path.name in ML_TEST_MODULES:
        return True
    return None


@pytest.fixture(autouse=True)
def _optionally_force_cpu_device(request, monkeypatch):
    """Set OPSO_TEST_FORCE_CPU=1 to run all models on the cpu, as on CI.

    CNN picks cuda/mps automatically if present; this makes a local run match
    cpu-only CI. Tests marked ``gpu`` always use the default accelerator.
    """
    if (
        torch is not None
        and os.environ.get("OPSO_TEST_FORCE_CPU")
        and (request.node.get_closest_marker("gpu") is None)
    ):
        from opensoundscape.ml import cnn

        monkeypatch.setattr(cnn, "_gpu_if_available", lambda: torch.device("cpu"))
    yield


@pytest.fixture(autouse=True)
def _block_network(request, monkeypatch):
    """Fail loudly if a test not marked ``network`` tries to download something.

    Guards against accidentally using pretrained weights (arch_weights="DEFAULT")
    or fetching URLs, which makes CI slow and flaky.
    """
    if request.node.get_closest_marker("network") is not None:
        yield
        return

    def _blocked(*args, **kwargs):
        raise RuntimeError(
            "Network access attempted in a test not marked @pytest.mark.network. "
            "Use arch_weights=None / weights=None, or mock the download."
        )

    if torch is not None:
        monkeypatch.setattr(torch.hub, "load_state_dict_from_url", _blocked)
    try:
        import torchvision.models._api as tv_api

        monkeypatch.setattr(tv_api, "load_state_dict_from_url", _blocked)
    except (ImportError, AttributeError):  # pragma: no cover
        pass
    monkeypatch.setattr(urllib.request, "urlopen", _blocked)
    yield
