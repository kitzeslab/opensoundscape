"""Tests for the public / advanced / private API tiers (issue #1260)

Behavior that depends on which modules are already imported is checked in fresh
subprocesses, since pytest itself imports most of the package.
"""

import importlib.util
import subprocess
import sys

import pytest

import opensoundscape as opso

needs_ml = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="requires the machine learning extra: pip install opensoundscape[ml]",
)

TIER1 = [
    "Audio", "Spectrogram", "MelSpectrogram", "SpectrogramClassifier", "CNN",
    "load_model", "MLPClassifier", "SongSpace", "FrozenBackboneClassifier",
    "ONNXModel", "Action",
    "SpectrogramPreprocessor", "AudioPreprocessor", "BoxedAnnotations",
    "CategoricalLabels", "set_seed", "show_tensor", "birds", "birds_path",
    "inspect", "explore_features", "explore_histogram", "ribbit", "__version__",
]  # fmt: skip


def _run(code):
    """run code in a fresh interpreter with warnings shown; return stderr"""
    r = subprocess.run(
        [sys.executable, "-W", "always::DeprecationWarning", "-c", code],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    return r.stderr


def test_tier1_all_is_exactly_the_documented_list():
    assert sorted(opso.__all__) == sorted(TIER1)


@pytest.mark.parametrize(
    "name",
    [pytest.param(n, marks=needs_ml) if n in opso._LAZY_ML_NAMES else n for n in TIER1],
)
def test_tier1_names_resolve(name):
    assert hasattr(opso, name)


def test_dir_lists_tier1_and_namespaces_only():
    assert set(dir(opso)) == set(TIER1) | {
        "annotations", "inference", "ml", "preprocess", "localization",
    }  # fmt: skip


@needs_ml
def test_namespaces_do_not_warn():
    err = _run(
        "import opensoundscape as o; o.ml.cnn; o.preprocess.actions;"
        "o.localization.SpatialEvent; o.annotations.BoxedAnnotations"
    )
    assert "DeprecationWarning" not in err


@pytest.mark.parametrize(
    "name",
    [
        "LightningSpectrogramModule", "AudioFileDataset", "AudioSample",
        "show_tensor_grid", "annotate", "SpatialEvent", "SynchronizedRecorderArray",
    ],
)  # fmt: skip
@needs_ml
def test_demoted_names_still_work_with_one_warning(name):
    err = _run(f"from opensoundscape import {name}")
    assert err.count("DeprecationWarning") == 1
    assert f"opensoundscape.{name}" in err


@needs_ml
def test_import_module_via_from_import_does_not_warn():
    err = _run(
        "from opensoundscape import data_selection, metrics, signal_processing as sp"
    )
    assert "DeprecationWarning" not in err


@pytest.mark.parametrize(
    "old,new",
    [
        ("opensoundscape.ml.base_model", "opensoundscape.ml._base_model"),
        ("opensoundscape.ml.safe_dataset", "opensoundscape.ml._safe_dataset"),
        ("opensoundscape.preprocess.io", "opensoundscape.preprocess._io"),
        ("opensoundscape.logging", "opensoundscape._logging"),
    ],
)
@needs_ml
def test_old_module_paths_alias_private_modules(old, new):
    err = _run(
        f"import importlib, sys; m = importlib.import_module('{old}');"
        f"assert m is importlib.import_module('{new}'); assert sys.modules['{old}'] is m"
    )
    assert "DeprecationWarning" in err


def test_moved_helper_names_forward_with_warning():
    err = _run(
        "from opensoundscape.preprocess import utils, _utils;"
        "assert utils.get_args is _utils.get_args"
    )
    assert "DeprecationWarning" in err


@needs_ml
def test_import_has_no_global_sharing_strategy_side_effect():
    import torch.multiprocessing as tm

    default = tm.get_all_sharing_strategies()  # noqa: F841 (documenting intent)
    out = subprocess.run(
        [
            sys.executable, "-c",
            "import torch.multiprocessing as m; before = m.get_sharing_strategy();"
            "import opensoundscape, opensoundscape.ml.cnn;"
            "assert m.get_sharing_strategy() == before; print('ok')",
        ],
        capture_output=True,
        text=True,
    )  # fmt: skip
    assert out.stdout.strip() == "ok", out.stderr


@needs_ml
def test_dataloader_creation_sets_sharing_strategy():
    import torch.multiprocessing as tm

    from opensoundscape.ml._utils import _set_sharing_strategy

    _set_sharing_strategy()
    assert tm.get_sharing_strategy() == "file_system"


def _type_checking_names(module):
    """Names imported inside the `if TYPE_CHECKING:` block of a module's source"""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(module))
    names = set()
    for node in tree.body:
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.dump(node.test):
            for stmt in node.body:
                for alias in stmt.names:
                    names.add(alias.asname or alias.name)
    return names


@needs_ml
def test_type_checking_blocks_match_lazy_names():
    """static-analysis imports (for IDE autocomplete) must mirror the lazy names"""
    import opensoundscape.ml as ml
    import opensoundscape.preprocess as preprocess

    assert _type_checking_names(opso) == set(opso._NAMESPACES) | set(
        opso._LAZY_ML_NAMES
    )
    for mod in (ml, preprocess):
        assert _type_checking_names(mod) == set(mod._EXPORTS) | set(mod._SUBMODULES)


def test_ribbit_is_top_level_function_and_old_module_path_still_imports():
    err = _run(
        "import opensoundscape as o, types;"
        "from opensoundscape import signal_processing as sp;"
        "assert o.ribbit is sp.ribbit;"
        "from opensoundscape.ribbit import calculate_pulse_score as c;"
        "import opensoundscape.ribbit;"
        "assert c is sp.calculate_pulse_score;"
        "assert callable(o.ribbit) and not isinstance(o.ribbit, types.ModuleType)"
    )
    assert "opensoundscape.ribbit.calculate_pulse_score" in err
    assert "DeprecationWarning" in err
