"""Every public module must appear in the Advanced API docs (or be explicitly excluded)

A "public" module is any module under `opensoundscape/` where no part of the dotted
path starts with an underscore. Adding a new public module without documenting it fails
this test; make the module private (underscore) or add it to docs/advanced_api/*.rst.
"""

import pkgutil
import re
from pathlib import Path

import opensoundscape

DOCS = Path(__file__).parent.parent / "docs"

# public-looking modules that are deliberately not in the Advanced API docs:
# deprecated forwarding paths to private modules, and legacy code kept for old saved files
EXCLUDED = {
    "opensoundscape.logging",
    "opensoundscape.ml.base_model",
    "opensoundscape.ml.safe_dataset",
    "opensoundscape.preprocess.io",
    "opensoundscape.scipy_legacy_spectrogram",
    "opensoundscape.sample_data",  # only the example data objects `birds`, `birds_path`
}

# namespace packages are described in the intro of the page of their submodules
NAMESPACES = {
    "opensoundscape.ml",
    "opensoundscape.preprocess",
    "opensoundscape.localization",
}


def public_modules():
    for info in pkgutil.walk_packages(opensoundscape.__path__, "opensoundscape."):
        if any(part.startswith("_") for part in info.name.split(".")):
            continue
        yield info.name


def documented_modules():
    found = set()
    for rst in (DOCS / "advanced_api").glob("*.rst"):
        found |= set(re.findall(r"^\.\. automodule:: (\S+)", rst.read_text(), re.M))
    return found


def test_public_modules_are_documented():
    missing = set(public_modules()) - documented_modules() - EXCLUDED - NAMESPACES
    assert not missing, (
        f"public modules missing from docs/advanced_api/*.rst: {sorted(missing)}. "
        "Document them, make them private (underscore), or add to EXCLUDED."
    )


def test_documented_modules_exist():
    stale = documented_modules() - set(public_modules())
    assert (
        not stale
    ), f"docs/advanced_api references modules that do not exist: {sorted(stale)}"


def test_api_tiers_inventory_is_current():
    """docs/api_tiers.md is generated; fail if tier 1 listing drifted"""
    text = (DOCS / "api_tiers.md").read_text()
    for name in opensoundscape.__all__:
        assert (
            f"`{name}`" in text
        ), f"{name} missing; run python docs/generate_api_tiers.py"
