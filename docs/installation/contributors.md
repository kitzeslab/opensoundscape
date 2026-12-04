# Contributors

Contributors and advanced users can use this workflow to install OpenSoundscape using [uv](https://docs.astral.sh/uv/). uv installation allows direct use of the most recent version of the code. This workflow allows advanced users to use the newest features in OpenSoundscape, and allows developers/contributors to build and test their contributions.

## uv installation

* Install [uv](https://docs.astral.sh/uv/getting-started/installation/)
* **Internal Contributors**: Clone this github repository to your machine:
`git clone https://github.com/kitzeslab/opensoundscape.git`
* **External Contributors**: Fork this github repository and clone the fork to your machine
* Ensure you are in the top-level directory of the clone
* Switch to the development branch of OpenSoundscape: `git checkout develop`
* Install OpenSoundscape and the development dependencies using `uv sync`. This creates a virtual environment in `.venv` (using a compatible Python version, downloading one if necessary) and installs OpenSoundscape in editable mode along with the exact dependency versions pinned in `uv.lock`, so that updated code in the repository can be imported without reinstallation.
  - To include optional dependencies, use `uv sync --extra all` (or specific extras such as `--extra viz`).
  - Run commands in the environment with `uv run`, e.g. `uv run pytest`, or activate it with `source .venv/bin/activate`.
  - To add or change a dependency, edit `pyproject.toml` and run `uv lock` (or use `uv add <package>` / `uv add --dev <package>`), and commit the updated `uv.lock`.
* Install the `ffmpeg` dependency. On a Mac, `ffmpeg` can be installed using Homebrew.
* Run the test suite to ensure that everything installed properly. From the top-level directory, run the command `uv run pytest`.

## Contribution workflow

### Contributing to code
Make contributions by editing the code in your repo. Create branches
for features by starting with the `develop` branch and then running
`git checkout -b feature_branch_name`. Once work is complete, push the new
branch to remote using `git push -u origin feature_branch_name`. To merge a
feature branch into the development branch, use the GitHub
web interface to create a merge or a pull request. Before opening a PR, do the following to
ensure the code is consistent with the rest of the package:
* Run the test suite using `uv run pytest` (see [Running tests](#running-tests) for faster options)
* Format the code with `black` style (from the top level of the repo): `uv run black .`

### Public, advanced and private API
OpenSoundscape has three API tiers (see [API stability](../api_stability)). New code defaults to **private**:
* Name new helper functions and modules with a leading underscore (e.g. `_utils.py`, `_helper()`) unless users should call them.
* Adding a name to `opensoundscape/__init__.py` / `__all__` (tier 1) is a deliberate, reviewed change: update `tests/test_public_api.py`, the [API Reference](../api_reference), and prefer using it in tutorials.
* A new public (non-underscore) module must be added to a page in `docs/advanced_api/` (enforced by `tests/test_docs_coverage.py`) and have a one-line module docstring.
* Tutorials and the README should use tier-1 names (`from opensoundscape import Audio`); import advanced names explicitly and label them as advanced.
* Moving or renaming a module that defines a class or function registered for saving models/preprocessors changes the saved paths: keep the old path working (see `tests/test_serialization_compat.py`).
* After changing public names, regenerate the inventory with `uv run python docs/generate_api_tiers.py`.

### Running tests

`uv run pytest` runs the whole suite (about 1.5 minutes on an Apple Silicon laptop). Some tests are
slow or need special resources, so they carry markers (registered in `pyproject.toml`) that let you
select or skip them:

| Marker | Meaning |
|---|---|
| `multiprocess` | spawns real worker processes (DataLoader or multiprocessing pool). Slow on macOS/Windows, where the `spawn` start method re-imports torch in each worker (about 9 s per test) |
| `network` | allowed to download from the internet (real pretrained weights, a URL) |
| `gpu` | always uses the default accelerator (cuda/mps), even when `OPSO_TEST_FORCE_CPU=1` |

Common workflows:

```bash
uv run pytest -m "not multiprocess"          # skip the slow worker-process tests
uv run pytest -m network                     # run only the tests that really download
uv run pytest -n auto                        # run in parallel with pytest-xdist
uv run pytest tests/test_cnn.py -k predict   # one file / name filter
uv run pytest --durations=15                 # report the 15 slowest tests
OPSO_TEST_FORCE_CPU=1 uv run pytest          # force cpu, as on CI
```

Notes:
* **Downloads are blocked by default.** A test that is not marked `network` fails with
  "Network access attempted" if it downloads pretrained weights or fetches a URL. In tests, create models
  with `arch_weights=None` (or `weights=None` for architecture functions), or mock the download.
* **Device.** By default tests use the available accelerator (cuda/mps), so local runs can catch
  accelerator-specific bugs. Set `OPSO_TEST_FORCE_CPU=1` to run everything on the cpu. CI (Ubuntu) has no GPU, so it
  runs on the cpu.
* **Temporary files.** Use pytest's `tmp_path` fixture rather than fixed paths in the repo, so tests are safe to run in parallel with `-n`.
* Shared fixtures, markers, and the download guard live in `tests/conftest.py`.

### Contributing to documentation

Build the documentation using `uv run sphinx-build docs docs/_build`

### Building a distribution

Build the source distribution and wheel with `uv build`; the results are written to `dist/`.
