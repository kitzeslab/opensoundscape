# Contributors

Contributors and advanced users can use this workflow to install OpenSoundscape using [uv](https://docs.astral.sh/uv/). uv installation allows direct use of the most recent version of the code. This workflow allows advanced users to use the newest features in OpenSoundscape, and allows developers/contributors to build and test their contributions.

## Development environment: uv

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
* install pre-commit hooks (black formatting): `uv run pre-commit install`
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
uv run scripts/run_tutorials.sh              # run all tutorial notebooks & report failures
uv run scripts/run_tutorials.sh -u           # run notebooks & update their contents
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

Documentation is built with sphinx and read the docs, and is hosted at opensoundscape.org. 
Build the documentation using `uv run sphinx-build docs docs/_build`

### Building a distribution

Build the source distribution and wheel with `uv build`; the results are written to `dist/`.

## Release protocol

Releases are made by maintainers. Releases are built from `master`, which is protected: changes reach it only through an approved pull request from `develop`. Pushing a version tag makes GitHub Actions build and test the package and draft a GitHub release; publishing that draft uploads the package to PyPI (see `.github/workflows/release.yml`). Do not build or upload release files by hand. Throughout, `X.Y.Z` stands for the new version number.

### Before the release (on `develop`)

If an error appears at any point before the release is tagged, fix it in `develop` and restart from the step that failed (or from the top, if the fix was substantial).

1. **Update version numbers.** Run `python scripts/bump_version.py X.Y.Z` (add `--dry-run` to preview) and push to GitHub.

> The version is defined in a single place, `__version__` in `opensoundscape/__init__.py`; `pyproject.toml` (via hatch) and `docs/conf.py` read it from there. The script sets `__version__` and also updates the pinned `opensoundscape==X.Y.Z` install line in the Colab cell of each tutorial notebook in `docs/tutorials/`. The pin is exact because otherwise pip can silently install an older release when the latest conflicts with the pinned dependencies. Do not use find/replace-all on the whole project: `uv.lock` contains version numbers of other packages that must not be changed. If you add a new place where the version is hardcoded, extend the script rather than editing it by hand.

2. **Update the lock file.** Run `uv lock` (use `uv lock --upgrade` to also refresh dependency versions), then `uv sync --extra all` to confirm that the environment installs from the lock file. Commit the updated `uv.lock`.
3. **Update authors and citation.** Check the author list and copyright in `docs/conf.py` and `pyproject.toml`, and the suggested citation in `README.md`.
4. **Update the changelog.** Make sure `CHANGELOG.md` has a `## [vX.Y.Z]` section describing the release, and update the version links at the bottom of the file. You will copy this section into the GitHub release.
5. **Re-run the tutorial notebooks.** On `develop`, `uv run scripts/run_tutorials.sh -u` runs all notebooks, reports any failures, and replaces the output cells with updated content for all notebooks that succeeded. Alternatively, run via the github CI by manually triggering the workflow Action. Resolve any errors, then commit and push the notebooks.
6. **Check the documentation.** Documentation should build automatically on readthedocs on pushes to develop. 
   1. Check that both the Tutorials and the API pages look right. 
   2. Open the build page, choose "view raw", and search for "exception": the docs can build and pass even when errors occurred
   3. If you see "No module named x" errors, add the missing packages to the `autodoc_mock_imports` list in `docs/conf.py` and rebuild.
   4. If you changed the URL of any page, add a redirect: log into the kitzeslab Read the Docs account and go to OpenSoundscape > Admin > Redirects, then add a Page Redirect. For example, if the tutorial `docs/tutorials/old_tutorial.ipynb` was renamed to `new_tutorial.ipynb`, redirect `/tutorials/old_tutorial.html` to `/tutorials/new_tutorial.html` (note the `.html`, not `.ipynb`, extension).
7. **Check that CI passes on `develop`.** CI builds the wheel, installs it, and runs the test suite against it, which catches packaging errors such as a module missing from the wheel.

### Release part 1: merge `develop` into `master`

1. Create a pull request from `develop` into `master`.
2. Wait for the docs build and CI to pass on the pull request.
3. Request review from another team member. `master` is protected, so the PR cannot be merged without approval.
4. Second team member: review and, if ready, approve the pull request.
5. First team member: merge `develop` into `master`.
6. Wait for the docs build and CI to pass on `master`.

### Release part 2: tag and draft the release

1. Tag the merge commit on `master` and push the tag. The tag is the version number with a leading `v`:

```bash
git checkout master && git pull
git tag vX.Y.Z
git push origin vX.Y.Z
```

2. Wait for the "Release" workflow to finish in the repository's Actions tab. It checks that the tag is on `master` and matches `__version__`, builds the package, and tests the wheel. If everything passes, it creates a draft release with the wheel and source distribution attached.

If the workflow fails, or you find a problem with the draft, nothing is public yet. Delete the draft release (if there is one) and the tag, fix the problem through `develop` and a pull request, then tag again:

```bash
git push --delete origin vX.Y.Z
git tag -d vX.Y.Z
```

> Create the release by pushing a tag, not with GitHub's "Draft a new release" button: a release made by hand has no files attached, so it cannot be uploaded to PyPI.

### Release part 3: publish

1. Open the draft on the [GitHub releases page](https://github.com/kitzeslab/opensoundscape/releases) and edit its description. Paste in this version's section of `CHANGELOG.md` above the automatically generated list of pull requests. Leave the tag and the attached files unchanged.
2. Click "Publish release". **This uploads the attached files to PyPI and cannot be undone**: PyPI never allows a version's files to be replaced, so fixing a mistake after this point requires a new version number.
3. Wait for the "Release" workflow to finish. If the upload fails, fix the cause and choose "Re-run failed jobs" in the Actions tab.
4. Check the published package from outside the repository (otherwise Python imports the local code). It can take a few minutes for a new version to become available.

```bash
cd ~ && uv run --isolated --no-project --refresh --with opensoundscape==X.Y.Z python -c "import opensoundscape; print(opensoundscape.__version__)"
```

If a published version turns out to be broken, [yank it on PyPI](https://docs.pypi.org/project-management/yanking/) so that `pip` no longer installs it by default, and release a fixed version.

### Clean-up

Merge `master` into `develop`, so that `develop` is not listed as being "one commit behind" `master`. As long as nobody committed to `master` directly, the two branches are identical except for the merge commit from the PR.

### One-time PyPI setup

This only needs to be done once for the project, not by each maintainer. The release workflow uploads to PyPI by [trusted publishing](https://docs.pypi.org/trusted-publishers/), so no API tokens are needed.

1. On GitHub, go to Settings > Environments and create an environment named `pypi`. Under "Deployment branches and tags", allow only tags matching `v*`. Optionally, add required reviewers, who must then approve each upload.
2. On PyPI, log into the project-managing account, open the Publishing settings of the `opensoundscape` project, and add a GitHub trusted publisher with owner `kitzeslab`, repository `opensoundscape`, workflow `release.yml`, and environment `pypi`.
3. After the first successful release, delete any old PyPI API tokens for the project.
