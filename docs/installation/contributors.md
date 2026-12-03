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
* Run the test suite using `uv run pytest`
* Format the code with `black` style (from the top level of the repo): `uv run black .`

### Contributing to documentation

Build the documentation using `uv run sphinx-build docs docs/_build`

### Building a distribution

Build the source distribution and wheel with `uv build`; the results are written to `dist/`.
