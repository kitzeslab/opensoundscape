# Mac and Linux

OpenSoundscape can be installed on Mac and Linux machines with Python >=3.10 using the pip command `pip install --upgrade opensoundscape`. We strongly recommend installing OpenSoundscape in a virtual environment to prevent dependency conflicts.

The default install is lightweight and covers audio, spectrograms, annotations, localization, and RIBBIT. To train or run machine learning models (PyTorch), install the `ml` extra instead: `pip install --upgrade "opensoundscape[ml]"`. Other optional extras are `notebook`, `ribbit`, `denoise`, `onnx`, `tflite`, and `all`.

Below are instructions for installation with three package managers:
* `uv`: a fast Python package and environment manager that can also download Python for you (recommended)
* `conda`: Python and package management through Anaconda, a package manager popular among scientific programmers
* `venv`: Python's included virtual environment manager, `venv`

Feel free to use another virtual environment manager (e.g. `virtualenvwrapper`) if desired.

## Installation via `uv`

* Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if you don't already have it: `curl -LsSf https://astral.sh/uv/install.sh | sh` (or `brew install uv` on Mac)
* Create a virtual environment (uv downloads a compatible Python if needed): `uv venv --python 3.12 ~/opensoundscape-env`
* Activate the environment: `source ~/opensoundscape-env/bin/activate`
* Install opensoundscape: `uv pip install --upgrade opensoundscape`
* Deactivate the environment when you're done using it: `deactivate`

Alternatively, to manage OpenSoundscape as a dependency of a uv project, run `uv init` followed by `uv add opensoundscape` in your project directory, and run code with `uv run`.

Intel-chip Macs: newer PyTorch versions are not available via pip for Intel Macs; see the conda instructions below.

## Installation via Anaconda

* Install Anaconda if you don't already have it.
   * Download the installer [here](https://www.anaconda.com/products/individual), or
   * follow the [installation instructions](https://docs.anaconda.com/anaconda/install/) for your operating system.
* Create a Python (>=3.10) conda environment for opensoundscape: `conda create --name opensoundscape pip python=3.10` (you can leave out the requirement of python 3.10, just make sure you have at least python 3.10)
* Activate the environment: `conda activate opensoundscape`
* Install opensoundscape using pip: `pip install --upgrade opensoundscape`
* Deactivate the environment when you're done using it: `conda deactivate`

### Intel-chip Macs (not Apple Silicon)

You may need to install pytorch from conda-forge since newer versions are not visible to pip. Run these lines in the terminal, replacing `NAME` with the desired name of your environment:

```
conda create -n NAME python=3.11
conda activate NAME
conda install pytorch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 -c conda-forge
pip install --upgrade opensoundscape
```

## Installation via `venv`

Download Python (>=3.10) from [this website](https://www.python.org/downloads/).

Run the following commands in your bash terminal:
* Check that you have installed Python >=3.10: `python3 --version`
* Change directories to where you wish to store the environment: `cd [path for environments folder]`
    * Tip:  You can use this folder to store virtual environments for other projects as well, so put it somewhere that makes sense for you, e.g. in your home directory.
* Make a directory for virtual environments and `cd` into it: `mkdir .venv && cd .venv`
* Create an environment called `opensoundscape` in the directory: `python3 -m venv opensoundscape`
* Activate/use the environment: `source opensoundscape/bin/activate`
* Install OpenSoundscape in the environment: `pip install --upgrade opensoundscape`
* Once you are done with OpenSoundscape, deactivate the environment: `deactivate`
* To use the environment again, you will have to refer to absolute path of the virtual environments folder. For instance, if I were on a Mac and created `.venv` inside a directory `/Users/MyFiles/Code` I would activate the virtual environment using: `source /Users/MyFiles/Code/.venv/opensoundscape/bin/activate`

For some of our functions, you may need a version of `ffmpeg >= 0.4.1`. On Mac machines, `ffmpeg` can be installed via `brew`.
