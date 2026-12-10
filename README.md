

# <img src="docs/_static/logo_short.svg" alt="logo" height="40"/> OpenSoundscape

[![CI](https://github.com/kitzeslab/opensoundscape/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/kitzeslab/opensoundscape/actions/workflows/ci.yml)
[![Documentation Status](https://readthedocs.org/projects/opensoundscape/badge/?version=latest)](http://opensoundscape.org/en/latest/?badge=latest)

OpenSoundscape (OPSO) is free and open source Python utility library analyzing bioacoustic data. 

OpenSoundscape includes utilities which can be strung together to create data analysis pipelines, including functions to:

* load and manipulate audio files
* create and manipulate spectrograms
* train deep learning models to recognize sounds
* run pre-trained CNNs to detect vocalizations
* tune pre-trained CNNs to custom classification tasks
* detect periodic vocalizations with RIBBIT
* load and manipulate Raven annotations
* estimate the location of sound sources from synchronized recordings


OpenSoundscape's documentation can be found on [OpenSoundscape.org](https://opensoundscape.org).

## Show me the code!

For examples of how to use OpenSoundscape, see the [Quick Start Guide](#quick-start-guide) below.

For full API documentation and tutorials on how to use OpenSoundscape to work with audio and spectrograms, train machine learning models, apply trained machine learning models to acoustic data, and detect periodic vocalizations using RIBBIT, see the [documentation](http://opensoundscape.org). The documentation separates the stable public API (names importable from `opensoundscape`, e.g. `from opensoundscape import Audio`) from the [advanced API](https://opensoundscape.org/en/latest/advanced_api/index.html) (modules you import explicitly, e.g. `opensoundscape.signal_processing`); see [API stability](https://opensoundscape.org/en/latest/api_stability.html).


## Contact & Citation

OpenSoundscape is developed and maintained by the [Kitzes Lab](http://www.kitzeslab.org/) at the University of Pittsburgh. It is currently in active development. If you find a bug, please [submit an issue](https://github.com/kitzeslab/opensoundscape/issues) on the GitHub repository. If you have another question about OpenSoundscape, please use the [OpenSoundscape Discussions board](https://github.com/kitzeslab/opensoundscape/discussions) or email Sam Lapp (`sam.lapp at pitt.edu`)


Suggested citation:

    Lapp, Sam; Rhinehart, Tessa; Freeland-Haynes, Louis; 
    Khilnani, Jatin; Syunkova, Alexandra; Kitzes, Justin. 
    “OpenSoundscape: An Open-Source Bioacoustics Analysis Package for Python.” 
    Methods in Ecology and Evolution 2023. https://doi.org/10.1111/2041-210X.14196.


## Quick Start Guide

A guide to the most commonly used features of OpenSoundscape.


### Installation

Details about installation are available on the OpenSoundscape documentation at [OpenSoundscape.org](https://opensoundscape.org). FAQs:

#### How do I install OpenSoundscape?

* Using [uv](https://docs.astral.sh/uv/getting-started/installation/) (recommended): create a virtual environment and install OpenSoundscape with `uv venv && uv pip install --upgrade opensoundscape`, or add it to a uv project with `uv add opensoundscape`.
* Alternatively, install OpenSoundscape via pip, preferably within a virtual environment: `pip install --upgrade opensoundscape`. 
* The default install is lightweight (audio, spectrograms, annotations, localization, RIBBIT). To train or run PyTorch models (`opso.CNN`, `opso.SpectrogramClassifier`, ...), install the machine learning extra: `pip install --upgrade "opensoundscape[ml]"` (or `uv add "opensoundscape[ml]"`). Other extras: `notebook` (Jupyter widgets and plots), `ribbit` (wavelet functions), `denoise`, `onnx`, `tflite`, `all`.
* To use OpenSoundscape in Jupyter Notebooks (e.g. for tutorials), follow the installation instructions for your operating system, then follow the "Jupyter" instructions.
* Contributors and advanced users can also use [uv](https://docs.astral.sh/uv/) to install OpenSoundscape using the "Contributor" instructions

#### Will OpenSoundscape work on my machine?

* OpenSoundscape can be installed on Windows, Mac, and Linux machines.
* For Windows users, we strongly recommend using WSL2 which facilitates happy coding
* We support Python 3.10, 3.11, 3.12, and 3.13 (but current github runners only test on Python 3.13)
* Most computer cluster users should follow the Linux installation instructions
* For older Macs (Intel chip), use this workaround since newer PyTorch versions are not found by pip (replace `NAME` with the desired name of your environment):

```
conda create -n NAME python=3.11
conda activate NAME
conda install pytorch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 -c conda-forge
pip install --upgrade opensoundscape
```

### Use Audio and Spectrogram classes to inspect audio data
```python
import opensoundscape as opso

#load an audio file and trim out a 5 second clip
my_audio = opso.Audio.from_file("/path/to/audio.wav")
clip_5s = my_audio.trim(0,5)

#create a spectrogram and plot it
my_spec = opso.Spectrogram.from_audio(clip_5s)
my_spec.plot()
```

#### Load audio starting at a real-world timestamp

When ARU recordings carry file header metadata with the recording start timestamp, OpenSoundscape can parse that information and use it to select an audio segment from a specific time.
```python
from datetime import datetime; import pytz

start_time = pytz.timezone('UTC').localize(datetime(2020,4,4,10,25))
audio_length = 5 #seconds  
path = '/path/to/audiomoth_file.WAV' #an AudioMoth recording

opso.Audio.from_file(path, 
    start_timestamp=start_time,
    duration=audio_length)
```

#### Generate an interactive grid of audio-spectrogram widgets
```python
opso.visualization.inspect(
    clip_df, # dataframe with (file,start_time,end_time) columns or index
    N=10,
    bandpass_range=(500, 10000),
    cell_width=180,
    cell_height=150,
)
```

### Load and use a pre-trained model from the Bioacoustics Model Zoo
The [Bioacoustics Model Zoo](https://github.com/kitzeslab/bioacoustics-model-zoo) hosts models in a repository that can be installed as a package and are compatible with OpenSoundscape. To install, use
`pip install --upgrade bioacoustics-model-zoo`

To install additional dependencies for specific models, use patterns like 

`pip install --upgrade bioacoustics-model-zoo[hawkears]`

Load up a model and apply it to your own audio files right away:

```python
import bioacoustics_model_zoo as bmz

#list available models
print(bmz.utils.list_models())

#generate class predictions and embedding vectors with HawkEars...
hawkears = bmz.HawkEars()
scores = hawkears.predict(files, batch_size=32) # specify batch_size when you have a GPU
embeddings = hawkears.embed(files)

#...or BirdNET...
# (you'll need ai-edge-litert in your environment, run `pip install bioacoustics-model-zoo[birdnet]`)
birdnet = bmz.BirdNET()
scores = birdnet.predict(files)
embeddings = birdnet.embed(files)

# or Perch V2
# `pip install bioacoustics-model-zoo[perch]` will install tensorflow and tensorflow-hub
perch2 = bmz.Perch2()
scores = perch2.predict(files)
embeddings = perch2.embed(files)
```

See the tutorial notebooks for examples of training and fine-tuning models from the model zoo with your own annotations. 

### Load a pre-trained CNN from a local file, and make predictions on long audio files
```python
from glob import glob

#get list of audio files
files = glob('./dir/*.WAV')

#generate predictions with a model
model = opso.load_model('/path/to/saved.model')
scores = model.predict(files)

#scores is a pd.dataframe with MultiIndex: file, start_time, end_time
#containing inference scores for each class and each audio window
```

### Train a CNN using audio files and Raven annotations 
```python
from sklearn.model_selection import train_test_split

# assume we have a list of raven annotation files and corresponding audio files
# load the annotations into OpenSoundscape
all_annotations = opso.BoxedAnnotations.from_raven_files(
    raven_file_paths,
    annotation_column='annotation',  # name of the Raven column containing labels
    audio_files=audio_file_paths,
)

# pick classes to train the model on. These should occur in the annotated data
class_list = ['IBWO','BLJA']

# split the labels into training and validation sets, by audio file
train, val = all_annotations.train_test_split(test_size=0.3)

# create labels for fixed-duration (2 second) clips
# applying the annotations where they overlap with the clips
train_df = train.clip_labels(
  clip_duration=2,
  clip_overlap=1.5, # allow overlapping clips to get different time slices
  min_label_overlap=0.25,
  class_subset=class_list
)
val_df = val.clip_labels(
  clip_duration=2,
  clip_overlap=0, # no overlap for evaluation samples
  min_label_overlap=0.25,
  class_subset=class_list
)

# create a CNN and train on the labeled data
model = opso.CNN(architecture='resnet18', sample_duration=2, classes=class_list, sample_rate=32000)

# train the model to recognize the classes of interest in audio data
model.train(train_df, val_df, steps=500, num_workers=8, batch_size=256)

# apply the model to new data
model.predict(audio_files, batch_size=256)
```

### Train a custom shallow classifier on BirdNET or Perch 2 embeddings

Make sure you've installed the model zoo in your Python environment:

`pip install --upgrade bioacoustics-model-zoo[birdnet]`

This snippet assumes you've organized your labeled data into two dataframes, for training and validation. Each dataframe has a multi-index of (file_path, start_time, end_time) defining audio clips and has one column for each class (e.g., species). Each row and column is 0 if the species is absent from that clip or 1 if it is present. 

```python
import bioacoustics_model_zoo as bmz

# load a model from the model zoo
model = bmz.BirdNET() #or bmz.Perch2()

# define classes for your custom classifier
model.change_classes(list(train_df.columns))

# fit the trainable PyTorch classifier on your labels
model.train(train_df, val_df, n_augmentation_variants=4, embedding_batch_size=64)

# run inference using your custom classifier on audio data
model.predict(audio_files)

# save and load customized models
model.save(save_path)
reloaded_model = bmz.BirdNET.load(save_path)
```
