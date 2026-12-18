# Changelog

All notable changes to OpenSoundscape are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Entries for v0.13.2 and earlier were backfilled (in condensed form) from the
[GitHub releases](https://github.com/kitzeslab/opensoundscape/releases); see those pages for
complete notes and lists of merged pull requests.

## Unreleased

### Added

- Generic model logging through `BaseLogger`, `FileLogger`, and `WandBLogger`.
  Configure `CNN.logger` or `LightningSpectrogramModule.model_logger` to record
  messages, metrics, configuration, and supported sample tables.

### Fixed

- Preserve relative audio paths, W&B history ordering, and logger state after
  interrupted training. Preserve user hooks when saving and cleaning up models.
- Keep logger metric frequency independent of training evaluation frequency.
- Require W&B 0.17.2 or later for compatibility with NumPy 2.

## [v0.13.5]

### Changed

- **Behavior change:** handling of audio samples that fail to preprocess:
  - `SafeAudioDataloader` now drops failed samples by default and tops up batches with
    subsequent samples. Code that iterates over the dataloader does not need to handle
    failed samples, but must not assume that the Nth sample is the Nth row of the dataset's
    `label_df` (instead, use `sample.key`). Use `SafeAudioDataloader(..., keep_invalid_samples=True)` to receive failed samples (with `.data=None`).
    Because failed samples are dropped while loading, `len(dataloader)` can overestimate the
    number of batches (it counts batches of the full dataset): it is an upper bound, so progress
    bars may end early. With `keep_invalid_samples=True`, the number of batches is exactly `len(dataloader)`.
  - `predict_dataloader()` previously defaulted to `invalid_sample_behavior="placeholder"`, which kept
    a row for every sample by substituting a zero-valued placeholder for samples that failed to preprocess.
    There are no placeholders now: iterating the dataloader skips failed samples, and
    `invalid_sample_behavior="placeholder"` (deprecated) behaves like the new default. To keep one item
    per sample, use `keep_invalid_samples=True` (invalid samples have `.data=None`). `predict()` and `embed()`
    still return one row per sample, with `nan` for failed samples.
  - `predict()` and `embed()` still return one row per sample, with `nan` for failed samples.
    Training drops failed samples, rather than replacing them with other samples.
    `generate_samples()` and `generate_cams()` omit them.
  - The invalid samples returned by `predict(return_invalid_samples=True)` and saved to
    `invalid_samples_log` now have an `error` column.
- `AudioFileDataset` has a new argument, `raise_errors`. If False, returns failed samples with
  `.data=None`.

### Deprecated

- `SafeAudioDataloader` argument `invalid_sample_behavior`: use `raise_errors`
- `dataloader.dataset.dataset`: use `dataloader.dataset`, which is now an `AudioFileDataset`
- `annotations.find_overlapping_idxs_in_clip_df()`: will be removed in v0.14.0. Use
  `BoxedAnnotations.clip_labels()` or `BoxedAnnotations.labels_on_index()`

### Removed

- `opensoundscape.ml.safe_dataset.SafeDataset`. `dataloader.dataset.report()` is now
  `dataloader.report()`, and `AudioSample.is_alternative` is no longer set.

### Fixed

- Samples that failed to preprocess could receive scores from a copy of another sample's audio,
  in models whose preprocessors do not produce a Tensor.
- Prediction no longer raises an error if the first sample (for each dataloader worker) fails
  to preprocess.
- Samples that fail to preprocess are no longer inserted to a Hoplite database, or used to compute
  validation metrics, fit classifiers on embeddings, or search for similar samples.
- Invalid samples are now reported when using `num_workers>0`.
- A custom `collate_fn` of `SafeAudioDataloader` is kept when Lightning re-creates the dataloader (e.g. when it replaces the sampler for multi-device training).
- `predict_with_trainer()` ignored the arguments for clip overlap and augmentation, raising an
  error when using overlapping clips.
- `BoxedAnnotations.labels_on_index()` (and so `clip_labels()`) was extremely slow for large annotation tables: for each annotation it scanned
  the whole clip table, so time grew with annotations x clips (about 75 s for 96,000 clips and 32,000 annotations). It now matches annotations
  to clips file by file with numpy and scales linearly: the same 96,000 clips take 0.02 s, and 1.2 million clips with 400,000 annotations take 0.25 s.
  Results are identical to the previous implementation (checked on randomized inputs for every `return_type` and option), except that duplicate class names in
  `class_subset` now raise a `ValueError`, and annotations whose end time is before the start time no longer raise an `AssertionError` (they never label a clip).
  `warn_no_annotations=True` is also much faster.

## [v0.13.4]

>Note: v0.13.3 was yanked from PyPI because its distributables were broken due to a gitignored module. It was otherwise equivalent to v0.13.4.

### Fixed

- `localization_algorithms.gillette_localize` returned incorrect locations in all cases
  because the range-difference term of the right-hand side was not squared
  ([#1296](https://github.com/kitzeslab/opensoundscape/issues/1296)).
  Localization with `algorithm="gillette"` should be re-run on any results obtained
  with earlier versions.
- `localization_algorithms.least_squares_localize` often stopped early, far from the solution
  (up to ~58% of noise-free trials with the source outside the array), because the optimizer's
  tolerances were applied to residuals measured in seconds. We now pass the optimizer residual*speed_of_sound to avoid numerical underflow.
- `localization_algorithms.lorentz_ip` now raises a `ValueError` for vectors of the wrong length,
  rather than returning the exception object.
- Loading a saved model no longer downloads default torch weights unnecessarily.

### Changed

- **Behavior change:** `soundfinder_localize` now defaults to `pseudo=False`
  (selecting the solution by sum-of-squares discrepancy). The previous default,
  `pseudo=True`, chose the wrong one of the two candidate solutions in many cases
  unless the reference receiver was the closest receiver to the sound source, because it assumes
  a pseudorange error near zero, which is not true when TDOAs are relative to a reference receiver.
  Pass `pseudo=True` to restore the previous behavior.
- `gillette_localize` requires at least `dim+2` receivers (4 for 2D, 5 for 3D); with fewer it
  raises a `ValueError`. `localization_algorithms.localize` now warns and returns `None` in this
  case, so such events are treated as unlocalized. Other algorithms still support `dim+1` receivers.
- `least_squares_localize` now starts the optimization from the Gillette solution when there are at
  least `dim+2` receivers (and from the receiver centroid otherwise), which avoids many
  local minima.

### Documentation

- Added timezone-aware localization examples and clarified timezone documentation.
- Documented defaults and return shape in `soundfinder_localize`.

### Development

- Migrated project management to `uv`; re-enabled macOS CI; faster test suite.
- Added tests for localization algorithms: exact recovery across geometries, reference receivers,
  coordinate offsets and 2D/3D; error bounds under timing noise; and behavior at `dim+1` receivers.

## [v0.13.2] - 2026-06-30

### Fixed

- Re-added `ipython` to package dependencies; it is imported in `audio.py` but was missing
  from the v0.13.1 dependency list, breaking installation.

## [v0.13.1] - 2026-06-27

### Fixed

- Bug fixes and small updates since v0.13.0.

## [v0.13.0] - 2026-05-03

### Added

- ONNX export (`CNN.save_onnx()`) and inference (`opensoundscape.ml.onnx_model.ONNXModel` with
  `.predict()` and `.embed()`). Exporting requires `TorchSpectrogramPreprocessor`.
- Visualization tools (`opensoundscape.visualization`) for displaying interactive
  audio-spectrogram widgets in a grid, optionally with labeling buttons.
- `opensoundscape.SongSpace` class for transfer learning and active/agile learning, backed by a
  Perch-Hoplite embedding database.
- Audio operators for concatenating, adding gain, looping, slicing, and splitting audio.

### Changed

>[!WARNING]  
> **Behavior change:** new default spectrogram creation using torchaudio; spectrograms and preprocessing *produce different values than in earlier versions*. Use `scip_legacy_spectrogram` to retain the previous behavior. Models saved with earlier versions load with the appropriate legacy preprocessing.

- **Behavior change:** new default training settings (e.g. AdamW optimizer, cosine annealing
  learning rate schedule with linear warmup), and training is step-based rather than epoch-based.
- Refactored ML classes for shared code and simple subclassing (e.g. TensorFlow and ONNX wrappers
  only need `__init__` and `batch_forward`).
- Improved `MLPClassifier` saving.

### Fixed

- Replaced global warning reset with a `catch_warnings` context.
- Receiver arrays are standardized after removing bad receivers.
- `FutureWarning` from positional Series indexing in `make_clip_df`.

## [v0.12.1] - 2025-07-30

### Fixed

- Minor bug fixes, including Google Colab integration.

### Documentation

- Documentation improvements.

## [v0.12.0] - 2025-03-05

### Added

- `audio_root` argument for `CNN.predict()`, `CNN.train()` and similar functions, allowing  relative audio paths in annotation and output files.
- `opso.birds` (10 s Audio of Pennsylvania bird song) and `opso.birds_path`.
- `Audio.save()` accepts `bitrate_mode` and `compression_level` for mp3/opus.
- Interactive display of preprocessors and their parameters in notebooks.
- `BoxedAnnotations.from_raven_files` accepts a list of options for the annotation column name.
- `BoxedAnnotations.train_test_split`.
- Automatic mixed precision enabled on `mps`.

### Changed

- **Breaking:** removed the `bioacoustics_model_zoo` module; install the
  [bioacoustics-model-zoo](https://github.com/kitzeslab/bioacoustics-model-zoo) package instead.
- `data_selection.resample` retains all-0 rows.
- Reduced default random gain reduction in `AudioAugmentationPreprocessor`.

### Fixed

- GradCAM plotting no longer produces over-saturated white pixels.

## [v0.11.0] - 2024-10-08

Supports Python 3.9-3.12.

### Added

- Training with Lightning (`opensoundscape.ml.lightning.LightningSpectrogramModule`).
- `CNN.change_classes()`, `CNN.freeze_feature_extractor()`, `CNN.classifier` property, and
  `intermediate_layers`/`avgpool_intermediates` arguments for `CNN.__call__`.
- `embed()` method for CNN and other classifiers, with the same API as `.predict()`.
- Training the classification heads of BirdNET and Perch from the model zoo; transfer learning
  tools for shallow classifiers on pre-trained embeddings.
- `CategoricalLabels` sparse label class; `BoxedAnnotations.clip_labels()` can return it.
- Automatic mixed-precision training (`model.use_amp=True`).
- Localization: AudioMoth GPS synchronization tools, review of TDOA/cross-correlation alignment,
  `PositionEstimate` class, least-squares algorithm, and timestamp support in `SpatialEvent` and
  `SynchronizedRecorderArray`.
- Audio: `Audio.reduce_noise()`, `MultiChannelAudio`, `Audio.trim_with_timestamps()`, and public
  `load_metadata()`.
- Preprocessing: save/load Preprocessors and Actions to json/yaml/dict; saved models include the
  full preprocessing pipeline; PCEN preprocessor; audio-domain augmentations (`random_wrap_audio`,
  `audio_time_mask`, `audio_random_gain`, `audio_add_noise`).
- Crowsetta integration (`BoxedAnnotations.to_crowsetta` / `from_crowsetta`).
- Flexible specification of clip overlap; `kHz` argument and improved labels in `Spectrogram.plot()`;
  kwargs for `Spectrogram.from_audio`.

### Changed

- **Breaking:** `BoxedAnnotations.one_hot_clip_labels` renamed `clip_labels` and requires the
  annotation column name or position.
- **Breaking:** `localization.py` refactored into a sub-package.
- **Breaking:** `SpatialEvent.estimate_position()` returns a `PositionEstimate` rather than
  modifying the event in place.
- **Breaking:** `Action.go()` replaced by `Action.__call__()`.
- **Breaking:** annotation column name/id is now one required parameter when loading Raven files.
- `CNN` is now an alias for the refactored `SpectrogramClassifier`; optimizer and learning rate
  scheduler are configured via `.optimizer_params` and `.lr_scheduler_params`.
- Only internal pytorch architectures are used.

### Fixed

- Localization bug (#930), `FutureWarning`s from preprocessing and pandas, and issues with
  overlap fractions (#945).
- Labels outside the range [0, 1] are now detected.
- `speed_of_sound` attribute is used consistently in localization methods.

## [v0.10.2] - 2024-06-18

Bug fixes and new features, with no breaking changes. Released from a `release_0_10_2` branch
because `develop` already contained breaking changes planned for v0.11.0.

### Added

- "Classifiers 101" model training tutorial in the documentation.
- Preprocessing time profiling: `preprocessor.forward(sample, profile=True)` stores per-action
  runtimes in `sample.runtime`.
- `opensoundscape.utils.set_seed()` sets `torch`, `numpy` and `random` seeds.

### Fixed

- Spectrum estimation (#947), pandas `FutureWarning` (#924), and improved `AudioTrim` action.

## [v0.10.1] - 2023-10-26

### Added

- `Audio.trim_samples()` trims by sample positions rather than time.
- Top-level imports for `SpatialEvent` and `SynchronizedRecorderArray`.

### Changed

- **Breaking:** `BoxedAnnotations` attribute `raven_files` renamed `annotation_files`, and column
  `"raven_file"` renamed `"annotation_file"`.
- Refactored the `SpectrogramToTensor` action.

### Fixed

- Preprocessing in v0.10.0 produced `np.nan` values (and so `nan` CNN outputs); samples are again
  clipped to a decibel range (default [-100, -20]) (#881, #872).

## [v0.10.0] - 2023-10-16

### Added

- Pre-trained models (BirdNET, Google Perch) via the
  [Bioacoustics Model Zoo](https://github.com/kitzeslab/bioacoustics-model-zoo); support for
  TensorFlow Hub model inference.
- Updated acoustic `localization` module (still beta), with parallelization and a tutorial notebook.
- wandb logging of GradCAM visualizations during `CNN.predict()` and per-class AUC during
  `CNN.train()`.
- Automatic use of Apple Silicon GPU (`mps`) by `CNN`.
- `criterion_fn` for overlay (mixup) augmentation, to overlay only a subset of samples.
- `Audio.lowpass()` and `Audio.highpass()`.
- `opensoundscape.ml.utils.collate_audio_samples_to_tensors()` and "Orientation for PyTorch users"
  documentation.
- Tutorials runnable on Google Colab; source links in docs.

### Changed

- Improved `Spectrogram` and `MelSpectrogram` behavior, resolving `-inf` values and clipping to a
  finite range (#794, #793).
- Refactored `safe_dataset` (#672).

### Fixed

- `Audio.from_url` `AxisError` (#837), keeping `raven_file` with `keep_extra_column` (#769),
  POSIX path handling (#840), bug in local ScoreCAM, and CAMs moved to CPU (#768).

## [v0.9.1] - 2023-06-22

### Changed

- The `taxa` module moved to a [separate repository](https://github.com/kitzeslab/name_conversions).
- The `aru` module removed; now the separate package
  [aru_metadata_parser](https://pypi.org/project/aru-metadata-parser/) (a dependency).
- Refactored `Audio.extend`.

### Fixed

- Localization: corrected cross-correlation in `gcc` (#723).
- Increased tolerance of "Audio too short" warning; `AudioSample` repr error (#727); metadata
  parsing (#745); `KeyError` on missing artist field; `predict()` with an empty sample list;
  Python 3.10 test failures; various `BoxedAnnotations` issues.

## [v0.9.0] - 2023-04-28

### Added

- `localization` module for localizing sounds from time-synchronized recorders.
- Class activation mapping (GradCAM variants, guided backpropagation) via the `cam` module or
  `CNN.generate_cams()`.
- `BoxedAnnotations` supports loading, saving and manipulating labels for many audio files
  (including Raven txt files).
- `Audio.show_widget()`, `.dBFS`, `.rms`, `.from_url()`, `.normalize()`, `.apply_gain()`.
- `CNN.save_torch_dict()` and `.from_torch_dict()` for loading across versions.
- wandb `watch` during `CNN.train()`.

### Changed

- Default resample type is `soxr_hq`.
- Refactored modules; a warning is raised when loading a model from an older version.
- Audio methods retain metadata (#679).

## [v0.8.0] - 2023-01-12

### Added

- Weights and Biases logging of training and prediction progress, including top-scoring samples.
- Writing mp3 files (soundfile 0.11).
- Training CNNs on long audio files without splitting into clips; training on a dataframe of
  clip labels.
- `Audio.noise`, `Audio.silence`, `Audio.normalize`, `.rms`, `.dBFS`; Audio mix and concat.
- Top-level imports of common classes (e.g. `from opensoundscape import Audio, Spectrogram, CNN`).
- `raise_errors=True` for `train()`/`predict()` and `preprocessor.forward(..., trace=True)` for
  debugging preprocessing.
- `audio_random_gain` and `audio_add_noise` augmentations; EfficientNet architecture.
- JSON comment-string metadata support.

### Changed

- **Breaking:** `Audio.duration` (and several `Spectrogram` attributes) are properties rather
  than methods.
- **Breaking:** `CNN.predict()` returns only the score dataframe (optionally also invalid samples).
  Use `predict_multi_target_labels` or `predict_single_target_labels` from `metrics` to get 0/1
  outputs.
- Some argument names and orders changed; `use_pretrained` deprecated; default list arguments
  changed to tuples.
- Single-class classification uses one output node (#636).

### Fixed

- mps logit not implemented (#563), mono channel loading bug (#614), and others.

## [v0.7.1] - 2022-09-21

### Added

- Parsing metadata from AudioMoth firmware through 1.8.1 and SongMeter Micros;
  `Audio.from_file` stores it in `.metadata` unless `metadata=False`.
- `Audio.save()` writes metadata.
- Scaling option for `Spectrogram` and `MelSpectrogram`.
- Resampling with replacement.

### Changed

- ResNets with pre-trained weights and a non-3 number of input channels average `conv1` weights
  over the input channels.
- Dependencies updated to allow Python 3.9 environments.

### Fixed

- `Spectrogram` losing properties on out-of-place methods (#513), loading of `ResampleLoss` CNN
  models, final clip handling (#531), and metrics issues (#507).

## [v0.7.0] - 2022-05-26

### Added

- Load specific channels of a multi-channel audio file.
- Extract audio from AudioMoth files by real-world timestamp.
- More flexible `Spectrogram.from_audio` parameters and flexible validation step and metrics
  in training.

### Changed

- **Breaking:** simplified CNN/PyTorch model training and prediction; preprocessing is part of the
  CNN class so all parameters are bundled with the saved object.
- Refreshed tutorials; mp3s in tutorials changed to wav.

## [v0.6.2] - 2022-03-25

Minor updates and bug fixes, without breaking API changes.

### Fixed

- CUDA issue (#438), pandas dependency (#447), metadata parsing (#457), lstsq (#453).
- `make_clip_df` handles a single filepath string.

### Documentation

- Documentation fixes (#420, #433, #439, #443, #445, #462).

## [v0.6.1] - 2021-12-20

### Added

- Models are saved and loaded as the entire object (`model.save()`, `cnn.load_model()`); models
  from earlier versions load with `load_outdated_model`.
- `offset` and `duration` arguments of `Audio.from_file()` to load part of a file.
- Predicting on clips of long audio files without splitting them first
  (`ClipLoadingSpectrogramPreprocessor`).
- Quick-start examples on the GitHub homepage; `Audio.split_and_save`.
- `model.device` accepts specific devices such as `cuda:1`; models can be created from an
  architecture name string; models and architectures can be loaded without downloading
  pretrained weights.
- Top-level `import opensoundscape`.

### Changed

- `Resnet18Multiclass` and `Resnet18Binary` refactored as subclasses of `PytorchModel`.

## [v0.6.0] - 2021-11-29

### Added

- `annotations` module (replaces `raven` module) for manipulating annotations such as those from
  Raven.
- `signal` module, including Ruffed Grouse drumming detection.
- Predicting with CNNs on long audio files without splitting them first.
- `Audio.from_file` loads metadata into `.metadata` (e.g. AudioMoth timestamp and temperature).
- `audiomoth` module for parsing AudioMoth metadata and file names.
- Per-class thresholds for binary predictions; continuing model training.

### Changed

- **Breaking:** removed the `species_table.py` and `commands` modules.
- Dependencies unpinned; adds pywavelets.

## [v0.5.0] - 2021-06-22

### Added

- Training multi-class models.
- Customizable CNN parameters (learning rate and schedule, weight decay, pretrained weights,
  freezing the feature extractor), architectures (ResNet18, Inception v3, general `PytorchModel`),
  and preprocessing pipelines.
- Notebooks documenting the new API.

### Changed

- **Breaking:** major API refactor.

## [v0.4.7] - 2021-04-16

Release without notes.

[Unreleased]: https://github.com/kitzeslab/opensoundscape/compare/v0.13.3...HEAD
[v0.13.3]: https://github.com/kitzeslab/opensoundscape/compare/v0.13.2...v0.13.3
[v0.13.2]: https://github.com/kitzeslab/opensoundscape/compare/v0.13.1...v0.13.2
[v0.13.1]: https://github.com/kitzeslab/opensoundscape/compare/v0.13.0...v0.13.1
[v0.13.0]: https://github.com/kitzeslab/opensoundscape/compare/v0.12.1...v0.13.0
[v0.12.1]: https://github.com/kitzeslab/opensoundscape/compare/v0.12.0...v0.12.1
[v0.12.0]: https://github.com/kitzeslab/opensoundscape/compare/v0.11.0...v0.12.0
[v0.11.0]: https://github.com/kitzeslab/opensoundscape/compare/v0.10.2...v0.11.0
[v0.10.2]: https://github.com/kitzeslab/opensoundscape/compare/v0.10.1...v0.10.2
[v0.10.1]: https://github.com/kitzeslab/opensoundscape/compare/v0.10.0...v0.10.1
[v0.10.0]: https://github.com/kitzeslab/opensoundscape/compare/v0.9.1...v0.10.0
[v0.9.1]: https://github.com/kitzeslab/opensoundscape/compare/v0.9.0...v0.9.1
[v0.9.0]: https://github.com/kitzeslab/opensoundscape/compare/v0.8.0...v0.9.0
[v0.8.0]: https://github.com/kitzeslab/opensoundscape/compare/v0.7.1...v0.8.0
[v0.7.1]: https://github.com/kitzeslab/opensoundscape/compare/v0.7.0...v0.7.1
[v0.7.0]: https://github.com/kitzeslab/opensoundscape/compare/v0.6.2...v0.7.0
[v0.6.2]: https://github.com/kitzeslab/opensoundscape/compare/v0.6.1...v0.6.2
[v0.6.1]: https://github.com/kitzeslab/opensoundscape/compare/v0.6.0...v0.6.1
[v0.6.0]: https://github.com/kitzeslab/opensoundscape/compare/v0.5.0...v0.6.0
[v0.5.0]: https://github.com/kitzeslab/opensoundscape/compare/v0.4.7...v0.5.0
[v0.4.7]: https://github.com/kitzeslab/opensoundscape/releases/tag/v0.4.7
