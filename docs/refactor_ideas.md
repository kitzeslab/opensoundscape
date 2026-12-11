# Refactoring ideas log

A running list of ideas noticed while working on the lightweight-dependency refactor
([light_deps_progress.md](light_deps_progress.md)). Nothing here is committed to; entries range from concrete bugs to
broad speculation. Add dated entries; strike through or delete when addressed.

## Bugs / correctness (concrete)

- **Dangling console scripts:** `pyproject.toml` declares `opensoundscape = "opensoundscape.console:entrypoint"` and
  `build_docs = "opensoundscape.console:build_docs"`, but `opensoundscape/console.py` was deleted (commit `82d4d06`).
  The installed commands fail. Remove the entries or restore the module.
- **pandas 3 incompatibility in `BoxedAnnotations`:** string columns now hold `NaN` instead of `None`, so ~5 tests
  fail (`test_convert_labels*`, `test_subset`, `test_to_and_from_crowsetta`). We cap `pandas<3` in `pyproject.toml`
  for now; fix the NaN/None handling and lift the cap.
- **`test_to_raven_files` is not xdist-safe:** it writes `tests/raven_annots/audio_file.selections.txt`, a fixed path
  shared across workers (FileNotFoundError under `-n 4`). Use `tmp_path`.
- **`sample_data.birds` is a property evaluated at import:** `from .sample_data import birds` in `__init__` loads
  and decodes the audio file every time the package is imported. Make `opso.birds` lazy (module `__getattr__`).
- **`Audio` always casts to float32:** `Audio.from_file(..., dtype=np.float64)` returns float32 (the dtype is applied
  and then undone in `Audio.__init__`). Either honor dtype or drop the argument.
- **Uneven reads:** `load_samples` reads float64 and casts afterwards (to avoid soundfile issue #349 for mp3), doubling
  peak memory for long wav files. Read float32 directly for formats that support it.

## Dependencies and packaging

- ~~**Light inference module**~~ (done: `opensoundscape.inference`, see inference_design.md). Follow-ups: hoplite
  functions as free functions over any `.embed()` object, evaluation helpers for DataFrame scores, head-training
  augmentation variants, serializable `AudioFrontend` steps, and a deprecation/adapter story for BMZ.
- ~~**Drop torchaudio from `ml`**~~ (done, see light_deps_progress.md). Remaining from that area:
  `scipy_legacy_spectrogram` still imports torch and scikit-image at top level; pickled models containing torchaudio
  transform objects still need torchaudio to unpickle.
- **Lazy wandb / tqdm in `ml`:** `ml/cnn.py` imports `_logging` (wandb, 55 MB) eagerly. Import on first use.
- **Own `train_test_split`** (numpy shuffle + optional stratify) so `BoxedAnnotations.train_test_split` needs no
  scikit-learn. Consider whether `metrics` could use a small numpy implementation for common metrics.
- **Drop `joblib`** (used only in `localization/spatial_event.py`) in favor of `concurrent.futures`; drop `pytz` from
  `data_selection` in favor of `zoneinfo` (aru-metadata-parser still requires pytz).
- Add a `crowsetta` extra (currently an undeclared optional dependency) and document extras on an install page.
- Consider a `[project.optional-dependencies] dev` split so docs/test tooling is separate from runtime extras.

## Performance

- **STFT oversubscription:** `_dsp.power_spectrogram` enables multi-threaded FFTs only above 2**22 elements to avoid
  oversubscribing cores in DataLoader workers; revisit with a benchmark and maybe an env var / argument.
- **STFT speed on short clips** is ~15-25% slower than torch (fixed overhead). Options: reuse `scipy.fft` plans,
  `scipy.signal.ShortTimeFFT`, or avoid the `frames * window` temporary.
- **`Spectrogram.spectrogram` recomputes `10*log10(power + 1e-10)` on every access;** cache it or make the dB
  conversion explicit.
- **Import time is now dominated by pandas and matplotlib (~1 s).** `visualization.py` and `spectrogram.py` import
  `matplotlib.pyplot` at module level; lazy pyplot imports would help `import opensoundscape` and DataLoader worker
  startup.
- Chunk the other full-spectrogram operations (`Spectrogram.to_image` of long spectrograms, `plot`) and add a
  `Spectrogram.from_file` streaming path for multi-hour recordings.

## API / design

- A `Spectrogram.from_samples(samples, sample_rate, ...)` constructor would make the numerical core usable without
  creating `Audio` objects.
- `Spectrogram` stores only `power_spectrogram`; a `float16` / dB-int8 storage option could shrink memory further.
- Decide whether to keep `window_fn` / `wkwargs` (torchaudio-style) long term or deprecate in favor of `window=`.
- Audio-reading fallback: with librosa no longer required, decide whether to document ffmpeg/audioread decoding as an
  explicit option (`opensoundscape[librosa]`) or to implement a small ffmpeg subprocess fallback.
- Public-API docs: add an "extras and optional dependencies" section to `docs/api_stability.md`.

## Testing / CI

- `tests/test_public_api.py` spends ~65 s because each subprocess imports torch; with lazy ML names most of those
  checks could run in the core environment and be much faster.
- Run notebook CI (`tutorial_notebooks.yml`) with the `ml` extra only for notebooks that need it, and add a core-only
  notebook job for the audio/spectrogram/annotation tutorials.
- Add a benchmark script under `scripts/` (parity and 1-hour speed tests were ad hoc) and optionally a CI smoke check
  for memory use of long-audio spectrograms.

## Added during the inference work

- Split `preprocess.actions` (imports torch at module level) into an audio-only core and a torch part, so the
  `Action`/preprocessor machinery (`AudioPreprocessor`, `AudioClipLoader`, `AudioTrim`) could back `AudioFrontend`
  instead of duplicating its steps.
- `SpectrogramClassifier` is a 3000-line class mixing preprocessing, dataloading, training, evaluation, CAMs,
  hoplite, and ONNX export. Candidate split: a small prediction/embedding core shared with `FrozenBackboneClassifier`,
  training as a separate object, hoplite/evaluation as free functions.
- `FrozenBackboneClassifier.fit_head` embeds with the frozen backbone once; support cached embeddings and an
  `n_augmentation_variants` option (BMZ had one), and an `MLPClassifier`-free head interface (any callable).
- `.opso` bundles embed the backbone file; consider an option to reference external model paths for very large
  backbones, and a hash/version check for the backbone file.
- Import time: measure and track it in CI (modules loaded, bytes read, `-X importtime` top 10) rather than wall time, which
  varies 2 to 5x between identical runs. Remaining core costs are pandas, matplotlib and scipy; lazy `pyplot` in
  `spectrogram.py` / `visualization.py` is the next cheap win. In `ml`, `tqdm.autonotebook` triggers IPython/ipywidgets imports.
- The zoo's `Perch2ONNX` (and any subclass of the old `ONNXModel`) breaks with the new light `ONNXModel`; consider a deprecated
  compatibility shim (`SpectrogramClassifier`-style `.preprocessor` property) if downstream breakage matters.

## Added during M1

- **TorchMetrics is too tightly integrated** (maintainer note). Metrics are wrapped in `torchmetrics.MetricCollection` objects owned
  by the model and rebuilt whenever classes change (which is why zoo subclasses needed private hooks), and the structure follows
  TorchMetrics' update/compute/reset design more than what the package needs. Plan: simple numpy functions (`metrics.py` already has
  most: per-class average precision, ROC AUC, confusion counts) computed from `Scores` and labels, with an optional thin adapter to
  TorchMetrics for users who want it. This removes metric state from the model, simplifies `TrainingRun` (M4), and makes evaluation
  work without torch. Add to M4 scope.
- `BoxedAnnotations` keeps pandas internally for now: in v1 it is replaced by `Events` (M6), so rewriting its internals on arrays
  would be throw-away work. The hot path (`labels_on_index`) already uses the array kernel, and `to_events()` / `from_events()` convert.
- `BoxedAnnotations.from_raven_files` ignored a user-supplied `column_mapping_dict` (the dict was overwritten before being merged);
  fixed when the reader moved to `integrations/raven.py`.
- Missing labels: pandas 3 stores `None` as `NaN` in string columns. `Events` uses integer label ids with an explicit "no label"
  code, so it avoids the ambiguity; `BoxedAnnotations.subset` now treats `None` and `NaN` the same.
