# Lightweight-dependency refactor: working doc (branch `light_deps`, off `public_api`)

Companion to [api_migration_progress.md](api_migration_progress.md). **Update this file after every meaningful step.**
High-level, user-facing notes belong in `CHANGELOG.md`; other refactoring ideas go in [refactor_ideas.md](refactor_ideas.md).
Last updated: 2026-12-10.

## Goal

`pip install opensoundscape` / `uv add opensoundscape` should be a light install that supports audio, spectrograms,
annotations, localization and RIBBIT without torch, torchaudio, librosa, numba, scikit-learn, wandb or IPython.
Machine learning (`opensoundscape[ml]`) and other heavy features become opt-in extras. Longer term: run exported
models (ONNX / TFLite) with a light dependency stack.

## Strategy

1. **Replace, don't wrap.** The heavy packages were used for a handful of well-defined numerical routines, so those
   were reimplemented in a private module, `opensoundscape/_dsp.py`, using only numpy, scipy, soundfile and soxr.
2. **Match numerics, then prove it.** Each routine reproduces the old behavior (parity tests against torchaudio /
   torch / librosa that auto-skip when those are absent) and was benchmarked on short and 1-hour audio.
3. **Make everything else lazy.** Optional imports (IPython, ipywidgets, plotly, noisereduce, pywt, sklearn, torch for
   `return_type="torch"` and `set_seed`) happen inside the function that needs them, with an error message that names the
   extra to install. Top-level ML names (`opso.CNN`, ...) are lazy via PEP 562 `__getattr__`.
4. **Guard it in CI.** `tests/test_light_install.py` runs the core workflow in subprocesses that block imports of
   every heavy package; a core-only CI job runs the suite in an environment without the `ml` extra.
5. **Fall back, don't break.** Where librosa did something exotic (audioread decoding, non-soxr `res_type`, unusual
   `pcen` arguments), we use librosa lazily if it is installed.

## Status

| Item | State |
|---|---|
| `_dsp.py`: STFT, mel, PCEN, resize, resample, load, duration | DONE |
| `Spectrogram` / `MelSpectrogram` / `to_image` / `pcen` without torch, torchaudio, librosa | DONE |
| `Audio` load / resample / from_url / from_bytesio without librosa; IPython and noisereduce lazy | DONE |
| `utils`, `signal_processing.gcc`, `metrics` without torch; `set_seed` torch optional | DONE |
| Lazy: pywt, matplotlib.pyplot in signal_processing; IPython/ipywidgets/plotly in visualization; sklearn in annotations | DONE |
| Top-level `__init__` lazy for ML names with helpful ImportError | DONE |
| `pyproject.toml` extras (`ml`, `notebook`, `ribbit`, `denoise`, `librosa`, `onnx`, `tflite`, ...), `uv.lock` regenerated | DONE |
| Parity tests `tests/test_dsp.py`; light-install tests `tests/test_light_install.py` | DONE (80 tests) |
| Tests run without torch (conftest skips ML modules, per-test `importorskip`) | DONE |
| CHANGELOG entry | DONE |
| Full suite in dev env | DONE: 1010 passed (1009 + docs-coverage fix); torch-free env with onnx/onnxruntime: 502 passed, 122 skipped. Core-only env (no torch): 480 passed, 119 skipped, 1 xdist-only flake (see ideas log) |
| CI: core-only job | TODO |
| README / install docs: describe extras | TODO |
| Light inference: `opensoundscape.inference` (backbones, `MLPHead`, `AudioFrontend`, `FrozenBackboneClassifier`, `ONNXModel`, `LiteRTModel`); design in [inference_design.md](inference_design.md); `tests/test_inference.py` (21), `tests/test_onnx_model.py`, no-torch test in `test_light_install.py` | DONE; `LiteRTBackbone` and a custom BirdNET backbone also verified on real Perch v2 / BirdNET .tflite files and ONNX Perch (see inference_design.md, `docs/examples/bmz_light_models.py`) |
| Remove torchaudio from `ml`: `actions.TorchSpectrogram` / `MelScale` / `TorchAmplitudeToDB`, legacy JSON aliases, `tests/test_torch_transforms.py` (34 tests) | DONE (commit following `4d137f8`) |

## Implemented changes

- **New** `opensoundscape/_dsp.py` (private): `power_spectrogram` (chunked STFT, optional per-chunk `transform`),
  `get_window`, `mel_filterbank`, `mel_frequencies`, `pcen`, `resize_bilinear`, `resample`, `to_mono`,
  `load_samples`, `get_duration`.
- `spectrogram.py`: no torch / torchaudio / librosa imports. New `window=` argument; `window_fn` / `wkwargs` kept for
  compatibility; other kwargs raise `TypeError`. `MelSpectrogram` applies the filterbank per chunk, so the full
  linear spectrogram is never materialized. `to_image` resizes in numpy; `return_type="torch"` imports torch lazily.
- `audio.py`: librosa calls replaced with `_dsp`; IPython and noisereduce imported on use.
- `signal_processing.py`: `gcc` uses `scipy.fft` (still float32, as before); pywt and pyplot imported on use.
  Finding: RIBBIT itself never needed PyWavelets; only the cwt functions do.
- `metrics.py`: `predict_*_labels` use numpy (torch tensors still accepted and returned); module requires sklearn.
- `annotations.py`: sklearn only imported in `train_test_split`; fixed `labels_on_index` for pandas 3
  (class list instead of a pandas array).
- `utils.py`: `make_clip_df` uses `soundfile` durations; `set_seed` seeds torch only if installed.
- `visualization.py`: optional deps imported through `_require()`.
- `__init__.py`: `_LAZY_ML_NAMES` + `_import_ml` (helpful `ImportError`).
- `pyproject.toml`: new core dependency list (adds `soxr`, `pytz`; drops `librosa`, `torch*`, `numba`, `llvmlite`,
  `scikit-learn`, `scikit-image`, `wandb`, `lightning`, `tqdm`, `ipython`, `noisereduce`, `pywavelets`,
  `huggingface_hub`, `Deprecated`); `pandas>=1.3,<3` (see ideas log).
- **torchaudio removal** (`preprocess/actions.py`, `preprocessors.py`): `TorchSpectrogram` (`torch.stft`, same
  arguments as torchaudio's), `MelScale` (buffer built with `_dsp.mel_filterbank`, same `fb` and `n_stft` attribute),
  `TorchAmplitudeToDB`; `deserialize_transform` maps `torchaudio.transforms*` class paths from old JSON to these
  (dropping parameters they do not take). Parity vs torchaudio: identical outputs (`torch.testing.assert_close`)
  for the spectrogram and dB transforms, `fb` within 1e-5 for mel (float32 vs float64 construction). torchaudio stays
  in the `dev` dependency group only to run the parity tests.
- Behavior differences to be aware of: audio shorter than one window raises `ValueError` (was a torch error); a negative
  `offset` reads only the part of the window that exists, and an offset past the end gives 0 samples (previously decided
  by librosa's audioread fallback); missing files raise `FileNotFoundError` directly.

## Parity (vs. previous torch / torchaudio / librosa implementations)

Max error relative to the largest value, on `birds_10s.wav` and random data (checked by `tests/test_dsp.py`):

| Routine | Compared with | Result |
|---|---|---|
| STFT power spectrogram (several window/hop/fft_size) | `torchaudio.transforms.Spectrogram` | ~1e-7 (float32 rounding) |
| Mel filterbank (htk/slaney, norm none/slaney) | `torchaudio.functional.melscale_fbanks` | <= 6e-6 |
| `mel_frequencies` | `librosa.filters.mel_frequencies` | exact |
| PCEN (defaults and custom) | `librosa.pcen` | ~3e-16 |
| Bilinear resize | `F.interpolate(align_corners=False)` | <= 4e-5 |
| Resample (`soxr_*`) | `librosa.resample` | bit-identical (same length, ceil convention) |
| Load (wav, mp3, mono / multichannel, offset / duration, with resampling) | `librosa.load` | bit-identical |
| `get_duration` | `librosa.get_duration` | identical |
| `gcc` (phat, cc) | previous torch float32 version | ~1e-7, same lag |

Chunked and unchunked STFTs agree to float32 rounding (not bit-identical, because FFT batching changes rounding).

## Measured speed and memory

Apple silicon laptop, 10 cores, warm file cache. 10 s clip = `birds_10s.wav`; 1 h = synthetic 32 kHz float32 (460 MB).
Speedup = old time / new time.

| Operation | Old | New | Speedup | Peak memory old -> new |
|---|---|---|---|---|
| STFT, 10 s, 512/256 | 0.6 ms | 0.7 ms | 0.84x | n/a |
| STFT, 1 h | 0.52 s | 0.26 s naive / 0.29 s chunked | 1.8-2x | 5.3 GB -> 3.3 GB naive / **1.3 GB chunked** |
| Mel spectrogram, 1 h | 0.43 s | 0.18 s | 2.4x | 5.4 GB -> **0.8 GB** |
| PCEN, 10 min of spectrogram | 0.72 s | 0.30 s | 2.4x | 1.56 GB -> 1.47 GB |
| Resample 32 -> 22.05 kHz, 1 h | 0.82 s | 0.34 s | 2.4x | 1.41 GB -> 0.88 GB |
| Load + resample, 1 h | 0.91 s | 0.38 s | 2.4x | 1.41 GB -> 0.88 GB |
| Load, 1 h | 0.50 s | 0.04 s (cache-warm) | >10x | 0.78 GB -> 0.57 GB |
| `gcc`, 5 min x 5 min | 0.28 s | 0.28 s | 1.0x | 1.87 GB -> 1.22 GB |
| Resize to 224x224 | 0.09 ms/tile | 0.17 ms/tile | 0.5x | n/a |

Install footprint and import time:

| | Before | After |
|---|---|---|
| venv size (core dependencies only, site-packages) | ~2.1 GB (full dev env) | **~260 MB** (214 MB venv incl. pytest) |
| `import opensoundscape`, warm (OS file cache and bytecode cached) | 3.8 to 15 s over 3 runs (earlier single-run figure of 3.3 s was an optimistic best-of-3) | 1.2 to 5 s |
| `import opensoundscape`, first import (empty bytecode cache, as right after install) | 8.8 to 28.5 s | 3.3 to 5.9 s |
| modules imported / Python+extension files loaded | 5,162 / 326 MB / 200 extension libraries | 1,699 / 121 MB / 156 extension libraries |

Import-time caveats: timings on this laptop vary by 2 to 5x between identical runs (the old package: 28.5 s then 8.8 s for the same command), and the OS file cache cannot be flushed without root, so a truly cold start (fresh kernel after reboot, network home directory, first load of unsigned libraries on macOS) is not reproduced here and can be much slower, consistent with the ~40 s seen in notebooks. The number of modules and bytes loaded is the more reliable measure: the new import reads about 40% of the old bytes and 33% of the modules. `tqdm.autonotebook` (still used in `ml`) additionally imports IPython/ipywidgets machinery in notebooks.

Caveats: file-cache-warm loads flatter the `soundfile` numbers; short-clip STFT is slightly slower than torch because
of fixed overhead; scripts used for these numbers were ad hoc (not committed).

## Next steps

0. Done since: M1b containers (`opensoundscape.data`: `Clips`, `Scores`, `Features`, `Events`; `tests/test_data_containers.py`, 26 tests); M0 inventory (`v1_inventory.md`), M1a fix of the quadratic `labels_on_index` (`perf/clip-labels`, to release as 0.13.5 from `develop`), merge of `origin/develop` (0.13.4).
0. Direction beyond this branch: see [v1_architecture.md](v1_architecture.md) (layered 1.0 plan: core data types, model contract, folder package format, integrations as adapters, bridge release for model conversion).

1. Add the core-only CI job (`uv sync --locked --no-dev`, install pytest + crowsetta, run the suite; ML test modules skip).
2. README and `docs/installation/*.md`: explain `[ml]` and the other extras, Colab note.
3. Run the notebook CI locally for tutorials that use only the core.
4. Answer the open questions in `inference_design.md`; test `LiteRTBackbone` against a real .tflite (e.g. Perch v2); port BMZ models to the new class.
5. Add a `crowsetta` extra; consider `pandas>=3` support so the cap can be lifted.
