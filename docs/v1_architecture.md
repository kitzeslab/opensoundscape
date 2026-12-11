# Plan: a layered OpenSoundscape 1.0 (`v1.0.0rc0`)

Status: proposal for review. Written 2026-12-10 on branch `light_deps`, after the lightweight-dependency work
([light_deps_progress.md](light_deps_progress.md)) and the inference spike ([inference_design.md](inference_design.md)).
Other ideas that are not part of this plan are in [refactor_ideas.md](refactor_ideas.md).

## 1. Why

OpenSoundscape grew by accretion around one class, `SpectrogramClassifier` (3000 lines in `ml/cnn.py`), which mixes
preprocessing, dataloading, training, evaluation, CAMs, hoplite, wandb logging, ONNX export and prediction.
Everything that wants "a model that makes predictions" has to subclass it, and so inherits torch and every integration.
The recent work showed the cost and the way out:

- The audio/spectrogram/annotation core runs on numpy/scipy/soundfile/soxr alone (`_dsp.py`; parity and speed in the progress doc).
- Frozen models (ONNX, TFLite, any function) plus a small trained head work with a ~230 MB install and no torch (`inference/`).
- But `inference/` is a parallel library: `AudioFrontend` repeats `AudioPreprocessor`, `MLPHead` repeats `MLPClassifier`,
  `FrozenBackboneClassifier.run/predict/embed` repeats `SpectrogramClassifier`, and it adds a second save format.

The goal of 1.0 is one library with clear layers, in which the frozen and torch-trainable models are two implementations of the same
contract, and integrations (raven, crowsetta, hoplite, wandb, Lightning, grad-cam, Hugging Face) are adapters instead of methods on core classes.

## 2. Decisions already made

| Decision | Source |
|---|---|
| Scope: DSP and audio manipulation, train CNNs (transformers later), run CNNs, sound-source localization, audio annotation handling. Not everything under the sun | maintainer |
| Compute stack: numpy/scipy + our own DSP (`_dsp`) for the core, torch for training and torch models. No librosa/torchaudio | done |
| Backwards compatibility by **conversion**, not by loaders: a bridge release (0.14) exports old models to the new format; 1.0 contains no legacy loaders | maintainer |
| The model zoo (and aru-metadata-parser) move in lockstep; no compatibility shims for them | maintainer |
| Model package format is a **folder**, not a zip | maintainer |
| Metadata the file format can hold is stored in the model file (ONNX `metadata_props`, safetensors header); see 7 for the rule | maintainer |
| No `SpectrogramClassifier` adapter for frozen models; no numpy/sklearn head *training* | follows from the above |
| Names: package `models/` (not `inference/`); containers `Scores`, `Features`, `Events`; the clip table is `Clips` (successor of `clip_df`; `Segments` was considered) | maintainer (`Clips` proposed, to confirm) |
| Weights are stored in **safetensors** (cross-package compatibility, metadata in the header); heads too, so the light install can read them without torch | maintainer |

## 3. Principles

1. **Layers with one-way dependencies:** data and DSP -> preprocessing -> model contract -> backends -> training -> integrations. A lower layer never imports a higher one.
2. **Small contracts, validated by diverse examples.** A contract is accepted only after it fits clip classification, frame-level detection,
   event/box output, source separation, taxonomic outputs and a pure-DSP detector.
3. **Plain data on disk.** Config in JSON, arrays in safetensors/npz, models in their native file formats. No pickle in 1.0 formats.
4. **Integrations are adapters.** Core classes never import wandb, Lightning, crowsetta, hoplite, grad-cam or Hugging Face. An adapter module imports the core, lazily.
5. **Internals are arrays; pandas is an edge.** (see 5)
6. **Measure before restructuring.** Performance claims in this document come from measurements or are marked unmeasured.

## 4. Target module map

```
opensoundscape/
  audio.py  spectrogram.py  _dsp.py  signal_processing.py     # core DSP, numpy/scipy only (done)
  data/        # core containers and formats (5): Clips, Scores, Features, Events, annotations/labels
  preprocess/  # audio-level pipeline in core numpy (Audio -> Audio -> array); no torch here
  models/      # the contract (6), package format (7), shared run loop, frozen backends (ONNX, TFLite, callable), heads
  ml/          # torch only: networks, trainable model class, training runs, losses, metrics, samplers, tensor-level preprocessing
  detectors/   # DSP detectors that output Events (RIBBIT, cwt peaks, accel-sequence finders)
  localization/
  visualization/
  integrations/   # raven, crowsetta, hoplite, wandb, lightning, gradcam, huggingface: lazy adapters (8)
```

The top-level namespace keeps a small tier-1 list (`Audio`, `Spectrogram`, annotations/events types, `load_model`, the model classes).

### Coupling inventory (measured by grep of current imports)

| Integration | Where it is entangled today | Target |
|---|---|---|
| wandb | `_logging.py`, `ml/cnn.py`, `ml/lightning.py` (imported eagerly by `ml.cnn`) | `integrations/wandb`, as a trainer callback |
| Lightning | `ml/_base_model.py`, `ml/cnn.py`, `ml/lightning.py` | `integrations/lightning` over the torch model |
| crowsetta | methods inside `BoxedAnnotations` (`from_crowsetta`, `to_crowsetta`) | `integrations/crowsetta` |
| Raven | readers/writers inside `annotations.py` | `integrations/raven` (or `data/io`: a first-class format) |
| hoplite | methods on `SpectrogramClassifier` (`embed_to_hoplite_db`, `similarity_search_hoplite_db`), `vector_database.py` | `integrations/hoplite`: functions over anything with the model contract |
| grad-cam | `ml/cnn.py` (`generate_cams`) | `ml` torch-only helper or `integrations/gradcam` |
| onnx export | `ml/cnn.py`, `ml/export.py` | `ml` (torch export) writing the package format |

`SpectrogramClassifier` methods to be sorted into core model / trainer / evaluation / integration:
`predict`, `embed`, `__call__`, `batch_forward`, `train`, `eval`, `per_class_metrics`, `run_evaluation`, `change_classes`, `freeze_*`, `generate_cams`,
`embed_to_hoplite_db`, `similarity_search_hoplite_db`, `save`/`load`/`save_weights`/`load_weights`, `save_onnx`, `profile`, `generate_samples`.
(Milestone M0 produces this table in full, with line counts.)

## 5. Core data types

### What the measurements say

- **Dense tables are fine in pandas.** 1M clips x 100 classes: a MultiIndex DataFrame is 496 MB vs 413 MB for arrays (+17%); selecting a file takes 1 ms vs 0.5 ms;
  group-by-file max is faster in pandas (0.14 s vs 0.32 s for a naive numpy version). The savings from arrays are in the **index**: 96 MB vs 13 MB (7x), which
  matters for narrow tables (embeddings of 32 dims, or scores of few classes).
- **Annotation to clip labeling is the real hotspot, and it is algorithmic.** `BoxedAnnotations.labels_on_index`: 6,000 clips took 1.0 s, 24,000 clips 6.8 s, **96,000 clips 75 s**,
  with per-clip cost growing 4.7x as the number of files grew 16x, consistent with per-file scans of the whole annotation table (quadratic). A representation with integer file ids and
  per-file sorted intervals makes the efficient algorithm (sort + searchsorted) the natural one.
- Unmeasured: per-row Python overhead in dataloading and `SafeDataset`; hoplite-scale (10^8) tables. These are to be measured in M1 before choosing Arrow/polars.

### Proposed containers (names provisional)

All are structure-of-arrays (numpy columns + small metadata), immutable by convention, with `.to_pandas()` (and later `.to_arrow()` / `.to_polars()`) at the edges.

| Type | Contents | Used for |
|---|---|---|
| `Clips` | `file_id` int32 array, `start`, `end` float arrays, `files` (list of paths) | the successor of v0.13's `clip_df`: which time spans of which files were processed; the index of everything below |
| `Scores` | `Clips` + float array `(n_clips, classes)`, or `(n_clips, frames, classes)` for frame-level outputs, + class names and axis names | clip or frame classification outputs; frame-level scores convert to `Events` (`to_events()`: thresholding / peak picking) |
| `Features` | `Clips` + float array `(n_clips, *shape)` + axis names | any per-clip array: deep embeddings `(n, 1536)`, spatial embeddings `(n, 16, 4, 1536)`, spectrograms `(n, 500, 128)`, or hand-crafted (non-deep-learning) features. 2-d features convert to a DataFrame; higher-dimensional ones to numpy |
| `Events` | `file_id`, `start`, `end`, `low_f`, `high_f`, `label`, optional `score` + `files` | annotations **and** detections (the same type: ground truth has no score); bounding boxes; RIBBIT/DSP detector output |
| `Waveforms` | (n, sources, samples) or list of `Audio`, source names | separation outputs |

There is deliberately no special type for taxonomic or other composite outputs: a model that produces several things returns them in a dictionary of named outputs
(for Perch v2: `{"label": Scores, "embedding": Features, "spatial_embedding": Features, "spectrogram": Features}`; for a taxonomic model: one `Scores` per level).

`BoxedAnnotations` becomes the user-facing manipulation class around `Events` (overlap, clip labeling, merging, subsetting), reimplemented on arrays; `CategoricalLabels` stays as the
class-index representation. The current pandas-based API is kept as a conversion at the edge (`Events.from_pandas`, `to_pandas`).

Decision gate (M1): keep pandas as a core dependency (assumed: users expect DataFrames, and the benchmark does not justify removing it) but never as the internal type of hot paths.
Arrow vs polars for the optional edge is deferred; the edge-conversion design makes it reversible.

## 5b. Preprocessing: a list of actions

Decided with the maintainer after reviewing the object stack of `preprocess/` (`BasePreprocessor`, a pandas Series of `Action` objects with `.params` Series, `AudioSample` as a mutable carrier, `bypass`/`break_on_*` flags). Most of that existed to allow modifying a preprocessor in place (`model.preprocessor.pipeline.to_tensor.set(...)`).

- **A `Preprocessor` is an immutable ordered list of `Action`s; an `Action` is a function plus its parameters.** Names are kept (`Preprocessor`, `Action`). Each action is `fn(x, **params)`; the output of one is the input of the next. Defaults of `fn` are recorded in `params` so a saved preprocessor does not change when a default changes.
- **No post-creation mutation.** Editing returns a new object: `replace(name, **params)`, `insert_before/after`, `remove`, `without_augmentations()` (the prediction-time view). Tweaks are `model.preprocessor = model.preprocessor.replace(...)`.
- **One list, with an `augmentation` flag per action.** There are no separate preprocess and augment lists, so audio-space augmentations can run before the spectrogram and tensor-space ones after. The separation is a view (`without_augmentations()`). No stage-splitting constructors.
- **Input is a clip, or `Audio`.** The first action (flagged `source=True`) loads: `load_audio(clip, sample_rate, duration, ...)` takes a path, `(file, start)`, `(file, start, end)` or a clip-table row (`end - start` is the clip length, else `duration`). With an `Audio` input the source action is skipped (and the audio resampled to the preprocessor's rate). `sample_rate` and `sample_duration` are read from the actions, not stored twice.
- **Any callable is an action.** `Preprocessor([load_fn, my_fn])` runs in a session; saving needs importable functions (lambdas raise a clear error). Stateful callables implement `get_config()` / `from_config()`.
- **JSON/YAML round trip** (`save`, `load`, `to_dict`, `from_dict`), with the function stored as a dotted name. `from_legacy_dict` converts saved 0.13 preprocessors (the one-time export path).
- **Augmentation with labels leaves the preprocessor.** Background overlay (another clip added in audio space, labels unchanged) is an ordinary action with its own small loader (`Overlay(sources, weight, prob)`), no access to the pipeline or labels. Label-mixing is batch-level: `mixup(x, y)` on features with partners from the batch, labels combined with logical OR (`maximum` of multi-hot), as is the convention for spectrogram mixup. It lives in `ml` and is passed to training as `batch_augment=`. Audio-domain clip mixing with union labels is out of scope for v1.
- **Prototype**: `opensoundscape/preprocess/pipeline.py` (no torch). Verified: output equal to the legacy `AudioPreprocessor`, and a converted legacy `SpectrogramPreprocessor` gives an identical tensor. The legacy classes stay until the bridge release; at v1 the old `preprocessors.py` and `actions.py` are deleted and `AudioPreprocessor`-style names become factory functions.

## 6. Model contract

A model maps audio to **a dictionary of named outputs, each of a declared kind**. Any number of outputs is allowed (this is the general pattern for models that produce several things at once). `predict` and `embed` are conveniences for models with clip-level scores or features.

```python
class Model(Protocol):
    info: ModelInfo      # sample_rate, window_duration (None for variable length), outputs: {name: OutputSpec(kind, columns, ...)}
    def run(self, audio, outputs=None, **loading_kwargs) -> dict[str, Scores | Features | Events | Waveforms | ...]
    # only for models that output clip scores / features:
    def predict(self, audio, **kw) -> Scores
    def embed(self, audio, **kw) -> Features
```

- **Input:** audio sources (file paths, `Clips`, `Audio` objects). One shared loop (clips -> batches -> forward -> assemble, NaN rows on load errors) implements `run` once;
  a torch model adds DataLoader workers/GPU on top, frozen models use threads. This replaces both `SpectrogramClassifier.predict` and `FrozenBackboneClassifier.run`.
- **Kinds** are an open enum; adding one means adding a container and a `to_pandas`. Validation set for the contract (each must be expressible before it is frozen):
  CNN clip classifier (torch); Perch v2 (scores, embeddings, spatial embeddings and spectrogram in one dictionary); YAMNet (frame scores); MixIT (waveforms); HawkEars ensemble (scores);
  a hypothetical SED model (frame scores -> events); RIBBIT / cwt peak detectors (events, no weights).
- **Out of scope:** models that do not take audio (e.g. BirdNET geo-model): plain classes outside the contract.
- **Heads and backbones.** A model = *backbone* (maps audio windows to embeddings/outputs; frozen or trainable) + zero or more named *heads* (embeddings -> class logits).
  Frozen models (ONNX/TFLite/TF/callable) have non-trainable backbones; torch CNNs have a trainable one; "freeze the feature extractor" is the same concept with a flag.
  Heads share one implementation (torch to train, evaluated with numpy when the model is frozen), replacing `MLPClassifier` / `MLPHead` duplication.
  This is a hypothesis to validate in M3/M4 against `CNN.change_classes` / `freeze_feature_extractor`.
- **Training:** one verb, `run = model.train(train_data, val_data, steps=..., callbacks=[...])`. It returns a `TrainingRun` that owns the optimizer, scheduler, step counter, metrics, callback state
  and history; only the resulting weights are written back to the model, so nothing training-related is stored on or saved with the model. `steps=0` sets everything up without training, so
  `run = model.train(train_data, val_data, steps=0)` followed by `run.train(steps=500)` gives resume and custom loops with no second API. For a frozen model, `train` fits a head
  (needs torch; the trained head is then evaluated with numpy); for a torch model it trains the head, or the whole network if the feature extractor is not frozen (`train_backbone=False` to freeze it).
- **Preprocessing** belongs to the model's `info`: audio-level steps (load, resample, trim, normalize) in the core numpy pipeline, tensor-level steps (spectrogram,
  augmentation) in `ml`. `AudioFrontend` and `AudioPreprocessor`'s audio part become the same object.

## 7. Model package format (a folder)

The folder is a project built on a backbone, and may hold several heads.

```
my_project/
  model.json                 # schema_version, opensoundscape_version, model class, window/sample-rate info,
                             #   backbone: {file, kind, sha256, size}, frontend (preprocessing) spec, active_head, outputs spec
  backbone/                  # the frozen model's own file(s), original names kept, e.g. perch_v2.onnx, BirdNET_GLOBAL_6K_V2.4_Model_FP16.tflite,
                             #   saved_model/ (a TensorFlow SavedModel is a directory), or weights.safetensors for a torch feature extractor
  heads/
    warblers_v1/head.json    # classes, architecture (layer sizes), embedding key it reads, created, training summary (n samples, metrics)
    warblers_v1/weights.safetensors
    owls_v2/...
  assets/labels.txt          # only when the backbone file has no class list
```

**Metadata rule: embed what is intrinsic to the artifact; keep what is mutable in the folder.**

- Embedded in the model file when its format allows (ONNX `metadata_props`, safetensors header): sample rate, window duration, input shape/layout, output names and kinds,
  embedding size, the model's original class list, exporter version, schema version. One namespaced key with a JSON blob (values are strings only). Flat keys written by 0.13 exports are still read.
- Kept in the folder only: trained heads, renamed classes, frontend choices (normalization etc.), active head, training provenance. (Rewriting a 400 MB backbone to change a class name is
  wasteful and changes its hash.)
- **Precedence:** explicit arguments > folder config > embedded metadata; a conflict between folder config and embedded metadata warns.
- Third-party files without metadata (BirdNET/Perch `.tflite`) are fully described by the folder config; embedded metadata is a convenience, never a requirement.
- `load(path)` accepts a folder, or a bare third-party model file with explicit arguments. `pack`/`unpack` helpers make a tar/zip for sharing. Integrity: sizes and sha256 of listed files are checked on load.
- Large backbones are memory-mapped from disk (the `.opso` zip of the spike reads them into memory: replaced).

### What goes in `backbone/`

The file(s) that make up the feature extractor, in whatever format the model comes in, with their original names: a `.tflite` or `.onnx` file for BirdNET/Perch, a SavedModel
directory for TensorFlow, or `weights.safetensors` for a torch network. `model.json` lists them with sizes and hashes. A safetensors file holds only numbers, so a torch backbone also
needs its **architecture spec** in `model.json` (a registered architecture name plus keyword arguments, e.g. `{"name": "resnet18", "kwargs": {...}}`); custom networks must be registered
(`register_architecture`) in the code that loads them, since pickled classes are not used. For a trained CNN the feature-extractor weights go in `backbone/` and the classifier layer
is a head in `heads/`, so several heads can share one trained feature extractor.

## 8. Integrations

One module per package under `integrations/`, each importing the core lazily, each an optional extra, each with its own tests that skip when the package is absent.
Contract with the core: adapters consume and produce core types (`Events`, `Scores`, `Features`, the model contract) and never require changes to core classes.
Training hooks (wandb logging, Lightning, early stopping, schedulers) are callbacks passed to `model.train(...)`. Training state (optimizer, scheduler, step counter, metrics, callbacks) lives in the `TrainingRun` object that `train` returns, not on the model (see 6).
CI runs the core without any adapter's package installed (the core-only job exists since the lightweight-dependency work).

## 9. Releases, migration and compatibility

### Release strategy (which branch goes where)

| Release             | Branch / content                                                                                                                                                                                                        | Why                                                                                                                                                                                                                                       |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **0.13.5**          | `develop` + M1a: the algorithmic fix of `BoxedAnnotations.labels_on_index` (same API and outputs, verified against the old implementation)                                                                              | a user-visible performance bug (75 s for 96k clips); independent of everything else, so it should not wait for the API work                                                                                                               |
| **0.14.0**          | `public_api` + `light_deps` (merged on top of 0.13.5): public/advanced/private tiers with deprecation shims, lightweight default install (`[ml]` extra), torch/torchaudio/librosa removed from the core, `pandas<3` cap | stable, tested, and useful on its own. Breaking points are called out in the release notes: torch is no longer installed by default, `ONNXModel` is no longer a `SpectrogramClassifier`, torchaudio-style `Spectrogram.from_audio` kwargs |
| **0.15.0 (bridge)** | 0.14 + `export_v1`, once the folder format and model contract exist (M3)                                                                                                                                                | `export_v1` writes the 1.0 format, so it cannot be released before that format is defined; users convert models with this release (install `opensoundscape[ml]==0.15`)                                                                    |
| **1.0.0rc0**        | the `v1` line (M2 to M8)                                                                                                                                                                                                | the restructure                                                                                                                                                                                                                           |

Not all of the current branch should be treated as final in 0.14: the `opensoundscape.inference` package is a **provisional spike** that M3 replaces with `models/`. In 0.14 it is therefore advanced-tier only and documented as
provisional (`FrozenBackboneClassifier` is not a top-level name; `opso.ONNXModel` stays top-level because it already was). The zoo ports to it in lockstep and again at rc0, which is acceptable because the same people control both.
The working documents (`docs/v1_*.md`, `light_deps_progress.md`, `refactor_ideas.md`) are not in the Sphinx toctree and ship as repository documentation only.

### Compatibility

- **Bridge release** (0.15): `export_v1(path)` for models, preprocessors and related config writes the folder format from any 0.13 to 0.15 model (pickled or dict format), because the old classes exist in that codebase.
  Tested by exporting every fixture in `tests/fixtures/compat/` and comparing predictions to the original model.
- **1.0** contains no code to read old files. The migration page tells users: install 0.15, run `export_v1`, install 1.0.
- The model zoo ports its ~20 models to the contract in lockstep (the spike's example file shows the pattern); its torch-based classes become trainable `ml` models or frozen ones.
- Deprecations: tier-1 names that change get one release of warnings in 0.14 / 0.15 where the old and new can coexist; the rest are breaking changes listed in a migration guide.

## 10. Sequence and exit criteria

Progress: **M3 (frozen part) done**: `opensoundscape/models/` has the contract pieces (`ModelInfo`, `OutputSpec`, `run()` returning `Scores`/`Features` via one shared loop in `_loop.py`), `FrozenModel` with named heads, backbones (ONNX, LiteRT, callable, `register_backbone`), `MLPHead` stored as safetensors, and the folder package (`package.py`: `model.json`, `backbone/`, `heads/<name>/`, sizes + sha256 verified on load, backbone files opened in place); `opensoundscape.inference` is removed. Verified on real BirdNET v2.4 and Perch v2 `.tflite` files in a torch-free environment (Perch 407 MB: load with hash check 0.17 s, without 0.01 s). Names use `sample_duration` (not `window_duration`) for consistency with the rest of the package. Still for M4: the torch model on the same contract, the shared `Head` for torch and numpy, `model.train()` / `TrainingRun` replacing the provisional `fit_head`, and `export_v1`. **M0 done** ([v1_inventory.md](v1_inventory.md)); **M1b partly done**: `opensoundscape.data` has `Clips`, `Scores`, `Features` and `Events` with pandas round trips, `Events.to_clip_labels` (1.2M clips with 400k events: 0.17 s, identical to `BoxedAnnotations.labels_on_index`) and `BoxedAnnotations.to_events()` / `from_events()`; **M2 (audio-only preprocessing) done in this branch**: `opensoundscape.preprocess` imports without torch (torch-dependent actions moved to `preprocess/_torch_actions.py`, still reachable as `preprocess.actions.X` and registered under the old names so saved preprocessors load), `AudioFrontend` was removed in favor of the new `Preprocessor` (`audio_preprocessor`, outputs bit-identical to the legacy `AudioPreprocessor`); `pyyaml` is a core dependency. **M1 completed otherwise**: Raven/crowsetta I/O moved to `integrations/` (BoxedAnnotations methods delegate), `pandas<3` cap lifted (suite passes on pandas 2 and 3, CI job added); `BoxedAnnotations` internals intentionally stay on pandas because `Events` replaces the class in M6; **M1a done** (branch `perf/clip-labels`, merged into `light_deps`: `labels_on_index` 96k clips 75 s -> 0.02 s, 1.2M clips 0.25 s, outputs identical to the old algorithm).

| Milestone | Content | Exit criteria |
|---|---|---|
| M0 | Inventory and ADRs: complete coupling table (4), method sorting of `SpectrogramClassifier`, list of tier-1 changes | reviewed |
| M1 | Containers (5) and conventions; array-based `BoxedAnnotations` internals (fixes the quadratic `labels_on_index`); benchmarks for hoplite-scale tables | clip labeling of 100k clips < 1 s; pandas round-trip tests; decision on pandas as core dependency |
| M2 | Preprocessing split: audio pipeline core, tensor part in `ml`; fold `AudioFrontend` | `AudioFrontend` removed; bit-equality tests vs the old `AudioPreprocessor` retained |
| M3 | Model contract, package format, shared run loop, frozen backends and heads moved to `models/` (fold the spike) | zoo-style examples pass on real files; round-trip of packages with several heads; metadata-rule tests |
| M4 | Torch backend on the contract: `SpectrogramClassifier` decomposed into model + `TrainingRun`; heads shared; CAM/eval as helpers | parity of training and prediction on fixtures (loss curves within tolerance, predictions equal) |
| M5 | Integrations moved out (wandb, Lightning, crowsetta, raven, hoplite, grad-cam, hf) | core imports none of them; adapter tests |
| M6 | `Events`-based detectors (RIBBIT, cwt, accel-sequences); localization takes and returns `Events`, with a migration guide for users | detector outputs round-trip through `Events`; localization tutorials and tests ported; migration guide written |
| M7 | Bridge release 0.15 with `export_v1`; zoo migration; docs and tutorials rewritten | all compat fixtures export and match; zoo CI green against rc |
| M8 | API freeze review (tiers, griffe snapshot), deprecation clean-up, `1.0.0rc0` | docs coverage, public-API tests, install-size and import-time budgets enforced in CI |

M1 and M2 are independent of each other and of the contract. M1a (the algorithmic fix) ships first from `develop` as 0.13.5; the rest of M1 and M2 can ship in 0.14 or 0.15 if ready.

## 11. Budgets enforced in CI from M3

Core install size (< 300 MB with ai-edge-litert); modules loaded by `import opensoundscape` (< 2,000); no torch import in the core test job; clip-labeling and spectrogram benchmarks
with a generous regression threshold. (Wall-clock import time is too noisy to gate on: identical runs varied 2 to 5x in measurements.)

## 12. Risks

| Risk | Mitigation |
|---|---|
| Decomposing `SpectrogramClassifier` breaks training behavior | M4 starts with a characterization suite: fixed-seed training runs recorded on 0.14 and replayed |
| Contract is too thin or too thick | accept it only after the validation set in 6 passes; keep `kind` an open enum |
| Export misses a model variant | export tests over every compat fixture and a sample of real user models (ask zoo and lab users) |
| Scope creep (transformers, detection models, new containers) | each new kind/backend needs a validating example and a maintainer decision; "not everything under the sun" |
| Container choice (arrays vs pandas vs Arrow) turns out wrong | edge-conversion design; M1 gate with benchmarks at target scale |
| Tutorials and docs rewrite cost | notebooks migrated per milestone, CI notebook job in core-only and ml variants |

## 13. Decisions and open questions

Decided: container and package names; safetensors; `Audio` keeps its current API (the most-used part of the library; methods return new objects, so chaining works);
no special type for taxonomic outputs (a dictionary of several outputs is the general pattern); no explicit transformer support (torch models accept any registered `torch.nn.Module`,
as `cnn_architectures` already allows); one training verb `model.train(...)` returning a `TrainingRun` (`steps=0` to set up without training).

**Dependency floors (decided: raise freely).** Python 3.11 or newer (3.10 reached end of life in October 2026; 3.11 to 3.13 now, 3.14 when torch and the other dependencies support it),
numpy 2, scipy 1.15 or newer, and pandas 2 and 3 supported (the `pandas<3` cap is lifted in M1 when the annotation code is rewritten on arrays).

Also decided:
- **`train` is step-based** for every model, as `CNN.train(steps=...)` and head training already are (no epochs argument; the `steps=0` setup call is consistent with this).
- **Package-folder names** (`model.json`, `backbone/`, `heads/<name>/head.json` + `weights.safetensors`, `assets/`) are final, subject only to what M3 implementation reveals.
- **Localization takes and returns `Events`.** Detections of the same sound on several recorders come in as `Events`, positioned detections go out as `Events` (with position columns), and the
  current localization-specific tables are replaced. Because this changes the user-facing inputs, M6 includes a migration guide for localization users (old call -> new call, with an example of converting existing data).
  The localization algorithms themselves do not change.

Open: none at the time of writing; new questions will be added here as milestones start.

## 14. What is kept from the current branch

`_dsp.py` and the lightweight core (with parity tests); the backend classes (`ONNXBackbone`, `LiteRTBackbone`, `CallableBackbone`) and `register_backbone_type`; the shared `run()` design and
output conventions; the `.opso` metadata ideas (moved into the folder format); `MLPHead` numerics (evaluation in numpy); the zoo-style examples; the CI core-only job and light-install tests.
`AudioFrontend`, `FrozenBackboneClassifier` and the zip bundle are folded into M2/M3 and removed from the public surface at rc0.
