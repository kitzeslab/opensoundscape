# M0: inventory of what moves where (for the v1 plan)

Companion to [v1_architecture.md](v1_architecture.md). Generated on 2026-12-10 from the code on branch `light_deps` (line counts are `end_lineno - lineno + 1` of each
function or method, from the AST; "target" columns are proposals for review). Nothing here changes code.

## 1. Summary

- `ml/cnn.py` is 3,065 lines: `SpectrogramModule` (435) + `SpectrogramClassifier` (2,342) + helpers. `ml/_base_model.py` (432) holds the shared base.
- **About 4,600 lines (roughly 18% of the package's ~25,000) are integration code** that lives inside core classes or modules and moves to adapters:
  hoplite ~1,790 (methods on `SpectrogramClassifier`, `vector_database.py`, the hoplite functions in `shallow_classifier.py`, `HopliteDataset`), `SongSpace` 887 (an application on top of hoplite),
  Lightning 529 + ~270 lines of Lightning-style hooks in `BaseModule`, Raven I/O 306 and crowsetta 259 inside `BoxedAnnotations`, ONNX export 412, grad-cam 235, wandb ~180.
- **`BoxedAnnotations` is 1,300 lines, of which 565 (43%) are Raven and crowsetta input/output.**
- **Training state is spread over ~35 attributes on the model object** (4); this is what the `TrainingRun` object takes over.
- Surprise: `BaseModule`, the base of every torch model, carries Lightning-shaped hooks (`training_step`, `configure_optimizers`, `validation_step`, `train_dataloader`, `predict_dataloader`, ~270 lines)
  even for models that never use Lightning, plus a `lightning_mode` flag on `SpectrogramModule`; the native `train()` loop (348 lines) is a second, separate implementation of training.

## 2. `SpectrogramModule` / `SpectrogramClassifier` / `BaseModule`, method by method

Targets: **model** = the torch model class (network, classes, heads, preprocessing, forward); **run** = the shared prediction loop of the model contract; **TrainingRun** = the object returned by `model.train`;
**eval** = free functions over `Scores`/labels; **package** = model folder I/O; **integration** = adapter module; **tool** = standalone helper.

| Method | Lines | What it does | Target |
|---|---|---|---|
| `SpectrogramModule.__init__` | 145 | sets network, classes, preprocessor, loss, optimizer params, metrics, wandb and lightning flags | split: model config (network, classes, output keys, preprocessor) / TrainingRun config (loss, optimizer, scheduler, amp, metrics) / callbacks (wandb) |
| `change_classifier` | 44 | replaces the classifier layer | model (heads) |
| `change_classes` | 58 | new classes: new classifier layer sized to them | model (heads: "new head") |
| `classifier` (property, setter) | 5 | access/replace classifier | model (heads) |
| `single_target` (property, setter) | 15 | single- vs multi-label task; setter swaps loss function and metrics | model keeps the task type (affects output activation); loss and metrics move to TrainingRun defaults |
| `_generate_wandb_config` (x2) | 62 | builds config dict for wandb | integration: wandb callback |
| `_init_torch_metrics` | 50 | builds torchmetrics objects; zoo subclasses call it | TrainingRun |
| `freeze_layers_except`, `freeze_feature_extractor`, `unfreeze` | 66 | set `requires_grad` | model (trainability flags; `train_backbone=False`) |
| `SpectrogramClassifier.__init__` | 172 | more state: logging, metrics, early stopping config, device, optimizer, scheduler | split as above; device -> model |
| `_log` | 7 | verbosity-aware logging | tool (logging helper) / callbacks |
| `predict` | 192 | creates dataloader, handles invalid samples log, wandb config, runs `__call__`, applies activation, builds DataFrame | run (shared loop) + torch loader; activation on the model |
| `__call__` | 81 | iterates a dataloader calling `batch_forward`, aggregates outputs | run (torch part of the loop) |
| `batch_forward` | 56 | forward pass for a batch with optional forward hooks to capture intermediate layers | model (forward with named outputs) |
| `embed` | 101 | `__call__` on an intermediate layer | run (`outputs=["features"]`) via `embed` convenience |
| `_check_or_get_default_embedding_layer` | 20 | picks the embedding layer; zoo overrides it (G3 in the BMZ review) | model `info.outputs` (a declared features output) |
| `generate_samples` | 59 | preprocess samples for inspection | tool (preprocessing helper) |
| `eval` | 74 | metrics from targets and scores using stored torchmetrics | eval (free function; no torchmetrics state on the model) |
| `per_class_metrics` | 44 | per-class precision/recall/AP | eval |
| `run_evaluation` | 31 | predict + eval on a validation df | eval |
| `train` | 348 | the training loop (dataloaders, optimizer, scheduler, amp, validation, early stopping, wandb, checkpoints) | TrainingRun |
| `_check_early_stopping` | 36 | early stopping state machine | callback (`EarlyStopping`) |
| `save` / `load` | 107 / 21 | pickled or dict-based model file | package (folder); old files read only by the 0.x exporter |
| `save_weights` / `load_weights` | 11 / 15 | state dict I/O | package (safetensors) |
| `device` (property, setter) | 15 | device placement | model |
| `sample_duration`, `sample_rate` (properties) | 8 | forward to preprocessor | model `info` |
| `embed_to_hoplite_db` | 242 | embeds audio and inserts into a hoplite DB (calls `batch_forward`) | integration: hoplite (function over the model contract) |
| `similarity_search_hoplite_db` | 71 | embeds a query and searches (calls `embed`) | integration: hoplite |
| `generate_cams` | 235 | grad-cam heatmaps (imports `pytorch_grad_cam`) | integration: gradcam (or `ml` helper) |
| `save_onnx` | 211 | export to ONNX with preprocessing in the graph | `ml.export` writing the package format |
| `profile` | 113 | time/memory profile of pipeline pieces | tool |
| module: `load_model` | 95 | loads any saved model class by registry | package: `load_model` for the folder format |
| module: `register_model_cls`, `list_model_classes`, `get_channel_dim`, `_gpu_if_available`, `use_resample_loss` | ~60 | registry and misc helpers | model registry; `ml` utils |
| `BaseModule.__init__` | 110 | state shared with Lightning base | split as above |
| `training_step`, `validation_step`, `configure_optimizers`, `train_dataloader`, `predict_dataloader` | 270 | Lightning-style hooks | integration: lightning (the core model has none; TrainingRun implements the loop) |
| `classifier_params`, `_should_pin_memory` | 18 | helpers | model / TrainingRun |

Call graph (self-calls) that constrains the split: `train` -> `eval`, `run_evaluation`, `_check_early_stopping`, `_generate_wandb_config`, `save`, `_log`; `run_evaluation` -> `predict`, `eval`;
`predict` -> `_generate_wandb_config`; `embed_to_hoplite_db` -> `batch_forward`, `_check_or_get_default_embedding_layer`; `similarity_search_hoplite_db` -> `embed`; `change_classes` -> `change_classifier` -> `_init_torch_metrics`
(**changing classes rebuilds training metrics**: this coupling is why zoo subclasses had to call private hooks).

## 3. Where the model object's state belongs (attributes assigned in `__init__`/`train`)

| Owner | Attributes |
|---|---|
| **Model** (kept, saved in the package) | `network`, `classes`, `class_outputs_key`, `preprocessor`, `name`, `opensoundscape_version`, `_single_target`, `device` |
| **TrainingRun** (not stored on the model, not saved with it) | `optimizer`, `scheduler`, `loss_fn`, `optimizer_params`, `lr_scheduler_params`, `lr_scheduler_step`, `use_amp`, `scaler`, `torch_metrics`, `score_metric`, `train_metrics`, `valid_metrics`, `compute_per_class_metrics`, `loss_hist`, `current_step`, `best_score`, `best_step`, `early_stopping_config`, `_best_score_early_stopping`, `_best_step_early_stopping`, `log_interval`, `save_interval`, `save_path` |
| **Callbacks / integrations** | `wandb_logging`, `log_file`, `logging_level`, `verbose`, `lightning_mode` |
| **Data loading config** (arguments of `train` / `run`, not attributes) | `train_dataloader_cls`, `inference_dataloader_cls` (the zoo assigns these 14 times: G4 in the BMZ review) |

## 4. Other modules

| Module / class | Lines | Contents | Target |
|---|---|---|---|
| `annotations.BoxedAnnotations` | 1,300 | core: `subset`, `trim`, `bandpass`, `unique_labels`, `global_multi_hot_labels`, `labels_on_index` (184), `clip_labels` (154), `convert_labels`, `concat`, `train_test_split`, csv I/O (27) | `Events`-backed manipulation class (M1) |
| ... Raven I/O in the class | 306 | `from_raven_files` (222), `to_raven_files` (84) | `integrations/raven` (or a first-class format in `data`) |
| ... crowsetta in the class | 259 | `from/to_crowsetta*` (218) + helpers (41) | `integrations/crowsetta` |
| `annotations` functions | ~230 | label format conversions (`categorical_to_multi_hot`, ...), `find_overlapping_idxs_in_clip_df`, `CategoricalLabels` (170) | `data` (conversions on arrays); `CategoricalLabels` kept |
| `ml/shallow_classifier.py` | 1,272 | `MLPClassifier` (188), `fit` (252), `fit_classifier_on_embeddings` (122), `augmented_embed` (53); hoplite functions: `fit_on_hoplite` (232), `predict_on_hoplite` (64), `select_from_hoplite` (188), `count_dets_hoplite` (130) | heads and head training -> `models`/`ml`; hoplite functions -> `integrations/hoplite` |
| `ml/song_space.py` `SongSpace` | 887 | application: hoplite DB + audio ingest + classifier fitting + prediction + sample selection (active learning) | separate application layer over `integrations/hoplite` (candidate to move out of the core package) |
| `vector_database.py` | 767 | all hoplite helpers (insert, search, window matching, dedupe) | `integrations/hoplite` |
| `ml/datasets.py`, `dataloaders.py` | 445, 198 | `AudioFileDataset`, `HopliteDataset` (90), `SafeAudioDataloader`, collate functions | `ml` (torch); `HopliteDataset` -> hoplite adapter |
| `ml/lightning.py` | 529 | `LightningSpectrogramModule` | `integrations/lightning` |
| `_logging.py` | 118 | `wandb_table` | `integrations/wandb` |
| `ml/export.py` | 201 | torch -> ONNX program for the preprocessing+model graph | `ml.export` (writes the package format) |
| `visualization.py` | 661 | ipywidgets/plotly interactive tools: `annotate` (205), `inspect` (164), `explore_features` (68), `explore_histogram` (154) | stays, as an optional notebook feature (`notebook` extra) |
| `data_selection.py` | 436 | date/time file selection using aru-metadata-parser; `train_test_split` (43), `resample` (111), `upsample` (38) | core `data`; lockstep with aru-metadata-parser |
| `utils.py` | 425 | `make_clip_df` (122), `generate_clip_times_df` (104) -> `Clips`; scaling helpers; naming helpers | `Clips` constructors; helpers stay |
| `sample.py` | 157 | `AudioSample` (136) | `ml` preprocessing sample object |
| `localization/` | ~2,100 | `SpatialEvent` (404), `SynchronizedRecorderArray` (551; `localize_detections` 232, `create_candidate_events` 228), `PositionEstimate` (124), algorithms (446) | stays; boundary becomes `Events` (M6) |
| `inference/` (this branch's spike) | ~1,300 | backbones, front end, heads, model | folded into `models/` (M3) |

## 5. Import coupling (grep of current imports, verified)

| Package | Imported by |
|---|---|
| wandb | `_logging.py`, `ml/cnn.py`, `ml/lightning.py` (eager at import of `ml.cnn`) |
| lightning | `ml/_base_model.py`, `ml/cnn.py`, `ml/lightning.py` |
| crowsetta | `annotations.py` |
| hoplite | `vector_database.py`, `ml/cnn.py` (+ `shallow_classifier.py`, `datasets.py`, `song_space.py` by name) |
| grad-cam | `ml/cnn.py`, `_logging.py` |
| onnx | `ml/cnn.py`, `ml/export.py`, `inference/backbones.py` |
| tqdm | `ml/cnn.py`, `ml/shallow_classifier.py`, `inference/model.py` (`tqdm.autonotebook` imports notebook machinery) |
| huggingface_hub | nothing (only the zoo and the examples use it) |

## 6. Findings that change priorities

1. **`labels_on_index` is quadratic by construction** (M1). For every annotation row it calls `find_overlapping_idxs_in_clip_df`, which filters the *entire* `clip_df` index
   (`clip_df.index.get_level_values(0) == file`) and then builds per-row overlap lists with Python loops, and then writes the result with a MultiIndex `.loc` assignment. Cost is
   (annotations x clips) with a large constant; measured 75 s for 96,000 clips and 32,000 annotations. `warn_no_annotations` has the same shape (files x annotations).
2. **The native `train()` and the Lightning hooks are two parallel training implementations** in the same class hierarchy, and the Lightning path puts its hooks on the base of all torch models.
3. **`change_classes` rebuilds training metrics**, so model structure and training state are not independent today.
4. **Hoplite is the largest integration** (~1,800 lines plus the 887-line `SongSpace` application) and is currently reachable only through `SpectrogramClassifier`; a function over the model contract would also cover frozen and zoo models.
5. **Raven and crowsetta I/O are 43% of `BoxedAnnotations`**; moving them out roughly halves the class.

## 7. Proposed changes to the top-level (tier-1) names for 1.0 (for review)

| Name today | Proposal |
|---|---|
| `Audio`, `Spectrogram`, `MelSpectrogram`, `ribbit`, `birds`, `birds_path`, `set_seed` | unchanged |
| `BoxedAnnotations`, `CategoricalLabels` | kept (reimplemented on `Events`/arrays; pandas conversion at the edge) |
| `CNN`, `SpectrogramClassifier`, `load_model` | one trainable torch model class (name to decide: keep `CNN`), `load_model` reads the package folder |
| `MLPClassifier` | becomes the torch implementation of a head (heads are shared with frozen models) |
| `ONNXModel`, `FrozenBackboneClassifier` | frozen-backbone models in `models/`; `ONNXModel` remains as a constructor convenience |
| `SongSpace` | moves out of tier 1 (application layer over hoplite) |
| `Action`, `SpectrogramPreprocessor`, `AudioPreprocessor`, `show_tensor` | preprocessing: audio pipeline in core, tensor parts in `ml`; names to review in M2 |
| `inspect`, `explore_features`, `explore_histogram` | stay as optional notebook tools |
| new | `Clips`, `Scores`, `Features`, `Events` |
