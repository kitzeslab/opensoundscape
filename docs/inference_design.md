# Design: frozen backbones, heads, and light inference (`opensoundscape.inference`)

Status: implemented on branch `light_deps` (see [light_deps_progress.md](light_deps_progress.md)).
This note records the design, what it replaces, and how it answers the model-zoo (BMZ) review
(`opso_public_api_review.md`, section M1-M4).

## The problem

Three things in the ecosystem are "a frozen model that makes embeddings, plus maybe a head":
`ONNXModel`, BMZ's `TensorFlowModelWithPytorchClassifier` (BirdNET, Perch, whale models, YAMNet), and
the shallow-classifier workflow in the tutorials (`embed()` then `MLPClassifier`). Each re-implemented the
same pieces, and all of them subclassed `SpectrogramClassifier` (a 3000-line class for training CNNs)
only to inherit `predict`/`embed`, which dragged in torch, dataloaders, and private hooks
(`_init_torch_metrics`, `_check_or_get_default_embedding_layer`, reach-through `dataloader.dataset.dataset`).

## Design

Separate four concerns that were tangled in one class hierarchy, and use **composition**:

| Concern | Object | Needs torch? |
|---|---|---|
| Loading clips as fixed-length waveforms | `AudioFrontend` (load, resample, extend/trim, peak-normalize, custom steps) | no |
| The frozen model: waveforms -> named arrays | `Backbone`: `ONNXBackbone`, `LiteRTBackbone`, `CallableBackbone` (any function: TF, JAX, ...) | no |
| Classification on embeddings | `MLPHead` (numpy evaluation; convertible to/from `MLPClassifier`) | no (training: yes) |
| The model people use | `FrozenBackboneClassifier` = frontend + backbone + optional head | no (only `fit_head`) |

`ONNXModel` and `LiteRTModel` are thin subclasses that construct the right backbone and read settings from the
file's metadata. Everything is numpy in, numpy/DataFrame out.

```python
model = ONNXModel("model.onnx")
model.predict(files)                       # DataFrame indexed by (file, start_time, end_time)
model.embed(files)
model.run(files, outputs=["embedding", "spatial_embedding"])   # dict of DataFrames/arrays
model.fit_head(train_df, val_df, hidden_layer_sizes=(128,))   # PyTorch trains it...
model.predict(test_df)                     # ...numpy runs it
model.save("birds.opso"); FrozenBackboneClassifier.load("birds.opso")   # no torch
```

### Why the head is trained with torch but evaluated with numpy

Training needs losses, optimizers, GPU, batching, early stopping: all of which `MLPClassifier.fit` already provides,
and re-implementing them in numpy/sklearn would lose that. But *using* a trained head is two matrix products.
So `fit_head` imports torch lazily, trains an `MLPClassifier` on the cached embeddings, and converts it to an
`MLPHead`. A model trained on a workstation can be deployed (or shared) to a machine with only numpy + onnxruntime.
Heads that are not MLPs can be added later behind the same call interface (`head(embeddings) -> logits`).

### Saved models

`save()` writes one zip file (`.opso`): `config.json` (format version, opensoundscape version, sample rate/duration,
classes, output keys, frontend settings), `head.npz`, and the backbone's model file (ONNX/TFLite bytes).
`load(path, backbone=...)` accepts a backbone object for backbones that cannot be embedded in a file (a Python function
or a TF model); `include_backbone=False` saves only head and settings. This is the "load hook" requested in the BMZ review
(M4), without subclass overrides of `load()`.

### Behavior shared with `SpectrogramClassifier`

Input forms (file list, DataFrame, `(file, start_time, end_time)` index, `overlap_fraction`/`clip_step`/`final_clip`
to split files into clips), output index, `activation`, and column names match `predict()`; unreadable clips can give
NaN rows (`on_error="nan"`). Audio loading equals the `AudioPreprocessor` pipeline (a test checks bit-equality).
Loading runs in threads (`num_workers`), not torch DataLoader processes.

## What changed in the public API

- New tier-1 name `opso.FrozenBackboneClassifier`; `opso.ONNXModel` is now this light class (previously a
  `SpectrogramClassifier` subclass) and is imported eagerly (no torch). New namespace `opensoundscape.inference`.
- `ONNXModel` is **no longer a `SpectrogramClassifier`**: it has `run/predict/embed/fit_head/save/load` but not
  `batch_forward`, `eval`, `train`, `generate_samples`, `embed_to_hoplite_db`, `.preprocessor`, `.network`.
  Its pickling/saving format is the new `.opso` file. `from_spectrogram_classifier` still exists.
- `opensoundscape.ml.onnx_model.ONNXModel` is kept as a re-export.

## Mapping to the BMZ review

| BMZ item | Resolution |
|---|---|
| M1 base class for frozen backend + trainable head | `FrozenBackboneClassifier` (name as suggested). **Differs on one point**: BMZ models should *compose* a `Backbone` rather than subclass `SpectrogramClassifier`; the base is not a torch model. Classes/classifier switching = `use_head`, `set_head`, `remove_head`; `classes` follows the active head. |
| M2 multi-output inference (`forward`) | `run(samples, outputs=[...], return_dfs=True, ...)`: dict of DataFrames (2-D outputs) or arrays, with the clip index. |
| M3 array-collating dataloader, dataloader kwargs | not needed: the frontend produces arrays; `batch_size`, `num_workers` are `run()` arguments. YAMNet-style `batch_size=1` is `Backbone.max_batch_size`. |
| M4 version-checked load with backend hook | `load(path, backbone=None)`, version warning built in. |
| G1 `dataloader.dataset.dataset.label_df`, G2 `_init_torch_metrics`, G3 `_check_or_get_default_embedding_layer` | do not exist in this design (`embedding_outputs_key` is a plain attribute; classes switch with the head). They remain needed only for `SpectrogramClassifier`. |
| C1 embedding-layer constants | `embedding_outputs_key` / `class_outputs_key` constructor arguments. |

Not covered yet (needed before BMZ can drop `SpectrogramClassifier`): hoplite integration
(`embed_to_hoplite_db`, `similarity_search_hoplite_db` as free functions over any object with `.embed`), evaluation helpers
(`eval`, per-class metrics on a DataFrame of scores), embedding augmentation variants for head training (the old
`n_augmentation_variants`), `AudioFrontend` serialization of custom steps, and a CAM story (BMZ models report CAMs unsupported).

## Open questions

1. Should `FrozenBackboneClassifier` also expose the `SpectrogramClassifier` surface via a thin adapter, so existing BMZ
   code (and `shallow_classifier.fit_classifier_on_embeddings`) keeps working during migration?
2. Is the zip `.opso` format right, or should the backbone stay a separate file next to a small JSON?
3. Should `fit_head` support a numpy/sklearn head (logistic regression) for torch-free training, for small problems?
