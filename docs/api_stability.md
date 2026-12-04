# API stability

OpenSoundscape organizes its code into three tiers, so that you know which parts you can rely on and which may change.

| Tier | What it is | Stability |
|---|---|---|
| **1. Public API** | The names in `opensoundscape.__all__`, importable directly from the package: `from opensoundscape import Audio, SpectrogramClassifier` (or `import opensoundscape as opso; opso.Audio`). Documented in the [API Reference](api_reference). | Stable. Names are only renamed or removed after a deprecation period, and breaking changes are reserved for major versions. |
| **2. Advanced API** | Modules you import explicitly, e.g. `opensoundscape.signal_processing`, `opensoundscape.metrics`, `opensoundscape.ml.cnn_architectures`, and the namespaces `opensoundscape.ml`, `opensoundscape.preprocess`, `opensoundscape.localization` and `opensoundscape.annotations` (also reachable as `opso.ml`, etc.). Any name defined in such a module whose name does not start with an underscore is advanced API. Documented in the [Advanced API](advanced_api/index). | May change in a minor release (0.x.0 or 1.x.0), with a `DeprecationWarning` where practical. |
| **3. Private** | Anything whose module or name starts with an underscore (e.g. `opensoundscape.ml._utils`), and anything not documented. | No guarantees; may change at any time. |

## Guidance

- Prefer tier-1 names. The tutorials use them, and use tier-2 imports (marked "advanced") only when needed.
- If you rely on a tier-2 name, pin a minor version (`opensoundscape>=0.14,<0.15`) and watch for `DeprecationWarning`s: run your code with `python -W error::DeprecationWarning` or `pytest -W error::DeprecationWarning` to find usages that will break.
- If you need something that is private or in tier 2 and think it should be stable, [open an issue](https://github.com/kitzeslab/opensoundscape/issues) so it can be promoted deliberately.

## Versioning

OpenSoundscape is currently a 0.x release, so the tier-1 promise is *intended* rather than binding: we aim to follow it already, and it becomes a firm contract at version 1.0.

## Saved models and preprocessors

Models saved with `model.save()` and preprocessor configurations (JSON) record the Python path of the classes and functions they use, and these paths are not changed by the API tiers: models saved with earlier versions keep loading (this is covered by tests). Models saved with `model.save(pickle=True)` are best-effort only and may not load across versions.

## What changed in the move to tiers

- `import opensoundscape` no longer attaches every submodule as an attribute. Replace `opso.utils.make_clip_df(...)` with `from opensoundscape.utils import make_clip_df`, and similarly for other submodules. Accessing a legacy submodule attribute still works for now but emits a `DeprecationWarning`.
- These names left the top level; import them from their new home (the old top-level access still works with a `DeprecationWarning`):

| Old | New |
|---|---|
| `opso.LightningSpectrogramModule` | `opensoundscape.ml.lightning.LightningSpectrogramModule` |
| `opso.AudioFileDataset` | `opensoundscape.ml.datasets.AudioFileDataset` (also `opensoundscape.ml`) |
| `opso.AudioSample` | `opensoundscape.sample.AudioSample` |
| `opso.show_tensor_grid` | `opensoundscape.preprocess.utils.show_tensor_grid` |
| `opso.annotate` | `opensoundscape.visualization.annotate` |
| `opso.SpatialEvent`, `opso.SynchronizedRecorderArray` | `opensoundscape.localization` |

- Some modules became private and now only exist as deprecated forwarding paths: `ml.base_model`, `ml.safe_dataset`, `preprocess.io`, `logging` (now `_logging`). `ml.utils` and `preprocess.utils` keep their public functions only.
- `import opensoundscape` no longer changes PyTorch's multiprocessing sharing strategy globally; it is set when OpenSoundscape creates its dataloaders.
- `from opensoundscape.ribbit import ...` keeps working; `opensoundscape.ribbit` is now the RIBBIT function (also available as `opensoundscape.signal_processing.ribbit`).
