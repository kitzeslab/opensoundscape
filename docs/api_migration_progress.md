# API migration progress log (branch `public_api`)

Companion to [api_stability_migration_plan.md](api_stability_migration_plan.md). **Update this file after every meaningful step.** Last updated: 2026-12-03.

Rules: all work stays on `public_api` until the whole refactor is ready to merge into `develop`. Nothing is committed yet (working tree only) unless a "Commits" note below says otherwise. Test command: `python -m pytest tests -q -p no:cacheprovider` (~100 s). Baseline before any change: 718 passed. Use `git mv` for moves. In zsh never name a shell variable `path` (it clobbers PATH).

## Status by plan item

| Plan item | State |
|---|---|
| PR A: back-compat fixtures + tests (Phase 0.2) | DONE: `tests/fixtures/compat/` (generated on v0.13.2, squeezenet1_0 to keep them ~3 MB; `generate_fixtures.py` documents how) and `tests/test_serialization_compat.py` (unpickled + pickled model load, preprocessor JSON, legacy-spectrogram JSON, frozen registry-key snapshot) |
| PR C: `__all__`, lazy `__getattr__`/`__dir__`, deprecations, sharing-strategy side effect | DONE (see "What changed") |
| PR D: private renames with shims | DONE: `ml/_base_model`, `ml/_safe_dataset`, `ml/_utils`, `preprocess/_io`, `preprocess/_utils` (new, split), `_logging`; `localization/utils.py` deleted |
| PR E: registry alias tables (Phase 3) | NOT STARTED. Not needed yet because no registered class/function was moved (registry snapshot test passes). Needed before any future move of registered code. |
| PR B: `docs/api_tiers.md` inventory + `api_stability.md` page | NOT STARTED |
| PR F: tutorials/README/Sphinx restructure + docs-coverage CI test | NOT STARTED |
| Import-surface test (Phase 0.3) | DONE: `tests/test_public_api.py` (40 tests; uses fresh subprocesses, ~65 s because each imports torch; consider slimming) |
| Downstream search (Phase 0.4) | NOT STARTED |
| PR G / Phase 4-5 (remove shims, griffe snapshots) | out of scope for now |

Test status at last run: **723 passed** before adding `tests/test_public_api.py`; that file passes separately (40) (also passes with `-W error::DeprecationWarning`, so nothing in tests/package triggers our own deprecation warnings).

## What changed

- `opensoundscape/__init__.py`: tier-1 `__all__` (Audio, Spectrogram, MelSpectrogram, SpectrogramClassifier, CNN, load_model, MLPClassifier, SongSpace, ONNXModel, Action, SpectrogramPreprocessor, AudioPreprocessor, BoxedAnnotations, CategoricalLabels, set_seed, show_tensor, birds, birds_path, inspect, explore_features, explore_histogram, `__version__`). Eager `from . import X` lines removed. PEP 562 `__getattr__`: namespaces `annotations/ml/preprocess/localization` lazy, no warning; legacy submodule attrs (`_DEPRECATED_MODULES`) lazy + DeprecationWarning; demoted names (`_DEPRECATED_NAMES`: LightningSpectrogramModule, AudioFileDataset, AudioSample, show_tensor_grid, annotate, SpatialEvent, SynchronizedRecorderArray) lazy + warning. `__dir__` = `__all__` + namespaces. Docstring has the three-tier map.
  - `_called_by_import_system()` suppresses warnings when the lookup comes from `from opensoundscape import ribbit` (the import system's `hasattr` probe), because that is a legitimate tier-2 import.
  - **Known limitation:** Python sets `opensoundscape.<submodule>` as a side effect of any import of that submodule, so `opso.ribbit` etc. are silent whenever the module was already imported by something else (e.g. `vector_database` is). Warnings are best-effort. Deleting the leaked attributes was rejected: it would break `import opensoundscape.audio; opensoundscape.audio.X`.
- `ml/__init__.py`, `preprocess/__init__.py`: lazy submodules + curated `__all__` re-exports (ml: SpectrogramClassifier, CNN, load_model, AudioFileDataset, SafeAudioDataloader, LightningSpectrogramModule, MLPClassifier, SongSpace, ONNXModel; preprocess: Action, AudioPreprocessor, SpectrogramPreprocessor, show_tensor, show_tensor_grid). `localization/__init__.py`: `__all__` added, still eager.
- `ml/__init__.py` no longer sets `torch.multiprocessing.set_sharing_strategy("file_system")` at import. It is now `ml/_utils._set_sharing_strategy()` (idempotent), called in `SafeAudioDataloader.__init__`, `cas_dataloader`, and `BaseModule.train_dataloader/predict_dataloader`. Not called around `shallow_classifier`'s plain tensor `DataLoader`s (no workers); revisit if needed.
- `opensoundscape/_deprecation.py` (new, private): `warn_deprecated`, `moved_names_getattr` (module `__getattr__` factory), `alias_module` (shim: warns, then replaces itself in `sys.modules` with the real module, so old pickles and class identity keep working).
- Shims at old paths (warn + alias): `ml/base_model.py`, `ml/safe_dataset.py`, `preprocess/io.py`, `logging.py`.
- `ml/utils.py` is now a small public module: `cas_dataloader`, `check_labels`, `collate_audio_samples_to_tensors` (tutorial uses the last one); `apply_activation_layer`/`get_batch` forward to `_utils` with a warning.
- `preprocess/utils.py`: keeps `PreprocessingError` (deviation from plan: users catch it, so it stays public), `show_tensor`, `show_tensor_grid`; `get_args`, `get_reqd_args`, `process_tensor_for_display` moved to `preprocess/_utils.py` (old names forward with a warning).
- Internal imports and tests updated to private paths; docstring examples no longer use `from opensoundscape import preprocessors` / `opso.utils`.
- Fixed a typo in a docstring (`opensoundscappe`).

## Findings / bugs noticed (not fixed)

- Pre-existing: running a default `SpectrogramPreprocessor(use_legacy_spectrogram=True)` fails (`'Spectrogram' object has no attribute 'power_spectrogram'`). The compat test only checks that it loads. Separate issue.
- `ml/cnn.py` imports `opensoundscape` and `wandb_table` twice (harmless duplicates).
- Circular-import risk from plan section 7 did not materialize: `__version__` is the first line of `__init__.py`, so `opensoundscape.__version__` still works. A `_version.py` was not needed.

## Next steps (suggested order)

1. (DONE, kept for reference) `tests/test_public_api.py`: `set(opso.__all__)` equals the list above; every `__all__` name resolves; subprocess checks that `opso.ml/preprocess/localization/annotations` do not warn, demoted names and never-imported legacy modules do warn, `from opensoundscape import ribbit` does not; `import opensoundscape` does not change the torch sharing strategy; old shim paths (`opensoundscape.ml.base_model`, `.safe_dataset`, `.preprocess.io`, `opensoundscape.logging`) import with a DeprecationWarning and resolve to the private module.
2. Phase 2 docs: update tutorials in `docs/tutorials/*.ipynb` and `README.md` (usages found by grep: `from opensoundscape import CNN, preprocessors`, `AudioFileDataset`, `AudioSample`, `show_tensor_grid`/`opso.utils.make_clip_df` in visualization.ipynb, `opso.export.to_onnx_program` in train_cnn.ipynb, `from opensoundscape import Audio, audio` in audio.ipynb, `opensoundscape.CNN.embed` in training_birdnet_and_perch.ipynb). Restructure `docs/source/*.rst` (drop private modules `ml.base_model`, `ml.safe_dataset`, `preprocess.io`, `logging`, `localization.utils`, which now point at deleted/shim paths; split into API reference vs Advanced API); add `docs/api_tiers.md`/`api_stability.md`; add docs-coverage test; update CONTRIBUTING/CLAUDE.md guidance.
3. Registry alias tables (PR E) when any registered module is moved.
4. Phase 0.4 downstream search; changelog entry listing exact replacements.
