# Migration plan: public / advanced / private API tiers (issue #1260)

Status: draft for discussion. Baseline: `develop` @ v0.13.2.

## 1. Goal

Adopt three explicit API tiers:

| Tier | Where | Stability promise |
|---|---|---|
| 1. Public | names in `opensoundscape/__init__.py` (`opso.X`) | stable within a major version; docs and tutorials focus here |
| 2. Advanced | explicitly imported modules, e.g. `opensoundscape.signal_processing`, and the namespaces `ml`, `preprocess`, `localization`, `annotations` (also reachable as `opso.ml` etc.) | stable within a minor version; may change in a minor release (with deprecation warnings where practical) |
| 3. Private | underscore-prefixed modules/names, e.g. `opensoundscape._localization_utils` | no guarantees |

## 2. Current state (findings)

**`__init__.py` exposes everything.** It does `from . import ...` for 16 submodules, then also hoists `cnn`, `cnn_architectures`, `shallow_classifier`, `song_space`, `preprocessors`, `actions` to the top level, plus ~25 classes/functions. So `opso.ml.cnn.SpectrogramModule`, `opso.utils.*`, `opso.logging.*` etc. are all de facto public today. Tier 2 requires *removing* eager submodule imports, which is the breaking part.

**Submodule `__init__`s are also eager.** `ml/__init__.py` imports 12 submodules, `preprocess/__init__.py` 6, `localization/__init__.py` 5 and re-exports 9 names. `ml/__init__.py` also has a global side effect (`torch.multiprocessing.set_sharing_strategy("file_system")`) that currently runs on any `import opensoundscape`.

**No private surface to speak of.** Underscore-prefixed names exist only as individual functions (`_check_or_set_model_id`, `_require_hoplite`, `_version_mismatch_warn`, `_infinite_dataloader`, `_ingest_samples_argument`, `_find_matching_window_ids`, ...). There are no private modules, no `__all__` anywhere, and no deprecation machinery (no `DeprecationWarning` in the package).

**Cross-module coupling that tier 3 must respect.** Several "public-looking" modules import private helpers from each other (`ml/cnn.py` and `ml/shallow_classifier.py` -> `vector_database._require_hoplite`; `preprocess/overlay.py` -> `ml.datasets._ingest_samples_argument`; `ml/datasets.py` -> `vector_database._find_matching_window_ids`). Also a layering inversion: `preprocess/overlay.py` imports from `ml.datasets`, and `ml/base_model.py` imports from `preprocess`.

**Module paths are baked into serialized artifacts (the main risk).** `preprocess/io.build_name()` writes `f"{obj.__module__}.{qualname}"` into saved models and preprocessor configs (`cnn.py:421,1166,1672,1681`; `actions.py:161,260`; `preprocessors.py:331`). Registries (`ACTION_CLS_DICT`, `ACTION_FN_DICT`, `PREPROCESSOR_CLS_DICT`, `MODEL_CLS_DICT`) are keyed by those strings. Pickled models (`save(pickle=True)`, `torch.save` of whole objects) also record module paths. `preprocessors.py:1107` already contains a hand-rolled path-rewrite for the legacy spectrogram. **Moving or renaming any module that defines a registered class/function breaks loading of existing saved models and configs** unless an alias is kept. Models saved under the user-facing docs are an explicit compatibility concern.

**Docs and tests lean on tier-2 paths.** Tutorials/tests reference `opensoundscape.ml.*` (13+), `opensoundscape.preprocess.preprocessors`, `opensoundscape.audio`, `opensoundscape.annotations`, etc. Some tutorials use attribute-style access that depends on eager imports (`opso.utils.make_clip_df`, `opso.export.to_onnx_program`). Sphinx autodoc (`docs/source/*.rst`) documents every module via `automodule`, with no distinction between tiers.

## 3. Design decisions to make up front

1. **Tier-2 definition = "importable module, not attribute of `opso`".** Do we keep top-level convenience submodules (`opso.audio`, `opso.spectrogram`)? Recommendation: tier-1 is *names*, not modules. Drop attribute access to submodules, but keep the module files where they are, so that `import opensoundscape.audio` still works and serialized paths stay valid.
2. **Do not move files in the first pass.** Existing module locations define the tier-2 API *and* the serialization keys. Introduce tiers by controlling exports, naming, and documentation first. Only create new private `_modules` for code that is genuinely internal, and leave a re-export at the old path.
3. **Lazy submodule access vs hard removal.** Use a module-level `__getattr__` (PEP 562) in `__init__.py` that lazily imports a legacy submodule and emits a `DeprecationWarning`, rather than failing immediately. This gives a soft landing for `opso.utils`, `opso.cnn`, etc., and lets us remove the sharing-strategy import-time side effect. **Exception: the four namespaces** (`ml`, `preprocess`, `localization`, `annotations`) are intended tier-2 entry points, so `opso.ml` etc. keep working via the same lazy `__getattr__` *without* a warning, and `__dir__` lists them so they appear in `opso.<tab>` (scipy does the same). Other tier-2 modules need an explicit import. **None of this speeds up `import opensoundscape`**: tier-1 names such as `Audio` and `SpectrogramClassifier` still import librosa, scipy, torch, torchvision and sklearn eagerly (measured: ~3.6 s warm). Making tier-1 names lazy and deferring heavy imports inside modules is a separate effort, tracked in its own issue (out of scope here).
4. **Versioning.** The tier-1 promise only means something once a major version exists. Today the project is 0.x. Proposal: add tiers + deprecations in the next release(s) (nominally 0.14, 0.15; these may not both ship before 1.0), then declare the tier-1 contract binding from 1.0. Until 1.0, state the contract in the docs as "intended".
5. **Where `__all__` is used (and where it is not).** Follow the underscore convention as the primary mechanism, with `__all__` only where an underscore cannot express intent (this matches numpy/sklearn/scipy/librosa, which use `__all__` in top-level and re-exporting namespace modules, with private `_implementation` files behind them):
   - `opensoundscape/__init__.py`: **`__all__` is the tier-1 list**. It is a re-export file, and changing tier 1 should be a deliberate edit to one place.
   - Namespace packages that re-export names defined elsewhere (`localization/__init__.py`, `ml/__init__.py`, `preprocess/__init__.py`, annotations if it becomes a package): define `__all__` listing the curated re-exports.
   - Modules that *define* their own names (`signal_processing.py`, `ml/cnn.py`, `audio.py`, ...): **no `__all__`**. Public = defined in this module and not prefixed `_`. Imported names (`np`, `torch`, helper imports) are not API even though they are accessible as attributes. A second hand-maintained list would be the fragile part.
   - `__all__` does not change IDE attribute completion (`audio.<tab>` uses `dir()`/static analysis, not `__all__`); it drives `import *`, re-export recognition by type checkers in `py.typed` packages, and docs/snapshot tooling.
6. **Namespaces.** Tier 2 is "sklearn-style": users may import from any non-underscore module, and the namespaces `localization`, `annotations`, `ml`, `preprocess` additionally re-export a curated set of names. For namespaces whose submodules are also public (currently all of them), both paths (`opensoundscape.localization.SpatialEvent` and `opensoundscape.localization.spatial_event.SpatialEvent`) are tier 2. Making the implementation files private (sklearn's `_ridge.py` pattern, with `__module__` pinned to the namespace so serialization keys are independent of file layout) is a possible long-term direction, not part of this effort. No separate `opensoundscape.advanced` namespace.
7. **Serialization keys.** Decide whether to decouple saved class identifiers from `__module__`. Recommendation: keep `build_name` as is, but add an alias table (see Phase 3) so old and new paths both resolve.

## 4. Proposed tier assignment

### Tier 1: `opso.*` (the only names guaranteed stable)

Tier 1 is names, not modules. Final list, `__all__` in `__init__.py` is its executable statement:

- Audio and spectrograms: `Audio`, `Spectrogram`, `MelSpectrogram`
- Models: `SpectrogramClassifier`, `CNN` (legacy alias), `load_model`, `MLPClassifier`, `SongSpace`, `ONNXModel`
- Preprocessing: `Action`, `SpectrogramPreprocessor`, `AudioPreprocessor`
- Annotations: `BoxedAnnotations`, `CategoricalLabels`
- Utilities: `set_seed`, `show_tensor`
- Sample data: `birds`, `birds_path`
- Visualization: `inspect`, `explore_features`, `explore_histogram`
- `__version__`

**Demoted to tier 2 (per maintainer review):**

| Name | New home |
|---|---|
| `LightningSpectrogramModule` | `ml.lightning` |
| `show_tensor_grid` | `preprocess.utils` |
| `AudioFileDataset` | `ml` namespace (`ml.datasets`) |
| `AudioSample` | `sample` module (used broadly inside the package) |
| `annotate` | `visualization` |
| `SpatialEvent`, `SynchronizedRecorderArray` | `localization` namespace |

`ONNXModel`, `SongSpace` and `explore_*` stay in tier 1 and will be highlighted in the updated docs. Each demoted name needs a deprecation cycle (lazy `__getattr__` + `DeprecationWarning`) like any other removal.

### Tier 2: public-but-advanced modules (import explicitly)

`annotations`, `audio`, `spectrogram`, `signal_processing`, `ribbit`, `metrics`, `data_selection`, `visualization`, `utils` (curate), `sample`, `ml.{cnn, cnn_architectures, datasets, dataloaders, loss, cam, shallow_classifier, song_space, lightning, onnx_model, export, sampling, schedulers}`, `preprocess.{actions, action_functions, preprocessors, overlay, img_augment, tensor_augment}`, `localization.{localization_algorithms, spatial_event, position_estimate, synchronized_recorder_array, audiomoth_sync}`, `vector_database` (public functions only).

Within each of these, apply the same rule at name level: a function/class **defined in the module** and not prefixed `_` is tier 2. Names merely imported into a module (`np`, `torch`, helper imports) are not tier 2. For namespace packages (`localization`, `annotations`, `ml`, `preprocess`) the `__all__` list is the curated tier-2 re-export surface, and the submodules remain tier 2 too (see section 3, item 6).

### Tier 3: private

Rename or prefix as private:

- **Internal helpers already prefixed `_`** (no change): `_require_hoplite`, `_check_or_set_model_id`, `_find_matching_window_ids`, `_ingest_samples_argument`, `_version_mismatch_warn`, `_infinite_dataloader`, `_warn_output_size`, `_check_classes_inference`.
- **Module candidates to make private** (the only ones I'd move; each needs an alias at the old path, see Phase 3):
  - `ml/base_model.py` -> `ml/_base_model.py` (`BaseModule` is an implementation base class)
  - `ml/safe_dataset.py` -> `ml/_safe_dataset.py`
  - `ml/utils.py` -> `ml/_utils.py` (grab-bag: split public-worthy pieces such as `collate_audio_samples_to_tensors`, `cas_dataloader`, `check_labels` out if wanted)
  - `preprocess/io.py` -> `preprocess/_io.py` (serialization helpers; **but** `build_name` strings embed `__module__` of the *registered objects*, not of `io`, so this move is safe)
  - `preprocess/utils.py`: keep `show_tensor`/`show_tensor_grid` public (tier 1/2), move `get_args`, `get_reqd_args`, `PreprocessingError` helpers to `_utils` or underscore names
  - `scipy_legacy_spectrogram.py` -> keep path (registered class paths embedded in saved preprocessors) but mark as legacy/private in docs
  - `localization/utils.py` is an empty file -> delete
  - `logging.py` (wandb helpers) -> private (`_logging.py`); it also shadows the stdlib name, which is a hazard
- **Names within modules** (e.g. `utils.py` contains tier-2 functions `make_clip_df`, `generate_clip_times_df`, `set_seed` next to purely internal ones such as `cast_np_to_native`, `identity`, `overlap`, `sigmoid`): leave the file, prefix internal-only functions with `_` only if grep shows they aren't used in tutorials/tests/downstream repos; otherwise document them as tier 2.

## 5. Phased plan

### Phase 0: inventory and safety nets (no behavior change)

1. Generate the actual API inventory: for each module list top-level public names; mark tier 1/2/3 in a checked-in table (e.g. `docs/api_tiers.md`).
2. Add **serialization back-compat tests** *before* changing anything: save a small model/preprocessor with the current release and commit a fixture (non-pickled `.model` + preprocessor JSON + one `pickle=True` file). Tests load them with `load_model` and `from_dict`. These fixtures are the regression guard for every later phase.
3. Add an **import-surface test**: assert `set(opensoundscape.__all__)` equals the documented tier-1 list, and that `import opensoundscape` doesn't import `torch.multiprocessing` side effects unexpectedly (optional).
4. Search downstream: GitHub code search for `opensoundscape.` in dependents (e.g. bioacoustics-model-zoo, sister repos) to learn which tier-2 paths are in real use. Anything widely used gets promoted to tier 1 or explicitly committed to tier 2.

### Phase 1 (0.14): declare tiers, add warnings, break nothing

1. Define `__all__` in `__init__.py` (tier-1 names only) and in the namespace `__init__.py` files that re-export (see section 3, item 5). Do not add `__all__` to modules that define their own names.
2. Replace eager `from . import X` lines with a PEP 562 `__getattr__` mapping of legacy attribute names -> modules. On access, import lazily and emit `DeprecationWarning`: "`opso.utils` is no longer imported automatically; use `import opensoundscape.utils`". The four namespaces (`ml`, `preprocess`, `localization`, `annotations`) are lazy but warning-free (section 3, item 3). Names that are still tier 1 (e.g. `opso.Audio`) are imported eagerly and unaffected. Add `__dir__` returning the tier-1 names plus the four namespace names, so `opso.<tab>` shows them and nothing else.
3. Same pattern for `ml/__init__.py`, `preprocess/__init__.py`, `localization/__init__.py`. Keep `localization`'s re-exports for the names we choose to keep as tier 2 conveniences; document which. Move the `set_sharing_strategy("file_system")` side effect out of `preprocess/__init__.py`/`ml` import time into the places that actually build DataLoaders (or `ml/_utils`), because the import-time global side effect is an API smell. Check this doesn't change behavior for users who rely on it implicitly (it should be called wherever `SafeAudioDataloader`/`cas_dataloader` are created).
4. Add private-prefixed names/modules (section 4) with backwards-compat shims at the old paths (`ml/safe_dataset.py` containing `from ._safe_dataset import *` plus `DeprecationWarning`). Keep the **same `__module__`** for registered classes by *not* moving them in this phase; only move internal helpers.
5. Write the policy docs (below) and replace the module docstring of `__init__.py` with a short orientation map: tier-1 names via `__all__`, the four namespaces and a few example tier-2 modules (`signal_processing`, `ribbit`, `metrics`), and a one-paragraph statement of the three tiers. Keep it to namespaces and examples, not a full module list, so it doesn't go stale; the complete list lives in the docs (Phase 2).

### Phase 2 (0.14/0.15): docs and tutorials

1. Rewrite tutorials and README to use only tier-1 names (`opso.X`). Where a tutorial needs a tier-2 function, import it explicitly and label it "advanced". Fix attribute-style usages found in the review (`opso.utils.make_clip_df`, `opso.export.to_onnx_program`, `opensoundscape.CNN.embed`).
2. Sphinx: restructure `docs/source/*.rst` into "API reference" (tier 1: `autosummary` of `__all__`) and "Advanced API" (tier 2 `automodule`s). Group the Advanced API by purpose (audio and spectrograms, annotations, ML, localization, utilities), not alphabetically, and give every tier-2 module a one-line docstring, which autosummary uses as its description. Link the Advanced API from the tier-1 reference and the README, since tier-2 modules are no longer discoverable through `opso.<tab>`. Exclude tier-3 modules from autodoc; they should not appear in the reference at all. Add a CI test that every non-underscore module under `opensoundscape/` appears in the Advanced API pages (or in an explicit exclusion list), so a new public module cannot ship undocumented. Add an `api_stability.md` page describing the three tiers and the version guarantees; link from README and `docs/index.rst`.
3. Update `CONTRIBUTING`-style guidance (and `CLAUDE.md` if present): new code defaults to private; promoting a name to tier 1/2 is a deliberate, reviewed change.

### Phase 3: serialization compatibility (do before any module moves)

1. Add `ALIASES` handling in the registries: `ACTION_CLS_DICT`, `ACTION_FN_DICT`, `PREPROCESSOR_CLS_DICT`, `MODEL_CLS_DICT` lookups should consult an alias dict `{old_path: new_path}` (generalizing the existing legacy-spectrogram rewrite at `preprocessors.py:1107`).
2. For pickled models, either leave a thin module at the old path that re-exports the moved symbols (pickle resolves by `module.qualname` import, so a re-export is sufficient) or register `sys.modules` aliases. This is the only way old `pickle=True` files keep loading; note the existing docs already say pickled models may not be portable across versions, so this is best-effort.
3. Keep alias modules for at least two minor versions; the CI fixture tests from Phase 0 enforce this.

### Phase 4 (0.15): remove deprecated access

Remove the lazy `__getattr__` shims and deprecated module-path shims scheduled in the 0.14 release notes. Keep serialization aliases (cheap, high value) indefinitely, or until 1.0.

### Phase 5 (1.0): bind the contract

- Tier-1 `__all__` becomes semver-stable; renames/removals require a major bump.
- Add a CI check (e.g. a snapshot of `opso.__all__` and signatures of tier-1 objects via `inspect`/`griffe`) that fails on unintentional tier-1 changes, so a reviewer must explicitly update the snapshot.
- Tier-2 snapshot check runs on minor bumps with a warning-only mode. Use `griffe` to derive the public surface from the underscore convention (names defined in the module) plus `__all__` where present, so no extra list has to be maintained and leaked imports are not counted.

## 6. Work breakdown (PR-sized)

1. PR A: back-compat fixtures + tests (Phase 0). *No source changes.*
2. PR B: tier inventory doc + `api_stability` docs page (reviewable policy, no code).
3. PR C: `__all__` + lazy `__getattr__`/`__dir__` (warning-free for the four namespaces) + deprecation warnings in the four `__init__.py` files; `__init__.py` docstring map; move the sharing-strategy side effect.
4. PR D: private-module renames with shims (`_base_model`, `_safe_dataset`, `_utils`, `_io`, `_logging`; delete empty `localization/utils.py`).
5. PR E: alias tables for registries / pickles (can land before D if preferred).
6. PR F: tutorials/README/Sphinx restructure, plus the docs-coverage CI test. Notebook CI (`.github/workflows/tutorial_notebooks.yml`) validates it.
7. PR G (next minor): remove deprecated shims; update changelog.

Revision: this will all happen in a branch before a PR to develop. 

## 7. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Existing saved models/preprocessors fail to load after a path change | Don't move registered classes; alias tables; fixture tests from Phase 0 |
| Pickled models break | Re-export shims at old module paths; document that `pickle=True` is not a stable format |
| Tier 2 is hard to find once eager imports are removed | Namespaces stay in `opso.<tab>` via `__dir__`; `__init__.py` docstring map; grouped Advanced API docs with a CI coverage test (Phase 1, 2) |
| Users relying on `opso.<submodule>` attribute access | Lazy `__getattr__` with `DeprecationWarning` for a full minor cycle; changelog entry with exact replacements |
| Circular imports when removing eager imports (e.g. `audio.py` does `import opensoundscape`; `ml/cnn.py` and `ml/base_model.py` use `opensoundscape.__version__`) | Replace `import opensoundscape` usage with `from opensoundscape import __version__` or a `_version.py`, resolving this before Phase 1 |
| Layering inversion (`preprocess/overlay` -> `ml.datasets`) becomes visible once imports are lazy | Move `_ingest_samples_argument` to a shared private module (`_sample_utils`) |
| Downstream packages (model zoo, user scripts) import tier-2 paths | Phase 0 dependent search; promote widely used paths into the tier-2 promise explicitly |
| Docs drift back to leaking internals | Tier-1 `__all__`-driven autosummary; `griffe` snapshot test of the underscore-derived surface |
| Users expect this work to speed up `import opensoundscape` | It will not (tier-1 names still import torch/librosa/sklearn); tracked in a separate import-time issue |
| Downstream release coordination | Release bioacoustics-model-zoo alongside the opso release that carries deprecations; Dipper adapts afterwards |
| `logging.py` name collides with stdlib | Renaming to `_logging` in Phase 1 shim path |


