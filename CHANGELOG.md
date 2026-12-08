# Changelog

All notable changes to OpenSoundscape are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

This changelog begins after v0.13.2; for earlier changes, see the
[GitHub releases](https://github.com/kitzeslab/opensoundscape/releases) and git history.

## [Unreleased]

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

[Unreleased]: https://github.com/kitzeslab/opensoundscape/compare/v0.13.2...HEAD
