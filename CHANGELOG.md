# Changelog

## [0.2.0] - 2026-12-19

### Added
- `gridscore.gridness(x, method=...)`: one entry point for every gridness definition the lab
  uses, `"standard"` (default), `"expanding"`, `"brandon"`, `"brandon_expanding"`,
  `"multigridness"`, `"multigridness_expanding"`, `"max_over_radii"`; SAC or rate-map input,
  one map or a stack.
- `gridscore.autocorrelogram` (MATLAB `xPearson`, direct or FFT).
- `gridscore.multigridness`: multiGridness.m, moved from the lab's general library
  (`barrylab.analysis.grid.gridness`), outputs unchanged.
- `gridscore.gridness(..., method="square")` and `gridscore.multigridness.square_gridness`: 4-fold
  (square-grid) gridness of `sacProps90deg.m`, moved from the lab's general library
  (`square_grid_props`), outputs unchanged.
- `gridscore.maxradii`: max-over-radii gridness, fast batched numpy/scipy implementation,
  identical to the implementation it replaces.
- `gridscore.timeshift`: time-shift shuffles for activity matrices recorded in several streams
  (`shift_index`, `shift_shuffle`, `ShiftShuffler`), and `time_shift_spikes`, a clearer name for
  the paper's spike-train rotation (`master.time_shuffle_spk_pos`).
- Top-level names: `FieldShuffler`, `master_analysis`, `identify_grid_cell`.
- `tests/data/`: derived MATLAB reference values (no raw data) so the MATLAB-equivalence tests
  run on any checkout, and golden outputs of every merged implementation.

### Changed
- Package renamed from `fieldshuffle` to `gridscore` (repository `fieldshuffle-py` -> `gridscore`).
  `import fieldshuffle` and `from fieldshuffle.<module> import ...` keep working (alias, same
  objects).
- The faithful fs_fastGridness module moved from `gridscore/gridness.py` to
  `gridscore/fs_gridness.py`, because `gridscore.gridness` is now the entry-point function.
  `from gridscore.gridness import fast_gridness` and `fieldshuffle.gridness` still work;
  `import gridscore.gridness as m` now gives the function, so use `gridscore.fs_gridness`.
- Python floor lowered from 3.12 to 3.9. Bit-exact reproduction of the stored MATLAB
  Brandon-corrected values needs scipy >= 1.16; with older scipy one of 201 values differs by
  0.054. Standard and expanding gridness are unaffected.
- No number computed by an existing function changed.
