# Test data

- `matlab_firstcell_derived.npz`: outputs of the original MATLAB analysis for the example cell of
  Barry & Burgess (2017), Fig. 1: the 201 rate maps it scored (`maps`, the real map followed by
  100 time-shuffled and 100 field-shuffled maps, 53 x 53), its gridness of the real map (`grid`,
  [standard, Brandon standard, expanding, Brandon expanding]), of every shuffle (`grid_frm_shuff`,
  4 x 2 x 100: type x [time, field] x shuffle) and the 95th percentiles (`p_val`, 4 x 2). Derived
  values only, no raw recording data. Used by `tests/test_equivalence_ref.py`: the package
  reproduces all 201 x 4 values to < 1e-10.
- `golden_synthetic.npz`: 78 seeded synthetic rate maps (`maps50`: 66 maps of 50 x 50, `maps40`:
  12 maps of 40 x 40; groups: clean and elliptical grids, place-like maps, smoothed noise, maps
  with unvisited NaN blocks; `groups50`, `groups40`) and the gridness every implementation of the
  lab gave for them before they were merged into this package (`<key>_50`, `<key>_40`):
  `F_*` this package's faithful fs_fastGridness port (std, exp, brandon_std, brandon_exp, scale),
  `Fb_*` its batch path, `B_std`/`B_exp` multiGridness from the lab's general library,
  `B_fast_*`/`B_brandon_*` that library's own fs_fastGridness and Brandon ports (superseded),
  `C_fast2`, `C_fast`, `C_r2orig`, `C_r0` max-over-radii implementations (`C_fast_r0`: inner
  radius). Used as golden outputs for the gridness tests.
