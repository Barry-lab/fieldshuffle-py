# gridscore

Grid-cell scores in one place: the spatial autocorrelogram, **every gridness definition the Barry
lab uses behind one function**, and the two shuffle tests of Barry & Burgess (2017), the field
shuffle and the time-shift shuffle. Only `numpy` and `scipy` are required.

This package started as `fieldshuffle-py`, the Python port of the MATLAB field-shuffle analysis
of the paper below, and was renamed `gridscore` when the lab's other gridness implementations were
merged into it. The old GitHub URL (`Barry-lab/fieldshuffle-py`) redirects here, and
`import fieldshuffle` still works (it is an alias of `gridscore`).

## The paper
Barry C, Burgess N (2017). To be a grid cell: shuffling procedures for determining "gridness".
bioRxiv. https://doi.org/10.1101/230250

If you use the field shuffle, please cite the paper above and link to this repository.

## Install

    pip install "gridscore @ git+https://github.com/Barry-lab/gridscore"

or, for development, `pip install -e .[test]` in a clone. Python >= 3.9. Exact reproduction of
the stored MATLAB Brandon-corrected values needs scipy >= 1.16 (see "Validation").

## Gridness: one entry point

    import gridscore
    sac = gridscore.autocorrelogram(rate_map)          # MATLAB xPearson; NaN = unvisited bin
    g = gridscore.gridness(sac)                         # "standard" (the lab default)
    g = gridscore.gridness(rate_map, method="expanding", input="ratemap")
    gs = gridscore.gridness(stack_of_sacs, method="brandon")   # 3-D input -> array, batched

| `method` | definition |
|---|---|
| `"standard"` (default) | Sargolini-style gridness of `fs_fastGridness.m` (Barry & Burgess 2017): disc out to the edge of the six central fields, centre removed. The literature threshold 0.3 refers to this kind of score. |
| `"expanding"` | `fs_fastGridness.m` expanding gridness (Langston et al. 2011): max over growing annuli starting at the first minimum of the radial profile. |
| `"brandon"`, `"brandon_expanding"` | the two above after Brandon et al.'s (2011) ellipse correction (`brandonRegEcc.m`). |
| `"multigridness"`, `"multigridness_expanding"` | `multiGridness.m` (Killian-style peaks, continuous radius; expanding inner radius = half the mean peak distance). Moved here from the lab's general library. |
| `"square"` | 4-fold (square-grid) gridness of `sacProps90deg.m`: corr(90) minus max(corr(45), corr(135)) over the fields of the four closest peaks. Moved here from the lab's general library. |
| `"max_over_radii"` | max over outer radii R (every `step`=2 bins) of the annulus [r0, R] gridness; fast batched numpy (~0.4 ms per 50x50 map). Close to `"expanding"`. |

Standard and expanding-type scores differ systematically: expanding-type scores are higher, also
on noise and place-cell maps. A fixed threshold such as 0.3 is only meaningful for `"standard"`;
for any method, compare a cell with a shuffle null scored with the same method.

Options: `input="sac"|"ratemap"`; `backend="auto"|"faithful"|"fast"` for the four fs methods
(`faithful` = literal MATLAB port, one map at a time; `fast` = batched FFT version, equal to
~1e-12 for standard/expanding, while Brandon scores can move on a few maps because the ellipse fit
makes discrete choices; `auto` = faithful for one map, fast for a stack); `legacy_peaks=True`
reproduces the peak rule from before the 2017 fix; `step` for `"max_over_radii"`.

## Shuffles

**Both shuffles, as in the paper** (time-shift and field shuffle of one cell, gridness of the real
map and the 95th percentile of each null):

    res = gridscore.master_analysis(xy, spk_pos, bin_size, n_shuf=100,
                                    window=(minx, maxx, miny, maxy), rng=0, backend="fast")
    res.grid           # (4,)   [std, brandon_std, exp, brandon_exp] of the real map
    res.p_val          # (4, 2) 95th percentile of [time, field] shuffles ("pVal", not a p value)
    res.grid_frm_shuff # (4, 2, n_shuf)

`spk_pos` are **1-based** position-sample indices (as in MATLAB). `backend="faithful"` is the
literal transliteration (oracle), `"fast"` the batched version, deterministic for any `n_jobs`.

**Field shuffle on arrays** (no spikes needed, e.g. imaging or model units):
`gridscore.FieldShuffler(occ_raw, num, seg_sigma_bins=3.0, order="C"|"F", on_error="identity"|"raise")`;
`.indices(rng, n)` returns `(n, ny*nx)` source indices (`occ.ravel(order)[idx]`,
`num.ravel(order)[idx]`); unvisited bins never move; `.n_fields`, `.n_errors`.

**Time-shift shuffles**: `gridscore.time_shift_spikes` (the paper's spike-train rotation,
MATLAB-faithful), and for activity matrices recorded in several streams/sessions
`gridscore.shift_index`, `gridscore.shift_shuffle` and `gridscore.ShiftShuffler` (circular shift
of each unit's activity relative to position, within each stream, by at least `min_shift`
samples; `ShiftShuffler` goes straight to rate-map numerators).

Lower-level entry points: `gridscore.fast.{make_smooth_ratemap_batch, xpearson_auto_batch,
fast_gridness_batch, brandon_gridness_batch, gridness4_batch}`, `gridscore.fs_gridness`
(faithful fs_fastGridness / Brandon port), `gridscore.maxradii`, `gridscore.multigridness`,
`gridscore.timeshift`, `gridscore.shuffle.{ShufflePlan, shuf_fields_batch, shuf_fields_reference}`,
`gridscore.parallel.run_cells`, `gridscore.synth.run_synthetic`, `scripts/run_synthetic.py`,
`bench/bench.py`.

## Validation
- `tests/data/matlab_firstcell_derived.npz` holds what the MATLAB analysis stored for the paper's
  example cell (the 201 rate maps it scored, their gridness and pVal; no raw data). The package
  reproduces all 201 x 4 gridness values to < 1e-10 and the pVal; this runs in the normal test
  suite. With scipy < 1.16 one Brandon value differs by 0.054 (a discrete choice in the ellipse
  fit flips); standard and expanding are unaffected.
- `tests/data/golden_synthetic.npz`: the outputs of every gridness implementation the lab used
  before they were merged here, on 78 synthetic maps; each method reproduces its original
  (`tests/test_api.py`, `test_multigridness.py`, `test_maxradii.py`).
- Tests marked `ref` need the raw example-cell data in `refdata/` (not distributed).

Test: `pip install -e .[test]`, then `python -m pytest -q` (or one file at a time).

## Original MATLAB code
The MATLAB code of the field-shuffle analysis is included, unchanged, in `matlab_ref/`
(from Barry-lab/Universal_Matlab @ 7c256ae). `matlab_ref/fs_masterAnalysis.m` is the entry point.

| MATLAB | Python |
|---|---|
| `fs_masterAnalysis` | `master_analysis` |
| `fs_fastGridness` | `gridness(method="standard"/"expanding")`; `fs_gridness.fast_gridness` (faithful), `fast.fast_gridness_batch` |
| `brandonRegEcc`, `regularise_eliptic_grid` | `gridness(method="brandon"/...)`; `fs_gridness.brandon_reg_ecc`, `fs_gridness.regularise_eliptic_grid` |
| `multiGridness` | `gridness(method="multigridness"/...)`; `multigridness.multigridness` |
| `fs_fixWatershed`, `fs_binMembLoc` | `fields.fix_watershed`, `fields.bin_memb_loc` (`fields.segment_fields`) |
| `fs_shufFields` | `shuffle.shuf_fields_reference` (literal), `shuffle.ShufflePlan` (fast, bit-identical) |
| `xPearson` | `autocorrelogram`; `sac.xpearson`, `fast.xpearson_auto_batch` |
| `make_smooth_ratemap` | `smoothing.make_smooth_ratemap`, `fast.make_smooth_ratemap_batch` |
| `bin_data`, `histnd` | `binning.bin_position / bin_dwell / bin_spikes`, `binning.histnd` |
| `imregionalmax/min`, `bwlabel`, `imrotate`, `interp2`, `watershed` | `imgproc.*` (scipy only) |
| `genSynData_*` | `synth.*` |

## Deviations (details in DEVIATIONS.md)
numpy RNG instead of MATLAB's; own Meyer watershed; imrotate conventions decided empirically
(fill-blend bilinear, counter-clockwise, 'loose' size from the pixel-edge bounding box); MATLAB
error cases return NaN or raise `FieldShuffleError`; MATLAB bugs (time-shuffle `rot==0 -> nLpForShuf`,
field-shuffle reflection, Brandon absolute-coordinate polar angles) are kept by default behind
flags; the fast backend uses FFT with a direct-arithmetic fallback for ill-conditioned maps and
is only equal to the faithful one up to the conditioning of the (discrete, tie-prone) gridness
pipeline - see `notes/phase2_numbers.md`. A Python port of the original MATLAB analysis, checked
against it on synthetic and reference data; not bit-identical everywhere. Please report problems
through GitHub Issues.

## Licence
MIT; see `LICENSE`.
