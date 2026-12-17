# fieldshuffle-py

Python port of the MATLAB "field shuffle" grid-cell analysis (Barry & Burgess 2017, bioRxiv
10.1101/230250; Barry-lab/Universal_Matlab @ 7c256ae).  Only `numpy` and `scipy` are required
(`scikit-image` is optional, used by a few cross-check tests; `matplotlib` only for the figure
script).  See `SPEC.md` (contract), `DEVIATIONS.md` (every deviation / uncertainty),
`notes/phase1_equivalence.md`, `notes/phase2_numbers.md` (numbers).

## Status
A Python port of the original MATLAB analysis, checked against it on synthetic and reference
data. The two agree closely, but they are not bit-identical everywhere: the known differences and
uncertainties are listed in `DEVIATIONS.md`, and the comparison numbers are in `notes/`. Please
report problems through GitHub Issues.

## The paper
Barry C, Burgess N (2017). To be a grid cell: shuffling procedures for determining "gridness".
bioRxiv. https://doi.org/10.1101/230250

If you use this code, please cite the paper above and link to this repository.

## Original MATLAB code
The MATLAB code that this port reproduces is included, unchanged, in `matlab_ref/`
(from Barry-lab/Universal_Matlab @ 7c256ae). `matlab_ref/fs_masterAnalysis.m` is the entry point;
the table at the end of this README maps each MATLAB function to its Python counterpart.

## What the field shuffle does
A grid cell is tested against two nulls: a *temporal* shuffle (spikes rotated in time) and a
*field* shuffle.  The field shuffle segments the smoothed rate map into fields (watershed of
the sigma=3 bins map, ridges re-assigned to the most similar neighbour), moves every field
peak to a random free bin and re-places the remaining bins of each field, nearest-to-peak first
and round-robin over fields, around the new centre - preserving each field's shape, the
dwell/unvisited pattern and the spike counts.  Gridness (standard / expanding, each with and
without Brandon's ellipse correction) of the real map is compared with the 95th percentile of
100 shuffles of each kind.

## Install / test
    pip install -e .[test]           # numpy, scipy (+ pytest, xdist, hypothesis, scikit-image for tests)
    export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
    python -m pytest -q -n 2         # everything (needs refdata/ for the `ref` tests)
    python -m pytest -q -n 2 -m "not ref and not slow"

## API
    from fieldshuffle.master import master_analysis
    res = master_analysis(xy, spk_pos, bin_size, n_shuf=100, window=(minx, maxx, miny, maxy),
                          rng=0, backend='fast', legacy_peaks=False, n_jobs=1,
                          gridness_types=('std', 'brandon', 'exp', 'brandon_exp'))
    res.grid           # (4,)   [std, brandon_std, exp, brandon_exp] of the real map
    res.p_val          # (4, 2) 95th percentile of [time, field] shuffles ("pVal", not a p value)
    res.grid_frm_shuff # (4, 2, n_shuf)
`spk_pos` are **1-based** pos-sample indices (as in MATLAB).  `backend='faithful'` is the literal
transliteration (oracle); `'fast'` is batched (FFT smoothing/autocorrelation, cached rotation
operators, per-ring statistics) and deterministic for any `n_jobs` (<= 3).

Campaign / generic data (no spikes): `fieldshuffle.campaign.FieldShuffler(occ_raw, num,
seg_sigma_bins=3.0, order='C'|'F', on_error='identity'|'raise')`; `.indices(rng, n)` returns
`(n, ny*nx)` source indices (`occ.ravel(order)[idx]`, `num.ravel(order)[idx]`); static (unvisited)
bins never move; `.n_fields`, `.n_errors`.

Other entry points: `fieldshuffle.fast.{make_smooth_ratemap_batch, xpearson_auto_batch,
fast_gridness_batch, brandon_gridness_batch, gridness4_batch}`, `fieldshuffle.shuffle.{ShufflePlan,
shuf_fields_batch, shuf_fields_reference}`, `fieldshuffle.parallel.run_cells`,
`fieldshuffle.synth.run_synthetic`, `scripts/run_synthetic.py`, `bench/bench.py`.

## MATLAB -> Python
| MATLAB | Python |
|---|---|
| `fs_masterAnalysis` | `master.master_analysis` |
| `fs_fastGridness` | `gridness.fast_gridness` (faithful), `fast.fast_gridness_batch` |
| `brandonRegEcc`, `regularise_eliptic_grid` | `gridness.brandon_reg_ecc`, `gridness.regularise_eliptic_grid` |
| `fs_fixWatershed`, `fs_binMembLoc` | `fields.fix_watershed`, `fields.bin_memb_loc` (`fields.segment_fields`) |
| `fs_shufFields` | `shuffle.shuf_fields_reference` (literal), `shuffle.ShufflePlan` (fast, bit-identical) |
| `xPearson` | `sac.xpearson`, `fast.xpearson_auto_batch` |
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
pipeline - see `notes/phase2_numbers.md`.

## Licence
MIT; see `LICENSE`.
