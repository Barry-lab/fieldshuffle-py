# Deviations from, and uncertainties about, the MATLAB code (phase 1, faithful layer)

Source: Barry-lab/Universal_Matlab @ 7c256ae (`matlab_ref/`).  MATLAB is not runnable here,
so everything not covered by the stored `firstCellFig1.mat` results is unverified.

## Deliberate deviations

1. **RNG.**  MATLAB `rand`/`randperm` are replaced by `numpy.random.Generator`.  Shuffles are
   statistically (not bit-wise) equivalent.  `shuf_fields*` / `shuf_fields_reference` take an
   explicit `ShuffleDraws` so they are deterministic and testable.  Draw order per shuffle:
   time-shuffle uniform, then `field_perm`, `centre_perm`, `orient1`, `orient2`.
2. **Watershed.**  MATLAB's `watershed` (mex) cannot be reproduced bit-wise.  `watershed_matlab`
   implements Meyer flooding with (value, insertion-counter) priority and ridge lines = 0;
   plateau tie-handling and seed push order may differ from MATLAB.  Compared with
   `skimage.segmentation.watershed(watershed_line=True)` in `tests/test_imgproc.py`
   (fraction of identical label pixels is printed there).  The stored `firstCellFig1`
   results do not contain the segmentation so this part is unverified against MATLAB; the
   field-shuffle result is only checked statistically (test 2e).
3. **Polar radius ties.**  `r` is `sqrt(dx^2+dy^2)` of integer offsets rather than `hypot`, so
   exact ties between different offsets (e.g. (3,4) vs (5,0)) are bit-identical and therefore
   broken by angle, as intended.  MATLAB's `cart2pol` uses `hypot`; this can only differ if
   `hypot` is not exact on such inputs.
4. **Degenerate cases where MATLAB errors** (we do not crash the analysis):
   * `fast_gridness`: no regional maxima, or empty field mask -> `(nan, nan, gScl)`; no expanding
     mask available (SAC too small) -> `expG = nan`.  (MATLAB: error / empty assignment.)
   * `brandon_reg_ecc` method 2 passes `[m2MajR, m2MinR]` unmodified; `m2MinR` can be complex
     (negative sqrt argument), in which case MATLAB's `interp2` is given a complex query and errors.
     We take `abs` (`complex_scale='abs'`, default) or raise `BrandonComplexScaleError`
     (`complex_scale='raise'`).  Whether this ever occurs on real data is reported in
     `notes/phase1_equivalence.md`.
   * `regularise_eliptic_grid`: negative crop size (rotated map smaller than the input) raises.
   * `shuf_fields_reference`: more fields than movable bins, or a field running out of free bins
     (e.g. a field whose peak is a static/unvisited bin) raise `FieldShuffleError` (MATLAB:
     index/size errors).  Empty field list -> identity.
   * `imregionalmax` of a constant image returns all-True (assumed MATLAB behaviour; only reachable
     for a degenerate SAC).
5. **`identify_grid_cell.m`** references an undefined variable `data` (should be `pos`); we
   implement the intended `isGrid = grid > pVal`.
6. **Time shuffle zero bug kept** (`rotSpkPos==0 -> nLpForShuf`), switch `fix_rot_zero_bug=True`
   uses `T`.  **Reflection quirk kept** in the field shuffle (`fix_reflection=False`).
   **Brandon absolute-coordinate quirk kept** (`fix_centre=False`).
7. `fast_gridness` is not cached via `persistent` variables (results identical).
8. `pos_sample_rate` is passed explicitly (`sample_rate`, default 50); the rotation range uses the
   hard-coded 50 Hz exactly as `fs_masterAnalysis.m` does.
9. `xpearson(method='fft')` is an optional approximation (not used by the faithful tests).

## imrotate conventions (decided empirically)

MATLAB `imrotate(..., 'bilinear', 'crop' | 'loose')` is re-implemented in
`imgproc.imrotate_bilinear`.  The three open conventions were decided by the stored gridness of
the 201 maps of `firstCellFig1.mat` (script `notes/convention_scan.py`; numbers in
`notes/phase1_equivalence.md`):

* **Edge mode: `fill_blend`** (zero-padded bilinear; a sample 0.5 px outside the image gets half
  weight).  `hard` (outside [1,n] -> 0) fails for std gridness (max abs diff 3e-2).
* **Rotation direction: counter-clockwise as displayed (+1).**  Std/exp gridness are insensitive to
  it (SAC is point symmetric) but the Brandon gridness reproduces only with +1.
* **'loose' output size:** bounding box of the rotated *pixel-edge* rectangle (half extents `n/2`,
  not `(n-1)/2`), `out = ceil(2*raw)` per dimension (may be even), pixel centres of the output at
  `(out-1)/2`.  The size formulae recalled from `imrotate.m` ("spec": `2*ceil(raw/2)*2+1` etc.)
  do NOT reproduce the stored Brandon gridness; `edges_ceil` reproduces all 201 x 4 values to
  ~1e-13.  A `1e-9` tolerance is applied inside the `ceil` to protect against round-off noise
  (e.g. cos(90 deg)); MATLAB has none.  Rotations by multiples of 90 deg use `np.rot90`.

## Uncertainties (unverifiable without MATLAB)

* ~~Even-sized kernels in `imfilter(..., 'same', 'conv')`~~ **RESOLVED (phase 3, by derivation).** MATLAB
  rotates `h` by 180 degrees and correlates with centre `floor((m+1)/2)` of the ROTATED kernel, which
  equals `conv2(a, h, 'same')`: `full[i + floor(m/2)]` (0-based), e.g. m=2: `out[i] = full[i+1]`.
  The phase-1/2 code used the centre of the unflipped kernel (off by one bin for even kernels; the
  critic's probe p4).  Fixed in `smoothing.imfilter_same_conv` and the FFT/cropped fast paths; odd
  sizes (53x53 real data) unchanged and still reproduce MATLAB.  NOTE: the synthetic regression of
  phase 2 (50x50 maps, even kernel) was run before this fix; the fix shifts real and shuffled rate
  maps consistently by one bin and is expected to change results only at the noise level.
* **`imregionalmax` plateau semantics at the image border** (borders are not treated as lower
  pixels) - consistent with the equivalence on 804 stored values (legacy peaks).
* **`bwlabel` label numbering** only matters through equality of labels at a pixel; we number by
  column-major first pixel anyway.
* **MATLAB `mod`/`round`** edge cases at exact half integers / quotient round-off are not special-cased
  (`round` is half away from zero; `mod` is `numpy.mod`).
* **`prctile` with NaN**: NaNs are ignored (Statistics Toolbox behaviour); all-NaN -> NaN.

## Phase 2 (fast layer) additions

10. **scikit-image optional.**  `imregionalmax/min` default to an exact scipy/numpy implementation
    (a pixel is not maximal if a neighbour is higher; this is propagated through equal-valued
    neighbours until stable).  Tested equal to `skimage.morphology.local_maxima/local_minima`
    (8- and 4-connectivity, borders allowed) on 800 random integer images with many plateaus.
    The 'meyer' watershed and the whole package import without skimage (tested).
11. **Fast backend is not bit-identical to the faithful one.**  FFT smoothing/autocorrelation have
    ~1e-16 relative round-off; the Pearson coefficient of lags whose overlap region has (near)
    zero variance (sparse rate maps with large zero regions) amplifies it.  Such maps (detected
    from an a-priori error estimate, 7-50% of maps of sparse cells) are recomputed with direct
    convolution (cropped kernel / bounding-box arithmetic, equal to the faithful result up to
    summation order; `exact_fallback=True` uses the literal faithful functions).  Residual
    differences: the discrete decisions of the gridness pipeline (regional-maximum ties, the
    `sac<=0` clamp, Brandon's resampling of the whole SAC) react to ~1e-13 differences, so a
    few percent of maps of sparse cells differ by more than 1e-8 in the std/Brandon gridness
    (exp gridness is more robust).  Given the SAME autocorrelogram `fast_gridness_batch` equals
    `fast_gridness` to 2e-14.  The same chaos exists between two direct summation orders, i.e. it
    is a property of the algorithm, not of the port.
12. **Smoothed spike maps are cleaned** in the FFT smoothing (negative values clipped, values below
    1e-13*max set to 0, all-zero input -> exactly 0).  The faithful kernel is exactly zero beyond
    ~12 bins so the faithful result has genuine tails of 1e-16..1e-13 relative size that the FFT
    cannot represent; maps where they matter are the ill-conditioned ones handled by item 11.
13. **Per-shuffle seeding.**  The fast backend (and `seeding='per_shuffle'` of the faithful one)
    uses one child `SeedSequence` per shuffle; shuffles are processed in blocks of 20 that never
    straddle workers, so results are bit-identical for any `n_jobs`.
14. **Fast shuffle ordering** uses one stable argsort of `rank(r)*8 + theta` instead of
    `lexsort((theta, r))`: identical as long as distinct bins at equal r differ in angle by
    >> 1e-12 (true for all offsets < 1e4 bins).  Verified bit-identical to the reference on 376
    random cases.
15. **Synthetic regression** was run with `legacy_peaks=True` (the stored synthData of Nov 2017
    predates the 7c256ae peak rule) and gridness types std + exp only (Brandon excluded for run
    time; its equivalence is tested separately).

## Phase 3 additions

16. **Signed activity (`campaign.FieldShuffler`).**  The faithful segmentation assumes rates >= 0
    (unvisited bins are set to 0 before `watershed(-rm)`); with negative rates the unvisited
    0-plateau becomes a regional maximum, field peaks land on static bins and every shuffle
    degenerates to the identity.  `FieldShuffler` therefore segments on `num - m*occ`
    (`m` = minimum raw visited rate, applied only if `m < 0`; exactly `rm - m` after smoothing).
    `segment_fields(..., shift_negative=False)` keeps the literal behaviour by default.
    `FieldShuffler.n_errors / n_shuffles / error_fraction` count shuffles that degraded to the identity.
17. **Near-constant correlations are NaN.**  `gridness._corr` (and the fast layer) return NaN when a
    vector's std is below 1e-10 * max|x| (MATLAB's `corr` is NaN only for EXACTLY constant input and
    returns round-off noise otherwise).  Brandon gridness of an all-NaN/constant SAC (silent cell) is
    NaN in both backends (literal MATLAB regularises the constant map and scores interpolation
    artefacts at the zero-filled border).  NaN-ignoring `min/max` is kept literally, so a gridness may
    still be a number when only some of the five correlations are NaN.
18. `fast_gridness_batch`: expanding-mask correlations from ring sufficient statistics fall back to
    the direct centred formula where the masked variance is < 1e-6 of the centred second moment or
    < 1e-16 of the raw mean square (near-constant SACs), fixing a precision loss found by the critic.
19. `imgproc.imregionalmax(backend='skimage')` had lost its import (NameError); fixed and tested.

## Phase 3 close-out (11 Dec 2026, finishing job)
20. **Full test suite after the last critic edits** (`OMP_NUM_THREADS=2 python -m pytest -q -n 2`, `.venv`, Wintermute, 635.9 s): **166 passed, 3 xfailed, 0 failed**.  No fix was needed.  The 3 xfails are the known
    statistical-fluctuation cases of the synthetic regression (`test_real_gridness_distribution_ks[70]`, `test_pattern_field_fpr_at_most_10_percent[60]` and `[70]`; 200-cell estimates 11-11.5% vs 7% stored, CIs contain 10%;
    `notes/phase2_numbers.md`).  The Phase 2 synthetic numbers predate the even-kernel `imfilter` fix (item in Uncertainties) and were not re-run.
    The scorer r3 results of the earlier job (`digests/r3_validation_20261211`, 11:48) also predate the phase-3 edits; they were recomputed in this job.

## Live-MATLAB check attempt (14 Dec 2026) — see `notes/matlab_live_check_20261214.md`
21. **MATLAB R2019a on the Mac mini cannot be started**: the licence files in `/Applications/MATLAB_R2019a.app/licenses/` expired on 30-Jul-2025 and are bound to other host IDs (MACs `985aebdabc8a`, `ac293a9a8c11`; the mini is `d0:11:e5:c9:4a:de`); the launcher fails with "Activation cannot proceed" (and, without `arch -x86_64 ... -maci64`, with "could not determine the machine architecture").  All "unverifiable without MATLAB" items above therefore **remain unverified**: watershed plateau/tie handling (item 2), even-kernel `imfilter` (derivation only), `imregionalmax` borders, `bwlabel`, `mod`/`round`, `prctile`.
22. **Watershed proxy** (not MATLAB): own Meyer flooding vs `skimage.segmentation.watershed(watershed_line=True)` on 17 synthetic cells (skimage did not terminate within 30 s on the other 18 of 35): identical field count and identical field peaks in 17/17, but 1/17 identical label maps, mean 138 (max 327) of 2500 bins labelled differently, min per-field IoU 0.17-1.0 (low IoU at 20-50 cm).  Differences are in basin boundaries/ridge assignment on plateaus.  Which implementation (if either) matches MATLAB is unknown.
23. **1000-cell rerun at 60/70/80 cm** (current code, git 9ebc769, std+exp, legacy peaks, 100 shuffles): field FPR(std) 9.3% / 8.3% / 10.1% vs stored 7.2 / 7.0 / 8.1%; the 11.5%/11% excess of the 200-cell run does **not** survive (z p = 0.09 / 0.27 / 0.12).  Field-FPR at 60 and 70 cm is below the 10% threshold; the xfail markers refer to the 200-cell estimates and were left as they are.
