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

* **Even-sized kernels in `imfilter(..., 'same', 'conv')`** (synthetic 50x50 maps use a 50x50 gaussian
  kernel): we put the kernel centre at `floor((size+1)/2)` of the *unflipped* kernel (as in
  SPEC.md).  The real data (53x53, odd) are not affected, and a half-bin shift is irrelevant for
  the shuffle/real comparison since both go through the same filter.
* **`imregionalmax` plateau semantics at the image border** (borders are not treated as lower
  pixels) - consistent with the equivalence on 804 stored values (legacy peaks).
* **`bwlabel` label numbering** only matters through equality of labels at a pixel; we number by
  column-major first pixel anyway.
* **MATLAB `mod`/`round`** edge cases at exact half integers / quotient round-off are not special-cased
  (`round` is half away from zero; `mod` is `numpy.mod`).
* **`prctile` with NaN**: NaNs are ignored (Statistics Toolbox behaviour); all-NaN -> NaN.
