# fieldshuffle-py — port spec and test plan (author: Opus, 11 Dec 2026)

Source: Barry-lab/Universal_Matlab @ 7c256ae, `Analysis_Grid/FieldShuffle/*.m` plus dependencies
(copies, read-only, in `matlab_ref/`). Paper: Barry & Burgess 2017 bioRxiv 10.1101/230250.
**MATLAB is NOT runnable** (licences on the mini expired 2022/2025 and are host-locked to another MAC).
Reference data in `refdata/` (copied from the mini; do not commit — add `refdata/` to .gitignore):

| file | contents | use |
|---|---|---|
| `firstCellFig1.mat` | `data` (DACQ struct: `data.pos.xy` 60050x2 px, header; `data.tetrode(k).pos_sample`, id), `exactCut` (49653 cluster ids for tetrode id 2 = `data.tetrode[1]`), `ppm`=430, `allRm`={rm 53x53, 100 time-shuffled rms, 100 field-shuffled rms}, `grid` (4,), `pVal` (4,2), `gridFrmShuff` (4,2,100) | **the golden fixture**: rm reconstruction, gridness of 201 stored maps, prctile, statistical check of field shuffle |
| `synthData-Nov2017-20-5-80.mat` | `grid` (13,1000,4), `pVal` (13,1000,4,2), `gridFrmShuff` (13,1000,4,2,100); scales 20:5:80 cm | paper's synthetic results; FPR targets |
| `posChunks.mat` | `posChunks` (3000,2,200) single, 1-min 50 Hz rat path chunks in 0..100 cm | synthetic paths |
| `realData*.mat` | `allData` (704,7): path, tet, cell, scale_cm, grid(4), pVal(4,2), gridFrmShuff(4,2,100) | distribution-level sanity only (no raw spikes) |

Gridness index order everywhere (MATLAB): `[std, brandon_std, exp, brandon_exp]`; shuffle order `[time, field]`.
FPR targets computed from synthData (% of 1000 blobby cells with grid > pVal), std gridness:
time 8.7 9.1 11.6 14.6 16.5 15.0 16.2 14.5 9.7 13.7 4.1 2.9 7.8; field 3.4 3.5 3.9 4.5 5.6 6.5 7.0 6.7 7.2 8.1 7.0 7.7 8.1.
`pVal` == `np.percentile(x, 95, method='hazen')` (MATLAB prctile) — verified on synthData.

## General rules
- Python >= 3.12, numpy/scipy/scikit-image. Package `src/fieldshuffle/`, `pyproject.toml`, venv `.venv` already exists.
- **All arrays are 0-based in Python, but any place where MATLAB's iteration/ordering affects the result must reproduce MATLAB order**: `find()` = column-major (Fortran) order; `min`/`max` return the FIRST index in column-major order; `sort`/`sortrows` are STABLE; `unique` is sorted; `intersect` returns sorted unique values with first-occurrence indices; MATLAB `min`/`max` IGNORE NaN (return NaN only if all NaN), `[m,i]=min(all-NaN)` gives i=1 (first).
- Linear indices exposed in public APIs are 0-based **column-major** (`order='F'`) when they mirror MATLAB index outputs (field peak index, shufInds). Provide helpers. Document this clearly.
- Every function: docstring naming the MATLAB source + line-level notes on quirks. Each deliberate deviation from MATLAB gets an entry in `DEVIATIONS.md` (and README).
- Threads: set `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2` in conftest and any script; pytest at most `-n 2`. Machine is shared; never more than 3 processes.
- Two layers: `faithful` (literal transliteration, readable, used as the oracle in tests) and `fast` (vectorised/batched). Tests assert fast == faithful.

## Module plan and function-by-function spec

### `binning.py`
- `histnd(nd_data, nd_ranges, bin_size)` — port of histnd.m (2-D/1-D). `nd_ranges` row 1 = extents; optional row 2 = mins subtracted. Bins = ceil(x/bin), exact 0 -> eps -> bin 1; <1 -> 1; > max_bin=ceil(range/bin) -> max_bin; rows with NaN dropped; counts via accumarray -> shape max_bin. Return (counts, bins (1-based, as MATLAB)).
- `bin_position(xy, header_or_window, bin_size, pos2use=None)` — bin_data('…','position'): poslim = [win_max_y - win_min_y, win_max_x - win_min_x]; data columns swapped to (y, x) so array is [rows=y, cols=x]. `pos2use` are **1-based pos sample indices** (MATLAB spkPos), repeats allowed (each counted). Dwell variant divides by sample rate (50 for DACQ / synthetic).
- `bin_dwell`, `bin_spikes` convenience wrappers.

### `smoothing.py`
- `fspecial_gaussian(shape, sigma)` exact MATLAB: `siz=(shape-1)/2; [x,y]=meshgrid(-siz(2):siz(2), -siz(1):siz(1)); h=exp(-(x²+y²)/(2σ²)); h[h<eps*h.max()]=0; h/=h.sum()`. NB half-integer offsets for even sizes.
- `imfilter_same_conv(a, h)` — imfilter(a,h,'same','conv') with zero padding (MATLAB default 'norm'). Convolution = correlation with rot180(h); kernel centre = floor((size(h)+1)/2) (1-based). **Even-sized kernels shift by half a bin — must be exact.** Implement exactly (e.g. via `scipy.signal.convolve2d(a, h, 'full')` then slice `[cy-1 : cy-1+M, cx-1 : cx-1+N]` with c = floor((size(h)+1)/2); verify with an asymmetric kernel unit test against a brute-force loop).
- `make_smooth_ratemap(bin_pos, bin_spk, kern_size, kern_type='boxcar'|'gaus', smth_type='norm')` — kern = ones(kern_size) or fspecial_gaussian(size(bin_pos), kern_size) (FULL-MAP-SIZE kernel); visPos = bin_pos != 0; denom = filt(visPos); smthPos = filt(bin_pos)/denom; smthSpk = filt(bin_spk)/denom; rm = smthSpk/smthPos; rm, smthPos, smthSpk = NaN where ~visPos. Rate (logical binPos) mode optional. 'circ' not needed (raise NotImplementedError). Note `binSpk=lower(binSpk)` in MATLAB is a no-op on numeric.
- Fast path: batched over maps (N, ny, nx) via FFT convolution (`scipy.signal.fftconvolve` on stacks) — same output to ~1e-12; test.

### `sac.py`
- `xpearson(seq1, seq2=None, method='direct'|'fft')` — xPearson.m 'full' mode: filter2(b, X, 'full') = conv2(X, rot180(b), 'full'). NaN -> 0 with ones-masks; stdSeq = sqrt(sumSq/n - sum²/n²) (complex -> real part: in MATLAB `(negative)^0.5` gives complex and `real()` at end; replicate: compute with complex sqrt or note that real(x/(complex)) … do it exactly: `xCoef = real(covar ./ (std1.*std2))` where std = (v)^0.5 with v possibly negative -> purely imaginary; product of two imaginaries is negative real! Reproduce exactly using `np.sqrt(v.astype(complex))`). Division by zero -> Inf/NaN as MATLAB (suppress warnings).
- 'fft' method: round the pure-count terms (nBins) to integers; others as is. Batched version `xpearson_auto_batch(maps (N,ny,nx), method)`.
- Tests: direct vs brute-force numpy corrcoef at several lags (incl. NaNs); centre == 1; point symmetry; fft vs direct max abs diff on finite entries reported, and downstream gridness diff < 1e-8.

### `imgproc.py` (MATLAB image-processing equivalents)
- `imregionalmax(a, conn=8)` / `imregionalmin` — plateau-aware regional extrema, borders treated as -Inf (+Inf for min). Use `skimage.morphology.local_maxima(a, connectivity=2, allow_borders=True)`; verify on hand-made plateau cases. Constant image: MATLAB returns all-true for imregionalmax? (UNKNOWN — document; our behaviour: all true, same as skimage; only reachable for degenerate SAC, see fast_gridness edge cases.) 1-D column vector support (for corrVsRad).
- `find_colmajor(mask)` -> (rows, cols) in Fortran order (MATLAB `[y,x]=find`).
- `bwlabel8(mask)` — 8-connected labelling; label numbering = MATLAB order (labels assigned in column-major scan order of first pixel). Only equality of a label at a pixel matters in our code, but match anyway (scipy.ndimage.label scans row-major; relabel to column-major order).
- `imrotate_bilinear(a, angle_deg, bbox='crop'|'loose')` — MATLAB semantics: positive = counter-clockwise as displayed (rows down); rotation about centre (size+1)/2 (1-based) i.e. ((n-1)/2 0-based); bilinear; outside -> 0. Multiples of 90° -> exact `np.rot90`. 'loose' output size: `hiB = ceil(max(abs(R @ corners))/2)*2` per dim (see note), out = 2*hiB+1 when input odd … implement per imrotate.m (R2019a):
  ```
  hiA=(inSize-1)/2; loA=-hiA
  loose: hiB = ceil(max(abs(tformfwd([loA(1) hiA(2); hiA(1) hiA(2)], rotate)))/2)*2; loB=-hiB; outSize = hiB-loB+1
  rotate = affine [cos sin 0; -sin cos 0; 0 0 1] applied to (row?, col?) coords
  resampler 'linear' with padmethod 'fill' (fill=0)
  ```
  **Edge mode is uncertain** (tformarray 'fill' blends with the fill value within 1 px outside the image; IPP/imrotatemex in newer releases may hard-clip). Implement `edge='fill_blend'|'hard'` and choose the default by which reproduces the `firstCellFig1` stored gridness (see equivalence tests). Also determine/verify the rotation DIRECTION and the 'loose' size formula there (Brandon gridness depends on both). Fast path: precompute sparse bilinear operator per (shape, angle) and cache.
- `interp2_linear(z, xi, yi)` — MATLAB interp2(Z, XI, YI) 'linear' with 1-based grid coordinates, NaN outside [1,n] (inclusive bounds exact).
- `watershed_matlab(a, conn=8)` — port of MATLAB `watershed` (Meyer flooding, ridge pixels = 0): (1) label regional minima (8-conn, plateau-aware) in column-major label order; (2) priority queue keyed by (value, insertion counter) seeded with unlabelled neighbours of minima; (3) pop: if all labelled neighbours (8-conn) share one label -> assign it and push unlabelled unqueued neighbours; if >1 distinct labels -> ridge (0), do not propagate from ridge pixels. Document the algorithm and that tie-handling on plateaus may differ from MATLAB's mex (unverifiable without MATLAB). Also implement `method='skimage'` (`skimage.segmentation.watershed(a, connectivity=2, watershed_line=True)` with markers = regional minima) and a test comparing the two on many random smooth maps (report fraction of identical label pixels; ridges allowed to differ).

### `gridness.py`
- `fast_gridness(sac, legacy_peaks=False)` -> (stdG, expG, gScl) — port of fs_fastGridness.m @7c256ae. `legacy_peaks=True` = pre-7c256ae behaviour (imregionalmax on raw sac) — needed because the 2017 reference data were produced before that commit. Step by step:
  1. sac = real(sac); NaN -> -1. Peaks = imregionalmax(sac with sac<=0 set to -1) [or raw if legacy]. Peak list in COLUMN-MAJOR order; coords (x=col, y=row) 1-based.
  2. centralPt = ceil(size/2) (1-based); dist = sqrt(dx²+dy²); STABLE sort; keep first min(7,n). gScl = mean(dist[1:]) (NaN if empty).
  3. For each kept peak n (ids = position in the column-major peak list, 1-based, i.e. `closestPeaks(n)`): `bwlabel(sac > sac(peak)/2, 8)` (sac = NaN->-1 version, not the masked one); component containing the peak -> filled with id. Stack and take max over stack (overlaps -> larger id wins!).
  4. dstFrmCentre = ROUND(sqrt(...)) with MATLAB round (half away from zero: use `np.floor(x+0.5)` for x>=0). hlfMinSz = min(floor(size/2)). maxDist = min(max(dstFrmCentre[labelMask>0]), hlfMinSz). If labelMask empty: MATLAB would error; we return NaN stdG (document).
  5. grdMskStd = (dst <= maxDist) & ~(labelMask == closestPeaks(1)).
  6. corrVsRad = mean of sac over pixels with dst == r for r = 1..max(dst) (accumarray; radii with no pixels -> 0; NaN -> 0). radOfCent = min(first imregionalmin(corrVsRad) [1-D, plateau-aware, borders count], first r with corrVsRad<0) — **if EITHER find is empty, MATLAB's min([], x) is empty -> fall back radOfCent = 5** (because the colon range is empty). mskExtRad = radOfCent+5 : 1 : hlfMinSz-5; if empty -> radOfCent=5 and recompute. Masks: (dst <= r) & ~(dst <= radOfCent).
  7. rotSACs = imrotate(sac, [60,120,30,90,150], 'bilinear', 'crop') (sac = NaN->-1 version).
  8. getG(mask) = min(c60,c120) - max(c30,c90,c150) where c = Pearson corr over mask pixels (column-major order irrelevant); MATLAB min/max ignore NaN. stdG = getG(std mask); expG = nanmax over expanding masks (NaN if all NaN or none).
- `fast_gridness_batch(sacs (N,s,s), legacy_peaks=False)` — fast vectorised: cached rotation operators; expanding gridness via per-ring sufficient statistics (n, Σa, Σb, Σab, Σa², Σb² per integer radius ring for each rotation) + cumulative sums, giving all expanding masks in O(rings). Must equal faithful to <= 1e-10 abs.
- `brandon_reg_ecc(sac)` -> (rSac1, rSac2) — port incl. quirks: peaks from imregionalmax on RAW sac (no positive restriction), squared-distance stable sort, take ranks 2..7; if fewer than 4 (MATLAB `length(closestPeaksCoord)<4` where length = max(rows, 2)! -> with 0..3 peaks rows, length is 2/2/2/3 -> <4 true; with >=4 rows false) return (sac, sac). **Quirk: cart2pol is applied to the ABSOLUTE 1-based pixel coordinates (x, -y), not centred ones** — preserve in faithful mode, flag `fix_centre=False`. Method 1/2 formulas as in source (m1MajR may be complex if the sqrt argument is negative: MATLAB sqrt of negative -> complex; then `m1MajR > 2*m1MinR` compares REAL parts; and `abs([m1MajR, m1MinR])` passed on). Port with complex arithmetic exactly.
- `regularise_eliptic_grid(sac, abScale, orient)` — sort desc; equal -> return sac; imrotate(sac, -orient, 'bilinear') LOOSE; interp2 along y from yStart=1+tmp to yEnd=n-tmp (tmp = n/2 - (n/2)*(minor/major)), x unchanged, linspace grids; imrotate(+orient, bilinear, loose); crop sizeDif = round((size(reg)-size(sac))/2) from both ends (NB may be off by one when odd difference: result size can differ from sac size — then downstream gridness uses a different-size sac; replicate).
- `brandon_gridness(sac, legacy_peaks)` -> (bStd, bExp) = nanmax over the two corrected sacs of fast_gridness.
- `gridness4(sac)` -> array [std, brandon_std, exp, brandon_exp] (MATLAB grid order).

### `fields.py`
- `segment_fields(bin_pos, bin_spk, sigma=3)` = the fs_masterAnalysis prep: rmGaus = make_smooth_ratemap(…, 3, 'gaus'); wsRm = rmGaus with bin_pos==0 -> 0; wsAl = watershed(-wsRm); wsAl = fix_watershed(wsRm, wsAl); fldBinLoc = bin_memb_loc(wsAl, wsRm); staticBin = col-major indices of bin_pos==0. Return a `FieldSegmentation` dataclass.
- `fix_watershed(rm, wsAl)` — 4-neighbour kernel; for every ridge bin (wsAl==0, in column-major order) candidates = 4-neighbours with ORIGINAL wsAl>0 (vectorised, not progressive); diff = |rm(bin) - rm(neigh)|; pick first min in COLUMN-MAJOR order of neighbour position; if none (all NaN) -> MATLAB picks linear index 1 -> label wsAl(1,1) (may be 0!). Replicate. Note conv 'same' zero padding: out-of-map neighbours don't exist.
- `bin_memb_loc(wsAl, rm)` -> list of Field(label, peak_idx, other_idx (col-major ascending), theta, r, n_other). Labels = np.unique(wsAl) (includes 0 if present). Peak = first max in column-major order of rm within mask (MATLAB max ignores NaN). theta,r = cart2pol(dJ, -dI).

### `shuffle.py`
- `shuf_fields_reference(shape, fields, static_bin, draws)` — literal transliteration of fs_shufFields.m (including binOrdByFld zeroing loop) driven by an explicit `draws` object: `field_perm` (permutation of nField, MATLAB `randperm` semantics: rows are assigned `new[p[i]] = old[i]`), `centre_perm` (perm of nBin movable bins), `orient1` (nField,), `orient2` (nField,) in [0, 2π). Quirks to keep: (a) within-field polar coords use (dJ, -dI) but placement coords use cart2pol(tmpJ, tmpI) (no minus) — an effective reflection; keep in faithful mode, flag `fix_reflection=False`; (b) sortrows by (r, θ) stable; (c) round-robin order = column-major extraction of the (nField x maxBins) NaN-padded matrix; (d) bins already taken by centres/static removed from each field's order list; static bins removed from fields' member lists; (e) shufInds[static] = static; shufInds[centres] = peaks of permuted fields. Return shufInds (shape, values = 0-based col-major source index, or -1 if unfilled).
  Edge: field peak is a static bin, or nField > nBin, or a field runs out of free bins -> MATLAB errors (index/dimension errors). Our behaviour: raise `FieldShuffleError` in reference; in the fast version raise as well (document). Empty field list -> identity.
- `draw_shuffle(rng, n_fields, n_movable)` -> draws using `numpy.random.Generator` (RNG differs from MATLAB — deviation; equivalence is statistical).
- `shuf_fields(seg, rng | draws)` — fast version: per-field pointer into its precomputed placement order + global `taken` bool array; identical output to reference for the same draws (assert in tests over >= 200 random cases incl. NaN/unvisited bins, single field, many tiny fields, fields at walls).
- `shuf_fields_batch(seg, rng, n)` -> (n, ny*nx) int array.
- Placement-order computation for all fields: argsort by (r, θ) per field (np.lexsort, stable) — vectorised.

### `master.py`
- `master_analysis(xy, spk_pos, bin_size, n_shuf, window, sample_rate=50, rng=None, keep_rm=False, legacy_peaks=False, fix_rot_zero_bug=False, backend='fast', n_jobs=1)` — port of fs_masterAnalysis: rm (1.5 gaus) -> sac -> gridness4; segmentation (3 gaus); time shuffle: `rotAmnt = ceil(u*(rotRng2-rotRng1)+rotRng1)` with rotRng = [30, T/50 - 30]*50 pos samples; `rot = mod(spk + rotAmnt, T)`; **MATLAB bug: rot==0 -> nLpForShuf (should be T); keep in faithful mode** (flag). Field shuffle: shufInds -> make_smooth_ratemap(binXY(shufInds), binSpk(shufInds), 1.5, 'gaus'). Returns grid (4,), pVal (4,2) [hazen 95th prctile over shuffles], gridFrmShuff (4,2,n) in MATLAB layout, gScl, optional allRm.
- `identify_grid_cell(...)` -> isGrid = grid[:,None] > pVal.

### `synth.py` (genSynData_*)
- `make_path(pos_chunks, n_chunks=20, rng)` — random distinct chunks concatenated (randperm first 20), (T,2) x,y in cm.
- `gen_spike_train(n_fld, sgm, t_stp, pk_rate, path, rng)` — field centres U(0,100)²; rate = Σ mvnpdf * 2πσ² * pk * tStp (per 1/500 s step, 10 steps per pos sample, Bernoulli rand<=p); spike times = idx*tStp (1-based idx); spkPos = ceil(spkT*50).
- `n_fields(gScl, rng)` = round(x) + (rand < rem(x,1)) with x = (100/gScl)² * 2/tand(60). (NB MATLAB adds the probabilistic extra on top of round — quirk, keep.)
- `run_synthetic(scales, n_cells, n_shuf, rng, n_jobs)` -> grid, pVal, gridFrmShuff in MATLAB layout. Window 0..100, bin 2 cm -> 50x50, sample rate 50.

### `campaign.py` (generic API for non-spike data, used by the grid campaign)
- `FieldShuffler(occ_raw (ny,nx), num (ny,nx), seg_sigma_bins)` — segmentation computed from the occupancy-normalised map smoothed with MATLAB make_smooth_ratemap gaus(seg_sigma_bins); `.indices(rng, n)` -> (n, ny*nx) permutation (col-major or C-order flag) for applying to occ/num; caller re-smooths with its own pipeline.

### `parallel.py`
- Simple `concurrent.futures.ProcessPoolExecutor(max_workers<=3)` helpers with per-task SeedSequence spawning so results are deterministic regardless of n_jobs.

## Test plan (pytest; `tests/`; markers `slow`, `ref` (needs refdata))
1. Unit tests per function (hand-computed small cases): histnd edges (0, exact bin boundaries, > range, NaN, repeats); fspecial vs formula incl. even sizes; imfilter conv vs brute-force loop incl. asymmetric & even kernels; make_smooth_ratemap NaN/unvisited; xpearson vs brute force; imregionalmax plateaus/borders/1-D; bwlabel order; imrotate: 90/180/270 exact, 45° on a point image (direction!), crop size, loose size, constant image interior stays constant; interp2 bounds; watershed on two-Gaussian image (two labels + ridge), plateau case; fix_watershed hand case incl. tie and no-neighbour case; bin_memb_loc peaks/offsets; shuf_fields reference on a 4x4 hand case with fixed draws (hand-derived expected shufInds).
2. Equivalence vs MATLAB outputs (`firstCellFig1.mat`):
   a. Rebuild the original rm from `data.pos.xy`, header window, ppm=430 (binSize = 430/100*2 = 8.6 px), spikes = `data.tetrode[1].pos_sample[exactCut == c]` — find the cluster c whose rm matches `allRm{1}` (expect max abs diff ~1e-12). Tolerance: 1e-10 relative.
   b. gridness4 of allRm{1}, 100 time-shuffled rms and 100 field-shuffled rms (via xpearson direct) vs `grid` and `gridFrmShuff` with `legacy_peaks=True`. Target: exact to 1e-10. Report per-type max abs diff and number of maps matching to 1e-6. Use these to pick the imrotate edge mode/direction and the 'loose' size convention. If a residual mismatch remains, diagnose and report honestly (which gridness type, how many maps, magnitude).
   c. Same with `legacy_peaks=False` — report how many of 804 values change.
   d. pVal == hazen prctile of gridFrmShuff (exact).
   e. Statistical: our field shuffle of the reconstructed cell (1000 shuffles, seeded) vs the 100 stored field-shuffled gridness values: KS / Mann-Whitney p > 0.01 for std and exp gridness; stored-time-shuffle vs ours likewise. Also compare our field-shuffled maps' properties (e.g. sum of spikes / mean rate preserved, number of NaN bins identical).
3. Property tests (hypothesis where useful): SAC symmetry/centre=1; gridness invariant (to ~1e-2 … state tolerance) under 90° rotation/transposition of the rm and under circular… (translation invariance of the autocorrelogram for periodic patterns inside a window is only approximate — test that a translated ideal grid keeps gridness within 0.1); perfect hexagonal grid (sum of 3 cosines, spacing 20-40 bins) gives stdG > 1.0 and expG > 1.0; square grid gives negative gridness; random noise near 0; no fields (constant / all-zero map) handled without exception (NaN gridness, shuffle = identity); single field; fields touching walls; NaN/unvisited bins (static bins never move, shuffled NaN pattern identical); shuffle is a permutation of movable bins (multiset of binXY/binSpk values preserved exactly, total spikes and dwell preserved); determinism with seeds (same seed -> identical; n_jobs 1 vs 2 identical).
4. Fast vs faithful equivalence: smoothing batch, xpearson fft vs direct (gridness diff < 1e-8), fast_gridness_batch vs fast_gridness (< 1e-10) on >= 300 maps (synthetic grids, blobby, noise, real), shuf_fields fast vs reference identical on >= 200 cases.
5. Regression on the paper's synthetic results (`slow`): run_synthetic for scales [20, 30, 40, 50, 60, 70, 80] with >= 200 cells/scale x 100 shuffles (std + exp gridness; Brandon optional if time allows); FPR(time) and FPR(field) per scale; assert (i) per-scale FPRs within the 99% binomial CI of the stored synthData FPRs (or chi-square across scales p > 0.001), (ii) pattern: max FPR(time) over 30-50 cm >= 12%, FPR(field) <= 10% at every scale, FPR(field) < FPR(time) at 30-50 cm. Also KS-compare our real-gridness distribution per scale vs stored `grid[:,:,0]` (p > 0.001). Save results to `results/synthetic_fpr.json` and a figure.
6. Determinism and timing: `bench/bench.py` — naive (faithful) vs fast per-cell timing for 100 shuffles on a 50x50 map and on the 53x53 real cell; report speed-up. (MATLAB timing unavailable; cite paper/code expectations only if found.)

All tests must pass; TEST_REPORT.md lists counts, timings, tolerances achieved and any honest residual mismatches.

---------------------------------------------------------------------------------------------------
# PHASE 2 (Opus, after review of phase 1) — fast layer, synthetic regression, benchmarks, campaign API

Phase 1 review: accepted. Equivalence 804/804 stored gridness values to <1e-13 (legacy peaks), rm 5e-15.
Phase 2 goals, all with tests asserting fast == faithful:

A. **Fast/batched layer** (new module `fast.py` or inside the existing modules with `backend='fast'`):
   1. `make_smooth_ratemap_batch(bin_pos (ny,nx), bin_spk (N,ny,nx) or (ny,nx) stack, kern...)` — FFT convolution
      with cached kernel FFT; also accept a stack of (bin_pos, bin_spk) pairs (field shuffles permute both).
      Tolerance vs faithful: max abs rel diff <= 1e-10 on rates.
   2. `xpearson_auto_batch(maps (N,ny,nx), method='fft')` — rfft2 based; counts rounded to integers.
      Report max abs diff vs direct on finite entries; downstream gridness diff <= 1e-8 (state achieved value).
   3. `fast_gridness_batch(sacs, legacy_peaks)` — cached sparse bilinear rotation operators per (shape, angle)
      (identical weights to `imrotate_bilinear` 'crop' fill_blend); expanding gridness via per-ring sufficient
      statistics + cumulative sums (n, Σa, Σb, Σab, Σa², Σb² per integer ring, per rotation); std mask direct.
      Must equal faithful `fast_gridness` to <= 1e-10 abs on >= 300 maps (synthetic hex grids, blobby
      synthetic cells, noise, real stored maps, maps with NaN/unvisited regions).
   4. Brandon: keep faithful algorithm but avoid recomputation (e.g. cache 'loose' rotation operators keyed
      by (shape, angle rounded to 1e-12)? angles vary per map so mostly use a vectorised bilinear sampler
      that reproduces `imrotate_bilinear` exactly). Equal to faithful <= 1e-10.
   5. Field shuffle speed: `shuf_fields_batch(seg, rng, n)` faster than phase-1 loop; MUST be bit-identical
      to `shuf_fields_reference` for the same draws (>= 300 random cases incl. NaN/unvisited, single field,
      many fields, fields at walls, label-0 field). Ideas: precomputed offset table sorted by r with
      equal-r rings sorted lazily by mod(theta+orient2) (bit-identical theta/r computations required), or
      numba if it clearly helps (optional dependency; pure-numpy fallback must exist).
   6. `master_analysis(..., backend='fast', gridness_types=('std','brandon','exp','brandon_exp'), n_jobs=1)`
      — the shuffle loop batched (all 2*n_shuf maps smoothed / autocorrelated / scored in batches).
      `gridness_types` lets callers skip Brandon (NaN in those slots). Deterministic: seeds via
      `np.random.SeedSequence`; results identical for n_jobs=1/2/3.
   7. `parallel.py`: `run_cells(fn, items, n_jobs<=3, seed)` ProcessPoolExecutor, each worker sets
      threads=1..2. Never exceed 3 processes.

B. **Synthetic regression** (`scripts/run_synthetic.py`, results in `results/`, test `tests/test_synthetic_regression.py`
   marked `slow`, reading the saved results json if present and recomputing a small smoke version otherwise):
   scales [20,30,40,50,60,70,80] cm, >= 200 cells per scale, 100 shuffles each (time + field), gridness types
   std and exp (Brandon optional — include if total runtime stays < ~60 min with n_jobs=3).
   Report per scale: FPR(time), FPR(field) for each gridness type, with Wilson 95% CIs, next to the stored
   synthData FPRs (1000 cells) for the same scales; mean real gridness and KS p vs stored `grid[:,:,0]`;
   mean pVal(time), pVal(field) vs stored. Assertions: (i) per-scale FPR consistent with stored
   (two-proportion z, p > 0.001 each, or note honestly where not); (ii) pattern: max FPR(time, std) over
   30-50 cm >= 12%; FPR(field, std) <= 10% at every scale; FPR(field) < FPR(time) at 30, 40, 50 cm.
   Make a figure `results/synthetic_fpr.png` (FPR vs scale, ours vs paper's stored, both shuffles).

C. **Benchmarks** `bench/bench.py` -> `results/bench.json`: per-cell wall time for master_analysis with 100
   shuffles: faithful vs fast (single process), on (a) the firstCellFig1 cell (53x53), (b) a 50x50 synthetic
   cell; plus throughput of fast with n_jobs=3 over 12 cells. Break down time per stage
   (smoothing, sac, gridness, brandon, field shuffle).

D. **Campaign API** `campaign.py`:
   `FieldShuffler(occ_raw (ny,nx), num (ny,nx), seg_sigma_bins=3.0, order='C'|'F')`:
   segmentation = `segment_fields(occ_raw, num, sigma=seg_sigma_bins)` (MATLAB semantics; occ=0 -> static);
   `.indices(rng, n)` -> (n, ny*nx) int array of SOURCE indices in the requested flat order so that
   `occ_raw.ravel(order)[idx]` / `num.ravel(order)[idx]` give shuffled arrays; `.n_fields`; robust option
   `on_error='identity'|'raise'` for degenerate segmentations (count and report). Tests: shuffled occ/num are
   permutations, static bins fixed, C and F orders consistent.

E. README.md (what the field shuffle does, API, MATLAB->Python function map, deviations), keep DEVIATIONS.md
   current. TEST_REPORT.md comes at the end (Opus will finalise; produce `notes/phase2_numbers.md`).
