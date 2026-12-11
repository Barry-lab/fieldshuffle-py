# Phase 1 equivalence numbers (faithful layer vs stored MATLAB results)

Reference: `refdata/firstCellFig1.mat` (not committed).  Reproduce with
`python notes/phase1_numbers.py` (numbers below) and `python notes/convention_scan.py [step]`
(convention scan).  Tests: `tests/test_equivalence_ref.py` (marker `ref`; 2e also `slow`).

## 2a. Rate-map reconstruction
`data.pos.xy` (60050 x 2, already window-relative), window from the header
(`window_min/max_x/y` = 198/647/39/489), bin = `430/100*2 = 8.6` px -> 53 x 53,
dwell/50, spikes = `data.tetrode[1].pos_sample[exactCut == c]` (tetrode id 2), gaussian
sigma 1.5, full-map-size kernel.

| cluster id | max abs diff vs `allRm{1}` |
|---|---|
| 0 | 71.5 |
| **1** | **5.3e-15** (NaN pattern identical) |
| 2 | 4.5 |
| 3 | 3.7 |
| 4 | 3.9 |
| 5 | 3.8 |
| 6 | 4.5 |
| 8 | 4.3 |

=> cell = cluster id **1** (49653 spikes-assignments of which `exactCut==1` has 793 spikes).

## 2b. gridness4 of the 201 stored maps (legacy_peaks=True) vs stored `grid` / `gridFrmShuff`
(maps: `allRm{1}`, 100 time-shuffled, 100 field-shuffled; SAC by `xpearson(method='direct')`)

| type | max abs diff (all 201) | n <= 1e-10 | n <= 1e-6 | NaN mismatches |
|---|---|---|---|---|
| std | 3.4e-14 | 201/201 | 201/201 | 0 |
| brandon_std | 3.7e-14 | 201/201 | 201/201 | 0 |
| exp | 9.4e-14 | 201/201 | 201/201 | 0 |
| brandon_exp | 9.4e-14 | 201/201 | 201/201 | 0 |

Per group the max diffs are: real map <= 9.1e-15; time shuffles <= 9.4e-14; field shuffles <= 5.2e-14.
All 804 values reproduce to round-off.  No residual mismatch.

## imrotate convention decision (script `notes/convention_scan.py 3`, 67 of the 201 maps, legacy peaks)
Columns: max abs diff for [std, brandon_std, exp, brandon_exp]; "n<1e-10" counts out of 67.

| edge | dir | loose size | max diff std | max diff b_std | max diff exp | max diff b_exp | n<1e-10 (std, bstd, exp, bexp) |
|---|---|---|---|---|---|---|---|
| fill_blend | +1 | spec (`2*ceil(raw/2)*2+1`, half-ext (n-1)/2) | 1.3e-14 | 0.12 | 5.9e-14 | 0.025 | 67, 38, 67, 37 |
| fill_blend | +1 | tight (`2*ceil(raw)+1`) | 1.3e-14 | 0.12 | 5.9e-14 | 0.025 | 67, 42, 67, 42 |
| fill_blend | +1 | ctr_ceil (`ceil(2raw)+1`) | 1.3e-14 | 0.022 | 5.9e-14 | 0.0075 | 67, 44, 67, 46 |
| **fill_blend** | **+1** | **edges_ceil (half-ext n/2, `ceil(2raw)`)** | **1.3e-14** | **3.3e-14** | **5.9e-14** | **5.2e-14** | **67, 67, 67, 67** |
| fill_blend | +1 | edges_round | 1.3e-14 | 0.022 | 5.9e-14 | 0.0082 | 67, 34, 67, 35 |
| fill_blend | +1 | edges_ceil_odd | 1.3e-14 | 0.12 | 5.9e-14 | 0.025 | 67, 42, 67, 42 |
| fill_blend | -1 | any | 1.2e-14 | 0.36 | 5.9e-14 | 1.38 | 67, ~15, 67, ~15 |
| hard | +1 | edges_ceil | 0.033 | 0.015 | 5.9e-14 | 5.2e-14 | 24, 25, 67, 67 |
| hard | -1 | any | 0.033 | 0.36 | 5.9e-14 | 1.38 | 24, 6-7, 67, 15 |

**Winner: edge = `fill_blend` (zero-padded bilinear), direction = +1 (counter-clockwise as
displayed), 'loose' size = bounding box of the rotated pixel-edge rectangle,
`out = ceil(2*raw)` with `raw = max |rotated corner|` for half extents `n/2`.**
* the edge mode is decided by the std/exp gridness (the `hard` mode gives 24/67 matches for std);
* the direction is decided by Brandon gridness only (std/exp are direction insensitive);
* the loose size only enters through Brandon (`regularise_eliptic_grid`).

## 2c. current (post-7c256ae, positive peaks only) vs legacy peaks
Values changed (> 1e-10): **36 of 804** (std: 19, brandon_std: 17, exp: 0, brandon_exp: 0);
max abs change 0.38 (std) and 0.45 (brandon_std).  Hence the 2017 reference data can only be
reproduced with `legacy_peaks=True` (stored-vs-current max abs diff: std 0.38, b_std 0.45,
exp 9.4e-14, b_exp 9.4e-14).

## 2d. pVal
Stored `pVal` == `prctile(gridFrmShuff, 95)` (Hazen, NaN ignored): max abs diff 0.0.  pVal
recomputed from OUR gridness of the stored shuffled maps: max abs diff 4.4e-14.

## 2e. Statistical comparison of OUR shuffles vs the 100 stored ones (cluster 1; 300 shuffles each, seed 2017)
| shuffle | gridness | KS p | Mann-Whitney p | mean ours / stored |
|---|---|---|---|---|
| field | std | 0.756 | 0.728 | -0.119 / -0.108 |
| field | exp | 0.564 | 0.281 | 0.092 / 0.046 |
| time | std | 0.517 | 0.384 | -0.113 / -0.099 |
| time | exp | 0.883 | 0.826 | 0.162 / 0.170 |

Also asserted in the test for every field shuffle: total spikes and total dwell preserved, NaN
pattern of the shuffled rate map identical to the original.

## Other facts
* Brandon method-2 complex scale (`m2MinR` complex -> MATLAB `interp2` would error): **0 of the
  201 maps** hit this; the `abs` fallback is therefore untested on real data.
* Watershed: Meyer implementation vs `skimage` (watershed_line=True), 30 random smooth 40x40 maps:
  98.0% identical labels on pixels labelled by both (min 93.9%), mean ridge pixels 237 vs 244.
  Not verifiable against MATLAB's mex watershed.
* Hand-derived 4x4 field-shuffle test (`test_shuf_fields_reference_hand_derived`) passes
  on the first run: expected `shufInds` derived step by step in the test docstring.
