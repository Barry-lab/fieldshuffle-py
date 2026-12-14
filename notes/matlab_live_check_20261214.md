# Live MATLAB check and 1000-cell rerun (14 Dec 2026)

## Task A: live MATLAB vs Python — NOT POSSIBLE (MATLAB does not start)

Mac mini (arm64 M4), `/Applications/MATLAB_R2019a.app`, scratch dir `~/fs_check_20261214/`
(only `matlab_start_attempt.txt` was written there; `Universal_Matlab` was not touched).

* `matlab -nodisplay -nosplash -r ...` over ssh:
  `Sorry! We could not determine the machine architecture for your host.` (the R2019a launcher does not know arm64).
* `arch -x86_64 matlab -maci64 -nodisplay -nosplash -r ...` (Rosetta) gets past that and stops at licensing:
  ```
  Error: Activation cannot proceed. You may either:
  1. Set an X11 display, and restart the activation process
  2. Use the silent activation feature
  3. Activate using the license center
  ```
* Cause: `/Applications/MATLAB_R2019a.app/licenses/license_pc110_649021_R2019a.lic` and
  `license_physiol-94124_649021_R2019a.lic` are node-locked (HOSTID `985aebdabc8a ac293a9a8c11`; the mini's
  en0 is `d0:11:e5:c9:4a:de`) and `INCREMENT MATLAB ... 30-jul-2025` has expired.  A new activation needs
  a MathWorks login / licence admin; I did not try to work around it.  Octave is not installed.
* Per the brief, task A (rate maps/SAC, segmentation, gridness, shuffle comparison) was stopped.
  **Verdicts for all A components: not verified (unchanged from DEVIATIONS.md).**
  To redo: renew/activate the licence (or use a UCL machine with a valid one) and run the harness
  proposed in "How to resume" below.

### Substitute: watershed proxy against skimage (Python-only, `scripts/watershed_proxy.py`)
Own Meyer flooding (`watershed_matlab`) vs `skimage.segmentation.watershed(watershed_line=True)`,
seeded with the same regional minima, then `fix_watershed`; 35 synthetic cells (5 per scale 20-80 cm).
skimage did not terminate within 30 s on 18 of the 35 (killed; itself a sign that plateau handling is delicate),
leaving 17 comparisons (`results/watershed_proxy.json`).

| quantity | result |
|---|---|
| number of fields | identical in 17/17 |
| set of field peaks | identical in 17/17 |
| label maps identical | 1/17 |
| bins labelled differently (of 2500) | mean 138, max 327 (0-327; 0-6 at 70 cm, 100-330 at 20-60 cm) |
| min per-field IoU | 0.17-1.0 (0.17-0.84 at 20-50 cm, 0.68-1.0 at 60-80 cm) |

Interpretation: the *peaks and number of fields* are robust to the watershed implementation; the *membership of
boundary and zero-rate plateau bins* is not.  This is a proxy only — skimage is not MATLAB — so
the key unverified item (DEVIATIONS 2) stays open.  The field shuffle moves whole fields with their bins, so
boundary differences change shapes at the margins; the 28-row synthetic FPR agreement with the stored MATLAB
results (below and in `phase2_numbers.md`) is the only evidence that this does not matter statistically.

### How to resume (when MATLAB works)
1. Generate cells with `fieldshuffle.synth` (+ firstCellFig1), save `binPos`, `binSpk` (and `xy`, `spkPos`) to .mat; copy to the mini.
2. MATLAB: `make_smooth_ratemap`, `xPearson`, `fs_findFields` pieces (`watershed(-smthRm)`, `fs_fixWatershed`), save `wsAl`;
   `fs_fastGridness` on the same maps; to compare shuffles, dump `shufInds` from `fs_shufFields` and feed them into
   `fieldshuffle.shuffle.apply_shuffle` (`ShuffleDraws` cannot be fed directly: MATLAB's perms come from `randperm`
   inside, so patch a local copy to log `fieldPerm/centrePerm/orient` or compare `shufInds` outputs by distribution).
3. Compare label maps (IoU, differing bins), then gridness on identical maps.

## Task B: 1000-cell synthetic rerun at 60/70/80 cm (current code)

Protocol as `phase2_numbers.md`: `scripts/run_synthetic.py --cells 1000 --shuf 100 --jobs 3 --scales 60,70,80 --seed 777`,
fast backend, std+exp gridness, `legacy_peaks=True`, git 9ebc769 (phase-3 fixes incl. even-kernel `imfilter`), Wintermute,
8273 s.  Stored = 1000 MATLAB cells (Nov 2017).  Wilson 95% CI; z p = two-proportion test vs stored.
Raw: `results/n1000/run_60_70_80.npz` (git-ignored), `results/n1000/fpr_60_70_80.json`.

| scale | type | ours % [CI] | stored % [CI] | z p | mean pVal ours/stored |
|---|---|---|---|---|---|
| 60 | std_time | 11.5 [9.7,13.6] | 9.7 [8.0,11.7] | 0.19 | 0.188/0.186 |
| 60 | **std_field** | **9.3 [7.7,11.3]** | 7.2 [5.8,9.0] | 0.088 | 0.317/0.309 |
| 60 | exp_time | 5.4 [4.2,7.0] | 4.8 [3.6,6.3] | 0.54 | 0.563/0.566 |
| 60 | exp_field | 6.8 [5.4,8.5] | 6.5 [5.1,8.2] | 0.79 | 0.433/0.419 |
| 70 | std_time | 6.4 [5.0,8.1] | 4.1 [3.0,5.5] | 0.021 | 0.188/0.186 |
| 70 | **std_field** | **8.3 [6.7,10.2]** | 7.0 [5.6,8.8] | 0.27 | 0.118/0.104 |
| 70 | exp_time | 2.6 [1.8,3.8] | 1.1 [0.6,2.0] | 0.013 | 0.566/0.568 |
| 70 | exp_field | 5.9 [4.6,7.5] | 5.8 [4.5,7.4] | 0.92 | 0.169/0.160 |
| 80 | std_time | 8.3 [6.7,10.2] | 7.8 [6.3,9.6] | 0.68 | 0.186/0.189 |
| 80 | std_field | 10.1 [8.4,12.1] | 8.1 [6.6,10.0] | 0.12 | 0.180/0.161 |
| 80 | exp_time | 4.0 [3.0,5.4] | 3.5 [2.5,4.8] | 0.56 | 0.564/0.565 |
| 80 | exp_field | 5.1 [3.9,6.6] | 5.8 [4.5,7.4] | 0.49 | 0.254/0.236 |

Real gridness vs stored (KS, 1000 vs 1000): std 60 cm p=0.026 (mean -0.136 vs -0.160), 70 cm p=0.29 (-0.216 vs -0.239),
80 cm p=0.76 (-0.202 vs -0.207); exp 60/70/80: p=0.069 / 0.83 / 0.22.

An earlier 1000-cell run of 60/70 cm on code before the phase-3 edits (git 14ec520, Dec 11, npz found in `results/`) gave
field FPR(std) 8.4% / 8.3% (exp 6.3% / 5.9%), consistent with the above.

### Does the 60-70 cm field-FPR excess survive at n=1000?
**No.**  Field FPR(std): 11.5% -> 9.3% at 60 cm, 11.0% -> 8.3% at 70 cm (stored 7.2/7.0%); both point estimates are below the 10%
threshold of the (xfail) tests and the difference from stored is not significant (p=0.09/0.27).  The 200-cell numbers were a
fluctuation (real gridness in that run was also ~2 sigma too high; at n=1000 the 60 cm KS p is 0.026, 70 cm 0.29).
Residual: the field FPR is nominally 1-2 points above stored at all three scales (9.3/8.3/10.1 vs 7.2/7.0/8.1, all p>0.08 individually;
same sign three times) — a small systematic excess (e.g. from watershed plateau handling) cannot be excluded, nor demonstrated.  The
time-shuffle FPR at 70 cm is also somewhat above stored (std p=0.02, exp p=0.01; 12 comparisons here, so not conclusive) — it does not involve the
segmentation, so it is not a watershed effect.

## Task C/D status
* No bug in the Python port was found (nothing to fix); no code changes beyond the committed phase-3 work.
* Test suite before committing phase 3 and after: `OMP_NUM_THREADS=2 .venv/bin/python -m pytest -q -n 2` -> **166 passed, 3 xfailed** (248 s).
  The xfails (60/70 cm FPR/KS) refer to the 200-cell estimates and were left unchanged.
