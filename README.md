# fieldshuffle-py

Python port of the MATLAB "field shuffle" grid-cell analysis (Barry & Burgess 2017,
Barry-lab/Universal_Matlab @ 7c256ae).  See `SPEC.md` (contract), `DEVIATIONS.md` (every
deliberate deviation / uncertainty - also summarised here), `notes/phase1_equivalence.md`
(equivalence numbers vs the stored MATLAB results).

Phase 1 = faithful layer (`src/fieldshuffle/`): `binning`, `smoothing`, `sac`, `imgproc`,
`gridness`, `fields`, `shuffle`, `master`, `synth`.  With `legacy_peaks=True` the gridness of all
201 maps of `refdata/firstCellFig1.mat` reproduces the stored MATLAB values to ~1e-13.

Install / test (limit threads on shared machines):

    pip install -e .[test]
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m pytest -q -n 2          # all
    python -m pytest -q -n 2 -m "not ref and not slow"                         # quick

Key deviations: numpy RNG instead of MATLAB's; own watershed implementation; imrotate
conventions decided empirically; MATLAB error cases return NaN / raise `FieldShuffleError`;
MATLAB bugs (time-shuffle `rot==0`, field-shuffle reflection, Brandon absolute-coordinate polar
angles) are kept by default behind flags.
