import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

REFDATA = Path(__file__).resolve().parents[1] / "refdata"
# Small derived file committed with the repo: the 201 rate maps of the paper's example cell (real map +
# 100 time-shuffled + 100 field-shuffled, as stored by MATLAB) and the MATLAB gridness / pVal values.
# No raw recording data. Lets the MATLAB-equivalence tests run without refdata/.
MATLAB_DERIVED = Path(__file__).resolve().parent / "data" / "matlab_firstcell_derived.npz"


def _scipy_at_least(major, minor):
    import scipy

    v = tuple(int(x) for x in scipy.__version__.split(".")[:2])
    return v >= (major, minor)


# With scipy < 1.16 one of the 201 stored Brandon-corrected values (map 0..200, standard type)
# comes out 0.054 off: the ellipse fit makes a discrete choice that last-bit differences in
# scipy's routines flip. Standard / expanding gridness are unaffected (< 1e-12).
SCIPY_MATLAB_EXACT = _scipy_at_least(1, 16)


def pytest_collection_modifyitems(config, items):
    if not (REFDATA / "firstCellFig1.mat").exists():
        skip = pytest.mark.skip(reason="refdata/firstCellFig1.mat not available")
        for it in items:
            if "ref" in it.keywords:
                it.add_marker(skip)


# ---------------------------------------------------------------------------
# firstCellFig1 fixtures (session scoped; with xdist each worker builds its own copy)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def first_cell():
    import numpy as np
    import scipy.io as sio

    m = sio.loadmat(REFDATA / "firstCellFig1.mat", squeeze_me=True, struct_as_record=False)
    d = m["data"]
    hdr = {k: v for k, v in d.pos.header}
    window = tuple(float(hdr[k]) for k in ("window_min_x", "window_max_x", "window_min_y", "window_max_y"))
    ar = m["allRm"]
    maps = [np.asarray(ar[0])] + [np.asarray(x) for x in ar[1]] + [np.asarray(x) for x in ar[2]]
    stored = np.zeros((4, 201))
    stored[:, 0] = m["grid"]
    stored[:, 1:101] = m["gridFrmShuff"][:, 0, :]
    stored[:, 101:] = m["gridFrmShuff"][:, 1, :]
    return dict(
        xy=np.asarray(d.pos.xy, dtype=float),
        window=window,
        bin_size=float(m["ppm"]) / 100 * 2,
        pos_sample=np.asarray(d.tetrode[1].pos_sample).astype(np.int64),
        exact_cut=np.asarray(m["exactCut"]),
        maps=maps,
        stored=stored,  # (4, 201): col 0 real, 1..100 time-shuffle, 101..200 field-shuffle
        p_val=np.asarray(m["pVal"]),
        grid=np.asarray(m["grid"]),
        grid_frm_shuff=np.asarray(m["gridFrmShuff"]),
        cluster=1,
    )


@pytest.fixture(scope="session")
def matlab_derived():
    """MATLAB outputs for the example cell (no raw data): maps, stored gridness (4, 201), pVal."""
    import numpy as np

    z = np.load(MATLAB_DERIVED)
    maps = [z["maps"][i] for i in range(z["maps"].shape[0])]
    stored = np.zeros((4, 201))
    stored[:, 0] = z["grid"]
    stored[:, 1:101] = z["grid_frm_shuff"][:, 0, :]
    stored[:, 101:] = z["grid_frm_shuff"][:, 1, :]
    return dict(maps=maps, stored=stored, p_val=z["p_val"], grid=z["grid"], grid_frm_shuff=z["grid_frm_shuff"])


@pytest.fixture(scope="session")
def first_cell_sacs(matlab_derived):
    from gridscore.sac import xpearson

    return [xpearson(x) for x in matlab_derived["maps"]]


@pytest.fixture(scope="session")
def first_cell_g4_legacy(first_cell_sacs):
    import numpy as np

    from gridscore.gridness import gridness4

    return np.array([gridness4(s, legacy_peaks=True) for s in first_cell_sacs]).T


@pytest.fixture(scope="session")
def first_cell_rm(first_cell):
    """(bin_xy, bin_spk, rm) rebuilt from the raw DACQ data (cluster 1)."""
    from gridscore.binning import bin_dwell, bin_spikes
    from gridscore.smoothing import make_smooth_ratemap

    c = first_cell
    bxy = bin_dwell(c["xy"], c["window"], c["bin_size"], 50.0)
    spk = c["pos_sample"][c["exact_cut"] == c["cluster"]]
    bspk = bin_spikes(c["xy"], c["window"], c["bin_size"], spk)
    rm, _, _ = make_smooth_ratemap(bxy, bspk, 1.5, "gaus", "norm")
    return bxy, bspk, rm
