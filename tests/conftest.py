import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

REFDATA = Path(__file__).resolve().parents[1] / "refdata"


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
def first_cell_sacs(first_cell):
    from fieldshuffle.sac import xpearson

    return [xpearson(x) for x in first_cell["maps"]]


@pytest.fixture(scope="session")
def first_cell_g4_legacy(first_cell_sacs):
    import numpy as np

    from fieldshuffle.gridness import gridness4

    return np.array([gridness4(s, legacy_peaks=True) for s in first_cell_sacs]).T


@pytest.fixture(scope="session")
def first_cell_rm(first_cell):
    """(bin_xy, bin_spk, rm) rebuilt from the raw DACQ data (cluster 1)."""
    from fieldshuffle.binning import bin_dwell, bin_spikes
    from fieldshuffle.smoothing import make_smooth_ratemap

    c = first_cell
    bxy = bin_dwell(c["xy"], c["window"], c["bin_size"], 50.0)
    spk = c["pos_sample"][c["exact_cut"] == c["cluster"]]
    bspk = bin_spikes(c["xy"], c["window"], c["bin_size"], spk)
    rm, _, _ = make_smooth_ratemap(bxy, bspk, 1.5, "gaus", "norm")
    return bxy, bspk, rm
