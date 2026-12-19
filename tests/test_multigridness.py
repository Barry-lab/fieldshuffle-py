from pathlib import Path

import numpy as np
import pytest

from gridscore.multigridness import (
    multigridness,
    peak_fields,
    rotational_gridness,
    sac_peaks,
)
from gridscore.sac import xpearson

GOLDEN = Path(__file__).parent / "data" / "golden_synthetic.npz"


@pytest.fixture(scope="module")
def golden():
    return np.load(GOLDEN, allow_pickle=True)


@pytest.mark.parametrize("size", [50, 40])
def test_matches_golden(golden, size):
    maps = golden["maps%d" % size]
    exp = {k: golden["B_%s_%d" % (k, size)] for k in ("std", "exp")}
    got = np.array([multigridness(xpearson(m, method="direct")) for m in maps])
    for j, k in enumerate(("std", "exp")):
        want = exp[k]
        assert np.array_equal(np.isnan(got[:, j]), np.isnan(want))
        ok = ~np.isnan(want)
        assert np.max(np.abs(got[ok, j] - want[ok])) <= 1e-9


@pytest.mark.parametrize("fill", [1.0, 0.0, np.nan])
def test_degenerate_sac_gives_nan(fill):
    out = multigridness(np.full((41, 41), fill))
    assert len(out) == 2 and all(np.isnan(v) for v in out)


def test_returns_two_floats(golden):
    out = multigridness(xpearson(golden["maps50"][0], method="direct"))
    assert isinstance(out, tuple) and len(out) == 2
    assert all(type(v) is float for v in out)


def test_clean_grid_is_high(golden):
    groups = list(golden["groups50"])
    i = groups.index("grid")
    s, e = multigridness(xpearson(golden["maps50"][i], method="direct"))
    assert s > 0.8 and e > 0.8


def test_aliases_and_peaks(golden):
    from gridscore import multigridness as mod

    assert mod._sac_peaks is sac_peaks
    assert mod._peak_fields is peak_fields
    assert mod._rotational_gridness is rotational_gridness
    pk = sac_peaks(xpearson(golden["maps50"][0], method="direct"))
    assert pk is None or len(pk["label_ids"]) <= 7


GOLDEN_SQUARE = Path(__file__).parent / "data" / "golden_square.npz"


@pytest.mark.parametrize("size", [50, 40])
def test_square_gridness_matches_golden(golden, size):
    """Golden values were computed with the lab library's square_grid_props before the move."""
    from gridscore.multigridness import square_gridness

    want = np.load(GOLDEN_SQUARE)["sq_%d" % size]
    maps = golden["maps%d" % size]
    got = np.array([square_gridness(xpearson(m, method="direct")) for m in maps])
    assert np.array_equal(np.isnan(got), np.isnan(want))
    ok = ~np.isnan(want)
    assert np.max(np.abs(got[ok] - want[ok])) <= 1e-12


@pytest.mark.parametrize("fill", [1.0, 0.0, np.nan])
def test_square_gridness_degenerate_is_nan(fill):
    from gridscore.multigridness import square_gridness

    assert np.isnan(square_gridness(np.full((41, 41), fill)))


def test_gridness_square_dispatch(golden):
    from gridscore import gridness
    from gridscore.multigridness import square_gridness

    maps = golden["maps50"][:6]
    sacs = np.array([xpearson(m, method="direct") for m in maps])
    want = np.array([square_gridness(s) for s in sacs])
    assert gridness(sacs[0], method="square") == want[0]
    assert np.array_equal(gridness(sacs, method="square"), want, equal_nan=True)
    assert gridness(maps[0], method="square", input="ratemap") == square_gridness(xpearson(maps[0]))
