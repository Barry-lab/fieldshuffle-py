"""gridscore.gridness(method=...) and gridscore.autocorrelogram: every method reproduces the
implementation it dispatches to, and the golden outputs saved before the merge."""
from pathlib import Path

import numpy as np
import pytest

import gridscore
from gridscore import gridness

GOLDEN = Path(__file__).parent / "data" / "golden_synthetic.npz"
FS_KEYS = {"standard": "std", "expanding": "exp", "brandon": "brandon_std", "brandon_expanding": "brandon_exp"}


@pytest.fixture(scope="module")
def golden():
    return np.load(GOLDEN)


def _eq(got, want, tol):
    got, want = np.asarray(got, float), np.asarray(want, float)
    assert np.array_equal(np.isnan(got), np.isnan(want))
    ok = ~np.isnan(want)
    d = np.max(np.abs(got[ok] - want[ok])) if ok.any() else 0.0
    assert d <= tol, d
    # no disagreement about the usual 0.3 threshold
    assert np.array_equal(np.nan_to_num(got, nan=-9) > 0.3, np.nan_to_num(want, nan=-9) > 0.3)


@pytest.mark.parametrize("size", [50, 40])
@pytest.mark.parametrize("method", list(FS_KEYS))
def test_fs_methods_faithful_equal_golden(golden, size, method):
    """The goldens were made with numpy 2.5 / scipy 1.18, where this is bit-identical; other versions
    differ in the last bits (1e-12), and Brandon needs scipy >= 1.16 (see conftest)."""
    from conftest import SCIPY_MATLAB_EXACT

    maps = golden["maps%d" % size]
    got = [gridness(m, method, input="ratemap") for m in maps]  # one map at a time -> faithful
    want = golden["F_%s_%d" % (FS_KEYS[method], size)]
    if "brandon" in method and not SCIPY_MATLAB_EXACT:
        d = np.abs(np.asarray(got) - want)[~np.isnan(want)]
        assert (d > 1e-9).sum() <= 0.25 * len(d) and d.max() < 0.2  # older scipy: a few maps move
        return
    _eq(got, want, 1e-9)


@pytest.mark.parametrize("size", [50, 40])
@pytest.mark.parametrize("method", ["standard", "expanding"])
def test_fs_methods_fast_backend(golden, size, method):
    maps = golden["maps%d" % size]
    got = gridness(maps, method, input="ratemap")  # stack -> fast backend
    _eq(got, golden["F_%s_%d" % (FS_KEYS[method], size)], 1e-9)


@pytest.mark.parametrize("size", [50, 40])
def test_brandon_fast_backend_close(golden, size):
    """The batch Brandon path can differ from the faithful one on a few maps (the ellipse fit makes
    discrete choices that ~1e-13 autocorrelogram differences can flip); bound how much."""
    maps = golden["maps%d" % size]
    for method in ("brandon", "brandon_expanding"):
        got = gridness(maps, method, input="ratemap")
        want = golden["F_%s_%d" % (FS_KEYS[method], size)]
        assert np.array_equal(np.isnan(got), np.isnan(want))
        d = np.abs(got - want)[~np.isnan(want)]
        assert (d > 1e-9).sum() <= 0.1 * len(d) and d.max() < 0.2


@pytest.mark.parametrize("size", [50, 40])
def test_multigridness_methods(golden, size):
    maps = golden["maps%d" % size]
    _eq([gridness(m, "multigridness", input="ratemap") for m in maps], golden["B_std_%d" % size], 1e-9)
    _eq(gridness(maps, "multigridness_expanding", input="ratemap"), golden["B_exp_%d" % size], 1e-9)


@pytest.mark.parametrize("size", [50, 40])
def test_max_over_radii_method(golden, size):
    maps = golden["maps%d" % size]
    _eq(gridness(maps, "max_over_radii", input="ratemap"), golden["C_fast2_%d" % size], 1e-11)
    _eq(gridness(maps, "max_over_radii", input="ratemap"), golden["C_r2orig_%d" % size], 2e-6)


def test_sac_input_equals_ratemap_input(golden):
    maps = golden["maps50"][:8]
    for method in ("standard", "expanding", "brandon", "multigridness", "multigridness_expanding"):
        a = [gridness(m, method, input="ratemap") for m in maps]
        b = [gridness(gridscore.autocorrelogram(m), method) for m in maps]
        np.testing.assert_array_equal(a, b)
    a = gridness(maps, "max_over_radii", input="ratemap")
    b = gridness(gridscore.autocorrelogram_fft(maps), "max_over_radii")
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)


def test_default_is_standard_and_returns_float(golden):
    sac = gridscore.autocorrelogram(golden["maps50"][0])
    g = gridness(sac)
    assert type(g) is float and g == gridness(sac, "standard", backend="faithful")
    assert gridness(np.stack([sac, sac])).shape == (2,)


def test_backend_choice(golden):
    maps = golden["maps50"][:4]
    a = gridness(maps, "standard", input="ratemap", backend="faithful")
    b = gridness(maps, "standard", input="ratemap", backend="fast")
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(a, [gridness(m, "standard", input="ratemap") for m in maps])


def test_bad_arguments():
    sac = np.zeros((9, 9))
    with pytest.raises(ValueError, match="unknown method"):
        gridness(sac, "sargolini")
    with pytest.raises(ValueError):
        gridness(sac, input="map")
    with pytest.raises(ValueError):
        gridness(sac, backend="gpu")
    with pytest.raises(ValueError):
        gridness(np.zeros(5))
    assert set(gridscore.METHODS) == {"standard", "expanding", "brandon", "brandon_expanding", "multigridness",
                                      "multigridness_expanding", "square", "max_over_radii"}


def test_autocorrelogram(golden):
    from gridscore.sac import xpearson

    m = golden["maps50"][3]
    np.testing.assert_array_equal(gridscore.autocorrelogram(m), xpearson(m))
    st = golden["maps50"][:3]
    a = gridscore.autocorrelogram(st, "fft")
    assert a.shape == (3, 99, 99)
    # FFT and direct agree inside the radius gridness uses; at the extreme corner lags (one or two
    # overlapping bins) the FFT round-off decides between 0/0 = NaN and a value.
    yy, xx = np.mgrid[-49:50, -49:50]
    inside = np.hypot(yy, xx) <= 49
    np.testing.assert_allclose(a[0][inside], xpearson(st[0])[inside], rtol=0, atol=1e-9, equal_nan=True)


def test_old_module_path_still_works():
    """The fs_fastGridness port moved from gridscore/gridness.py to gridscore/fs_gridness.py."""
    import fieldshuffle
    import gridscore.fs_gridness as fsg
    from gridscore.gridness import brandon_gridness, fast_gridness, gridness4

    assert gridness4 is fsg.gridness4 and fast_gridness is fsg.fast_gridness and brandon_gridness is fsg.brandon_gridness
    assert fieldshuffle.gridness is fsg
    from fieldshuffle.gridness import gridness4 as g4

    assert g4 is fsg.gridness4
    assert callable(gridscore.gridness) and gridscore.gridness is gridness
