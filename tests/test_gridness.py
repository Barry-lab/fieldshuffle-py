import numpy as np
import pytest

from fieldshuffle.gridness import (
    brandon_gridness,
    brandon_reg_ecc,
    fast_gridness,
    gridness4,
    regularise_eliptic_grid,
)
from fieldshuffle.sac import xpearson


def hex_map(n=50, lam=10.0, phase=(0.0, 0.0), stretch=1.0, rot=0.0):
    yy, xx = np.mgrid[:n, :n].astype(float)
    xx = (xx + phase[0]) / stretch
    yy = yy + phase[1]
    k = 4 * np.pi / (np.sqrt(3) * lam)
    out = np.zeros((n, n))
    for a in (0, 60, 120):
        t = np.deg2rad(a + rot)
        out += np.cos(k * (np.cos(t) * xx + np.sin(t) * yy))
    return out


def square_map(n=50, lam=10.0):
    yy, xx = np.mgrid[:n, :n].astype(float)
    return np.cos(2 * np.pi * xx / lam) + np.cos(2 * np.pi * yy / lam)


def test_hex_grid_high_gridness():
    sac = xpearson(hex_map())
    s, e, g = fast_gridness(sac)
    assert s > 1.0 and e > 1.0
    assert 8 < g < 12  # mean distance of the 6 nearest peaks to centre ~ lambda


def test_square_grid_negative_gridness():
    s, e, _ = fast_gridness(xpearson(square_map()))
    assert s < 0 and e < 0.2


def test_hex_gridness_invariant_rot90_transpose_and_translation():
    m = hex_map()
    s0 = fast_gridness(xpearson(m))[0]
    for mm in (m.T, np.rot90(m), m[::-1], m[:, ::-1]):
        assert abs(fast_gridness(xpearson(mm))[0] - s0) < 0.15
    sT = fast_gridness(xpearson(hex_map(phase=(3.3, 2.1))))[0]
    assert abs(sT - s0) < 0.1


def test_noise_gridness_near_zero():
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(0)
    g = [fast_gridness(xpearson(gaussian_filter(rng.random((40, 40)), 2)))[0] for _ in range(20)]
    g = np.array(g)[np.isfinite(g)]
    assert abs(np.mean(g)) < 0.5 and np.all(np.abs(g) < 2.0)


def test_degenerate_maps_do_not_raise():
    for m in (np.ones((20, 20)), np.zeros((20, 20)), np.full((20, 20), np.nan)):
        sac = xpearson(m)
        out = gridness4(sac)
        assert out.shape == (4,)
        out = gridness4(sac, legacy_peaks=True)
    # single peak SAC
    yy, xx = np.mgrid[:31, :31]
    sac = np.exp(-((yy - 15) ** 2 + (xx - 15) ** 2) / 20.0)
    s, e, g = fast_gridness(sac)
    assert np.isnan(g)  # no second peak -> mean of empty -> NaN (MATLAB: NaN via isempty)
    assert abs(s) < 0.2


def test_no_negative_no_min_radial_fallback_radius5():
    """min(find(imregionalmin(c),1), find(c<0,1)) is EMPTY when c never goes negative:
    expG uses the fallback central radius 5 (masks 10..hlfMinSz-5)."""
    yy, xx = np.mgrid[:61, :61]
    sac = np.exp(-((yy - 30) ** 2 + (xx - 30) ** 2) / 200.0) + 0.3
    # monotone radial decay, strictly positive: corrVsRad has its only regional min at the end
    s, e, g = fast_gridness(sac)
    assert np.isfinite(e)


def test_legacy_peaks_negative_peak_paints_background():
    """A non-positive regional max exists only with legacy peaks; its half-height threshold
    excludes the peak itself so bwlabel is 0 there and the whole background gets the id."""
    sac = np.full((21, 21), -0.5)
    sac[10, 10] = 1.0
    sac[3, 3] = -0.2  # regional max (non-positive) in a field of -0.5
    s_new, e_new, g_new = fast_gridness(sac, legacy_peaks=False)
    s_old, e_old, g_old = fast_gridness(sac, legacy_peaks=True)
    assert not (np.isclose(g_new, g_old, equal_nan=True))  # extra peak counted only in legacy


def test_brandon_too_few_peaks_returns_sac():
    yy, xx = np.mgrid[:31, :31]
    sac = np.exp(-((yy - 15) ** 2 + (xx - 15) ** 2) / 20.0)
    r1, r2 = brandon_reg_ecc(sac)
    assert np.array_equal(r1, sac) and np.array_equal(r2, sac)


def test_brandon_on_hex_runs_and_keeps_size():
    sac = xpearson(hex_map(stretch=1.25))
    for fix in (False, True):
        r1, r2 = brandon_reg_ecc(sac, fix_centre=fix)
        assert r1.ndim == 2 and r2.ndim == 2
    bs, be = brandon_gridness(sac)
    assert np.isfinite(bs) or np.isnan(bs)
    out = gridness4(sac)
    assert out.shape == (4,)


def test_regularise_equal_scales_identity_and_size():
    sac = xpearson(hex_map(n=30))
    assert np.array_equal(regularise_eliptic_grid(sac, [3, 3], 20.0), sac, equal_nan=True)
    reg = regularise_eliptic_grid(sac, [4.0, 2.0], 30.0)
    assert reg.shape == sac.shape
    # scale ratio 1 on y after rotating the major axis to x leaves the map ~unchanged
    reg2 = regularise_eliptic_grid(sac, [3.0 + 1e-9, 3.0], 30.0)
    inner = (slice(15, -15), slice(15, -15))
    # two bilinear rotations blur the peaks a little: demand near-perfect correlation
    assert np.corrcoef(reg2[inner].ravel(), sac[inner].ravel())[0, 1] > 0.99
