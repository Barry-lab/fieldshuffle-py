"""Tests for gridscore.maxradii (max-over-radii gridness)."""
import os

import numpy as np
import pytest

from gridscore.maxradii import (autocorrelogram_fft, max_over_radii,
                                max_over_radii_from_sac)

GOLDEN = os.path.join(os.path.dirname(__file__), "data", "golden_synthetic.npz")


@pytest.fixture(scope="module")
def golden():
    return np.load(GOLDEN)


@pytest.fixture(scope="module", params=[50, 40])
def case(request, golden):
    k = request.param
    return k, golden["maps%d" % k], golden


# ---------------------------------------------------------------- golden values
def test_matches_golden_fast_version(case):
    k, maps, d = case
    g, r0 = max_over_radii(maps)
    assert g.dtype == np.float64 and np.issubdtype(r0.dtype, np.integer)
    np.testing.assert_array_equal(r0, d["C_fast_r0_%d" % k])
    # The stored values were produced by the same algorithm on another machine; FFT
    # rounding makes them differ by ~1e-13 (bit-exactness against the original code
    # on the same machine is checked separately, outside the test-suite).
    gold = d["C_fast2_%d" % k]
    np.testing.assert_array_equal(np.isnan(g), np.isnan(gold))
    np.testing.assert_allclose(g, gold, rtol=0, atol=1e-11, equal_nan=True)


@pytest.mark.parametrize("name", ["C_fast", "C_r2orig"])
def test_matches_earlier_versions(case, name):
    k, maps, d = case
    g, _ = max_over_radii(maps)
    ref = d["%s_%d" % (name, k)]
    np.testing.assert_array_equal(np.isnan(g), np.isnan(ref))
    ok = ~np.isnan(ref)
    assert np.max(np.abs(g[ok] - ref[ok])) <= 2e-6
    assert np.sum((g[ok] > 0.3) != (ref[ok] > 0.3)) == 0


# ---------------------------------------------------------------- slow reference
def _rotate_bilinear(sac, angle_deg):
    """sac sampled at (cos t u - sin t v, sin t u + cos t v), (u, v) = pixel offsets (x, y) from the
    centre pixel; bilinear, zero outside (torch grid_sample, align_corners=True, padding zeros)."""
    s = sac.shape[0]; c = s // 2
    v, u = np.mgrid[-c:c + 1, -c:c + 1].astype(float)
    t = np.deg2rad(angle_deg)
    xs = np.cos(t) * u - np.sin(t) * v
    ys = np.sin(t) * u + np.cos(t) * v
    x0 = np.floor(xs).astype(int); y0 = np.floor(ys).astype(int)
    fx = xs - x0; fy = ys - y0
    out = np.zeros_like(sac)
    for dy, dx, w in ((0, 0, (1 - fy) * (1 - fx)), (0, 1, (1 - fy) * fx),
                      (1, 0, fy * (1 - fx)), (1, 1, fy * fx)):
        yy = y0 + dy + c; xx = x0 + dx + c
        inside = (yy >= 0) & (yy < s) & (xx >= 0) & (xx < s)
        vals = np.zeros_like(sac)
        vals[inside] = sac[yy[inside], xx[inside]]
        out += w * vals
    return out


def _pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    va = (a * a).sum(); vb = (b * b).sum()
    if va <= 1e-9 or vb <= 1e-9:      # no variance in the annulus -> undefined
        return np.nan
    return (a * b).sum() / np.sqrt(va * vb)


def _reference(m):
    sac = autocorrelogram_fft(m)
    s = sac.shape[0]; c = s // 2
    yy, xx = np.mgrid[-c:c + 1, -c:c + 1]
    rr = np.hypot(yy, xx)
    ring = np.floor(rr + .5).astype(int)
    rad = np.array([sac[ring == k].mean() for k in range(c)])
    cands = [k for k in range(c) if rad[k] < 0]
    cands += [k for k in range(1, c - 1) if rad[k] < rad[k - 1] and rad[k] <= rad[k + 1]]
    r0 = max(2, min(cands) if cands else 3)
    rot = {a: _rotate_bilinear(sac, a) for a in (30, 60, 90, 120, 150)}
    best = np.nan
    for R in range(5, c, 2):
        if not (r0 + 1 <= R - 2):
            continue
        mask = (rr >= r0) & (rr <= R)
        r = {a: _pearson(sac[mask], rot[a][mask]) for a in rot}
        gR = min(r[60], r[120]) - max(r[30], r[90], r[150])
        if not np.isnan(gR) and (np.isnan(best) or gR > best):
            best = gR
    return best, r0


def test_matches_slow_reference(case):
    # Variance-threshold edge cases: the fast code thresholds the half-plane sum of squares
    # at 0.5e-9, the reference the full-plane sum at 1e-9 (identical definition); only an
    # annulus with a variance within rounding of 1e-9 could differ, none occurs here.
    k, maps, d = case
    g, r0 = max_over_radii(maps)
    for i, m in enumerate(maps):
        gr, r0r = _reference(m)
        assert r0r == r0[i]
        assert (np.isnan(gr) and np.isnan(g[i])) or abs(gr - g[i]) <= 1e-9, (i, gr, g[i])


# ---------------------------------------------------------------- consistency
def _shared_maps(n=20, nb=30, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, nb, nb))
    x[:, :4, :6] = np.nan; x[:, -3:, :] = np.nan; x[:, 10, 5:25] = np.nan
    return x


def _distinct_maps(n=20, nb=30, seed=1):
    x = _shared_maps(n, nb, seed)
    rng = np.random.default_rng(seed + 100)
    for i in range(0, n, 2):
        x[i, rng.integers(nb), :] = np.nan
        x[i, :, rng.integers(nb)] = np.nan
    return x


def _both(case_name):
    return _shared_maps() if case_name == "shared" else _distinct_maps()


@pytest.mark.parametrize("kind", ["shared", "distinct"])
def test_from_sac_agrees(kind, case):
    maps = _both(kind)
    for x in (maps, case[1][:12]):
        g, r0 = max_over_radii(x)
        gs, rs = max_over_radii_from_sac(autocorrelogram_fft(x))
        np.testing.assert_array_equal(rs, r0)
        np.testing.assert_array_equal(np.isnan(gs), np.isnan(g))
        assert np.nanmax(np.abs(gs - g)) <= 1e-9


@pytest.mark.parametrize("kind", ["shared", "distinct"])
def test_chunk_and_single_invariance(kind):
    maps = _both(kind)
    g, r0 = max_over_radii(maps)
    # The batched FFT is not bit-reproducible across batch sizes (rounding ~1e-15, a property
    # of the FFT library), so chunking is checked to 1e-12; the same chunk is exactly repeatable.
    np.testing.assert_array_equal(max_over_radii(maps)[0], g)
    for chunk in (1, 3, 7, 64):
        g2, r2 = max_over_radii(maps, chunk=chunk)
        np.testing.assert_allclose(g2, g, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(r2, r0)
    for i in (0, 1, 5):
        gi, ri = max_over_radii(maps[i])
        assert isinstance(gi, float) and isinstance(ri, int)
        assert abs(gi - g[i]) <= 1e-12 and ri == r0[i]
        gs, rs = max_over_radii_from_sac(autocorrelogram_fft(maps[i]))
        assert abs(gs - g[i]) <= 1e-9 and rs == r0[i]


def test_autocorrelogram_properties():
    maps = _distinct_maps(4, 25)
    sac = autocorrelogram_fft(maps)
    assert sac.shape == (4, 49, 49) and np.isfinite(sac).all()
    np.testing.assert_array_equal(autocorrelogram_fft(maps[2]), sac[2])
    # 1 at lag 0, 0 where overlap is tiny
    np.testing.assert_allclose(sac[:, 24, 24], 1.0, atol=1e-9)
    assert (sac[:, 0, 0] == 0).all()
    # a more permissive overlap limit keeps more lags non-zero
    assert (autocorrelogram_fft(maps, min_overlap=2) != 0).sum() > (sac != 0).sum()


def test_step_option():
    maps = _shared_maps(6)
    g1, _ = max_over_radii(maps, step=1)
    g2, _ = max_over_radii(maps, step=2)
    g3, _ = max_over_radii(maps, step=3)
    assert g1.shape == g2.shape == g3.shape == (6,)
    # step=1 includes every radius step=2 does (not validated against any earlier code)
    ok = ~np.isnan(g2)
    assert (g1[ok] >= g2[ok] - 1e-12).all()
    gs, _ = max_over_radii_from_sac(autocorrelogram_fft(maps), step=3)
    np.testing.assert_allclose(gs, g3, atol=1e-9, equal_nan=True)
    with pytest.raises(ValueError):
        max_over_radii(maps, step=0)


def test_bad_input():
    with pytest.raises(ValueError):
        max_over_radii(np.zeros((3, 20, 21)))
    with pytest.raises(ValueError):
        max_over_radii(np.zeros(20))
    with pytest.raises(ValueError):
        max_over_radii(np.zeros((2, 2, 20, 20)))
    with pytest.raises(ValueError):
        max_over_radii_from_sac(np.zeros((3, 40, 40)))      # even size
    with pytest.raises(ValueError):
        max_over_radii_from_sac(np.zeros((3, 39, 41)))


def test_from_sac_nan_is_zero():
    maps = _shared_maps(4)
    sac = autocorrelogram_fft(maps)
    sac2 = sac.copy(); sac2[:, 0, 0] = np.nan; sac[:, 0, 0] = 0
    np.testing.assert_array_equal(max_over_radii_from_sac(sac2)[0], max_over_radii_from_sac(sac)[0])


def test_flat_and_tiny_maps():
    g, r0 = max_over_radii(np.zeros((2, 20, 20)))  # no variance -> NaN
    assert np.isnan(g).all()
    g, r0 = max_over_radii(np.zeros((0, 20, 20)))
    assert g.shape == (0,) and r0.shape == (0,)
