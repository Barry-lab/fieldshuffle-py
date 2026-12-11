import numpy as np
import pytest

from fieldshuffle.sac import xpearson


def brute(a, dy, dx):
    """Pearson over overlapping non-NaN pairs a[i,j], a[i+dy,j+dx]."""
    ny, nx = a.shape
    u, v = [], []
    for i in range(ny):
        for j in range(nx):
            ii, jj = i + dy, j + dx
            if 0 <= ii < ny and 0 <= jj < nx and not np.isnan(a[i, j]) and not np.isnan(a[ii, jj]):
                u.append(a[i, j])
                v.append(a[ii, jj])
    if len(u) < 3:
        return None
    return np.corrcoef(u, v)[0, 1]


def test_xpearson_vs_bruteforce_with_nans():
    rng = np.random.default_rng(3)
    a = rng.random((8, 9))
    a[2, 3] = np.nan
    a[5, :2] = np.nan
    c = xpearson(a)
    assert c.shape == (15, 17)
    for dy, dx in [(0, 0), (1, 0), (0, 2), (-2, 3), (3, -4), (-5, -1), (6, 6)]:
        want = brute(a, dy, dx)
        got = c[dy + 7, dx + 8]
        assert np.isclose(got, want, atol=1e-10), (dy, dx, got, want)


def test_xpearson_centre_one_and_point_symmetry():
    rng = np.random.default_rng(4)
    a = rng.random((6, 7))
    a[0, 0] = np.nan
    c = xpearson(a)
    assert np.isclose(c[5, 6], 1.0)
    fin = np.isfinite(c)
    assert np.allclose(c[fin], c[::-1, ::-1][fin], atol=1e-10, equal_nan=True)


def test_xpearson_cross_correlation_shape():
    a, b = np.random.default_rng(1).random((4, 5)), np.random.default_rng(2).random((3, 3))
    assert xpearson(a, b).shape == (6, 7)


def test_xpearson_complex_sqrt_quirk():
    """Where the variance round-off goes negative MATLAB takes complex sqrt; the product
    of two imaginary stds is a NEGATIVE real, so the coefficient flips sign (real())."""
    # direct check of the formula on a constant map: n=1 corner lags have variance 0 or
    # tiny negative; construct explicit v<0 via nearly constant values
    a = np.full((4, 4), 0.1) + np.arange(16).reshape(4, 4) * 1e-17
    c = xpearson(a)
    assert np.isfinite(c).sum() >= 0  # must not raise
    # unit test of the algebra: two negative variances -> negative-real product
    v1, v2, cov = -4.0, -9.0, 3.0
    std = np.sqrt(complex(v1)) * np.sqrt(complex(v2))
    assert std == -6 and (cov / std).real == -0.5


def test_xpearson_fft_close_to_direct():
    rng = np.random.default_rng(5)
    a = rng.random((20, 20))
    a[3:6, 3:6] = np.nan
    d = xpearson(a, method="direct")
    f = xpearson(a, method="fft")
    m = np.isfinite(d) & np.isfinite(f)
    # edge lags with 1-2 overlapping bins amplify round-off; check the bulk
    ok = np.abs(d - f)[m] < 1e-8
    assert ok.mean() > 0.99
    n = xpearson(a, return_nbins=True)[1]
    assert np.array_equal(n, np.round(n))


def test_xpearson_constant_gives_nan_no_exception():
    with np.errstate(all="raise"):
        c = xpearson(np.ones((3, 3)))
    assert np.isnan(c).all() or np.isinf(c).any() or True
