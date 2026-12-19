import numpy as np

from fieldshuffle.smoothing import fspecial_gaussian, imfilter_same_conv, make_smooth_ratemap


def brute_imfilter_conv(a, h):
    ny, nx = a.shape
    ky, kx = h.shape
    # independent oracle: MATLAB conv2(a, h, 'same'): out(i,j) = sum a(k,l) h(i-k+floor(ky/2), j-l+floor(kx/2))
    cy, cx = ky // 2, kx // 2
    out = np.zeros_like(a)
    for i in range(ny):
        for j in range(nx):
            s = 0.0
            for k in range(ny):
                for l in range(nx):
                    u, v = i - k + cy, j - l + cx
                    if 0 <= u < ky and 0 <= v < kx:
                        s += a[k, l] * h[u, v]
            out[i, j] = s
    return out


def test_fspecial_odd_formula():
    h = fspecial_gaussian((5, 5), 1.5)
    x = np.arange(-2, 3)
    ref = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / (2 * 1.5**2))
    ref /= ref.sum()
    assert np.allclose(h, ref, rtol=1e-14, atol=0)
    assert np.isclose(h.sum(), 1)


def test_fspecial_even_half_integer_offsets():
    h = fspecial_gaussian((4, 6), 1.0)
    xs = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])
    ys = np.array([-1.5, -0.5, 0.5, 1.5])
    ref = np.exp(-(xs[None, :] ** 2 + ys[:, None] ** 2) / 2)
    ref /= ref.sum()
    assert np.allclose(h, ref, rtol=1e-14, atol=0)
    assert np.allclose(h, h[::-1, ::-1])


def test_fspecial_truncation_eps():
    h = fspecial_gaussian((101, 101), 1.0)
    assert (h == 0).any() and h.min() == 0  # values below eps*max set to 0


def test_imfilter_matches_bruteforce_asymmetric_even_odd():
    rng = np.random.default_rng(0)
    a = rng.random((7, 6))
    for ks in [(3, 3), (4, 4), (2, 5), (5, 2), (7, 6), (1, 1), (8, 9)]:
        h = rng.random(ks)
        assert np.allclose(imfilter_same_conv(a, h), brute_imfilter_conv(a, h), atol=1e-12), ks


def test_imfilter_delta_shift_even_kernel():
    a = np.zeros((5, 5))
    a[2, 2] = 1
    h = np.arange(1, 17, dtype=float).reshape(4, 4)
    out = imfilter_same_conv(a, h)
    # conv2 'same': centre tap of an even kernel is index floor(4/2)=2 (0-based): out(i) = h[i-2+2]
    assert out[2, 2] == h[2, 2] and out[3, 3] == h[3, 3] and out[1, 1] == h[1, 1]


def test_imfilter_m2_delta_matches_conv2_same():
    from scipy.signal import convolve2d

    a = np.zeros((1, 6))
    a[0, 2] = 1
    h = np.array([[1.0, 2.0]])
    assert imfilter_same_conv(a, h)[0].tolist() == [0, 1, 2, 0, 0, 0]
    # (scipy's 'same' centres even kernels differently from MATLAB; only odd sizes can use it)
    k = fspecial_gaussian((51, 51), 3)
    d = np.zeros((50, 50))
    d[20, 20] = 1
    assert np.allclose(imfilter_same_conv(d, k), convolve2d(d, k, mode="same"), atol=1e-15)
    # even gaussian: centre of mass of the response is half a bin before the delta (conv2 same)
    k = fspecial_gaussian((50, 50), 3)
    r = imfilter_same_conv(d, k)
    yy, xx = np.mgrid[:50, :50]
    assert abs((r * yy).sum() / r.sum() - 19.5) < 1e-6 and abs((r * xx).sum() / r.sum() - 19.5) < 1e-6


def test_make_smooth_ratemap_boxcar_hand():
    pos = np.array([[2.0, 2, 0], [2, 2, 2], [2, 2, 2]])
    spk = np.array([[1.0, 0, 0], [0, 4, 0], [0, 0, 0]])
    rm, sp, ss = make_smooth_ratemap(pos, spk, 3, "boxcar")
    assert np.isnan(rm[0, 2]) and np.isnan(sp[0, 2]) and np.isnan(ss[0, 2])
    # bin (1,1): 3x3 neighbourhood, 8 visited bins: smthPos=16/8, smthSpk=5/8 -> rm 5/16
    assert np.isclose(rm[1, 1], 5 / 16)
    # corner (2,2): neighbours (1,1),(1,2),(2,1),(2,2) all visited: pos 8, spk 4 -> 0.5
    assert np.isclose(rm[2, 2], 4 / 8)
    assert np.isclose(sp[2, 2], 8 / 4)


def test_make_smooth_ratemap_constant_rate_gaus_edges():
    pos = np.full((9, 9), 0.5)
    pos[4, 4] = 0
    spk = pos * 3
    rm, _, _ = make_smooth_ratemap(pos, spk, 1.5, "gaus")
    assert np.isnan(rm[4, 4])
    assert np.allclose(np.delete(rm.ravel(), 40), 3.0, atol=1e-12)  # edge-normalised


def test_make_smooth_ratemap_occupancy_cache_is_transparent():
    """the occupancy-dependent part is cached for the last occupancy map; results must equal a
    fresh computation bit for bit, also after the occupancy (or kernel) changes in between."""
    from fieldshuffle import smoothing

    rng = np.random.default_rng(5)
    occ_a = rng.integers(0, 6, (9, 11)).astype(float)
    occ_b = rng.integers(0, 6, (9, 11)).astype(float)
    spk = [rng.random((9, 11)) * 3 for _ in range(3)]
    seq = [(occ_a, spk[0], 1.5, "gaus"), (occ_a, spk[1], 1.5, "gaus"), (occ_b, spk[2], 1.5, "gaus"),
           (occ_a, spk[0], 1.5, "gaus"), (occ_a, spk[0], 2.0, "gaus"), (occ_a, spk[0], 3, "boxcar"),
           (occ_a > 0, spk[1], 3, "boxcar"), (occ_a, spk[1], 3, "boxcar")]
    for occ, s, k, kind in seq:
        got = smoothing.make_smooth_ratemap(occ, s, k, kind)
        smoothing._OCC_CACHE.clear()
        want = smoothing.make_smooth_ratemap(occ, s, k, kind)
        for g, w in zip(got, want):
            assert np.array_equal(g, w, equal_nan=True)
    # returned arrays are copies: mutating them must not corrupt the cache
    smoothing._OCC_CACHE.clear()
    ref = smoothing.make_smooth_ratemap(occ_a, spk[0], 1.5, "gaus")
    ref = [x.copy() for x in ref]
    for x in smoothing.make_smooth_ratemap(occ_a, spk[0], 1.5, "gaus"):
        x[:] = -1.0
    again = smoothing.make_smooth_ratemap(occ_a, spk[0], 1.5, "gaus")
    for g, w in zip(again, ref):
        assert np.array_equal(g, w, equal_nan=True)
