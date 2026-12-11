import numpy as np

from fieldshuffle.smoothing import fspecial_gaussian, imfilter_same_conv, make_smooth_ratemap


def brute_imfilter_conv(a, h):
    ny, nx = a.shape
    ky, kx = h.shape
    cy, cx = (ky + 1) // 2 - 1, (kx + 1) // 2 - 1  # 0-based centre of the unflipped kernel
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
    # centre tap of an even kernel is index (4+1)//2-1 = 1 (0-based): out(i) = h[i-2+1]
    assert out[2, 2] == h[1, 1] and out[3, 3] == h[2, 2] and out[1, 1] == h[0, 0]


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
