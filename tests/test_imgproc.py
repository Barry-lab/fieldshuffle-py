import numpy as np
import pytest

from fieldshuffle import imgproc as ip
from fieldshuffle.imgproc import (
    bwlabel8,
    find_colmajor,
    imregionalmax,
    imregionalmin,
    imrotate_bilinear,
    interp2_linear,
    watershed_matlab,
)


def test_regionalmax_plateau_and_borders():
    a = np.array([[1, 1, 0, 0], [0, 0, 0, 2], [0, 3, 3, 2], [0, 0, 0, 0.0]])
    m = imregionalmax(a)
    exp = np.array([[1, 1, 0, 0], [0, 0, 0, 1], [0, 1, 1, 1], [0, 0, 0, 0]], dtype=bool)
    # plateau (0,0)-(0,1) touches the border, still a maximum; the 2-plateau is adjacent to
    # the 3 plateau (higher) so it is NOT a max.
    exp[1, 3] = exp[2, 3] = False
    assert np.array_equal(m, exp)


def test_regionalmax_plateau_with_higher_neighbour_not_max_and_diagonal():
    a = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 2.0]])  # diagonal neighbour 2 > 1 (8-conn)
    m = imregionalmax(a)
    assert m.tolist() == [[False] * 3, [False] * 3, [False, False, True]]


def test_regionalmax_1d_and_constant():
    v = np.array([0, 1, 1, 0, 2, 2, 5, 5.0])
    assert imregionalmax(v).tolist() == [False, True, True, False, False, False, True, True]
    assert imregionalmin(v).tolist() == [True, False, False, True, False, False, False, False]
    assert imregionalmax(np.ones((3, 4))).all()


def test_find_colmajor_order():
    m = np.zeros((3, 3), bool)
    m[2, 0] = m[0, 1] = m[1, 1] = m[0, 2] = True
    r, c = find_colmajor(m)
    assert list(zip(r, c)) == [(2, 0), (0, 1), (1, 1), (0, 2)]


def test_bwlabel8_column_major_numbering_and_diagonal():
    m = np.zeros((4, 4), bool)
    m[3, 0] = True  # first in column-major order
    m[0, 1] = True
    m[1, 2] = True  # diagonal neighbour of (0,1) -> same component (8-conn)
    m[3, 3] = True
    lab = bwlabel8(m)
    assert lab[3, 0] == 1 and lab[0, 1] == 2 and lab[1, 2] == 2 and lab[3, 3] == 3
    # 4-connected would split; check 8-conn merges a diagonal pair only
    assert lab.max() == 3


def test_imrotate_multiples_of_90_exact():
    a = np.arange(25, dtype=float).reshape(5, 5)
    assert np.array_equal(imrotate_bilinear(a, 90), np.rot90(a, 1))
    assert np.array_equal(imrotate_bilinear(a, 180), np.rot90(a, 2))
    assert np.array_equal(imrotate_bilinear(a, 270), np.rot90(a, 3))
    assert np.array_equal(imrotate_bilinear(a, -90), np.rot90(a, -1))
    assert np.array_equal(imrotate_bilinear(a, 0), a)


def test_imrotate_direction_ccw_as_displayed():
    a = np.zeros((9, 9))
    a[4, 7] = 1  # right of centre (4,4)
    r = imrotate_bilinear(a, 45)
    i, j = np.unravel_index(np.argmax(r), r.shape)
    assert i < 4 and j > 4  # moved to the upper right (counter-clockwise on screen)
    ci = (r * np.arange(9)[:, None]).sum() / r.sum()
    cj = (r * np.arange(9)[None, :]).sum() / r.sum()
    assert abs(ci - (4 - 3 / np.sqrt(2))) < 0.35 and abs(cj - (4 + 3 / np.sqrt(2))) < 0.35
    r90 = imrotate_bilinear(a, 90)
    assert r90[1, 4] == 1  # top, centre column


def test_imrotate_crop_and_loose_sizes():
    a = np.random.default_rng(0).random((5, 5))
    assert imrotate_bilinear(a, 45, "crop").shape == (5, 5)
    # 'edges_ceil': half extent 2.5 -> 2.5*(cos45+sin45)=3.5355 -> ceil(7.07)=8
    assert imrotate_bilinear(a, 45, "loose").shape == (8, 8)
    assert imrotate_bilinear(np.zeros((3, 5)), 90, "loose").shape == (5, 3)
    assert imrotate_bilinear(a, 0, "loose").shape == (5, 5)


def test_imrotate_constant_interior_and_edge_modes():
    a = np.ones((21, 21))
    r = imrotate_bilinear(a, 30)
    yy, xx = np.mgrid[:21, :21]
    inside = (yy - 10) ** 2 + (xx - 10) ** 2 <= 9.5**2
    assert np.allclose(r[inside], 1.0, atol=1e-12)
    # corners are outside the source -> 0
    assert r[0, 0] == 0
    # blend vs hard just outside the image: point at coordinate -0.5
    one = np.ones((3, 3))
    blend = ip._bilinear_fill(one, np.array([-0.5]), np.array([1.0]), "fill_blend")
    hard = ip._bilinear_fill(one, np.array([-0.5]), np.array([1.0]), "hard")
    assert np.isclose(blend[0], 0.5) and hard[0] == 0.0
    # inside is identical
    assert np.allclose(
        ip._bilinear_fill(one, np.array([0.3, 1.9]), np.array([0.2, 1.1]), "hard"),
        ip._bilinear_fill(one, np.array([0.3, 1.9]), np.array([0.2, 1.1]), "fill_blend"),
    )


def test_interp2_linear_values_and_bounds():
    z = np.arange(12, dtype=float).reshape(3, 4)  # z(y,x) = 4*(y-1)+(x-1) in 1-based
    v = interp2_linear(z, np.array([1.0, 2.5, 4.0]), np.array([1.0, 2.0, 3.0]))
    assert v.shape == (3, 3)
    assert np.isclose(v[0, 0], 0) and np.isclose(v[1, 1], 4 + 1.5) and np.isclose(v[2, 2], 11)
    # pointwise queries (arrays of identical shape): bounds inclusive, outside -> NaN
    xi = np.array([[0.999, 4.001, 4.0, 1.0, 2.0, 2.0]])
    yi = np.array([[2.0, 2.0, 3.0, 1.0, 0.5, np.nan]])
    p = interp2_linear(z, xi, yi)
    assert p.shape == (1, 6)
    assert np.isnan(p[0, [0, 1, 4, 5]]).all()
    assert p[0, 2] == 11 and p[0, 3] == 0


def two_gauss(n=40):
    yy, xx = np.mgrid[:n, :n]
    g = lambda cy, cx, s: np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s**2))
    return g(15, 10, 4) + 0.8 * g(22, 30, 4)


def test_watershed_two_gaussians_two_labels_and_ridge():
    a = -two_gauss()
    ws = watershed_matlab(a)
    labs = set(np.unique(ws)) - {0}
    assert labs == {1, 2}
    assert (ws == 0).any()
    assert ws[15, 10] != ws[22, 30] and ws[15, 10] > 0 and ws[22, 30] > 0
    # labels numbered in column-major order of the minima: column 10 before column 30
    assert ws[15, 10] == 1 and ws[22, 30] == 2
    # ridge lies between the peaks (every pixel on the segment between peaks changes label once)
    assert (ws == 0)[:, 15:26].any()


def test_watershed_plateau_minimum():
    a = np.ones((7, 7))
    a[2:5, 1:3] = 0  # 3x2 plateau minimum
    a[3, 5] = 0.2  # single pixel minimum
    ws = watershed_matlab(a)
    assert set(np.unique(ws)) - {0} == {1, 2}
    assert (ws[2:5, 1:3] == 1).all() and ws[3, 5] == 2


def test_watershed_single_flat_image():
    ws = watershed_matlab(np.zeros((4, 4)))
    assert (ws == 1).all()


def test_watershed_meyer_vs_skimage_agreement():
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(11)
    fr = []
    for _ in range(30):
        a = gaussian_filter(rng.random((40, 40)), 3)
        w1 = watershed_matlab(-a)
        w2 = watershed_matlab(-a, method="skimage")
        both = (w1 > 0) & (w2 > 0)
        # compare partitions up to label renaming (labels come from the same minima -> equal ids)
        fr.append((w1[both] == w2[both]).mean())
    assert np.mean(fr) > 0.95, np.mean(fr)
    print("watershed meyer vs skimage: mean fraction identical", np.mean(fr), "min", np.min(fr))


def test_regionalmax_scipy_equals_skimage_random_plateaus():
    skm = pytest.importorskip("skimage.morphology")
    rng = np.random.default_rng(0)
    n = 0
    for k in range(400):
        shape = tuple(rng.integers(1, 16, size=2))
        a = rng.integers(0, rng.integers(2, 6), size=shape).astype(float)
        for conn in (8, 4):
            got = imregionalmax(a, conn)
            if (a == a.flat[0]).all():
                want = np.ones(shape, bool)
            else:
                want = skm.local_maxima(a, connectivity=2 if conn == 8 else 1, allow_borders=True)
            assert np.array_equal(got, want), (a, conn)
            gmin = imregionalmin(a, conn)
            wmin = np.ones(shape, bool) if (a == a.flat[0]).all() else skm.local_minima(a, connectivity=2 if conn == 8 else 1, allow_borders=True)
            assert np.array_equal(gmin, wmin)
            n += 1
    assert n == 800


def test_regionalmax_stack_and_1d_and_inf():
    rng = np.random.default_rng(1)
    st = rng.integers(0, 4, size=(5, 9, 7)).astype(float)
    got = imregionalmax(st)
    for i in range(5):
        assert np.array_equal(got[i], imregionalmax(st[i]))
    v = np.array([np.inf, 1, 1, -np.inf, -np.inf, 2.0])
    assert imregionalmax(v).tolist() == [True, False, False, False, False, True]


def test_meyer_watershed_and_imgproc_do_not_need_skimage():
    import subprocess, sys
    code = (
        "import sys; sys.modules['skimage']=None; import numpy as np; "
        "from fieldshuffle import master, synth, fields, gridness; from fieldshuffle.imgproc import watershed_matlab; "
        "print(watershed_matlab(-np.random.rand(10,10)).max())"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_regionalmax_skimage_backend_runs_and_agrees():
    pytest.importorskip("skimage")
    rng = np.random.default_rng(3)
    a = rng.integers(0, 4, size=(9, 11)).astype(float)
    assert np.array_equal(imregionalmax(a, backend="skimage"), imregionalmax(a))
    st = rng.integers(0, 4, size=(3, 9, 11)).astype(float)
    assert np.array_equal(imregionalmax(st, backend="skimage"), imregionalmax(st))
    assert np.array_equal(imregionalmin(a, backend="skimage"), imregionalmin(a))


def _watershed_meyer_literal(a, conn=8):
    """Straightforward array-indexed Meyer flooding (the documented algorithm of
    ``watershed_matlab``): used as an oracle for the list-based implementation."""
    import heapq

    from scipy import ndimage as ndi

    from fieldshuffle.imgproc import _NB4, _NB8, bwlabel8, find_colmajor, imregionalmin

    ny, nx = a.shape
    minima = imregionalmin(a, conn)
    lab = (bwlabel8(minima) if conn == 8 else ndi.label(minima)[0]).astype(np.int64)
    nbs = _NB8 if conn == 8 else _NB4
    queued = np.zeros((ny, nx), dtype=bool)
    heap, counter = [], 0

    def push(i, j):
        nonlocal counter
        for di, dj in nbs:
            ii, jj = i + di, j + dj
            if 0 <= ii < ny and 0 <= jj < nx and lab[ii, jj] == 0 and not queued[ii, jj]:
                queued[ii, jj] = True
                heapq.heappush(heap, (a[ii, jj], counter, ii, jj))
                counter += 1

    for i, j in zip(*[x.tolist() for x in find_colmajor(lab > 0)]):
        push(i, j)
    while heap:
        _, _, i, j = heapq.heappop(heap)
        labs = {int(lab[i + di, j + dj]) for di, dj in nbs
                if 0 <= i + di < ny and 0 <= j + dj < nx and lab[i + di, j + dj] > 0}
        if len(labs) == 1:
            lab[i, j] = labs.pop()
            push(i, j)
    return lab


def test_watershed_matlab_equals_literal_flooding_with_ties():
    from fieldshuffle.imgproc import watershed_matlab

    rng = np.random.default_rng(11)
    for t in range(240):
        ny, nx = rng.integers(1, 25, 2)
        if t % 3 == 0:
            a = rng.integers(0, 4, (ny, nx)).astype(float)  # many plateaus / ties
        elif t % 3 == 1:
            a = rng.random((ny, nx))
        else:
            a = np.round(rng.random((ny, nx)) * 5) / 5
        if t % 7 == 0:
            a[rng.random((ny, nx)) < 0.1] = np.nan
        for conn in (8, 4):
            assert np.array_equal(watershed_matlab(a, conn), _watershed_meyer_literal(a, conn))
