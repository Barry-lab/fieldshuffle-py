"""Equivalents of the MATLAB Image Processing Toolbox functions used by the analysis.

``imregionalmax/min``, ``find`` (column-major), ``bwlabel`` (8-conn), ``imrotate``
(bilinear), ``interp2`` (linear) and ``watershed``.
"""
from __future__ import annotations

import heapq

import numpy as np
from scipy import ndimage as ndi

# ---------------------------------------------------------------------------
# imrotate conventions.  These three module level defaults were chosen empirically
# from the firstCellFig1 gridness equivalence test, see notes/phase1_equivalence.md
# and DEVIATIONS.md.
# ---------------------------------------------------------------------------
ROTATION_DIRECTION = +1  # +1 = counter-clockwise as displayed (rows down), -1 = clockwise
EDGE_MODE = "fill_blend"  # 'fill_blend' (zero-padded bilinear) or 'hard' (outside [1,n] -> 0)
LOOSE_SIZE = "edges_ceil"  # see _loose_out_size; evidence in notes/phase1_equivalence.md


_OFF8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
_OFF4 = [(-1, 0), (0, -1), (0, 1), (1, 0)]


def _shifted(a, di, dj, fill):
    """out[..., i, j] = a[..., i+di, j+dj] (``fill`` outside the array); last two axes."""
    ny, nx = a.shape[-2:]
    out = np.full_like(a, fill)
    ys = slice(max(0, -di), ny - max(0, di))
    yd = slice(max(0, di), ny - max(0, -di))
    xs = slice(max(0, -dj), nx - max(0, dj))
    xd = slice(max(0, dj), nx - max(0, -dj))
    out[..., ys, xs] = a[..., yd, xd]
    return out


def imregionalmax(a, conn=8, backend="scipy"):
    """MATLAB ``imregionalmax`` for 2-D arrays, column vectors and STACKS (..., ny, nx).

    A regional maximum is a plateau (connected set of equal values) whose neighbours
    are all strictly lower.  The array border is NOT treated as a lower neighbour, i.e.
    plateaus touching the border can be maxima.  A constant array returns all-True
    (assumed MATLAB behaviour; degenerate SAC only).  NaN must be removed beforehand.

    ``backend='scipy'`` (default, numpy/scipy only): a pixel is *not* maximal if it has a
    higher neighbour; this property is propagated through equal-valued neighbours until
    stable (exact plateau semantics).  ``backend='skimage'`` uses
    ``skimage.morphology.local_maxima`` (optional dependency; used in tests).
    """
    a = np.asarray(a, dtype=float)
    shape = a.shape
    a3 = a.reshape(-1, 1) if a.ndim == 1 else a
    if backend == "skimage":
        from skimage.morphology import local_maxima

        if a3.ndim == 2:
            if a3.size and (a3 == a3.flat[0]).all():
                return np.ones(shape, dtype=bool)
            return local_maxima(a3, connectivity=2 if conn == 8 else 1, allow_borders=True).reshape(shape).astype(bool)
        return np.stack([imregionalmax(x, conn, "skimage") for x in a3.reshape((-1,) + a3.shape[-2:])]).reshape(shape)
    offs = _OFF8 if conn == 8 else _OFF4
    shifted = [(_shifted(a3, di, dj, -np.inf), di, dj) for di, dj in offs]
    bad = np.zeros(a3.shape, dtype=bool)
    for sh, _, _ in shifted:
        bad |= sh > a3
    eq = [sh == a3 for sh, _, _ in shifted]
    while True:
        grow = bad.copy()
        for e, (_, di, dj) in zip(eq, shifted):
            grow |= _shifted(bad, di, dj, False) & e
        if (grow == bad).all():
            break
        bad = grow
    return (~bad).reshape(shape)


def imregionalmin(a, conn=8, backend="scipy"):
    """MATLAB ``imregionalmin`` (see :func:`imregionalmax`)."""
    return imregionalmax(-np.asarray(a, dtype=float), conn, backend)


def find_colmajor(mask):
    """MATLAB ``[r, c] = find(mask)``: 0-based (rows, cols) in column-major order."""
    c, r = np.nonzero(np.asarray(mask).T)
    return r, c


_S8 = np.ones((3, 3), dtype=int)


def bwlabel8(mask):
    """MATLAB ``bwlabel(mask, 8)``: labels numbered in column-major order of the first
    pixel of each component (what MATLAB's run-length scan produces)."""
    mask = np.asarray(mask, dtype=bool)
    lab, n = ndi.label(mask, structure=_S8)
    if n <= 1:
        return lab
    # first occurrence (column-major) of every label
    flat = lab.ravel(order="F")
    nz = np.flatnonzero(flat)
    _, first = np.unique(flat[nz], return_index=True)  # labels sorted ascending
    order = np.argsort(nz[first], kind="stable")  # component ranks by first pixel
    remap = np.zeros(n + 1, dtype=lab.dtype)
    remap[np.arange(1, n + 1)[order]] = np.arange(1, n + 1)
    return remap[lab]


# ---------------------------------------------------------------------------
# imrotate
# ---------------------------------------------------------------------------
def _loose_out_size(in_shape, theta, loose_size):
    """Output size of the 'loose' bounding box (candidate conventions, see DEVIATIONS.md).

    'spec'   : half extents (n-1)/2, hiB = ceil(raw/2)*2, out = 2*hiB+1
    'tight'  : half extents (n-1)/2, out = 2*ceil(raw)+1
    'edges_ceil'  : half extents n/2 (pixel edges), out = ceil(2*raw)
    'edges_round' : half extents n/2, out = round(2*raw)
    'edges_ceil_odd' : as edges_ceil, bumped to odd
    'ctr_ceil' : half extents (n-1)/2, out = ceil(2*raw)+1
    """
    edge_based = loose_size.startswith("edges")
    hy = in_shape[0] / 2.0 if edge_based else (in_shape[0] - 1) / 2.0
    hx = in_shape[1] / 2.0 if edge_based else (in_shape[1] - 1) / 2.0
    c, s = np.cos(theta), np.sin(theta)
    xs, ys = [], []
    for cx in (-hx, hx):
        for cy in (-hy, hy):
            xs.append(abs(cx * c + cy * s))
            ys.append(abs(-cx * s + cy * c))
    rx, ry = max(xs), max(ys)
    out = []
    for raw in (ry, rx):
        if loose_size == "spec":
            out.append(int(2 * np.ceil(raw / 2.0) * 2.0 + 1))
        elif loose_size == "tight":
            out.append(int(2 * np.ceil(raw - 1e-9) + 1))
        elif loose_size == "ctr_ceil":
            out.append(int(np.ceil(2 * raw - 1e-9) + 1))
        elif loose_size == "edges_ceil":
            out.append(int(np.ceil(2 * raw - 1e-9)))
        elif loose_size == "edges_round":
            out.append(int(np.floor(2 * raw + 0.5)))
        elif loose_size == "edges_ceil_odd":
            o = int(np.ceil(2 * raw - 1e-9))
            out.append(o + 1 if o % 2 == 0 else o)
        else:
            raise ValueError(loose_size)
    return tuple(out)


def _bilinear_taps(shape, sy, sx, edge):
    """Bilinear taps into the zero-padded (ny+2, nx+2) array: returns (flat padded indices
    (4, ...), weights (4, ...)); weights are 0 where the sample is outside."""
    ny, nx = shape
    y0 = np.floor(sy)
    x0 = np.floor(sx)
    fy = sy - y0
    fx = sx - x0
    # blend region: coordinates in (-1, n) are interpolated against the zero padding
    ok = (y0 >= -1) & (y0 <= ny - 1) & (x0 >= -1) & (x0 <= nx - 1)
    if edge == "hard":
        ok &= (sy >= 0) & (sy <= ny - 1) & (sx >= 0) & (sx <= nx - 1)
    elif edge != "fill_blend":
        raise ValueError(edge)
    yi = np.clip(y0.astype(np.int64) + 1, 0, ny + 1)
    xi = np.clip(x0.astype(np.int64) + 1, 0, nx + 1)
    yi1 = np.clip(yi + 1, 0, ny + 1)
    xi1 = np.clip(xi + 1, 0, nx + 1)
    w = np.stack([(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx])
    w = np.where(ok, w, 0.0)
    idx = np.stack([yi * (nx + 2) + xi, yi * (nx + 2) + xi1, yi1 * (nx + 2) + xi, yi1 * (nx + 2) + xi1])
    return idx, w


def _bilinear_fill(a, sy, sx, edge):
    ny, nx = a.shape
    pad = np.zeros((ny + 2, nx + 2))
    pad[1:-1, 1:-1] = a
    idx, w = _bilinear_taps(a.shape, sy, sx, edge)
    pf = pad.ravel()
    return pf[idx[0]] * w[0] + pf[idx[1]] * w[1] + pf[idx[2]] * w[2] + pf[idx[3]] * w[3]


def imrotate_bilinear(a, angle_deg, bbox="crop", edge=None, direction=None, loose_size=None):
    """MATLAB ``imrotate(a, angle, 'bilinear', bbox)`` for a 2-D double array.

    Rotation is about the geometric centre ``((n-1)/2`` 0-based).  ``direction=+1`` is
    counter-clockwise *as displayed* (row 0 on top).  Outside pixels are 0.
    ``bbox='crop'`` keeps the input size; ``'loose'`` returns the enlarged array (size
    per ``loose_size``).  Multiples of 90 degrees use exact ``np.rot90``.
    ``edge``/``direction``/``loose_size`` default to the module level constants.
    """
    edge = EDGE_MODE if edge is None else edge
    direction = ROTATION_DIRECTION if direction is None else direction
    loose_size = LOOSE_SIZE if loose_size is None else loose_size
    a = np.asarray(a, dtype=float)
    ang = float(angle_deg)
    if ang % 90 == 0:
        k = int(round(ang / 90)) * direction
        r = np.rot90(a, k)
        if bbox == "loose" or r.shape == a.shape:
            return r
    theta = np.deg2rad(ang) * direction
    if bbox == "crop":
        out_shape = a.shape
    elif bbox == "loose":
        out_shape = _loose_out_size(a.shape, theta, loose_size)
    else:
        raise ValueError(bbox)
    oy, ox = out_shape
    yo = (np.arange(oy) - (oy - 1) / 2.0)[:, None]
    xo = (np.arange(ox) - (ox - 1) / 2.0)[None, :]
    c, s = np.cos(theta), np.sin(theta)
    sx = xo * c - yo * s + (a.shape[1] - 1) / 2.0
    sy = xo * s + yo * c + (a.shape[0] - 1) / 2.0
    return _bilinear_fill(a, sy, sx, edge)


# ---------------------------------------------------------------------------
# interp2
# ---------------------------------------------------------------------------
def interp2_linear(z, xi, yi):
    """MATLAB ``interp2(Z, XI, YI)`` (linear).  Sample points use 1-based grid
    coordinates (``Z(1,1)`` is at x=1,y=1).  ``xi`` and ``yi`` may be 1-D vectors, in
    which case they define a plaid grid with output shape ``(len(yi), len(xi))`` (MATLAB
    row-vector XI with column-vector YI), or arrays of identical shape for pointwise
    queries.  Points outside ``[1, n]`` (inclusive) give NaN."""
    z = np.asarray(z, dtype=float)
    xi = np.asarray(xi, dtype=float)
    yi = np.asarray(yi, dtype=float)
    if xi.ndim == 1 and yi.ndim == 1:
        xi, yi = np.meshgrid(xi, yi)
    ny, nx = z.shape
    with np.errstate(invalid="ignore"):
        bad = ~((xi >= 1) & (xi <= nx) & (yi >= 1) & (yi <= ny))  # also catches NaN
        x = np.where(bad, 1.0, xi) - 1
        y = np.where(bad, 1.0, yi) - 1
    x0 = np.minimum(np.floor(x).astype(np.int64), max(nx - 2, 0))
    y0 = np.minimum(np.floor(y).astype(np.int64), max(ny - 2, 0))
    x1 = np.minimum(x0 + 1, nx - 1)
    y1 = np.minimum(y0 + 1, ny - 1)
    fx = x - x0
    fy = y - y0
    v = (
        z[y0, x0] * (1 - fy) * (1 - fx)
        + z[y0, x1] * (1 - fy) * fx
        + z[y1, x0] * fy * (1 - fx)
        + z[y1, x1] * fy * fx
    )
    return np.where(bad, np.nan, v)


# ---------------------------------------------------------------------------
# watershed
# ---------------------------------------------------------------------------
_NB8 = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]  # (di, dj), col-major
_NB4 = [(0, -1), (-1, 0), (1, 0), (0, 1)]


def watershed_matlab(a, conn=8, method="meyer"):
    """Approximation of MATLAB ``watershed(a)`` (``a`` 2-D float; default connectivity 8).

    ``method='meyer'`` (default): (1) regional minima (plateau aware) are labelled in
    column-major component order; (2) a priority queue keyed by (pixel value, insertion
    counter) is seeded with the unlabelled neighbours of the minima; (3) a popped pixel
    whose labelled neighbours all share one label receives it (and its unqueued
    neighbours are queued); a pixel that touches >1 labels becomes a ridge (0) and does
    not propagate.  Returns an int array, 0 = ridge line.

    MATLAB's mex implementation may break ties on plateaus differently; this is
    documented in DEVIATIONS.md and cannot be verified without MATLAB.

    ``method='skimage'``: ``skimage.segmentation.watershed(..., connectivity=2,
    watershed_line=True)`` seeded with the same minima.
    """
    a = np.asarray(a, dtype=float)
    ny, nx = a.shape
    minima = imregionalmin(a, conn)
    lab = bwlabel8(minima) if conn == 8 else ndi.label(minima)[0]
    if method == "skimage":
        from skimage.segmentation import watershed as sk_watershed

        return sk_watershed(
            a, markers=lab, connectivity=2 if conn == 8 else 1, watershed_line=True
        ).astype(np.int64)
    if method != "meyer":
        raise ValueError(method)
    nbs = _NB8 if conn == 8 else _NB4
    lab = lab.astype(np.int64)
    # flat python lists (row-major bin index p = i*nx + j) instead of numpy scalar indexing;
    # same visiting order (neighbours in `nbs` order, heap key (value, insertion counter)),
    # so the result is identical to the array-indexed version.
    ii, jj = np.mgrid[0:ny, 0:nx]
    nb_idx = np.full((ny * nx, len(nbs)), -1, dtype=np.int64)
    for q, (di, dj) in enumerate(nbs):
        i2, j2 = ii + di, jj + dj
        ok = (i2 >= 0) & (i2 < ny) & (j2 >= 0) & (j2 < nx)
        nb_idx[:, q] = np.where(ok, i2 * nx + j2, -1).ravel()
    nb = [[x for x in row if x >= 0] for row in nb_idx.tolist()]
    lab_l = lab.ravel().tolist()
    a_l = a.ravel().tolist()
    queued = [False] * (ny * nx)
    heap: list = []
    counter = 0
    push = heapq.heappush
    pop = heapq.heappop

    ri, ci = find_colmajor(lab > 0)
    for p in (ri * nx + ci).tolist():
        for q in nb[p]:
            if lab_l[q] == 0 and not queued[q]:
                queued[q] = True
                push(heap, (a_l[q], counter, q))
                counter += 1
    while heap:
        p = pop(heap)[2]
        first = 0
        single = True
        for q in nb[p]:
            lq = lab_l[q]
            if lq > 0:
                if first == 0:
                    first = lq
                elif lq != first:
                    single = False
                    break
        if first and single:
            lab_l[p] = first
            for q in nb[p]:
                if lab_l[q] == 0 and not queued[q]:
                    queued[q] = True
                    push(heap, (a_l[q], counter, q))
                    counter += 1
        # else: ridge pixel (stays 0), not propagated
    return np.array(lab_l, dtype=np.int64).reshape(ny, nx)


# ---------------------------------------------------------------------------
# cached sparse rotation operators (fast layer)
# ---------------------------------------------------------------------------
_OP_CACHE: dict = {}


def rotation_operator(shape, angle_deg, edge=None, direction=None):
    """Sparse matrix ``R`` (n_out x n_in, CSR) such that
    ``imrotate_bilinear(a, angle, 'crop').ravel() == R @ a.ravel()`` (C order), built from
    exactly the same taps/weights.  Cached per (shape, angle, edge, direction)."""
    from scipy.sparse import coo_matrix

    edge = EDGE_MODE if edge is None else edge
    direction = ROTATION_DIRECTION if direction is None else direction
    shape = (int(shape[0]), int(shape[1]))
    key = (shape, float(angle_deg), edge, direction)
    op = _OP_CACHE.get(key)
    if op is not None:
        return op
    ny, nx = shape
    n = ny * nx
    ang = float(angle_deg)
    if ang % 90 == 0 and True:
        k = int(round(ang / 90)) * direction
        src = np.rot90(np.arange(n).reshape(shape), k)
        if src.shape == shape:
            op = coo_matrix((np.ones(n), (np.arange(n), src.ravel())), shape=(n, n)).tocsr()
            _OP_CACHE[key] = op
            return op
    theta = np.deg2rad(ang) * direction
    yo = (np.arange(ny) - (ny - 1) / 2.0)[:, None]
    xo = (np.arange(nx) - (nx - 1) / 2.0)[None, :]
    c, s = np.cos(theta), np.sin(theta)
    sx = xo * c - yo * s + (nx - 1) / 2.0
    sy = xo * s + yo * c + (ny - 1) / 2.0
    idx, w = _bilinear_taps(shape, sy, sx, edge)
    py, px = idx // (nx + 2), idx % (nx + 2)
    inside = (py >= 1) & (py <= ny) & (px >= 1) & (px <= nx) & (w != 0)
    rows = np.broadcast_to(np.arange(n).reshape(shape), idx.shape)
    cols = (py - 1) * nx + (px - 1)
    op = coo_matrix((w[inside], (rows[inside], cols[inside])), shape=(n, n)).tocsr()
    _OP_CACHE[key] = op
    return op
