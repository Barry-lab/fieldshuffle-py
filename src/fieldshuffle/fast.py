"""FAST (batched) layer.  Every function here has a faithful counterpart elsewhere in the
package and is tested to reproduce it (tolerances in notes/phase2_numbers.md).

* :func:`make_smooth_ratemap_batch`  <-> ``smoothing.make_smooth_ratemap`` (FFT)
* :func:`xpearson_auto_batch`        <-> ``sac.xpearson`` (FFT or direct)
* :func:`fast_gridness_batch`        <-> ``gridness.fast_gridness``
* :func:`brandon_gridness_batch`     <-> ``gridness.brandon_gridness``
* :class:`ShufflePlan`               <-> ``shuffle.shuf_fields_reference`` (bit-identical)
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import ndimage as ndi
from scipy.fft import irfft2, next_fast_len, rfft2

from ._util import matlab_round
from .gridness import ROT_AMOUNTS, EXP_G_MAX, EXP_G_MIN, EXP_G_STEP, brandon_reg_ecc
from .imgproc import find_colmajor, imregionalmax, imregionalmin, rotation_operator
from .smoothing import fspecial_gaussian

_S8 = np.ones((3, 3), dtype=int)


# ---------------------------------------------------------------------------
# smoothing
# ---------------------------------------------------------------------------
@lru_cache(maxsize=16)
def _kernel_fft(map_shape, kern_type, kern_size):
    ny, nx = map_shape
    if kern_type == "gaus":
        kern = fspecial_gaussian(map_shape, kern_size)
    elif kern_type == "boxcar":
        kern = np.ones((int(kern_size), int(kern_size)))
    else:
        raise ValueError(kern_type)
    ky, kx = kern.shape
    P = (next_fast_len(ny + ky - 1), next_fast_len(nx + kx - 1))
    return rfft2(kern, s=P), P, ((ky + 1) // 2, (kx + 1) // 2)


def _filter_same_conv_batch(stack, map_shape, kern_type, kern_size):
    """``imfilter(.., 'same', 'conv')`` of every map in ``stack`` (..., ny, nx) by FFT."""
    ny, nx = map_shape
    kf, P, (cy, cx) = _kernel_fft(map_shape, kern_type, float(kern_size))
    full = irfft2(rfft2(stack, s=P, axes=(-2, -1)) * kf, s=P, axes=(-2, -1))
    return full[..., cy - 1 : cy - 1 + ny, cx - 1 : cx - 1 + nx]


SPK_CLEAN = 1e-13  # smoothed spike maps are cleaned below SPK_CLEAN*max (FFT round-off)


def make_smooth_ratemap_batch(bin_pos, bin_spk, kern_size, kern_type="gaus"):
    """Batched ``make_smooth_ratemap`` (smth_type 'norm').

    ``bin_pos``: (ny, nx) shared by all maps, or (N, ny, nx).  ``bin_spk``: (ny, nx) or
    (N, ny, nx).  Returns rm of shape (N, ny, nx) (NaN where bin_pos == 0).  Smoothing is
    by FFT with a cached kernel transform.  Because dwell and spike maps are non-negative,
    FFT round-off (~1e-16*max) is removed: negative values are clipped to 0 and smoothed
    spike values below ``1e-13*max`` are set to 0 so that empty regions are exactly zero
    as in the direct convolution.  Agreement with the faithful function: see tests."""
    bin_pos = np.asarray(bin_pos, dtype=float)
    bin_spk = np.asarray(bin_spk, dtype=float)
    shape = bin_spk.shape[-2:]
    shared_pos = bin_pos.ndim == 2
    n = 1 if bin_spk.ndim == 2 else bin_spk.shape[0]
    if not shared_pos:
        n = max(n, bin_pos.shape[0])
    vis = bin_pos != 0
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = _filter_same_conv_batch(vis.astype(float), shape, kern_type, kern_size)
        smth_pos = _filter_same_conv_batch(bin_pos, shape, kern_type, kern_size) / denom
        smth_spk = _filter_same_conv_batch(bin_spk, shape, kern_type, kern_size) / denom
        smth_spk = np.maximum(np.where(vis, smth_spk, 0.0), 0.0)  # unvisited: denom ~ 0 (garbage), ignored
        mx = smth_spk.max(axis=(-2, -1), keepdims=True)
        has = (np.abs(bin_spk).max(axis=(-2, -1), keepdims=True) > 0)  # all-zero input -> exactly 0
        smth_spk = np.where((smth_spk < SPK_CLEAN * mx) | ~has, 0.0, smth_spk)
        rm = smth_spk / smth_pos
    rm = np.broadcast_to(rm, (n,) + shape).copy() if rm.ndim == 2 else rm
    visb = np.broadcast_to(vis, rm.shape)
    rm[~visb] = np.nan
    return rm


# ---------------------------------------------------------------------------
# autocorrelation
# ---------------------------------------------------------------------------
def _pearson_from_terms(s1xs2, sum1, sum2, sum1sq, sum2sq, nbins, return_vmin=False):
    """xPearson algebra on stacks (N, ...); complex branch per map (MATLAB array-wise)."""
    nbins_sq = nbins**2
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        v1 = sum1sq / nbins - sum1**2 / nbins_sq
        v2 = sum2sq / nbins - sum2**2 / nbins_sq
        covar = s1xs2 / nbins - (sum1 * sum2) / nbins_sq
        coef = covar / (np.sqrt(np.maximum(v1, 0.0)) * np.sqrt(np.maximum(v2, 0.0)))
        # NaN variances propagate; maps with a negative variance use the complex path
        coef = np.where(np.isnan(v1) | np.isnan(v2) | (nbins < 2), np.nan, coef)  # n<2: exactly 0/0 in MATLAB
        neg = ((v1 < 0) | (v2 < 0)).reshape(v1.shape[0], -1).any(axis=1)
        for i in np.flatnonzero(neg):
            std = np.sqrt(v1[i].astype(complex)) * np.sqrt(v2[i].astype(complex))
            coef[i] = (covar[i].astype(complex) / std).real
        coef = np.where(nbins < 2, np.nan, coef)
    if return_vmin:
        return coef, np.fmin(v1, v2)
    return coef


FFT_DELTA = 1e-9  # target bound on FFT-induced error of the Pearson coefficient
FFT_EPS = 5e-16  # assumed relative FFT round-off (x log factor)


def imfilter_same_conv_cropped(a, h):
    """Same as ``smoothing.imfilter_same_conv`` but the kernel is cropped to the bounding box
    of its non-zero taps (exact zeros add exactly 0; ~5x faster for the full-map-size
    gaussian).  Equal to the faithful result up to summation-order round-off (~1e-16)."""
    from scipy.signal import convolve2d

    cy, cx = (h.shape[0] + 1) // 2, (h.shape[1] + 1) // 2
    nz = np.argwhere(h != 0)
    (r0, c0), (r1, c1) = nz.min(axis=0), nz.max(axis=0)
    sy, sx = cy - 1 - r0, cx - 1 - c0
    full = convolve2d(a, h[r0 : r1 + 1, c0 : c1 + 1], mode="full")
    return full[sy : sy + a.shape[0], sx : sx + a.shape[1]]


def make_smooth_ratemap_direct(bin_pos, bin_spk, sigma, exact=False):
    """Direct-convolution rate map; ``exact=True`` is literally the faithful function,
    otherwise a cropped-kernel version (same value up to ~1e-16)."""
    from .smoothing import make_smooth_ratemap

    if exact:
        return make_smooth_ratemap(bin_pos, bin_spk, sigma, "gaus")[0]
    bin_pos = np.asarray(bin_pos, dtype=float)
    kern = fspecial_gaussian(bin_pos.shape, sigma)
    vis = bin_pos != 0
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = imfilter_same_conv_cropped(vis.astype(float), kern)
        smth_pos = imfilter_same_conv_cropped(bin_pos, kern) / denom
        smth_spk = imfilter_same_conv_cropped(np.asarray(bin_spk, dtype=float), kern) / denom
        rm = smth_spk / smth_pos
    rm[~vis] = np.nan
    return rm


def _auto_direct(m):
    """Direct (non-FFT) autocorrelogram of one map: same arithmetic as ``xpearson`` but
    3 direct convolutions instead of 6 (sum2 = rot180(sum1), counts by rounded FFT) and the
    convolutions use only the bounding box of the non-zero values of the map (exact zeros
    add exactly 0) - large speed-up for sparse (mostly zero) rate maps."""
    from scipy.signal import convolve2d, fftconvolve

    ny, nx = m.shape
    ones = (~np.isnan(m)).astype(float)
    s = np.where(np.isnan(m), 0.0, m)
    nb = np.round(fftconvolve(ones, ones[::-1, ::-1]))
    nz = np.argwhere(s != 0)
    full_shape = (2 * ny - 1, 2 * nx - 1)

    def corr(a, b):  # == conv2(a, rot180(b), 'full') with b supported on its bounding box
        if nz.size == 0:
            return np.zeros(full_shape)
        (r0, c0), (r1, c1) = nz.min(axis=0), nz.max(axis=0)
        k = b[::-1, ::-1][ny - 1 - r1 : ny - r0, nx - 1 - c1 : nx - c0]
        part = convolve2d(a, k, mode="full")
        out = np.zeros(full_shape)
        out[ny - 1 - r1 : ny - 1 - r1 + part.shape[0], nx - 1 - c1 : nx - 1 - c1 + part.shape[1]] = part
        return out

    s2 = s * s
    sum1 = corr(ones, s)
    sum1sq = corr(ones, s2)
    s1xs2 = corr(s, s)
    return _pearson_from_terms(
        s1xs2[None], sum1[None], sum1[::-1, ::-1][None], sum1sq[None], sum1sq[::-1, ::-1][None], nb[None]
    )[0]


FFT_DELTA = 1e-9  # target bound on FFT-induced error of the Pearson coefficient
FFT_EPS = 5e-16  # assumed relative FFT round-off (x log factor)


def imfilter_same_conv_cropped(a, h):
    """Same as ``smoothing.imfilter_same_conv`` but the kernel is cropped to the bounding box
    of its non-zero taps (exact zeros add exactly 0; ~5x faster for the full-map-size
    gaussian).  Equal to the faithful result up to summation-order round-off (~1e-16)."""
    from scipy.signal import convolve2d

    cy, cx = (h.shape[0] + 1) // 2, (h.shape[1] + 1) // 2
    nz = np.argwhere(h != 0)
    (r0, c0), (r1, c1) = nz.min(axis=0), nz.max(axis=0)
    sy, sx = cy - 1 - r0, cx - 1 - c0
    full = convolve2d(a, h[r0 : r1 + 1, c0 : c1 + 1], mode="full")
    return full[sy : sy + a.shape[0], sx : sx + a.shape[1]]


def make_smooth_ratemap_direct(bin_pos, bin_spk, sigma, exact=False):
    """Direct-convolution rate map; ``exact=True`` is literally the faithful function,
    otherwise a cropped-kernel version (same value up to ~1e-16)."""
    from .smoothing import make_smooth_ratemap

    if exact:
        return make_smooth_ratemap(bin_pos, bin_spk, sigma, "gaus")[0]
    bin_pos = np.asarray(bin_pos, dtype=float)
    kern = fspecial_gaussian(bin_pos.shape, sigma)
    vis = bin_pos != 0
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = imfilter_same_conv_cropped(vis.astype(float), kern)
        smth_pos = imfilter_same_conv_cropped(bin_pos, kern) / denom
        smth_spk = imfilter_same_conv_cropped(np.asarray(bin_spk, dtype=float), kern) / denom
        rm = smth_spk / smth_pos
    rm[~vis] = np.nan
    return rm


def _auto_direct(m):
    """Direct (non-FFT) autocorrelogram of one map: same arithmetic as ``xpearson`` but
    4 instead of 6 convolutions (sum2 = rot180(sum1); counts by rounded FFT)."""
    from scipy.signal import convolve2d, fftconvolve

    ones = (~np.isnan(m)).astype(float)
    s = np.where(np.isnan(m), 0.0, m)
    corr = lambda a, b: convolve2d(a, b[::-1, ::-1], mode="full")  # noqa: E731
    nb = np.round(fftconvolve(ones, ones[::-1, ::-1]))
    sum1 = corr(ones, s)
    sum1sq = corr(ones, s * s)
    return _pearson_from_terms(
        corr(s, s)[None], sum1[None], sum1[::-1, ::-1][None], sum1sq[None], sum1sq[::-1, ::-1][None], nb[None]
    )[0]


def xpearson_auto_batch(maps, method="fft", chunk=64, robust=True, tau=None, return_flags=False, rm_direct=None, exact=False):
    """Batched spatial autocorrelogram (``xPearson(rm)``) of maps (N, ny, nx).

    method='fft': rfft2 based, bin counts rounded to integers; 'direct': loop over the
    faithful :func:`fieldshuffle.sac.xpearson`.

    FFT round-off (~1e-16 * max(map^2)) makes the Pearson coefficient meaningless at lags
    whose overlap region has (near) zero variance (error of the coefficient ~ eps*sum(map^2)/(n*variance)) (e.g. all-zero rate regions: direct
    arithmetic gives an exact 0/0 = NaN, FFT gives noise).  With ``robust=True`` any map
    that has, inside the gridness radius (``dst <= floor(min(size)/2)``), a lag with >= 2
    overlapping bins and and variance < ``(5e-16/tau) * sum(map^2)/n`` (``tau``=1e-9: bound on the coefficient error) is recomputed with
    the direct method; the returned flags say which maps were.  If ``rm_direct(i)`` is given
    it must return the rate map ``i`` computed with the faithful direct smoothing; flagged
    maps are then replaced IN PLACE (``exact=True``: literal faithful ``xpearson`` for them too) in ``maps`` by it before the direct autocorrelogram (the
    FFT smoothing round-off is amplified in exactly the same ill-conditioned lags)."""
    maps = np.asarray(maps, dtype=float)
    if maps.ndim == 2:
        maps = maps[None]
    N, ny, nx = maps.shape
    flags = np.zeros(N, dtype=bool)
    if method == "direct":
        from .sac import xpearson

        out = np.stack([xpearson(m) for m in maps])
        return (out, flags) if return_flags else out
    fy, fx = 2 * ny - 1, 2 * nx - 1
    P = (next_fast_len(fy), next_fast_len(fx))
    out = np.empty((N, fy, fx))
    inside = _shape_consts((fy, fx))["dst"] <= min(fy // 2, fx // 2)
    delta = FFT_DELTA if tau is None else tau
    for c0 in range(0, N, chunk):
        m = maps[c0 : c0 + chunk]
        ones = (~np.isnan(m)).astype(float)
        s = np.where(np.isnan(m), 0.0, m)
        s2 = s * s
        F = lambda x: rfft2(x, s=P, axes=(-2, -1))  # noqa: E731
        R = lambda x: rfft2(x[:, ::-1, ::-1], s=P, axes=(-2, -1))  # noqa: E731
        Fs, Fs2, F1 = F(s), F(s2), F(ones)
        Rs, Rs2, R1 = R(s), R(s2), R(ones)
        inv = lambda x: irfft2(x, s=P, axes=(-2, -1))[:, :fy, :fx]  # noqa: E731
        nb = np.round(inv(F1 * R1))
        coef, vmin = _pearson_from_terms(
            inv(Fs * Rs), inv(F1 * Rs), inv(Fs * R1), inv(F1 * Rs2), inv(Fs2 * R1), nb, return_vmin=True
        )
        out[c0 : c0 + chunk] = coef
        if robust:
            tot = (s2.reshape(len(m), -1).sum(axis=1))[:, None, None]
            relevant = inside[None] & (nb >= 2)
            with np.errstate(divide="ignore", invalid="ignore"):
                thr = (FFT_EPS / delta) * tot / nb  # variance below which coef error may exceed delta
            bad = relevant & ~(vmin >= thr)
            flags[c0 : c0 + chunk] = bad.reshape(len(m), -1).any(axis=1)
    if robust and flags.any():
        for i in np.flatnonzero(flags):
            if rm_direct is not None:
                maps[i] = rm_direct(i)
            if exact:
                from .sac import xpearson

                out[i] = xpearson(maps[i])
            else:
                out[i] = _auto_direct(maps[i])
    return (out, flags) if return_flags else out


# ---------------------------------------------------------------------------
# gridness
# ---------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _shape_consts(shape):
    ny, nx = shape
    centre = np.ceil(np.array(shape) / 2.0).astype(int)
    yy, xx = np.mgrid[1 : ny + 1, 1 : nx + 1]
    dst = matlab_round(np.sqrt((xx - centre[1]) ** 2.0 + (yy - centre[0]) ** 2.0)).astype(int)
    n_ring = int(dst.max()) + 1
    cnt = np.bincount(dst.ravel(), minlength=n_ring).astype(float)
    return dict(dst=dst, dst_f=dst.ravel(), centre=centre, hlf=int(min(s // 2 for s in shape)),
                n_ring=n_ring, cnt_cum=np.cumsum(cnt))


def _nanmin2(a, b):
    return np.fmin(a, b)


def _nanmax3(a, b, c):
    return np.fmax(np.fmax(a, b), c)


def _corr_stats(n, sa, sb, sab, saa, sbb):
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = sab - sa * sb / n
        va = saa - sa * sa / n
        vb = sbb - sb * sb / n
        den = np.sqrt(va * vb)
        c = cov / den
    bad = ~(den > 0) | (n < 2)
    return np.where(bad, np.nan, c)


def _nan_reduce_max(x, axis):
    """MATLAB max: NaN only if all NaN."""
    allnan = np.isnan(x).all(axis=axis)
    with np.errstate(all="ignore"):
        r = np.nanmax(np.where(np.isnan(x), -np.inf, x), axis=axis)
    return np.where(allnan, np.nan, r)


def fast_gridness_batch(sacs, legacy_peaks=False):
    """Batched ``fast_gridness`` for sacs (N, ny, nx).  Returns ``(stdG, expG, gScl)``
    arrays of length N, equal to the faithful function (<= 1e-10; see tests).

    Peak finding uses the stack version of ``imregionalmax``; rotated SACs come from cached
    sparse bilinear operators; the expanding-mask correlations use per-ring sufficient
    statistics + cumulative sums (``(dst <= r) & ~(dst <= radOfCent)`` = difference of two
    cumulative ring sums), the standard mask is evaluated directly."""
    sacs = np.real(np.asarray(sacs)).astype(float)
    if sacs.ndim == 2:
        sacs = sacs[None]
    N, ny, nx = sacs.shape
    sacs = np.where(np.isnan(sacs), -1.0, sacs)
    K = _shape_consts((ny, nx))
    dst, dst_f, centre, hlf, n_ring = K["dst"], K["dst_f"], K["centre"], K["hlf"], K["n_ring"]
    tmp = sacs if legacy_peaks else np.where(sacs <= 0, -1.0, sacs)
    pk = imregionalmax(tmp)
    # rotations of all maps at once
    flat = sacs.reshape(N, -1)
    rots = [(rotation_operator((ny, nx), a) @ flat.T).T for a in ROT_AMOUNTS]  # each (N, n)

    std_g = np.full(N, np.nan)
    exp_g = np.full(N, np.nan)
    g_scl = np.full(N, np.nan)
    # per-map scalar stage -------------------------------------------------
    rad_list, ext_list, valid = [], [], np.zeros(N, dtype=bool)
    for i in range(N):
        sac = sacs[i]
        rows, cols = find_colmajor(pk[i])
        n_pk = rows.size
        rad_list.append(None)
        ext_list.append([])
        if n_pk == 0:
            continue
        dx = (cols + 1) - centre[1]
        dy = (rows + 1) - centre[0]
        pdist = np.sqrt((dx * dx + dy * dy).astype(float))
        order = np.argsort(pdist, kind="stable")[: min(7, n_pk)]
        g_scl[i] = float(pdist[order][1:].mean()) if order.size > 1 else np.nan
        label_mask = np.zeros((ny, nx))
        for k, o in enumerate(order):
            r, c = rows[o], cols[o]
            lab, _ = ndi.label(sac > sac[r, c] * 0.5, structure=_S8)
            label_mask = np.maximum(label_mask, np.where(lab == lab[r, c], float(o + 1), 0.0))
        fields = label_mask > 0
        if not fields.any():
            continue
        valid[i] = True
        max_dist = min(int(dst[fields].max()), hlf)
        msk = (dst <= max_dist) & ~(label_mask == order[0] + 1)
        cs = []
        for k in range(5):
            b = rots[k][i].reshape(ny, nx)
            a_ = sac[msk]
            b_ = b[msk]
            cs.append(_corr_vec(a_, b_))
        std_g[i] = np.fmin(cs[0], cs[1]) - np.fmax(np.fmax(cs[2], cs[3]), cs[4])
        # radius of the central field
        sel = dst_f > 0
        sums = np.bincount(dst_f[sel], weights=sac.ravel()[sel], minlength=n_ring)
        cnts = np.bincount(dst_f[sel], minlength=n_ring)
        with np.errstate(invalid="ignore", divide="ignore"):
            cvr = np.where(cnts > 0, sums / np.maximum(cnts, 1), 0.0)[1:]
        cvr[np.isnan(cvr)] = 0.0
        mins = np.flatnonzero(imregionalmin(cvr))
        negs = np.flatnonzero(cvr < 0)
        ext = []
        rad = None
        if mins.size and negs.size:
            rad = min(mins[0] + 1, negs[0] + 1)
            ext = list(range(rad + EXP_G_MIN, hlf - EXP_G_MAX + 1, EXP_G_STEP))
        if not ext:
            rad = 5
            ext = list(range(rad + EXP_G_MIN, hlf - EXP_G_MAX + 1, EXP_G_STEP))
        rad_list[i], ext_list[i] = rad, ext
    # expanding gridness via ring statistics (all valid maps at once) ----------
    idx = np.flatnonzero(valid & np.array([len(e) > 0 for e in ext_list]))
    if idx.size:
        M = idx.size
        off = (np.arange(M) * n_ring)[:, None] + dst_f[None, :]
        a = sacs[idx].reshape(M, -1)
        a = a - a.mean(axis=1, keepdims=True)

        def ring(x):
            return np.cumsum(np.bincount(off.ravel(), weights=x.ravel(), minlength=M * n_ring).reshape(M, n_ring), axis=1)

        sa, saa = ring(a), ring(a * a)
        n_cum = K["cnt_cum"][None, :]
        cors = []
        for k in range(5):
            b = rots[k][idx]
            b = b - b.mean(axis=1, keepdims=True)
            sb, sbb, sab = ring(b), ring(b * b), ring(a * b)
            cors.append((sb, sbb, sab))
        for m_i, i in enumerate(idx):
            ext = np.array(ext_list[i])
            rad = rad_list[i]
            ck = []
            for k in range(5):
                sb, sbb, sab = cors[k]
                d = lambda arr: arr[m_i, ext] - arr[m_i, rad]  # noqa: E731
                n = n_cum[0, ext] - n_cum[0, rad]
                ck.append(_corr_stats(n, d(sa), d(sb), d(sab), d(saa), d(sbb)))
            g = np.fmin(ck[0], ck[1]) - np.fmax(np.fmax(ck[2], ck[3]), ck[4])
            # fmin/fmax ignore NaN; MATLAB: NaN only if all inputs NaN (same semantics)
            exp_g[i] = _nan_reduce_max(g, 0)
    std_g[~valid] = np.nan
    return std_g, exp_g, g_scl


def _corr_vec(a, b):
    if a.size < 2:
        return np.nan
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    if den == 0:
        return np.nan
    return float((a * b).sum() / den)


def brandon_gridness_batch(sacs, legacy_peaks=False, **kw):
    """Batched ``brandon_gridness``: ``(bStd, bExp)`` arrays.  The regularisation is the
    faithful algorithm (vectorised numpy imrotate/interp2 per map); the two corrected SACs
    of every map are scored with :func:`fast_gridness_batch` (grouped by shape)."""
    sacs = np.asarray(sacs, dtype=float)
    if sacs.ndim == 2:
        sacs = sacs[None]
    N = sacs.shape[0]
    cand = []  # (map index, array)
    for i in range(N):
        r1, r2 = brandon_reg_ecc(sacs[i], **kw)
        cand.append((i, 0, r1))
        cand.append((i, 1, r2))
    res = np.full((N, 2, 2), np.nan)  # map, method, (std, exp)
    groups: dict = {}
    for i, m, r in cand:
        groups.setdefault(r.shape, []).append((i, m, r))
    for shape, items in groups.items():
        stack = np.stack([r for _, _, r in items])
        s, e, _ = fast_gridness_batch(stack, legacy_peaks)
        for (i, m, _), sv, ev in zip(items, s, e):
            res[i, m] = (sv, ev)
    with np.errstate(all="ignore"):
        b_std = np.fmax(res[:, 0, 0], res[:, 1, 0])
        b_exp = np.fmax(res[:, 0, 1], res[:, 1, 1])
    return b_std, b_exp


def gridness4_batch(sacs, legacy_peaks=False, types=("std", "brandon", "exp", "brandon_exp")):
    """(N, 4) array ``[std, brandon_std, exp, brandon_exp]``; slots not in ``types`` are NaN."""
    sacs = np.asarray(sacs, dtype=float)
    out = np.full((sacs.shape[0], 4), np.nan)
    types = set(types)
    scl = np.full(sacs.shape[0], np.nan)
    if types & {"std", "exp"}:
        s, e, scl = fast_gridness_batch(sacs, legacy_peaks)
        if "std" in types:
            out[:, 0] = s
        if "exp" in types:
            out[:, 2] = e
    if types & {"brandon", "brandon_exp"}:
        bs, be = brandon_gridness_batch(sacs, legacy_peaks)
        if "brandon" in types:
            out[:, 1] = bs
        if "brandon_exp" in types:
            out[:, 3] = be
    return out, scl
