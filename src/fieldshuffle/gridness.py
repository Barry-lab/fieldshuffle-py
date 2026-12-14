"""Gridness measures: ``fs_fastGridness.m``, ``brandonRegEcc.m``,
``regularise_eliptic_grid.m`` and the four-way ``gridness4`` bundle used by
``fs_masterAnalysis.m``.

This is the FAITHFUL (literal, slow) layer; it is the oracle for any fast version.
"""
from __future__ import annotations

import numpy as np

from ._util import matlab_round, nan_max, nan_min
from .imgproc import (
    bwlabel8,
    find_colmajor,
    imregionalmax,
    imregionalmin,
    imrotate_bilinear,
    interp2_linear,
)

ROT_AMOUNTS = (60, 120, 30, 90, 150)
EXP_G_MIN, EXP_G_STEP, EXP_G_MAX = 5, 1, 5


class BrandonComplexScaleError(ValueError):
    """Brandon method-2 axis estimate is complex (MATLAB would hit interp2 with a complex
    query vector, which errors)."""


def _prep(sac):
    sac = np.real(np.asarray(sac)).astype(float, copy=True)
    sac[np.isnan(sac)] = -1.0
    return sac


CONST_RTOL = 1e-10  # a vector whose std is below CONST_RTOL * max|x| is treated as constant


def _corr(a, b):
    """MATLAB ``corr(a, b)`` for two column vectors.  NaN if undefined: fewer than 2 points or
    (numerically) constant input.  DEVIATION: MATLAB only returns NaN for an EXACTLY constant
    vector; for round-off-level variation it returns a meaningless number in [-1, 1].  We
    return NaN when std < 1e-10*max|x| (see DEVIATIONS.md) so that near-constant SACs of
    silent cells give NaN gridness in both backends."""
    if a.size < 2:
        return np.nan
    a0 = a - a.mean()
    b0 = b - b.mean()
    sa = np.sqrt((a0 * a0).mean())
    sb = np.sqrt((b0 * b0).mean())
    if not (sa > CONST_RTOL * np.abs(a).max()) or not (sb > CONST_RTOL * np.abs(b).max()):
        return np.nan
    return float((a0 * b0).sum() / np.sqrt((a0 * a0).sum() * (b0 * b0).sum()))


def _get_g(sac, rot_sacs, mask):
    c = [_corr(sac[mask], r[mask]) for r in rot_sacs]
    return nan_min(c[0], c[1]) - nan_max(c[2], c[3], c[4])


def _dist_from_centre(shape):
    centre = np.ceil(np.array(shape) / 2.0).astype(int)  # 1-based (m, n)
    yy, xx = np.mgrid[1 : shape[0] + 1, 1 : shape[1] + 1]
    d = np.sqrt((xx - centre[1]) ** 2.0 + (yy - centre[0]) ** 2.0)
    return matlab_round(d).astype(int), centre


def _peak_list(sac_in, legacy_peaks, mask_nonpositive):
    """Column-major list of regional-max pixels: (rows0, cols0)."""
    tmp = sac_in
    if mask_nonpositive:
        tmp = sac_in.copy()
        tmp[sac_in <= 0] = -1.0
    pk = imregionalmax(tmp)
    return find_colmajor(pk)


def fast_gridness(sac, legacy_peaks=False):
    """Port of ``fs_fastGridness.m`` (@7c256ae).  Returns ``(stdG, expG, gScl)``.

    ``legacy_peaks=True`` reproduces the behaviour BEFORE that commit: peaks are the
    regional maxima of the raw (NaN->-1) SAC, including non-positive ones; otherwise
    values <= 0 are first clamped to -1 so that only positive peaks can be found.

    Notes on reproduced quirks:
      * peak ids are positions in the COLUMN-MAJOR peak list (1-based);
      * overlapping peak masks: the larger id wins (``max`` over the stack);
      * if the peak value is <= 0 the half-height threshold excludes the peak pixel
        itself, ``bwlabel`` returns 0 at the peak and the whole *background* is painted
        with the id (literal MATLAB behaviour, only reachable with legacy peaks);
      * ``min(find(imregionalmin(c),1), find(c<0,1))`` is EMPTY if either find is empty
        and then the expanding-mask range is empty -> central radius falls back to 5;
      * degenerate cases where MATLAB errors (no peaks, empty field mask) give
        ``(nan, nan, gScl)``; no expanding masks gives ``expG = nan``.
    """
    sac = _prep(sac)
    shape = sac.shape
    hlf_min_sz = int(min(s // 2 for s in shape))
    dst, centre = _dist_from_centre(shape)

    rows, cols = _peak_list(sac, legacy_peaks, mask_nonpositive=not legacy_peaks)
    n_pk = rows.size
    if n_pk == 0:
        return np.nan, np.nan, np.nan
    dx = (cols + 1) - centre[1]
    dy = (rows + 1) - centre[0]
    pdist = np.sqrt((dx * dx + dy * dy).astype(float))
    order = np.argsort(pdist, kind="stable")[: min(7, n_pk)]
    g_scl = float(pdist[order][1:].mean()) if order.size > 1 else np.nan
    ids = order + 1  # 1-based ids = positions in the col-major peak list

    label_mask = np.zeros(shape)
    for k, pid in enumerate(ids):
        r, c = rows[order[k]], cols[order[k]]
        lab = bwlabel8(sac > sac[r, c] * 0.5)
        pk_lab = lab[r, c]
        label_mask = np.maximum(label_mask, np.where(lab == pk_lab, float(pid), 0.0))

    fields = label_mask > 0
    if not fields.any():
        return np.nan, np.nan, g_scl
    max_dist = min(int(dst[fields].max()), hlf_min_sz)
    grd_msk_std = (dst <= max_dist) & ~(label_mask == ids[0])

    # --- expanding gridness setup
    sel = dst > 0
    rr = dst[sel]
    sums = np.bincount(rr, weights=sac[sel])
    cnts = np.bincount(rr)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr_vs_rad = np.where(cnts > 0, sums / np.maximum(cnts, 1), 0.0)[1:]
    corr_vs_rad[np.isnan(corr_vs_rad)] = 0.0
    mins = np.flatnonzero(imregionalmin(corr_vs_rad))
    negs = np.flatnonzero(corr_vs_rad < 0)
    if mins.size and negs.size:
        rad_of_cent = min(mins[0] + 1, negs[0] + 1)
        ext = list(range(rad_of_cent + EXP_G_MIN, hlf_min_sz - EXP_G_MAX + 1, EXP_G_STEP))
    else:
        rad_of_cent = None
        ext = []
    if not ext:
        rad_of_cent = 5
        ext = list(range(rad_of_cent + EXP_G_MIN, hlf_min_sz - EXP_G_MAX + 1, EXP_G_STEP))
    central = dst <= rad_of_cent

    rot_sacs = [imrotate_bilinear(sac, a, "crop") for a in ROT_AMOUNTS]
    std_g = _get_g(sac, rot_sacs, grd_msk_std)
    if ext:
        tmp = [_get_g(sac, rot_sacs, (dst <= r) & ~central) for r in ext]
        exp_g = nan_max(*tmp)
    else:
        exp_g = np.nan
    return std_g, exp_g, g_scl


# ---------------------------------------------------------------------------
# Brandon correction
# ---------------------------------------------------------------------------
def regularise_eliptic_grid(sac, ab_scale, orient, complex_scale="abs"):
    """Port of ``regularise_eliptic_grid.m``.

    ``ab_scale`` = (major, minor) estimates (may be complex), ``orient`` in degrees.
    The default ``imrotate`` bounding box is 'loose'.  The final crop uses
    ``sizeDif = round((size(reg)-size(sac))/2)`` on both ends, so the returned array can
    differ in size from ``sac`` (replicated).
    """
    sac = np.asarray(sac, dtype=float)
    ab = np.asarray(ab_scale)
    if np.iscomplexobj(ab):
        if np.any(ab.imag != 0):
            if complex_scale == "raise":
                raise BrandonComplexScaleError(str(ab))
            ab = np.abs(ab)
        else:
            ab = ab.real
    ab = ab.astype(float)
    # sort(..., 'descend'): NaN first
    if np.isnan(ab).any():
        ab = np.array(sorted(ab, key=lambda v: (not np.isnan(v), -v if not np.isnan(v) else 0)))
    else:
        ab = np.sort(ab)[::-1]
    if ab[0] == ab[1]:
        return sac
    reg = imrotate_bilinear(sac, -orient, "loose")
    ny, nx = reg.shape
    with np.errstate(invalid="ignore", divide="ignore"):
        tmp = ny / 2.0 - (ny / 2.0) * (ab[1] / ab[0])
        y_start = 1 + tmp
        y_end = ny - tmp
    xi = np.linspace(1, nx, nx)
    yi = np.linspace(y_start, y_end, ny)
    reg = interp2_linear(reg, xi, yi)
    reg = imrotate_bilinear(reg, orient, "loose")
    sd = matlab_round((np.array(reg.shape) - np.array(sac.shape)) / 2.0).astype(int)
    if (sd < 0).any():
        raise ValueError("regularise_eliptic_grid: rotated map smaller than input (MATLAB errors)")
    return reg[sd[0] : reg.shape[0] - sd[0], sd[1] : reg.shape[1] - sd[1]]


def brandon_reg_ecc(sac, fix_centre=False, complex_scale="abs"):
    """Port of ``brandonRegEcc.m``: returns ``(rSac1, rSac2)``.

    Quirks kept (``fix_centre=False``):
      * peaks are the regional maxima of the RAW (NaN->-1) SAC (no positivity clamp);
      * ``cart2pol(x, -y)`` is applied to the ABSOLUTE 1-based pixel coordinates, not the
        coordinates relative to the SAC centre (``fix_centre=True`` uses centred ones);
      * ``length(closestPeaksCoord) < 4`` uses MATLAB ``length`` of an n x 2 array =
        max(n, 2);
      * ``sqrt`` of a negative argument is complex; ``m1MajR > 2*m1MinR`` compares the
        REAL parts; method 1 passes ``abs([m1MajR m1MinR])`` on, method 2 passes the raw
        (possibly complex) pair which makes ``interp2`` fail in MATLAB - we use abs
        (``complex_scale='abs'``) or raise (``'raise'``).
    """
    sac = _prep(sac)
    rows, cols = find_colmajor(imregionalmax(sac))
    shape = sac.shape
    centre = np.ceil(np.array(shape) / 2.0).astype(int)
    dx = (cols + 1) - centre[1]
    dy = (rows + 1) - centre[0]
    sqd = dx * dx + dy * dy
    order = np.argsort(sqd, kind="stable")
    sel = order[1 : min(7, order.size)]
    n = sel.size
    if max(n, 2) < 4:
        return sac, sac.copy()
    x = (cols[sel] + 1).astype(float)
    y = (rows[sel] + 1).astype(float)
    if fix_centre:
        x = x - centre[1]
        y = y - centre[0]
    pks_ang = np.arctan2(-y, x)
    pks_r = np.hypot(x, -y)
    close_ang, close_r = pks_ang[0], pks_r[0]
    dist_ang, dist_r = pks_ang[-1], pks_r[-1]
    theta = np.mod(close_ang - dist_ang, 2 * np.pi)
    cos_sq = np.cos(theta) ** 2
    sin_sq = np.sin(theta) ** 2
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        m1_min_r = close_r
        m1_maj_th = np.mod(close_ang + np.pi / 2, 2 * np.pi)
        arg1 = cos_sq / ((sin_sq / close_r**2) - (dist_r ** (-2.0)))
        m1_maj_r = np.sqrt(complex(arg1)) if arg1 < 0 else np.sqrt(arg1)
        m2_maj_r = dist_r
        m2_maj_th = np.mod(dist_ang, 2 * np.pi)
        arg2 = sin_sq / ((close_r ** (-2.0)) - (cos_sq / dist_r**2))
        m2_min_r = np.sqrt(complex(arg2)) if arg2 < 0 else np.sqrt(arg2)

    def gt(a, b):  # MATLAB '>' on possibly complex numbers compares real parts
        return np.real(a) > np.real(b)

    if gt(m1_maj_r, 2 * m1_min_r):
        r1 = sac
    else:
        r1 = regularise_eliptic_grid(
            sac, np.abs([m1_maj_r, m1_min_r]), np.rad2deg(m1_maj_th), complex_scale
        )
    if gt(m2_maj_r, 2 * m2_min_r):
        r2 = sac
    else:
        r2 = regularise_eliptic_grid(
            sac, np.array([m2_maj_r, m2_min_r]), np.rad2deg(m2_maj_th), complex_scale
        )
    return r1, r2


def _is_constant_sac(sac):
    """All-NaN / constant SAC (silent cell): meaningless; DEVIATION (see DEVIATIONS.md): Brandon
    gridness is NaN (literal MATLAB regularises the constant map and scores the interpolation
    artefacts at its zero-filled border)."""
    s = _prep(sac)
    return s.size == 0 or bool(s.max() == s.min())


def brandon_gridness(sac, legacy_peaks=False, **kw):
    """``sf_getBrandonG``: ``(bStd, bExp)`` = best of the two corrected SACs."""
    if _is_constant_sac(sac):
        return np.nan, np.nan
    r1, r2 = brandon_reg_ecc(sac, **kw)
    s1, e1, _ = fast_gridness(r1, legacy_peaks)
    s2, e2, _ = fast_gridness(r2, legacy_peaks)
    return nan_max(s1, s2), nan_max(e1, e2)


def gridness4(sac, legacy_peaks=False, return_scale=False, **kw):
    """``[stdG, brandon_stdG, expG, brandon_expG]`` (MATLAB ``grid`` order)."""
    s, e, g_scl = fast_gridness(sac, legacy_peaks)
    bs, be = brandon_gridness(sac, legacy_peaks, **kw)
    out = np.array([s, bs, e, be])
    return (out, g_scl) if return_scale else out
