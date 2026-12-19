"""Smoothing: ``fspecial('gaussian')``, ``imfilter(...,'same','conv')`` and
``make_smooth_ratemap.m``."""
from __future__ import annotations

import numpy as np
from scipy.signal import convolve2d

EPS = np.finfo(float).eps


def fspecial_gaussian(shape, sigma):
    """MATLAB ``fspecial('gaussian', shape, sigma)``.

    ``siz=(shape-1)/2; [x,y]=meshgrid(-siz(2):siz(2), -siz(1):siz(1))``; kernel values
    below ``eps*max`` are zeroed and the kernel is normalised to sum 1.  For EVEN sizes
    the coordinates are half integers (kernel centred between two bins).
    """
    shape = tuple(int(s) for s in np.atleast_1d(shape))
    if len(shape) == 1:
        shape = (shape[0], shape[0])
    sy, sx = [(s - 1) / 2.0 for s in shape]
    x = np.linspace(-sx, sx, shape[1])
    y = np.linspace(-sy, sy, shape[0])
    xx, yy = np.meshgrid(x, y)
    h = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    h[h < EPS * h.max()] = 0.0
    s = h.sum()
    if s != 0:
        h = h / s
    return h


def imfilter_same_conv(a, h):
    """``imfilter(a, h, 'same', 'conv')`` == ``conv2(a, h, 'same')``: zero padding, size of ``a``.

    MATLAB rotates ``h`` by 180 degrees and correlates with the kernel centre
    ``floor((m+1)/2)`` (1-based) of the ROTATED kernel; this equals the central part of the
    full convolution starting at 0-based index ``floor(m/2)`` (``m`` = kernel size per
    dimension), e.g. m=2: ``out[i] = full[i+1]``.  Odd sizes: ``(m-1)/2`` as always.
    (Resolved by derivation, see DEVIATIONS.md; an earlier version used the unflipped kernel's
    centre and was off by one bin for even kernels.)
    """
    a = np.asarray(a, dtype=float)
    h = np.asarray(h, dtype=float)
    full = convolve2d(a, h, mode="full")
    sy, sx = h.shape[0] // 2, h.shape[1] // 2
    return full[sy : sy + a.shape[0], sx : sx + a.shape[1]]


_OCC_CACHE = {}  # single entry: (key) -> (kern, vis, denom, smth_pos); see make_smooth_ratemap


def _occupancy_part(bin_pos_f, kern_type, kern_size):
    """Everything in :func:`make_smooth_ratemap` that depends on the occupancy map only
    (kernel, visited mask, smoothed visited mask, smoothed dwell / denominator).  Cached for
    the last occupancy map used: many cells are smoothed over the same occupancy, and these
    two of the three 2-D convolutions are identical for all of them (same arrays, so the
    results are bit-identical to recomputing)."""
    key = (bin_pos_f.shape, kern_type, float(kern_size), bin_pos_f.tobytes())
    hit = _OCC_CACHE.get("last")
    if hit is not None and hit[0] == key:
        return hit[1]
    if kern_type == "boxcar":
        kern = np.ones((int(kern_size), int(kern_size)))
    elif kern_type == "gaus":
        kern = fspecial_gaussian(bin_pos_f.shape, kern_size)
    else:
        raise ValueError(f"unknown kern_type {kern_type!r}")
    vis = bin_pos_f != 0
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = imfilter_same_conv(vis.astype(float), kern)
        smth_pos = imfilter_same_conv(bin_pos_f, kern) / denom
    val = (kern, vis, denom, smth_pos)
    for v in val:
        v.flags.writeable = False
    _OCC_CACHE["last"] = (key, val)
    return val


def make_smooth_ratemap(bin_pos, bin_spk, kern_size, kern_type="boxcar", smth_type="norm"):
    """Port of ``make_smooth_ratemap.m`` (2-D, numeric dwell/spike maps).

    Returns ``(rm, smth_pos, smth_spk)``; all NaN where ``bin_pos == 0``.
    ``kern_type='boxcar'`` -> ``ones(kern_size)`` (kern_size x kern_size);
    ``'gaus'`` -> ``fspecial('gaussian', size(bin_pos), kern_size)`` (FULL-MAP-SIZE
    kernel).  ``smth_type='circ'`` is not implemented.  A boolean ``bin_pos`` (rate mode)
    is supported as in MATLAB.
    """
    if smth_type != "norm":
        raise NotImplementedError("only smth_type='norm' is implemented")
    bin_pos_arr = np.asarray(bin_pos)
    rate = bin_pos_arr.dtype == bool
    bin_pos_f = bin_pos_arr.astype(float)
    bin_spk_f = np.array(bin_spk, dtype=float)
    kern, vis, denom, smth_pos = _occupancy_part(bin_pos_f, kern_type, kern_size)
    if rate:
        bin_spk_f[~vis] = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        smth_spk = imfilter_same_conv(bin_spk_f, kern) / denom
        rm = smth_spk if rate else smth_spk / smth_pos
    smth_spk = smth_spk.copy()
    rm = rm.copy()
    smth_pos = smth_pos.copy()
    smth_spk[~vis] = np.nan
    rm[~vis] = np.nan
    smth_pos[~vis] = np.nan
    return rm, smth_pos, smth_spk
