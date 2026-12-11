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
    """``imfilter(a, h, 'same', 'conv')``: zero padding, output size of ``a``.

    Output(i) = sum_j a(j) h(i-j+c-1) with kernel centre ``c = floor((size(h)+1)/2)``
    (1-based, of the *unflipped* kernel) - implemented as a full convolution sliced
    ``[c-1 : c-1+M]``.  For even kernels this shifts the result by half a bin.
    NOTE: whether MATLAB applies the centre rule to the flipped or the unflipped
    kernel for even sizes is unverified (see DEVIATIONS.md); odd sizes are exact.
    """
    a = np.asarray(a, dtype=float)
    h = np.asarray(h, dtype=float)
    full = convolve2d(a, h, mode="full")
    cy = (h.shape[0] + 1) // 2
    cx = (h.shape[1] + 1) // 2
    return full[cy - 1 : cy - 1 + a.shape[0], cx - 1 : cx - 1 + a.shape[1]]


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
    if kern_type == "boxcar":
        kern = np.ones((int(kern_size), int(kern_size)))
    elif kern_type == "gaus":
        kern = fspecial_gaussian(bin_pos_f.shape, kern_size)
    else:
        raise ValueError(f"unknown kern_type {kern_type!r}")
    vis = bin_pos_f != 0
    if rate:
        bin_spk_f[~vis] = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = imfilter_same_conv(vis.astype(float), kern)
        smth_pos = imfilter_same_conv(bin_pos_f, kern) / denom
        smth_spk = imfilter_same_conv(bin_spk_f, kern) / denom
        rm = smth_spk if rate else smth_spk / smth_pos
    smth_spk = smth_spk.copy()
    rm = rm.copy()
    smth_pos = smth_pos.copy()
    smth_spk[~vis] = np.nan
    rm[~vis] = np.nan
    smth_pos[~vis] = np.nan
    return rm, smth_pos, smth_spk
