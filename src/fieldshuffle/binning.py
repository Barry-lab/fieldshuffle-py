"""Spatial binning (port of ``histnd.m`` and ``bin_data.m``, 'position' branch)."""
from __future__ import annotations

from typing import Sequence

import numpy as np

EPS = np.finfo(float).eps

#: ``window`` = (min_x, max_x, min_y, max_y) in the same units as ``xy`` (header
#: ``window_min_x`` etc.).  Positions are assumed to be in the same coordinate frame
#: as MATLAB's ``posdata.xy`` (i.e. NOT offset by the window - see bin_data.m: the
#: limits are only used for the *extent*).


def histnd(nd_data, nd_ranges, bin_size):
    """Port of ``histnd.m`` for 1-D and 2-D data.

    Parameters
    ----------
    nd_data : (n, ndim) array
    nd_ranges : (1, ndim) or (2, ndim); row 0 = extent (max permitted value); optional
        row 1 = minimum, subtracted from the data before binning.
    bin_size : (ndim,) bin size per dimension.

    Returns
    -------
    counts : array of shape ``ceil(extent/bin_size)``
    bins : (n, ndim) float array, 1-BASED bin number of every point (MATLAB ``nd_bins``,
        NaN rows kept as NaN and *not* counted).

    Quirks reproduced: values exactly 0 get ``eps`` added (so land in bin 1), values
    below 1 are clamped to bin 1, values above ``max_bin`` are clamped to ``max_bin``,
    rows containing a NaN are dropped from the count.
    """
    data = np.asarray(nd_data, dtype=float)
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    ranges = np.atleast_2d(np.asarray(nd_ranges, dtype=float))
    bsz = np.atleast_1d(np.asarray(bin_size, dtype=float))
    n_dim = data.shape[1]
    if n_dim != ranges.shape[1]:
        raise ValueError("nd_data and nd_ranges must have same number of columns")
    if ranges.shape[0] == 2:
        data = data - ranges[1]
    bins = data / bsz
    bins = np.where(bins == 0, bins + EPS, bins)
    bins = np.ceil(bins)
    with np.errstate(invalid="ignore"):
        bins = np.where(bins < 1, 1.0, bins)
        max_bin = np.ceil(ranges[0] / bsz)
        bins = np.where(bins > max_bin, max_bin, bins)
    if n_dim > 2:
        raise NotImplementedError("histnd: only 1-D and 2-D implemented")
    keep = ~np.isnan(bins).any(axis=1)
    shape = tuple(int(m) for m in max_bin)
    if n_dim == 1:
        shape = (shape[0], 1)  # MATLAB accumarray(..., [max_bin 1]) -> column
    counts = np.zeros(shape, dtype=float)
    kb = bins[keep].astype(np.int64) - 1
    sub = tuple(kb[:, d] for d in range(n_dim)) + ((np.zeros(len(kb), dtype=np.int64),) if n_dim == 1 else ())
    np.add.at(counts, sub, 1.0)
    return counts, bins


def _poslim(window):
    min_x, max_x, min_y, max_y = (float(v) for v in window)
    return np.array([[max_y - min_y, max_x - min_x]])


def bin_position(xy, window, bin_size, pos2use=None):
    """``bin_data(..., 'position', ...)`` returning spike/occupancy COUNTS.

    ``xy`` is (T, 2) [x, y]; ``pos2use`` are **1-based** pos-sample indices (repeats
    allowed, each counted).  Returns an array [rows = y bins, cols = x bins].
    Also returns the 1-based (row, col) bin of every used sample (``nd_bins``).
    """
    xy = np.asarray(xy, dtype=float)
    if pos2use is None:
        sel = xy
    else:
        idx = np.asarray(pos2use, dtype=np.int64).ravel() - 1
        sel = xy[idx]
    counts, bins = histnd(sel[:, [1, 0]], _poslim(window), [bin_size, bin_size])
    return counts, bins


def bin_dwell(xy, window, bin_size, sample_rate=50.0, pos2use=None):
    """Dwell time in seconds (``bin_data('dwell_time', 'position', ...)``)."""
    counts, _ = bin_position(xy, window, bin_size, pos2use)
    return counts / sample_rate


def bin_spikes(xy, window, bin_size, spk_pos):
    """Spike counts (``bin_data('spikes', 'position', ...)``); ``spk_pos`` 1-based."""
    counts, _ = bin_position(xy, window, bin_size, spk_pos)
    return counts


def pos_bin_index(xy, window, bin_size):
    """Per-pos-sample (row, col) 1-based bin (NaN for NaN samples).  Helper for a fast
    layer that re-bins shuffled spike positions without re-running histnd."""
    _, bins = bin_position(xy, window, bin_size)
    return bins
