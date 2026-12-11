"""Port of ``fs_masterAnalysis.m`` (faithful, single process) and ``identify_grid_cell.m``."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ._util import prctile, to_f
from .binning import bin_dwell, bin_spikes
from .fields import segment_fields
from .gridness import gridness4
from .sac import xpearson
from .shuffle import apply_shuffle, draw_shuffle, shuf_fields
from .smoothing import make_smooth_ratemap

SMTH_KERN_SZ = 1.5  # gaussian sigma (bins) used for the gridness ratemaps
MIN_TMP_ROT_S = 30  # minimum temporal rotation (s)
POS_RATE_ROTATION = 50  # fs_masterAnalysis hard-codes 50 Hz for the rotation range


class AnalysisResult(NamedTuple):
    grid: np.ndarray  # (4,)   [std, brandon_std, exp, brandon_exp]
    p_val: np.ndarray  # (4, 2) 95th percentile of [time, field] shuffles (not a p value)
    grid_frm_shuff: np.ndarray  # (4, 2, n_shuf), axis 1 = [time, field]
    grid_scl: float
    all_rm: tuple | None  # (rm, [time-shuffle rms], [field-shuffle rms]) if keep_rm


def time_shuffle_spk_pos(spk_pos, n_pos, rot_amnt, n_shuf, fix_rot_zero_bug=False):
    """Rotate spike pos-sample indices by ``rot_amnt`` samples (1-based indices).

    MATLAB: ``rotSpkPos = mod(spkPos + rotAmnt, T); rotSpkPos(rotSpkPos==0) = nLpForShuf;``
    -> BUG: a spike landing on mod==0 (the last sample) is moved to pos sample
    ``nLpForShuf`` (e.g. 100) instead of ``T``.  Kept unless ``fix_rot_zero_bug``.
    """
    rot = np.mod(np.asarray(spk_pos, dtype=np.int64) + int(rot_amnt), n_pos)
    rot[rot == 0] = n_pos if fix_rot_zero_bug else n_shuf
    return rot


def master_analysis(
    xy,
    spk_pos,
    bin_size,
    n_shuf,
    window,
    sample_rate=50.0,
    rng=None,
    keep_rm=False,
    legacy_peaks=False,
    fix_rot_zero_bug=False,
    fix_reflection=False,
    xpearson_method="direct",
    backend="faithful",
    n_jobs=1,
):
    """Faithful port of ``fs_masterAnalysis(pos, spkPos, binSize, nLpForShuf)``.

    Parameters
    ----------
    xy : (T, 2) positions [x, y] (pixels or cm), in MATLAB ``pos.xy`` convention.
    spk_pos : **1-based** pos-sample index of every spike (repeats allowed).
    bin_size : bin size in the units of ``xy`` (e.g. ``ppm/100*2`` pixels).
    n_shuf : number of shuffles of each kind.
    window : (min_x, max_x, min_y, max_y) (header ``window_*``).
    rng : ``numpy.random.Generator`` (or seed).  RNG differs from MATLAB (deviation).
    legacy_peaks : pass to :func:`fast_gridness` (pre-7c256ae peak definition).
    fix_rot_zero_bug : replace the ``rotSpkPos==0 -> nLpForShuf`` MATLAB bug by ``T``.
    fix_reflection : see :func:`shuf_fields_reference`.
    backend : only ``'faithful'`` exists in phase 1 (``'fast'`` reserved).
    n_jobs : only 1 in phase 1.

    Returns an :class:`AnalysisResult` (grid, p_val, grid_frm_shuff, grid_scl, all_rm).
    """
    if backend != "faithful" or n_jobs != 1:
        raise NotImplementedError("phase 1 provides only backend='faithful', n_jobs=1")
    rng = np.random.default_rng(rng)
    xy = np.asarray(xy, dtype=float)
    spk_pos = np.asarray(spk_pos, dtype=np.int64)
    n_pos = xy.shape[0]

    grid = np.zeros(4)
    grid_frm_shuff = np.zeros((4, 2, n_shuf))
    bin_xy = bin_dwell(xy, window, bin_size, sample_rate)
    bin_spk = bin_spikes(xy, window, bin_size, spk_pos)

    rm, _, _ = make_smooth_ratemap(bin_xy, bin_spk, SMTH_KERN_SZ, "gaus", "norm")
    sac = xpearson(rm, method=xpearson_method)
    grid, grid_scl = gridness4(sac, legacy_peaks, return_scale=True)
    all_rm = None
    if keep_rm:
        all_rm = (rm, [], [])

    seg = segment_fields(bin_xy, bin_spk, 3.0)
    n_movable = to_f(bin_xy).size - seg.static_bin.size

    trl_lgth = n_pos / (POS_RATE_ROTATION * 60)
    rot_rng = np.array([MIN_TMP_ROT_S, trl_lgth * 60 - MIN_TMP_ROT_S]) * POS_RATE_ROTATION

    bin_xy_f = to_f(bin_xy)
    bin_spk_f = to_f(bin_spk)
    for hh in range(n_shuf):
        # 1) temporal shuffle
        rot_amnt = np.ceil(rng.random() * (rot_rng[1] - rot_rng[0]) + rot_rng[0])
        rot_spk = time_shuffle_spk_pos(spk_pos, n_pos, rot_amnt, n_shuf, fix_rot_zero_bug)
        rot_bin_spk = bin_spikes(xy, window, bin_size, rot_spk)
        rm_t, _, _ = make_smooth_ratemap(bin_xy, rot_bin_spk, SMTH_KERN_SZ, "gaus", "norm")
        grid_frm_shuff[:, 0, hh] = gridness4(xpearson(rm_t, method=xpearson_method), legacy_peaks)
        # 2) field shuffle
        draws = draw_shuffle(rng, len(seg.fields), n_movable)
        shuf_inds = shuf_fields(seg, draws=draws, fix_reflection=fix_reflection)
        rm_s, _, _ = make_smooth_ratemap(
            apply_shuffle(bin_xy, shuf_inds),
            apply_shuffle(bin_spk, shuf_inds),
            SMTH_KERN_SZ,
            "gaus",
            "norm",
        )
        grid_frm_shuff[:, 1, hh] = gridness4(xpearson(rm_s, method=xpearson_method), legacy_peaks)
        if keep_rm:
            all_rm[1].append(rm_t)
            all_rm[2].append(rm_s)

    p_val = np.zeros((4, 2))
    for k in range(4):
        p_val[k, :] = prctile(grid_frm_shuff[k], 95, axis=1)
    return AnalysisResult(grid, p_val, grid_frm_shuff, float(grid_scl), all_rm)


def identify_grid_cell(grid, p_val):
    """``isGrid = repmat(grid,[1,2]) > pVal`` -> (4, 2) bool.  (The MATLAB function itself
    references an undefined variable ``data``; this is the intended logic.)"""
    return np.asarray(grid)[:, None] > np.asarray(p_val)
