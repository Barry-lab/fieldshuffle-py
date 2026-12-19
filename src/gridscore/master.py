"""Port of ``fs_masterAnalysis.m`` (faithful, single process) and ``identify_grid_cell.m``."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ._util import prctile, to_f
from .binning import bin_dwell, bin_position, bin_spikes
from .parallel import as_seed_sequence, pool_map
from .fields import segment_fields
from .fs_gridness import gridness4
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


FAST_BLOCK = 20  # shuffles per batch; chunks always start at multiples of it (n_jobs independence)
ALL_TYPES = ("std", "brandon", "exp", "brandon_exp")


def _shuffle_inputs(g, rot_rng, n_fields, n_movable):
    """Randomness of ONE shuffle iteration (time-shuffle uniform, then field draws)."""
    rot_amnt = np.ceil(g.random() * (rot_rng[1] - rot_rng[0]) + rot_rng[0])
    return rot_amnt, draw_shuffle(g, n_fields, n_movable)


def _prepare(xy, spk_pos, bin_size, window, sample_rate):
    bin_xy = bin_dwell(xy, window, bin_size, sample_rate)
    bin_spk = bin_spikes(xy, window, bin_size, spk_pos)
    return bin_xy, bin_spk


def _rot_range(n_pos):
    trl_lgth = n_pos / (POS_RATE_ROTATION * 60)
    return np.array([MIN_TMP_ROT_S, trl_lgth * 60 - MIN_TMP_ROT_S]) * POS_RATE_ROTATION


def _fast_chunk(a):
    """Worker: batched time + field shuffles for the shuffle indices in ``a['ids']``."""
    from .fast import gridness4_batch, make_smooth_ratemap_batch, make_smooth_ratemap_direct, xpearson_auto_batch
    from .shuffle import ShufflePlan

    xy, spk_pos, window, bin_size = a["xy"], a["spk_pos"], a["window"], a["bin_size"]
    n_pos = xy.shape[0]
    bin_xy, bin_spk = _prepare(xy, spk_pos, bin_size, window, a["sample_rate"])
    ny, nx = bin_xy.shape
    seg = segment_fields(bin_xy, bin_spk, 3.0, a["ws_method"])
    plan = ShufflePlan(seg.shape, seg.fields, seg.static_bin, a["fix_reflection"])
    _, bins = bin_position(xy, window, bin_size)
    ok = ~np.isnan(bins).any(axis=1)
    flat_c = np.where(ok, (np.nan_to_num(bins[:, 0], nan=1) - 1) * nx + (np.nan_to_num(bins[:, 1], nan=1) - 1), -1).astype(np.int64)
    rot_rng = _rot_range(n_pos)
    bxy_f, bspk_f = to_f(bin_xy), to_f(bin_spk)
    ids = a["ids"]
    k = len(ids)
    gt = np.full((k, 4), np.nan)
    gf = np.full((k, 4), np.nan)
    rms_t, rms_f = [], []
    B = FAST_BLOCK
    for c0 in range(0, k, B):
        sub = ids[c0 : c0 + B]
        spk_t, pos_f, spk_f = [], [], []
        for h in sub:
            g = np.random.default_rng(a["children"][h])
            rot_amnt, draws = _shuffle_inputs(g, rot_rng, len(seg.fields), plan.n_movable)
            rot = time_shuffle_spk_pos(spk_pos, n_pos, rot_amnt, a["n_shuf"], a["fix_rot_zero_bug"])
            cells = flat_c[rot - 1]
            spk_t.append(np.bincount(cells[cells >= 0], minlength=ny * nx).reshape(ny, nx))
            inds = plan.shuffle(draws)
            pos_f.append(bxy_f[inds].reshape(nx, ny).T)
            spk_f.append(bspk_f[inds].reshape(nx, ny).T)
        rm_t = make_smooth_ratemap_batch(bin_xy, np.array(spk_t, dtype=float), SMTH_KERN_SZ, "gaus")
        rm_f = make_smooth_ratemap_batch(np.array(pos_f), np.array(spk_f), SMTH_KERN_SZ, "gaus")
        dir_t = lambda i: make_smooth_ratemap_direct(bin_xy, spk_t[i].astype(float), SMTH_KERN_SZ, a["exact"])  # noqa: E731
        dir_f = lambda i: make_smooth_ratemap_direct(pos_f[i], spk_f[i], SMTH_KERN_SZ, a["exact"])  # noqa: E731
        for rm, out, dfn in ((rm_t, gt, dir_t), (rm_f, gf, dir_f)):
            if a["xpearson_method"] == "fft":
                sacs = xpearson_auto_batch(rm, "fft", rm_direct=dfn, exact=a["exact"])
            else:
                sacs = xpearson_auto_batch(rm, "direct")
            out[c0 : c0 + len(sub)] = gridness4_batch(sacs, a["legacy_peaks"], a["types"])[0]
        if a["keep_rm"]:
            rms_t.extend(rm_t)
            rms_f.extend(rm_f)
    return gt, gf, rms_t, rms_f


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
    xpearson_method=None,
    backend="faithful",
    gridness_types=ALL_TYPES,
    n_jobs=1,
    seeding=None,
    exact_fallback=False,
    ws_method="meyer",
):
    """Port of ``fs_masterAnalysis(pos, spkPos, binSize, nLpForShuf)``.

    Parameters
    ----------
    xy : (T, 2) positions [x, y] (pixels or cm), in MATLAB ``pos.xy`` convention.
    spk_pos : **1-based** pos-sample index of every spike (repeats allowed).
    bin_size : bin size in the units of ``xy`` (e.g. ``ppm/100*2`` pixels).
    n_shuf : number of shuffles of each kind.
    window : (min_x, max_x, min_y, max_y) (header ``window_*``).
    rng : seed / ``SeedSequence`` / ``Generator``.  RNG differs from MATLAB (deviation).
    legacy_peaks : pass to :func:`fast_gridness` (pre-7c256ae peak definition).
    fix_rot_zero_bug : replace the ``rotSpkPos==0 -> nLpForShuf`` MATLAB bug by ``T``.
    fix_reflection : see :func:`shuf_fields_reference`.
    backend : ``'faithful'`` (literal, sequential RNG by default) or ``'fast'`` (batched;
        FFT smoothing/autocorrelation, cached rotation operators, ring statistics).
    gridness_types : subset of ``('std','brandon','exp','brandon_exp')``; others are NaN in
        ``grid_frm_shuff`` / ``p_val`` (the real-cell ``grid`` always has all four) -
        only honoured by the fast backend.
    n_jobs : fast backend: shuffles are split over up to 3 processes; the result is
        identical for any ``n_jobs`` because every shuffle has its own child
        ``SeedSequence``.
    exact_fallback : fast backend only.  Maps whose FFT autocorrelogram is ill-conditioned
        (zero/near-zero variance lags; ~25-50% of maps of sparse cells) are recomputed with
        direct convolution; ``True`` uses the literal faithful functions for that (bit-identical
        to the faithful backend on those maps, ~4x slower), ``False`` a cropped-kernel /
        4-convolution equivalent that differs by round-off (~1e-16).
    seeding : ``'per_shuffle'`` (shuffle ``h`` uses ``default_rng(SeedSequence(seed).spawn(n)[h])``;
        forced for the fast backend; also selectable for the faithful backend so that the
        two backends can be compared draw for draw) or ``'sequential'`` (faithful default).

    Returns an :class:`AnalysisResult` (grid, p_val, grid_frm_shuff, grid_scl, all_rm).
    """
    if backend not in ("faithful", "fast"):
        raise ValueError(backend)
    if backend == "faithful" and n_jobs != 1:
        raise NotImplementedError("n_jobs > 1 requires backend='fast'")
    seeding = seeding or ("per_shuffle" if backend == "fast" else "sequential")
    if backend == "fast" and seeding != "per_shuffle":
        raise ValueError("backend='fast' uses seeding='per_shuffle'")
    xy = np.asarray(xy, dtype=float)
    spk_pos = np.asarray(spk_pos, dtype=np.int64)
    n_pos = xy.shape[0]
    xpm = xpearson_method or ("fft" if backend == "fast" else "direct")

    bin_xy, bin_spk = _prepare(xy, spk_pos, bin_size, window, sample_rate)
    # the real cell is always evaluated with the faithful (direct) code path
    rm, _, _ = make_smooth_ratemap(bin_xy, bin_spk, SMTH_KERN_SZ, "gaus", "norm")
    sac = xpearson(rm, method="direct")
    grid, grid_scl = gridness4(sac, legacy_peaks, return_scale=True)
    all_rm = (rm, [], []) if keep_rm else None
    grid_frm_shuff = np.full((4, 2, n_shuf), np.nan)

    if backend == "fast":
        children = as_seed_sequence(rng).spawn(n_shuf)
        types = tuple(gridness_types)
        base = dict(xy=xy, spk_pos=spk_pos, window=window, bin_size=bin_size, sample_rate=sample_rate,
                    children=children, n_shuf=n_shuf, fix_rot_zero_bug=fix_rot_zero_bug,
                    fix_reflection=fix_reflection, xpearson_method=xpm, legacy_peaks=legacy_peaks,
                    types=types, keep_rm=keep_rm, exact=exact_fallback, ws_method=ws_method)
        n_blocks = -(-n_shuf // FAST_BLOCK)
        parts = []
        for blk in np.array_split(np.arange(n_blocks), n_jobs):
            if blk.size:
                parts.append(np.arange(blk[0] * FAST_BLOCK, min(n_shuf, (blk[-1] + 1) * FAST_BLOCK)))
        args = [dict(base, ids=p.tolist()) for p in parts]
        for p, (gt, gf, rt, rf) in zip(parts, pool_map(_fast_chunk, args, n_jobs)):
            grid_frm_shuff[:, 0, p] = gt.T
            grid_frm_shuff[:, 1, p] = gf.T
            if keep_rm:
                all_rm[1].extend(rt)
                all_rm[2].extend(rf)
    else:
        seg = segment_fields(bin_xy, bin_spk, 3.0, ws_method)
        n_movable = to_f(bin_xy).size - seg.static_bin.size
        rot_rng = _rot_range(n_pos)
        if seeding == "per_shuffle":
            children = as_seed_sequence(rng).spawn(n_shuf)
        else:
            gen = np.random.default_rng(rng)
        for hh in range(n_shuf):
            g = np.random.default_rng(children[hh]) if seeding == "per_shuffle" else gen
            rot_amnt, draws = _shuffle_inputs(g, rot_rng, len(seg.fields), n_movable)
            # 1) temporal shuffle
            rot_spk = time_shuffle_spk_pos(spk_pos, n_pos, rot_amnt, n_shuf, fix_rot_zero_bug)
            rot_bin_spk = bin_spikes(xy, window, bin_size, rot_spk)
            rm_t, _, _ = make_smooth_ratemap(bin_xy, rot_bin_spk, SMTH_KERN_SZ, "gaus", "norm")
            grid_frm_shuff[:, 0, hh] = gridness4(xpearson(rm_t, method=xpm), legacy_peaks)
            # 2) field shuffle
            shuf_inds = shuf_fields(seg, draws=draws, fix_reflection=fix_reflection)
            rm_s, _, _ = make_smooth_ratemap(
                apply_shuffle(bin_xy, shuf_inds), apply_shuffle(bin_spk, shuf_inds),
                SMTH_KERN_SZ, "gaus", "norm",
            )
            grid_frm_shuff[:, 1, hh] = gridness4(xpearson(rm_s, method=xpm), legacy_peaks)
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
