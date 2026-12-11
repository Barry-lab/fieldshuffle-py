"""Benchmark: faithful vs fast master_analysis (100 shuffles), per-stage breakdown.

    python bench/bench.py [--shuf 100] [--cells 12] [--jobs 3] [--skip-faithful]

Writes results/bench.json.  Single process for the per-cell numbers (OMP threads = 2).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fieldshuffle import master as M  # noqa: E402
from fieldshuffle._util import to_f  # noqa: E402
from fieldshuffle.binning import bin_dwell, bin_position, bin_spikes  # noqa: E402
from fieldshuffle.fast import (  # noqa: E402
    brandon_gridness_batch,
    fast_gridness_batch,
    make_smooth_ratemap_batch,
    make_smooth_ratemap_direct,
    xpearson_auto_batch,
)
from fieldshuffle.fields import segment_fields  # noqa: E402
from fieldshuffle.gridness import brandon_gridness, fast_gridness  # noqa: E402
from fieldshuffle.master import master_analysis  # noqa: E402
from fieldshuffle.sac import xpearson  # noqa: E402
from fieldshuffle.shuffle import ShufflePlan, apply_shuffle, draw_shuffle, shuf_fields  # noqa: E402
from fieldshuffle.smoothing import make_smooth_ratemap  # noqa: E402
from fieldshuffle.synth import (  # noqa: E402
    BIN_SIZE_CM, PK_RATE, SG2GSC, T_STP, WINDOW_CM, gen_spike_train, load_pos_chunks, make_path, n_fields, run_synthetic,
)


class Timer(dict):
    def __call__(self, key):
        outer = self

        class _C:
            def __enter__(s):
                s.t = time.perf_counter()

            def __exit__(s, *a):
                outer[key] = outer.get(key, 0.0) + time.perf_counter() - s.t

        return _C()


def faithful_stages(xy, spk_pos, bin_size, window, n_shuf, legacy, seed=1):
    """Faithful pipeline re-implemented with stage timers (same calls as master_analysis)."""
    T = Timer()
    rng = np.random.default_rng(seed)
    bxy = bin_dwell(xy, window, bin_size)
    bspk = bin_spikes(xy, window, bin_size, spk_pos)
    with T("field_segmentation"):
        seg = segment_fields(bxy, bspk, 3.0)
    n_mov = bxy.size - seg.static_bin.size
    rot_rng = M._rot_range(len(xy))
    for _ in range(n_shuf):
        rot_amnt, draws = M._shuffle_inputs(rng, rot_rng, len(seg.fields), n_mov)
        with T("time_shuffle_binning"):
            rs = M.time_shuffle_spk_pos(spk_pos, len(xy), rot_amnt, n_shuf)
            sb = bin_spikes(xy, window, bin_size, rs)
        with T("field_shuffle"):
            inds = shuf_fields(seg, draws=draws)
            pf, sf = apply_shuffle(bxy, inds), apply_shuffle(bspk, inds)
        for pos, spk in ((bxy, sb), (pf, sf)):
            with T("smoothing"):
                rm = make_smooth_ratemap(pos, spk, 1.5, "gaus")[0]
            with T("sac"):
                sac = xpearson(rm)
            with T("gridness_std_exp"):
                fast_gridness(sac, legacy)
            with T("brandon"):
                brandon_gridness(sac, legacy)
    return T


def fast_stages(xy, spk_pos, bin_size, window, n_shuf, legacy, seed=1):
    T = Timer()
    rng = np.random.default_rng(seed)
    bxy = bin_dwell(xy, window, bin_size)
    bspk = bin_spikes(xy, window, bin_size, spk_pos)
    ny, nx = bxy.shape
    with T("field_segmentation"):
        seg = segment_fields(bxy, bspk, 3.0)
        plan = ShufflePlan(seg.shape, seg.fields, seg.static_bin)
    n_mov = plan.n_movable
    rot_rng = M._rot_range(len(xy))
    _, bins = bin_position(xy, window, bin_size)
    flat_c = ((bins[:, 0] - 1) * nx + (bins[:, 1] - 1)).astype(np.int64)
    bxy_f, bspk_f = to_f(bxy), to_f(bspk)
    B = M.FAST_BLOCK
    for c0 in range(0, n_shuf, B):
        k = min(B, n_shuf - c0)
        spk_t, pos_f, spk_f = [], [], []
        for _ in range(k):
            rot_amnt, draws = M._shuffle_inputs(rng, rot_rng, len(seg.fields), n_mov)
            with T("time_shuffle_binning"):
                rs = M.time_shuffle_spk_pos(spk_pos, len(xy), rot_amnt, n_shuf)
                spk_t.append(np.bincount(flat_c[rs - 1], minlength=ny * nx).reshape(ny, nx))
            with T("field_shuffle"):
                inds = plan.shuffle(draws)
                pos_f.append(bxy_f[inds].reshape(nx, ny).T)
                spk_f.append(bspk_f[inds].reshape(nx, ny).T)
        with T("smoothing"):
            rm_t = make_smooth_ratemap_batch(bxy, np.array(spk_t, float), 1.5, "gaus")
            rm_f = make_smooth_ratemap_batch(np.array(pos_f), np.array(spk_f), 1.5, "gaus")
        for rm, pos, spk in ((rm_t, None, spk_t), (rm_f, pos_f, spk_f)):
            with T("sac"):
                sacs = xpearson_auto_batch(
                    rm, "fft",
                    rm_direct=lambda i, pos=pos, spk=spk: make_smooth_ratemap_direct(bxy if pos is None else pos[i], np.asarray(spk[i], float), 1.5),
                )
            with T("gridness_std_exp"):
                fast_gridness_batch(sacs, legacy)
            with T("brandon"):
                brandon_gridness_batch(sacs, legacy)
    return T


def synth_cell(scale, seed):
    chunks = load_pos_chunks(str(ROOT / "refdata" / "posChunks.mat"))
    rng = np.random.default_rng(seed)
    path = make_path(chunks, rng)
    nf = n_fields(scale, rng)
    t = gen_spike_train(nf, scale * SG2GSC, T_STP, PK_RATE, path, rng)
    return path, np.ceil(t * 50).astype(np.int64), nf


def real_cell():
    import scipy.io as sio

    m = sio.loadmat(ROOT / "refdata" / "firstCellFig1.mat", squeeze_me=True, struct_as_record=False)
    d = m["data"]
    hdr = {k: v for k, v in d.pos.header}
    win = tuple(float(hdr[k]) for k in ("window_min_x", "window_max_x", "window_min_y", "window_max_y"))
    spk = d.tetrode[1].pos_sample[m["exactCut"] == 1].astype(np.int64)
    return np.asarray(d.pos.xy, float), spk, float(m["ppm"]) / 100 * 2, win


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shuf", type=int, default=100)
    ap.add_argument("--cells", type=int, default=12)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--skip-faithful", action="store_true")
    a = ap.parse_args()
    out = {"n_shuf": a.shuf, "threads": os.environ["OMP_NUM_THREADS"], "cells": {}}
    xy, spk, bs, win = real_cell()
    cases = {"firstCellFig1_53x53": (xy, spk, bs, win)}
    path, sp, nf = synth_cell(40.0, 3)
    cases["synthetic_50x50_scale40"] = (path, sp, 2.0, WINDOW_CM)
    for name, (xy, spk, bs, win) in cases.items():
        res = {}
        for label, fn in (("faithful", faithful_stages), ("fast", fast_stages)):
            if label == "faithful" and a.skip_faithful:
                continue
            t0 = time.perf_counter()
            T = fn(xy, spk, bs, win, a.shuf, legacy=True)
            wall = time.perf_counter() - t0
            res[label] = dict(wall_s=wall, stages={k: round(v, 3) for k, v in T.items()})
            print(name, label, f"{wall:.1f}s", res[label]["stages"], flush=True)
        # end-to-end through master_analysis (includes real-cell analysis, p-values)
        for label in ("faithful", "fast"):
            if label == "faithful" and a.skip_faithful:
                continue
            t0 = time.perf_counter()
            master_analysis(xy, spk, bs, a.shuf, win, rng=1, backend=label, legacy_peaks=True,
                            **({"seeding": "per_shuffle"} if label == "faithful" else {}))
            res[label]["master_analysis_wall_s"] = time.perf_counter() - t0
            print(name, label, "master_analysis", f"{res[label]['master_analysis_wall_s']:.1f}s", flush=True)
        if "faithful" in res:
            res["speedup_master_analysis"] = res["faithful"]["master_analysis_wall_s"] / res["fast"]["master_analysis_wall_s"]
        out["cells"][name] = res
    # throughput over several synthetic cells
    scales = [20, 30, 40, 50, 60, 70] * (a.cells // 6) or [40]
    thr = {}
    for jobs in (1, a.jobs):
        t0 = time.perf_counter()
        run_synthetic(scales[: a.cells], 1, a.shuf, 7, str(ROOT / "refdata" / "posChunks.mat"), types=("std", "exp"), n_jobs=jobs, legacy_peaks=True)
        thr[f"n_jobs={jobs}"] = dict(wall_s=time.perf_counter() - t0, cells=len(scales[: a.cells]))
        print("throughput", jobs, thr[f"n_jobs={jobs}"], flush=True)
    out["throughput_std_exp_fast"] = thr
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "bench.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
