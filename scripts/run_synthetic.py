"""Synthetic false-positive-rate regression (genSynData_masterLoop with the fast backend).

    python scripts/run_synthetic.py --cells 200 --shuf 100 --jobs 3

Writes results/synthetic_run.npz (raw, git-ignored), results/synthetic_fpr.json,
results/synthetic_fpr.png and progress to results/synthetic_run.log.  Resumable per scale.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fieldshuffle.synth import run_synthetic  # noqa: E402
from fieldshuffle.synth_analysis import compare_with_stored  # noqa: E402


def load_stored():
    import scipy.io as sio

    m = sio.loadmat(ROOT / "refdata" / "synthData-Nov2017-20-5-80.mat")
    return dict(grid=m["grid"], pVal=m["pVal"], scales=list(range(20, 85, 5)))


def analyse(npz_path, out_json, out_png, meta):
    d = np.load(npz_path)
    scales = [int(s) for s in d["scales"]]
    rows = compare_with_stored(scales, d["grid"], d["p_val"], load_stored())
    out = dict(meta=meta, rows=rows)
    Path(out_json).write_text(json.dumps(out, indent=1))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, key, ttl in zip(axs, ("std_time", "std_field"), ("time shuffle", "field shuffle")):
            x = [r["scale"] for r in rows]
            for lab, kk, c in (("this port", "ours", "C0"), ("stored (MATLAB, 1000 cells)", "stored", "C1")):
                y = np.array([r[key][kk] for r in rows]) * 100
                ci = np.array([r[key][kk + "_ci"] for r in rows]) * 100
                ax.errorbar(x, y, yerr=[y - ci[:, 0], ci[:, 1] - y], marker="o", capsize=3, label=lab, color=c)
            ax.axhline(5, color="grey", ls=":")
            ax.set_title(f"standard gridness, {ttl}")
            ax.set_xlabel("grid scale (cm)")
        axs[0].set_ylabel("false positive rate (%)")
        axs[0].legend()
        fig.tight_layout()
        fig.savefig(out_png, dpi=130)
    except Exception as e:  # pragma: no cover
        print("plot failed:", e)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=int, default=200)
    ap.add_argument("--shuf", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--scales", default="20,30,40,50,60,70,80")
    ap.add_argument("--types", default="std,exp")
    ap.add_argument("--seed", type=int, default=20171204)
    ap.add_argument("--current-peaks", action="store_true", help="use the post-7c256ae peak rule (default: legacy, as the stored data)")
    ap.add_argument("--out", default=str(ROOT / "results" / "synthetic_run.npz"))
    ap.add_argument("--analyze-only", action="store_true")
    a = ap.parse_args()
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    log = open(res / "synthetic_run.log", "a", buffering=1)

    def say(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        log.write(line + "\n")

    scales = [int(s) for s in a.scales.split(",")]
    types = tuple(t for t in a.types.split(","))
    out = Path(a.out)
    meta = dict(
        cells=a.cells, shuf=a.shuf, scales=scales, types=types, seed=a.seed, legacy_peaks=not a.current_peaks,
        git=subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
    )
    if not a.analyze_only:
        done = {}
        if out.exists():
            d = np.load(out)
            for i, s in enumerate(d["scales"]):
                done[int(s)] = (d["grid"][i], d["p_val"][i], d["gfs"][i])
            say(f"resuming: scales done {sorted(done)}")
        children = np.random.SeedSequence(a.seed).spawn(len(scales))
        chunks = str(ROOT / "refdata" / "posChunks.mat")
        say(f"start {meta}")
        t_start = time.time()
        for i, scl in enumerate(scales):
            if scl in done:
                continue
            t0 = time.time()
            prog = lambda k, n, scl=scl: (k % 20 == 0 or k == n) and say(f"scale {scl}: {k}/{n} cells, {time.time() - t0:.0f}s")  # noqa: E731
            g, p, gfs = run_synthetic(
                [scl], a.cells, a.shuf, children[i], chunks, backend="fast", types=types, n_jobs=a.jobs,
                progress=prog, legacy_peaks=not a.current_peaks,
            )
            done[scl] = (g[0], p[0], gfs[0])
            order = sorted(done)
            np.savez(out, scales=np.array(order), grid=np.stack([done[s][0] for s in order]),
                     p_val=np.stack([done[s][1] for s in order]), gfs=np.stack([done[s][2] for s in order]))
            say(f"scale {scl} done in {time.time() - t0:.0f}s (total {time.time() - t_start:.0f}s)")
    analyse(out, res / "synthetic_fpr.json", res / "synthetic_fpr.png", meta)
    say("analysis written")


if __name__ == "__main__":
    main()
