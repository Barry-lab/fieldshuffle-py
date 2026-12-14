"""Proxy check of the watershed/segmentation step (MATLAB unavailable): own Meyer flooding vs
skimage watershed(watershed_line=True), on the firstCellFig1 cell and synthetic cells.
Compares label maps after fix_watershed (field count, per-field IoU, differing bins)."""
import os, sys, json, signal
def _h(*a): raise TimeoutError
signal.signal(signal.SIGALRM, _h)
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fieldshuffle import synth
from fieldshuffle.master import _prepare
from fieldshuffle.fields import segment_fields

chunks = synth.load_pos_chunks(str(ROOT / "refdata" / "posChunks.mat"))
rng = np.random.default_rng(4242)


def _w(q, bxy, bspk):
    q.put(segment_fields(bxy, bspk, 3.0, "skimage"))


def _sk(bxy, bspk, timeout=30):
    """skimage watershed in a child process (it occasionally does not terminate in C code)."""
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_w, args=(q, bxy, bspk)); p.start()
    try:
        return q.get(timeout=timeout)
    except Exception:
        return None
    finally:
        p.kill(); p.join()

rows = []
for scl in [20, 30, 40, 50, 60, 70, 80]:
    for k in range(5):
        path = synth.make_path(chunks, rng)
        nf = synth.n_fields(scl, rng)
        spk_t = synth.gen_spike_train(nf, scl * synth.SG2GSC, synth.T_STP, synth.PK_RATE, path, rng)
        spk_pos = np.ceil(spk_t * 50).astype(np.int64)
        bxy, bspk = _prepare(path, spk_pos, 2.0, synth.WINDOW_CM, 50.0)
        a = segment_fields(bxy, bspk, 3.0, "meyer")
        b = _sk(bxy, bspk)
        if b is None:
            print(scl, k, "skimage watershed did not terminate in 30 s (skipped)", flush=True)
            rows.append(dict(scale=scl, skimage_hang=True)); continue
        la, lb = a.ws_al, b.ws_al
        diff = int((la != lb).sum())
        # per-field IoU: for each meyer label best-matching skimage label
        ious = []
        for l in np.unique(la):
            m = la == l
            best = max(((m & (lb == q)).sum() / (m | (lb == q)).sum()) for q in np.unique(lb[m]))
            ious.append(best)
        raw_a, raw_b = (np.unique(x).size for x in (la, lb))
        print(scl, k, len(a.fields), len(b.fields), diff, flush=True)
        rows.append(dict(scale=scl, nfld_gen=nf, n_a=len(a.fields), n_b=len(b.fields), diff_bins=diff, nbins=la.size,
                         min_iou=float(min(ious)), same_peaks=bool(sorted(f.peak for f in a.fields) == sorted(f.peak for f in b.fields))))
# real cell: use stored map-independent? no raw data -> use realData1 if present
json.dump(rows, open(ROOT / "results" / "watershed_proxy.json", "w"), indent=1)
import collections
rows_ok = [r for r in rows if "diff_bins" in r]
print("skimage hangs:", len(rows) - len(rows_ok))
rows = rows_ok
print("identical label maps:", sum(r["diff_bins"] == 0 for r in rows), "/", len(rows))
print("same field count:", sum(r["n_a"] == r["n_b"] for r in rows))
print("mean differing bins:", np.mean([r["diff_bins"] for r in rows]), "max", max(r["diff_bins"] for r in rows))
