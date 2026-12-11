"""Compute the numbers quoted in notes/phase1_equivalence.md (needs refdata/)."""
import numpy as np
import scipy.io as sio

from fieldshuffle._util import prctile
from fieldshuffle.binning import bin_dwell, bin_spikes
from fieldshuffle.gridness import brandon_reg_ecc, gridness4
from fieldshuffle.sac import xpearson
from fieldshuffle.smoothing import make_smooth_ratemap

m = sio.loadmat("refdata/firstCellFig1.mat", squeeze_me=True, struct_as_record=False)
d = m["data"]
hdr = {k: v for k, v in d.pos.header}
win = tuple(float(hdr[k]) for k in ("window_min_x", "window_max_x", "window_min_y", "window_max_y"))
bs = float(m["ppm"]) / 100 * 2
ps = d.tetrode[1].pos_sample.astype(int)
ec = m["exactCut"]
bxy = bin_dwell(d.pos.xy, win, bs, 50.0)
ref = m["allRm"][0]
print("2a: rm reconstruction per cluster id (max abs diff vs allRm{1}):")
for c in np.unique(ec):
    rm, _, _ = make_smooth_ratemap(bxy, bin_spikes(d.pos.xy, win, bs, ps[ec == c]), 1.5, "gaus")
    print("   cluster", c, np.nanmax(np.abs(rm - ref)), "NaN pattern equal:", (np.isnan(rm) == np.isnan(ref)).all())

ar = m["allRm"]
maps = [ar[0]] + list(ar[1]) + list(ar[2])
stored = np.zeros((4, 201))
stored[:, 0] = m["grid"]
stored[:, 1:101] = m["gridFrmShuff"][:, 0, :]
stored[:, 101:] = m["gridFrmShuff"][:, 1, :]
sacs = [xpearson(x) for x in maps]
leg = np.array([gridness4(s, legacy_peaks=True) for s in sacs]).T
cur = np.array([gridness4(s, legacy_peaks=False) for s in sacs]).T
names = ["std", "brandon_std", "exp", "brandon_exp"]
for tag, sl in (("real", slice(0, 1)), ("time", slice(1, 101)), ("field", slice(101, 201)), ("all", slice(0, 201))):
    print(f"2b ({tag}) legacy peaks vs stored:")
    for k in range(4):
        a, b = leg[k, sl], stored[k, sl]
        df = np.where(np.isnan(a) & np.isnan(b), 0, np.abs(a - b))
        print(f"   {names[k]:12s} max abs diff {np.nanmax(df):.3g}  n<=1e-10: {(df <= 1e-10).sum()}  n<=1e-6: {(df <= 1e-6).sum()} / {df.size}  NaN mismatch: {(np.isnan(a) != np.isnan(b)).sum()}")
ch = np.abs(cur - leg)
ch = np.where(np.isnan(cur) & np.isnan(leg), 0, ch)
print("2c: current vs legacy peaks changed (>1e-10):", (ch > 1e-10).sum(), "of", ch.size, "per type", (ch > 1e-10).sum(1), "max", np.nanmax(ch, 1))
print("    changed vs stored (current peaks) max abs diff per type:", np.nanmax(np.where(np.isnan(cur) & np.isnan(stored), 0, np.abs(cur - stored)), 1))
print("2d: pVal max abs diff stored-vs-hazen(stored shuffles):", max(abs(prctile(m["gridFrmShuff"][k, s], 95) - m["pVal"][k, s]) for k in range(4) for s in range(2)))
print("    pVal from OUR gridness of stored maps max diff:", max(abs(prctile(leg[k, 1 + 100 * s : 101 + 100 * s], 95) - m["pVal"][k, s]) for k in range(4) for s in range(2)))
# brandon complex m2 occurrence
n_cx = 0
import fieldshuffle.gridness as G
for s in sacs:
    try:
        brandon_reg_ecc(s, complex_scale="raise")
    except G.BrandonComplexScaleError:
        n_cx += 1
print("brandon method-2 complex scale occurrences in the 201 maps:", n_cx)
