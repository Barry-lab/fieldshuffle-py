"""Scan imrotate conventions against the stored MATLAB gridness of firstCellFig1.mat.

Usage:  python notes/convention_scan.py [step]    (step=1: all 201 maps)
Prints, per (edge, direction, loose-size) combination, the max abs difference and the
number of maps matching within 1e-10 for each of the 4 gridness types (legacy peaks).
"""
import itertools
import sys

import numpy as np
import scipy.io as sio

import fieldshuffle.imgproc as ip
from fieldshuffle.gridness import gridness4
from fieldshuffle.sac import xpearson

m = sio.loadmat("refdata/firstCellFig1.mat", squeeze_me=True, struct_as_record=False)
ar = m["allRm"]
maps = [ar[0]] + list(ar[1]) + list(ar[2])
stored = np.zeros((4, 201))
stored[:, 0] = m["grid"]
stored[:, 1:101] = m["gridFrmShuff"][:, 0, :]
stored[:, 101:] = m["gridFrmShuff"][:, 1, :]
sacs = [xpearson(x) for x in maps]
step = int(sys.argv[1]) if len(sys.argv) > 1 else 5
idx = list(range(0, 201, step))
combos = itertools.product(
    ["fill_blend", "hard"],
    [1, -1],
    ["spec", "tight", "ctr_ceil", "edges_ceil", "edges_round", "edges_ceil_odd"],
)
for e, d, l in combos:
    ip.EDGE_MODE, ip.ROTATION_DIRECTION, ip.LOOSE_SIZE = e, d, l
    res = np.array([gridness4(sacs[i], legacy_peaks=True) for i in idx]).T
    df = np.abs(res - stored[:, idx])
    df = np.where(np.isnan(res) & np.isnan(stored[:, idx]), 0, df)
    print(
        f"edge={e:10s} dir={d:+d} loose={l:15s} maxdiff={np.nanmax(df, 1)} "
        f"n<1e-10={(df < 1e-10).sum(1)} / {len(idx)}",
        flush=True,
    )
