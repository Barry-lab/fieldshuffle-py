"""False-positive-rate analysis of synthetic ('blobby') cells (numpy/scipy only)."""
from __future__ import annotations

import numpy as np
from scipy import stats

TYPE_NAMES = ("std", "brandon_std", "exp", "brandon_exp")
SHUF_NAMES = ("time", "field")


def wilson(k, n, z=1.959964):
    """Wilson score interval (as fractions) for k successes of n."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def two_prop_p(k1, n1, k2, n2):
    """Two-sided pooled two-proportion z-test p value."""
    p = (k1 + k2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = (k1 / n1 - k2 / n2) / se
    return float(2 * stats.norm.sf(abs(z)))


def fpr_table(grid, p_val, types=(0, 2)):
    """Per scale / gridness type / shuffle: count of cells with grid > pVal (NaN -> False)."""
    out = {}
    for t in types:
        for s in range(2):
            with np.errstate(invalid="ignore"):
                hit = grid[:, :, t] > p_val[:, :, t, s]
            out[(t, s)] = (hit.sum(axis=1), np.full(grid.shape[0], grid.shape[1]))
    return out


def compare_with_stored(scales, grid, p_val, stored, types=(0, 2)):
    """Build the per-scale comparison dict (JSON friendly).  ``stored`` = dict with 'grid'
    (13, 1000, 4), 'pVal' (13, 1000, 4, 2) and 'scales' (20:5:80)."""
    st_scales = list(stored["scales"])
    rows = []
    ours = fpr_table(grid, p_val, types)
    for i, scl in enumerate(scales):
        j = st_scales.index(scl)
        sg, sp = stored["grid"][j], stored["pVal"][j]
        row = dict(scale=scl, n_cells=int(grid.shape[1]), n_stored=int(sg.shape[0]))
        valid_o = np.isfinite(grid[i, :, 0])
        valid_s = np.isfinite(sg[:, 0])
        row["real_std_mean"] = float(np.nanmean(grid[i, :, 0]))
        row["real_std_mean_stored"] = float(np.nanmean(sg[:, 0]))
        row["real_std_ks_p"] = float(stats.ks_2samp(grid[i, valid_o, 0], sg[valid_s, 0]).pvalue)
        row["real_exp_ks_p"] = float(stats.ks_2samp(grid[i, np.isfinite(grid[i, :, 2]), 2], sg[np.isfinite(sg[:, 2]), 2]).pvalue)
        for t in types:
            for s in range(2):
                k1, n1 = int(ours[(t, s)][0][i]), int(ours[(t, s)][1][i])
                with np.errstate(invalid="ignore"):
                    k2, n2 = int((sg[:, t] > sp[:, t, s]).sum()), int(sg.shape[0])
                key = f"{TYPE_NAMES[t]}_{SHUF_NAMES[s]}"
                lo, hi = wilson(k1, n1)
                slo, shi = wilson(k2, n2)
                row[key] = dict(
                    ours=k1 / n1, ours_ci=[lo, hi], stored=k2 / n2, stored_ci=[slo, shi],
                    z_p=two_prop_p(k1, n1, k2, n2),
                    pval_mean=float(np.nanmean(p_val[i, :, t, s])),
                    pval_mean_stored=float(np.nanmean(sp[:, t, s])),
                )
        rows.append(row)
    return rows
