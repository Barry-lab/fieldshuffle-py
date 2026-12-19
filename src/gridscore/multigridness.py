"""multiGridness: Killian-style gridness (standard and expanding) from a SAC.

Moved here from the lab's general analysis library (PythonSpkAnalysis,
``barrylab.analysis.grid.gridness``, MIT licence, same lab) so that every
gridness definition lives in one package.  It is a port of the MATLAB
``multiGridness.m``.  Outputs are unchanged from the original.

Definition: peaks of the SAC are the centroids of regional-maximum plateaus
restricted to positive SAC values (bwlabel + regionprops); the six peaks
nearest the centre define the fields (connected regions above half the peak
height).  *Standard* gridness correlates the SAC with rotated copies of itself
(``scipy.ndimage.rotate``, order=1, constant fill) over a disc reaching the
outer edge of the six central fields (centre field excluded):
min(r60, r120) - max(r30, r90, r150).  *Expanding* gridness is the maximum of
that quantity over annuli of growing outer radius, starting at an inner radius
of half the mean distance to the central peaks (Killian et al. 2012).

Differences from :func:`gridscore.gridness.fast_gridness` (fs_fastGridness,
the Sargolini/Langston standard/expanding gridness used in Barry & Burgess
2017): the radius is continuous (not rounded); peaks are plateau centroids
restricted to positive SAC rather than per-pixel peaks; rotation uses
``scipy.ndimage.rotate(order=1, mode="constant")`` rather than MATLAB
``imrotate`` fill-blend; and the expanding inner radius is half the mean
distance to the six central peaks rather than the first minimum of the radial
profile (Langston 2011).  On a review set of 242 maps multiGridness standard
is close to fast_gridness standard (one threshold flip at 0.3) but the two
expanding scores are not (11 flips, differences up to 0.99), so do not mix
them.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import center_of_mass, label, maximum_filter, rotate

_EIGHT = np.ones((3, 3))  # 8-connectivity structuring element
_ROT_ANGLES = (60, 120, 30, 90, 150)
_ROT_ANGLES_90 = (90, 45, 135)  # square / 4-fold grid (sacProps90deg.m)


def sac_peaks(sac, n_closest=7):
    """Find the central peak and its closest neighbours in a SAC.

    ``n_closest`` is the number of nearest-to-centre peaks to keep (7 =
    centre + 6 hexagonal neighbours, matching ``sacProps.m``/``multiGridness.m``;
    ``square_grid_props`` passes 5 = centre + 4 for a square/4-fold grid,
    matching ``sacProps90deg.m``).

    Returns a dict of peak geometry, or ``None`` if no positive peak is found.
    Coordinates follow MATLAB's 1-based, y-down convention for the geometry;
    ``peak_rc`` gives 0-based (row, col) for array indexing.
    """
    sac = np.real(np.asarray(sac, dtype=float))
    filled = np.where(np.isnan(sac), -1.0, sac)
    tmp = np.where(filled <= 0, -1.0, filled)

    # imregionalmax, restricted to positive peaks (the SAC's fields are sharp).
    is_max = (tmp == maximum_filter(tmp, size=3, mode="nearest")) & (tmp > 0)
    lbl, n = label(is_max, structure=_EIGHT)
    if n == 0:
        return None

    com = np.array(center_of_mass(is_max, lbl, range(1, n + 1)))  # (row, col), 0-based
    x1 = com[:, 1] + 1.0  # to MATLAB 1-based
    y1 = com[:, 0] + 1.0
    cy, cx = np.ceil(np.array(sac.shape) / 2.0)  # central bin, 1-based
    xy_central = np.column_stack([x1 - cx, y1 - cy])
    dist = np.sqrt((xy_central**2).sum(axis=1))

    order = np.argsort(dist)
    closest = order[:n_closest] if len(order) >= n_closest else order
    return {
        "filled": filled,
        "central": (cy, cx),
        "label_ids": (closest + 1),  # 1-based label ids
        "dist": dist[closest],
        "xy_central": xy_central[closest],  # includes centre as row 0
        "peak_rc": np.rint(com[closest]).astype(int),  # 0-based (row, col)
    }


def peak_fields(sac_filled, peaks):
    """Label each bin with the id of the peak whose half-height field covers it.

    Port of ``sf_findPeakExtent``: for each peak, take the connected region above
    half the peak height that contains the peak. Overlapping fields resolve to
    the higher id (MATLAB ``max`` over the field stack).
    """
    field = np.zeros(sac_filled.shape)
    for k, pid in enumerate(peaks["label_ids"]):
        row, col = peaks["peak_rc"][k]
        half = sac_filled[row, col] * 0.5
        above, _ = label(sac_filled > half, structure=_EIGHT)
        comp = above[row, col]
        if comp == 0:
            continue
        mask = above == comp
        field[mask] = np.maximum(field[mask], pid)
    return field


def rotational_gridness(sac_filled, mask):
    """Gridness over a mask: min(r@60,120) - max(r@30,90,150) of rotated SACs."""
    sel_a = sac_filled[mask]
    corrs = []
    for angle in _ROT_ANGLES:
        rot = rotate(sac_filled, angle, reshape=False, order=1, mode="constant", cval=0.0)
        sel_b = rot[mask]
        valid = np.isfinite(sel_a) & np.isfinite(sel_b)
        if valid.sum() < 2:
            corrs.append(np.nan)
        else:
            corrs.append(np.corrcoef(sel_a[valid], sel_b[valid])[0, 1])
    return min(corrs[0], corrs[1]) - max(corrs[2], corrs[3], corrs[4])


# --------------------------------------------------------------------------
# Gridness (multiGridness.m)
# --------------------------------------------------------------------------
def multigridness(sac):
    """Standard and expanding gridness of a SAC. Port of ``multiGridness.m``.

    Parameters
    ----------
    sac : ndarray
        A spatial autocorrelogram (from `gridscore.sac.xpearson`).

    Returns
    -------
    (standard, expanding)
        ``standard`` — Sargolini (2006) gridness over a disc out to the outer
        edge of the six central fields. ``expanding`` — the maximum gridness
        over a family of expanding annuli (Brandon 2011 / Killian 2012). The two
        are not directly comparable in absolute value. ``(nan, nan)`` if fewer
        than two peaks are found.
    """
    peaks = sac_peaks(sac)
    if peaks is None or len(peaks["label_ids"]) < 2:
        return float("nan"), float("nan")

    filled = peaks["filled"]
    field = peak_fields(filled, peaks)
    cy, cx = peaks["central"]
    yy, xx = np.mgrid[1 : filled.shape[0] + 1, 1 : filled.shape[1] + 1]
    centre_radi = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    max_allow = int(np.min(np.floor(np.array(filled.shape) / 2.0)))
    central_id = peaks["label_ids"][0]

    # Standard: disc out to the furthest edge of the six fields, minus the centre.
    outer = 0.0
    for pid in peaks["label_ids"]:
        m = field == pid
        if m.any():
            outer = max(outer, centre_radi[m].max())
    outer = min(outer, max_allow)
    standard_mask = (centre_radi <= outer) & (field != central_id)
    standard = rotational_gridness(filled, standard_mask)

    # Expanding: max gridness over annuli from inner+2 out to the SAC edge.
    # Inner radius = half the mean distance to the central peaks. sum(axis=1)
    # is per-peak (each row is one peak's [x, y] offset) -- axis=0 would sum
    # down columns (all peaks' x^2 then all y^2), which was a bug in the
    # original MATLAB multiGridness.m (since fixed in the MATLAB code too).
    # MATLAB round() is half-away-from-zero; the value is >= 0 so floor(x+0.5).
    inner = int(np.floor(np.mean(np.sqrt((peaks["xy_central"] ** 2).sum(axis=1))) / 2.0 + 0.5))
    best = -np.inf
    for outer_r in range(inner + 2, max_allow + 1):
        annulus = (centre_radi <= outer_r) & (centre_radi >= inner)
        g = rotational_gridness(filled, annulus)
        if np.isfinite(g):
            best = max(best, g)
    expanding = best if np.isfinite(best) else float("nan")
    return float(standard), float(expanding)


def _rotational_gridness_90(sac_filled, mask):
    """4-fold gridness over a mask: corr(90) - max(corr(45), corr(135)) of rotated SACs."""
    sel_a = sac_filled[mask]
    corrs = []
    for angle in _ROT_ANGLES_90:
        rot = rotate(sac_filled, angle, reshape=False, order=1, mode="constant", cval=0.0)
        sel_b = rot[mask]
        valid = np.isfinite(sel_a) & np.isfinite(sel_b)
        if valid.sum() < 2:
            corrs.append(np.nan)
        else:
            corrs.append(np.corrcoef(sel_a[valid], sel_b[valid])[0, 1])
    # np.fmax ignores a NaN in the 45/135 pair, like MATLAB max().
    return corrs[0] - np.fmax(corrs[1], corrs[2])


def square_gridness(sac):
    """Square (4-fold) gridness of a SAC; the gridness of ``sacProps90deg.m``.

    For grids with 4-fold rather than 6-fold symmetry: the four peaks closest to the centre
    (same peak convention as :func:`multigridness`, ``sac_peaks(sac, n_closest=5)``) define
    the fields, and the score is corr(90 deg) - max(corr(45 deg), corr(135 deg)) of the SAC
    with rotated copies of itself over a disc reaching the outer edge of those fields,
    centre field excluded.  NaN if no peak or only the central peak is found.  Moved here
    from the lab's general library (``square_grid_props``); outputs unchanged.
    """
    peaks = sac_peaks(sac, n_closest=5)
    if peaks is None or len(peaks["label_ids"]) < 2:
        return float("nan")
    filled = peaks["filled"]
    field = peak_fields(filled, peaks)
    cy, cx = peaks["central"]
    yy, xx = np.mgrid[1 : filled.shape[0] + 1, 1 : filled.shape[1] + 1]
    centre_radi = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    max_allow = int(np.min(np.floor(np.array(filled.shape) / 2.0)))
    central_id = peaks["label_ids"][0]
    outer = 0.0
    for pid in peaks["label_ids"]:
        m = field == pid
        if m.any():
            outer = max(outer, centre_radi[m].max())
    outer = min(outer, max_allow)
    mask = (centre_radi <= outer) & (field != central_id)
    return float(_rotational_gridness_90(filled, mask))


_sac_peaks = sac_peaks
_peak_fields = peak_fields
_rotational_gridness = rotational_gridness
