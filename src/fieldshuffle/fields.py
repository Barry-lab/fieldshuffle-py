"""Field segmentation: ``fs_fixWatershed.m``, ``fs_binMembLoc.m`` and the preparation
part of ``fs_masterAnalysis.m``."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ._util import from_f, nanmax_first, to_f
from .imgproc import watershed_matlab
from .smoothing import make_smooth_ratemap


@dataclass
class Field:
    """One entry of MATLAB's ``fldBinLoc`` cell array.

    ``peak`` is the 0-based column-major linear index of the field peak; ``other`` the
    0-based column-major indices of the remaining bins (ascending); ``theta``/``r`` are
    the polar coordinates of those bins relative to the peak computed as
    ``cart2pol(dJ, -dI)`` (theta in (-pi, pi]).
    """

    label: int
    peak: int
    other: np.ndarray
    theta: np.ndarray
    r: np.ndarray

    @property
    def n_other(self) -> int:
        return int(self.other.size)


@dataclass
class FieldSegmentation:
    shape: tuple
    ws_rm: np.ndarray
    ws_al: np.ndarray
    fields: list = field(default_factory=list)
    static_bin: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    rm_gaus: np.ndarray | None = None


def fix_watershed(rm, ws_al):
    """Port of ``fs_fixWatershed.m``: give every ridge bin (label 0) the label of the
    4-neighbour with the most similar rate.

    Candidates are the 4-neighbours whose ORIGINAL label is > 0 (the update is not
    progressive).  Ties go to the first neighbour in COLUMN-MAJOR linear-index order,
    i.e. left, up, down, right.  If a ridge bin has no candidate (all differences NaN)
    MATLAB's ``min`` returns index 1 and the bin receives ``wsAl(1,1)`` (possibly 0).
    """
    rm = np.asarray(rm, dtype=float)
    ws_al = np.asarray(ws_al)
    ny, nx = ws_al.shape
    new = ws_al.copy()
    ri, ci = np.nonzero(ws_al.T == 0)  # ci=row index, ri=col index (column-major order)
    # np.nonzero of the transposed array walks columns first => column-major
    for j, i in zip(ri.tolist(), ci.tolist()):
        best = np.inf
        lab = ws_al[0, 0]  # MATLAB minInd==1 fallback
        for di, dj in ((0, -1), (-1, 0), (1, 0), (0, 1)):  # column-major order of neighbours
            ii, jj = i + di, j + dj
            if 0 <= ii < ny and 0 <= jj < nx and ws_al[ii, jj] > 0:
                d = abs(rm[i, j] - rm[ii, jj])
                if np.isnan(d):
                    continue
                if d < best:
                    best = d
                    lab = ws_al[ii, jj]
        new[i, j] = lab
    return new


def bin_memb_loc(ws_al, rm):
    """Port of ``fs_binMembLoc.m``.  Fields are ordered by ``unique(wsAl)`` (so a field
    with label 0 comes first if ridge bins remain)."""
    ws_al = np.asarray(ws_al)
    rm = np.asarray(rm, dtype=float)
    ny, nx = rm.shape
    labels = np.unique(ws_al)
    rm_f = to_f(rm)
    al_f = to_f(ws_al)
    fields = []
    for lab in labels:
        mask = al_f == lab
        tmp = np.where(mask, rm_f, np.nan)
        _, peak = nanmax_first(tmp)
        idx = np.flatnonzero(mask)
        other = idx[idx != peak]
        pi, pj = peak % ny, peak // ny
        oi, oj = other % ny, other // ny
        d_i = (oi - pi).astype(float)
        d_j = (oj - pj).astype(float)
        theta = np.arctan2(-d_i, d_j)
        r = np.sqrt(d_i * d_i + d_j * d_j)
        fields.append(Field(int(lab), int(peak), other, theta, r))
    return fields


def segment_fields(bin_pos, bin_spk, sigma=3.0, ws_method="meyer", shift_negative=False):
    """Preparation for the field shuffle exactly as in ``fs_masterAnalysis.m``:
    gaussian (sigma=3) ratemap, unvisited bins set to 0, ``watershed(-rm)``,
    ``fs_fixWatershed``, ``fs_binMembLoc``; ``static_bin`` = ``find(binXY==0)``.
    ``ws_method``: 'meyer' (default) or 'skimage' (see :func:`watershed_matlab`).
    ``shift_negative``: optional (default False = literal MATLAB) handling of negative rates, see code."""
    bin_pos = np.asarray(bin_pos, dtype=float)
    if shift_negative:
        # Faithful MATLAB assumes rates >= 0 (unvisited bins are set to 0 before watershed(-rm)).
        # For signed activity (tanh / linear units) segment on num - m*occ with m the minimum
        # raw visited rate: after smoothing this is exactly rm - m >= 0 (a weighted average).
        bs = np.asarray(bin_spk, dtype=float)
        vis = bin_pos > 0
        if vis.any():
            m = float(np.min(bs[vis] / bin_pos[vis]))
            if m < 0:
                bin_spk = bs - m * bin_pos
    rm_gaus, _, _ = make_smooth_ratemap(bin_pos, bin_spk, sigma, "gaus", "norm")
    ws_rm = rm_gaus.copy()
    ws_rm[bin_pos == 0] = 0.0
    ws_al = watershed_matlab(-ws_rm, method=ws_method)
    ws_al = fix_watershed(ws_rm, ws_al)
    flds = bin_memb_loc(ws_al, ws_rm)
    static = np.flatnonzero(to_f(bin_pos) == 0)
    return FieldSegmentation(bin_pos.shape, ws_rm, ws_al, flds, static, rm_gaus)
