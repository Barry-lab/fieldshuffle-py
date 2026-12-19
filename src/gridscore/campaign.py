"""Generic API for applying the field shuffle to non-spike data (e.g. occupancy / numerator
maps of an imaging or firing-rate pipeline): only the permutations are produced, the caller
re-smooths with its own pipeline."""
from __future__ import annotations

import numpy as np

from ._util import from_f
from .fields import segment_fields
from .shuffle import FieldShuffleError, ShufflePlan, draw_shuffle


class FieldShuffler:
    """Field-shuffle permutations for a cell.

    Parameters
    ----------
    occ_raw : (ny, nx) occupancy (dwell) map; bins with ``occ_raw == 0`` (or non-finite) are
        *static* (unvisited): they never move and are never used as sources/targets.
    num : (ny, nx) numerator map (spike count / summed activity) used, together with
        ``occ_raw``, for the field segmentation (MATLAB ``make_smooth_ratemap`` gaussian of
        ``seg_sigma_bins`` bins -> watershed -> ``fs_fixWatershed`` -> ``fs_binMembLoc``).
    order : ``'C'`` or ``'F'``: flat order of the returned indices (and of the arrays the
        caller will index: ``occ_raw.ravel(order)[idx]``).
    Signed activity (tanh/linear units): the segmentation is done on ``num - m*occ`` with
    ``m = min(num/occ)`` over visited bins when ``m < 0`` (see :func:`segment_fields`), so
    unvisited bins never form a spurious maximum.

    on_error : ``'identity'`` (default) -> a shuffle that would raise (degenerate
        segmentation, e.g. a field peak that is an unvisited bin) returns the identity
        permutation and is counted in ``n_errors``; ``'raise'`` re-raises
        :class:`FieldShuffleError`.
    """

    def __init__(self, occ_raw, num, seg_sigma_bins=3.0, order="C", on_error="identity", fix_reflection=False):
        if order not in ("C", "F"):
            raise ValueError("order must be 'C' or 'F'")
        if on_error not in ("identity", "raise"):
            raise ValueError("on_error must be 'identity' or 'raise'")
        occ = np.asarray(occ_raw, dtype=float)
        num = np.asarray(num, dtype=float)
        if occ.shape != num.shape or occ.ndim != 2:
            raise ValueError("occ_raw and num must be 2-D arrays of the same shape")
        occ = np.where(np.isfinite(occ), occ, 0.0)
        num = np.where(np.isfinite(num), num, 0.0)
        self.shape = occ.shape
        self.order = order
        self.on_error = on_error
        self.seg = segment_fields(occ, num, seg_sigma_bins, shift_negative=True)
        self.plan = ShufflePlan(self.seg.shape, self.seg.fields, self.seg.static_bin, fix_reflection)
        self.n_errors = 0  # shuffles replaced by the identity (on_error='identity'), cumulative
        self.n_shuffles = 0  # shuffles requested, cumulative
        ny, nx = self.shape
        # F flat index -> flat index in the requested order
        k = np.arange(ny * nx)
        i, j = k % ny, k // ny
        self._f2o = k if order == "F" else i * nx + j

    @property
    def error_fraction(self):
        """Fraction of requested shuffles that degraded to the identity permutation."""
        return self.n_errors / max(self.n_shuffles, 1)

    @property
    def n_fields(self):
        return len(self.seg.fields)

    @property
    def static_index(self):
        """Indices (in the requested order) of the bins that never move."""
        return np.sort(self._f2o[self.seg.static_bin])

    def indices(self, rng, n):
        """(n, ny*nx) int array of SOURCE indices: ``arr.ravel(order)[idx[m]]`` is shuffle ``m``
        of ``arr`` (same permutation for occupancy and numerator)."""
        rng = np.random.default_rng(rng)
        out = np.empty((n, self.plan.n_all), dtype=np.int64)
        for m in range(n):
            self.n_shuffles += 1
            d = draw_shuffle(rng, self.plan.n_field, self.plan.n_movable)
            try:
                f = self.plan.shuffle(d)
            except FieldShuffleError:
                if self.on_error == "raise":
                    raise
                self.n_errors += 1
                f = np.arange(self.plan.n_all)
            row = np.empty(self.plan.n_all, dtype=np.int64)
            row[self._f2o] = self._f2o[f]
            out[m] = row
        return out

    def apply(self, arr, idx_row):
        """Shuffled copy of a 2-D array for one row of :meth:`indices`."""
        arr = np.asarray(arr)
        return arr.ravel(order=self.order)[idx_row].reshape(arr.shape, order=self.order)
