"""Time-shift (circular-shift) shuffles of activity relative to position.

A time-shift shuffle keeps each unit's activity train intact but moves it, as a
circular shift, relative to the animal's trajectory.  The shift is applied
independently per unit and *within each recording stream* (session / trajectory;
``stream`` is an integer id per time step, each stream a contiguous block), by at
least ``min_shift`` samples and at most ``n - min_shift`` (``n`` = stream length).
Rate maps of the shuffled activity give a null distribution for any map statistic.

Contents
--------
:func:`shift_index`     (T, N) gather index for the shuffle (reference implementation).
:func:`shift_shuffle`   the shuffled activity itself, without the (T, N) int64 index.
:class:`ShiftShuffler`  shuffles straight to rate-map / head-direction numerators.
:data:`time_shift_spikes`  spike-train variant (MATLAB-faithful rotation of spike
                        position indices), re-exported from :mod:`gridscore.master`.

Bit-identity guarantees
-----------------------
* ``shift_shuffle(act, stream, rng, n)`` equals
  ``np.take_along_axis(act, shift_index(stream, rng, n), 0)`` exactly and consumes the
  random generator identically (one ``rng.integers(min_shift, max(n_s - min_shift,
  min_shift + 1), size=n)`` call per stream, streams in ``np.unique`` order).
* ``ShiftShuffler.draw`` consumes the generator like ``shift_index``; ``.nums`` equals
  the plain one-hot product ``onehot(bins).T @ shuffled_activity`` bit for bit, provided
  ``EXACT_MATVEC`` is True (scipy's private ``csr_matvecs`` kernel is available).  Without
  it a public sparse product is used, which may differ in the last bits.
"""
import numpy as np
import scipy.sparse as sp
from numpy.lib.stride_tricks import sliding_window_view

from .master import time_shuffle_spk_pos as time_shift_spikes

try:  # private scipy kernel: gives the same summation order as ``M.T @ A``
    from scipy.sparse._sparsetools import csr_matvecs as _csr_matvecs
    EXACT_MATVEC = True
except ImportError:  # pragma: no cover - depends on the scipy version
    _csr_matvecs = None
    EXACT_MATVEC = False

__all__ = ["shift_index", "shift_shuffle", "ShiftShuffler", "time_shift_spikes", "EXACT_MATVEC"]


def shift_index(stream, rng, n, min_shift=20):
    """(T, n) gather index: independent circular time shift (>= min_shift steps) per column and per stream."""
    T = len(stream); idx = np.empty((T, n), np.int64)
    for s in np.unique(stream):
        ix = np.where(stream == s)[0]; ns = len(ix)
        k = rng.integers(min_shift, max(ns - min_shift, min_shift + 1), size=n)
        idx[ix] = ix[(np.arange(ns)[:, None] + k[None]) % ns]
    return idx


def shift_shuffle(act, stream, rng, n, min_shift=20):
    """``np.take_along_axis(act, shift_index(stream, rng, n, min_shift), 0)`` without the (T, n) int64 index.

    ``act`` is (T, n): one column per shuffled draw.  Same rng consumption and bit-identical output.
    """
    out = np.empty((len(stream), n), act.dtype); base = {}
    for s in np.unique(stream):
        ix = np.where(stream == s)[0]; ns = len(ix)
        k = rng.integers(min_shift, max(ns - min_shift, min_shift + 1), size=n)
        sub = np.asarray(act[ix]); sub2 = np.concatenate([sub, sub]).ravel()          # (2*ns*n,)
        if ns not in base:
            base[ns] = np.arange(ns, dtype=np.int32)[:, None] * np.int32(n) + np.arange(n, dtype=np.int32)[None]
        flat = base[ns] + (k.astype(np.int32) * np.int32(n))[None]
        out[ix] = sub2.take(flat)
    return out


def _onehot(idx, ncol):
    """(T, ncol) one-hot CSR matrix of integer bin indices."""
    T = len(idx)
    return sp.csr_matrix((np.ones(T), (np.arange(T), idx)), shape=(T, ncol))


def _onehot_blocks(bins, nbin, slices):
    """Per stream: (indptr, indices, data) of the (nbin x n_s) one-hot; rows = bins, column indices ascending (time order)."""
    out = []
    for sl in slices:
        b = bins[sl]; order = np.argsort(b, kind='stable').astype(np.int32)
        indptr = np.concatenate([[0], np.cumsum(np.bincount(b, minlength=nbin))]).astype(np.int32)
        out.append((indptr, order, np.ones(len(b))))
    return out


class ShiftShuffler:
    """Time-shift shuffles straight to rate-map and head-direction numerators.

    Equivalent to shuffling the activity with :func:`shift_index` and multiplying by the
    transposed one-hot position (head-direction) matrix, but without ever forming the
    shuffled (T, N) activity: the activity is kept per stream as a doubled, transposed
    float32 block, so the circularly shifted column of a unit is a contiguous slice.  The
    product is accumulated stream by stream into one float64 output in ascending global
    time order, so each bin sum adds the same float64 terms in the same order as
    ``onehot.T @ A`` (bit-identical when ``EXACT_MATVEC``).

    Parameters
    ----------
    act : (T, N) activity (converted to float32, as float32 data is what is shifted).
    stream : (T,) integer stream ids.  Requires one contiguous block per id, ascending;
        otherwise ``.ok`` is False and the object cannot be used (use :func:`shift_shuffle`).
    min_shift : minimum shift in samples.
    pos_bins : (T,) integer flat position-bin index in ``[0, nbin)``.
    nbin : number of position bins.
    hd : optional (T,) heading in radians (-pi..pi) for head-direction numerators, ``nb_hd`` bins.
    """

    def __init__(self, act, stream, min_shift, pos_bins, nbin, hd=None, nb_hd=60):
        stream = np.asarray(stream); T = len(stream)
        self.ids = np.unique(stream); ch = np.flatnonzero(np.diff(stream)) + 1
        starts = np.concatenate([[0], ch]); ends = np.concatenate([ch, [T]])
        self.ok = len(starts) == len(self.ids) and np.array_equal(stream[starts], self.ids)
        if not self.ok:
            return
        self.sl = [slice(int(a), int(b)) for a, b in zip(starts, ends)]; self.min_shift = min_shift; self.nbin = nbin
        act = np.asarray(act, np.float32)
        self.D = [np.ascontiguousarray(np.concatenate([act[s], act[s]]).T) for s in self.sl]      # (N, 2n) float32 each
        self.Bp = _onehot_blocks(np.asarray(pos_bins), nbin, self.sl)
        self.Bh = None
        if hd is not None:
            b = np.clip(((hd + np.pi) / (2 * np.pi) * nb_hd).astype(int), 0, nb_hd - 1)
            self.Bh = _onehot_blocks(b, nb_hd, self.sl); self.nb_hd = nb_hd
            self.hd_occ = np.asarray(_onehot(b, nb_hd).T.tocsr().sum(1)).ravel()              # head-direction occupancy

    def draw(self, rng, ncols):
        """Random shifts, one array of ``ncols`` per stream; same rng consumption as ``shift_index(stream, rng, ncols, min_shift)``."""
        return [rng.integers(self.min_shift, max((s.stop - s.start) - self.min_shift, self.min_shift + 1), size=ncols)
                for s in self.sl]

    @staticmethod
    def _matvecs(nrow, ncol_t, nvec, blk, X, Y):
        """Y (nrow, nvec) += onehot-block (nrow x ncol_t) @ X (ncol_t, nvec)."""
        ip, ix, dd = blk
        if EXACT_MATVEC:
            _csr_matvecs(nrow, ncol_t, nvec, ip, ix, dd, X.ravel(), Y.ravel())
        else:  # public-API fallback; summation order may differ in the last bits
            Y += sp.csr_matrix((dd, ix, ip), shape=(nrow, ncol_t)) @ X

    def nums(self, ks, cols, hd_cols=None):
        """Numerators of the shuffled rate maps.

        ks : output of :meth:`draw`.  cols : unit columns of ``act`` (``len(cols) == len(ks[i])``).
        hd_cols : positions within ``cols`` for which head-direction numerators are wanted.
        Returns ``(num_pos (nbin, len(cols)) float64, num_hd (nb_hd, len(hd_cols)) float64 or None)``.
        """
        cols = np.asarray(cols); nc = len(cols); Yp = np.zeros((self.nbin, nc)); Yh = None
        if hd_cols is not None and len(hd_cols):
            hd_cols = np.asarray(hd_cols); Yh = np.zeros((self.nb_hd, len(hd_cols)))
        for i, s in enumerate(self.sl):
            n = s.stop - s.start; W = sliding_window_view(self.D[i], n, axis=1)
            X = np.empty((n, nc)); X.T[...] = W[cols, ks[i]]                                    # (n, nc) float64, C-order
            self._matvecs(self.nbin, n, nc, self.Bp[i], X, Yp)
            if Yh is not None:
                Xh = np.ascontiguousarray(X[:, hd_cols])
                self._matvecs(self.nb_hd, n, len(hd_cols), self.Bh[i], Xh, Yh)
        return Yp, Yh
