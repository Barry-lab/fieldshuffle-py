"""Spatial autocorrelogram: port of ``xPearson.m`` ('full' mode)."""
from __future__ import annotations

import numpy as np
from scipy.signal import convolve2d, fftconvolve


def _filter2_full(b, x, method):
    """MATLAB ``filter2(b, x, 'full') == conv2(x, rot90(b,2), 'full')``."""
    k = np.rot90(b, 2)
    if method == "direct":
        return convolve2d(x, k, mode="full")
    if method == "fft":
        return fftconvolve(x, k, mode="full")
    raise ValueError(f"unknown method {method!r}")


def xpearson(seq1, seq2=None, method="direct", return_nbins=False):
    """Pearson correlation of two 2-D arrays at all lags (``xPearson(seq1[, seq2])``).

    NaNs are ignored (they do not contribute to the per-lag bin count).  Output size
    is ``size(seq1)+size(seq2)-1``.

    Quirks reproduced exactly:
      * the per-lag standard deviation is ``(E[x^2]-E[x]^2)^0.5``; when that argument is
        negative (round-off) MATLAB's ``.^0.5`` returns a complex number, so we use a
        complex sqrt whenever *any* element of the array is negative (as MATLAB does
        array-wise), form the product of the two std arrays in complex arithmetic
        and finally take ``real()`` of the coefficient;
      * division by zero follows IEEE (Inf/NaN), no warnings.

    ``method='direct'`` uses ``scipy.signal.convolve2d`` (equivalent of MATLAB's
    ``filter2``); ``'fft'`` uses FFT convolution and rounds the pure bin counts to
    integers (a fast approximation, see tests for the size of the difference).
    """
    seq1 = np.asarray(seq1, dtype=float)
    seq2 = seq1 if seq2 is None else np.asarray(seq2, dtype=float)
    ones1 = (~np.isnan(seq1)).astype(float)
    ones2 = (~np.isnan(seq2)).astype(float)
    s1 = np.where(np.isnan(seq1), 0.0, seq1)
    s2 = np.where(np.isnan(seq2), 0.0, seq2)
    s1sq = s1 * s1
    s2sq = s2 * s2

    f = lambda b, x: _filter2_full(b, x, method)  # noqa: E731
    s1xs2 = f(s1, s2)
    sum1 = f(s1, ones2)
    sum2 = f(ones1, s2)
    sum1sq = f(s1sq, ones2)
    sum2sq = f(ones1, s2sq)
    nbins = f(ones1, ones2)
    if method == "fft":
        nbins = np.round(nbins)
    nbins_sq = nbins**2

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        v1 = sum1sq / nbins - sum1**2 / nbins_sq
        v2 = sum2sq / nbins - sum2**2 / nbins_sq
        covar = s1xs2 / nbins - (sum1 * sum2) / nbins_sq
        if (v1 < 0).any() or (v2 < 0).any():
            std1 = np.sqrt(v1.astype(complex))
            std2 = np.sqrt(v2.astype(complex))
            # MATLAB complex multiply/divide; Inf handled as in IEEE complex arithmetic
            prod = std1 * std2
            coef = (covar.astype(complex) / prod).real
        else:
            coef = covar / (np.sqrt(v1) * np.sqrt(v2))
    if return_nbins:
        return coef, nbins
    return coef
