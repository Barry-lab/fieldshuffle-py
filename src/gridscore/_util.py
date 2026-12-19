"""Small helpers replicating MATLAB primitives."""
from __future__ import annotations

import numpy as np


def matlab_round(x):
    """MATLAB ``round``: half away from zero."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def to_f(a):
    """Column-major flatten (MATLAB ``a(:)``)."""
    return np.asarray(a).ravel(order="F")


def from_f(v, shape):
    """Inverse of :func:`to_f`."""
    return np.asarray(v).reshape(shape, order="F")


def nanmax_first(a):
    """MATLAB ``[m,i]=max(a(:))`` for a column-major flattened array.

    NaN is ignored; if everything is NaN the result is (NaN, 0).  Returns the FIRST index.
    """
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return np.nan, -1
    nan = np.isnan(a)
    if nan.all():
        return np.nan, 0
    b = np.where(nan, -np.inf, a)
    i = int(np.argmax(b))  # argmax returns first occurrence
    return float(a[i]), i


def nanmin_first(a):
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return np.nan, -1
    nan = np.isnan(a)
    if nan.all():
        return np.nan, 0
    b = np.where(nan, np.inf, a)
    i = int(np.argmin(b))
    return float(a[i]), i


def nan_max(*vals):
    """MATLAB ``max`` over scalars: ignores NaN, NaN only if all NaN."""
    v = np.array(vals, dtype=float)
    return float(np.nan) if np.isnan(v).all() else float(np.nanmax(v))


def nan_min(*vals):
    v = np.array(vals, dtype=float)
    return float(np.nan) if np.isnan(v).all() else float(np.nanmin(v))


def prctile(x, p, axis=-1):
    """MATLAB ``prctile`` (Hazen definition, NaN ignored)."""
    x = np.asarray(x, dtype=float)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanpercentile(x, p, axis=axis, method="hazen")
