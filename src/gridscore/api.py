"""One entry point for every gridness definition, and for the autocorrelogram.

``gridscore.gridness(x, method=...)`` scores a spatial autocorrelogram (SAC) or a rate map
with any of the gridness definitions the lab uses.  Each method is a thin call into the
module that implements it; no number is computed differently from that module.

==========================  ======================================================================
method                      definition (implementation)
==========================  ======================================================================
``"standard"`` (default)    Sargolini-style gridness of fs_fastGridness.m, as used in Barry &
                            Burgess (2017): disc to the outer edge of the six central fields,
                            centre removed (:func:`gridscore.fs_gridness.fast_gridness`).
                            The literature threshold 0.3 refers to this kind of score.
``"expanding"``             fs_fastGridness.m expanding gridness (Langston et al. 2011): max over
                            growing annuli from the first minimum of the radial profile.
``"brandon"``               standard gridness after Brandon et al.'s (2011) ellipse correction
                            (best of the two corrected SACs; brandonRegEcc.m).
``"brandon_expanding"``     expanding gridness after the ellipse correction.
``"multigridness"``         standard gridness of multiGridness.m (Killian-style peaks and
                            continuous radius; :mod:`gridscore.multigridness`).
``"multigridness_expanding"``  multiGridness.m expanding gridness (inner radius = half the mean
                            peak distance).  Not interchangeable with ``"expanding"``.
``"square"``                4-fold (square-grid) gridness of sacProps90deg.m: corr(90) minus
                            max(corr(45), corr(135)) over the four closest peaks' fields
                            (:func:`gridscore.multigridness.square_gridness`).
``"max_over_radii"``        max over outer radii R (step ``step``) of the annulus [r0, R]
                            gridness (:mod:`gridscore.maxradii`); close to ``"expanding"``.
==========================  ======================================================================

Standard and expanding-type scores differ systematically (expanding-type scores are higher,
also on noise and place maps), so a fixed threshold such as 0.3 is only meaningful for
``"standard"``; for the others compare with a shuffle null computed with the same method.
"""
from __future__ import annotations

import numpy as np

__all__ = ["METHODS", "gridness", "autocorrelogram"]

METHODS = (
    "standard",
    "expanding",
    "brandon",
    "brandon_expanding",
    "multigridness",
    "multigridness_expanding",
    "square",
    "max_over_radii",
)
_FS = {"standard": 0, "brandon": 1, "expanding": 2, "brandon_expanding": 3}  # gridness4 order


def autocorrelogram(x, method="direct"):
    """Spatial autocorrelogram (MATLAB ``xPearson``) of one rate map or a stack.

    ``x``: (ny, nx) rate map, or (N, ny, nx) stack; NaN marks unvisited bins.  Returns an
    array of shape (2ny-1, 2nx-1) (or (N, 2ny-1, 2nx-1)).  ``method``: ``"direct"`` (the
    faithful arithmetic, :func:`gridscore.sac.xpearson`) or ``"fft"`` (batched FFT,
    :func:`gridscore.fast.xpearson_auto_batch`, equal to direct to ~1e-12 with a direct
    fallback for ill-conditioned maps).
    """
    from .fast import xpearson_auto_batch
    from .sac import xpearson

    a = np.asarray(x, dtype=float)
    if method not in ("direct", "fft"):
        raise ValueError("method must be 'direct' or 'fft'")
    if a.ndim == 2:
        return xpearson(a) if method == "direct" else xpearson_auto_batch(a[None], "fft")[0]
    if a.ndim == 3:
        return xpearson_auto_batch(a, method)
    raise ValueError("x must be 2-D (one map) or 3-D (a stack of maps)")


def gridness(x, method="standard", *, input="sac", backend="auto", legacy_peaks=False, step=2):
    """Gridness of a spatial autocorrelogram (default) or of a rate map.

    Parameters
    ----------
    x : array
        One SAC / rate map (2-D) or a stack of them (3-D, same size).
    method : str
        One of :data:`METHODS` (see the module docstring); default ``"standard"``.
    input : ``"sac"`` (default) or ``"ratemap"``
        What ``x`` is.  For ``"ratemap"`` the SAC is computed first: with
        :func:`autocorrelogram` for the fs_fastGridness, multiGridness and square methods, and with
        the max-over-radii module's own FFT autocorrelogram (lags with < 20 overlapping bins
        set to 0) for ``"max_over_radii"``.
    backend : ``"auto"``, ``"faithful"`` or ``"fast"``
        Only for the four fs_fastGridness methods.  ``"faithful"`` is the literal MATLAB
        port, one map at a time (reproduces the stored MATLAB values to < 1e-10);
        ``"fast"`` is the batched implementation (FFT autocorrelogram, cached rotation
        operators), equal to faithful to ~1e-12 for standard/expanding; Brandon scores can
        differ on a few maps because the ellipse fit makes discrete choices that tiny
        round-off can flip.  ``"auto"``: faithful for one map, fast for a stack.
    legacy_peaks : bool
        fs_fastGridness methods only: the peak rule before the 2017 fix (non-positive
        regional maxima allowed), needed to reproduce values from before that change.
    step : int
        ``"max_over_radii"`` only: spacing of the outer radii (2 = validated default).

    Returns
    -------
    float for one map, float64 array (N,) for a stack.  NaN where the score is undefined
    (e.g. no peaks, flat map).
    """
    if method not in METHODS:
        raise ValueError("unknown method %r; choose one of %s" % (method, ", ".join(METHODS)))
    if input not in ("sac", "ratemap"):
        raise ValueError("input must be 'sac' or 'ratemap'")
    if backend not in ("auto", "faithful", "fast"):
        raise ValueError("backend must be 'auto', 'faithful' or 'fast'")
    a = np.asarray(x, dtype=float)
    if a.ndim not in (2, 3):
        raise ValueError("x must be 2-D (one map) or 3-D (a stack of maps)")
    single = a.ndim == 2
    stack = a[None] if single else a

    if method == "max_over_radii":
        from .maxradii import max_over_radii, max_over_radii_from_sac

        g = (max_over_radii(stack, step=step) if input == "ratemap" else max_over_radii_from_sac(stack, step=step))[0]
        return float(g[0]) if single else np.asarray(g, dtype=float)

    if method in ("multigridness", "multigridness_expanding"):
        from .multigridness import multigridness

        k = 0 if method == "multigridness" else 1
        sacs = [autocorrelogram(m) for m in stack] if input == "ratemap" else stack
        g = np.array([multigridness(s)[k] for s in sacs], dtype=float)
        return float(g[0]) if single else g

    if method == "square":
        from .multigridness import square_gridness

        sacs = [autocorrelogram(m) for m in stack] if input == "ratemap" else stack
        g = np.array([square_gridness(s) for s in sacs], dtype=float)
        return float(g[0]) if single else g

    # fs_fastGridness family
    if backend == "auto":
        backend = "faithful" if single else "fast"
    if backend == "faithful":
        from .fs_gridness import brandon_gridness, fast_gridness

        out = []
        for m in stack:
            s = autocorrelogram(m, "direct") if input == "ratemap" else m
            if method in ("standard", "expanding"):
                v = fast_gridness(s, legacy_peaks)[0 if method == "standard" else 1]
            else:
                v = brandon_gridness(s, legacy_peaks)[0 if method == "brandon" else 1]
            out.append(v)
        g = np.array(out, dtype=float)
    else:
        from .fast import brandon_gridness_batch, fast_gridness_batch

        sacs = autocorrelogram(stack, "fft") if input == "ratemap" else stack
        if method in ("standard", "expanding"):
            g = fast_gridness_batch(sacs, legacy_peaks)[0 if method == "standard" else 1]
        else:
            g = brandon_gridness_batch(sacs, legacy_peaks)[0 if method == "brandon" else 1]
        g = np.asarray(g, dtype=float)
    return float(g[0]) if single else g
