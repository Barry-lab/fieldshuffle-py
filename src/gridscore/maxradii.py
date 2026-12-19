"""Max-over-radii gridness ("gridness60, best outer radius"), numpy + scipy only.

Definition
----------
For a rate map (NaN = unvisited bin):

1. Pearson autocorrelogram (SAC) of size ``(2*nb-1)**2``.  The correlation at lag
   tau uses only the bins visited in both the map and its shifted copy; lags with
   fewer than 20 overlapping bins (or a non-finite value) are set to 0.
2. ``r0`` = radius (in bins) of the central peak: the first bin of the radial
   profile (mean SAC in rings ``[k-0.5, k+0.5)``) that is negative, or the first
   local minimum, whichever comes first; at least 2, default 3 if neither exists.
3. For every outer radius ``R`` in ``range(5, c, step)`` (``c = nb-1``) take the
   annulus ``r0 <= r <= R``; correlate the SAC with its copies rotated about the
   centre by 60 and 120 degrees (take the min) and by 30, 90, 150 degrees (take the
   max): ``gridness(R) = min(r60, r120) - max(r30, r90, r150)``.  Only radii with
   ``r0 + 1 <= R - 2`` are valid (the annulus must be real).
4. The score is the maximum over valid ``R`` (NaN if there is none, or if the
   annulus has no variance).

Implementation (agrees with a naive float64 per-radius masked implementation to
~1e-12, and with the original float32 masked implementation to ~1e-6; see the tests)
--------------
* A batch of maps usually shares one NaN mask, so the overlap counts and the FFT of
  the mask are computed once; the sums needed for Pearson r are obtained with 2
  forward and 3 inverse real FFTs (sums over y use ``sy(tau) = sx(-tau)``).
* The SAC is point-symmetric, ``sac(tau) == sac(-tau)`` (also after bilinear
  rotation), and the Pearson r of an annulus is invariant to doubling all pixels,
  so only a canonical half plane inside the largest radius used (plus the
  bilinear halo needed by the rotations) is ever evaluated.
* The five rotations (bilinear interpolation, zero outside, about the centre
  pixel) are expressed as ONE sparse matrix (precomputed per map size) applied to
  the half-plane values.
* Annulus sums: pixels are sorted by radius and grouped into elementary radius
  classes ``[k-.5, k)``, ``{k}``, ``(k, k+.5)``; class sums come from
  ``np.add.reduceat`` and a short cumulative sum over ~150 classes, so every
  annulus ``[r0, R]`` costs two lookups instead of a pass over the image.
* Layout is (pixel, map) so every reduction is a contiguous row-add.

Public functions
----------------
:func:`max_over_radii`        rate maps -> (gridness, r0), the fast path.
:func:`autocorrelogram_fft`   full Pearson autocorrelogram of rate maps.
:func:`max_over_radii_from_sac`  same score from precomputed autocorrelograms.

Everything is float64.  ``step=2`` is the validated setting; ``step=1`` is
allowed but was not validated against any earlier implementation.
"""
import numpy as np
import scipy.fft as sfft
import scipy.sparse as sp

__all__ = ["max_over_radii", "autocorrelogram_fft", "max_over_radii_from_sac"]

_ANG = (60, 120, 30, 90, 150)
_CACHE = {}
_MIN_OVERLAP = 20


def _geom(nb):
    """Per-map-size geometry (half plane, rotation matrix, radius classes); cached."""
    if nb in _CACHE:
        return _CACHE[nb]
    s = 2 * nb - 1; c = s // 2; sf = sfft.next_fast_len(s, real=True)
    v, u = np.mgrid[-c:c + 1, -c:c + 1]; v = v.ravel(); u = u.ravel(); rr2 = u * u + v * v
    half = (v < 0) | ((v == 0) & (u >= 0))                      # canonical half plane incl. centre
    D = np.where(half & (rr2 < (c - .5) ** 2))[0]; D = D[np.argsort(rr2[D], kind='stable')]
    rD2 = rr2[D]
    f = np.floor(np.sqrt(rD2) + 1e-9).astype(int); f -= (f * f > rD2); f += ((f + 1) ** 2 <= rD2)   # exact integer floor(sqrt)
    sub = np.where(f * f == rD2, 0, np.where(rD2 <= f * f + f, 1, 2)); key = 3 * f + sub
    pk, start, ccount = np.unique(key, return_index=True, return_counts=True)   # present classes, sorted by key
    ccum = np.concatenate([[0], np.cumsum(ccount)])
    # rotations -> sparse W (5|D| x |Q|)
    uD, vD = u[D].astype(float), v[D].astype(float); rows, vals, ck = [], [], []
    for ia, a in enumerate(_ANG):
        t = np.deg2rad(a); xs = np.cos(t) * uD - np.sin(t) * vD; ys = np.sin(t) * uD + np.cos(t) * vD
        x0 = np.floor(xs).astype(int); y0 = np.floor(ys).astype(int); fx = xs - x0; fy = ys - y0
        for dy, dx, w in ((0, 0, (1 - fy) * (1 - fx)), (0, 1, (1 - fy) * fx), (1, 0, fy * (1 - fx)), (1, 1, fy * fx)):
            yy, xx = y0 + dy, x0 + dx
            assert (np.abs(yy) <= c).all() and (np.abs(xx) <= c).all()
            flip = (yy > 0) | ((yy == 0) & (xx < 0))            # map into the half plane via point symmetry
            cy = np.where(flip, -yy, yy); cx = np.where(flip, -xx, xx)
            rows.append(ia * len(D) + np.arange(len(D))); ck.append((cy + c) * s + (cx + c)); vals.append(w)
    ckall = np.concatenate(ck); Dkey = (v[D] + c) * s + (u[D] + c)
    extra = np.setdiff1d(np.unique(ckall), Dkey); Qkey = np.concatenate([Dkey, extra])   # D first, then halo
    order = np.argsort(Qkey); colsall = order[np.searchsorted(Qkey[order], ckall)]
    W = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), colsall)), shape=(len(_ANG) * len(D), len(Qkey)))
    qy, qx = Qkey // s - c, Qkey % s - c
    iq = (qy % sf) * sf + (qx % sf); iqm = ((-qy) % sf) * sf + ((-qx) % sf)   # flat index in the sf x sf FFT output, and of -tau
    ks = np.arange(c)
    G = dict(s=s, c=c, sf=sf, nD=len(D), nQ=len(Qkey), pk=pk, start=start, ccum=ccum, W=W, iq=iq, iqm=iqm,
             Dpix=D, Qkey=Qkey,
             ring_lo=np.searchsorted(pk, 3 * (ks - 1) + 2, 'left'), ring_hi=np.searchsorted(pk, 3 * ks + 1, 'right'))
    _CACHE[nb] = G
    return G


def _radii(G, step):
    """Outer radii and the class index just past each of them."""
    step = int(step)
    if step < 1:
        raise ValueError("step must be a positive integer")
    Rs = np.arange(5, G['c'], step)
    return Rs, np.searchsorted(G['pk'], 3 * Rs, 'right')


def _as_batch(a, what):
    """Return (float64 array (N, n, n), was_single)."""
    a = np.asarray(a, dtype=float)
    if a.ndim == 2:
        a = a[None]; single = True
    elif a.ndim == 3:
        single = False
    else:
        raise ValueError("%s must be 2-D (n, n) or 3-D (N, n, n), got %d-D" % (what, a.ndim))
    if a.shape[1] != a.shape[2]:
        raise ValueError("%s must be square, got %s" % (what, a.shape[1:]))
    return a, single


def _acorr_Q(rm, G):
    """Pearson autocorrelogram of rate maps (N, nb, nb) at the |Q| half-plane pixels -> (|Q|, N) float64."""
    N, nb, _ = rm.shape; sf = G['sf']
    m = ~np.isnan(rm); shared = bool((m == m[:1]).all())
    x = np.where(m, rm, 0.0)
    F = lambda a: sfft.rfft2(a, (sf, sf)); I = lambda A: sfft.irfft2(A, (sf, sf))
    Fx, Fxx = F(x), F(x * x); iq, iqm = G['iq'], G['iqm']
    if shared:   # one NaN mask for the whole batch: overlap counts and FFT(mask) computed once
        Fm = F(m[0].astype(float)); n = np.rint(I(Fm * np.conj(Fm)).ravel()[iq].astype(float))[:, None]
        take = lambda A: A.reshape(N, -1)
        sx = take(I(Fx * np.conj(Fm))); sxx = take(I(Fxx * np.conj(Fm)))
        Sx, Sy, Sxx, Syy = [a.astype(float) for a in (sx[:, iq].T, sx[:, iqm].T, sxx[:, iq].T, sxx[:, iqm].T)]
    else:        # a mask per map
        mm = m.astype(float); Fm = F(mm)
        n = np.rint(I(Fm * np.conj(Fm)).reshape(N, -1)[:, iq].T)   # integer overlap counts: rint makes the n<20 rule deterministic
        sx = I(Fx * np.conj(Fm)).reshape(N, -1); sxx = I(Fxx * np.conj(Fm)).reshape(N, -1)
        Sx, Sy, Sxx, Syy = sx[:, iq].T, sx[:, iqm].T, sxx[:, iq].T, sxx[:, iqm].T
    Sxy = I(Fx * np.conj(Fx)).reshape(N, -1)[:, iq].T.astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = (n * Sxy - Sx * Sy) / np.sqrt((n * Sxx - Sx ** 2) * (n * Syy - Sy ** 2))
    r[(np.broadcast_to(n, r.shape) < _MIN_OVERLAP) | ~np.isfinite(r)] = 0
    return np.ascontiguousarray(r)


def _r0_from_rad(rad):
    """r0 from radial profiles (N, c): first negative bin or first local minimum; >= 2, default 3."""
    neg = rad < 0; has_b = neg.any(1); b0 = np.where(has_b, neg.argmax(1), 10 ** 9)
    mnm = (rad[:, 1:-1] < rad[:, :-2]) & (rad[:, 1:-1] <= rad[:, 2:])
    has_m = mnm.any(1); m0 = np.where(has_m, mnm.argmax(1) + 1, 10 ** 9)
    cand = np.minimum(b0, m0)
    return np.maximum(2, np.where(cand >= 10 ** 9, 3, cand)).astype(int)


def _score_Q(rQ, G, Rs, hi):
    """Downstream maths shared by all entry points. rQ (|Q|, N) = SAC at the half-plane pixels -> (g (N,), r0 (N,))."""
    N = rQ.shape[1]; nD = G['nD']; pk, st, ccum = G['pk'], G['start'], G['ccum']
    a = rQ[:nD]
    cumr = lambda v: np.concatenate([np.zeros((1, N)), np.cumsum(np.add.reduceat(v, st, axis=0), 0)], 0)   # (Kp+1, N)
    Ca = cumr(a)
    rad = ((Ca[G['ring_hi']] - Ca[G['ring_lo']]) / (ccum[G['ring_hi']] - ccum[G['ring_lo']])[:, None]).T
    r0 = _r0_from_rad(rad)
    if len(Rs) == 0:
        return np.full(N, np.nan), r0
    b = (G['W'] @ rQ).reshape(len(_ANG), nD, N)
    lo = np.searchsorted(pk, 3 * r0, 'left'); ar = np.arange(N)
    cnt = (ccum[hi][:, None] - ccum[lo][None]).astype(float)                                   # (nR, N)
    valid = ((r0[None] + 1) <= (Rs[:, None] - 2))
    S = lambda v: (lambda C: C[hi] - C[lo, ar][None])(cumr(v))
    Sa = Ca[hi] - Ca[lo, ar][None]; Saa = S(a * a); am = Sa / cnt; va = Saa - cnt * am ** 2; cs = []
    for k in range(len(_ANG)):
        bk = b[k]; Sb = S(bk); Sbb = S(bk * bk); Sab = S(a * bk); bm = Sb / cnt; vb = Sbb - cnt * bm ** 2; cov = Sab - cnt * am * bm
        with np.errstate(divide='ignore', invalid='ignore'):
            cs.append(np.where((va > .5e-9) & (vb > .5e-9), cov / np.sqrt(va * vb), np.nan))   # no-variance annulus -> NaN
    g = np.where(valid, np.minimum(cs[0], cs[1]) - np.max(cs[2:], 0), np.nan).T               # (N, nR)
    gm = np.nan_to_num(g, nan=-9); j = gm.argmax(1); best = gm[ar, j]; best = np.where(best > -2.0, best, np.nan)
    best = np.where(np.isnan(g[ar, j]), np.nan, best)
    return best, r0


def _finish(g, r0, single):
    return (float(g[0]), int(r0[0])) if single else (g, r0)


def max_over_radii(maps, step=2, chunk=64):
    """Max-over-radii gridness of rate maps.

    Parameters
    ----------
    maps : (N, nb, nb) array or a single (nb, nb) rate map; NaN marks unvisited bins.
    step : spacing of the outer radii ``R in range(5, nb-1, step)``.  ``step=2`` is the
        validated setting; ``step=1`` is allowed but was not validated against any
        earlier implementation.
    chunk : maps processed per batch (memory only; results can change by ~1e-15 because
        batched FFTs are not bit-reproducible across batch sizes).

    Returns
    -------
    (g, r0) : float64 (N,) and int (N,) arrays, or a float and an int for a single map.
        ``g`` is NaN where no valid radius / no variance exists.
    """
    rm, single = _as_batch(maps, "maps")
    G = _geom(rm.shape[1]); Rs, hi = _radii(G, step)
    out, r0s = [], []
    for i in range(0, len(rm), chunk):
        g, r0 = _score_Q(_acorr_Q(rm[i:i + chunk], G), G, Rs, hi)
        out.append(g); r0s.append(r0)
    if not out:
        return _finish(np.empty(0), np.empty(0, int), single)
    return _finish(np.concatenate(out), np.concatenate(r0s), single)


def autocorrelogram_fft(maps, min_overlap=20):
    """Full Pearson autocorrelogram (2nb-1, 2nb-1) of rate maps, NaN = unvisited.

    The correlation at each lag uses the bins visited in both copies (overlap-normalised
    Pearson r, three forward FFTs).  Lags with fewer than ``min_overlap`` overlapping bins
    or a non-finite value are set to 0.  Accepts (nb, nb) or (N, nb, nb); returns an
    array of the same rank.  Bit-identical to the original implementation for
    ``min_overlap=20``.
    """
    rm = np.asarray(maps)
    single = rm.ndim == 2
    if single:
        rm = rm[None]
    elif rm.ndim != 3:
        raise ValueError("maps must be 2-D or 3-D")
    if rm.shape[1] != rm.shape[2]:
        raise ValueError("maps must be square")
    nb = rm.shape[1]; m = (~np.isnan(rm)).astype(float); x = np.nan_to_num(rm) * m
    s = 2 * nb - 1; F = lambda a: np.fft.rfft2(a, (s, s)); Fm, Fx, Fxx = F(m), F(x), F(x ** 2)
    cc = lambda A, B: np.fft.fftshift(np.fft.irfft2(A * np.conj(B), (s, s)), axes=(-2, -1))
    n = cc(Fm, Fm); sx = cc(Fx, Fm); sy = cc(Fm, Fx); sxy = cc(Fx, Fx); sxx = cc(Fxx, Fm); syy = cc(Fm, Fxx)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = (n * sxy - sx * sy) / np.sqrt((n * sxx - sx ** 2) * (n * syy - sy ** 2))
    r[(n < min_overlap) | ~np.isfinite(r)] = 0
    return r[0] if single else r


def max_over_radii_from_sac(sacs, step=2):
    """Same score as :func:`max_over_radii`, from full autocorrelograms.

    ``sacs`` is (N, s, s) or (s, s) with s odd (centre pixel at s//2); NaN is treated as 0.
    The half-plane geometry of :func:`max_over_radii` is evaluated by indexing the
    autocorrelogram, then the same downstream code runs.  With
    ``autocorrelogram_fft(maps)`` the result agrees with ``max_over_radii(maps)`` to
    ~1e-13.  An autocorrelogram from a different routine (e.g. one that leaves NaN at
    low-overlap lags, which are zeroed here) gives slightly different numbers.

    Returns (g, r0) like :func:`max_over_radii`.
    """
    sac, single = _as_batch(sacs, "sacs")
    s = sac.shape[1]
    if s % 2 == 0:
        raise ValueError("autocorrelogram size must be odd")
    G = _geom((s + 1) // 2); Rs, hi = _radii(G, step)
    sac = np.where(np.isnan(sac), 0.0, sac)
    rQ = np.ascontiguousarray(sac.reshape(len(sac), -1)[:, G['Qkey']].T)
    g, r0 = _score_Q(rQ, G, Rs, hi)
    return _finish(g, r0, single)
