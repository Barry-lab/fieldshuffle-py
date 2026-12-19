"""Field shuffle: port of ``fs_shufFields.m``.

Index convention: ``shuf_inds`` is a flat array of length ``ny*nx`` in COLUMN-MAJOR bin
order holding, for every target bin, the 0-based column-major index of the SOURCE bin
whose values are moved there (``-1`` = never filled; only possible with a malformed
segmentation).  Apply with :func:`apply_shuffle` (== MATLAB ``binXY(shufInds)``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._util import from_f, to_f

TWO_PI = 2.0 * np.pi


class FieldShuffleError(RuntimeError):
    """Raised where the MATLAB code would error (index/dimension errors)."""


@dataclass
class ShuffleDraws:
    """All the randomness of one call of ``fs_shufFields``.

    field_perm : permutation of ``nField`` (MATLAB ``randperm(nField)``; the original
        field ``i`` is processed in position ``field_perm[i]``:
        ``fldBinLoc(p,:) = fldBinLoc``  ->  ``new[p[i]] = old[i]``)
    centre_perm : permutation of ``nBin`` (movable bins); the new field centres are
        ``bin2mv[centre_perm][:nField]`` (position ``k`` belongs to processed field ``k``)
    orient1 : (nField,) in [0, 2pi); added to the within-field angles (processed order)
    orient2 : (nField,) in [0, 2pi); added to the angles used to order bins around the
        new centres (processed order)
    """

    field_perm: np.ndarray
    centre_perm: np.ndarray
    orient1: np.ndarray
    orient2: np.ndarray


def draw_shuffle(rng, n_fields, n_movable):
    """Draw the randomness for one shuffle from a ``numpy.random.Generator``.

    NOTE: differs from MATLAB's RNG (and draws all four quantities up front, in the order
    perm, perm, orient1, orient2 - same order as MATLAB's calls) so results are
    statistically, not bit-wise, equivalent to MATLAB.
    """
    field_perm = rng.permutation(n_fields)
    centre_perm = rng.permutation(n_movable)
    orient1 = rng.random(n_fields) * TWO_PI
    orient2 = rng.random(n_fields) * TWO_PI
    return ShuffleDraws(field_perm, centre_perm, orient1, orient2)


def apply_shuffle(arr, shuf_inds):
    """MATLAB ``arr(shufInds)`` for a 2-D array (column-major linear indexing)."""
    arr = np.asarray(arr)
    return from_f(to_f(arr)[shuf_inds], arr.shape)


def _polar(dx, dy):
    """cart2pol(dx, dy) -> (theta, r); r = sqrt(dx^2+dy^2) of integer-valued inputs so
    exact ties between different offsets are bit-identical."""
    return np.arctan2(dy, dx), np.sqrt(dx * dx + dy * dy)


def _prepare(shape, fields, static_bin, draws, fix_reflection):
    """Shared set-up of reference and fast version: returns
    (n_all, ny, centres, proc_fields, member_seq (list of arrays, per processed field),
    order_by_field (nField x n_all, -1 for excluded))"""
    ny, nx = shape
    n_all = ny * nx
    n_field = len(fields)
    static_bin = np.asarray(static_bin, dtype=np.int64).ravel()
    is_static = np.zeros(n_all, dtype=bool)
    is_static[static_bin] = True
    bin2mv = np.flatnonzero(~is_static)
    n_bin = bin2mv.size
    if n_field > n_bin:
        raise FieldShuffleError("more fields than movable bins (MATLAB: index exceeds array)")
    field_perm = np.asarray(draws.field_perm)
    if sorted(field_perm.tolist()) != list(range(n_field)):
        raise ValueError("field_perm is not a permutation")
    proc = [None] * n_field
    for i, f in enumerate(fields):
        proc[field_perm[i]] = f
    centres = bin2mv[np.asarray(draws.centre_perm)][:n_field]
    return n_all, ny, centres, proc, bin2mv, is_static


def _member_orders(proc, is_static, orient1):
    """Per processed field: its non-static member bins ordered by (r, theta+orient1)
    (stable), i.e. the order in which they will be placed."""
    seqs = []
    for k, f in enumerate(proc):
        keep = ~is_static[f.other]
        other = f.other[keep]
        if other.size == 0:
            seqs.append(np.zeros(0, dtype=np.int64))
            continue
        theta = np.mod(f.theta[keep] + orient1[k], TWO_PI)
        r = f.r[keep]
        order = np.lexsort((theta, r))  # primary r, secondary theta, stable
        seqs.append(other[order])
    return seqs


def _placement_order(ny, n_all, centres, orient2, fix_reflection):
    """For every processed field the order of ALL bins by closeness to its new centre
    (``sortrows([R, Th])``, stable), shape (nField, n_all) of 0-based linear indices."""
    lin = np.arange(n_all)
    bi, bj = lin % ny, lin // ny
    ci, cj = centres % ny, centres // ny
    out = np.empty((centres.size, n_all), dtype=np.int64)
    for k in range(centres.size):
        di = (bi - ci[k]).astype(float)
        dj = (bj - cj[k]).astype(float)
        # MATLAB: cart2pol(tmpJ, tmpI) - no minus sign (effective reflection, kept);
        # fix_reflection=True would use (dJ, -dI) like the within-field polar coords.
        theta, r = _polar(dj, -di if fix_reflection else di)
        theta = np.mod(theta + orient2[k], TWO_PI)
        out[k] = np.lexsort((theta, r))
    return out


def shuf_fields_reference(shape, fields, static_bin, draws, fix_reflection=False):
    """Literal transliteration of ``fs_shufFields.m`` driven by explicit ``draws``.

    Parameters
    ----------
    shape : (ny, nx)
    fields : list of :class:`fieldshuffle.fields.Field` (MATLAB ``fldBinLoc``)
    static_bin : 0-based column-major indices of bins that must not move (``find(binXY==0)``)
    draws : :class:`ShuffleDraws`
    fix_reflection : keep False for MATLAB behaviour.  The within-field polar coordinates
        use ``cart2pol(dJ, -dI)`` but the placement coordinates use ``cart2pol(tmpJ, tmpI)``
        (no minus): fields are therefore placed vertically reflected.

    Returns
    -------
    shuf_inds : (ny*nx,) int array (column-major target order, source 0-based index).

    Steps (MATLAB line comments in the source):
      1. fields are processed in the order given by ``field_perm``;
      2. new centres = first nField of the permuted movable bins; centres get the field
         peaks, static bins map to themselves;
      3. each field's own bins (static ones removed) are sorted by (r, theta+orient1);
      4. all bins are sorted around every new centre by (r, theta+orient2), then the
         bins already used as centres/static are blanked (``binOrdByFld``);
      5. bins are taken round-robin: the (nField x maxBins) NaN-padded matrix is read in
         COLUMN-MAJOR order (field 1's nearest bin, field 2's nearest bin, ..., field 1's
         2nd nearest, ...); each is placed at the first non-blank bin of its field's
         ``binOrdByFld`` row, which is then blanked in every row.

    Raises :class:`FieldShuffleError` where MATLAB errors (more fields than bins, or a
    field runs out of free bins, e.g. when a field peak is itself a static bin).
    """
    n_field = len(fields)
    ny, nx = shape
    n_all = ny * nx
    static_bin = np.asarray(static_bin, dtype=np.int64).ravel()
    shuf = np.full(n_all, -1, dtype=np.int64)
    if n_field == 0:
        shuf[:] = np.arange(n_all)
        return shuf
    n_all, ny, centres, proc, bin2mv, is_static = _prepare(
        shape, fields, static_bin, draws, fix_reflection
    )
    shuf[centres] = [f.peak for f in proc]
    shuf[static_bin] = static_bin
    seqs = _member_orders(proc, is_static, np.asarray(draws.orient1))
    bin_ord = _placement_order(ny, n_all, centres, np.asarray(draws.orient2), fix_reflection)
    # blank centres and static bins
    blank = np.zeros(n_all, dtype=bool)
    blank[centres] = True
    blank[static_bin] = True
    # binOrdByFld as in MATLAB: zeros (here -1) where blanked
    bin_ord = np.where(blank[bin_ord], -1, bin_ord)
    # round-robin sequence: column-major read of the padded (nField x maxBins) matrix
    n_per = np.array([s.size for s in seqs])
    max_b = int(n_per.max()) if n_field else 0
    seq_bins, seq_fld = [], []
    for col in range(max_b):
        for k in range(n_field):
            if col < n_per[k]:
                seq_bins.append(int(seqs[k][col]))
                seq_fld.append(k)
    for src, k in zip(seq_bins, seq_fld):
        nz = np.flatnonzero(bin_ord[k] >= 0)
        if nz.size == 0:
            raise FieldShuffleError("field ran out of free bins (MATLAB: dimension error)")
        nxt = int(bin_ord[k, nz[0]])
        shuf[nxt] = src
        bin_ord[bin_ord == nxt] = -1
    return shuf


def shuf_fields_arrays(shape, fields, static_bin, draws, fix_reflection=False):
    """Fast equivalent of :func:`shuf_fields_reference` (identical output for the same
    draws): instead of blanking ``binOrdByFld`` in every row it keeps one global
    ``taken`` mask and a per-field pointer into its placement order."""
    n_field = len(fields)
    ny, nx = shape
    n_all = ny * nx
    static_bin = np.asarray(static_bin, dtype=np.int64).ravel()
    shuf = np.full(n_all, -1, dtype=np.int64)
    if n_field == 0:
        shuf[:] = np.arange(n_all)
        return shuf
    n_all, ny, centres, proc, bin2mv, is_static = _prepare(
        shape, fields, static_bin, draws, fix_reflection
    )
    shuf[centres] = [f.peak for f in proc]
    shuf[static_bin] = static_bin
    seqs = _member_orders(proc, is_static, np.asarray(draws.orient1))
    bin_ord = _placement_order(ny, n_all, centres, np.asarray(draws.orient2), fix_reflection)
    taken = np.zeros(n_all, dtype=bool)
    taken[centres] = True
    taken[static_bin] = True
    ptr = np.zeros(n_field, dtype=np.int64)
    n_per = np.array([s.size for s in seqs])
    for col in range(int(n_per.max())):
        for k in range(n_field):
            if col >= n_per[k]:
                continue
            row = bin_ord[k]
            p = ptr[k]
            while p < n_all and taken[row[p]]:
                p += 1
            if p >= n_all:
                raise FieldShuffleError("field ran out of free bins (MATLAB: dimension error)")
            nxt = row[p]
            taken[nxt] = True
            ptr[k] = p + 1
            shuf[nxt] = seqs[k][col]
    return shuf


class ShufflePlan:
    """Precomputation shared by all shuffles of one segmentation (fast, bit-identical to
    :func:`shuf_fields_reference` for the same draws).

    * a table of ``(theta0, r)`` for every possible offset (di, dj) computed with exactly the
      expressions of the reference (so values are bit-identical), instead of recomputing
      ``arctan2``/``sqrt`` for all bins around every centre;
    * ``r`` ranks (``np.unique`` inverse) so that ordering by (r, theta) is one stable
      argsort of ``rank*8 + theta`` (theta in [0, 2pi) < 8; distinct bins at equal r differ
      in angle by >> 1e-12, so this equals the lexicographic sort);
    * per-field static-filtered member arrays and their ``r`` ranks (draw-independent, so
      computed once here instead of in every shuffle);
    * round-robin via per-field pointers + one ``taken`` mask (python-list inner loop);
    * lazy placement order: a field only ever consumes the first few positions of its
      (r, theta) order around its new centre, and that order is rank-major (``r`` rank * 8
      dominates theta < 2pi < 8).  So the order is built shell by shell: the offsets are
      pre-sorted by ``r`` rank, a prefix of COMPLETE shells is mapped to in-grid bins, keyed
      with exactly the same expressions on the same table entries and argsorted; further
      shells are appended only if the field's pointer runs past the end.  This is the exact
      prefix of the full order, so the result is bit-identical (tested against the
      reference) at a fraction of the sorting cost.
    """

    PREFIX = (4, 64)  # initial placement-order prefix: shells covering PREFIX[0]*n_members+PREFIX[1] offsets

    def __init__(self, shape, fields, static_bin, fix_reflection=False):
        self.shape = (int(shape[0]), int(shape[1]))
        ny, nx = self.shape
        self.n_all = ny * nx
        self.fields = list(fields)
        self.n_field = len(self.fields)
        self.static_bin = np.asarray(static_bin, dtype=np.int64).ravel()
        self.is_static = np.zeros(self.n_all, dtype=bool)
        self.is_static[self.static_bin] = True
        self.bin2mv = np.flatnonzero(~self.is_static)
        self.n_movable = self.bin2mv.size
        self.fix_reflection = fix_reflection
        di = np.arange(-(ny - 1), ny, dtype=float)[:, None] * np.ones((1, 2 * nx - 1))
        dj = np.ones((2 * ny - 1, 1)) * np.arange(-(nx - 1), nx, dtype=float)[None, :]
        theta0, r = _polar(dj, -di if fix_reflection else di)
        self.theta0 = theta0
        _, inv = np.unique(r, return_inverse=True)
        self.rrank = inv.reshape(r.shape).astype(float) * 8.0
        lin = np.arange(self.n_all)
        self.bi, self.bj = lin % ny, lin // ny
        self.members = []
        for f in self.fields:
            keep = ~self.is_static[f.other]
            r = f.r[keep]
            rk = np.unique(r, return_inverse=True)[1].reshape(-1).astype(float) * 8.0 if r.size else r
            self.members.append((f.other[keep], f.theta[keep], r, rk))
        # offsets of the (2ny-1, 2nx-1) table sorted by r rank (stable), with shell ends
        rr = self.rrank.ravel()
        self._off = np.argsort(rr, kind="stable")
        self._off_di = self._off // (2 * nx - 1) - (ny - 1)
        self._off_dj = self._off % (2 * nx - 1) - (nx - 1)
        rs = rr[self._off]
        self._rr_s = rs
        self._th_s = self.theta0.ravel()[self._off]
        self._shell_end = np.append(np.flatnonzero(np.diff(rs)) + 1, rs.size)  # exclusive ends of each shell

    def _ring_order(self, ci, cj, o2, m0, m1, taken):
        """Bins (linear, column-major) at offsets ``_off[m0:m1]`` (complete shells) around the
        centre (ci, cj), in the order of the full placement argsort, minus ``taken`` bins.
        The key of a bin is the same expression on the same table entry as in the full sort
        (the table index of bin b around centre c IS the offset index), so values are
        bit-identical; keys never tie (same r rank and same angle = same offset), so the
        argsort over this subset is exactly the restriction of the full argsort."""
        ny, nx = self.shape
        bi = ci + self._off_di[m0:m1]
        bj = cj + self._off_dj[m0:m1]
        ok = (bi >= 0) & (bi < ny) & (bj >= 0) & (bj < nx)
        key = self._rr_s[m0:m1][ok] + np.mod(self._th_s[m0:m1][ok] + o2, TWO_PI)
        lin = (bj[ok] * ny + bi[ok])[np.argsort(key, kind="stable")]
        return lin[~taken[lin]].tolist()

    def _shell_cut(self, m):
        """smallest complete-shell boundary >= m (number of sorted offsets)"""
        j = np.searchsorted(self._shell_end, m, "left")
        return int(self._shell_end[min(j, self._shell_end.size - 1)])

    def shuffle(self, draws):
        nf = self.n_field
        ny, nx = self.shape
        n_all = self.n_all
        shuf = np.full(n_all, -1, dtype=np.int64)
        if nf == 0:
            shuf[:] = np.arange(n_all)
            return shuf
        if nf > self.n_movable:
            raise FieldShuffleError("more fields than movable bins (MATLAB: index exceeds array)")
        fp = np.asarray(draws.field_perm)
        if sorted(fp.tolist()) != list(range(nf)):
            raise ValueError("field_perm is not a permutation")
        proc = [None] * nf
        pm = [None] * nf
        for i in range(nf):
            proc[fp[i]] = self.fields[i]
            pm[fp[i]] = self.members[i]
        centres = self.bin2mv[np.asarray(draws.centre_perm)][:nf]
        shuf[centres] = [f.peak for f in proc]
        shuf[self.static_bin] = self.static_bin
        o1 = np.asarray(draws.orient1)
        o2 = np.asarray(draws.orient2)
        taken = np.zeros(n_all, dtype=bool)
        taken[centres] = True
        taken[self.static_bin] = True
        seqs, rows, mcut = [], [], []
        ci, cj = (centres % ny).tolist(), (centres // ny).tolist()
        n_off = int(self._off.size)
        for k in range(nf):
            other, th, r, rk = pm[k]
            if other.size:
                theta = np.mod(th + o1[k], TWO_PI)
                # same (r, theta) lexicographic order as the reference lexsort
                seqs.append(other[np.argsort(rk + theta, kind="stable")].tolist())
            else:
                seqs.append([])
            m = self._shell_cut(min(n_off, self.PREFIX[0] * len(seqs[-1]) + self.PREFIX[1]))
            rows.append(self._ring_order(ci[k], cj[k], o2[k], 0, m, taken))
            mcut.append(m)
        taken_l = bytearray(taken.tobytes())
        taken_v = np.frombuffer(taken_l, dtype=bool)  # live view of taken_l for lazy extensions
        ptr = [0] * nf
        nper = [len(s) for s in seqs]
        lens = [len(r) for r in rows]
        shuf_l = shuf.tolist()
        # fields still placing bins in column `col` (ascending k, as in the reference loop)
        active = [k for k in range(nf) if nper[k] > 0]
        drops = sorted(set(nper))
        di = 0
        for col in range(max(nper)):
            while di < len(drops) and drops[di] <= col:
                active = [k for k in active if nper[k] > col]
                di += 1
            for k in active:
                row = rows[k]
                p = ptr[k]
                ln = lens[k]
                while p < ln and taken_l[row[p]]:
                    p += 1
                while p >= ln and mcut[k] < n_off:  # extend by the next complete shells
                    m = self._shell_cut(min(n_off, 2 * mcut[k]))
                    row.extend(self._ring_order(ci[k], cj[k], o2[k], mcut[k], m, taken_v))  # taken bins would be skipped anyway
                    mcut[k] = m
                    ln = lens[k] = len(row)
                    while p < ln and taken_l[row[p]]:
                        p += 1
                if p >= ln:
                    raise FieldShuffleError("field ran out of free bins (MATLAB: dimension error)")
                nxt = row[p]
                taken_l[nxt] = 1
                ptr[k] = p + 1
                shuf_l[nxt] = seqs[k][col]
        return np.array(shuf_l, dtype=np.int64)


def shuf_fields(seg, rng=None, draws=None, fix_reflection=False):
    """One field shuffle of a :class:`fieldshuffle.fields.FieldSegmentation`.

    Pass either a ``numpy.random.Generator`` (``rng``) or explicit ``draws``.  Returns the
    flat ``shuf_inds`` (see module docstring).  Bit-identical to the reference for the same
    draws (pointer based; tested)."""
    if draws is None:
        n_movable = int(np.prod(seg.shape)) - int(seg.static_bin.size)
        draws = draw_shuffle(np.random.default_rng(rng), len(seg.fields), n_movable)
    return shuf_fields_arrays(seg.shape, seg.fields, seg.static_bin, draws, fix_reflection)


def shuf_fields_batch(seg, rng, n, fix_reflection=False, plan=None):
    """``n`` independent shuffles -> (n, ny*nx) int array, using a :class:`ShufflePlan`
    (bit-identical to the reference for the same draws, several times faster than looping
    :func:`shuf_fields`)."""
    rng = np.random.default_rng(rng)
    plan = plan or ShufflePlan(seg.shape, seg.fields, seg.static_bin, fix_reflection)
    out = np.empty((n, plan.n_all), dtype=np.int64)
    for i in range(n):
        d = draw_shuffle(rng, plan.n_field, plan.n_movable)
        out[i] = plan.shuffle(d)
    return out
