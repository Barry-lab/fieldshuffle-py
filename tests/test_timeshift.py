"""Tests for gridscore.timeshift (time-shift shuffles)."""
import numpy as np
import pytest
import scipy.sparse as sp

from gridscore import timeshift
from gridscore.timeshift import ShiftShuffler, shift_index, shift_shuffle


def _onehot(idx, ncol):
    T = len(idx)
    return sp.csr_matrix((np.ones(T), (np.arange(T), idx)), shape=(T, ncol))


def _streams(lengths):
    return np.repeat(np.arange(len(lengths)), lengths)


def _states_equal(r1, r2):
    return r1.bit_generator.state == r2.bit_generator.state


@pytest.mark.parametrize("lengths", [[300], [150, 90, 400], [25, 61, 300, 45]])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_shift_shuffle_equals_take_along_axis(lengths, dtype):
    stream = _streams(lengths); T = len(stream); n = 7
    act = np.random.default_rng(0).random((T, n)).astype(dtype)
    r1, r2 = np.random.default_rng(5), np.random.default_rng(5)
    a = shift_shuffle(act, stream, r1, n)
    b = np.take_along_axis(act, shift_index(stream, r2, n), 0)
    assert a.dtype == b.dtype
    np.testing.assert_array_equal(a, b)
    assert _states_equal(r1, r2)
    # different min_shift
    a = shift_shuffle(act, stream, r1, n, min_shift=5)
    b = np.take_along_axis(act, shift_index(stream, r2, n, 5), 0)
    np.testing.assert_array_equal(a, b)
    assert _states_equal(r1, r2)


def test_shift_index_properties():
    stream = _streams([100, 60]); idx = shift_index(stream, np.random.default_rng(1), 5)
    assert idx.shape == (160, 5)
    assert (idx[:100] < 100).all() and (idx[100:] >= 100).all()      # shifts stay within a stream
    for j in range(5):                                               # circular shift by a constant
        d = (idx[:100, j] - np.arange(100)) % 100
        assert (d == d[0]).all() and d[0] >= 20


def _setup(lengths, nbin=25, seed=0, N=9, with_hd=True):
    rng = np.random.default_rng(seed)
    stream = _streams(lengths); T = len(stream)
    act = (rng.random((T, N)) * (rng.random((T, N)) < .3)).astype(np.float32)
    pos_bins = rng.integers(0, nbin, T)
    hd = rng.uniform(-np.pi, np.pi, T) if with_hd else None
    return act, stream, pos_bins, hd


@pytest.mark.parametrize("lengths", [[400], [200, 150, 330], [30, 500, 45, 77]])
@pytest.mark.parametrize("with_hd", [False, True])
def test_shiftshuffler_nums_bit_identical(lengths, with_hd):
    nbin, nb_hd = 25, 60
    act, stream, pos_bins, hd = _setup(lengths, nbin, with_hd=with_hd)
    ss = ShiftShuffler(act, stream, 20, pos_bins, nbin, hd=hd, nb_hd=nb_hd)
    assert ss.ok
    cols = np.array([8, 0, 3, 5]); hd_cols = np.array([1, 3]) if with_hd else None
    r1, r2 = np.random.default_rng(3), np.random.default_rng(3)
    ks = ss.draw(r1, len(cols))
    A = np.take_along_axis(act[:, cols], shift_index(stream, r2, len(cols)), 0)
    assert _states_equal(r1, r2)
    Yp, Yh = ss.nums(ks, cols, hd_cols)
    np.testing.assert_array_equal(Yp, np.asarray(_onehot(pos_bins, nbin).T @ A))
    if with_hd:
        b = np.clip(((hd + np.pi) / (2 * np.pi) * nb_hd).astype(int), 0, nb_hd - 1)
        ref = _onehot(b, nb_hd).T.tocsr() @ A[:, hd_cols]
        np.testing.assert_array_equal(Yh, ref)
        np.testing.assert_array_equal(ss.hd_occ, np.bincount(b, minlength=nb_hd))
    else:
        assert Yh is None
    # repeated calls on fresh draws stay identical
    ks = ss.draw(r1, 3)
    A = np.take_along_axis(act[:, :3], shift_index(stream, r2, 3), 0)
    np.testing.assert_array_equal(ss.nums(ks, np.arange(3))[0], np.asarray(_onehot(pos_bins, nbin).T @ A))


def test_shiftshuffler_not_ok_for_noncontiguous_streams():
    act, _, pos_bins, _ = _setup([100])
    for stream in (np.r_[np.zeros(40), np.ones(30), np.zeros(30)].astype(int),   # id reappears
                   np.r_[np.ones(50), np.zeros(50)].astype(int)):                 # descending
        assert not ShiftShuffler(act, stream, 20, pos_bins, 25).ok


def test_draw_consumes_rng_like_shift_index():
    stream = _streams([120, 80, 90])
    act, _, pos_bins, _ = _setup([120, 80, 90])
    ss = ShiftShuffler(act, stream, 15, pos_bins, 25)
    r1, r2 = np.random.default_rng(11), np.random.default_rng(11)
    ks = ss.draw(r1, 6); shift_index(stream, r2, 6, 15)
    assert _states_equal(r1, r2)
    assert [len(k) for k in ks] == [6, 6, 6]
    assert all(15 <= k.min() and k.max() < n - 15 for k, n in zip(ks, (120, 80, 90)))


def test_fallback_matvec_close(monkeypatch):
    act, stream, pos_bins, hd = _setup([200, 150])
    ss = ShiftShuffler(act, stream, 20, pos_bins, 25, hd=hd)
    ks = ss.draw(np.random.default_rng(2), 4); cols = np.arange(4)
    exact = ss.nums(ks, cols, [0, 2])
    monkeypatch.setattr(timeshift, "EXACT_MATVEC", False)
    fb = ss.nums(ks, cols, [0, 2])
    np.testing.assert_allclose(fb[0], exact[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fb[1], exact[1], rtol=1e-12, atol=1e-12)


def test_exact_matvec_flag_and_reexport():
    assert isinstance(timeshift.EXACT_MATVEC, bool)
    from gridscore.master import time_shuffle_spk_pos
    assert timeshift.time_shift_spikes is time_shuffle_spk_pos
