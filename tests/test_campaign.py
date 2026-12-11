import numpy as np
import pytest

from fieldshuffle.campaign import FieldShuffler
from fieldshuffle.shuffle import FieldShuffleError
from test_shuffle import random_case


def blob_case(seed=0, ny=30, nx=34):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:ny, :nx]
    occ = rng.integers(1, 4, size=(ny, nx)).astype(float)
    occ[:, :3] = 0
    occ[rng.random((ny, nx)) < 0.05] = 0
    num = np.zeros((ny, nx))
    for _ in range(6):
        num += np.exp(-((yy - rng.random() * ny) ** 2 + (xx - rng.random() * nx) ** 2) / 12.0) * 6
    return occ, np.floor(num * occ)


@pytest.mark.parametrize("order", ["C", "F"])
def test_shuffled_arrays_are_permutations_static_fixed(order):
    occ, num = blob_case()
    fs = FieldShuffler(occ, num, order=order)
    assert fs.n_fields >= 2
    idx = fs.indices(1, 5)
    assert idx.shape == (5, occ.size)
    stat = fs.static_index
    flat_occ, flat_num = occ.ravel(order=order), num.ravel(order=order)
    for row in idx:
        assert sorted(row.tolist()) == list(range(occ.size))
        assert (row[stat] == stat).all()
        so, sn = flat_occ[row], flat_num[row]
        assert np.array_equal(np.sort(so), np.sort(flat_occ)) and np.array_equal(np.sort(sn), np.sort(flat_num))
        assert np.array_equal(so == 0, flat_occ == 0)  # unvisited pattern unchanged
        # same permutation for both arrays: pairs (occ, num) preserved as a multiset
        pairs = np.sort(so * 1000 + sn)
        assert np.array_equal(pairs, np.sort(flat_occ * 1000 + flat_num))


def test_c_and_f_orders_consistent():
    occ, num = blob_case(3)
    fc, ff = FieldShuffler(occ, num, order="C"), FieldShuffler(occ, num, order="F")
    ic, if_ = fc.indices(7, 4), ff.indices(7, 4)  # same seed -> same draws
    for a, b in zip(ic, if_):
        assert np.array_equal(fc.apply(num, a), ff.apply(num, b))
        assert np.array_equal(fc.apply(occ, a), ff.apply(occ, b))


def test_matches_shuf_fields_batch_for_same_seed():
    from fieldshuffle.fields import segment_fields
    from fieldshuffle.shuffle import apply_shuffle, shuf_fields_batch

    occ, num = blob_case(5)
    seg = segment_fields(occ, num, 3.0)
    ref = shuf_fields_batch(seg, 9, 3)
    fs = FieldShuffler(occ, num, order="C")
    idx = fs.indices(9, 3)
    for r, i in zip(ref, idx):
        assert np.array_equal(apply_shuffle(num, r), fs.apply(num, i))


def test_degenerate_identity_and_raise():
    # a field whose peak is an unvisited bin -> reference raises FieldShuffleError
    occ = np.ones((4, 4))
    occ[0, 0] = 0
    num = np.zeros((4, 4))  # flat rate: one field, peak = first bin = static
    fs = FieldShuffler(occ, num, on_error="identity")
    idx = fs.indices(0, 3)
    if fs.n_errors:  # degenerate -> identity rows
        assert (idx == np.arange(16)).all() and fs.n_errors == 3
    with pytest.raises(FieldShuffleError):
        FieldShuffler(occ, num, on_error="raise").indices(0, 2)


def test_nan_inputs_treated_as_unvisited():
    occ, num = blob_case(1)
    occ2 = occ.copy()
    occ2[5, 5] = np.nan
    fs = FieldShuffler(occ2, num)
    assert np.isin(5 * occ.shape[1] + 5, fs.static_index)
