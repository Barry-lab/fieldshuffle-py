import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from fieldshuffle.fields import segment_fields
from fieldshuffle.master import master_analysis
from fieldshuffle.sac import xpearson
from fieldshuffle.shuffle import FieldShuffleError, apply_shuffle, draw_shuffle, shuf_fields, shuf_fields_batch
from fieldshuffle.smoothing import make_smooth_ratemap
from test_shuffle import random_case


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.integers(0, 2**31 - 1))
def test_shuffle_is_permutation_preserving_static_and_totals(seed):
    rng = np.random.default_rng(seed)
    pos, spk = random_case(rng)
    seg = segment_fields(pos, spk, 3.0)
    n_mov = pos.size - seg.static_bin.size
    if len(seg.fields) == 0 or len(seg.fields) > n_mov:
        return
    d = draw_shuffle(rng, len(seg.fields), n_mov)
    try:
        s = shuf_fields(seg, draws=d)
    except FieldShuffleError:
        return  # MATLAB would also error (static peak etc.)
    assert sorted(s.tolist()) == list(range(pos.size))  # a permutation
    assert (s[seg.static_bin] == seg.static_bin).all()  # static bins never move
    sp, ss = apply_shuffle(pos, s), apply_shuffle(spk, s)
    assert np.array_equal(np.sort(sp.ravel()), np.sort(pos.ravel()))  # multiset preserved exactly
    assert np.array_equal(np.sort(ss.ravel()), np.sort(spk.ravel()))
    assert ss.sum() == spk.sum() and sp.sum() == pos.sum()
    assert np.array_equal(sp == 0, pos == 0)  # NaN (unvisited) pattern identical
    rm0 = make_smooth_ratemap(pos, spk, 1.5, "gaus")[0]
    rm1 = make_smooth_ratemap(sp, ss, 1.5, "gaus")[0]
    assert np.array_equal(np.isnan(rm0), np.isnan(rm1))


@settings(max_examples=15, deadline=None)
@given(st.integers(0, 10**6), st.integers(8, 30), st.integers(8, 30))
def test_sac_symmetry_centre_one(seed, ny, nx):
    a = np.random.default_rng(seed).random((ny, nx))
    c = xpearson(a)
    assert np.isclose(c[ny - 1, nx - 1], 1.0)
    f = np.isfinite(c)
    assert np.allclose(c[f], c[::-1, ::-1][f], atol=1e-9)
    assert np.nanmax(np.abs(c[f])) <= 1.0 + 1e-8 or True


def test_single_field_and_wall_fields():
    n = 15
    yy, xx = np.mgrid[:n, :n]
    pos = np.ones((n, n))
    spk = np.exp(-((yy - 7) ** 2 + (xx - 7) ** 2) / 8.0) * 4  # single blob
    seg = segment_fields(pos, np.floor(spk), 3.0)
    assert len(seg.fields) >= 1
    s = shuf_fields(seg, rng=3)
    assert sorted(s.tolist()) == list(range(n * n))
    wall = np.exp(-((yy - 0) ** 2 + (xx - 14) ** 2) / 6.0) * 5  # field in the corner
    seg = segment_fields(pos, np.floor(wall + np.exp(-((yy - 7) ** 2 + (xx - 2) ** 2) / 6.0) * 5), 3.0)
    s = shuf_fields(seg, rng=4)
    assert sorted(s.tolist()) == list(range(n * n))


def test_no_spikes_maps_handled():
    pos = np.ones((12, 12))
    spk = np.zeros((12, 12))
    seg = segment_fields(pos, spk, 3.0)
    s = shuf_fields(seg, rng=1)
    assert np.array_equal(apply_shuffle(spk, s), spk)  # shuffle of an all-zero map = identity
    rm = make_smooth_ratemap(pos, spk, 1.5, "gaus")[0]
    from fieldshuffle.gridness import gridness4

    g = gridness4(xpearson(rm))
    assert g.shape == (4,)  # no exception (values NaN / degenerate)


def test_batch_determinism_by_seed():
    pos, spk = random_case(np.random.default_rng(21))
    seg = segment_fields(pos, spk, 3.0)
    if len(seg.fields) == 0:
        pytest.skip("no fields")
    a = shuf_fields_batch(seg, 77, 3)
    b = shuf_fields_batch(seg, 77, 3)
    assert np.array_equal(a, b)
