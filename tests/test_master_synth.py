import numpy as np
import pytest

from fieldshuffle.master import (
    identify_grid_cell,
    master_analysis,
    time_shuffle_spk_pos,
)
from fieldshuffle.synth import (
    gen_spike_train,
    make_path,
    n_fields,
    run_synthetic,
    PK_RATE,
    T_STP,
)


def random_walk(T, rng):
    steps = rng.normal(0, 1.2, size=(T, 2))
    p = np.cumsum(steps, axis=0)
    # reflect into [0, 100]
    p = np.abs(((p + 100) % 200) - 100)
    return np.clip(p, 0, 100)


def test_time_shuffle_zero_bug():
    spk = np.array([3, 8])
    assert time_shuffle_spk_pos(spk, 10, 2, 4).tolist() == [5, 4]  # 10 mod 10 = 0 -> n_shuf (bug)
    assert time_shuffle_spk_pos(spk, 10, 2, 4, fix_rot_zero_bug=True).tolist() == [5, 10]


def test_identify_grid_cell():
    g = np.array([1.0, 0.2, 0.5, 0.9])
    p = np.array([[0.5, 1.5], [0.2, 0.1], [0.6, 0.4], [1.0, 0.0]])
    assert identify_grid_cell(g, p).tolist() == [[True, False], [False, True], [False, True], [False, True]]


def test_n_fields_probabilistic_rounding():
    rng = np.random.default_rng(0)
    # x = (100/50)^2 * 2/tan(60deg) = 4.6188 -> round=5, plus extra with prob .6188
    vals = [n_fields(50.0, rng) for _ in range(2000)]
    assert set(vals) == {5, 6}
    assert abs(np.mean(np.array(vals) == 6) - 0.6188) < 0.05


def test_gen_spike_train_statistics_and_units():
    rng = np.random.default_rng(1)
    path = random_walk(3000, rng)
    t = gen_spike_train(6, 100 / 8 * 0.5, T_STP, PK_RATE, path, np.random.default_rng(2))
    assert t.size > 0
    assert np.allclose(t / T_STP, np.round(t / T_STP))
    pos = np.ceil(t * 50).astype(int)
    assert pos.min() >= 1 and pos.max() <= 3000
    # expected count: replicate the rate formula with the same field centres
    r = np.random.default_rng(2)
    centres = r.random((6, 2)) * 100
    sg = 100 / 8 * 0.5
    rate = sum(np.exp(-((path - c) ** 2).sum(1) / (2 * sg**2)) for c in centres) * PK_RATE * T_STP
    expected = rate.sum() * 10
    assert abs(t.size - expected) < 6 * np.sqrt(expected) + 5


def test_master_analysis_deterministic_and_layout():
    rng = np.random.default_rng(5)
    T = 6000
    path = random_walk(T, rng)
    spk_t = gen_spike_train(8, 5.0, T_STP, PK_RATE, path, rng)
    spk_pos = np.ceil(spk_t * 50).astype(int)
    win = (0, 100, 0, 100)
    a = master_analysis(path, spk_pos, 2.0, 4, win, rng=11, keep_rm=True)
    b = master_analysis(path, spk_pos, 2.0, 4, win, rng=11)
    assert a.grid.shape == (4,) and a.p_val.shape == (4, 2) and a.grid_frm_shuff.shape == (4, 2, 4)
    assert np.array_equal(a.grid, b.grid, equal_nan=True)
    assert np.array_equal(a.grid_frm_shuff, b.grid_frm_shuff, equal_nan=True)
    rm, tr, fr = a.all_rm
    assert rm.shape == (50, 50) and len(tr) == 4 and len(fr) == 4
    # spikes preserved by the field shuffle -> shuffled rms have the same NaN pattern
    for m in fr:
        assert (np.isnan(m) == np.isnan(rm)).all()
    c = master_analysis(path, spk_pos, 2.0, 4, win, rng=12)
    assert not np.array_equal(a.grid_frm_shuff, c.grid_frm_shuff, equal_nan=True)
    # p_val is hazen 95th percentile of the shuffles
    from fieldshuffle._util import prctile

    assert np.allclose(a.p_val[0], prctile(a.grid_frm_shuff[0], 95, axis=1), equal_nan=True)


def test_run_synthetic_tiny():
    rng = np.random.default_rng(9)
    chunks = np.stack([random_walk(3000, rng) for _ in range(25)], axis=2)
    path = make_path(chunks, np.random.default_rng(1), 20)
    assert path.shape == (60000, 2)
    g, p, gfs = run_synthetic([40], 1, 2, 3, chunks)
    assert g.shape == (1, 1, 4) and p.shape == (1, 1, 4, 2) and gfs.shape == (1, 1, 4, 2, 2)
