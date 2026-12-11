import numpy as np
import pytest

from fieldshuffle.master import master_analysis
from fieldshuffle.synth import PK_RATE, T_STP, gen_spike_train, run_synthetic
from test_master_synth import random_walk

WIN = (0, 100, 0, 100)


def cell(nf, sg, seed):
    rng = np.random.default_rng(seed)
    path = random_walk(60000, rng)
    t = gen_spike_train(nf, sg, T_STP, PK_RATE, path, rng)
    return path, np.ceil(t * 50).astype(int)


def test_fast_master_equals_faithful_same_draws():
    path, spk = cell(12, 5.0, 5)
    a = master_analysis(path, spk, 2.0, 10, WIN, rng=3, backend="faithful", seeding="per_shuffle", legacy_peaks=True)
    b = master_analysis(path, spk, 2.0, 10, WIN, rng=3, backend="fast", legacy_peaks=True)
    assert np.array_equal(a.grid, b.grid, equal_nan=True)  # real cell is always the faithful path
    d = np.abs(a.grid_frm_shuff - b.grid_frm_shuff)
    assert (np.isnan(a.grid_frm_shuff) == np.isnan(b.grid_frm_shuff)).all()
    print("fast master vs faithful, max abs diff", np.nanmax(d))
    assert np.nanmax(d) < 1e-8
    assert np.allclose(a.p_val, b.p_val, atol=1e-8)


def test_fast_master_sparse_cell_agreement_fraction():
    """Sparse cells (few fields, big zero regions) have ill-conditioned autocorrelograms:
    the fast path falls back to direct arithmetic for those maps, but a handful of values
    still flip (discrete peak decisions react to 1e-13 differences).  Honest check: >= 95% agree."""
    path, spk = cell(4, 10.0, 7)
    a = master_analysis(path, spk, 2.0, 12, WIN, rng=3, backend="faithful", seeding="per_shuffle")
    b = master_analysis(path, spk, 2.0, 12, WIN, rng=3, backend="fast")
    d = np.abs(a.grid_frm_shuff - b.grid_frm_shuff)
    d = np.where(np.isnan(a.grid_frm_shuff) & np.isnan(b.grid_frm_shuff), 0, d)
    frac = np.mean(d <= 1e-8)
    print("sparse cell: fraction of the", d.size, "values within 1e-8:", frac, "max", d.max())
    assert frac >= 0.95


def test_gridness_types_subset_and_determinism_njobs():
    path, spk = cell(10, 5.0, 9)
    kw = dict(rng=11, backend="fast", legacy_peaks=True)
    full = master_analysis(path, spk, 2.0, 6, WIN, **kw)
    part = master_analysis(path, spk, 2.0, 6, WIN, gridness_types=("std", "exp"), **kw)
    assert np.isnan(part.grid_frm_shuff[[1, 3]]).all() and np.isnan(part.p_val[[1, 3]]).all()
    assert np.array_equal(part.grid_frm_shuff[[0, 2]], full.grid_frm_shuff[[0, 2]], equal_nan=True)
    two = master_analysis(path, spk, 2.0, 6, WIN, n_jobs=2, **kw)
    assert np.array_equal(two.grid_frm_shuff, full.grid_frm_shuff, equal_nan=True)
    assert np.array_equal(two.p_val, full.p_val, equal_nan=True)
    other = master_analysis(path, spk, 2.0, 6, WIN, rng=12, backend="fast", legacy_peaks=True)
    assert not np.array_equal(other.grid_frm_shuff, full.grid_frm_shuff, equal_nan=True)


def test_run_synthetic_fast_njobs_identical():
    rng = np.random.default_rng(9)
    chunks = np.stack([random_walk(3000, rng) for _ in range(25)], axis=2)
    a = run_synthetic([30, 60], 2, 4, 5, chunks, types=("std", "exp"), n_jobs=1)
    b = run_synthetic([30, 60], 2, 4, 5, chunks, types=("std", "exp"), n_jobs=2)
    for x, y in zip(a, b):
        assert np.array_equal(x, y, equal_nan=True)
