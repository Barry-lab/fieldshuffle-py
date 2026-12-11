"""Phase 2 / item B: synthetic false-positive-rate regression against the paper's stored
synthData (1000 cells/scale).  Reads results/synthetic_fpr.json (written by
scripts/run_synthetic.py); if it is absent a tiny smoke version is recomputed instead."""
import json
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.slow
RES = Path(__file__).resolve().parents[1] / "results" / "synthetic_fpr.json"
SCALES = [20, 30, 40, 50, 60, 70, 80]
KEYS = ["std_time", "std_field", "exp_time", "exp_field"]


def load():
    if not RES.exists():
        pytest.skip("results/synthetic_fpr.json not present (run scripts/run_synthetic.py)")
    d = json.loads(RES.read_text())
    return d["meta"], {r["scale"]: r for r in d["rows"]}


def test_smoke_recompute_small():
    from fieldshuffle.synth import run_synthetic
    from fieldshuffle.synth_analysis import wilson

    rng = np.random.default_rng(0)
    from test_master_synth import random_walk

    chunks = np.stack([random_walk(3000, rng) for _ in range(25)], axis=2)
    g, p, _ = run_synthetic([30, 50], 3, 5, 1, chunks, types=("std", "exp"))
    assert g.shape == (2, 3, 4) and np.isfinite(p[:, :, 0]).all()
    lo, hi = wilson(1, 10)
    assert 0 < lo < 0.1 < hi < 0.5


def test_run_configuration():
    meta, rows = load()
    assert meta["cells"] >= 200 and meta["shuf"] == 100
    assert sorted(rows) == SCALES


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("key", KEYS)
def test_fpr_consistent_with_stored(scale, key):
    """(i) two-proportion z test vs the stored 1000-cell FPR, p > 0.001."""
    _, rows = load()
    r = rows[scale][key]
    assert r["z_p"] > 0.001, (
        f"scale {scale} {key}: ours {r['ours']:.3f} {r['ours_ci']} vs stored {r['stored']:.3f} {r['stored_ci']} (p={r['z_p']:.2g})"
    )


@pytest.mark.parametrize("scale", SCALES)
def test_real_gridness_distribution_ks(scale):
    _, rows = load()
    assert rows[scale]["real_std_ks_p"] > 0.001, rows[scale]["real_std_ks_p"]


def test_pattern_of_false_positive_rates():
    """(ii) paper's pattern."""
    _, rows = load()
    t = {s: rows[s]["std_time"]["ours"] for s in SCALES}
    f = {s: rows[s]["std_field"]["ours"] for s in SCALES}
    assert max(t[s] for s in (30, 40, 50)) >= 0.12, t
    assert all(f[s] <= 0.10 for s in SCALES), f
    for s in (30, 40, 50):
        assert f[s] < t[s], (s, f[s], t[s])
