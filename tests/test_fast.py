"""Phase 2: fast (batched) layer == faithful layer."""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from fieldshuffle.fast import (
    brandon_gridness_batch,
    fast_gridness_batch,
    gridness4_batch,
    make_smooth_ratemap_batch,
    xpearson_auto_batch,
)
from fieldshuffle.fields import bin_memb_loc, segment_fields
from fieldshuffle.gridness import brandon_gridness, fast_gridness, gridness4
from fieldshuffle.imgproc import imrotate_bilinear, rotation_operator
from fieldshuffle.parallel import run_cells
from fieldshuffle.sac import xpearson
from fieldshuffle.shuffle import (
    FieldShuffleError,
    ShufflePlan,
    draw_shuffle,
    shuf_fields_batch,
    shuf_fields_reference,
)
from fieldshuffle.smoothing import make_smooth_ratemap
from test_gridness import hex_map, square_map
from test_shuffle import random_case


def map_zoo(n_total=300, seed=0):
    """>= 300 rate-like maps: hex grids (varied spacing/phase/ellipticity/orientation),
    square grids, smoothed noise, blobby cells and maps with NaN / unvisited regions."""
    rng = np.random.default_rng(seed)
    maps = []
    sizes = (36, 41, 45)
    for k in range(n_total):
        n = sizes[k % 3]
        kind = k % 6
        yy, xx = np.mgrid[:n, :n]
        if kind == 0:
            m = hex_map(n, lam=7 + rng.random() * 14, phase=tuple(rng.random(2) * 8), stretch=1 + rng.random() * 0.4, rot=rng.random() * 60)
        elif kind == 1:
            m = square_map(n, lam=7 + rng.random() * 10)
        elif kind == 2:
            m = gaussian_filter(rng.random((n, n)), 1 + rng.random() * 2.5)
        elif kind == 3:
            m = np.zeros((n, n))
            for _ in range(rng.integers(2, 9)):
                m += np.exp(-((yy - rng.random() * n) ** 2 + (xx - rng.random() * n) ** 2) / (2 * (1.5 + rng.random() * 3) ** 2)) * (0.5 + rng.random())
            m = gaussian_filter(m, 0.7)
        elif kind == 4:  # hex with unvisited region(s)
            m = hex_map(n, lam=8 + rng.random() * 8, phase=tuple(rng.random(2) * 8))
            m[rng.integers(0, n // 2) : rng.integers(n // 2, n), : rng.integers(2, 10)] = np.nan
        else:  # blobs + scattered NaN
            m = gaussian_filter(rng.random((n, n)), 2)
            m[rng.random((n, n)) < 0.08] = np.nan
        maps.append((m - np.nanmin(m)) if rng.random() < 0.5 else m)
    return maps


@pytest.fixture(scope="module")
def zoo():
    maps = map_zoo(300)
    sacs = [xpearson(m) for m in maps]  # faithful (direct) SACs
    return maps, sacs


def _group(sacs):
    by = {}
    for i, s in enumerate(sacs):
        by.setdefault(s.shape, []).append(i)
    return by


@pytest.mark.parametrize("legacy", [False, True])
def test_fast_gridness_batch_equals_faithful_300_maps(zoo, legacy):
    maps, sacs = zoo
    assert len(sacs) >= 300
    worst = 0.0
    for shape, idx in _group(sacs).items():
        s, e, g = fast_gridness_batch(np.stack([sacs[i] for i in idx]), legacy)
        for j, i in enumerate(idx):
            rs, re_, rg = fast_gridness(sacs[i], legacy)
            for a, b in ((s[j], rs), (e[j], re_), (g[j], rg)):
                assert (np.isnan(a) == np.isnan(b)), (i, a, b)
                if not np.isnan(a):
                    worst = max(worst, abs(a - b))
    print(f"fast_gridness_batch vs faithful (legacy={legacy}): max abs diff {worst:.3g}")
    assert worst <= 1e-10


def test_brandon_batch_equals_faithful(zoo):
    maps, sacs = zoo
    sel = list(range(0, 300, 3))  # 100 maps
    worst = 0.0
    for shape, idx in _group([sacs[i] for i in sel]).items():
        ii = [sel[k] for k in idx]
        bs, be = brandon_gridness_batch(np.stack([sacs[i] for i in ii]))
        for j, i in enumerate(ii):
            rs, re_ = brandon_gridness(sacs[i])
            for a, b in ((bs[j], rs), (be[j], re_)):
                assert np.isnan(a) == np.isnan(b)
                if not np.isnan(a):
                    worst = max(worst, abs(a - b))
    print("brandon batch max abs diff", worst)
    assert worst <= 1e-10


def test_gridness4_batch_types_nan_slots(zoo):
    maps, sacs = zoo
    s = np.stack([sacs[i] for i in range(0, 300, 3)[:6]])
    full, _ = gridness4_batch(s)
    part, _ = gridness4_batch(s, types=("std", "exp"))
    assert np.allclose(part[:, [0, 2]], full[:, [0, 2]], equal_nan=True)
    assert np.isnan(part[:, [1, 3]]).all()
    ref = np.array([gridness4(x) for x in s])
    assert np.allclose(full, ref, atol=1e-10, equal_nan=True)


def test_smoothing_batch_vs_faithful():
    rng = np.random.default_rng(1)
    worst = 0
    for trial in range(8):
        ny, nx = (50, 50) if trial % 2 == 0 else (53, 47)
        pos = rng.integers(1, 5, size=(ny, nx)).astype(float)
        pos[rng.random((ny, nx)) < 0.1] = 0
        pos[:, :4] = 0
        spk = np.floor(rng.random((ny, nx)) ** 6 * 3) * (pos > 0)
        stack = np.stack([np.floor(rng.random((ny, nx)) ** 7 * 3) * (pos > 0) for _ in range(5)] + [spk])
        for kt, ks in (("gaus", 1.5), ("gaus", 3.0), ("boxcar", 3)):
            rb = make_smooth_ratemap_batch(pos, stack, ks, kt)
            for k in range(len(stack)):
                rf = make_smooth_ratemap(pos, stack[k], ks, kt)[0]
                assert (np.isnan(rf) == np.isnan(rb[k])).all()
                worst = max(worst, np.nanmax(np.abs(rf - rb[k])) / max(np.nanmax(rf), 1e-300))
    # stacks of (pos, spk) pairs
    pos_stack = np.stack([pos, pos[::-1]])  # permuted dwell (static pattern differs: only for shape test)
    rb = make_smooth_ratemap_batch(pos_stack, np.stack([spk, spk[::-1]]), 1.5, "gaus")
    assert rb.shape == (2,) + pos.shape
    print("smoothing batch max rel diff", worst)
    assert worst <= 1e-10


def test_xpearson_fft_vs_direct_and_downstream(zoo):
    maps, sacs = zoo
    idx = [i for i in range(300) if maps[i].shape == (36, 36)][:60]
    sf, flags = xpearson_auto_batch(np.stack([maps[i] for i in idx]), "fft", return_flags=True)
    worst_sac, worst_g, n_bad_b = 0.0, 0.0, 0
    for j, i in enumerate(idx):
        d = np.abs(sf[j] - sacs[i])
        fin = np.isfinite(sf[j]) & np.isfinite(sacs[i])
        worst_sac = max(worst_sac, d[fin].max())
        a = gridness4_batch(sf[j][None], legacy_peaks=False)[0][0]
        b = gridness4_batch(sacs[i][None], legacy_peaks=False)[0][0]
        worst_g = max(worst_g, np.nanmax(np.abs(a - b)[[0, 2]]))  # std, exp
        n_bad_b += int(np.nanmax(np.abs(a - b)[[1, 3]]) > 1e-8)
    print(f"xpearson fft vs direct: max abs diff (finite, all lags) {worst_sac:.3g}; downstream std/exp gridness {worst_g:.3g}; "
          f"brandon maps differing >1e-8: {n_bad_b}/{len(idx)}; fallback flagged {flags.mean():.2f}")
    assert worst_g <= 1e-8
    # Brandon resamples the whole SAC (incl. the n=2..5 overlap lags where FFT round-off is
    # amplified) and reacts chaotically to ties of perfectly periodic maps: demand 90%
    assert n_bad_b <= 0.1 * len(idx)
    # unflagged maps: the raw FFT autocorrelogram itself is accurate in the bulk
    _, fl = xpearson_auto_batch(np.stack([maps[i] for i in idx]), "fft", robust=True, return_flags=True)
    s2 = xpearson_auto_batch(np.stack([maps[i] for i in idx]), "fft", robust=False)
    ref = np.stack([sacs[i] for i in idx])
    ok = np.isfinite(s2) & np.isfinite(ref) & ~fl[:, None, None]
    frac = np.mean(np.abs(s2 - ref)[ok] < 1e-6)
    print('unflagged maps: fraction of lags within 1e-6 (raw FFT):', frac)
    assert frac > 0.995


@pytest.mark.parametrize("shape", [(31, 31), (30, 41), (105, 105)])
@pytest.mark.parametrize("edge", ["fill_blend", "hard"])
def test_rotation_operator_equals_imrotate(shape, edge):
    a = np.random.default_rng(0).random(shape)
    for ang in (60, 120, 30, 90, 150, 17.3, 180):
        R = rotation_operator(shape, ang, edge)
        ref = imrotate_bilinear(a, ang, "crop", edge=edge)
        assert np.abs((R @ a.ravel()).reshape(shape) - ref).max() < 1e-14


def random_label_case(rng):
    ny, nx = rng.integers(5, 15, size=2)
    kind = rng.integers(0, 4)
    k = {0: 1, 1: 3, 2: int(rng.integers(5, 25)), 3: 2}[kind]  # single, few, many tiny, two
    ws = rng.integers(0 if rng.random() < 0.5 else 1, k + 1, size=(ny, nx))
    if kind == 0:
        ws[:] = 1
    rm = rng.random((ny, nx))
    rm[rng.random((ny, nx)) < 0.3] = 0.0
    static = np.flatnonzero((rng.random(ny * nx) < rng.choice([0.0, 0.1, 0.3])))
    return ws, rm, static


def test_shuffle_plan_bit_identical_to_reference_300_cases():
    rng = np.random.default_rng(77)
    n_ok = n_err = 0
    cases = 0
    while cases < 400:
        if cases % 2 == 0:  # realistic segmentations incl. walls, unvisited bins
            pos, spk = random_case(rng)
            seg = segment_fields(pos, spk, 3.0)
            shape, fields, static = seg.shape, seg.fields, seg.static_bin
        else:  # arbitrary label maps: single field, label-0 field, many tiny fields
            ws, rm, st = random_label_case(rng)
            shape, fields, static = ws.shape, bin_memb_loc(ws, rm), st
        n_mov = shape[0] * shape[1] - len(static)
        if len(fields) > n_mov or n_mov == 0:
            continue
        cases += 1
        for fix in (False, True) if cases % 7 == 0 else (False,):
            d = draw_shuffle(rng, len(fields), n_mov)
            plan = ShufflePlan(shape, fields, static, fix)
            try:
                ref = shuf_fields_reference(shape, fields, static, d, fix_reflection=fix)
            except FieldShuffleError:
                with pytest.raises(FieldShuffleError):
                    plan.shuffle(d)
                n_err += 1
                continue
            assert np.array_equal(ref, plan.shuffle(d))
            n_ok += 1
    print("plan vs reference: identical", n_ok, "matching errors", n_err)
    assert n_ok >= 300


def test_shuffle_plan_lazy_extension_bit_identical(monkeypatch):
    """force the lazy placement order to start with the first shell only, so that nearly every
    field extends its order many times; must stay bit-identical to the reference (incl. errors)"""
    monkeypatch.setattr(ShufflePlan, "PREFIX", (0, 1))
    rng = np.random.default_rng(78)
    n_ok = n_err = 0
    for case in range(120):
        if case % 2 == 0:
            pos, spk = random_case(rng)
            seg = segment_fields(pos, spk, 3.0)
            shape, fields, static = seg.shape, seg.fields, seg.static_bin
        else:
            ws, rm, st = random_label_case(rng)
            shape, fields, static = ws.shape, bin_memb_loc(ws, rm), st
        n_mov = shape[0] * shape[1] - len(static)
        if len(fields) > n_mov or n_mov == 0:
            continue
        fix = case % 5 == 0
        plan = ShufflePlan(shape, fields, static, fix)
        for _ in range(3):
            d = draw_shuffle(rng, len(fields), n_mov)
            try:
                ref = shuf_fields_reference(shape, fields, static, d, fix_reflection=fix)
            except FieldShuffleError:
                with pytest.raises(FieldShuffleError):
                    plan.shuffle(d)
                n_err += 1
                continue
            assert np.array_equal(ref, plan.shuffle(d))
            n_ok += 1
    assert n_ok >= 150


def test_label_zero_field_covered():
    ws = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 1, 1]])
    rm = np.random.default_rng(0).random((3, 4))
    fields = bin_memb_loc(ws, rm)
    assert fields[0].label == 0
    rng = np.random.default_rng(1)
    for _ in range(30):
        d = draw_shuffle(rng, len(fields), 12)
        assert np.array_equal(shuf_fields_reference((3, 4), fields, [], d), ShufflePlan((3, 4), fields, []).shuffle(d))


def test_shuf_fields_batch_matches_reference_draws():
    pos, spk = random_case(np.random.default_rng(4))
    seg = segment_fields(pos, spk, 3.0)
    n_mov = pos.size - seg.static_bin.size
    if not seg.fields:
        pytest.skip("no fields")
    out = shuf_fields_batch(seg, 5, 6)
    rng = np.random.default_rng(5)
    for row in out:
        d = draw_shuffle(rng, len(seg.fields), n_mov)
        assert np.array_equal(row, shuf_fields_reference(seg.shape, seg.fields, seg.static_bin, d))


def _sq(x, ss):
    return float(np.random.default_rng(ss).random() + x)


def test_run_cells_deterministic_and_job_cap():
    a = run_cells(_sq, [1, 2, 3, 4, 5], n_jobs=1, seed=3)
    b = run_cells(_sq, [1, 2, 3, 4, 5], n_jobs=2, seed=3)
    assert a == b
    with pytest.raises(ValueError):
        run_cells(_sq, [1, 2], n_jobs=4)


def _both(sac, legacy):
    f = gridness4(sac, legacy)
    b = gridness4_batch(sac[None], legacy)[0][0]
    return f, b


@pytest.mark.parametrize("legacy", [False, True])
def test_silent_and_constant_sacs_are_nan_in_both_backends(legacy):
    rm = np.zeros((50, 50))
    rm[:, :3] = np.nan
    sacs = [xpearson(rm), xpearson(np.zeros((30, 30))), xpearson(np.full((30, 30), np.nan)), np.full((41, 41), -1.0), np.full((41, 41), 0.3), np.full((41, 41), np.nan)]
    for sac in sacs:
        f, b = _both(sac, legacy)
        assert np.isnan(f).all(), f
        assert np.isnan(b).all(), b


@pytest.mark.parametrize("legacy", [False, True])
def test_near_constant_sacs_fast_equals_faithful(legacy):
    rng = np.random.default_rng(0)
    for amp in (1e-15, 1e-13, 1e-11, 1e-9, 1e-6):
        base = np.full((45, 45), -1.0)
        sac = base + amp * rng.standard_normal(base.shape)
        f, b = _both(sac, legacy)
        assert np.allclose(f, b, atol=1e-8, equal_nan=True), (amp, f, b)
    # near-constant after Brandon-style regularisation of a silent map (critic probe p7)
    from fieldshuffle.gridness import brandon_reg_ecc

    rm = np.zeros((50, 50))
    rm[:, :3] = np.nan
    r1, r2 = brandon_reg_ecc(xpearson(rm))
    from fieldshuffle.gridness import fast_gridness

    for r in (r1, r2):
        a = fast_gridness(r, legacy)
        b = fast_gridness_batch(r[None], legacy)
        assert np.allclose(a[:2], [b[0][0], b[1][0]], atol=1e-8, equal_nan=True)


@pytest.mark.parametrize("legacy", [False, True])
def test_sparse_maps_few_spikes_fast_equals_faithful(legacy):
    from fieldshuffle.binning import bin_dwell, bin_spikes

    rng = np.random.default_rng(5)
    path = np.clip(np.cumsum(rng.normal(0, 1.2, (30000, 2)), axis=0) % 100, 0, 100)
    bx = bin_dwell(path, (0, 100, 0, 100), 2.0)
    for k in range(30):
        spk = np.sort(rng.integers(1, 30000, int(rng.integers(0, 6))))
        rm = make_smooth_ratemap(bx, bin_spikes(path, (0, 100, 0, 100), 2.0, spk), 1.5, "gaus")[0]
        f, b = _both(xpearson(rm), legacy)
        assert np.allclose(f, b, atol=1e-8, equal_nan=True), (k, f, b)


@pytest.mark.parametrize("legacy", [False, True])
def test_fast_master_equals_faithful_current_and_legacy_peaks(legacy):
    from test_master_fast import WIN, cell
    from fieldshuffle.master import master_analysis

    path, spk = cell(12, 5.0, 21)
    a = master_analysis(path, spk, 2.0, 8, WIN, rng=4, backend="faithful", seeding="per_shuffle", legacy_peaks=legacy)
    b = master_analysis(path, spk, 2.0, 8, WIN, rng=4, backend="fast", legacy_peaks=legacy)
    assert np.allclose(a.grid_frm_shuff, b.grid_frm_shuff, atol=1e-8, equal_nan=True)
