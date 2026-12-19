"""Test-plan item 2: equivalence with MATLAB outputs stored in firstCellFig1.mat.

Tests marked `ref` need the raw example-cell data in refdata/ (not distributed). The others use
tests/data/matlab_firstcell_derived.npz (the stored rate maps and MATLAB gridness values only)."""
import numpy as np
import pytest
from scipy import stats

from gridscore._util import prctile
from gridscore.binning import bin_dwell, bin_spikes
from gridscore.fields import segment_fields
from gridscore.gridness import gridness4
from gridscore.sac import xpearson
from gridscore.shuffle import apply_shuffle, draw_shuffle, shuf_fields
from gridscore.smoothing import make_smooth_ratemap


@pytest.mark.ref
def test_2a_rm_reconstruction(first_cell, first_cell_rm):
    """Cluster id 1 of exactCut (tetrode id 2) reproduces allRm{1}; no other id does."""
    c = first_cell
    ref = c["maps"][0]
    bxy, _, rm = first_cell_rm
    assert rm.shape == ref.shape == (53, 53)
    assert (np.isnan(rm) == np.isnan(ref)).all()
    d = np.nanmax(np.abs(rm - ref))
    assert d < 1e-10 * np.nanmax(np.abs(ref))
    # no other cluster reproduces it
    for k in np.unique(c["exact_cut"]):
        if k == c["cluster"]:
            continue
        spk = bin_spikes(c["xy"], c["window"], c["bin_size"], c["pos_sample"][c["exact_cut"] == k])
        rm_k, _, _ = make_smooth_ratemap(bxy, spk, 1.5, "gaus")
        assert np.nanmax(np.abs(rm_k - ref)) > 1e-3


from conftest import SCIPY_MATLAB_EXACT  # noqa: E402

_BRANDON_XFAIL = pytest.mark.xfail(not SCIPY_MATLAB_EXACT, strict=False,
                                   reason="exact MATLAB Brandon values need scipy >= 1.16 (see conftest)")


@pytest.mark.parametrize("gtype,name", [pytest.param(k, n, marks=_BRANDON_XFAIL) if "brandon" in n else (k, n)
                                        for k, n in enumerate(["std", "brandon_std", "exp", "brandon_exp"])])
def test_2b_gridness_of_stored_maps(matlab_derived, first_cell_g4_legacy, gtype, name):
    """gridness4 (legacy peaks) of the 201 stored maps == stored grid / gridFrmShuff."""
    got = first_cell_g4_legacy[gtype]
    want = matlab_derived["stored"][gtype]
    both_nan = np.isnan(got) & np.isnan(want)
    diff = np.where(both_nan, 0.0, np.abs(got - want))
    assert np.nanmax(diff) < 1e-10, f"{name}: max abs diff {np.nanmax(diff):.3g}"
    assert (np.isnan(got) == np.isnan(want)).all()


def test_2b_pval_stored_consistent(matlab_derived):
    """2d: pVal == hazen prctile of gridFrmShuff (exact)."""
    c = matlab_derived
    for k in range(4):
        for s in range(2):
            want = c["p_val"][k, s]
            got = prctile(c["grid_frm_shuff"][k, s, :], 95)
            assert abs(got - want) < 1e-12


def test_2c_current_vs_legacy_peaks(first_cell_sacs, first_cell_g4_legacy):
    """Current peak definition (>0 only) vs legacy: report/limit the differences."""
    cur = np.array([gridness4(s, legacy_peaks=False) for s in first_cell_sacs]).T
    leg = first_cell_g4_legacy
    changed = np.abs(cur - leg) > 1e-10
    print("2c: values changed by the post-2017 peak rule:", changed.sum(), "of", changed.size)
    print("2c: per type changed:", changed.sum(axis=1), "max abs change", np.nanmax(np.abs(cur - leg), axis=1))
    assert np.isfinite(cur).mean() > 0.99
    assert np.nanmax(np.abs(cur)) < 2.5


def test_2d_pval_of_our_gridness(matlab_derived, first_cell_g4_legacy):
    """pVal recomputed from OUR gridness of the stored shuffled maps == stored pVal."""
    g = first_cell_g4_legacy
    for k in range(4):
        for s in range(2):
            ours = prctile(g[k, 1 + 100 * s : 101 + 100 * s], 95)
            assert abs(ours - matlab_derived["p_val"][k, s]) < 1e-10


@pytest.mark.ref
@pytest.mark.slow
def test_2e_statistical_shuffles(first_cell, first_cell_rm):
    """Our field/time shuffles of the reconstructed cell vs the 100 stored ones."""
    from gridscore.master import time_shuffle_spk_pos

    c = first_cell
    bxy, bspk, rm0 = first_cell_rm
    n = 300
    rng = np.random.default_rng(2017)
    seg = segment_fields(bxy, bspk, 3.0)
    n_mov = bxy.size - seg.static_bin.size
    gf, gt = [], []
    n_pos = c["xy"].shape[0]
    spk = c["pos_sample"][c["exact_cut"] == c["cluster"]]
    lo, hi = 30 * 50, (n_pos / 3000 * 60 - 30) * 50
    for _ in range(n):
        inds = shuf_fields(seg, draws=draw_shuffle(rng, len(seg.fields), n_mov))
        sb, ss = apply_shuffle(bxy, inds), apply_shuffle(bspk, inds)
        # invariants of the field shuffle
        assert np.isnan(make_smooth_ratemap(sb, ss, 1.5, "gaus")[0]).sum() == np.isnan(rm0).sum()
        assert ss.sum() == bspk.sum() and np.isclose(sb.sum(), bxy.sum())
        rm, _, _ = make_smooth_ratemap(sb, ss, 1.5, "gaus")
        gf.append(gridness4(xpearson(rm), legacy_peaks=True))
        rot = time_shuffle_spk_pos(spk, n_pos, np.ceil(rng.random() * (hi - lo) + lo), 100)
        rm_t, _, _ = make_smooth_ratemap(bxy, bin_spikes(c["xy"], c["window"], c["bin_size"], rot), 1.5, "gaus")
        gt.append(gridness4(xpearson(rm_t), legacy_peaks=True))
    gf, gt = np.array(gf).T, np.array(gt).T
    out = {}
    for name, ours, stored in (("field", gf, c["stored"][:, 101:]), ("time", gt, c["stored"][:, 1:101])):
        for k, gn in ((0, "std"), (2, "exp")):
            ks = stats.ks_2samp(ours[k], stored[k]).pvalue
            mw = stats.mannwhitneyu(ours[k], stored[k]).pvalue
            out[(name, gn)] = (ks, mw)
            print(f"2e {name:5s} {gn:4s} KS p={ks:.3f} MWU p={mw:.3f}  mean ours {ours[k].mean():.3f} stored {stored[k].mean():.3f}")
            assert ks > 0.01 and mw > 0.01, (name, gn, ks, mw)


@_BRANDON_XFAIL
def test_fast_layer_vs_stored_matlab_gridness(matlab_derived, first_cell_sacs):
    """Phase 2: the batched gridness (legacy peaks) reproduces the stored MATLAB values of
    all 201 maps, and the FFT autocorrelogram of the stored maps does too."""
    from gridscore.fast import gridness4_batch, xpearson_auto_batch

    stored = matlab_derived["stored"].T
    got = gridness4_batch(np.stack(first_cell_sacs), legacy_peaks=True)[0]
    d = np.where(np.isnan(got) & np.isnan(stored), 0, np.abs(got - stored))
    print("fast gridness4_batch vs MATLAB stored: max abs diff per type", np.nanmax(d, axis=0))
    assert np.nanmax(d) < 1e-10
    sf = xpearson_auto_batch(np.stack(matlab_derived["maps"]), "fft")
    got = gridness4_batch(sf, legacy_peaks=True)[0]
    d = np.where(np.isnan(got) & np.isnan(stored), 0, np.abs(got - stored))
    print("fft-SAC + fast gridness vs MATLAB stored: max abs diff per type", np.nanmax(d, axis=0))
    assert np.nanmax(d[:, [0, 2]]) < 1e-8
