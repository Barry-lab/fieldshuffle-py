"""Synthetic 'blobby' cells: ports of ``genSynData_masterLoop.m`` and
``genSynData_spkTrain.m``."""
from __future__ import annotations

import numpy as np

from ._util import matlab_round
from .master import master_analysis

PK_RATE = 10.0
T_STP = 1 / 500
SG2GSC = 0.1250
N_FLD2GSC = 2 / np.tan(np.deg2rad(60))
BIN_SIZE_CM = 2.0
WINDOW_CM = (0.0, 100.0, 0.0, 100.0)


def make_path(pos_chunks, rng, n_chunks=20):
    """Concatenate ``n_chunks`` distinct random 1-min chunks of ``posChunks``
    (shape (nPosSampPerChunk, 2, nChunk)) into a (T, 2) path [x, y] in cm."""
    pos_chunks = np.asarray(pos_chunks, dtype=float)
    sel = rng.permutation(pos_chunks.shape[2])[:n_chunks]
    return np.concatenate([pos_chunks[:, :, k] for k in sel], axis=0)


def n_fields(g_scl, rng):
    """``nFld = (100/gScl)^2 * 2/tand(60); nFld = round(nFld) + (rand < rem(nFld,1))``.
    NB MATLAB *adds* the probabilistic extra on top of ``round`` (kept)."""
    x = (100.0 / g_scl) ** 2 * N_FLD2GSC
    return int(matlab_round(x) + (rng.random() < np.fmod(x, 1.0)))


def gen_spike_train(n_fld, sgm, t_stp, pk_rate, path, rng):
    """Poisson spike train of ``n_fld`` identical circular gaussian fields placed uniformly
    in [0,100]^2 along ``path`` (cm, 50 Hz).  Returns spike times (s).

    Each pos sample is split into ``0.02/t_stp`` sub-steps; a spike occurs when
    ``rand <= p``; times are ``idx*t_stp`` for the 1-based column-major index into the
    (steps x T) array (as MATLAB ``find``)."""
    n_sub = int(round(0.02 / t_stp))
    if abs(n_sub * t_stp - 0.02) > 1e-12:
        raise ValueError("t_stp must divide exactly into 50 Hz (0.02)")
    path = np.asarray(path, dtype=float)
    centres = rng.random((n_fld, 2)) * 100
    rate = np.zeros(path.shape[0])
    for c in centres:
        d2 = ((path - c) ** 2).sum(axis=1)
        # mvnpdf(path, c, [sgm^2 sgm^2]) * (2 pi sgm^2) == exp(-d2/(2 sgm^2))
        rate += np.exp(-d2 / (2 * sgm**2))
    rate = rate * pk_rate * t_stp
    u = rng.random((n_sub, path.shape[0]))
    hit = u <= rate[None, :]
    idx = np.flatnonzero(hit.ravel(order="F")) + 1
    return idx * t_stp


def run_synthetic(scales, n_cells, n_shuf, rng, pos_chunks, **kw):
    """Loop of ``genSynData_masterLoop``.  Returns ``grid`` (nScales, nCells, 4),
    ``p_val`` (nScales, nCells, 4, 2) and ``grid_frm_shuff`` (nScales, nCells, 4, 2, n_shuf)
    in MATLAB layout.  Single process (phase 1)."""
    rng = np.random.default_rng(rng)
    ns = len(scales)
    grid = np.zeros((ns, n_cells, 4))
    p_val = np.zeros((ns, n_cells, 4, 2))
    gfs = np.zeros((ns, n_cells, 4, 2, n_shuf))
    for i, scl in enumerate(scales):
        for k in range(n_cells):
            path = make_path(pos_chunks, rng)
            nf = n_fields(scl, rng)
            spk_t = gen_spike_train(nf, scl * SG2GSC, T_STP, PK_RATE, path, rng)
            spk_pos = np.ceil(spk_t * 50).astype(np.int64)
            res = master_analysis(
                path, spk_pos, BIN_SIZE_CM, n_shuf, WINDOW_CM, 50.0, rng=rng, **kw
            )
            grid[i, k] = res.grid
            p_val[i, k] = res.p_val
            gfs[i, k] = res.grid_frm_shuff
    return grid, p_val, gfs
