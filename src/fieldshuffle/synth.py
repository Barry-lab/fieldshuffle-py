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


_CHUNK_CACHE: dict = {}


def load_pos_chunks(path):
    """Load ``posChunks`` (3000 x 2 x 200) from a .mat file (cached per process)."""
    if path not in _CHUNK_CACHE:
        import scipy.io as sio

        _CHUNK_CACHE[path] = np.asarray(sio.loadmat(path)["posChunks"], dtype=float)
    return _CHUNK_CACHE[path]


def run_cell(task, ss):
    """One synthetic cell (module level so it can be pickled): path, spike train, analysis.

    ``task`` = dict(scale, pos_chunks (array or .mat path), n_shuf, backend, types, kw).
    Randomness: ``ss.spawn(2)`` -> (generator for path/fields/spikes, seed for the analysis)."""
    chunks = task["pos_chunks"]
    if isinstance(chunks, str):
        chunks = load_pos_chunks(chunks)
    s_gen, s_an = ss.spawn(2)
    rng = np.random.default_rng(s_gen)
    scl = task["scale"]
    path = make_path(chunks, rng)
    nf = n_fields(scl, rng)
    spk_t = gen_spike_train(nf, scl * SG2GSC, T_STP, PK_RATE, path, rng)
    spk_pos = np.ceil(spk_t * 50).astype(np.int64)
    kw = dict(task.get("kw", {}))
    if task["backend"] == "fast":
        kw["gridness_types"] = task["types"]
    res = master_analysis(
        path, spk_pos, BIN_SIZE_CM, task["n_shuf"], WINDOW_CM, 50.0, rng=s_an, backend=task["backend"], **kw
    )
    return res.grid, res.p_val, res.grid_frm_shuff, res.grid_scl, len(spk_pos), nf


def run_synthetic(
    scales,
    n_cells,
    n_shuf,
    rng,
    pos_chunks,
    backend="fast",
    types=("std", "brandon", "exp", "brandon_exp"),
    n_jobs=1,
    progress=None,
    **kw,
):
    """Loop of ``genSynData_masterLoop`` over ``scales`` x ``n_cells``.

    Returns ``grid`` (nScales, nCells, 4), ``p_val`` (nScales, nCells, 4, 2) and
    ``grid_frm_shuff`` (nScales, nCells, 4, 2, n_shuf) in MATLAB layout.  Every cell gets its
    own child ``SeedSequence`` of ``rng`` so the result is independent of ``n_jobs``.
    ``pos_chunks`` may be an array or the path of ``posChunks.mat``; ``types`` (fast backend)
    selects the gridness types computed (others NaN)."""
    from .parallel import as_seed_sequence, run_cells

    tasks = [
        dict(scale=float(scl), pos_chunks=pos_chunks, n_shuf=n_shuf, backend=backend, types=tuple(types), kw=kw)
        for scl in scales
        for _ in range(n_cells)
    ]
    out = run_cells(run_cell, tasks, n_jobs=n_jobs, seed=as_seed_sequence(rng), progress=progress)
    ns = len(scales)
    grid = np.zeros((ns, n_cells, 4))
    p_val = np.zeros((ns, n_cells, 4, 2))
    gfs = np.zeros((ns, n_cells, 4, 2, n_shuf))
    for k, (g, p, gs, _, _, _) in enumerate(out):
        i, j = divmod(k, n_cells)
        grid[i, j], p_val[i, j], gfs[i, j] = g, p, gs
    return grid, p_val, gfs
