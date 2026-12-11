"""Process-pool helpers.  Never more than 3 worker processes; every task gets its own
child ``SeedSequence`` so results do not depend on ``n_jobs`` or scheduling."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

MAX_JOBS = 3
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def as_seed_sequence(seed):
    """int / None / SeedSequence / Generator -> SeedSequence."""
    if isinstance(seed, np.random.SeedSequence):
        return seed
    if isinstance(seed, np.random.Generator):
        return np.random.SeedSequence(int(seed.integers(0, 2**63 - 1)))
    return np.random.SeedSequence(seed)


def _call(args):
    fn, item, ss = args
    return fn(item, ss)


def run_cells(fn, items, n_jobs=1, seed=0, threads=1, progress=None):
    """``[fn(item_i, SeedSequence_i) for i]`` (order preserved), optionally in a process pool.

    ``fn`` must be a picklable module-level function.  Child seeds are
    ``SeedSequence(seed).spawn(len(items))`` so the result is identical for any ``n_jobs``.
    Workers inherit ``OMP_NUM_THREADS`` etc. = ``threads`` (set before the pool starts).
    ``progress(i_done, n)`` is called in the parent as results arrive (ordered)."""
    n_jobs = int(n_jobs)
    if n_jobs < 1 or n_jobs > MAX_JOBS:
        raise ValueError(f"n_jobs must be in 1..{MAX_JOBS}")
    items = list(items)
    seeds = as_seed_sequence(seed).spawn(len(items))
    if n_jobs == 1 or len(items) <= 1:
        out = []
        for i, (it, ss) in enumerate(zip(items, seeds)):
            out.append(fn(it, ss))
            if progress:
                progress(i + 1, len(items))
        return out
    out = []
    for i, r in enumerate(pool_map(_call, [(fn, it, ss) for it, ss in zip(items, seeds)], n_jobs, threads)):
        out.append(r)
        if progress:
            progress(i + 1, len(items))
    return out


def pool_map(fn, args, n_jobs, threads=1):
    """Ordered ``map`` over a process pool of at most ``min(n_jobs, 3)`` workers (lazy)."""
    n_jobs = int(n_jobs)
    if n_jobs < 1 or n_jobs > MAX_JOBS:
        raise ValueError(f"n_jobs must be in 1..{MAX_JOBS}")
    args = list(args)
    if n_jobs == 1 or len(args) <= 1:
        yield from (fn(a) for a in args)
        return
    saved = {k: os.environ.get(k) for k in _THREAD_VARS}
    for k in _THREAD_VARS:
        os.environ[k] = str(threads)
    try:
        with ProcessPoolExecutor(max_workers=min(n_jobs, len(args))) as ex:
            yield from ex.map(fn, args, chunksize=1)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
