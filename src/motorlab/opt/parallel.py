"""Process-pool evaluation of models.

Uses fork so that problems holding closures (not picklable) work: the problem
is published in a module global before the pool is created and inherited by
the workers.  Where fork is unavailable the models are computed serially.
"""
from __future__ import annotations

import multiprocessing as mp
import weakref

_PROBLEM = None
_BLAS_LIMIT = None
_POOLS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _init():
    # one BLAS thread per worker: the pool already uses every core, and BLAS threads
    # fighting over them make the pool slower than a serial run
    try:
        from .gp import blas_threads
        global _BLAS_LIMIT
        _BLAS_LIMIT = blas_threads(1)        # kept alive: closing it would restore the threads
        _BLAS_LIMIT.__enter__()
    except Exception:
        pass


def _work(design):
    return _PROBLEM._safe_compute(design)


def map_compute(problem, designs: list[dict], workers: int) -> list[tuple]:
    global _PROBLEM
    if "fork" not in mp.get_all_start_methods():
        return [problem._safe_compute(d) for d in designs]
    pool = _POOLS.get(problem)
    if pool is None:
        _PROBLEM = problem
        pool = mp.get_context("fork").Pool(workers, initializer=_init)
        _POOLS[problem] = pool
        weakref.finalize(problem, pool.terminate)
    return pool.map(_work, designs, chunksize=1)


def close(problem) -> None:
    pool = _POOLS.pop(problem, None)
    if pool is not None:
        pool.terminate()
