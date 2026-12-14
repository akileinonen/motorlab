"""Rotor positions in parallel worker processes.

The positions of a sweep are independent field problems, so they are split
into contiguous chunks (each chunk keeps its Newton warm starts) and solved by
a persistent pool of worker processes.  Workers are started with the "spawn"
method (safe with threads and with the threaded sparse solver) and keep the
models they have built, so only the first sweep pays the start-up cost.

Because of "spawn", a script that uses ``workers > 1`` must be importable
without side effects, i.e. keep its top-level code under
``if __name__ == "__main__":``.
"""
from __future__ import annotations

import atexit
import hashlib
import multiprocessing as mp
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_POOL = None
_POOL_SIZE = 0
_MODELS: dict = {}            # worker side: key -> MotorFEM


def resolve_workers(workers) -> int:
    if workers in (None, 0, 1):
        return 1
    if workers == "auto":
        return max(1, min(os.cpu_count() or 1, 8))
    return max(1, int(workers))


def _pool(n: int) -> ProcessPoolExecutor:
    global _POOL, _POOL_SIZE
    if _POOL is None or _POOL_SIZE < n:
        shutdown()
        # one solver thread per worker: the processes already use every core
        keep = {k: os.environ.get(k) for k in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}
        os.environ.update({k: "1" for k in keep})
        try:
            _POOL = ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"))
            list(_POOL.map(_noop, range(n)))            # start the workers now
        finally:
            for k, v in keep.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        _POOL_SIZE = n
    return _POOL


def shutdown() -> None:
    global _POOL, _POOL_SIZE
    if _POOL is not None:
        _POOL.shutdown(wait=False, cancel_futures=True)
    _POOL, _POOL_SIZE = None, 0


atexit.register(shutdown)


def _noop(i):
    return i


def _work(key: str, blob: bytes, alphas, currents, kw):
    fem = _MODELS.get(key)
    if fem is None:
        from .motor import MotorFEM
        args = pickle.loads(blob)
        fem = MotorFEM(**args)
        if len(_MODELS) >= 4:
            _MODELS.pop(next(iter(_MODELS)))
        _MODELS[key] = fem
    return fem._sweep_serial(alphas, currents, **kw)


def sweep(fem, alphas, currents, workers: int, kw: dict) -> list:
    """Solve the positions in ``workers`` processes; returns Solutions in order."""
    blob = pickle.dumps(fem._ctor_args)
    key = hashlib.sha1(blob).hexdigest()
    n = len(alphas)
    workers = min(workers, n)
    bounds = np.linspace(0, n, workers + 1).round().astype(int)
    pool = _pool(workers)
    futs = [pool.submit(_work, key, blob, alphas[a:b], currents[a:b], kw)
            for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    out = []
    for f in futs:
        out.extend(f.result())
    return out
