"""Rotor positions of a 3-D sweep in parallel worker processes (see motorlab.fem.parallel)."""
from __future__ import annotations

import hashlib
import pickle

import numpy as np

from ..fem import parallel as _p2

_MODELS: dict = {}


def _work(key, blob, alphas, currents, kw):
    fem = _MODELS.get(key)
    if fem is None:
        from .motor import MotorFEM3D
        fem = MotorFEM3D(**pickle.loads(blob))
        _MODELS.clear()
        _MODELS[key] = fem
    return fem._sweep_serial(alphas, currents, **kw)


def sweep(fem, alphas, currents, workers: int, kw: dict) -> list:
    blob = pickle.dumps(fem._ctor_args)
    key = hashlib.sha1(blob).hexdigest()
    n = len(alphas)
    workers = min(workers, n)
    bounds = np.linspace(0, n, workers + 1).round().astype(int)
    pool = _p2._pool(workers)
    futs = [pool.submit(_work, key, blob, alphas[a:b], currents[a:b], kw)
            for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    out = []
    for f in futs:
        out.extend(f.result())
    return out
