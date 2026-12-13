"""Space-filling samples of the unit hypercube."""
from __future__ import annotations

import numpy as np


def as_rng(seed) -> np.random.Generator:
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def sample_unit(n: int, dim: int, seed=None, method: str = "lhs") -> np.ndarray:
    rng = as_rng(seed)
    if n <= 0:
        return np.empty((0, dim))
    if method == "uniform":
        return rng.random((n, dim))
    if method == "lhs":
        # one point per stratum on every axis, random position inside the stratum
        u = (rng.random((n, dim)) + np.arange(n)[:, None]) / n
        for j in range(dim):
            u[:, j] = u[rng.permutation(n), j]
        return u
    if method == "sobol":
        from scipy.stats import qmc
        eng = qmc.Sobol(dim, scramble=True, seed=rng)
        m = int(np.ceil(np.log2(n)))
        return eng.random_base2(m)[:n]
    raise ValueError("method must be 'lhs', 'sobol' or 'uniform'")
