"""Space-filling sampling: the baseline every other optimizer must beat."""
from __future__ import annotations

import time

from ..result import Result, finish
from ..sampling import as_rng


def random_search(problem, budget: int, seed: int = 0, callback=None, method: str = "lhs",
                  **options) -> Result:
    if options:
        raise TypeError(f"unknown options: {sorted(options)}")
    t0, i0, c0 = time.perf_counter(), problem.n_evals, problem.n_calls
    U = problem.space.sample(budget, as_rng(seed), method)
    evals = []
    msg = "budget exhausted"
    CH = 4 * max(problem.workers, 1)
    for i, u in enumerate(U):
        if i % CH == 0:
            problem.prefetch(U[i:i + CH])
        evals.append(problem.evaluate_u(u))
        if callback is not None and callback(evals):
            msg = "stopped by callback"
            break
    return finish("random", problem, seed, {"method": method}, i0, c0, t0, msg, extra=evals)
