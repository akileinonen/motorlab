"""Result record returned by every optimizer."""
from __future__ import annotations

from dataclasses import dataclass, field

from .problem import Evaluation, Problem, best_of, pareto_of, _jsonable


@dataclass
class Result:
    algorithm: str
    problem: Problem
    seed: int | None
    options: dict
    evaluations: list[Evaluation]          # designs this run requested, in order, no duplicates
    n_calls: int                           # evaluations requested, cache hits included
    wall_time: float = 0.0
    message: str = ""
    trace: list[dict] = field(default_factory=list)   # per-iteration diagnostics

    @property
    def best(self) -> Evaluation | None:
        """Best design by the feasibility rule on the first objective."""
        return best_of(self.evaluations)

    @property
    def pareto(self) -> list[Evaluation]:
        """Feasible non-dominated designs."""
        return pareto_of(self.evaluations)

    @property
    def n_evals(self) -> int:
        return len(self.evaluations)

    @property
    def n_feasible(self) -> int:
        return sum(e.feasible for e in self.evaluations)

    def summary(self) -> dict:
        p = self.problem
        best = self.best
        return {
            "algorithm": self.algorithm, "seed": self.seed, "options": _jsonable(self.options),
            "n_evals": self.n_evals, "n_calls": self.n_calls, "n_feasible": self.n_feasible,
            "n_failed": sum(e.failed for e in self.evaluations),
            "wall_time_s": self.wall_time, "message": self.message,
            "best": best.to_dict(p) if best is not None else None,
            "pareto": [e.to_dict(p) for e in self.pareto] if p.n_obj > 1 else None,
        }


def finish(algorithm: str, problem: Problem, seed, options: dict, start_index: int,
           start_calls: int, t0: float, message: str = "", trace=None,
           extra: list[Evaluation] | None = None) -> Result:
    """Build a Result from everything the problem logged since ``start_index``.

    ``extra`` adds evaluations that were served from the cache (evaluated
    before this run started) but belong to the run.
    """
    import time
    evals = list(problem.history[start_index:])
    if extra:
        seen = {e.index for e in evals}
        evals = [e for e in {x.index: x for x in extra}.values() if e.index not in seen] + evals
        evals.sort(key=lambda e: e.index)
    return Result(algorithm=algorithm, problem=problem, seed=seed, options=dict(options),
                  evaluations=evals, n_calls=problem.n_calls - start_calls,
                  wall_time=time.perf_counter() - t0, message=message, trace=list(trace or []))
