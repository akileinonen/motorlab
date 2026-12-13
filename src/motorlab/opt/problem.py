"""Optimization problems: objectives, constraints and evaluation records.

Conventions used by every optimizer
-----------------------------------
* All objectives are *minimised* internally: ``Evaluation.f`` holds the value
  for "min" objectives and its negative for "max" objectives.
* Constraints are normalised to ``g <= 0``:
  ``g = (value - limit) / scale`` for "<=" and ``(limit - value) / scale``
  for ">=".  The total violation is ``cv = sum(max(g, 0))``; a design is
  feasible when every ``g <= tol`` (``tol`` defaults to 0).
* A design whose model evaluation fails (geometry does not close, solver
  error, non-finite metric) is recorded with ``failed=True``, ``cv = inf``
  and ``f = +inf``.  Ranking uses Deb's feasibility rules: feasible beats
  infeasible, infeasible designs compare by ``cv``, feasible ones by ``f``.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from .space import Space


class EvaluationError(Exception):
    """Raise inside a model to mark a design as not evaluable."""


@dataclass(frozen=True)
class Objective:
    name: str
    sense: str = "min"             # "min" | "max"
    key: str | None = None         # metric name; defaults to ``name``
    unit: str = ""

    def __post_init__(self):
        if self.sense not in ("min", "max"):
            raise ValueError("sense must be 'min' or 'max'")

    @property
    def metric(self) -> str:
        return self.key or self.name

    @property
    def sign(self) -> float:
        return 1.0 if self.sense == "min" else -1.0

    def to_dict(self) -> dict:
        return {"name": self.name, "sense": self.sense, "key": self.metric, "unit": self.unit}


@dataclass(frozen=True)
class Constraint:
    name: str
    op: str                         # "<=" | ">="
    limit: float
    key: str | None = None          # metric name; defaults to ``name``
    scale: float | None = None      # normalisation; defaults to |limit| (or 1 if limit == 0)
    unit: str = ""

    def __post_init__(self):
        if self.op not in ("<=", ">="):
            raise ValueError("op must be '<=' or '>='")
        if self.scale is not None and not self.scale > 0:
            raise ValueError("scale must be positive")

    @property
    def metric(self) -> str:
        return self.key or self.name

    @property
    def norm(self) -> float:
        if self.scale is not None:
            return self.scale
        return abs(self.limit) if self.limit != 0 else 1.0

    def g(self, value: float) -> float:
        d = value - self.limit if self.op == "<=" else self.limit - value
        return d / self.norm

    def to_dict(self) -> dict:
        return {"name": self.name, "op": self.op, "limit": self.limit, "key": self.metric,
                "scale": self.norm, "unit": self.unit}


@dataclass
class Evaluation:
    """One evaluated design."""
    index: int
    u: np.ndarray                   # snapped unit-cube coordinates
    design: dict                    # decoded design variables
    f: np.ndarray                   # objectives, minimisation form
    g: np.ndarray                   # normalised constraints, feasible when <= 0
    metrics: dict = field(default_factory=dict)
    cv: float = 0.0
    feasible: bool = True
    failed: bool = False
    error: str | None = None

    def to_dict(self, problem: "Problem | None" = None) -> dict:
        d = {
            "index": self.index,
            "design": _jsonable(self.design),
            "u": [float(x) for x in self.u],
            "f": [_num(x) for x in self.f],
            "g": [_num(x) for x in self.g],
            "cv": _num(self.cv),
            "feasible": self.feasible,
            "failed": self.failed,
            "error": self.error,
            "metrics": _jsonable(self.metrics),
        }
        if problem is not None:
            d["objectives"] = {o.name: _num(o.sign * v) for o, v in zip(problem.objectives, self.f)}
            d["violated"] = [c.name for c, v in zip(problem.constraints, self.g)
                             if not v <= problem.feasibility_tol]
        return d


def _num(x):
    x = float(x)
    return x if math.isfinite(x) else None


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return _num(x)
    if x is None or isinstance(x, str):
        return x
    return str(x)


class Problem:
    """A design space, objectives, constraints and a model that maps a design to metrics.

    Subclass and implement :meth:`compute`, or pass ``fn`` (``design dict ->
    metrics dict``).  Evaluations are cached per distinct design and logged in
    :attr:`history` in the order they were first requested.
    """

    name = "problem"

    def __init__(self, space: Space, objectives: Sequence[Objective],
                 constraints: Sequence[Constraint] = (),
                 fn: Callable[[dict], dict] | None = None, name: str | None = None,
                 feasibility_tol: float = 0.0):
        self.space = space
        self.objectives = list(objectives)
        self.constraints = list(constraints)
        if not self.objectives:
            raise ValueError("a problem needs at least one objective")
        self._fn = fn
        if name:
            self.name = name
        self.feasibility_tol = feasibility_tol
        self.history: list[Evaluation] = []
        self._cache: dict[tuple, Evaluation] = {}
        self.n_calls = 0                 # evaluations requested (cache hits included)
        self.eval_time = 0.0
        self.on_evaluation: Callable[[Evaluation], None] | None = None

    # -- to be provided ---------------------------------------------------------
    def compute(self, design: dict) -> dict:
        if self._fn is None:
            raise NotImplementedError
        return self._fn(design)

    # -- sizes --------------------------------------------------------------------
    @property
    def dim(self) -> int:
        return self.space.dim

    @property
    def n_obj(self) -> int:
        return len(self.objectives)

    @property
    def n_con(self) -> int:
        return len(self.constraints)

    @property
    def n_evals(self) -> int:
        """Number of distinct designs evaluated so far."""
        return len(self.history)

    # -- evaluation ---------------------------------------------------------------
    def evaluate_u(self, u) -> Evaluation:
        """Evaluate the design at unit-cube point ``u`` (clipped and snapped)."""
        us = self.space.snap(u)
        design = self.space.decode(us)
        return self._evaluate(us, design)

    def evaluate(self, design: dict) -> Evaluation:
        """Evaluate a design given as a dictionary of variable values."""
        us = self.space.snap(self.space.encode(design))
        return self._evaluate(us, self.space.decode(us))

    def _key(self, us: np.ndarray) -> tuple:
        return tuple(np.round(us, 12).tolist())

    def _evaluate(self, us: np.ndarray, design: dict) -> Evaluation:
        self.n_calls += 1
        key = self._key(us)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        t0 = time.perf_counter()
        metrics: dict = {}
        error = None
        try:
            metrics = dict(self.compute(design))
        except (EvaluationError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        f = np.full(self.n_obj, np.inf)
        g = np.full(self.n_con, np.inf)
        if error is None:
            try:
                f = np.array([o.sign * float(metrics[o.metric]) for o in self.objectives])
                g = np.array([c.g(float(metrics[c.metric])) for c in self.constraints])
            except KeyError as exc:
                raise KeyError(f"model did not return metric {exc} needed by the problem") from None
            if not (np.all(np.isfinite(f)) and np.all(np.isfinite(g))):
                error = "non-finite objective or constraint value"
                f = np.full(self.n_obj, np.inf)
                g = np.full(self.n_con, np.inf)
        failed = error is not None
        cv = math.inf if failed else float(np.sum(np.maximum(g, 0.0)))
        feasible = (not failed) and bool(np.all(g <= self.feasibility_tol))
        ev = Evaluation(index=len(self.history), u=us, design=design, f=f, g=g, metrics=metrics,
                        cv=cv, feasible=feasible, failed=failed, error=error)
        self.eval_time += time.perf_counter() - t0
        self._cache[key] = ev
        self.history.append(ev)
        if self.on_evaluation is not None:
            self.on_evaluation(ev)
        return ev

    def evaluate_batch(self, U) -> list[Evaluation]:
        return [self.evaluate_u(u) for u in np.atleast_2d(np.asarray(U, dtype=float))]

    def reset(self) -> None:
        """Forget all evaluations (fresh run)."""
        self.history, self._cache, self.n_calls, self.eval_time = [], {}, 0, 0.0

    # -- description --------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"name": self.name, "variables": self.space.to_dict(),
                "objectives": [o.to_dict() for o in self.objectives],
                "constraints": [c.to_dict() for c in self.constraints]}


# ---------------------------------------------------------------------------
# ranking helpers shared by all optimizers
# ---------------------------------------------------------------------------
def better(a: Evaluation, b: Evaluation) -> bool:
    """Deb's feasibility rule for single-objective comparison: is ``a`` better than ``b``?"""
    if a.feasible != b.feasible:
        return a.feasible
    if not a.feasible:
        return a.cv < b.cv
    return a.f[0] < b.f[0]


def rank_key(e: Evaluation) -> tuple:
    """Sort key implementing the feasibility rule (first objective)."""
    if e.feasible:
        return (0, float(e.f[0]))
    return (1, float(e.cv))


def best_of(evals: Sequence[Evaluation]) -> Evaluation | None:
    return min(evals, key=rank_key) if len(evals) else None


def dominates(fa: np.ndarray, fb: np.ndarray) -> bool:
    return bool(np.all(fa <= fb) and np.any(fa < fb))


def nondominated_mask(F: np.ndarray) -> np.ndarray:
    """Boolean mask of the non-dominated rows of ``F`` (minimisation). Duplicates are kept once."""
    F = np.asarray(F, dtype=float)
    n = len(F)
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        if not mask[i]:
            continue
        dom = np.all(F[i] <= F, axis=1) & np.any(F[i] < F, axis=1)
        mask &= ~dom
        dup = np.all(F == F[i], axis=1)
        dup[: i + 1] = False
        mask &= ~dup
    return mask


def pareto_of(evals: Sequence[Evaluation]) -> list[Evaluation]:
    """Feasible non-dominated evaluations, sorted by the first objective."""
    feas = [e for e in evals if e.feasible]
    if not feas:
        return []
    F = np.array([e.f for e in feas])
    keep = nondominated_mask(F)
    out = [e for e, k in zip(feas, keep) if k]
    return sorted(out, key=lambda e: tuple(e.f))
