"""Optimizer registry.

Every optimizer is a function

    optimizer(problem, budget, seed=0, callback=None, **options) -> Result

``budget`` is the maximum number of evaluations it may *request* from the
problem (``problem.evaluate_u`` calls; cache hits count, so runs always
terminate).  ``callback(evaluations_so_far)`` may return ``True`` to stop
early.
"""
from __future__ import annotations

from importlib import import_module

_REGISTRY = {
    # name: (module, function, kind, description)
    "random": ("random_search", "random_search", "any",
               "Space-filling sampling (LHS / Sobol). Baseline and design-of-experiments."),
    "de": ("de", "differential_evolution", "single",
           "Differential evolution with feasibility rules. Robust global search."),
    "cmaes": ("cmaes", "cmaes", "single",
              "CMA-ES. Efficient on smooth, ill-conditioned continuous problems."),
    "gradient": ("gradient", "gradient", "single",
                 "Multi-start SLSQP with finite-difference gradients. Fast local refinement."),
    "bayes": ("bayes", "bayes", "any",
              "Gaussian-process Bayesian optimization. Best when evaluations are expensive."),
    "nsga2": ("nsga2", "nsga2", "any",
              "NSGA-II with constrained domination. Pareto fronts for 2 or more objectives."),
}


def available() -> dict:
    return {k: {"kind": v[2], "description": v[3]} for k, v in _REGISTRY.items()}


def get_optimizer(name: str):
    if name not in _REGISTRY:
        raise KeyError(f"unknown optimizer {name!r}; available: {sorted(_REGISTRY)}")
    mod, fn = _REGISTRY[name][:2]
    return getattr(import_module(f"{__name__}.{mod}"), fn)


def run(problem, algorithm: str, budget: int, seed: int = 0, callback=None, **options):
    """Run ``algorithm`` on ``problem`` and return its :class:`~motorlab.opt.result.Result`."""
    kind = _REGISTRY.get(algorithm, (None, None, "any"))[2]
    if kind == "single" and problem.n_obj != 1:
        raise ValueError(f"{algorithm} handles one objective; the problem has {problem.n_obj}")
    return get_optimizer(algorithm)(problem, int(budget), seed=seed, callback=callback, **options)
