"""NSGA-II: elitist non-dominated sorting genetic algorithm with constraint handling.

Reference: K. Deb, A. Pratap, S. Agarwal, T. Meyarivan, "A fast and elitist
multiobjective genetic algorithm: NSGA-II", IEEE Trans. Evol. Comput. 6(2),
182-197, 2002.  Variation operators: K. Deb, R. B. Agrawal, "Simulated binary
crossover for continuous search space", Complex Systems 9, 1995; K. Deb,
M. Goyal, "A combined genetic adaptive search (GeneAS) for engineering
design", Computer Science and Informatics 26, 1996; bounded forms as in
K. Deb, "Multi-Objective Optimization using Evolutionary Algorithms", Wiley
2001 and Deb's reference C implementation.

One generation
--------------
1. *Mating selection*: binary tournaments on the crowded-comparison operator
   ``i < j  iff  rank_i < rank_j  or (rank_i == rank_j and crowd_i > crowd_j)``.
   Every population member takes part in exactly two tournaments per pass
   (pairs drawn from random permutations), as in the reference code.
2. *Variation*: simulated binary crossover (probability ``p_c`` per pair),
   then polynomial mutation (probability ``p_m`` per variable).
3. *Environmental selection* (mu + lambda): parents and offspring are merged,
   sorted into constrained non-domination fronts, and the next population is
   filled front by front; the last front that does not fit is truncated by
   descending crowding distance.

Constraints use Deb's constrained domination (feasible beats infeasible,
infeasible compare by total violation, feasible by Pareto dominance), so no
penalty parameter is needed.  Failed evaluations (``cv = inf``) are simply
the worst infeasible designs.

Everything runs in the unit cube ``u in [0, 1]^d``.  Discrete variables are
kept at their bin centres; a mutation that leaves a discrete variable in the
same bin is replaced by a step to a neighbouring bin, and offspring that
decode to a design already evaluated in this run are re-mutated instead of
spending budget on a duplicate.  If a whole generation yields no new design
and the space is all-discrete and small, the designs not visited yet are
enumerated, so such a space is searched exhaustively and the run then stops
early ("design space exhausted").

With one objective the fronts are the level sets of the feasibility-rule
ranking, so the algorithm degenerates to an elitist real-coded GA.
"""
from __future__ import annotations

import itertools
import time

import numpy as np

from ..pareto import crowding_distance, fast_non_dominated_sort, hypervolume
from ..result import Result, finish
from ..sampling import as_rng, sample_unit

__all__ = ["nsga2", "sbx_crossover", "polynomial_mutation", "default_pop_size"]

_EPS = 1e-14
_ENUM_LIMIT = 100_000      # all-discrete spaces up to this size can be enumerated


# ---------------------------------------------------------------------------
# variation operators
# ---------------------------------------------------------------------------
def sbx_crossover(P1, P2, rng, eta: float = 15.0, prob_var: float = 0.5,
                  lo: float = 0.0, hi: float = 1.0, bounded: bool = True):
    """Simulated binary crossover (Deb & Agrawal 1995) of parent rows ``P1``, ``P2``.

    For one variable with parents ``y1 < y2`` the children are

        c1 = 0.5 [(y1 + y2) - beta_q (y2 - y1)],
        c2 = 0.5 [(y1 + y2) + beta_q (y2 - y1)],

    where the spread factor ``beta_q = |c2 - c1| / |y2 - y1|`` follows the
    polynomial density

        p(beta) = 0.5 (eta + 1) beta^eta            for beta <= 1  (contracting),
        p(beta) = 0.5 (eta + 1) / beta^(eta + 2)    for beta >  1  (expanding).

    Sampling by inversion with ``u ~ U(0, 1)``:

        beta_q = (alpha u)^(1/(eta+1))               if u <= 1/alpha,
        beta_q = (1 / (2 - alpha u))^(1/(eta+1))     otherwise,

    with ``alpha = 2`` for the unbounded operator.  Then ``c1 + c2 = y1 + y2``
    exactly: the children are symmetric about the parents' mean, and a larger
    ``eta`` concentrates them near the parents.

    Bounded variant (Deb 2001; ``bounded=True``): the density is truncated so
    a child cannot leave ``[lo, hi]``.  For the lower child the largest
    admissible spread is ``beta = 1 + 2 (y1 - lo) / (y2 - y1)`` and
    ``alpha = 2 - beta^-(eta+1)`` is the probability mass of the untruncated
    density below it times two; the upper child uses
    ``beta = 1 + 2 (hi - y2) / (y2 - y1)``.  The same ``u`` is used for both
    children, so the mean is preserved exactly when the parents are centred
    in the box and approximately otherwise.

    Each variable is recombined with probability ``prob_var`` (0.5 in the
    reference implementation) and left untouched if the parents coincide; the
    two children are swapped with probability 0.5 per variable.

    Returns ``(C1, C2)`` with the shape of the parents.
    """
    P1 = np.asarray(P1, dtype=float)
    P2 = np.asarray(P2, dtype=float)
    if P1.shape != P2.shape:
        raise ValueError("parents must have the same shape")
    if not eta >= 0:
        raise ValueError("eta must be >= 0")
    shape = P1.shape
    y1 = np.minimum(P1, P2)
    y2 = np.maximum(P1, P2)
    diff = y2 - y1
    active = (rng.random(shape) < prob_var) & (diff > _EPS)
    u = rng.random(shape)
    swap = rng.random(shape) < 0.5
    d = np.where(active, diff, 1.0)
    ex = 1.0 / (eta + 1.0)

    def beta_q(alpha):
        contracting = u <= 1.0 / alpha
        inner = np.where(contracting, u * alpha, 1.0 / np.maximum(2.0 - u * alpha, _EPS))
        return inner ** ex

    if bounded:
        b1 = 1.0 + 2.0 * np.maximum(y1 - lo, 0.0) / d
        b2 = 1.0 + 2.0 * np.maximum(hi - y2, 0.0) / d
        bq1 = beta_q(2.0 - b1 ** -(eta + 1.0))
        bq2 = beta_q(2.0 - b2 ** -(eta + 1.0))
    else:
        bq1 = bq2 = beta_q(np.full(shape, 2.0))
    c1 = 0.5 * ((y1 + y2) - bq1 * diff)
    c2 = 0.5 * ((y1 + y2) + bq2 * diff)
    if bounded:
        c1 = np.clip(c1, lo, hi)
        c2 = np.clip(c2, lo, hi)
    a = np.where(swap, c2, c1)
    b = np.where(swap, c1, c2)
    return np.where(active, a, P1), np.where(active, b, P2)


def polynomial_mutation(X, rng, eta: float = 20.0, prob: float | None = None,
                        lo: float = 0.0, hi: float = 1.0, return_mask: bool = False):
    """Bounded polynomial mutation (Deb & Goyal 1996; Deb 2001) of the rows of ``X``.

    Each variable mutates with probability ``prob`` (default ``1/d``).  With
    ``w = hi - lo``, ``d1 = (y - lo)/w``, ``d2 = (hi - y)/w`` and
    ``r ~ U(0, 1)`` the mutated value is ``y' = y + dq * w`` with

        dq = [2r + (1 - 2r)(1 - d1)^(eta+1)]^(1/(eta+1)) - 1           if r < 0.5,
        dq = 1 - [2(1 - r) + 2(r - 0.5)(1 - d2)^(eta+1)]^(1/(eta+1))   otherwise.

    ``dq`` has the polynomial density ``~ (1 - |dq|/d)^eta`` on each side,
    truncated so that ``y'`` stays in ``[lo, hi]`` (``dq = -d1`` at ``r = 0``,
    ``dq = +d2`` at ``r = 1``); ``P(dq < 0) = 1/2`` wherever ``y`` is.  The
    typical step is ``O(w / (eta + 1))``.

    Returns the mutated array (and the boolean mask of mutated entries if
    ``return_mask``).
    """
    X = np.asarray(X, dtype=float)
    if not eta >= 0:
        raise ValueError("eta must be >= 0")
    dim = X.shape[-1] if X.ndim else 1
    pm = 1.0 / dim if prob is None else float(prob)
    mask = rng.random(X.shape) < pm
    r = rng.random(X.shape)
    w = hi - lo
    d1 = np.clip((X - lo) / w, 0.0, 1.0)
    d2 = np.clip((hi - X) / w, 0.0, 1.0)
    e = eta + 1.0
    low = r < 0.5
    val_lo = 2.0 * r + (1.0 - 2.0 * r) * (1.0 - d1) ** e
    val_hi = 2.0 * (1.0 - r) + 2.0 * (r - 0.5) * (1.0 - d2) ** e
    dq = np.where(low, val_lo ** (1.0 / e) - 1.0, 1.0 - val_hi ** (1.0 / e))
    Y = np.where(mask, np.clip(X + dq * w, lo, hi), X)
    return (Y, mask) if return_mask else Y


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def default_pop_size(budget: int, dim: int, n_obj: int) -> int:
    """Population size used when ``pop_size`` is not given.

    Target: 100 for two objectives (the setting of Deb et al. 2002), +20 per
    further objective (a front of dimension m-1 needs more points), and
    ``10 * dim`` clipped to [20, 60] for one objective.  The target is reduced
    so that at least about 20 generations fit in the budget, never below 8,
    and rounded up to a multiple of 4 (two SBX pairs per tournament block).
    """
    if n_obj == 1:
        target = int(min(60, max(20, 10 * dim)))
    else:
        target = int(min(200, 100 + 20 * (n_obj - 2)))
    pop = min(target, max(8, budget // 20))
    pop = 4 * ((pop + 3) // 4)
    return max(2, min(pop, budget))


def _key(us: np.ndarray) -> tuple:
    # same identity as Problem._key: two vectors with equal keys are the same design
    return tuple(np.round(us, 12).tolist())


class _Pop:
    """Population with its sorting information."""

    def __init__(self, evals, rank, crowd):
        self.evals = evals
        self.rank = rank
        self.crowd = crowd
        self.U = np.array([e.u for e in evals]) if evals else np.empty((0, 0))


def _arrays(evals):
    F = np.array([e.f for e in evals], dtype=float)
    cv = np.array([e.cv for e in evals], dtype=float)
    feas = np.array([e.feasible for e in evals], dtype=bool)
    return F, cv, feas


def _survive(evals: list, n: int) -> _Pop:
    """Environmental selection: best ``n`` of ``evals`` by (front, crowding distance)."""
    if not evals:
        return _Pop([], np.empty(0, dtype=int), np.empty(0))
    F, cv, feas = _arrays(evals)
    chosen, rank, crowd = [], [], []
    for k, front in enumerate(fast_non_dominated_sort(F, cv, feas)):
        room = n - len(chosen)
        if room <= 0:
            break
        dist = crowding_distance(F[front])
        if len(front) > room:
            keep = np.argsort(-dist, kind="stable")[:room]
            front, dist = front[keep], dist[keep]
        chosen.extend(front.tolist())
        rank.extend([k] * len(front))
        crowd.extend(dist.tolist())
    return _Pop([evals[i] for i in chosen], np.array(rank, dtype=int), np.array(crowd))


def _tournament_parents(pop: _Pop, n_parents: int, rng) -> np.ndarray:
    """Indices of ``n_parents`` tournament winners (crowded-comparison operator)."""
    n = len(pop.evals)
    cand = []
    while len(cand) < 2 * n_parents:
        cand.extend(rng.permutation(n).tolist())
    cand = np.array(cand[: 2 * n_parents]).reshape(n_parents, 2)
    a, b = cand[:, 0], cand[:, 1]
    coin = rng.random(n_parents) < 0.5
    a_wins = (pop.rank[a] < pop.rank[b]) | ((pop.rank[a] == pop.rank[b]) & (pop.crowd[a] > pop.crowd[b]))
    b_wins = (pop.rank[b] < pop.rank[a]) | ((pop.rank[a] == pop.rank[b]) & (pop.crowd[b] > pop.crowd[a]))
    return np.where(a_wins, a, np.where(b_wins, b, np.where(coin, a, b)))


def _neighbour_step(u: float, n_bins: int, rng) -> float:
    """Centre of a bin adjacent to the one containing ``u`` (reflecting at the ends)."""
    i = min(int(np.floor(u * n_bins)), n_bins - 1)
    step = 1 if rng.random() < 0.5 else -1
    j = i + step
    if j < 0 or j >= n_bins:
        j = i - step
    return (j + 0.5) / n_bins


# ---------------------------------------------------------------------------
# the optimizer
# ---------------------------------------------------------------------------
def nsga2(problem, budget: int, seed: int = 0, callback=None, pop_size: int | None = None,
          eta_c: float = 15.0, eta_m: float = 20.0, p_c: float = 0.9,
          p_m: float | None = None, initial=None, hv_ref=None, init_method: str = "lhs",
          **options) -> Result:
    """NSGA-II on ``problem`` with at most ``budget`` requested evaluations.

    Parameters
    ----------
    pop_size
        Population size (default :func:`default_pop_size`).
    eta_c, eta_m
        Distribution indices of SBX and polynomial mutation; larger values
        keep offspring closer to their parents.  Deb's usual 15 / 20.
    p_c
        Probability that a pair of parents is recombined (else copied).
    p_m
        Per-variable mutation probability, default ``1 / dim``.
    initial
        Designs to seed the first population: unit-cube vectors or design
        dictionaries (e.g. the Pareto set of an earlier run).  The rest of the
        population is a Latin hypercube sample.
    hv_ref
        Reference point (minimisation form); if given, the hypervolume of the
        population's feasible first front is recorded each generation.
    init_method
        Sampling of the initial population: "lhs", "sobol" or "uniform".

    The returned ``Result.pareto`` is the non-dominated feasible set of *all*
    designs evaluated in the run (an unbounded archive), which is never worse
    than the final population.

    ``trace`` has one entry per generation with ``generation``, ``n_evals``
    (distinct designs of this run so far), ``n_calls``, ``n_feasible``
    (feasible members of the population), ``front_size`` (members of the
    population's first front), ``min_cv``, ``best_f`` (best feasible first
    objective, ``None`` if there is none) and ``hv`` when ``hv_ref`` is given.
    """
    if options:
        raise TypeError(f"unknown options: {sorted(options)}")
    budget = int(budget)
    t0, i0, c0 = time.perf_counter(), problem.n_evals, problem.n_calls
    rng = as_rng(seed)
    space = problem.space
    d = problem.dim
    m = problem.n_obj
    if pop_size is None:
        pop_size = default_pop_size(max(budget, 1), d, m)
    pop_size = int(pop_size)
    if pop_size < 2:
        raise ValueError("pop_size must be at least 2")
    if not 0.0 <= p_c <= 1.0:
        raise ValueError("p_c must be in [0, 1]")
    pm = 1.0 / d if p_m is None else float(p_m)
    if not 0.0 <= pm <= 1.0:
        raise ValueError("p_m must be in [0, 1]")
    if hv_ref is not None:
        hv_ref = np.asarray(hv_ref, dtype=float).reshape(-1)
        if hv_ref.shape != (m,):
            raise ValueError(f"hv_ref needs {m} entries")
    disc = np.asarray(space.discrete_mask, dtype=bool)
    n_bins = np.array([v.n if v.discrete else 0 for v in space.variables])
    opts = {"pop_size": pop_size, "eta_c": eta_c, "eta_m": eta_m, "p_c": p_c, "p_m": pm,
            "init_method": init_method,
            "hv_ref": None if hv_ref is None else hv_ref.tolist(),
            "n_initial": 0}

    seen: dict[tuple, object] = {}       # designs requested in this run
    evals: list = []                     # ... in order of first request
    state = {"calls": 0, "stop": False}

    def remaining() -> int:
        return budget - state["calls"]

    def evaluate(us: np.ndarray, key: tuple):
        ev = problem.evaluate_u(us)
        state["calls"] += 1
        seen[key] = ev
        evals.append(ev)
        if callback is not None and callback(evals):
            state["stop"] = True
        return ev

    def can_go() -> bool:
        return remaining() > 0 and not state["stop"]

    # -- initial population ---------------------------------------------------
    seeds = []
    if initial is not None:
        for item in initial:
            if isinstance(item, dict):
                u = space.encode(item)
            else:
                u = np.asarray(item, dtype=float).reshape(-1)
                if u.shape != (d,):
                    raise ValueError(f"initial vectors need length {d}")
                if np.any(u < 0) or np.any(u > 1) or not np.all(np.isfinite(u)):
                    raise ValueError("initial vectors must lie in the unit cube")
            seeds.append(space.snap(u))
    members: list = []
    for us in seeds:
        if not can_go():
            break
        k = _key(us)
        if k not in seen:
            members.append(evaluate(us, k))
    opts["n_initial"] = len(members)
    n_fill = max(pop_size - len(members), 0)
    U0 = sample_unit(n_fill, d, rng, init_method)
    if len(U0) > 1:
        problem.prefetch(U0[: max(remaining(), 0)])
    for u in U0:
        if not can_go():
            break
        us = space.snap(u)
        k = _key(us)
        if k not in seen:
            members.append(evaluate(us, k))
    tries = 0
    while len(members) < pop_size and can_go() and tries < 20 * pop_size:
        # LHS points that snapped onto the same design: top up with uniform draws
        tries += 1
        us = space.snap(rng.random(d))
        k = _key(us)
        if k not in seen:
            members.append(evaluate(us, k))

    pop = _survive(members, pop_size)
    trace: list[dict] = []

    def record(generation: int) -> None:
        F, cv, feas = _arrays(pop.evals) if pop.evals else (np.empty((0, m)), np.empty(0),
                                                             np.empty(0, dtype=bool))
        entry = {"generation": generation, "n_evals": len(evals), "n_calls": state["calls"],
                 "n_feasible": int(feas.sum()),
                 "front_size": int(np.sum(pop.rank == 0)) if len(pop.evals) else 0,
                 "min_cv": float(cv.min()) if len(cv) else None,
                 "best_f": float(F[feas, 0].min()) if feas.any() else None}
        if hv_ref is not None:
            entry["hv"] = hypervolume(F[feas & (pop.rank == 0)], hv_ref) if feas.any() else 0.0
        trace.append(entry)

    record(0)

    def force_mutation(c: np.ndarray) -> np.ndarray:
        """Change exactly one randomly chosen variable (used to repair duplicates)."""
        c = c.copy()
        j = int(rng.integers(d))
        if disc[j]:
            if n_bins[j] > 1:
                c[j] = _neighbour_step(c[j], int(n_bins[j]), rng)
        else:
            new = polynomial_mutation(c[j:j + 1], rng, eta_m, prob=1.0)[0]
            c[j] = new if new != c[j] else rng.random()
        return c

    all_discrete = bool(disc.all())
    n_designs = int(np.prod(n_bins.astype(float))) if all_discrete and \
        np.prod(n_bins.astype(float)) <= _ENUM_LIMIT else None

    def unexplored(k: int) -> list:
        """Up to ``k`` randomly chosen designs of a small all-discrete space not evaluated yet."""
        if n_designs is None or len(seen) >= n_designs:
            return []
        grids = [(np.arange(n) + 0.5) / n for n in n_bins]
        todo = [c for c in (np.array(t) for t in itertools.product(*grids)) if _key(c) not in seen]
        pick = rng.permutation(len(todo))[:k]
        return [todo[i] for i in pick]

    # -- generations ----------------------------------------------------------
    message = "budget exhausted"
    generation = 0
    while can_go() and len(pop.evals) >= 1:
        generation += 1
        n_off = min(pop_size, remaining())
        n_pairs = (n_off + 1) // 2
        parents = _tournament_parents(pop, 2 * n_pairs, rng)
        P1, P2 = pop.U[parents[0::2]], pop.U[parents[1::2]]
        C1, C2 = sbx_crossover(P1, P2, rng, eta_c)
        cross = rng.random(n_pairs) < p_c
        C1 = np.where(cross[:, None], C1, P1)
        C2 = np.where(cross[:, None], C2, P2)
        C = np.empty((2 * n_pairs, d))
        C[0::2], C[1::2] = C1, C2
        nb = np.maximum(n_bins, 1)
        base_bins = np.minimum(np.floor(np.clip(C, 0.0, 1.0) * nb).astype(int), nb - 1)
        C, mut = polynomial_mutation(C, rng, eta_m, prob=pm, return_mask=True)
        C = space.snap(C)
        if disc.any():
            # a mutated discrete variable must change level: step to a neighbouring bin
            new_bins = np.minimum(np.floor(C * nb).astype(int), nb - 1)
            stuck = mut & disc[None, :] & (new_bins == base_bins)
            for i, j in zip(*np.nonzero(stuck)):
                if n_bins[j] > 1:
                    C[i, j] = _neighbour_step(C[i, j], int(n_bins[j]), rng)
        # choose the new designs first (this needs no model results), so that their
        # models can be computed in parallel before the evaluations are logged in order
        batch, pending = [], set()
        for c in C[:n_off]:
            if len(batch) >= remaining():
                break
            k = _key(c)
            attempts = 0
            while (k in seen or k in pending) and attempts < 12:
                attempts += 1
                c = space.snap(force_mutation(c))
                k = _key(c)
            if k in seen or k in pending:
                continue                     # no new design found: do not waste budget
            pending.add(k)
            batch.append((c, k))
        if len(batch) > 1:
            problem.prefetch(np.array([c for c, _ in batch]))
        offspring = []
        for c, k in batch:
            if not can_go():
                break
            offspring.append(evaluate(c, k))
        if not offspring and not state["stop"]:
            # Variation only reproduced known designs (typical of a nearly enumerated
            # discrete space): fall back to the designs not visited yet, if they can be listed.
            for c in unexplored(n_off):
                if not can_go():
                    break
                offspring.append(evaluate(c, _key(c)))
        if not offspring and not state["stop"]:
            message = ("stopped: design space exhausted" if all_discrete and n_designs == len(seen)
                       else "stopped: no unexplored design could be generated")
            break
        pop = _survive(pop.evals + offspring, pop_size)
        record(generation)
    if state["stop"]:
        message = "stopped by callback"

    return finish("nsga2", problem, seed, opts, i0, c0, t0, message, trace=trace, extra=evals)
