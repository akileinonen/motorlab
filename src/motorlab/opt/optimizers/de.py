"""Differential evolution with success-history parameter adaptation and feasibility rules.

Algorithm
---------
A population ``x_1 .. x_NP`` in the unit cube is improved generation by
generation.  For every member ("target") ``x_i`` a *mutant* ``v_i`` is built
from other members, mixed with the target by *binomial crossover* into a
*trial* ``t_i``, and the trial replaces the target if it is not worse.

Mutation strategies (Storn & Price 1997; Zhang & Sanderson 2009)::

    rand/1             v_i = x_r0 + F (x_r1 - x_r2)
    current-to-pbest/1 v_i = x_i + F_i (x_pbest - x_i) + F_i (x_r1 - x~_r2)

``r0, r1, r2`` are mutually distinct random indices different from ``i``;
``x_pbest`` is drawn from the best ``max(2, p_best NP)`` members and ``x~_r2``
from the union of the population and an external *archive* of recently
replaced parents (JADE), which keeps difference vectors diverse.

Binomial crossover with rate ``CR`` (``j_rand`` guarantees one mutant gene)::

    t_ij = v_ij  if rand_j < CR_i or j == j_rand  else  x_ij

Selection uses the feasibility rules of Deb (2000), as proposed for DE by
Lampinen (2002): the trial replaces the target unless the target is strictly
better, where "better" means

1. feasible beats infeasible,
2. two infeasible designs compare by total constraint violation ``cv``,
3. two feasible designs compare by objective value.

Failed evaluations have ``cv = inf`` and therefore lose against everything
that evaluated.  Accepting ties lets the population drift across plateaus
(important with discrete variables, whose objective is piecewise constant).

Parameter adaptation (SHADE, Tanabe & Fukunaga 2013)
----------------------------------------------------
Users are not expected to tune ``F`` and ``CR``.  A memory of ``H`` pairs
``(M_F, M_CR)``, initialised to 0.5, stores parameter values that recently
produced successful trials.  Each trial draws a memory slot ``r`` and::

    F_i  ~ Cauchy(M_F[r], 0.1)   redrawn while <= 0, truncated to 1
    CR_i ~ Normal(M_CR[r], 0.1)  clipped to [0, 1]

After a generation with successful parameter sets ``S_F, S_CR`` one slot
(cyclically) is overwritten with weighted means, weights ``w_k`` proportional
to the improvement the trial achieved::

    M_F  = sum w_k F_k^2 / sum w_k F_k        (Lehmer mean, favours large F)
    M_CR = sum w_k CR_k                        (arithmetic mean)

The improvement is ``|f_parent - f_trial|`` when both are feasible and the
reduction of ``cv`` otherwise; the two kinds are normalised separately because
they have different units.

By default (``pop_reduction=True``) the population shrinks linearly with the
consumed budget from ``pop_size`` to ``min_pop`` (L-SHADE, Tanabe & Fukunaga
2014): the worst members are dropped, which trades early exploration for late
convergence speed and adapts the run to the budget it was given.

Bounds
------
A mutant coordinate outside ``[0, 1]`` is repaired either by
``"midpoint"`` (JADE: halfway between the violated bound and the target's
coordinate, which keeps the point close to the parent and never sticks to the
bound) or by ``"reflect"`` (mirror at the bound).

Discrete variables
------------------
The population is stored in *continuous* coordinates and only the evaluated
point is snapped to bin centres (Lampinen & Zelinka 1999), so difference
vectors stay informative.  Two additions avoid the known failure modes:

* If every member sits in the same bin of a discrete axis, difference vectors
  along that axis are shorter than a bin and the axis is effectively frozen.
  Each trial then jumps to a neighbouring bin on that axis with probability
  ``discrete_mutation``.
* A trial that decodes to a design already evaluated in this run carries no
  information.  It is first nudged to a neighbouring bin on a random discrete
  axis (two attempts); if it is still a duplicate the stored evaluation is
  reused *without* consuming budget.

Stopping
--------
* budget exhausted, or the callback returned ``True``;
* converged: every member is feasible and the spread of objective values is
  ``<= tol * (1 + |f_best|)`` while the best design did not improve for 5
  generations;
* stagnation: no improvement of the best design for ``stall_generations``;
* no new design was produced for 20 generations (small discrete spaces).

References
----------
* R. Storn, K. Price, "Differential evolution - a simple and efficient
  heuristic for global optimization over continuous spaces", J. Global
  Optim. 11 (1997) 341-359.
* K. Deb, "An efficient constraint handling method for genetic algorithms",
  Comput. Methods Appl. Mech. Engrg. 186 (2000) 311-338.
* J. Lampinen, "A constraint handling approach for the differential evolution
  algorithm", Proc. CEC 2002, 1468-1473.
* J. Lampinen, I. Zelinka, "Mixed integer-discrete-continuous optimization by
  differential evolution", Proc. MENDEL 1999.
* J. Zhang, A. C. Sanderson, "JADE: adaptive differential evolution with
  optional external archive", IEEE Trans. Evol. Comput. 13 (2009) 945-958.
* R. Tanabe, A. Fukunaga, "Success-history based parameter adaptation for
  differential evolution", Proc. CEC 2013, 71-78; "Improving the search
  performance of SHADE using linear population size reduction", CEC 2014.
"""
from __future__ import annotations

import math
import time

import numpy as np

from ..problem import Evaluation, better, rank_key
from ..result import Result, finish
from ..sampling import as_rng

STRATEGIES = ("current-to-pbest/1", "rand/1/bin")


class _Stop(Exception):
    """Internal: the run must end (budget exhausted or callback asked to stop)."""


class _Run:
    """Budget-aware evaluator that never pays twice for a design it has already seen."""

    def __init__(self, problem, budget: int, callback=None):
        self.problem, self.budget, self.callback = problem, int(budget), callback
        self.c0 = problem.n_calls
        self.seen: dict[tuple, Evaluation] = {}
        self.evals: list[Evaluation] = []

    @property
    def used(self) -> int:
        return self.problem.n_calls - self.c0

    @property
    def remaining(self) -> int:
        return self.budget - self.used

    def key(self, u) -> tuple:
        return tuple(np.round(self.problem.space.snap(u), 12).tolist())

    def known(self, u) -> Evaluation | None:
        return self.seen.get(self.key(u))

    def prefetch(self, U) -> None:
        """Let the problem compute the unseen designs of a batch in parallel (no effect on results)."""
        if self.problem.workers > 1:
            new = [u for u in U if self.key(u) not in self.seen][: max(self.remaining, 0)]
            if len(new) > 1:
                self.problem.prefetch(np.array(new))

    def __call__(self, u) -> Evaluation:
        k = self.key(u)
        ev = self.seen.get(k)
        if ev is not None:
            return ev
        if self.remaining <= 0:
            raise _Stop("budget exhausted")
        ev = self.problem.evaluate_u(u)
        self.seen[k] = ev
        self.evals.append(ev)
        if self.callback is not None and self.callback(self.evals):
            raise _Stop("stopped by callback")
        return ev


def _as_u(problem, x) -> np.ndarray:
    """Unit-cube vector from a design dict or a u vector."""
    if isinstance(x, dict):
        return problem.space.encode(x)
    u = np.asarray(x, dtype=float)
    if u.shape != (problem.dim,):
        raise ValueError(f"expected a design dict or a vector of length {problem.dim}")
    return np.clip(u, 0.0, 1.0)


def default_pop_size(dim: int) -> int:
    """Default population size ``clip(10 d, 20, 100)``."""
    return int(min(max(10 * dim, 20), 100))


def differential_evolution(problem, budget: int, seed: int = 0, callback=None,
                           pop_size: int | None = None, strategy: str = "current-to-pbest/1",
                           F: float | tuple | None = None, CR: float | None = None,
                           adaptive: bool = True, p_best: float = 0.11,
                           archive_rate: float = 1.0, memory_size: int = 5,
                           bounds: str = "midpoint", initial=None, tol: float = 1e-10,
                           stall_generations: int | None = None,
                           discrete_mutation: float = 0.1, pop_reduction: bool = True,
                           min_pop: int = 4, **options) -> Result:
    """Minimise a single-objective problem by differential evolution.

    Parameters
    ----------
    pop_size : population size, default ``clip(10 d, 20, 100)`` (capped at the budget).
    strategy : ``"current-to-pbest/1"`` (default, with archive) or ``"rand/1/bin"``.
        Both use binomial crossover.
    F, CR : with ``adaptive=True`` the initial content of the success-history
        memory (default 0.5 each).  With ``adaptive=False`` the scale factor and
        crossover rate: ``F`` is a number or a ``(lo, hi)`` range from which
        every trial draws its own value ("dither", default ``(0.5, 1.0)``; a
        constant ``F`` restricts a small population to a finite set of
        difference vectors and can stagnate), ``CR`` defaults to 0.9.
    adaptive : SHADE success-history adaptation of ``F`` and ``CR``.
    p_best : fraction of the population eligible as ``x_pbest``.
    archive_rate : archive capacity as a multiple of the population size (0 disables).
    memory_size : number of slots ``H`` of the success-history memory.
    bounds : ``"midpoint"`` or ``"reflect"`` repair of out-of-box mutants.
    initial : designs to seed the population with (u vectors or design dicts),
        e.g. the incumbent design; the rest is a Latin hypercube sample.  At
        most ``pop_size`` of them are used.
    tol : convergence tolerance on the spread of objective values (see module docstring).
    stall_generations : stop after this many generations without improvement
        of the best design (default ``max(100, 2000 // pop_size)``).
    discrete_mutation : probability of a neighbouring-bin jump on a discrete
        axis on which the whole population has collapsed into one bin.
    pop_reduction : linear population size reduction (L-SHADE) from ``pop_size``
        at the start to ``min_pop`` when the budget is used up (default on: it
        makes the search converge within the budget it was given).
    """
    if options:
        raise TypeError(f"unknown options: {sorted(options)}")
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    if bounds not in ("midpoint", "reflect"):
        raise ValueError("bounds must be 'midpoint' or 'reflect'")
    t0, i0, c0 = time.perf_counter(), problem.n_evals, problem.n_calls
    rng = as_rng(seed)
    space, d = problem.space, problem.dim
    budget = int(budget)
    n_init = int(pop_size) if pop_size is not None else default_pop_size(d)
    if n_init < 4:
        raise ValueError("pop_size must be at least 4")
    n_init = max(4, min(n_init, budget)) if budget >= 4 else n_init
    min_pop = max(4, int(min_pop))
    if stall_generations is None:
        stall_generations = max(100, 2000 // n_init)
    opts = {"pop_size": n_init, "strategy": strategy, "F": F, "CR": CR, "adaptive": adaptive,
            "p_best": p_best, "archive_rate": archive_rate, "memory_size": memory_size,
            "bounds": bounds, "tol": tol, "stall_generations": stall_generations,
            "discrete_mutation": discrete_mutation, "pop_reduction": pop_reduction,
            "min_pop": min_pop, "n_initial": 0 if initial is None else len(initial)}

    run = _Run(problem, budget, callback)
    disc = np.flatnonzero(space.discrete_mask)
    nbins = np.array([space.variables[j].n for j in disc], dtype=float)
    trace: list[dict] = []
    message = "budget exhausted"

    def jump(u: np.ndarray, k: int) -> None:
        """Move coordinate ``disc[k]`` of ``u`` to a neighbouring bin (uniform position inside)."""
        n = int(nbins[k])
        if n < 2:
            return
        j = disc[k]
        b = min(int(u[j] * n), n - 1)
        step = 1 if rng.random() < 0.5 else -1
        if rng.random() < 0.25:
            step *= 2
        nb = b + step
        if nb < 0 or nb > n - 1:
            nb = b - step
        nb = min(max(nb, 0), n - 1)
        u[j] = (nb + rng.random()) / n

    try:
        # ---- initial population: user designs first, Latin hypercube for the rest ----------
        init = [] if initial is None else [_as_u(problem, x) for x in initial]
        init = init[:n_init]
        lhs = space.sample(n_init - len(init), rng, "lhs")
        U = np.vstack([np.array(init).reshape(len(init), d), lhs])
        run.prefetch(U)
        E: list[Evaluation] = [run(u) for u in U]
        NP = len(U)
        A = np.empty((0, d))                                  # archive of replaced parents
        H = max(1, int(memory_size))
        F_lo, F_hi = (0.5, 1.0) if F is None else tuple(np.broadcast_to(F, 2).astype(float))
        CR_fix = 0.9 if CR is None else float(CR)
        MF = np.full(H, 0.5 if F is None else 0.5 * (F_lo + F_hi))
        MCR = np.full(H, 0.5 if CR is None else float(CR))
        k_mem = 0
        best = min(E, key=rank_key)
        stall = 0
        idle = 0
        gen = 0
        while True:
            gen += 1
            n_before = len(run.evals)
            order = sorted(range(NP), key=lambda i: rank_key(E[i]))
            n_top = min(NP, max(2, int(round(p_best * NP))))
            # ---- control parameters ---------------------------------------------------------
            if adaptive:
                slot = rng.integers(0, H, NP)
                CRi = np.clip(rng.normal(MCR[slot], 0.1), 0.0, 1.0)
                Fi = np.empty(NP)
                for i in range(NP):
                    f = 0.0
                    while f <= 0.0:
                        f = MF[slot[i]] + 0.1 * rng.standard_cauchy()
                    Fi[i] = min(f, 1.0)
            else:
                Fi = rng.uniform(F_lo, F_hi, NP) if F_hi > F_lo else np.full(NP, F_lo)
                CRi = np.full(NP, CR_fix)
            # ---- discrete axes on which the population has collapsed -----------------------
            collapsed = [k for k, j in enumerate(disc)
                         if np.ptp(np.minimum(np.floor(U[:, j] * nbins[k]), nbins[k] - 1)) == 0]
            # ---- trials ----------------------------------------------------------------------
            T = np.empty_like(U)
            for i in range(NP):
                others = [k for k in range(NP) if k != i]
                if strategy == "current-to-pbest/1":
                    pb = order[rng.integers(0, n_top)]
                    r1 = others[rng.integers(0, NP - 1)]
                    n_union = NP + len(A)
                    while True:
                        r2 = int(rng.integers(0, n_union))
                        if r2 != i and r2 != r1:
                            break
                    x2 = U[r2] if r2 < NP else A[r2 - NP]
                    v = U[i] + Fi[i] * (U[pb] - U[i]) + Fi[i] * (U[r1] - x2)
                else:
                    r0, r1, r2 = rng.choice(NP - 1, 3, replace=False)
                    v = U[others[r0]] + Fi[i] * (U[others[r1]] - U[others[r2]])
                if bounds == "midpoint":
                    v = np.where(v < 0.0, 0.5 * U[i], v)
                    v = np.where(v > 1.0, 0.5 * (1.0 + U[i]), v)
                else:
                    v = np.where(v < 0.0, -v, v)
                    v = np.where(v > 1.0, 2.0 - v, v)
                    v = np.clip(v, 0.0, 1.0)
                cross = rng.random(d) < CRi[i]
                cross[rng.integers(0, d)] = True
                t = np.where(cross, v, U[i])
                for k in collapsed:
                    if rng.random() < discrete_mutation:
                        jump(t, k)
                if len(disc):
                    for _ in range(2):
                        if run.known(t) is None:
                            break
                        jump(t, int(rng.integers(0, len(disc))))
                T[i] = t
            # ---- evaluation and selection (synchronous: all trials use the old population) --
            SF, SCR, dF, dCV = [], [], [], []
            newU, newE, replaced = U.copy(), list(E), []
            run.prefetch(T)
            for i in range(NP):
                ev = run(T[i])
                if not better(E[i], ev):                     # trial better or equal
                    if better(ev, E[i]):
                        replaced.append(U[i].copy())
                        SF.append(Fi[i])
                        SCR.append(CRi[i])
                        if E[i].feasible and ev.feasible:
                            dF.append(abs(float(E[i].f[0] - ev.f[0])))
                            dCV.append(math.nan)
                        else:
                            dF.append(math.nan)
                            dCV.append(E[i].cv - ev.cv)      # inf when the parent had failed
                    newU[i], newE[i] = T[i], ev
            U, E = newU, newE
            # ---- archive ---------------------------------------------------------------------
            cap = int(round(archive_rate * NP))
            if cap > 0 and replaced:
                A = np.vstack([A, np.array(replaced)])
                if len(A) > cap:
                    A = A[rng.permutation(len(A))[:cap]]
            # ---- success-history memory -------------------------------------------------------
            if adaptive and SF:
                w = _improvement_weights(np.array(dF), np.array(dCV))
                sf, scr = np.array(SF), np.array(SCR)
                MF[k_mem] = float(np.sum(w * sf * sf) / np.sum(w * sf))
                MCR[k_mem] = float(np.sum(w * scr))
                k_mem = (k_mem + 1) % H
            # ---- bookkeeping -------------------------------------------------------------------
            gbest = min(E, key=rank_key)
            if better(gbest, best):
                best, stall = gbest, 0
            else:
                stall += 1
            idle = idle + 1 if len(run.evals) == n_before else 0
            all_feasible = all(e.feasible for e in E)
            fvals = np.array([e.f[0] for e in E]) if all_feasible else None
            spread = float(np.ptp(fvals)) if all_feasible else math.inf
            trace.append({"generation": gen, "n_calls": run.used, "pop_size": NP,
                          "best_f": float(best.f[0]), "best_cv": float(best.cv),
                          "n_feasible": sum(e.feasible for e in E), "spread": spread,
                          "mean_F": float(np.mean(Fi)), "mean_CR": float(np.mean(CRi))})
            if all_feasible and stall >= 5 and spread <= tol * (1.0 + abs(float(best.f[0]))):
                message = f"converged: objective spread {spread:.3g} within tolerance"
                break
            if stall >= stall_generations:
                message = f"stagnation: no improvement in {stall} generations"
                break
            if idle >= 20:
                message = "no new designs in 20 generations"
                break
            if run.remaining <= 0:
                break
            # ---- linear population size reduction ---------------------------------------------
            if pop_reduction:
                target = int(round(n_init + (min_pop - n_init) * min(1.0, run.used / budget)))
                target = max(min_pop, target)
                if target < NP:
                    keep = sorted(sorted(range(NP), key=lambda i: rank_key(E[i]))[:target])
                    U, E, NP = U[keep], [E[i] for i in keep], target
                    cap = int(round(archive_rate * NP))
                    if len(A) > cap:
                        A = A[rng.permutation(len(A))[:cap]]
    except _Stop as stop:
        message = str(stop)
    return finish("de", problem, seed, opts, i0, c0, t0, message, trace, extra=run.evals)


def _improvement_weights(dF: np.ndarray, dCV: np.ndarray) -> np.ndarray:
    """Weights of the successful parameter sets, summing to one.

    Objective improvements and violation reductions are normalised within
    their own group (they have different units); each group receives a share
    equal to its fraction of the successes.  Non-finite or all-zero
    improvements fall back to equal weights inside the group.
    """
    n = len(dF)
    w = np.zeros(n)
    for vals in (dF, dCV):
        idx = np.flatnonzero(~np.isnan(vals))
        if not len(idx):
            continue
        v = vals[idx]
        if np.all(np.isfinite(v)) and v.sum() > 0:
            g = v / v.sum()
        else:
            g = np.full(len(idx), 1.0 / len(idx))
        w[idx] = g * len(idx) / n
    return w
