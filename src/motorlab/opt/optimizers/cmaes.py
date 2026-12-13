"""(mu/mu_w, lambda)-CMA-ES with IPOP restarts, box and constraint handling.

Implemented from N. Hansen, "The CMA Evolution Strategy: A Tutorial",
arXiv:1604.00772 (equation and table numbers below refer to it).

Sampling (eq. 38-40)
--------------------
The search distribution is ``N(m, sigma^2 C)`` with ``C = B D^2 B^T``::

    z_k ~ N(0, I),   y_k = B D z_k,   x_k = m + sigma y_k,   k = 1..lambda

Selection and recombination (eq. 41-42)
---------------------------------------
With ``y_{i:lambda}`` the step of the i-th best candidate::

    <y>_w = sum_{i<=mu} w_i y_{i:lambda},      m <- m + c_m sigma <y>_w

Step-size control, cumulative step-size adaptation (eq. 43-44)
-------------------------------------------------------------
::

    p_sigma <- (1 - c_sigma) p_sigma + sqrt(c_sigma (2 - c_sigma) mu_eff) C^{-1/2} <y>_w
    sigma   <- sigma exp( (c_sigma / d_sigma) (|p_sigma| / E|N(0, I)| - 1) )

Covariance matrix adaptation (eq. 45-47)
----------------------------------------
::

    p_c <- (1 - c_c) p_c + h_sigma sqrt(c_c (2 - c_c) mu_eff) <y>_w
    C   <- (1 + c_1 delta(h_sigma) - c_1 - c_mu sum_j w_j) C
           + c_1 p_c p_c^T                       (rank-one update)
           + c_mu sum_i w_i^o y_{i:lambda} y_{i:lambda}^T     (rank-mu update)

``h_sigma = 1`` iff ``|p_sigma| / sqrt(1 - (1 - c_sigma)^{2(g+1)}) <
(1.4 + 2/(n+1)) E|N(0,I)|`` (stalls the rank-one update while the step size
grows quickly), ``delta(h_sigma) = (1 - h_sigma) c_c (2 - c_c)``, and
``w_i^o = w_i`` for positive weights, ``w_i n / |C^{-1/2} y_{i:lambda}|^2``
for negative ones ("active" CMA, keeps C positive definite).

Default strategy parameters (Table 1, eq. 48-58): see
:func:`strategy_parameters`.  ``C`` is re-diagonalised lazily, only every
``1 / (10 n (c_1 + c_mu))`` generations (section B.2), which keeps the cost
per evaluation at O(n^2).

Box handling
------------
The model is only ever evaluated inside the unit cube.

``bounds="penalty"`` (default; boundary repair, Hansen et al. 2009): a
candidate ``x`` is evaluated at its projection ``x_rep = clip(x, 0, 1)`` and
ranked by ``f(x_rep) + gamma |x - x_rep|^2_{sigma, C}`` where the distance is
measured in units of the current coordinate-wise standard deviations,
``|d|^2 = (1/n) sum_j d_j^2 / (sigma^2 C_jj)``, and ``gamma = 2 delta_fit``
with ``delta_fit`` the median over recent generations of the interquartile
range of the objective values.  The penalty is therefore invariant to scaling
of ``f`` and of the step size; the *unrepaired* steps enter the updates.
Because the repaired value does not depend on how far outside a coordinate
is, the penalty alone pulls the mean back and an optimum on the boundary is
approached without bias.

``bounds="resample"``: out-of-box candidates are redrawn (up to 100 times,
then projected).  Simple, but biases the distribution away from the boundary.

Constraints and failed evaluations
----------------------------------
CMA-ES only uses the *ranking* of the candidates, so Deb's feasibility rules
(Deb 2000) are applied directly to the sort: all feasible candidates (by
penalised objective) come before all infeasible ones (by penalised total
violation ``cv``), and candidates whose evaluation failed come last (closest
to the box first).  Failed designs thus receive the lowest (negative) weights.

Discrete variables
------------------
Candidates are snapped to bin centres on evaluation, so the objective is
piecewise constant along discrete axes.  To keep such an axis from freezing,
its standard deviation ``sigma sqrt(C_jj)`` is kept above 0.3 bin widths (in
the spirit of Hansen, "A CMA-ES for mixed-integer nonlinear optimization",
INRIA RR-7751, 2011) by rescaling ``C``.  Candidates that decode to a design
already evaluated in this run reuse the stored evaluation without consuming
budget.

Termination of a run (section B.3) and restarts
-----------------------------------------------
``tolfun``         range of the best objective values of the last
                   ``10 + ceil(30 n / lambda)`` generations and of the current
                   population below ``tolfun``
``tolx``           ``sigma sqrt(C_jj)`` and ``sigma p_c`` below ``tolx sigma0``
                   on all continuous coordinates
``conditioncov``   condition number of ``C`` above ``maxcond`` (1e14)
``noeffectaxis`` / ``noeffectcoord``   adding 0.1 (0.2) standard deviations
                   does not change the mean in floating point
``stagnation``     median of the newest 30 % of the best and of the median
                   values in the history (20 % of all generations, at least
                   ``120 + 30 n / lambda``) not better than the oldest 30 %
``equalfunvalues`` flat fitness in more than a third of recent generations
``tolxup``         ``sigma max(D)`` grew by 1e4 (diverging, sigma0 far too small)
``nonewdesigns``   no new design for ``10 + ceil(30 n / lambda)`` generations
                   (small discrete spaces)

After a run terminates and budget remains, the search restarts from a uniform
random point with the population size multiplied by ``incpopsize`` (IPOP-CMA-ES,
Auger & Hansen 2005), which makes it a robust global optimiser on multimodal
functions.  The best design over all runs is returned.

References
----------
* N. Hansen, "The CMA evolution strategy: a tutorial", arXiv:1604.00772.
* N. Hansen, A. Ostermeier, "Completely derandomized self-adaptation in
  evolution strategies", Evol. Comput. 9 (2001) 159-195.
* G. A. Jastrebski, D. V. Arnold, "Improving evolution strategies through
  active covariance matrix adaptation", Proc. CEC 2006.
* A. Auger, N. Hansen, "A restart CMA evolution strategy with increasing
  population size", Proc. CEC 2005, 1769-1776.
* N. Hansen, A. S. P. Niederberger, L. Guzzella, P. Koumoutsakos, "A method
  for handling uncertainty in evolutionary optimization with an application
  to feedback control of combustion", IEEE Trans. Evol. Comput. 13 (2009)
  180-197 (boundary handling, section IV-B).
* K. Deb, "An efficient constraint handling method for genetic algorithms",
  Comput. Methods Appl. Mech. Engrg. 186 (2000) 311-338.
"""
from __future__ import annotations

import math
import time
from collections import deque

import numpy as np

from ..problem import Evaluation
from ..result import Result, finish
from ..sampling import as_rng


class _Stop(Exception):
    """Internal: the whole optimisation must end (budget, callback, target reached)."""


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

    def prefetch(self, U) -> None:
        """Let the problem compute the unseen designs of a batch in parallel (no effect on results)."""
        if self.problem.workers > 1:
            new = [u for u in U if self.problem.key(u) not in self.seen][: max(self.remaining, 0)]
            if len(new) > 1:
                self.problem.prefetch(np.array(new))

    def __call__(self, u) -> Evaluation:
        k = tuple(np.round(self.problem.space.snap(u), 12).tolist())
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
    if isinstance(x, dict):
        return problem.space.encode(x)
    u = np.asarray(x, dtype=float)
    if u.shape != (problem.dim,):
        raise ValueError(f"expected a design dict or a vector of length {problem.dim}")
    return np.clip(u, 0.0, 1.0)


def strategy_parameters(n: int, popsize: int | None = None, active: bool = True) -> dict:
    """Default strategy parameters of the tutorial (Table 1).

    ::

        lambda = 4 + floor(3 ln n),  mu = floor(lambda / 2)                       (48)
        w'_i = ln((lambda + 1) / 2) - ln i,  i = 1..lambda                         (49)
        mu_eff  = (sum_{i<=mu} w'_i)^2 / sum_{i<=mu} w'_i^2
        mu_eff- = (sum_{i>mu} w'_i)^2 / sum_{i>mu} w'_i^2
        c_m = 1                                                                    (54)
        c_sigma = (mu_eff + 2) / (n + mu_eff + 5)                                  (55)
        d_sigma = 1 + 2 max(0, sqrt((mu_eff - 1) / (n + 1)) - 1) + c_sigma
        c_c = (4 + mu_eff / n) / (n + 4 + 2 mu_eff / n)                            (56)
        c_1 = alpha_cov / ((n + 1.3)^2 + mu_eff),  alpha_cov = 2                   (57)
        c_mu = min(1 - c_1, alpha_cov (1/4 + mu_eff + 1/mu_eff - 2)
                             / ((n + 2)^2 + alpha_cov mu_eff / 2))                 (58)
        w_i = w'_i / sum |w'|^+                              for w'_i >= 0         (53)
        w_i = min(alpha_mu-, alpha_mueff-, alpha_posdef-) w'_i / sum |w'|^-  otherwise
        alpha_mu- = 1 + c_1 / c_mu,  alpha_mueff- = 1 + 2 mu_eff- / (mu_eff + 2),
        alpha_posdef- = (1 - c_1 - c_mu) / (n c_mu)                                (50-52)

    Positive weights sum to one.  With ``active=False`` the negative weights
    are zero (the original, purely "positive" covariance update).
    ``chi_n = sqrt(n) (1 - 1/(4n) + 1/(21 n^2))`` approximates ``E|N(0, I)|``.
    """
    n = int(n)
    lam = int(popsize) if popsize is not None else 4 + int(math.floor(3 * math.log(n)))
    if lam < 4:
        raise ValueError("popsize must be at least 4")
    mu = lam // 2
    wp = math.log((lam + 1) / 2.0) - np.log(np.arange(1, lam + 1))
    mueff = float(np.sum(wp[:mu]) ** 2 / np.sum(wp[:mu] ** 2))
    neg = wp[mu:][wp[mu:] < 0]
    mueff_neg = float(np.sum(neg) ** 2 / np.sum(neg ** 2)) if len(neg) else 0.0
    cs = (mueff + 2.0) / (n + mueff + 5.0)
    ds = 1.0 + 2.0 * max(0.0, math.sqrt((mueff - 1.0) / (n + 1.0)) - 1.0) + cs
    cc = (4.0 + mueff / n) / (n + 4.0 + 2.0 * mueff / n)
    acov = 2.0
    c1 = acov / ((n + 1.3) ** 2 + mueff)
    cmu = min(1.0 - c1, acov * (0.25 + mueff + 1.0 / mueff - 2.0)
              / ((n + 2.0) ** 2 + acov * mueff / 2.0))
    w = np.zeros(lam)
    pos = wp > 0
    w[pos] = wp[pos] / np.sum(wp[pos])
    if active and len(neg):
        a_mu = 1.0 + c1 / cmu
        a_mueff = 1.0 + 2.0 * mueff_neg / (mueff + 2.0)
        a_posdef = (1.0 - c1 - cmu) / (n * cmu)
        w[~pos] = min(a_mu, a_mueff, a_posdef) * wp[~pos] / np.sum(np.abs(wp[~pos]))
    chi_n = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))
    return {"n": n, "lam": lam, "mu": mu, "weights": w, "mueff": mueff, "mueff_neg": mueff_neg,
            "cm": 1.0, "cs": cs, "ds": ds, "cc": cc, "c1": c1, "cmu": cmu, "chi_n": chi_n}


def _median_key(keys):
    return sorted(keys)[len(keys) // 2]


def _single_run(run: _Run, rng, m0, sigma0: float, lam: int, active: bool, bounds: str,
                tolfun: float, tolx: float, maxcond: float, ftarget, trace: list, i_run: int):
    """One CMA-ES run; returns the name of the termination criterion that fired."""
    problem = run.problem
    n = problem.dim
    sp = strategy_parameters(n, lam, active)
    w, mu, mueff = sp["weights"], sp["mu"], sp["mueff"]
    cs, ds, cc, c1, cmu, chi_n, cm = (sp[k] for k in ("cs", "ds", "cc", "c1", "cmu", "chi_n", "cm"))
    wsum = float(np.sum(w))
    disc = np.flatnonzero(problem.space.discrete_mask)
    cont = np.flatnonzero(~problem.space.discrete_mask)
    min_std = np.array([0.3 / problem.space.variables[j].n for j in disc])

    m = np.array(m0, dtype=float)
    sigma = float(sigma0)
    C = np.eye(n)
    B, D = np.eye(n), np.ones(n)
    inv_sqrt = np.eye(n)
    pc, ps = np.zeros(n), np.zeros(n)
    eigen_gen = 0
    eigen_every = max(1.0, 1.0 / (10.0 * n * (c1 + cmu)))
    hist_len = 10 + int(math.ceil(30.0 * n / lam))
    best_hist: deque = deque(maxlen=hist_len)           # objective of the generation's best
    flat_hist: deque = deque(maxlen=hist_len)
    iqr_hist: deque = deque(maxlen=20 + int(3 * n / lam))
    stag_best: list = []
    stag_med: list = []
    idle = 0
    g = 0
    while True:
        # ---- lazy eigendecomposition C = B D^2 B^T ------------------------------------------
        if g - eigen_gen >= eigen_every or g == 0:
            C = 0.5 * (C + C.T)
            vals, B = np.linalg.eigh(C)
            if vals.min() <= 0 or not np.all(np.isfinite(vals)):
                return "conditioncov"
            D = np.sqrt(vals)
            inv_sqrt = (B / D) @ B.T
            eigen_gen = g
            if vals.max() / vals.min() > maxcond:
                return "conditioncov"
        # ---- sample ---------------------------------------------------------------------------
        std = sigma * np.sqrt(np.diag(C))
        Y = (rng.standard_normal((lam, n)) * D) @ B.T
        X = m + sigma * Y
        if bounds == "resample":
            for k in range(lam):
                tries = 0
                while (np.any(X[k] < 0.0) or np.any(X[k] > 1.0)) and tries < 100:
                    Y[k] = B @ (D * rng.standard_normal(n))
                    X[k] = m + sigma * Y[k]
                    tries += 1
        Xrep = np.clip(X, 0.0, 1.0)
        dist = np.mean(((X - Xrep) / std) ** 2, axis=1)      # squared, in standard deviations
        n_before = len(run.evals)
        run.prefetch(Xrep)
        evs = [run(x) for x in Xrep]
        # ---- rank by feasibility rules with boundary penalty ----------------------------------
        fe = np.array([e.f[0] for e in evs if e.feasible])
        if len(fe) >= 2:
            q75, q25 = np.percentile(fe, [75, 25])
            if q75 > q25:
                iqr_hist.append(q75 - q25)
        gamma_f = 2.0 * float(np.median(iqr_hist)) if iqr_hist else 1.0
        cvs = np.array([e.cv for e in evs if not e.feasible and not e.failed])
        gamma_cv = 1.0
        if len(cvs) >= 2:
            q75, q25 = np.percentile(cvs, [75, 25])
            if q75 > q25:
                gamma_cv = 2.0 * float(q75 - q25)
        keys = []
        for k, e in enumerate(evs):
            if e.feasible:
                keys.append((0, float(e.f[0]) + gamma_f * dist[k]))
            elif not e.failed:
                keys.append((1, float(e.cv) + gamma_cv * dist[k]))
            else:
                keys.append((2, float(dist[k])))
        order = sorted(range(lam), key=lambda k: keys[k])
        skeys = [keys[k] for k in order]
        Ys = Y[order]
        # ---- mean -------------------------------------------------------------------------------
        yw = w[:mu] @ Ys[:mu]
        m = m + cm * sigma * yw
        # ---- evolution paths ----------------------------------------------------------------------
        ps = (1.0 - cs) * ps + math.sqrt(cs * (2.0 - cs) * mueff) * (inv_sqrt @ yw)
        ps_norm = float(np.linalg.norm(ps))
        hsig = ps_norm / math.sqrt(1.0 - (1.0 - cs) ** (2 * (g + 1))) < (1.4 + 2.0 / (n + 1)) * chi_n
        pc = (1.0 - cc) * pc + (math.sqrt(cc * (2.0 - cc) * mueff) * yw if hsig else 0.0)
        # ---- covariance matrix --------------------------------------------------------------------
        wo = w.copy()
        negi = np.flatnonzero(w < 0)
        if len(negi):
            mahal2 = np.sum((Ys[negi] @ inv_sqrt) ** 2, axis=1)
            wo[negi] = w[negi] * n / np.maximum(mahal2, 1e-300)
        dh = 0.0 if hsig else cc * (2.0 - cc)
        C = ((1.0 + c1 * dh - c1 - cmu * wsum) * C + c1 * np.outer(pc, pc)
             + cmu * (Ys.T * wo) @ Ys)
        # ---- step size --------------------------------------------------------------------------------
        sigma *= math.exp(min(1.0, (cs / ds) * (ps_norm / chi_n - 1.0)))
        flat = skeys[0] == skeys[min(lam - 1, int(math.ceil(0.1 + lam / 4.0)))]
        if flat:
            sigma *= math.exp(0.2 + cs / ds)             # escape plateaus (tutorial, B.3)
        # ---- keep discrete axes alive ---------------------------------------------------------------
        if len(disc):
            s = sigma * np.sqrt(np.diag(C)[disc])
            low = s < min_std
            if np.any(low):
                scale = np.ones(n)
                scale[disc[low]] = min_std[low] / s[low]
                C = C * np.outer(scale, scale)
        g += 1
        # ---- diagnostics and termination ---------------------------------------------------------------
        idle = idle + 1 if len(run.evals) == n_before else 0
        gen_best = evs[order[0]]
        best_hist.append(skeys[0])
        flat_hist.append(flat)
        stag_best.append(skeys[0])
        stag_med.append(_median_key(skeys))
        diagC = np.diag(C)
        trace.append({"run": i_run, "generation": g, "n_calls": run.used, "popsize": lam,
                      "sigma": sigma, "axis_ratio": float(D.max() / D.min()),
                      "best_f": float(gen_best.f[0]), "best_cv": float(gen_best.cv),
                      "n_feasible": int(len(fe))})
        if ftarget is not None and gen_best.feasible and gen_best.f[0] <= ftarget:
            raise _Stop("target reached")
        if len(best_hist) == hist_len and all(k[0] == 0 for k in best_hist) \
                and all(k[0] == 0 for k in skeys):
            vals_ = [k[1] for k in best_hist] + [k[1] for k in skeys]
            if max(vals_) - min(vals_) < tolfun:
                return "tolfun"
        if len(cont):
            if np.all(sigma * np.sqrt(diagC[cont]) < tolx * sigma0) \
                    and np.all(sigma * np.abs(pc[cont]) < tolx * sigma0):
                return "tolx"
        if sigma * D.max() > 1e4 * sigma0:
            return "tolxup"
        ax = g % n
        if np.array_equal(m, m + 0.1 * sigma * D[ax] * B[:, ax]):
            return "noeffectaxis"
        if np.any(m == m + 0.2 * sigma * np.sqrt(diagC)):
            return "noeffectcoord"
        if len(flat_hist) == hist_len and sum(flat_hist) > hist_len / 3.0:
            return "equalfunvalues"
        if idle >= hist_len:
            return "nonewdesigns"
        n_stag = int(min(20000, max(120 + 30.0 * n / lam, 0.2 * g)))
        if g >= n_stag:
            hb, hm = stag_best[-n_stag:], stag_med[-n_stag:]
            k30 = max(1, int(0.3 * n_stag))
            if _median_key(hb[-k30:]) >= _median_key(hb[:k30]) \
                    and _median_key(hm[-k30:]) >= _median_key(hm[:k30]):
                return "stagnation"
        if run.remaining <= 0:
            raise _Stop("budget exhausted")


def cmaes(problem, budget: int, seed: int = 0, callback=None, sigma0: float = 0.3,
          popsize: int | None = None, x0=None, restarts: int = 9, incpopsize: float = 2.0,
          active: bool = True, bounds: str = "penalty", tolfun: float = 1e-12,
          tolx: float = 1e-12, maxcond: float = 1e14, ftarget: float | None = None,
          **options) -> Result:
    """Minimise a single-objective problem with IPOP-CMA-ES in the unit cube.

    Parameters
    ----------
    sigma0 : initial step size in unit-cube units.  0.3 covers the box from
        any start; use about 0.05-0.1 with ``x0`` to refine a known design.
    popsize : initial population size ``lambda`` (default ``4 + floor(3 ln n)``).
    x0 : start of the first run (u vector or design dict); default and all
        restarts: uniform random point of the cube.
    restarts : maximum number of restarts after a run terminated; each restart
        multiplies the population size by ``incpopsize`` (IPOP).  0 gives a
        single local run that may stop well before the budget is used.
    active : use negative recombination weights (active CMA).
    bounds : ``"penalty"`` (boundary repair with scaled quadratic penalty) or ``"resample"``.
    tolfun, tolx, maxcond : termination tolerances of a run (see module docstring).
    ftarget : stop as soon as a feasible design with ``f <= ftarget``
        (minimisation form) is found.

    ``result.trace`` has one record per generation (run number, sigma, axis
    ratio ``max(D)/min(D)``, best of the generation); ``result.options["runs"]``
    lists population size and termination reason of every run.
    """
    if options:
        raise TypeError(f"unknown options: {sorted(options)}")
    if bounds not in ("penalty", "resample"):
        raise ValueError("bounds must be 'penalty' or 'resample'")
    if not sigma0 > 0:
        raise ValueError("sigma0 must be positive")
    t0, i0, c0 = time.perf_counter(), problem.n_evals, problem.n_calls
    rng = as_rng(seed)
    n = problem.dim
    lam0 = int(popsize) if popsize is not None else strategy_parameters(n)["lam"]
    if lam0 < 4:
        raise ValueError("popsize must be at least 4")
    runs: list[dict] = []
    opts = {"sigma0": sigma0, "popsize": lam0, "restarts": restarts, "incpopsize": incpopsize,
            "active": active, "bounds": bounds, "tolfun": tolfun, "tolx": tolx,
            "maxcond": maxcond, "ftarget": ftarget, "x0": None if x0 is None else "given",
            "runs": runs}
    run = _Run(problem, int(budget), callback)
    trace: list[dict] = []
    message = "budget exhausted"
    try:
        for i_run in range(int(restarts) + 1):
            lam = int(round(lam0 * incpopsize ** i_run))
            m0 = _as_u(problem, x0) if (i_run == 0 and x0 is not None) else rng.random(n)
            start = run.used
            if run.remaining <= 0:
                break
            rec = {"popsize": lam, "stop": "interrupted", "n_calls": 0}
            runs.append(rec)
            try:
                rec["stop"] = _single_run(run, rng, m0, sigma0, lam, active, bounds, tolfun, tolx,
                                          maxcond, ftarget, trace, i_run)
            finally:
                rec["n_calls"] = run.used - start
            message = f"run {i_run} terminated ({rec['stop']}); restarts exhausted"
    except _Stop as stop:
        message = str(stop)
    return finish("cmaes", problem, seed, opts, i0, c0, t0, message, trace, extra=run.evals)
