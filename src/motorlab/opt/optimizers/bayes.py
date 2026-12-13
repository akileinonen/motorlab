"""Gaussian-process Bayesian optimisation (single/multi objective, constrained, mixed variables).

Algorithm
---------
1. *Initial design*: user-supplied ``initial`` points (unit-cube vectors or
   design dictionaries), then ``n_init`` space-filling points (default
   ``max(4, 2 (d + 1))`` in total).
2. *Surrogates* (:class:`motorlab.opt.gp.GaussianProcess`, ARD Matern-5/2, MAP
   hyperparameters) are fitted to the evaluations of this run:

   * one GP for the objective, after a monotone output warp (see ``transform``);
   * one GP per constraint ``g_i`` (feasible when ``g_i <= tol``);
   * if at least one evaluation *failed*: a GP regressed on the labels
     ``+1`` (evaluated) / ``-1`` (failed) over *all* points ("least-squares
     classification", Rasmussen & Williams 2006, sec. 6.5).  With posterior
     mean ``m`` and variance ``v`` of that GP the probability that a design
     can be evaluated is taken as ``P_ok = Phi(gamma m / sqrt(1 + gamma^2 v))``,
     ``gamma = 3`` (a probit link averaged over the latent uncertainty), i.e.
     0.5 on the estimated boundary, ~0.999 where the labels say "+1" and
     ~0.001 where they say "-1".  Failed designs carry no objective or
     constraint values, so they are excluded from the other GPs.

3. *Acquisition* (maximised in log form for numerical robustness):

   * feasible incumbent ``f*`` known:
     ``a(x) = EI(x) * prod_i PoF_i(x) * P_ok(x)`` with
     ``EI = s (z Phi(z) + phi(z))``, ``z = (f* - xi - m) / s`` (Jones et al.
     1998) and ``PoF_i = Phi((tol - m_i) / s_i)`` (Schonlau 1997; Gardner et
     al. 2014);
   * no feasible point yet: ``a(x) = prod_i PoF_i(x) * P_ok(x)``.  Its
     logarithm decays like ``-(m_i / s_i)^2 / 2`` in the infeasible region, so
     the search is pulled towards the predicted feasible set even where
     the product itself underflows;
   * fewer than two successful evaluations: random unevaluated designs.

   *Multi-objective* problems use ParEGO (Knowles 2006): at every iteration
   the objectives are normalised to [0, 1] over the evaluated designs, a
   weight vector ``w`` is drawn uniformly from the simplex and a GP is fitted to
   the augmented Tchebycheff scalarisation
   ``s(x) = max_j w_j f_j(x) + rho sum_j w_j f_j(x)`` (``rho = 0.05``); the
   acquisition is the constrained EI of ``s``.

4. *Acquisition maximisation*: a candidate set of uniform random points
   plus Gaussian perturbations (several length scales, random coordinate
   subsets) of the best designs so far is snapped onto the design space
   (discrete variables to bin centres) and scored; the best ``n_refine``
   unevaluated candidates are refined with L-BFGS-B using the analytic
   gradient of the log acquisition over the continuous coordinates (discrete
   ones stay fixed).  A design that was already evaluated is never proposed
   again; the best unevaluated candidate is used instead.

5. ``batch_size > 1``: Kriging believer (Ginsbourger et al. 2010) - after
   each pick the surrogates are conditioned on their own posterior mean at
   the picked point (hyperparameters fixed), then the batch is evaluated.

Hyperparameters are re-estimated every iteration up to 50 points, every 2nd
up to 100, every 4th up to 200 and every 8th beyond (``refit_every`` overrides);
in between the GPs are only re-conditioned on the new data.

Output warp (``transform``)
---------------------------
Normalised constraint values are often heavy tailed (e.g. quadratic growth
away from a thin feasible region) while only their behaviour near the
threshold matters.  A warped constraint is modelled as
``g -> asinh((g - tol) / s_g)`` with ``s_g`` the median of ``|g - tol|`` over
the successful evaluations: linear near the threshold, logarithmic in the
tails, strictly increasing, and it maps the threshold to 0, so feasibility is
unchanged.  ``"auto"`` (default) warps a constraint only when
``max |g - tol| > 10 median |g - tol|`` and leaves the objective alone
(measured on the benchmarks: the constraint warp improves g06 by ~50x, an
objective warp degrades smooth polynomial-like objectives such as Rosenbrock).
``"asinh"`` warps all constraints and also the objective, with
``y -> asinh((y - med) / (med - min))`` (linear around the better half, log
for the bad tail; EI is then computed in the warped scale) - an option for
objectives with extreme tails.  ``"none"`` disables warping.
"""
from __future__ import annotations

import time
from math import log, pi, sqrt

import numpy as np
from scipy.optimize import minimize
from scipy.special import erfcx, log_ndtr, ndtr

from ..gp import GaussianProcess, blas_threads
from ..problem import rank_key
from ..result import Result, finish
from ..sampling import as_rng, sample_unit

_LOG_SQRT_2PI = 0.5 * log(2 * pi)
_GAMMA = 3.0
_TINY = 1e-150


# ---------------------------------------------------------------------------
# acquisition building blocks (public: they are tested against quadrature)
# ---------------------------------------------------------------------------
def expected_improvement(mean, std, best, xi: float = 0.0) -> np.ndarray:
    """``E[max(best - xi - Y, 0)]`` for ``Y ~ N(mean, std^2)`` (minimisation).

    ``EI = s (z Phi(z) + phi(z))`` with ``z = (best - xi - mean) / s``; for
    ``s = 0`` it is ``max(best - xi - mean, 0)``.
    """
    mean, std = np.broadcast_arrays(np.asarray(mean, dtype=float), np.asarray(std, dtype=float))
    imp = best - xi - mean
    pos = std > 0
    z = imp / np.where(pos, std, 1.0)
    ei = std * (z * ndtr(z) + np.exp(-0.5 * z * z) / sqrt(2 * pi))
    return np.maximum(np.where(pos, ei, imp), 0.0)


def _log_h(z: np.ndarray) -> np.ndarray:
    """``log(phi(z) + z Phi(z))``, accurate for very negative ``z``."""
    shape = np.shape(z)
    z = np.atleast_1d(np.asarray(z, dtype=float))
    out = np.empty_like(z)
    hi = z > -1.0
    zh = z[hi]
    out[hi] = np.log(np.exp(-0.5 * zh * zh) / sqrt(2 * pi) + zh * ndtr(zh))
    mid = (~hi) & (z > -1e3)
    zm = z[mid]
    # phi(z) + z Phi(z) = phi(z) (1 + z sqrt(pi/2) erfcx(-z / sqrt 2))
    out[mid] = (-0.5 * zm * zm - _LOG_SQRT_2PI
                + np.log1p(zm * sqrt(pi / 2) * erfcx(-zm / sqrt(2.0))))
    lo = ~(hi | mid)
    zl = z[lo]
    # asymptotic series of the Mills ratio: 1 + z R(z) ~ 1/z^2 - 3/z^4 + 15/z^6
    t = (1.0 / zl) ** 2
    with np.errstate(over="ignore"):
        out[lo] = (-0.5 * zl * zl - _LOG_SQRT_2PI - 2 * np.log(-zl)
                   + np.log1p(-3.0 * t + 15.0 * t * t))
    return out.reshape(shape)


def log_expected_improvement(mean, std, best, xi: float = 0.0) -> np.ndarray:
    """Logarithm of :func:`expected_improvement`, finite far from the incumbent (``std > 0``)."""
    mean, std = np.broadcast_arrays(np.asarray(mean, dtype=float), np.asarray(std, dtype=float))
    std = np.maximum(std, _TINY)
    return np.log(std) + _log_h((best - xi - mean) / std)


def probability_of_feasibility(mean, std, tol: float = 0.0) -> np.ndarray:
    """``P[G <= tol]`` for ``G ~ N(mean, std^2)``."""
    mean, std = np.broadcast_arrays(np.asarray(mean, dtype=float), np.asarray(std, dtype=float))
    return ndtr((tol - mean) / np.maximum(std, _TINY))


def augmented_tchebycheff(F, weights, rho: float = 0.05) -> np.ndarray:
    """ParEGO scalarisation ``max_j w_j f_j + rho sum_j w_j f_j`` of the rows of ``F``."""
    WF = np.atleast_2d(np.asarray(F, dtype=float)) * np.asarray(weights, dtype=float)
    return WF.max(axis=1) + rho * WF.sum(axis=1)


# ---------------------------------------------------------------------------
# output warping
# ---------------------------------------------------------------------------
class _Warp:
    """Strictly increasing map ``y -> asinh((y - c) / s)`` (or the identity).

    Constraint (``anchor`` = feasibility threshold): ``c = anchor``,
    ``s = median |y - anchor|``; applied for ``kind="asinh"`` or, with
    ``"auto"``, when ``max |y - anchor| > 10 s``.
    Objective (``anchor=None``): ``c = median``, ``s = median - min``; applied
    only for ``kind="asinh"``.
    """

    def __init__(self, kind: str, y: np.ndarray, anchor: float | None = None):
        y = np.asarray(y, dtype=float)
        self.identity = True
        self.c, self.s = 0.0, 1.0
        if kind == "none" or len(y) < 3:
            return
        if anchor is None:
            if kind != "asinh":
                return
            c = float(np.median(y))
            s, tail = c - float(np.min(y)), np.inf
        else:
            a = np.abs(y - anchor)
            c, s, tail = float(anchor), float(np.median(a)), float(np.max(a))
        if not (s > 0 and np.isfinite(s)):
            return
        if kind == "asinh" or tail > 10.0 * s:
            self.identity, self.c, self.s = False, c, s

    def __call__(self, y):
        y = np.asarray(y, dtype=float)
        return y if self.identity else np.arcsinh((y - self.c) / self.s)


# ---------------------------------------------------------------------------
# acquisition
# ---------------------------------------------------------------------------
class _Acquisition:
    """Log of EI x prod PoF x P_ok and its gradient."""

    def __init__(self, obj_gp, best, con_gps, con_tols, fail_gp, xi=0.0):
        self.obj_gp, self.best, self.xi = obj_gp, best, xi
        self.con_gps, self.con_tols = list(con_gps), list(con_tols)
        self.fail_gp = fail_gp

    def value(self, U: np.ndarray) -> np.ndarray:
        U = np.atleast_2d(U)
        out = np.zeros(len(U))
        if self.obj_gp is not None:
            m, v = self.obj_gp.predict(U)
            out += log_expected_improvement(m, np.sqrt(v), self.best, self.xi)
        for gp, tol in zip(self.con_gps, self.con_tols):
            m, v = gp.predict(U)
            out += log_ndtr((tol - m) / np.maximum(np.sqrt(v), _TINY))
        if self.fail_gp is not None:
            m, v = self.fail_gp.predict(U)
            out += log_ndtr(_GAMMA * m / np.sqrt(1.0 + _GAMMA ** 2 * v))
        return np.where(np.isfinite(out), out, -np.inf)

    def value_grad(self, u: np.ndarray):
        """Value and gradient at a single point."""
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            val, grad = self._value_grad(u)
        if not (np.isfinite(val) and np.all(np.isfinite(grad))):
            return -np.inf, np.zeros_like(grad)
        return val, grad

    def _value_grad(self, u: np.ndarray):
        U = np.atleast_2d(u)
        val = 0.0
        grad = np.zeros(U.shape[1])
        if self.obj_gp is not None:
            m, v, dm, dv = (a[0] for a in self.obj_gp.predict_grad(U))
            s = max(sqrt(v), _TINY)
            ds = dv / (2 * s)
            z = (self.best - self.xi - m) / s
            lh = float(_log_h(np.array([z]))[0])
            ratio = np.exp(log_ndtr(z) - lh)               # h'(z) / h(z), h' = Phi
            val += log(s) + lh
            grad += ds / s + ratio * (-dm - z * ds) / s
        for gp, tol in zip(self.con_gps, self.con_tols):
            m, v, dm, dv = (a[0] for a in gp.predict_grad(U))
            s = max(sqrt(v), _TINY)
            ds = dv / (2 * s)
            z = (tol - m) / s
            lp = float(log_ndtr(z))
            val += lp
            grad += np.exp(-0.5 * z * z - _LOG_SQRT_2PI - lp) * (-dm - z * ds) / s
        if self.fail_gp is not None:
            m, v, dm, dv = (a[0] for a in self.fail_gp.predict_grad(U))
            q = 1.0 + _GAMMA ** 2 * v
            t = _GAMMA * m / sqrt(q)
            lp = float(log_ndtr(t))
            dt = _GAMMA * dm / sqrt(q) - 0.5 * _GAMMA ** 3 * m * dv / q ** 1.5
            val += lp
            grad += np.exp(-0.5 * t * t - _LOG_SQRT_2PI - lp) * dt
        return val, grad


def _key(u: np.ndarray) -> tuple:
    return tuple(np.round(u, 12).tolist())


def _refit_period(n: int) -> int:
    return 1 if n <= 50 else 2 if n <= 100 else 4 if n <= 200 else 8


def _candidates(rng, space, n_cand: int, incumbents: np.ndarray) -> np.ndarray:
    """Uniform points plus multi-scale perturbations of the incumbents, snapped."""
    d = space.dim
    n_glob = n_cand if len(incumbents) == 0 else n_cand // 2
    parts = [rng.random((n_glob, d))]
    n_loc = n_cand - n_glob
    if n_loc > 0:
        k = len(incumbents)
        # the best incumbent gets half of the local candidates
        idx = np.where(rng.random(n_loc) < 0.5, 0, rng.integers(0, k, n_loc))
        scale = np.exp(rng.uniform(log(1e-4), log(0.3), n_loc))[:, None]
        width = np.array([1.0 / v.n if v.discrete else 0.0 for v in space.variables])
        sig = np.maximum(scale, width[None, :])
        p = rng.choice([1.0, 0.5, min(1.0, 2.0 / d)], n_loc)[:, None]
        mask = rng.random((n_loc, d)) < p
        forced = rng.integers(0, d, n_loc)
        mask[np.arange(n_loc), forced] = True
        pts = incumbents[idx] + mask * sig * rng.normal(size=(n_loc, d))
        # reflect at the cube faces
        pts = np.abs(pts)
        pts = 1.0 - np.abs(1.0 - pts)
        parts.append(np.clip(pts, 0.0, 1.0))
    return space.snap(np.vstack(parts)), n_glob


def _propose(rng, space, acq: _Acquisition | None, seen: set, incumbents: np.ndarray,
             n_cand: int, n_refine: int):
    """Best unevaluated design under ``acq`` (random if ``acq`` is None). Returns (u, value)."""
    C, n_glob = _candidates(rng, space, n_cand, incumbents)
    keys = [tuple(r) for r in np.round(C, 12).tolist()]
    fresh, local_seen = [], set()
    for i, k in enumerate(keys):
        if k not in seen and k not in local_seen:
            local_seen.add(k)
            fresh.append(i)
    if not fresh:
        return None, -np.inf
    C = C[fresh]
    n_glob = int(np.searchsorted(fresh, n_glob))     # fresh global candidates come first
    if acq is None:
        return C[0], np.nan
    vals = acq.value(C)
    order = np.argsort(-vals, kind="stable")
    best_u, best_v = C[order[0]], float(vals[order[0]])
    cont = ~space.discrete_mask
    if n_refine > 0 and cont.any() and np.isfinite(best_v):
        bounds = [(0.0, 1.0)] * int(cont.sum())
        # starts: the best candidates overall, and always the best *global* one so that a
        # promising region away from the incumbents is refined too
        starts = list(order[:n_refine])
        if n_refine > 1 and 0 < n_glob < len(C):
            ig = int(np.argmax(vals[:n_glob]))
            if ig not in starts:
                starts[-1] = ig
        for i in starts:
            if not np.isfinite(vals[i]):
                continue
            base = C[i].copy()

            def neg(xc, base=base):
                u = base.copy()
                u[cont] = xc
                v, g = acq.value_grad(u)
                if not np.isfinite(v):
                    return 1e25, np.zeros(len(xc))
                return -v, -g[cont]

            res = minimize(neg, base[cont], jac=True, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 25})
            u = base.copy()
            u[cont] = np.clip(res.x, 0.0, 1.0)
            u = space.snap(u)
            v = float(acq.value(u[None, :])[0])
            if v > best_v and _key(u) not in seen:
                best_u, best_v = u, v
    return best_u, best_v


def _as_u(space, point) -> np.ndarray:
    if isinstance(point, dict):
        return space.snap(space.encode(point))
    u = np.asarray(point, dtype=float)
    if u.shape != (space.dim,):
        raise ValueError(f"initial points must be design dicts or vectors of length {space.dim}")
    if np.any(u < 0) or np.any(u > 1) or not np.all(np.isfinite(u)):
        raise ValueError("initial unit-cube vectors must lie in [0, 1]")
    return space.snap(u)


# ---------------------------------------------------------------------------
# the optimiser
# ---------------------------------------------------------------------------
def bayes(problem, budget: int, seed: int = 0, callback=None, n_init: int | None = None,
          initial=None, init_method: str = "lhs", kernel: str = "matern52", xi: float = 0.0,
          batch_size: int = 1, refit_every: int | None = None, n_candidates: int | None = None,
          n_refine: int = 3, n_restarts: int = 2, transform: str = "auto", rho: float = 0.05,
          blas_threads_limit: int | None = 1, **options) -> Result:
    """Bayesian optimisation; see the module docstring for the method.

    Options
    -------
    n_init : number of space-filling initial points (default: enough to reach
        ``max(4, 2 (d + 1))`` together with ``initial``; never more than the budget).
    initial : sequence of starting designs, each a unit-cube vector or a design dict.
    init_method : "lhs" (default), "sobol" or "uniform".
    kernel : "matern52" (default) or "se".
    xi : EI exploration offset in (warped) objective units, default 0.
    batch_size : designs proposed per surrogate update (Kriging believer for > 1).
    refit_every : hyperparameter re-estimation period in iterations (default: 1/2/4/8
        for n <= 50/100/200/more).
    n_candidates : size of the acquisition candidate set (default ``min(5000, 1000 + 250 d)``).
    n_refine : number of candidates refined by gradient ascent (0 disables).
    n_restarts : starting points (prior mode + random draws) of a full hyperparameter
        search, besides the warm start.  A full search is done at the first fit and at every
        4th re-estimation; the others start from the current hyperparameters only.
    transform : output warp "auto" (default: heavy-tailed constraints only), "asinh"
        (all constraints and the objective) or "none".
    rho : augmentation coefficient of the Tchebycheff scalarisation (multi-objective).
    blas_threads_limit : BLAS threads used by the surrogate algebra (default 1, which is
        about twice as fast as 4 threads for these matrix sizes; ``None`` leaves the
        process setting alone).  The limit is not in force while the problem is evaluated.
    """
    if options:
        raise TypeError(f"unknown options: {sorted(options)}")
    if transform not in ("auto", "asinh", "none"):
        raise ValueError("transform must be 'auto', 'asinh' or 'none'")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    t0, i0, c0 = time.perf_counter(), problem.n_evals, problem.n_calls
    budget = int(budget)
    rng = as_rng(seed)
    space = problem.space
    d, n_obj, n_con = problem.dim, problem.n_obj, problem.n_con
    tol = float(problem.feasibility_tol)
    init_pts = [_as_u(space, p) for p in (initial if initial is not None else [])]
    if n_init is None:
        n_init = max(max(4, 2 * (d + 1)) - len(init_pts), 0)
    n_cand = int(n_candidates) if n_candidates is not None else min(5000, 1000 + 250 * d)
    opts = {"n_init": int(n_init), "n_initial_points": len(init_pts), "init_method": init_method,
            "kernel": kernel, "xi": xi, "batch_size": int(batch_size), "refit_every": refit_every,
            "n_candidates": n_cand, "n_refine": int(n_refine), "n_restarts": int(n_restarts),
            "transform": transform, "rho": rho, "blas_threads_limit": blas_threads_limit}

    evals: list = []           # distinct evaluations of this run, in order
    seen: set = set()
    trace: list[dict] = []
    state = {"stop": False}

    def used() -> int:
        return problem.n_calls - c0

    def evaluate(u) -> bool:
        """Evaluate ``u``; returns False when the run must stop."""
        e = problem.evaluate_u(u)
        k = _key(e.u)
        if k not in seen:
            seen.add(k)
            evals.append(e)
        if callback is not None and callback(evals):
            state["stop"] = True
        return not state["stop"]

    # -- initial design ---------------------------------------------------------
    msg = "budget exhausted"
    n_space = max(min(int(n_init), budget - len(init_pts)), 0)
    U0 = init_pts + list(space.snap(sample_unit(n_space, d, rng, init_method)))
    if len(U0) > 1:
        problem.prefetch(np.array(U0[: max(budget - used(), 0)]))
    for u in U0:
        if used() >= budget or state["stop"]:
            break
        if _key(u) in seen:
            continue
        evaluate(u)
    trace.append({"iter": 0, "phase": "init", "n": len(evals),
                  "n_feasible": sum(e.feasible for e in evals)})

    # -- sequential phase -------------------------------------------------------
    mk = dict(kernel=kernel, n_restarts=n_restarts)
    seeds = rng.integers(0, 2 ** 31 - 1, size=n_con + 2)
    gp_obj = GaussianProcess(seed=int(seeds[0]), **mk)
    gp_con = [GaussianProcess(seed=int(s), **mk) for s in seeds[1:1 + n_con]]
    gp_fail = GaussianProcess(seed=int(seeds[-1]), standardize=False, **mk)
    it = 0
    since_refit, n_refits = 10 ** 9, 0
    while used() < budget and not state["stop"]:
        it += 1
        t_it = time.perf_counter()
        with blas_threads(blas_threads_limit):
            ok = [e for e in evals if not e.failed]
            feas = np.array([e.feasible for e in ok], dtype=bool)
            info = {"iter": it, "phase": "random", "n": len(evals), "n_ok": len(ok),
                    "n_feasible": int(feas.sum())}
            acq = None
            incumbents = np.empty((0, d))
            models: list = []        # (gp, X, y) for Kriging-believer updates
            if len(ok) >= 2:
                X = np.array([e.u for e in ok])
                F = np.array([e.f for e in ok])
                G = np.array([e.g for e in ok]).reshape(len(ok), n_con)
                period = refit_every if refit_every else _refit_period(len(ok))
                refit = since_refit >= period
                since_refit = 1 if refit else since_refit + 1
                n_refits += int(refit)
                info["refit"] = bool(refit)

                def update(gp, Xd, y):
                    if gp.theta is None:
                        gp.fit(Xd, y)
                    elif refit:
                        # warm start alone, with a full multi-start every 4th re-estimation
                        gp.fit(Xd, y, n_restarts=None if n_refits % 4 == 0 else 0)
                    else:
                        gp.condition(Xd, y)
                    models.append((gp, Xd, np.asarray(y, dtype=float)))

                # objective (scalarised for several objectives)
                if n_obj == 1:
                    y = F[:, 0]
                else:
                    lo, hi = F.min(axis=0), F.max(axis=0)
                    span = np.where(hi > lo, hi - lo, 1.0)
                    w = rng.dirichlet(np.ones(n_obj))
                    y = augmented_tchebycheff((F - lo) / span, w, rho)
                    info["weights"] = w.tolist()
                # constraints
                con_tols = []
                for i in range(n_con):
                    wg = _Warp(transform, G[:, i], anchor=tol)
                    update(gp_con[i], X, wg(G[:, i]))
                    con_tols.append(float(wg(tol)))
                # failure classifier
                use_fail = len(ok) < len(evals)
                if use_fail:
                    Xa = np.array([e.u for e in evals])
                    update(gp_fail, Xa, np.array([-1.0 if e.failed else 1.0 for e in evals]))
                obj = None
                best = None
                if feas.any():
                    wy = _Warp(transform, y)
                    yw = wy(y)
                    update(gp_obj, X, yw)
                    obj, best = gp_obj, float(np.min(yw[feas]))
                    rank = np.argsort(np.where(feas, y, np.inf), kind="stable")
                    rank = rank[:min(5, int(feas.sum()))]
                    info["phase"] = "ei" if n_obj == 1 else "parego"
                    info["lengthscales"] = gp_obj.lengthscales.tolist()
                else:
                    cv = np.array([e.cv for e in ok])
                    rank = np.argsort(cv, kind="stable")[:min(5, len(ok))]
                    info["phase"] = "feasibility"
                incumbents = X[rank]
                if obj is not None or gp_con or use_fail:
                    acq = _Acquisition(obj, best, gp_con, con_tols,
                                       gp_fail if use_fail else None, xi)
            info["fit_time"] = time.perf_counter() - t_it
            t_acq = time.perf_counter()

            q = min(int(batch_size), budget - used())
            batch, batch_keys = [], set()
            for j in range(q):
                u, val = _propose(rng, space, acq, seen | batch_keys, incumbents, n_cand, n_refine)
                if u is None:
                    break
                batch.append(u)
                batch_keys.add(_key(u))
                info.setdefault("log_acq", []).append(None if not np.isfinite(val) else float(val))
                if acq is not None and j + 1 < q:
                    # Kriging believer: condition every surrogate on its own mean at u
                    for k, (gp, Xd, yd) in enumerate(models):
                        Xd = np.vstack([Xd, u])
                        yd = np.append(yd, gp.predict(u[None, :], return_var=False)[0])
                        gp.condition(Xd, yd)
                        models[k] = (gp, Xd, yd)
            info["acq_time"] = time.perf_counter() - t_acq
        if not batch:
            msg = "design space exhausted"
            trace.append(info)
            break
        if len(batch) > 1:
            problem.prefetch(np.array(batch[: max(budget - used(), 0)]))
        for u in batch:
            if used() >= budget or not evaluate(u):
                break
        best_e = min(evals, key=rank_key) if n_obj == 1 and evals else None
        if best_e is not None:
            info["best_f"] = float(best_e.f[0]) if best_e.feasible else None
            info["best_cv"] = float(best_e.cv) if np.isfinite(best_e.cv) else None
        trace.append(info)
    if state["stop"]:
        msg = "stopped by callback"
    return finish("bayes", problem, seed, opts, i0, c0, t0, msg, trace=trace, extra=evals)
