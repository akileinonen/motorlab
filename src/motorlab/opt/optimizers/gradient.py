"""Multi-start SLSQP with finite-difference derivatives, plus sensitivity tools.

Local method
------------
Each start solves, in unit-cube coordinates ``z`` of the *continuous*
variables,

    minimise f(z) / s_f   subject to   -g_i(z) >= 0,   0 <= z <= 1

with scipy's SLSQP (Kraft 1988): a sequential quadratic programming method
that builds a BFGS model of the Lagrangian and solves a linearly constrained
quadratic subproblem per iteration.  Near a regular minimiser it converges
superlinearly, so a few tens of gradient evaluations usually suffice - far
fewer than a population method needs, but it only finds the local optimum of
the basin it starts in and it needs a smooth model.  ``s_f = max(|f(z0)|,
|grad f(z0)|_inf)`` normalises the objective (the constraints are already
normalised by the problem) so that the tolerance ``ftol`` is relative.

Derivatives
-----------
All derivatives are finite differences taken through ``problem.evaluate_u``,
so every model call is logged and counted against the budget.  One sweep
yields the gradient of the objective *and* the Jacobian of all constraints.

    forward   df/du_j ~ (f(u + h e_j) - f(u)) / h                 n calls
    central   df/du_j ~ (f(u + h e_j) - f(u - h e_j)) / (2 h)     2 n calls

Step-size trade-off.  With ``eps`` the absolute noise of the model output
(round-off, but more often the tolerance of an inner iterative or FEM solve):

    forward   error ~ (h / 2) |f''|  +  2 eps / h     minimal at h* ~ 2 sqrt(eps / |f''|)
    central   error ~ (h^2 / 6) |f'''| + eps / h      minimal at h* ~ (3 eps / |f'''|)^(1/3)

i.e. truncation error grows with ``h`` while noise is amplified by ``1/h``.
For a model accurate to machine precision (eps ~ 1e-16) the optimum is
h ~ 1e-8 (forward) or ~ 1e-5 (central); for a model with relative noise 1e-8
it is ~ 1e-4 and ~ 1e-3.  The default ``fd_step = 1e-6`` (a millionth of each
variable's range) is safe for analytic models; *increase it for noisy models*
(a symptom of a too small step is SLSQP reporting "positive directional
derivative for linesearch" or erratic sensitivities).  Steps are kept inside
the box: forward differences flip to backward at the upper bound, central
differences switch to the second-order one-sided formula
``(-3 f(u) + 4 f(u + h) - f(u + 2h)) / (2h)`` next to a bound.

``fd_method="auto"`` (default) runs SLSQP with cheap forward differences and
then polishes the solution with central differences, whose O(h^2) accuracy
removes the O(h) bias of the forward-difference stationary point.

Note that the problem's evaluation cache identifies designs whose unit
coordinates agree to 1e-12, so steps below about 1e-9 are not meaningful.

Limitations
-----------
* **Discrete variables are held fixed** at the value of each start (the
  snapped ``x0`` or the snapped space-filling point).  The method therefore
  optimises the continuous variables *for a given* choice of turns, wire
  gauge, slot count, ...; use a global method (DE, CMA-ES) to choose the
  discrete variables and this one to refine the result.
* The model must be smooth in the continuous variables; kinks, look-up tables
  without interpolation or solver noise larger than ``fd_step`` allows will
  stall the line search.
* A start is skipped when a violated constraint has zero gradient with respect
  to the continuous variables there (typically a constraint that depends only
  on the fixed discrete variables): no continuous step can repair it.
* A failed evaluation is replaced by large finite values (objective and all
  constraints worse than anything seen so far) so that the line search backs
  off; a start whose first point fails is skipped.

Budget
------
Starts share the budget: each may use an equal part of what is left, so an
early start that converges quickly leaves more for the later ones; starts
that were cut off are resumed afterwards, most promising first.  When the
budget runs out the current SLSQP run is interrupted by an internal exception
and the best design seen so far is returned.

Feasibility
-----------
SQP iterates approach an active constraint from both sides and satisfy it only
to round-off, which the strict feasibility test of the problem (``g <= 0``)
would reject.  SLSQP is therefore given ``g <= -margin`` (default 1e-9 in
normalised units), and a slightly infeasible final point is pulled back by
Newton steps on the violated constraints.

Tools for understanding a design
--------------------------------
:func:`finite_difference_gradient` (unit-cube Jacobians),
:func:`sensitivity` (d metric / d variable in physical units) and
:func:`kkt_check` (Lagrange multipliers and stationarity residual at a
candidate optimum).

References
----------
* D. Kraft, "A software package for sequential quadratic programming",
  DFVLR-FB 88-28, 1988.
* J. Nocedal, S. J. Wright, "Numerical Optimization", 2nd ed., Springer 2006,
  chapters 8 (finite differences), 12 (KKT conditions) and 18 (SQP).
"""
from __future__ import annotations

import math
import time

import numpy as np

from ..problem import Evaluation, rank_key
from ..result import Result, finish
from ..sampling import as_rng

FD_METHODS = ("forward", "central")


class _Stop(Exception):
    """Internal: the whole optimisation must end (budget exhausted, callback)."""


class _StartLimit(Exception):
    """Internal: the current start used up its share of the budget."""


class _Run:
    """Budget-aware evaluator that never pays twice for a design it has already seen."""

    def __init__(self, problem, budget: int, callback=None):
        self.problem, self.budget, self.callback = problem, int(budget), callback
        self.c0 = problem.n_calls
        self.seen: dict[tuple, Evaluation] = {}
        self.evals: list[Evaluation] = []
        self.limit = self.budget                 # limit of the current start (in calls used)

    @property
    def used(self) -> int:
        return self.problem.n_calls - self.c0

    @property
    def remaining(self) -> int:
        return self.budget - self.used

    def __call__(self, u) -> Evaluation:
        k = tuple(np.round(self.problem.space.snap(u), 12).tolist())
        ev = self.seen.get(k)
        if ev is not None:
            return ev
        if self.remaining <= 0:
            raise _Stop("budget exhausted")
        if self.used >= self.limit:
            raise _StartLimit()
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


# ---------------------------------------------------------------------------
# finite differences
# ---------------------------------------------------------------------------
def _fd_columns(u, base_vals, values_at, step: float, method: str, columns):
    """Finite-difference Jacobian of a vector function along the given unit-cube axes.

    ``values_at(u)`` returns the vector of outputs or ``None`` when the model
    failed there.  Returns an array (n_outputs, len(u)) with NaN in columns
    that were not requested or could not be computed.
    """
    if method not in FD_METHODS:
        raise ValueError(f"method must be one of {FD_METHODS}")
    if not 0.0 < step <= 0.25:
        raise ValueError("step must be in (0, 0.25]")
    J = np.full((len(base_vals), len(u)), np.nan)
    h = float(step)

    def at(j, delta):
        x = u.copy()
        x[j] = u[j] + delta
        if x[j] < 0.0 or x[j] > 1.0:
            return None
        return values_at(x)

    for j in columns:
        col = None
        if method == "forward":
            for s in ((1.0, -1.0) if u[j] + h <= 1.0 else (-1.0, 1.0)):
                a = at(j, s * h)                          # other side if this one fails
                if a is not None:
                    col = (a - base_vals) / (s * h)
                    break
        elif u[j] - h >= 0.0 and u[j] + h <= 1.0:
            a, b = at(j, h), at(j, -h)
            if a is not None and b is not None:
                col = (a - b) / (2.0 * h)
            elif a is not None:
                col = (a - base_vals) / h
            elif b is not None:
                col = (base_vals - b) / h
        else:
            s = 1.0 if u[j] - h < 0.0 else -1.0           # second-order one-sided stencil
            a, b = at(j, s * h), at(j, 2.0 * s * h)
            if a is not None and b is not None:
                col = (-3.0 * base_vals + 4.0 * a - b) / (2.0 * s * h)
            elif a is not None:
                col = (a - base_vals) / (s * h)
        if col is not None:
            J[:, j] = col
    return J


def finite_difference_gradient(problem, u, step: float = 1e-6, method: str = "central",
                               variables=None, evaluate=None):
    """Finite-difference derivatives of objectives and constraints in unit-cube coordinates.

    Parameters
    ----------
    u : unit-cube point (or design dict); it is snapped first, so discrete
        coordinates sit at their bin centres.
    step : step ``h`` in unit-cube units, i.e. as a fraction of each variable's range.
    method : ``"central"`` (error O(h^2), 2 calls per variable) or
        ``"forward"`` (error O(h), 1 call per variable).  See the module
        docstring for the choice of ``h``.
    variables : indices of the axes to differentiate; default all continuous
        variables (a discrete variable has no derivative: its axis is
        piecewise constant).
    evaluate : callable ``u -> Evaluation``; defaults to ``problem.evaluate_u``.

    Returns
    -------
    (df, dg, base) : ``df[k, j] = d f_k / d u_j`` (minimisation form),
        ``dg[i, j] = d g_i / d u_j`` (normalised constraints) and the base
        Evaluation.  Columns that were not requested, or where the model
        failed on both sides, are NaN; everything is NaN if the base point failed.
    """
    evaluate = evaluate or problem.evaluate_u
    u = problem.space.snap(_as_u(problem, u))
    base = evaluate(u)
    n_obj, n_con, d = problem.n_obj, problem.n_con, problem.dim
    if variables is None:
        variables = np.flatnonzero(~problem.space.discrete_mask)
    if base.failed:
        return np.full((n_obj, d), np.nan), np.full((n_con, d), np.nan), base

    def values_at(x):
        e = evaluate(x)
        return None if e.failed else np.concatenate([e.f, e.g])

    J = _fd_columns(u, np.concatenate([base.f, base.g]), values_at, step, method,
                    [int(j) for j in variables])
    return J[:n_obj], J[n_obj:], base


# ---------------------------------------------------------------------------
# sensitivity analysis
# ---------------------------------------------------------------------------
def _is_number(v) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


def sensitivity(problem, design_or_u, rel_step: float = 1e-4, method: str = "central") -> dict:
    """Derivatives of every objective and constraint metric with respect to every variable.

    For a continuous variable ``x`` the derivative ``d metric / d x`` is a
    finite difference with step ``rel_step`` times the variable's range (for
    a log-scaled variable: of its logarithmic range), converted to physical
    units by the chain rule ``d m / d x = (d m / d u) (d u / d x)`` with
    ``d u / d x = 1 / (hi - lo)`` or ``1 / (x ln(hi / lo))``.

    For a discrete variable the derivative is the difference quotient between
    the neighbouring levels (central where both neighbours exist, one-sided
    at the ends of the range): ``delta metric / delta value`` for integers and
    numeric catalogues, ``delta metric`` per level for non-numeric choices.

    Returns a dict with

    ``design``       the (snapped) design that was analysed
    ``values``       ``{metric: value}``
    ``derivatives``  ``{metric: {variable: d metric / d variable}}`` in
                     physical units (metric unit per variable unit)
    ``normalized``   ``{metric: {variable: d metric / d u}}``: the linearised
                     change of the metric over the variable's *whole range* -
                     directly comparable between variables, use it to rank
                     which variables matter
    ``elasticity``   ``{metric: {variable: (x / m) d m / d x}}``: percent
                     change of the metric per percent change of the variable
                     (``None`` where undefined)
    ``ranking``      ``{metric: [variables, most influential first]}`` by ``|normalized|``
    ``objectives`` / ``constraints``  which metrics those are; constraints
                     also list ``g`` (normalised value, <= 0 feasible) and ``active``
    ``n_calls``      model evaluations requested

    Metrics are the raw model outputs named by the objectives and constraints
    (not sign-flipped or normalised).  Entries are ``None`` where the model
    failed on both sides of a variable.
    """
    space = problem.space
    c0 = problem.n_calls
    u = space.snap(_as_u(problem, design_or_u))
    base = problem.evaluate_u(u)
    names = []
    for item in list(problem.objectives) + list(problem.constraints):
        if item.metric not in names:
            names.append(item.metric)
    out = {"design": dict(base.design), "feasible": base.feasible, "failed": base.failed,
           "values": {}, "derivatives": {}, "normalized": {}, "elasticity": {}, "ranking": {},
           "objectives": [o.metric for o in problem.objectives],
           "constraints": [{"name": c.name, "metric": c.metric, "op": c.op, "limit": c.limit,
                            "g": None if base.failed else float(gv),
                            "active": (not base.failed) and abs(float(gv)) <= 1e-6}
                           for c, gv in zip(problem.constraints, base.g)],
           "n_calls": 0}
    if base.failed:
        out["error"] = base.error
        out["n_calls"] = problem.n_calls - c0
        return out

    def metrics_of(e):
        return np.array([float(e.metrics[k]) for k in names])

    def values_at(x):
        e = problem.evaluate_u(x)
        return None if e.failed else metrics_of(e)

    m0 = metrics_of(base)
    cont = [j for j, v in enumerate(space.variables) if not v.discrete]
    dm_du = _fd_columns(u, m0, values_at, rel_step, method, cont)
    dm_dx = np.full_like(dm_du, np.nan)
    for j in cont:
        v = space.variables[j]
        x = base.design[v.name]
        du_dx = 1.0 / (x * math.log(v.hi / v.lo)) if v.log else 1.0 / (v.hi - v.lo)
        dm_dx[:, j] = dm_du[:, j] * du_dx
    for j, v in enumerate(space.variables):
        if not v.discrete:
            continue
        i = v.index(u[j])
        pts = []                                           # (level value, metrics)
        for k in (i - 1, i + 1):
            if 0 <= k < v.n:
                x = u.copy()
                x[j] = v.centre(k)
                mk = values_at(x)
                if mk is not None:
                    pts.append((k, mk))
        if not pts:
            continue
        (ka, ma), (kb, mb) = (pts[0], pts[-1]) if len(pts) == 2 else \
            ((i, m0), pts[0]) if pts[0][0] > i else (pts[0], (i, m0))
        xa, xb = v.decode(v.centre(ka)), v.decode(v.centre(kb))
        numeric = _is_number(xa) and _is_number(xb) and xb != xa
        dm_dx[:, j] = (mb - ma) / ((xb - xa) if numeric else (kb - ka))
        dm_du[:, j] = (mb - ma) / ((kb - ka) / v.n)

    def clean(x):
        return float(x) if np.isfinite(x) else None

    for r, name in enumerate(names):
        out["values"][name] = float(m0[r])
        out["derivatives"][name] = {v.name: clean(dm_dx[r, j]) for j, v in enumerate(space.variables)}
        out["normalized"][name] = {v.name: clean(dm_du[r, j]) for j, v in enumerate(space.variables)}
        el = {}
        for j, v in enumerate(space.variables):
            x = base.design[v.name]
            ok = _is_number(x) and m0[r] != 0 and np.isfinite(dm_dx[r, j])
            if ok and v.discrete and not _is_number(v.decode(0.0)):
                ok = False
            el[v.name] = float(dm_dx[r, j] * x / m0[r]) if ok else None
        out["elasticity"][name] = el
        mag = [(-(abs(dm_du[r, j]) if np.isfinite(dm_du[r, j]) else -1.0), j)
               for j in range(space.dim)]
        out["ranking"][name] = [space.names[j] for _, j in sorted(mag)]
    out["n_calls"] = problem.n_calls - c0
    return out


# ---------------------------------------------------------------------------
# first-order optimality check
# ---------------------------------------------------------------------------
def kkt_check(problem, design_or_u, step: float = 1e-6, active_tol: float = 1e-5) -> dict:
    """Karush-Kuhn-Tucker check at a candidate optimum (continuous variables, discrete fixed).

    A feasible point ``u*`` is a first-order (KKT) point if multipliers
    ``lambda_i >= 0`` (active constraints), ``mu_j >= 0`` (active bounds) exist with

        grad f + sum_i lambda_i grad g_i - sum_{j at lower} mu_j e_j + sum_{j at upper} mu_j e_j = 0

    The multipliers are found by non-negative least squares on central-difference
    gradients; ``residual_abs`` is the norm of the left-hand side (objective
    units per unit-cube length) and ``residual`` the same divided by
    ``|grad f|`` (``None`` if the gradient vanishes; at an unconstrained
    optimum ``|grad f|`` is itself the residual, so judge ``residual_abs``
    there).  A small residual (limited by the finite-difference error,
    typically below 1e-6 relative) means no feasible first-order descent
    direction exists.  ``multipliers[name]`` is the shadow price of a constraint in
    units of (minimised) objective per unit of *normalised* constraint: relaxing
    the limit by ``delta`` (physical units) improves the objective by about
    ``lambda * delta / scale``.

    Returns ``{"residual", "residual_abs", "grad_norm", "multipliers", "bound_multipliers",
    "active", "active_bounds", "feasible", "n_calls"}``.
    """
    from scipy.optimize import nnls
    c0 = problem.n_calls
    df, dg, base = finite_difference_gradient(problem, design_or_u, step=step, method="central")
    free = np.flatnonzero(~problem.space.discrete_mask)
    out = {"residual": None, "residual_abs": None, "grad_norm": None, "multipliers": {}, "bound_multipliers": {},
           "active": [], "active_bounds": {}, "feasible": base.feasible,
           "n_calls": problem.n_calls - c0}
    if base.failed or not len(free) or not np.all(np.isfinite(df[0, free])):
        return out
    gf = df[0, free]
    cols, labels = [], []
    for i, c in enumerate(problem.constraints):
        if abs(base.g[i]) <= active_tol and np.all(np.isfinite(dg[i, free])):
            cols.append(dg[i, free])
            labels.append(("g", i))
    names = problem.space.names
    for k, j in enumerate(free):
        e = np.zeros(len(free))
        if base.u[j] <= active_tol:
            e[k] = -1.0
            cols.append(e)
            labels.append(("lower", j))
        elif base.u[j] >= 1.0 - active_tol:
            e[k] = 1.0
            cols.append(e)
            labels.append(("upper", j))
    gnorm = float(np.linalg.norm(gf))
    if cols:
        A = np.array(cols).T
        lam, _ = nnls(A, -gf)
        res = float(np.linalg.norm(A @ lam + gf))
    else:
        lam, res = np.zeros(0), gnorm
    con_names = [c.name for c in problem.constraints]
    for (kind, idx), val in zip(labels, lam):
        if kind == "g":
            key = con_names[idx] if con_names.count(con_names[idx]) == 1 else f"{con_names[idx]}[{idx}]"
            out["multipliers"][key] = float(val)
            out["active"].append(key)
        else:
            out["bound_multipliers"][names[idx]] = float(val)
            out["active_bounds"][names[idx]] = kind
    out["grad_norm"] = gnorm
    out["residual_abs"] = res
    out["residual"] = res / gnorm if gnorm > 0 else None
    return out


# ---------------------------------------------------------------------------
# optimizer
# ---------------------------------------------------------------------------
def gradient(problem, budget: int, seed: int = 0, callback=None, x0=None,
             n_starts: int | None = None,
             fd_step: float = 1e-6, fd_method: str = "auto", ftol: float = 1e-12,
             maxiter: int = 200, margin: float = 1e-9, start_method: str = "lhs",
             **options) -> Result:
    """Multi-start SLSQP on the continuous variables with finite-difference derivatives.

    Parameters
    ----------
    x0 : first start (u vector or design dict), e.g. the best design of a
        previous global run; its discrete variables stay fixed.
    n_starts : total number of starts (default: 1 if ``x0`` is given - pure
        local refinement - else 4).  The remaining ones are space-filling
        points (``start_method``: "lhs", "sobol" or "uniform") whose discrete
        coordinates are likewise held fixed.  Each start may use an equal
        share of the remaining budget; starts that ran out of their share are
        resumed afterwards, most promising first, while budget is left.
    fd_step : finite-difference step in unit-cube units (fraction of each
        variable's range).  Increase for noisy models - see the module docstring.
    fd_method : ``"forward"``, ``"central"`` or ``"auto"`` (forward
        differences, then a central-difference polish if SLSQP converged).
    ftol : SLSQP convergence tolerance on the normalised objective (change per
        iteration relative to the objective scale at the start point); the
        polish phase of ``"auto"`` uses ``ftol / 1000``.
    maxiter : maximum SLSQP iterations per start and phase.
    margin : SLSQP is given the constraints ``g_i <= -margin`` (normalised
        units).  SQP iterates approach an active constraint from either side
        and satisfy it only to round-off, so without a margin the "solution"
        is often infeasible by 1e-14; the margin costs about
        ``lambda * margin`` in objective.  If the best design of a start is
        still slightly infeasible, up to three Newton steps
        ``dz = -J^+ (g + 2 margin)`` on the violated constraints restore
        feasibility.

    ``result.trace`` has one record per start: start point, phases run (finite
    difference type, SLSQP iterations and status), calls used and the best
    design it reached.
    """
    if options:
        raise TypeError(f"unknown options: {sorted(options)}")
    if fd_method not in FD_METHODS + ("auto",):
        raise ValueError(f"fd_method must be one of {FD_METHODS + ('auto',)}")
    if n_starts is None:
        n_starts = 1 if x0 is not None else 4
    if n_starts < 1:
        raise ValueError("n_starts must be at least 1")
    if not 0.0 < fd_step <= 0.25:
        raise ValueError("fd_step must be in (0, 0.25]")
    from scipy.optimize import minimize

    t0, i0, c0 = time.perf_counter(), problem.n_evals, problem.n_calls
    rng = as_rng(seed)
    space = problem.space
    opts = {"n_starts": n_starts, "fd_step": fd_step, "fd_method": fd_method, "ftol": ftol,
            "maxiter": maxiter, "margin": margin, "start_method": start_method,
            "x0": None if x0 is None else "given"}
    run = _Run(problem, int(budget), callback)
    free = np.flatnonzero(~space.discrete_mask)
    n_con = problem.n_con
    starts = [] if x0 is None else [_as_u(problem, x0)]
    extra = space.sample(max(0, n_starts - len(starts)), rng, start_method)
    starts = [space.snap(u) for u in starts + list(extra)][:n_starts]
    phases = ["forward", "central"] if fd_method == "auto" else [fd_method]
    trace: list[dict] = []
    worst = {"f": None, "g": 0.0}                        # for the failed-evaluation surrogate
    message = "all starts finished"

    def local(u_start: np.ndarray, rec: dict) -> None:
        """Run the SLSQP phases from ``u_start``; raises _Stop / _StartLimit when out of budget."""

        def call(u) -> Evaluation:
            ev = run(u)
            if not ev.failed:
                f = float(ev.f[0])
                worst["f"] = f if worst["f"] is None else max(worst["f"], f)
                worst["g"] = max(worst["g"], float(np.max(ev.g, initial=0.0)))
            if rec["_best"] is None or rank_key(ev) < rank_key(rec["_best"]):
                rec["_best"] = ev
            return ev

        def full(zz):
            u = u_start.copy()
            u[free] = np.clip(zz, 0.0, 1.0)
            return u

        base = call(u_start)
        if base.failed:
            rec["status"] = "start point failed to evaluate"
            return
        if not len(free):
            rec["status"] = "no continuous variables"
            return
        z = u_start[free].copy()
        scale = [1.0]

        def point(zz):
            """(f, g) at zz; a failed evaluation is replaced by large finite values."""
            ev = call(full(zz))
            if ev.failed:
                fw = worst["f"] if worst["f"] is not None else 0.0
                return fw + 10.0 * (abs(fw) + scale[0]), np.full(n_con, 10.0 * (1.0 + worst["g"]))
            return float(ev.f[0]), np.asarray(ev.g, dtype=float)

        def make_derivs(fd):
            memo: dict = {}

            def derivs(zz):
                key = np.clip(zz, 0.0, 1.0).tobytes()
                if key not in memo:
                    f0, g0 = point(zz)

                    def values_at(x):
                        e = call(x)
                        return None if e.failed else np.concatenate([e.f[:1], e.g])

                    J = _fd_columns(full(zz), np.concatenate([[f0], g0]), values_at, fd_step, fd,
                                    [int(j) for j in free])[:, free]
                    memo.clear()
                    memo[key] = np.nan_to_num(J, nan=0.0)
                return memo[key]
            return derivs

        res = None
        mvec = np.zeros(n_con)
        for i_phase, fd in enumerate(phases):
            derivs = make_derivs(fd)
            if i_phase == 0:
                J0 = derivs(z)
                s = max(abs(float(base.f[0])), float(np.max(np.abs(J0[0]))))
                scale[0] = s if np.isfinite(s) and s > 0 else 1.0
                stuck = [c.name for i, c in enumerate(problem.constraints)
                         if base.g[i] > 0 and not np.any(J0[1 + i])]
                if stuck:
                    rec["status"] = ("skipped: violated constraint(s) " + ", ".join(stuck)
                                     + " have zero gradient w.r.t. the continuous variables here")
                    return
                # no margin on constraints the continuous variables cannot influence
                mvec = margin * np.any(J0[1:] != 0.0, axis=1)
            s = scale[0]
            cons = []
            if n_con:
                cons = [{"type": "ineq", "fun": lambda zz: -point(zz)[1] - mvec,
                         "jac": lambda zz, d=derivs: -d(zz)[1:]}]
            res = minimize(lambda zz: point(zz)[0] / s, z, jac=lambda zz, d=derivs: d(zz)[0] / s,
                           bounds=[(0.0, 1.0)] * len(free), constraints=cons, method="SLSQP",
                           options={"ftol": ftol if i_phase == 0 else 1e-3 * ftol,
                                    "maxiter": int(maxiter)})
            rec["phases"].append({"fd": fd, "nit": int(res.nit), "status": int(res.status),
                                  "message": str(res.message)})
            rec["status"] = str(res.message)
            if res.status != 0:
                break                                    # no polish for a run that did not converge
            # polish from the best design of this start (the final SLSQP iterate may be
            # marginally worse or infeasible)
            z = rec["_best"].u[free].copy()
        # ---- feasibility restoration ---------------------------------------------------------
        if n_con and res is not None and not rec["_best"].feasible:
            zr = np.clip(res.x, 0.0, 1.0)
            for _ in range(3):
                f0, g0 = point(zr)
                viol = g0 > -mvec
                if not np.any(viol) or not np.all(np.isfinite(g0)) or np.max(g0) > 1e-2:
                    break
                Jg = derivs(zr)[1:][viol]
                dz = -np.linalg.lstsq(Jg, g0[viol] + 2.0 * margin, rcond=None)[0]
                zr = np.clip(zr + dz, 0.0, 1.0)
                if call(full(zr)).feasible:
                    rec["status"] += " (feasibility restored)"
                    break

    def attempt(rec: dict, u_from: np.ndarray) -> bool:
        """Run one start (or resume it); returns True if it ran out of its budget share."""
        n0 = run.used
        limited = False
        try:
            local(u_from, rec)
        except _StartLimit:
            limited = True
            rec["status"] = "interrupted: its share of the budget is used up"
        except _Stop as stop:
            rec["status"] = f"interrupted: {stop}"
            raise
        finally:
            b = rec["_best"]
            rec["n_calls"] += run.used - n0
            ok = b is not None and not b.failed
            rec["best_f"] = float(b.f[0]) if ok else None
            rec["best_cv"] = float(b.cv) if ok else None
            rec["feasible"] = bool(b.feasible) if b is not None else False
            rec["best_index"] = None if b is None else b.index
        return limited

    pending: list[dict] = []
    try:
        for k, u_start in enumerate(starts):
            if run.remaining <= 0:
                raise _Stop("budget exhausted")
            run.limit = run.used + max(1, run.remaining // (len(starts) - k))
            rec = {"start": k, "u0": [float(x) for x in u_start], "phases": [], "status": "",
                   "n_calls": 0, "resumed": 0, "_best": None}
            trace.append(rec)
            if attempt(rec, u_start):
                pending.append(rec)
        while pending:                                   # resume interrupted starts, best first
            if run.remaining <= 0:
                raise _Stop("budget exhausted")
            pending.sort(key=lambda r: rank_key(r["_best"]))
            rec = pending.pop(0)
            run.limit = run.budget
            rec["resumed"] += 1
            attempt(rec, rec["_best"].u.copy())
    except _Stop as stop:
        message = str(stop)
    for rec in trace:
        rec.pop("_best", None)
    return finish("gradient", problem, seed, opts, i0, c0, t0, message, trace, extra=run.evals)
