"""Multi-start SLSQP with finite-difference derivatives, sensitivity analysis and KKT check.

Measured: rosenbrock(4) from the classical start (-1.2, 1, -1.2, 1): f = 1.0e-13 after 297
model calls (forward differences 208 calls -> 3.4e-6, central polish -> 1.0e-13; central only:
393 calls); sphere(5): f < 1e-30 in 41..61 calls per start; g06 from 4 random starts: every
start reaches the vertex in 24..41 calls, relative error 3e-8 (the 1e-9 feasibility margin);
rosenbrock_disk: 1e-12..1e-7 within 600 calls.
"""
import math

import numpy as np
import pytest

from motorlab.opt import benchmarks as B
from motorlab.opt.optimizers import run
from motorlab.opt.optimizers.gradient import (finite_difference_gradient, gradient, kkt_check,
                                              sensitivity)
from motorlab.opt.problem import Constraint, EvaluationError, Objective, Problem, rank_key
from motorlab.opt.space import Choice, Integer, Real, Space


def rosen_grad_x(x):
    """Analytic gradient of the Rosenbrock function."""
    x = np.asarray(x, dtype=float)
    g = np.zeros_like(x)
    g[:-1] += -400 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2 * (1 - x[:-1])
    g[1:] += 200 * (x[1:] - x[:-1] ** 2)
    return g


def rosen_grad_u(p, u):
    """Gradient in unit-cube coordinates: x = -2 + 4 u, so d/du = 4 d/dx."""
    x = np.array(list(p.space.decode(u).values()))
    return 4.0 * rosen_grad_x(x)


CLASSIC = {"x1": -1.2, "x2": 1.0, "x3": -1.2, "x4": 1.0}


# ---------------------------------------------------------------------------
# finite differences
# ---------------------------------------------------------------------------
def test_fd_gradient_matches_analytic_gradient():
    p = B.rosenbrock(4)
    u = np.array([0.31, 0.72, 0.44, 0.58])
    exact = rosen_grad_u(p, u)
    df, dg, base = finite_difference_gradient(p, u, step=1e-6, method="central")
    assert df.shape == (1, 4) and dg.shape == (0, 4) and base.f[0] == p.evaluate_u(u).f[0]
    assert df[0] == pytest.approx(exact, rel=1e-8, abs=1e-6)
    fwd = finite_difference_gradient(p, u, step=1e-6, method="forward")[0][0]
    assert fwd == pytest.approx(exact, rel=1e-4, abs=1e-2)
    assert np.abs(fwd - exact).max() > 100 * np.abs(df[0] - exact).max()


def test_fd_error_scaling_forward_is_first_order_central_is_second_order():
    p = B.rosenbrock(4)
    u = np.array([0.31, 0.72, 0.44, 0.58])
    exact = rosen_grad_u(p, u)

    def error(method, h):
        return np.abs(finite_difference_gradient(p, u, step=h, method=method)[0][0] - exact).max()

    fwd = [error("forward", h) for h in (1e-2, 1e-3, 1e-4)]
    cen = [error("central", h) for h in (1e-2, 1e-3)]
    # forward: error ~ h f''/2 -> factor 10 per decade (measured 10.3, 10.0)
    assert fwd[0] / fwd[1] == pytest.approx(10, rel=0.1) and fwd[1] / fwd[2] == pytest.approx(10, rel=0.02)
    # central: error ~ h^2 f'''/6 -> factor 100 per decade (exact for a quartic)
    assert cen[0] / cen[1] == pytest.approx(100, rel=1e-3)
    assert cen[1] < 1e-2 * fwd[1]


def test_fd_step_trade_off_with_a_noisy_model():
    """Truncation error grows with h, noise error with 1/h: the error is U-shaped in h."""
    eps = 1e-7

    def fn(d):
        x = d["x"]
        return {"f": math.exp(2 * x) + eps * math.sin(1e7 * x)}       # smooth + "solver noise"
    p = Problem(Space([Real("x", 0, 1)]), [Objective("f")], fn=fn)
    u, exact = np.array([0.4]), 2 * math.exp(0.8)

    def error(method, h):
        return abs(finite_difference_gradient(p, u, step=h, method=method)[0][0, 0] - exact)

    # forward: optimum near 2 sqrt(eps/|f''|) ~ 4e-4; central: near (3 eps/|f'''|)^(1/3) ~ 3e-3
    e_small, e_opt, e_large = error("forward", 1e-7), error("forward", 3e-4), error("forward", 1e-1)
    assert e_opt < 0.05 * e_small and e_opt < 0.01 * e_large and e_opt < 3e-3
    c_small, c_opt, c_large = error("central", 1e-7), error("central", 3e-3), error("central", 0.2)
    assert c_opt < 0.01 * c_small and c_opt < 0.01 * c_large and c_opt < 2e-4
    assert c_opt < e_opt                                   # central tolerates noise better


def test_fd_stays_inside_the_box_and_keeps_its_order_at_the_bounds():
    p = B.rosenbrock(4)
    for u in (np.array([0.0, 1.0, 0.3, 1.0]), np.array([1.0, 0.0, 0.0, 0.5])):
        exact = rosen_grad_u(p, u)
        n0 = p.n_evals
        df = finite_difference_gradient(p, u, step=1e-4, method="central")[0][0]
        pts = np.array([e.u for e in p.history[n0:]])
        assert pts.min() >= 0.0 and pts.max() <= 1.0
        assert len({tuple(x) for x in pts.tolist()}) == len(pts) == 9     # no clipped duplicates
        e4 = np.abs(df - exact).max()
        e3 = np.abs(finite_difference_gradient(p, u, step=1e-3, method="central")[0][0] - exact).max()
        # one-sided 3-point stencil next to a bound: still O(h^2) (error h^2 f'''/3)
        assert e4 < 2e-3 and e3 / e4 == pytest.approx(100, rel=0.02)
        fw = finite_difference_gradient(p, u, step=1e-4, method="forward")[0][0]
        ef = np.abs(fw - exact).max()                      # backward step at the upper bound
        assert 100 * e4 < ef < 10.0                        # O(h): h f''/2 with f'' up to 8.5e4


def test_fd_constraint_jacobian_discrete_columns_and_failures():
    p = B.g06()
    u = p.space.encode({"x1": 20.0, "x2": 30.0})
    df, dg, base = finite_difference_gradient(p, u)
    # g1 = (100 - c1)/100, g2 = (c2 - 82.81)/82.81; du -> dx factors 87 and 100
    assert df[0] == pytest.approx([3 * 100 * 87, 3 * 100 * 100], rel=1e-7)
    assert dg[0] == pytest.approx([-2 * 15 * 87 / 100, -2 * 25 * 100 / 100], rel=1e-7)
    assert dg[1] == pytest.approx([2 * 14 * 87 / 82.81, 2 * 25 * 100 / 82.81], rel=1e-7)
    assert finite_difference_gradient(p, {"x1": 20.0, "x2": 30.0})[0] == pytest.approx(df)
    # discrete axes have no derivative
    m = B.mixed_integer_quadratic()
    df, dg, _ = finite_difference_gradient(m, {"n1": 3, "n2": 0, "x": 0.1})
    assert np.isnan(df[0, :2]).all() and df[0, 2] == pytest.approx(2 * (0.1 - 0.3) * 2, rel=1e-6)
    assert np.isnan(dg[0, :2]).all() and dg[0, 2] == 0.0

    def fn(d):
        if d["x"] > 0.5:
            raise EvaluationError("no")
        return {"f": d["x"] ** 2 + d["y"]}
    q = Problem(Space([Real("x", 0, 1), Real("y", 0, 1)]), [Objective("f")], fn=fn)
    # one neighbour fails: falls back to the side that works
    df = finite_difference_gradient(q, [0.5, 0.3], step=1e-5, method="central")[0][0]
    assert df == pytest.approx([1.0, 1.0], abs=2e-5)
    df = finite_difference_gradient(q, [0.5, 0.3], step=1e-5, method="forward")[0][0]
    assert df == pytest.approx([1.0, 1.0], abs=2e-5)
    df, _, base = finite_difference_gradient(q, [0.8, 0.3])
    assert base.failed and np.isnan(df).all()
    with pytest.raises(ValueError):
        finite_difference_gradient(q, [0.2, 0.3], method="complex")


# ---------------------------------------------------------------------------
# local convergence
# ---------------------------------------------------------------------------
def test_rosenbrock_from_classical_start_in_few_hundred_evaluations():
    p = B.rosenbrock(4)
    res = gradient(p, 400, x0=CLASSIC)
    assert res.best.f[0] < 1e-8 and res.n_calls <= 320     # measured: 1.0e-13 in 297 calls
    assert np.allclose(list(res.best.design.values()), 1.0, atol=1e-5)
    assert res.evaluations[0].design == pytest.approx(CLASSIC)
    assert [ph["fd"] for ph in res.trace[0]["phases"]] == ["forward", "central"]
    assert all(ph["status"] == 0 for ph in res.trace[0]["phases"])
    # two orders of magnitude fewer evaluations than the population methods need (see test_de)
    fwd = gradient(B.rosenbrock(4), 400, x0=CLASSIC, fd_method="forward")
    assert fwd.n_calls < res.n_calls and 1e-9 < fwd.best.f[0] < 1e-4      # O(h) bias: 3.4e-6
    cen = gradient(B.rosenbrock(4), 600, x0=CLASSIC, fd_method="central")
    assert cen.best.f[0] < 1e-8 and res.n_calls < cen.n_calls


def test_superlinear_convergence_near_the_optimum():
    """SLSQP iterates: slow progress along the valley, then > 3 digits in the last 5 iterations."""
    p = B.rosenbrock(4)
    h = 1e-5
    res = gradient(p, 600, x0=CLASSIC, fd_method="central", fd_step=h)
    ev = res.evaluations
    # an iterate is an evaluation followed by its 8 central-difference stencil points
    iterates = [e for i, e in enumerate(ev) if len(ev[i + 1:i + 9]) == 8
                and all(abs(np.abs(n.u - e.u).sum() - h) < 1e-9 for n in ev[i + 1:i + 9])]
    dist = np.array([np.linalg.norm(np.array(list(e.design.values())) - 1.0) for e in iterates])
    assert len(dist) >= 30 and dist[-1] < 1e-5
    early = dist[5:25]
    assert np.median(early[1:] / early[:-1]) > 0.8         # linear-ish crawl through the valley
    assert dist[-1] / dist[-6] < 1e-3                      # measured 1e-4; rate 0.8 would give 0.33


def test_convex_quadratic_is_solved_in_a_handful_of_iterations():
    for seed in range(3):
        p = B.sphere(5)
        res = gradient(p, 300, seed=seed, n_starts=1)
        assert res.best.f[0] < 1e-25 and res.n_calls <= 70          # measured: 41..61 calls
        assert res.message == "all starts finished"


def test_g06_converges_to_the_vertex_with_both_constraints_active_and_kkt_holds():
    for seed in range(3):
        p = B.g06()
        res = gradient(p, 400, seed=seed)
        b = res.best
        assert b.feasible and np.all(b.g <= 1e-9) and np.all(b.g > -1e-8)        # active, strictly feasible
        assert abs(b.f[0] - p.f_opt) < 1e-6 * abs(p.f_opt)                    # measured: 3e-8
        assert np.allclose([b.design["x1"], b.design["x2"]], p.x_opt[0], atol=1e-5)
        assert res.n_calls < 250 and all(t["feasible"] for t in res.trace)   # every start gets there
    # KKT with analytic gradients (physical units): grad f + l1 grad g1 + l2 grad g2 = 0, l >= 0
    x1, x2 = b.design["x1"], b.design["x2"]
    gf = np.array([3 * (x1 - 10) ** 2, 3 * (x2 - 20) ** 2])
    g1 = -np.array([2 * (x1 - 5), 2 * (x2 - 5)]) / 100.0
    g2 = np.array([2 * (x1 - 6), 2 * (x2 - 5)]) / 82.81
    lam = np.linalg.solve(np.column_stack([g1, g2]), -gf)
    assert np.all(lam > 0)
    k = kkt_check(p, b.design)
    assert k["feasible"] and k["active"] == ["c1", "c2"] and k["residual"] < 1e-8
    assert [k["multipliers"]["c1"], k["multipliers"]["c2"]] == pytest.approx(lam, rel=1e-5)
    # the multiplier is the shadow price: relaxing the c2 limit by d lowers f* by lambda d / scale
    d = 1e-3
    q = B.g06()
    q.constraints[1] = Constraint("c2", "<=", 82.81 + d, scale=82.81)
    relaxed = gradient(q, 400, seed=0)
    assert (b.f[0] - relaxed.best.f[0]) / d == pytest.approx(lam[1] / 82.81, rel=1e-3)


def test_rosenbrock_disk_converges_to_the_constrained_optimum():
    hits = 0
    for seed in range(3):
        p = B.rosenbrock_disk()
        res = gradient(p, 600, seed=seed)
        b = res.best
        assert b.feasible and b.f[0] < 1e-9                # measured: 1e-12 .. 1e-17
        assert np.allclose([b.design["x1"], b.design["x2"]], [1.0, 1.0], atol=1e-4)
        hits += abs(b.g[0]) < 1e-6
        k = kkt_check(p, b.design)
        assert k["residual_abs"] < 1e-2                    # gradient itself vanishes at (1, 1)
    assert hits >= 2                                       # constraint active at the solution


def test_kkt_check_reports_active_bounds_and_rejects_non_optimal_points():
    c = np.array([-0.3, 0.4, 1.2])
    p = Problem(Space([Real(f"x{i}", 0, 1) for i in range(3)]), [Objective("f")],
                fn=lambda d: {"f": float(np.sum((np.array(list(d.values())) - c) ** 2))})
    res = gradient(p, 200, seed=0, n_starts=1)
    assert res.best.u == pytest.approx([0.0, 0.4, 1.0], abs=1e-7)
    k = kkt_check(p, res.best.u)
    assert k["active_bounds"] == {"x0": "lower", "x2": "upper"} and k["residual"] < 1e-6
    assert k["bound_multipliers"] == pytest.approx({"x0": 0.6, "x2": 0.4}, rel=1e-5)
    assert k["multipliers"] == {} and k["grad_norm"] == pytest.approx(math.hypot(0.6, 0.4), rel=1e-5)
    bad = kkt_check(p, [0.0, 0.9, 1.0])                    # x1 is not optimal
    assert bad["residual"] > 0.5
    interior = kkt_check(B.g06(), {"x1": 14.5, "x2": 2.0})
    assert interior["active"] == [] and interior["residual"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# budget, failures, discrete variables, multi-start
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("budget", [1, 2, 7, 30, 111])
def test_budget_cut_off_returns_best_so_far(budget):
    for factory, kw in ((B.rosenbrock, {"x0": CLASSIC}), (B.g06, {}), (B.mixed_integer_quadratic, {})):
        p = factory()
        res = gradient(p, budget, seed=0, **kw)
        assert res.n_calls <= budget and p.n_calls <= budget and 1 <= res.n_evals <= budget
        assert res.best is min(p.history, key=rank_key)
    p = B.rosenbrock(4)
    res = gradient(p, budget, x0=CLASSIC)
    assert res.message == "budget exhausted" and res.n_calls == budget
    assert res.best.f[0] <= p.evaluate(CLASSIC).f[0]
    if budget >= 30:
        assert res.best.f[0] < 0.5 * p.evaluate(CLASSIC).f[0]           # real progress before the cut


def test_interrupted_starts_are_resumed_with_the_left_over_budget():
    """Start 0 needs ~300 calls but gets a share of 250; start 1 is skipped after a few calls
    (its integer violates a constraint no continuous variable can repair), so start 0 resumes."""
    def fn(d):
        x = np.array([d[f"x{i}"] for i in range(1, 5)])
        return {"f": float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)), "k": d["k"]}
    space = Space([Real(f"x{i}", -2, 2) for i in range(1, 5)] + [Integer("k", 0, 9)])
    p = Problem(space, [Objective("f")], [Constraint("k", "<=", 0.5, scale=1.0)], fn=fn)
    res = gradient(p, 500, seed=0, x0={**CLASSIC, "k": 0}, n_starts=2)
    t0, t1 = res.trace
    assert t1["status"].startswith("skipped") and t1["n_calls"] <= 6
    assert t0["resumed"] == 1 and t0["n_calls"] > 250
    assert t0["n_calls"] + t1["n_calls"] == res.n_calls <= 500
    assert res.best.feasible and res.best.f[0] < 1e-8 and res.best.design["k"] == 0


def test_discrete_variables_are_held_fixed_at_each_start():
    p = B.mixed_integer_quadratic()
    res = gradient(p, 200, x0={"n1": 6, "n2": -4, "x": -0.9})
    assert {(e.design["n1"], e.design["n2"]) for e in res.evaluations} == {(6, -4)}
    assert res.best.f[0] == pytest.approx(2.5, abs=1e-12) and res.n_calls <= 15
    # wrong integers stay wrong: only x is optimised (f = 1 + 1 + 0.5 = 2.5 is not reachable)
    res = gradient(B.mixed_integer_quadratic(), 200, x0={"n1": 5, "n2": -5, "x": 0.9})
    assert res.best.design["x"] == pytest.approx(0.3, abs=1e-6)
    assert res.best.f[0] == pytest.approx(4 + 4 + 2, abs=1e-10)
    # a start whose violated constraint depends only on the fixed integers is skipped at once
    res = gradient(B.mixed_integer_quadratic(), 200, x0={"n1": 7, "n2": -3, "x": 0.0})
    assert res.trace[0]["status"].startswith("skipped: violated constraint(s) s")
    assert res.n_calls <= 3 and not res.best.feasible
    # multi-start samples different integer combinations
    res = gradient(B.mixed_integer_quadratic(), 200, seed=0, n_starts=6)
    assert len({(e.design["n1"], e.design["n2"]) for e in res.evaluations}) == 6
    # no continuous variable at all
    q = Problem(Space([Integer("a", 0, 6)]), [Objective("f")], fn=lambda d: {"f": (d["a"] - 2) ** 2})
    res = gradient(q, 50, seed=0)
    assert res.n_calls <= 4 and res.trace[0]["status"] == "no continuous variables"


def _failing(boundary):
    def fn(d):
        x, y = d["x"], d["y"]
        if boundary:
            if x + y > 1.2:
                raise EvaluationError("geometry does not close")
        elif (x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.04 or x + y > 1.6:
            raise EvaluationError("geometry does not close")
        return {"f": (x - 0.75) ** 2 + (y - 0.6) ** 2}
    p = Problem(Space([Real("x", 0, 1), Real("y", 0, 1)]), [Objective("f")], fn=fn)
    p.f_opt = 0.01125 if boundary else 0.0
    return p


def test_failure_region_is_survived():
    statuses = []
    for seed in range(5):
        p = _failing(False)
        res = gradient(p, 300, seed=seed)
        assert not res.best.failed and res.best.f[0] < 1e-12
        statuses += [t["status"] for t in res.trace]
        assert all(np.isfinite(e.f[0]) or e.failed for e in res.evaluations)
    assert "start point failed to evaluate" in statuses    # such starts are skipped
    # start next to the failing disk: the line search runs into it and backs off
    p = _failing(False)
    res = gradient(p, 300, x0={"x": 0.25, "y": 0.42}, n_starts=1)
    assert sum(e.failed for e in res.evaluations) >= 1 and res.best.f[0] < 1e-12
    # optimum on the edge of the failure region (a discontinuity): not a smooth problem, but the
    # result must be valid and at least improve on the start
    p = _failing(True)
    res = gradient(p, 300, x0={"x": 0.2, "y": 0.2}, n_starts=1)
    assert not res.best.failed and res.best.f[0] < 0.1 * p.evaluate({"x": 0.2, "y": 0.2}).f[0]


def test_multi_start_finds_the_global_minimum_of_hartmann6():
    p = B.hartmann6()
    res = gradient(p, 1500, seed=0, n_starts=6)
    assert res.best.f[0] - p.f_opt < 1e-8
    finals = sorted(t["best_f"] for t in res.trace)
    assert finals[0] < -3.32 and finals[-1] > -3.21        # some starts end in the local minimum
    assert len(res.trace) == 6


# ---------------------------------------------------------------------------
# sensitivity
# ---------------------------------------------------------------------------
WIRES = (0.2, 0.25, 0.315, 0.4, 0.5)


def _motorish():
    """Analytic stand-in with every variable type: linear, log, integer, numeric catalogue."""
    def fn(d):
        x, y, n, w = d["x"], d["y"], d["n"], d["w"]
        return {"torque": 3 * x ** 2 * n + 5 * math.log(y), "loss": x * y + 7 * w ** 2,
                "fill": n * w ** 2 / 4.0}
    space = Space([Real("x", 1.0, 3.0, unit="mm"), Real("y", 0.1, 100.0, log=True),
                   Integer("n", 2, 40, step=2), Choice("w", WIRES, unit="mm")])
    return Problem(space, [Objective("torque", "max")],
                   [Constraint("loss", "<=", 50.0), Constraint("fill", "<=", 0.6)], fn=fn)


def test_sensitivity_matches_analytic_derivatives_in_physical_units():
    p = _motorish()
    d = {"x": 2.2, "y": 4.0, "n": 10, "w": 0.315}
    s = sensitivity(p, d)
    assert s["design"] == pytest.approx(d) and s["feasible"] and s["n_calls"] == 1 + 2 * 2 + 2 * 2
    assert s["values"] == pytest.approx({"torque": 3 * 2.2 ** 2 * 10 + 5 * math.log(4.0),
                                         "loss": 8.8 + 7 * 0.315 ** 2, "fill": 10 * 0.315 ** 2 / 4})
    dt, dl, dfill = (s["derivatives"][k] for k in ("torque", "loss", "fill"))
    # raw metric, not the sign-flipped minimisation form of the "max" objective
    assert dt["x"] == pytest.approx(6 * 2.2 * 10, rel=1e-7)
    assert dt["y"] == pytest.approx(5 / 4.0, rel=1e-6)                   # log-scaled variable
    assert dt["n"] == pytest.approx(3 * 2.2 ** 2, rel=1e-12)             # per turn, levels 8 and 12
    assert dt["w"] == pytest.approx(0.0, abs=1e-12)
    assert dl["x"] == pytest.approx(4.0, rel=1e-7) and dl["y"] == pytest.approx(2.2, rel=1e-6)
    assert dl["n"] == 0.0
    # catalogue: difference quotient between the neighbouring gauges 0.25 and 0.4
    assert dl["w"] == pytest.approx(7 * (0.4 ** 2 - 0.25 ** 2) / 0.15, rel=1e-12)
    assert dfill["n"] == pytest.approx(0.315 ** 2 / 4) and dfill["x"] == pytest.approx(0.0, abs=1e-9)
    # normalised: change over the whole range (linearised)
    assert s["normalized"]["torque"]["x"] == pytest.approx(6 * 2.2 * 10 * 2.0, rel=1e-7)
    assert s["normalized"]["torque"]["y"] == pytest.approx(5 * math.log(1000.0), rel=1e-6)
    assert s["normalized"]["torque"]["n"] == pytest.approx(3 * 2.2 ** 2 * 2 * 20, rel=1e-12)
    # elasticity (x/m) dm/dx
    assert s["elasticity"]["torque"]["x"] == pytest.approx(6 * 2.2 * 10 * 2.2 / s["values"]["torque"], rel=1e-7)
    assert s["elasticity"]["fill"]["n"] == pytest.approx(1.0)
    assert s["ranking"]["torque"][:2] == ["n", "x"] and s["ranking"]["fill"][:2] == ["n", "w"]
    assert s["objectives"] == ["torque"]
    assert [(c["name"], c["active"]) for c in s["constraints"]] == [("loss", False), ("fill", False)]
    assert s["constraints"][1]["g"] == pytest.approx((10 * 0.315 ** 2 / 4 - 0.6) / 0.6)
    # the same from a unit-cube vector
    s2 = sensitivity(p, p.space.encode(d))
    assert s2["derivatives"] == s["derivatives"]


def test_sensitivity_at_range_ends_and_step_dependence():
    p = _motorish()
    s = sensitivity(p, {"x": 3.0, "y": 0.1, "n": 40, "w": 0.2})
    assert s["derivatives"]["torque"]["x"] == pytest.approx(6 * 3.0 * 40, rel=1e-6)   # one-sided
    assert s["derivatives"]["torque"]["y"] == pytest.approx(5 / 0.1, rel=1e-5)
    assert s["derivatives"]["torque"]["n"] == pytest.approx(27.0)                     # 38 -> 40
    assert s["derivatives"]["loss"]["w"] == pytest.approx(7 * (0.25 ** 2 - 0.2 ** 2) / 0.05)
    assert s["n_calls"] == 1 + 2 * 2 + 1 + 1
    # central differences: error falls by 100 when the step falls by 10 (y is log-scaled, so
    # the metric is not polynomial in u and the truncation error is visible)
    d = {"x": 2.2, "y": 4.0, "n": 10, "w": 0.315}
    e1 = abs(sensitivity(p, d, rel_step=1e-2)["derivatives"]["loss"]["y"] - 2.2)
    e2 = abs(sensitivity(p, d, rel_step=1e-3)["derivatives"]["loss"]["y"] - 2.2)
    assert e1 / e2 == pytest.approx(100, rel=0.05)
    f1 = abs(sensitivity(p, d, rel_step=1e-3, method="forward")["derivatives"]["loss"]["y"] - 2.2)
    assert f1 > 20 * e2


def test_sensitivity_with_non_numeric_choice_shared_metric_and_failures():
    def fn(d):
        if d["x"] > 0.8:
            raise EvaluationError("no")
        k = {"N35": 1.0, "N42": 1.2, "N52": 1.45}[d["grade"]]
        return {"t": k * d["x"]}
    p = Problem(Space([Real("x", 0, 1), Choice("grade", ("N35", "N42", "N52"))]),
                [Objective("t", "max")],
                [Constraint("lo", ">=", 0.1, key="t"), Constraint("hi", "<=", 2.0, key="t")], fn=fn)
    s = sensitivity(p, {"x": 0.5, "grade": "N42"})
    assert list(s["values"]) == ["t"]                      # one metric used three times
    assert s["derivatives"]["t"]["x"] == pytest.approx(1.2)
    assert s["derivatives"]["t"]["grade"] == pytest.approx((1.45 - 1.0) * 0.5 / 2)    # per level
    assert s["elasticity"]["t"]["grade"] is None and s["elasticity"]["t"]["x"] == pytest.approx(1.0)
    assert [c["name"] for c in s["constraints"]] == ["lo", "hi"]
    edge = sensitivity(p, {"x": 0.8, "grade": "N35"}, rel_step=1e-3)      # x + h fails
    assert edge["derivatives"]["t"]["x"] == pytest.approx(1.0)
    failed = sensitivity(p, {"x": 0.9, "grade": "N35"})
    assert failed["failed"] and failed["derivatives"] == {} and "no" in failed["error"]


# ---------------------------------------------------------------------------
# contract shared by all optimizers
# ---------------------------------------------------------------------------
def test_deterministic_for_equal_seeds_and_different_otherwise():
    a, b, c = (gradient(B.g06(), 300, seed=s) for s in (3, 3, 4))
    assert [e.u.tolist() for e in a.evaluations] == [e.u.tolist() for e in b.evaluations]
    assert a.best.f[0] == b.best.f[0]
    assert [e.u.tolist() for e in a.evaluations] != [e.u.tolist() for e in c.evaluations]


@pytest.mark.parametrize("name", ["rosenbrock", "g06", "rosenbrock_disk", "hartmann6", "sphere"])
def test_beats_random_search_at_equal_budget(name):
    wins = 0
    for seed in range(5):
        a = run(B.get(name), "gradient", 400, seed=seed)
        r = run(B.get(name), "random", 400, seed=seed)
        wins += rank_key(a.best) < rank_key(r.best)
        assert a.algorithm == "gradient" and a.n_calls <= 400
    assert wins == 5


def test_refines_the_result_of_a_global_run():
    p = B.rosenbrock(4)
    coarse = run(p, "de", 1500, seed=0)
    fine = gradient(p, 300, x0=coarse.best.design)
    assert coarse.best.f[0] > 1e-4 and fine.best.f[0] < 1e-10
    assert fine.options["n_starts"] == 1 and fine.n_calls <= 300


def test_unknown_option_and_bad_arguments():
    with pytest.raises(TypeError, match="unknown options"):
        gradient(B.sphere(2), 100, step=1e-4)
    with pytest.raises(ValueError):
        gradient(B.sphere(2), 100, fd_method="complex")
    with pytest.raises(ValueError):
        gradient(B.sphere(2), 100, fd_step=0.0)
    with pytest.raises(ValueError):
        gradient(B.sphere(2), 100, n_starts=0)
    with pytest.raises(ValueError):
        gradient(B.sphere(2), 100, x0=[0.1, 0.2, 0.3])


def test_callback_stops_the_run():
    res = gradient(B.rosenbrock(4), 500, seed=0, callback=lambda evals: len(evals) >= 23)
    assert res.message == "stopped by callback" and res.n_evals == 23
