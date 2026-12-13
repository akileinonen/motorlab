"""IPOP-CMA-ES against Hansen's tutorial (arXiv:1604.00772) and benchmarks with known optima.

Measured with the defaults (10 seeds; evaluations until the stated error is first reached,
median / maximum): sphere(5) 1e-8: 708 / 817; rosenbrock(4) 1e-8: 1212 / 1425; ackley(4) 1e-6:
991 / 1073; branin 1e-8: 302 / 327; g06 1e-3 relative: 583 / 1109; rosenbrock_disk 1e-6:
407 / 775; mixed_integer_quadratic exact: 387 / 513; rastrigin(4) 1e-8 with IPOP restarts:
8510 / 17775 (10/10 seeds; 0/8 without restarts).  Rotated ellipsoid, n = 10, condition 1e6,
to f = 1e-9 from sigma0 = 0.3: 3870..4440 evaluations with active CMA and 5400..6340 without,
indistinguishable from the axis-parallel case (3840..4590 / 5420..6020).
"""
import math

import numpy as np
import pytest

from motorlab.opt import benchmarks as B
from motorlab.opt.optimizers import run
from motorlab.opt.optimizers.cmaes import cmaes, strategy_parameters
from motorlab.opt.problem import EvaluationError, Objective, Problem, rank_key
from motorlab.opt.space import Integer, Real, Space


def err(res):
    b = res.best
    return float(b.f[0] - res.problem.f_opt) if b.feasible else np.inf


def evals_to(res, tol):
    for k, e in enumerate(res.evaluations):
        if e.feasible and e.f[0] - res.problem.f_opt <= tol:
            return k + 1
    return None


def ellipsoid(n, rotated, cond=1e6, transform=None, seed=1):
    """f(x) = sum_i cond^(i/(n-1)) (Q (x - c))_i^2 on [-5, 5]^n, Q a random rotation or I."""
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(rng.standard_normal((n, n)))[0] if rotated else np.eye(n)
    c = np.linspace(-1.0, 1.5, n)
    scale = cond ** (np.arange(n) / (n - 1))

    def fn(d):
        f = float(np.sum(scale * (Q @ (np.array(list(d.values())) - c)) ** 2))
        return {"f": transform(f) if transform else f}
    p = Problem(Space([Real(f"x{i}", -5, 5) for i in range(n)]), [Objective("f")], fn=fn)
    p.f_opt = 0.0
    return p


# ---------------------------------------------------------------------------
# strategy parameters (tutorial, Table 1)
# ---------------------------------------------------------------------------
def test_default_population_sizes():
    assert [strategy_parameters(n)["lam"] for n in (2, 3, 5, 10, 20, 40, 100)] == \
        [6, 7, 8, 10, 12, 15, 17]                           # 4 + floor(3 ln n)
    assert [strategy_parameters(n)["mu"] for n in (2, 10, 100)] == [3, 5, 8]


def test_strategy_parameters_for_n_10_match_hand_computed_values():
    sp = strategy_parameters(10)
    # w'_i = ln 5.5 - ln i = 1.70475, 1.01160, 0.60614, 0.31845, 0.09531 (sum 3.73625)
    assert sp["weights"][:5] == pytest.approx([0.45627, 0.27075, 0.16223, 0.08523, 0.02551], abs=1e-5)
    assert sp["mueff"] == pytest.approx(3.1673, abs=1e-4)
    assert sp["cs"] == pytest.approx(5.1673 / 18.1673, abs=1e-5)            # 0.28443
    assert sp["ds"] == pytest.approx(1 + 5.1673 / 18.1673, abs=1e-5)        # sqrt term negative
    assert sp["cc"] == pytest.approx(4.31673 / 14.63346, abs=1e-5)          # 0.29499
    assert sp["c1"] == pytest.approx(2 / (11.3 ** 2 + 3.1673), abs=1e-7)    # 0.015284
    assert sp["cmu"] == pytest.approx(2 * (0.25 + 3.1673 + 1 / 3.1673 - 2) / (144 + 3.1673), abs=1e-6)
    assert sp["chi_n"] == pytest.approx(math.sqrt(10) * (1 - 1 / 40 + 1 / 2100))
    assert sp["cm"] == 1.0


@pytest.mark.parametrize("n, lam", [(2, None), (5, None), (10, None), (10, 40), (30, None), (4, 64)])
def test_strategy_parameters_satisfy_the_tutorial_formulas(n, lam):
    sp = strategy_parameters(n, lam)
    lam, mu, w = sp["lam"], sp["mu"], sp["weights"]
    wp = np.array([math.log((lam + 1) / 2) - math.log(i) for i in range(1, lam + 1)])
    mueff = wp[:mu].sum() ** 2 / (wp[:mu] ** 2).sum()
    mueff_neg = wp[mu:].sum() ** 2 / (wp[mu:] ** 2).sum()
    assert sp["mueff"] == pytest.approx(mueff) and 1 <= mueff <= mu
    assert w[:mu].sum() == pytest.approx(1.0) and np.all(np.diff(w) < 0) and np.all(w[:mu] > 0)
    assert 1 / (w[:mu] ** 2).sum() == pytest.approx(mueff)
    c1, cmu, cs, cc = sp["c1"], sp["cmu"], sp["cs"], sp["cc"]
    assert c1 == pytest.approx(2 / ((n + 1.3) ** 2 + mueff))
    assert cmu == pytest.approx(min(1 - c1, 2 * (0.25 + mueff + 1 / mueff - 2)
                                    / ((n + 2) ** 2 + mueff)))
    assert cs == pytest.approx((mueff + 2) / (n + mueff + 5))
    assert sp["ds"] == pytest.approx(1 + 2 * max(0, math.sqrt((mueff - 1) / (n + 1)) - 1) + cs)
    assert cc == pytest.approx((4 + mueff / n) / (n + 4 + 2 * mueff / n))
    assert 0 < cs < 1 and 0 < cc <= 1 and c1 + cmu <= 1
    # negative weights: sum of |w-| is the smallest of the three bounds (eq. 50-53)
    neg = -w[w < 0].sum()
    bounds = (1 + c1 / cmu, 1 + 2 * mueff_neg / (mueff + 2), (1 - c1 - cmu) / (n * cmu))
    assert neg == pytest.approx(min(bounds))
    # the decay factor of C stays in (0, 1]: 1 - c1 - cmu * sum(w) with sum(w) = 1 - neg
    assert 0 <= 1 - c1 - cmu * w.sum() <= 1 + 1e-12
    off = strategy_parameters(n, lam, active=False)["weights"]
    assert np.all(off[mu:] == 0) and off[:mu] == pytest.approx(w[:mu])
    with pytest.raises(ValueError):
        strategy_parameters(n, 3)


# ---------------------------------------------------------------------------
# invariance and ill-conditioning
# ---------------------------------------------------------------------------
def test_rotated_ellipsoid_condition_1e6_in_10d():
    """Learns a 1e6-conditioned rotated quadratic: f < 1e-9 within 6000 evaluations (4 seeds)."""
    counts = {}
    for rotated in (False, True):
        runs = [cmaes(ellipsoid(10, rotated), 6000, seed=s, ftarget=1e-9, restarts=0)
                for s in range(4)]
        assert all(r.message == "target reached" and r.best.f[0] <= 1e-9 for r in runs)
        counts[rotated] = [r.n_calls for r in runs]
        # the learned covariance has axis ratio ~ sqrt(cond) = 1000
        assert all(300 < r.trace[-1]["axis_ratio"] < 3000 for r in runs)
    # rotation invariance: same cost with and without rotation (measured ratio 0.96..1.02)
    ratio = np.median(counts[True]) / np.median(counts[False])
    assert 0.8 < ratio < 1.25, counts
    assert max(counts[True]) < 5200 and max(counts[False]) < 5200, counts


def test_active_covariance_update_is_faster_on_the_ellipsoid():
    on = np.median([cmaes(ellipsoid(10, True), 8000, seed=s, ftarget=1e-9, restarts=0).n_calls
                    for s in range(3)])
    off = np.median([cmaes(ellipsoid(10, True), 8000, seed=s, ftarget=1e-9, restarts=0,
                           active=False).n_calls for s in range(3)])
    assert on < 0.85 * off < 0.85 * 7000                   # measured ~4200 vs ~5800


def test_invariant_under_monotone_transformation_of_the_objective():
    """Only ranks are used: f and log(1+f)^3 give the identical sequence of designs."""
    kw = dict(seed=0, x0=np.full(6, 0.5), sigma0=0.05, restarts=0)
    a = cmaes(ellipsoid(6, True, cond=100), 400, **kw)
    b = cmaes(ellipsoid(6, True, cond=100, transform=lambda f: math.log1p(f) ** 3), 400, **kw)
    ua, ub = (np.array([e.u for e in r.evaluations]) for r in (a, b))
    assert ua.shape == (400, 6) and np.array_equal(ua, ub)


def test_step_size_adapts_in_both_directions():
    far = cmaes(B.sphere(5), 400, seed=0, x0=np.full(5, 0.05), sigma0=1e-3, restarts=0)
    sig = [t["sigma"] for t in far.trace]
    assert max(sig) > 20 * 1e-3                            # too small a step is increased
    near = cmaes(B.sphere(5), 1500, seed=0, sigma0=0.3, restarts=0)
    assert near.trace[-1]["sigma"] < 1e-6 and err(near) < 1e-12


# ---------------------------------------------------------------------------
# benchmarks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("factory, tol, max_evals", [
    (lambda: B.sphere(5), 1e-8, 1200),
    (lambda: B.rosenbrock(4), 1e-8, 2500),
    (lambda: B.ackley(4), 1e-6, 3000),
    (B.branin, 1e-8, 600),
])
def test_solves_box_constrained_benchmarks_within_evaluation_limit(factory, tol, max_evals):
    for seed in range(4):
        p = factory()
        res = cmaes(p, max_evals, seed=seed, ftarget=p.f_opt + tol)
        assert res.message == "target reached" and err(res) <= tol, (seed, err(res))


def test_runs_terminate_by_tolerance_at_machine_precision():
    res = cmaes(B.sphere(5), 3000, seed=0, restarts=0)
    assert res.message.startswith("run 0 terminated (tolfun)") and res.n_calls < 2000
    assert err(res) < 1e-13
    res = cmaes(B.rosenbrock(4), 6000, seed=0)
    assert err(res) < 1e-13 and res.options["runs"][0]["stop"] in ("tolfun", "tolx")


def test_rastrigin_needs_and_gets_ipop_restarts():
    """Rastrigin(4): the default lambda = 8 gets trapped; doubling the population solves it."""
    single = [err(cmaes(B.rastrigin(4), 30000, seed=s, restarts=0)) < 1e-8 for s in range(6)]
    ipop = [cmaes(B.rastrigin(4), 30000, seed=s, ftarget=1e-8) for s in range(6)]
    solved = [err(r) <= 1e-8 for r in ipop]
    assert sum(solved) >= 5, [err(r) for r in ipop]        # measured: 6/6 (10/10 for seeds 0-9)
    assert sum(single) <= 2                                # measured: 0/6
    for r in ipop:
        sizes = [x["popsize"] for x in r.options["runs"]]
        assert sizes == [8 * 2 ** k for k in range(len(sizes))] and len(sizes) >= 2
        assert sum(x["n_calls"] for x in r.options["runs"]) == r.n_calls


def test_g06_constrained_optimum_with_both_constraints_active():
    for seed in range(4):
        p = B.g06()
        res = cmaes(p, 6000, seed=seed)
        b = res.best
        assert b.feasible and np.all(b.g <= p.feasibility_tol)
        assert abs(b.f[0] - p.f_opt) < 1e-6 * abs(p.f_opt)          # measured: < 1e-9 relative
        assert np.all(np.abs(b.g) < 1e-7)
        assert evals_to(res, 1e-3 * abs(p.f_opt)) < 2000            # measured: <= 1109


def test_rosenbrock_disk_optimum_on_constraint_boundary():
    for seed in range(4):
        res = cmaes(B.rosenbrock_disk(), 3000, seed=seed)
        assert res.best.feasible and err(res) < 1e-10
        assert evals_to(res, 1e-6) < 1500


def test_mixed_integer_quadratic_exact_optimum():
    for seed in range(5):
        p = B.mixed_integer_quadratic()
        res = cmaes(p, 2000, seed=seed)
        b = res.best
        assert b.feasible and b.f[0] == pytest.approx(2.5, abs=1e-9)
        assert (b.design["n1"], b.design["n2"]) == (6, -4)
        assert res.n_calls == res.n_evals                  # duplicates were not paid for
        assert evals_to(res, 1e-9) < 1000                  # measured: <= 513


def test_pure_integer_space_terminates_without_using_the_budget():
    q = Problem(Space([Integer("a", 0, 6), Integer("b", 0, 6)]), [Objective("f")],
                fn=lambda d: {"f": (d["a"] - 5) ** 2 + (d["b"] - 1) ** 2 + 0.5 * d["a"] * d["b"]})
    res = cmaes(q, 5000, seed=0)
    assert res.best.design == {"a": 5, "b": 0} and res.n_calls <= 49 and res.n_calls == res.n_evals


def _failing(boundary):
    """See tests/opt/test_de.py: quadratic bowl with a region where the model raises."""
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


@pytest.mark.parametrize("boundary", [False, True])
def test_converges_despite_failure_region(boundary):
    for seed in range(4):
        res = cmaes(_failing(boundary), 2500, seed=seed)
        assert sum(e.failed for e in res.evaluations) > 5 and not res.best.failed
        assert 0 <= err(res) < 1e-10                         # measured: < 1e-14
    if boundary:
        assert res.best.design["x"] + res.best.design["y"] == pytest.approx(1.2, abs=1e-6)


def test_all_evaluations_failing_terminates_cleanly():
    def fn(d):
        raise EvaluationError("never works")
    p = Problem(Space([Real("x", 0, 1), Real("y", 0, 1)]), [Objective("f")], fn=fn)
    res = cmaes(p, 300, seed=0)
    assert res.n_calls <= 300 and res.best.failed


@pytest.mark.parametrize("bounds, max_evals", [("penalty", 2000), ("resample", 3000)])
def test_optimum_on_the_box_boundary(bounds, max_evals):
    c = np.array([-0.3, 0.4, 1.2, 0.5])                    # two coordinates outside [0, 1]
    for seed in range(3):
        p = Problem(Space([Real(f"x{i}", 0, 1) for i in range(4)]), [Objective("f")],
                    fn=lambda d: {"f": float(np.sum((np.array(list(d.values())) - c) ** 2))})
        res = cmaes(p, max_evals, seed=seed, bounds=bounds, ftarget=0.13 + 1e-10)
        assert res.message == "target reached"             # measured: ~1200 / ~1950 evaluations
        assert np.allclose(res.best.u, [0.0, 0.4, 1.0, 0.5], atol=1e-4)
        assert all(np.all((e.u >= 0) & (e.u <= 1)) for e in res.evaluations)
    with pytest.raises(ValueError):
        cmaes(p, 100, bounds="wrap")


def test_local_refinement_from_x0_with_small_sigma():
    p = B.rosenbrock(4)
    x0 = {k: 1.05 for k in p.space.names}
    res = cmaes(p, 1500, seed=0, x0=x0, sigma0=0.02, restarts=0, ftarget=1e-10)
    assert res.message == "target reached"                 # measured: 912 evaluations
    # the first population is centred on x0 with standard deviation sigma0
    first = np.array([e.u for e in res.evaluations[:8]])
    assert np.all(np.abs(first - p.space.encode(x0)) < 5 * 0.02)
    with pytest.raises(ValueError):
        cmaes(p, 100, x0=[0.5, 0.5])
    with pytest.raises(ValueError):
        cmaes(p, 100, sigma0=0.0)


# ---------------------------------------------------------------------------
# contract shared by all optimizers
# ---------------------------------------------------------------------------
def test_deterministic_for_equal_seeds_and_different_otherwise():
    a, b, c = (cmaes(B.g06(), 800, seed=s) for s in (3, 3, 4))
    assert [e.u.tolist() for e in a.evaluations] == [e.u.tolist() for e in b.evaluations]
    assert a.best.f[0] == b.best.f[0]
    assert [e.u.tolist() for e in a.evaluations] != [e.u.tolist() for e in c.evaluations]


@pytest.mark.parametrize("budget", [1, 3, 7, 50, 333])
def test_never_exceeds_budget(budget):
    for p in (B.rosenbrock(4), B.mixed_integer_quadratic(), B.g06()):
        res = cmaes(p, budget, seed=0)
        assert res.n_calls <= budget and p.n_calls <= budget
        assert 1 <= res.n_evals <= budget and res.best is not None


@pytest.mark.parametrize("name", ["rosenbrock", "rastrigin", "g06", "mixed_integer_quadratic",
                                  "hartmann6"])
def test_beats_random_search_at_equal_budget(name):
    wins = 0
    for seed in range(5):
        a = run(B.get(name), "cmaes", 1000, seed=seed)
        r = run(B.get(name), "random", 1000, seed=seed)
        wins += rank_key(a.best) < rank_key(r.best)
        assert a.algorithm == "cmaes" and a.n_calls <= 1000
    assert wins == 5


def test_unknown_option_raises():
    with pytest.raises(TypeError, match="unknown options"):
        cmaes(B.sphere(2), 100, sigma=0.2)
    with pytest.raises(ValueError):
        cmaes(B.sphere(2), 100, popsize=2)


def test_callback_stops_the_run():
    res = cmaes(B.sphere(3), 1000, seed=0, callback=lambda evals: len(evals) >= 23)
    assert res.message == "stopped by callback" and res.n_evals == 23
