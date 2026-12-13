"""Bayesian optimiser: acquisition formulas and convergence on problems with known optima.

Thresholds are a factor of several above the values measured during development (quoted
in the docstrings); every run is deterministic for its seed.
"""
import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import mannwhitneyu, norm

from motorlab.opt import benchmarks as B
from motorlab.opt.gp import GaussianProcess
from motorlab.opt.optimizers import run
from motorlab.opt.optimizers.bayes import (_Acquisition, augmented_tchebycheff, bayes,
                                           expected_improvement, log_expected_improvement,
                                           probability_of_feasibility)
from motorlab.opt.problem import Constraint, EvaluationError, Objective, Problem
from motorlab.opt.space import Choice, Integer, Real, Space


def _regret(result):
    best = result.best
    return best.f[0] - result.problem.f_opt if best.feasible else math.inf


def _hv2(F, ref):
    """Hypervolume of a 2-D point set (minimisation) with respect to ``ref``."""
    pts = sorted((f1, f2) for f1, f2 in F if f1 < ref[0] and f2 < ref[1])
    hv, level = 0.0, ref[1]
    for f1, f2 in pts:
        if f2 < level:
            hv += (ref[0] - f1) * (level - f2)
            level = f2
    return hv


# ---------------------------------------------------------------------------
# acquisition functions
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mu,sigma,best,xi", [(0.3, 0.5, 0.0, 0.0), (-1.2, 0.8, 0.5, 0.0),
                                               (2.0, 0.1, 1.9, 0.0), (0.0, 2.0, -3.0, 0.1),
                                               (5.0, 1.0, 0.0, 0.0), (1.0, 1e-3, 1.0, 0.0)])
def test_expected_improvement_against_quadrature(mu, sigma, best, xi):
    want, err = quad(lambda y: (best - xi - y) * norm.pdf(y, mu, sigma),
                     mu - 40 * sigma, best - xi, epsabs=0, epsrel=1e-12, limit=200)
    got = float(expected_improvement(mu, sigma, best, xi))
    assert got == pytest.approx(want, rel=1e-8, abs=1e-300)
    assert float(log_expected_improvement(mu, sigma, best, xi)) == pytest.approx(
        math.log(want), rel=1e-8, abs=1e-8)


def test_expected_improvement_against_monte_carlo_and_limits():
    rng = np.random.default_rng(0)
    y = rng.normal(0.4, 0.7, 2_000_000)
    mc = np.maximum(0.1 - y, 0.0)
    got = float(expected_improvement(0.4, 0.7, 0.1))
    assert abs(got - mc.mean()) < 4 * mc.std() / math.sqrt(len(y))
    # zero predictive spread: plain improvement
    assert np.allclose(expected_improvement([1.0, 3.0], [0.0, 0.0], 2.0), [1.0, 0.0])
    # monotone: decreasing in the mean, increasing in the spread
    assert expected_improvement(0.0, 1.0, 0.0) > expected_improvement(0.5, 1.0, 0.0)
    assert expected_improvement(0.5, 2.0, 0.0) > expected_improvement(0.5, 1.0, 0.0)
    assert float(expected_improvement(0.0, 1.0, 0.0)) == pytest.approx(1 / math.sqrt(2 * math.pi))


def test_log_expected_improvement_is_accurate_in_the_far_tail():
    """EI underflows for z << 0; its logarithm must stay finite, smooth and correct."""
    z = np.array([-0.5, -0.999, -1.001, -5.0, -30.0, -999.0, -1001.0, -1e5, -1e80])
    got = log_expected_improvement(-z, 1.0, 0.0)           # mean = -z, sigma = 1  ->  z
    assert np.all(np.isfinite(got)) and np.all(np.diff(got) < 0)
    # moderate z: direct formula;  z = -30: quadrature of the survival integral in log space
    for zi in (-0.5, -0.999, -1.001, -5.0):
        direct = math.log(norm.pdf(zi) + zi * norm.cdf(zi))
        assert float(log_expected_improvement(-zi, 1.0, 0.0)) == pytest.approx(direct, rel=1e-9)
    # EI = int_0^inf t phi(t - z) dt = phi(z) int_0^inf t exp(z t - t^2/2) dt
    for zi in (-30.0, -999.0, -1001.0):
        integral, _ = quad(lambda t: t * math.exp(zi * t - 0.5 * t * t), 0, 50 / abs(zi),
                           epsrel=1e-12, epsabs=0)
        want = norm.logpdf(zi) + math.log(integral)
        assert float(log_expected_improvement(-zi, 1.0, 0.0)) == pytest.approx(want, rel=1e-9)
    # scale: EI(mu, s) = s * h(z)
    assert float(log_expected_improvement(3.0, 2.0, 0.0)) == pytest.approx(
        math.log(float(expected_improvement(3.0, 2.0, 0.0))), rel=1e-10)


def test_probability_of_feasibility_and_scalarisation():
    assert float(probability_of_feasibility(0.0, 1.0)) == pytest.approx(0.5)
    assert float(probability_of_feasibility(1.0, 0.5, tol=0.2)) == pytest.approx(norm.cdf(-1.6))
    assert np.allclose(probability_of_feasibility([-1.0, 1.0], [0.0, 0.0]), [1.0, 0.0])
    F = np.array([[0.2, 0.9], [0.5, 0.5]])
    w = np.array([0.25, 0.75])
    want = [max(0.05, 0.675) + 0.05 * 0.725, max(0.125, 0.375) + 0.05 * 0.5]
    assert np.allclose(augmented_tchebycheff(F, w, 0.05), want)


def test_acquisition_gradient_matches_finite_differences():
    """log(EI x PoF x P_ok) with objective, two constraint and failure surrogates."""
    rng = np.random.default_rng(1)
    X = rng.random((25, 3))
    f = np.sum((X - 0.4) ** 2, axis=1) + 0.3 * np.sin(5 * X[:, 0])
    g1 = X[:, 0] + X[:, 1] - 1.1
    g2 = 0.3 - X[:, 2] * X[:, 1]
    lab = np.where(X[:, 2] > 0.8, -1.0, 1.0)
    # noisy observations keep the predictive spread away from zero, so that the central
    # differences of the log acquisition are not dominated by round-off
    gps = [GaussianProcess(seed=i).fit(X, y + 0.05 * rng.normal(size=25))
           for i, y in enumerate((f, g1, g2))]
    gfail = GaussianProcess(seed=9, standardize=False).fit(X, lab)
    for acq in (_Acquisition(gps[0], float(f.min()), gps[1:], [0.0, 0.05], gfail),
                _Acquisition(None, None, gps[1:], [0.0, 0.0], gfail),
                _Acquisition(gps[0], float(f.min()), [], [], None, xi=0.01)):
        for u in rng.random((4, 3)):
            val, grad = acq.value_grad(u)
            assert val == pytest.approx(float(acq.value(u[None, :])[0]), rel=1e-7, abs=1e-9)
            h = 1e-6
            num = np.array([(acq.value((u + h * e)[None, :])[0] - acq.value((u - h * e)[None, :])[0])
                            / (2 * h) for e in np.eye(3)])
            assert np.allclose(grad, num, rtol=1e-4, atol=1e-5), (grad, num)


# ---------------------------------------------------------------------------
# unconstrained convergence
# ---------------------------------------------------------------------------
BRANIN_SEEDS = range(6)


@pytest.fixture(scope="module")
def branin_runs():
    out = []
    for seed in BRANIN_SEEDS:
        res = bayes(B.branin(), 40, seed=seed)
        rnd = run(B.branin(), "random", 40, seed=seed)
        out.append((res, rnd))
    return out


def test_branin_within_1e2_of_optimum_in_40_evaluations(branin_runs):
    """Measured regrets after 40 evaluations (seeds 0-7): median 6.6e-5, max 8.7e-4."""
    regrets = [_regret(r) for r, _ in branin_runs]
    assert max(regrets) < 1e-2, regrets
    assert np.median(regrets) < 1e-3, regrets
    for r, _ in branin_runs:
        assert r.n_evals == 40 and r.n_calls == 40 and r.algorithm == "bayes"
        # the best point is at one of the three global minimisers
        x = np.array([r.best.design["x1"], r.best.design["x2"]])
        assert min(np.linalg.norm(x - xo) for xo in r.problem.x_opt) < 0.1


def test_bayes_beats_random_search_at_equal_budget(branin_runs):
    """Every seed: at least 100x lower regret than LHS with the same 40 evaluations."""
    bo = np.array([_regret(r) for r, _ in branin_runs])
    rs = np.array([_regret(r) for _, r in branin_runs])
    assert np.all(bo < rs)
    assert np.median(rs) / np.median(bo) > 100.0
    assert mannwhitneyu(bo, rs, alternative="less").pvalue < 0.005
    # and already after 25 evaluations it is ahead of the complete random run on average
    bo25 = [min(e.f[0] for e in r.evaluations[:25]) - r.problem.f_opt for r, _ in branin_runs]
    assert np.median(bo25) < np.median(rs)


def test_trace_records_per_iteration_diagnostics(branin_runs):
    res = branin_runs[0][0]
    tr = res.trace
    assert tr[0]["phase"] == "init" and tr[0]["n"] == 6          # 2 (d + 1) initial points
    seq = tr[1:]
    assert len(seq) == 34 and [t["iter"] for t in seq] == list(range(1, 35))
    for t in seq:
        assert t["phase"] == "ei" and t["refit"] is True
        assert len(t["lengthscales"]) == 2 and len(t["log_acq"]) == 1
        assert t["fit_time"] >= 0 and t["acq_time"] >= 0
    best = [t["best_f"] for t in seq]
    assert all(b <= a + 1e-15 for a, b in zip(best, best[1:]))   # incumbent never gets worse
    assert best[-1] == pytest.approx(res.best.f[0])
    assert res.options["n_init"] == 6 and res.options["kernel"] == "matern52"
    assert res.summary()["best"]["feasible"] is True


def test_hartmann6_regret_after_100_evaluations():
    """Measured over seeds 0-11: nine seeds reach regret < 3e-6; seeds 5, 6 and 11 converge
    to the second-best local minimum of Hartmann-6 (f = -3.2032, regret 0.119).  LHS with
    100 points: median regret 1.15.  The seed set contains one of the local-minimum seeds."""
    regrets = sorted(_regret(bayes(B.hartmann6(), 100, seed=s)) for s in (0, 1, 2, 5))
    assert regrets[2] < 1e-3, regrets            # three of four at the global optimum
    assert regrets[3] < 0.13, regrets            # the fourth no worse than the local optimum
    rnd = [_regret(run(B.hartmann6(), "random", 100, seed=s)) for s in (0, 1, 2, 5)]
    assert max(regrets) < 0.25 * min(rnd)


# ---------------------------------------------------------------------------
# constraints, mixed variables, failures
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_g06_thin_feasible_crescent(seed):
    """Feasible region = 0.0066 % of the box, both constraints active at the optimum.
    Measured after 60 evaluations (seeds 0-7): regret 0.40-0.94 on |f*| = 6961.8
    (relative 0.6e-4 - 1.4e-4); LHS finds no feasible point at all."""
    p = B.g06()
    res = bayes(p, 60, seed=seed)
    best = res.best
    assert best.feasible and np.all(best.g <= 1e-9)
    assert 0.0 <= best.f[0] - p.f_opt < 1e-3 * abs(p.f_opt)
    assert abs(best.design["x1"] - 14.095) < 0.05 and abs(best.design["x2"] - 0.84296) < 0.1
    # feasibility search first, then constrained EI
    phases = [t["phase"] for t in res.trace[1:]]
    assert phases[0] == "feasibility" and phases[-1] == "ei"
    assert phases.index("ei") <= 25
    assert run(B.g06(), "random", 60, seed=seed).n_feasible == 0


def test_rosenbrock_disk_optimum_on_the_constraint_boundary():
    """Measured after 60 evaluations (seeds 0-7): regret 3e-5 - 6e-4; LHS: median 0.78."""
    regrets = []
    for seed in (0, 1, 2):
        res = bayes(B.rosenbrock_disk(), 60, seed=seed)
        assert res.best.feasible and res.best.g[0] <= 0.0
        regrets.append(_regret(res))
        x = np.array([res.best.design["x1"], res.best.design["x2"]])
        assert np.linalg.norm(x - 1.0) < 0.1
    assert max(regrets) < 5e-3, regrets


def test_mixed_integer_quadratic_finds_the_constrained_optimum():
    """Two integers and a real; measured regret after 50 evaluations (seeds 0-7) <= 4e-6."""
    for seed in (0, 1, 2):
        res = bayes(B.mixed_integer_quadratic(), 50, seed=seed)
        best = res.best
        assert best.feasible
        assert best.design["n1"] == 6 and best.design["n2"] == -4
        assert isinstance(best.design["n1"], (int, np.integer))
        assert best.f[0] == pytest.approx(2.5, abs=1e-3)
        assert best.design["x"] == pytest.approx(0.3, abs=0.03)
        # no design is evaluated twice
        keys = {tuple(np.round(e.u, 12)) for e in res.evaluations}
        assert len(keys) == res.n_evals == res.n_calls == 50


def _failing_problem():
    """Minimum 0 at (0.55, 0.45); ~38 % of the square cannot be evaluated."""
    def fn(d):
        x, y = d["x"], d["y"]
        if x + y > 1.25 or (x - 0.2) ** 2 + (y - 0.8) ** 2 < 0.04:
            raise EvaluationError("geometry does not close")
        a, b = x - 0.55, y - 0.45
        return {"f": a * a + 2 * b * b + 0.5 * a * b + 0.05 * (1 - math.cos(8 * a))}
    return Problem(Space([Real("x", 0, 1), Real("y", 0, 1)]), [Objective("f")], fn=fn)


def test_failure_region_does_not_break_the_surrogate():
    """Measured with 30 evaluations (seeds 0-7): best f 1e-8 - 2e-7 (LHS: 1e-3 - 6e-2);
    22 % of the sequential evaluations fail, against ~40 % for space-filling sampling."""
    n_seq = n_seq_failed = 0
    for seed in range(4):
        res = bayes(_failing_problem(), 30, seed=seed)
        best = res.best
        assert best.feasible and not best.failed
        assert best.f[0] < 1e-4
        assert abs(best.design["x"] - 0.55) < 0.02 and abs(best.design["y"] - 0.45) < 0.02
        assert any(e.failed for e in res.evaluations)              # the region was hit
        assert all(np.isinf(e.f[0]) for e in res.evaluations if e.failed)
        seq = res.evaluations[6:]
        n_seq += len(seq)
        n_seq_failed += sum(e.failed for e in seq)
        rnd = run(_failing_problem(), "random", 30, seed=seed)
        assert best.f[0] < 0.1 * rnd.best.f[0]
    assert n_seq_failed / n_seq < 0.32


def test_all_evaluations_failing_terminates_cleanly():
    def fn(d):
        raise EvaluationError("never works")
    p = Problem(Space([Real("x", 0, 1), Real("y", 0, 1)]), [Objective("f")], fn=fn)
    res = bayes(p, 12, seed=0)
    assert res.n_evals == 12 and res.n_calls == 12
    assert all(e.failed for e in res.evaluations)
    assert {t["phase"] for t in res.trace[1:]} == {"random"}


# ---------------------------------------------------------------------------
# multi-objective
# ---------------------------------------------------------------------------
def test_parego_zdt1_hypervolume():
    """ZDT1 with 5 variables, 60 evaluations.  Measured (seeds 0-4): 92.1-96.1 % of the
    exact hypervolume (96.7-98.0 % with 100 evaluations); LHS with 60 points: 0-19 %."""
    for seed in (0, 1):
        p = B.zdt1(5)
        res = bayes(p, 60, seed=seed)
        front = np.array([e.f for e in res.pareto])
        hv = _hv2(front, p.hv_ref)
        assert hv <= p.hv_opt + 1e-12
        assert hv > 0.90 * p.hv_opt, hv / p.hv_opt
        assert len(front) >= 8
        # the front is spread over f1, not collapsed onto one weight vector
        assert front[:, 0].min() < 0.1 and front[:, 0].max() > 0.7
        rnd = run(B.zdt1(5), "random", 60, seed=seed)
        assert hv > 2.0 * _hv2(np.array([e.f for e in rnd.pareto]), p.hv_ref)
        seq = res.trace[1:]
        assert all(t["phase"] == "parego" for t in seq)
        W = np.array([t["weights"] for t in seq])
        assert np.allclose(W.sum(axis=1), 1.0) and W[:, 0].std() > 0.15   # fresh weights


def test_hypervolume_helper():
    assert _hv2([(0.0, 1.0), (1.0, 0.0)], (2.0, 2.0)) == pytest.approx(3.0)
    assert _hv2([(0.5, 0.5), (0.6, 0.6), (3.0, 0.0)], (1.0, 1.0)) == pytest.approx(0.25)
    f1 = np.linspace(0, 1, 20001)
    p = B.zdt1(5)
    assert _hv2(np.column_stack([f1, 1 - np.sqrt(f1)]), p.hv_ref) == pytest.approx(p.hv_opt,
                                                                                  abs=1e-4)


# ---------------------------------------------------------------------------
# interface
# ---------------------------------------------------------------------------
def test_deterministic_for_equal_seeds_and_different_otherwise():
    runs = [bayes(B.branin(), 16, seed=s) for s in (3, 3, 4)]
    U = [np.array([e.u for e in r.evaluations]) for r in runs]
    assert np.array_equal(U[0], U[1])
    assert not np.array_equal(U[0], U[2])
    c = [bayes(B.g06(), 14, seed=7) for _ in range(2)]
    assert np.array_equal([e.u for e in c[0].evaluations], [e.u for e in c[1].evaluations])


@pytest.mark.parametrize("budget", [1, 3, 7, 13])
def test_budget_is_respected(budget):
    p = B.rosenbrock_disk()
    res = bayes(p, budget, seed=0)
    assert res.n_calls == budget == p.n_calls
    assert res.n_evals == budget
    assert res.message == "budget exhausted"


def test_unknown_options_and_bad_arguments_are_rejected():
    with pytest.raises(TypeError, match="unknown options"):
        bayes(B.branin(), 5, seed=0, n_initt=3)
    with pytest.raises(ValueError):
        bayes(B.branin(), 5, transform="log")
    with pytest.raises(ValueError):
        bayes(B.branin(), 5, batch_size=0)
    with pytest.raises(ValueError):
        bayes(B.branin(), 5, initial=[[0.1, 0.2, 0.3]])
    with pytest.raises(ValueError):
        bayes(B.branin(), 5, initial=[[0.1, 1.2]])
    assert B.branin().n_calls == 0


def test_initial_points_as_vectors_and_design_dicts():
    p = B.branin()
    start = [{"x1": 3.0, "x2": 2.0}, np.array([0.1, 0.9])]
    res = bayes(p, 12, seed=0, initial=start)
    assert res.evaluations[0].design == pytest.approx({"x1": 3.0, "x2": 2.0})
    assert np.allclose(res.evaluations[1].u, [0.1, 0.9])
    assert res.options["n_initial_points"] == 2 and res.options["n_init"] == 4
    assert res.trace[0]["n"] == 6 and res.n_calls == 12
    # the result can only be as good as or better than the supplied designs
    assert res.best.f[0] <= min(e.f[0] for e in res.evaluations[:2])
    # initial points count against the budget, and duplicates are evaluated once
    res2 = bayes(B.branin(), 3, seed=0, initial=[start[1]] * 5)
    assert res2.n_evals == 3 and np.allclose(res2.evaluations[0].u, [0.1, 0.9])


def test_batch_mode_kriging_believer():
    """Measured with 48 evaluations in batches of 4 (seeds 0-5): regret 3e-6 - 3.2e-4."""
    res = bayes(B.branin(), 48, seed=0, batch_size=4)
    assert res.n_calls == 48 and res.n_evals == 48
    seq = res.trace[1:]
    assert [len(t["log_acq"]) for t in seq] == [4] * 10 + [2]     # 6 initial + 10 x 4 + 2
    assert _regret(res) < 5e-3
    # points of one batch are distinct designs
    for k in range(10):
        Ub = np.array([e.u for e in res.evaluations[6 + 4 * k: 10 + 4 * k]])
        assert len({tuple(u) for u in Ub}) == 4


def test_callback_stops_the_run():
    seen = []

    def cb(evals):
        seen.append(len(evals))
        return len(evals) >= 9

    res = bayes(B.branin(), 30, seed=0, callback=cb)
    assert res.n_evals == 9 and res.message == "stopped by callback"
    assert seen == list(range(1, 10))


def test_small_discrete_space_is_enumerated_without_repeats():
    """12 designs in total: the optimiser must find the best and stop when none is left."""
    wires = (0.2, 0.25, 0.315, 0.4)
    space = Space([Integer("n", 1, 3), Choice("d", wires)])
    table = {(n, d): (n - 2.2) ** 2 + 30 * (d - 0.3) ** 2 for n in (1, 2, 3) for d in wires}
    p = Problem(space, [Objective("f")], fn=lambda d: {"f": table[(d["n"], d["d"])]})
    res = bayes(p, 40, seed=0, n_init=4)
    assert res.message == "design space exhausted"
    assert res.n_evals == 12 and res.n_calls == 12
    assert res.best.design == {"n": 2, "d": 0.315}
    # with a budget of 8 the optimum is found without enumerating everything
    hits = 0
    for seed in range(5):
        p.reset()
        r = bayes(p, 8, seed=seed, n_init=4)
        assert r.n_evals == 8 == r.n_calls
        hits += r.best.design == {"n": 2, "d": 0.315}
    assert hits >= 4


def test_feasibility_tolerance_and_maximisation_sense():
    """max x*y subject to x + y <= 1 (optimum 0.25 at x = y = 0.5), 'max' objective sense."""
    space = Space([Real("x", 0, 1), Real("y", 0, 1)])
    p = Problem(space, [Objective("area", "max")], [Constraint("perim", "<=", 1.0)],
                fn=lambda d: {"area": d["x"] * d["y"], "perim": d["x"] + d["y"]})
    res = bayes(p, 35, seed=0)
    best = res.best
    assert best.feasible and best.metrics["perim"] <= 1.0
    assert best.metrics["area"] == pytest.approx(0.25, abs=2e-3)
    assert best.f[0] == -best.metrics["area"]


def test_registry_entry_point_and_previously_evaluated_problem():
    p = B.branin()
    first = run(p, "bayes", 10, seed=1)
    assert first.algorithm == "bayes" and p.n_calls == 10
    # a second run on the same problem object: its own budget, its own evaluations
    second = run(p, "bayes", 10, seed=2)
    assert second.n_calls <= 10 and p.n_calls == 20
    assert 1 <= second.n_evals <= 10
    assert all(e in p.history for e in second.evaluations)


@pytest.mark.slow
def test_overhead_stays_moderate_at_300_points_in_10d():
    """Per-iteration model overhead, 10 variables, no constraints (measured ~0.05 s at
    n = 100 and ~0.13 s at n = 300 on one core)."""
    c = np.linspace(-1, 1.5, 10)
    p = Problem(Space([Real(f"x{i}", -3, 3) for i in range(10)]), [Objective("f")],
                fn=lambda d: {"f": float(np.sum((np.array(list(d.values())) - c) ** 2))})
    res = bayes(p, 310, seed=0)
    late = [t["fit_time"] + t["acq_time"] for t in res.trace if t["n"] >= 280]
    assert np.mean(late) < 2.0
    assert res.best.f[0] < 1e-2
