"""Differential evolution (SHADE-type adaptation, feasibility rules) on problems with known optima.

Measured with the defaults (10 seeds each; evaluations until the stated error is first reached):
sphere(5) 1e-8: ~3000 of 4000; rosenbrock(4) 1e-8: ~4900 of 12000; ackley(4) 1e-6: ~4400 of
8000; rastrigin(4) 1e-8: ~4900 of 10000 (10/10 seeds reach the global optimum); branin 1e-8:
~1100 of 2000; g06 1e-3 relative: ~1500 of 6000; rosenbrock_disk 1e-6: ~1100 of 6000;
mixed_integer_quadratic exact: ~1300 of 3000.  Because the population shrinks with the consumed
budget, these counts scale with the budget given.
"""
import numpy as np
import pytest

from motorlab.opt import benchmarks as B
from motorlab.opt.optimizers import run
from motorlab.opt.optimizers.de import _improvement_weights, default_pop_size
from motorlab.opt.optimizers.de import differential_evolution as de
from motorlab.opt.problem import EvaluationError, Objective, Problem, rank_key
from motorlab.opt.space import Integer, Real, Space


def err(res):
    """Objective error of the best design (inf if it is infeasible)."""
    b = res.best
    return float(b.f[0] - res.problem.f_opt) if b.feasible else np.inf


def evals_to(res, tol):
    """Number of distinct designs evaluated until a feasible one is within ``tol`` of f_opt."""
    for k, e in enumerate(res.evaluations):
        if e.feasible and e.f[0] - res.problem.f_opt <= tol:
            return k + 1
    return None


# ---------------------------------------------------------------------------
# box-constrained benchmarks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("factory, budget, tol", [
    (lambda: B.sphere(5), 4000, 1e-8),
    (lambda: B.rosenbrock(4), 12000, 1e-8),
    (lambda: B.ackley(4), 8000, 1e-6),
])
def test_solves_smooth_benchmarks_to_tight_tolerance(factory, budget, tol):
    for seed in range(3):
        res = de(factory(), budget, seed=seed)
        assert err(res) < tol, (seed, err(res))
        assert evals_to(res, tol) < 0.9 * budget


def test_rastrigin_global_optimum_success_rate():
    """Rastrigin(4) has 10^4 local minima in the box; the global one is found in >= 7 of 8 seeds."""
    errs = [err(de(B.rastrigin(4), 10000, seed=s)) for s in range(8)]
    assert sum(e < 1e-8 for e in errs) >= 7, errs      # measured: 8/8 (and 10/10 for seeds 0-9)


def test_branin_reaches_one_of_the_three_minima():
    for seed in range(3):
        p = B.branin()
        res = de(p, 2000, seed=seed)
        assert err(res) < 1e-7
        x = np.array([res.best.design["x1"], res.best.design["x2"]])
        assert min(np.linalg.norm(x - xo) for xo in p.x_opt) < 1e-3


# ---------------------------------------------------------------------------
# constraints, mixed variables, failures
# ---------------------------------------------------------------------------
def test_g06_constrained_optimum_with_both_constraints_active():
    """Feasible region of g06 is 0.0066 % of the box; the optimum is a vertex of two constraints."""
    for seed in range(3):
        p = B.g06()
        res = de(p, 6000, seed=seed)
        b = res.best
        assert b.feasible and np.all(b.g <= p.feasibility_tol)
        assert abs(b.f[0] - p.f_opt) < 1e-5 * abs(p.f_opt)          # measured: < 2e-10 relative
        assert np.all(np.abs(b.g) < 1e-6)                           # both active
        assert np.allclose([b.design["x1"], b.design["x2"]], p.x_opt[0], atol=1e-4)
        assert evals_to(res, 1e-3 * abs(p.f_opt)) < 3500


def test_rosenbrock_disk_optimum_on_constraint_boundary():
    for seed in range(3):
        res = de(B.rosenbrock_disk(), 6000, seed=seed)
        assert res.best.feasible and err(res) < 1e-8
        assert abs(res.best.metrics["r2"] - 2.0) < 1e-3


def test_feasibility_rule_best_never_gets_worse():
    res = de(B.g06(), 3000, seed=1)
    tol = 1e-8                      # the problem counts round-off sized violations as feasible
    keys = [(t["best_cv"] > tol, t["best_cv"] if t["best_cv"] > tol else t["best_f"]) for t in res.trace]
    assert all(a >= b for a, b in zip(keys, keys[1:]))
    assert res.trace[0]["n_feasible"] == 0 and res.trace[-1]["n_feasible"] == res.trace[-1]["pop_size"]


def test_mixed_integer_quadratic_exact_optimum():
    for seed in range(5):
        res = de(B.mixed_integer_quadratic(), 3000, seed=seed)
        b = res.best
        assert b.feasible and b.f[0] == pytest.approx(2.5, abs=1e-9)
        assert (b.design["n1"], b.design["n2"]) == (6, -4) and b.design["x"] == pytest.approx(0.3, abs=1e-4)
        assert isinstance(b.design["n1"], int)


def test_population_collapsed_into_one_bin_escapes():
    """All initial members share the integer bins (0, -10); the optimum is at (6, -4)."""
    init = [{"n1": 0, "n2": -10, "x": x} for x in np.linspace(-0.9, 0.9, 20)]
    for seed in range(3):
        p = B.mixed_integer_quadratic()
        res = de(p, 3000, seed=seed, pop_size=20, initial=init)
        assert [e.design for e in res.evaluations[:20]] == [p.space.decode(p.space.encode(d)) for d in init]
        assert res.best.f[0] == pytest.approx(2.5, abs=1e-9)


def test_no_budget_wasted_on_duplicate_designs():
    p = B.mixed_integer_quadratic()
    res = de(p, 1500, seed=0)
    assert res.n_calls == res.n_evals == p.n_evals       # every call was a new design
    # a tiny purely discrete space: stops by itself once nothing new can be proposed
    q = Problem(Space([Integer("a", 0, 6), Integer("b", 0, 6)]), [Objective("f")],
                fn=lambda d: {"f": (d["a"] - 5) ** 2 + (d["b"] - 1) ** 2 + 0.5 * d["a"] * d["b"]})
    res = de(q, 2000, seed=0)
    assert res.best.design == {"a": 5, "b": 0} and res.best.f[0] == 1.0     # by enumeration
    assert res.n_calls <= 49 and res.n_calls == res.n_evals
    assert "no new designs" in res.message or "converged" in res.message


def _failing(boundary):
    """Quadratic bowl; the model cannot be evaluated in part of the cube.

    boundary=False: a failing disk in the middle and a failing corner, optimum (0.75, 0.6) inside
    the valid region.  boundary=True: fails for x + y > 1.2, which cuts off the unconstrained
    optimum, so the best valid design sits on the edge of the failure region with f = 0.01125.
    """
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
    for seed in range(3):
        res = de(_failing(boundary), 3000, seed=seed)
        n_failed = sum(e.failed for e in res.evaluations)
        assert n_failed > 5 and not res.best.failed
        assert 0 <= err(res) < 1e-9                          # measured: < 6e-12
    if boundary:
        assert res.best.design["x"] + res.best.design["y"] == pytest.approx(1.2, abs=1e-5)


def test_all_evaluations_failing_terminates_cleanly():
    def fn(d):
        raise EvaluationError("never works")
    p = Problem(Space([Real("x", 0, 1)]), [Objective("f")], fn=fn)
    res = de(p, 200, seed=0)
    assert res.n_calls <= 200 and res.best.failed and all(e.failed for e in res.evaluations)


# ---------------------------------------------------------------------------
# options
# ---------------------------------------------------------------------------
def test_classic_rand_1_bin_strategy():
    res = de(B.sphere(5), 6000, seed=0, strategy="rand/1/bin", adaptive=False, F=0.5, CR=0.9,
             pop_reduction=False, pop_size=30)
    assert err(res) < 1e-8
    assert all(t["mean_F"] == pytest.approx(0.5) and t["mean_CR"] == pytest.approx(0.9)
               for t in res.trace)
    res = de(B.g06(), 6000, seed=0, strategy="rand/1/bin", adaptive=False)   # dithered F
    assert res.best.feasible and abs(err(res)) < 1e-4 * 6961.8
    with pytest.raises(ValueError):
        de(B.sphere(2), 100, strategy="best/2/exp")


@pytest.mark.parametrize("bounds", ["midpoint", "reflect"])
def test_optimum_on_the_box_boundary(bounds):
    c = np.array([-0.3, 0.4, 1.2, 0.5])                    # two coordinates outside [0, 1]
    p = Problem(Space([Real(f"x{i}", 0, 1) for i in range(4)]), [Objective("f")],
                fn=lambda d: {"f": float(np.sum((np.array(list(d.values())) - c) ** 2))})
    res = de(p, 3000, seed=0, bounds=bounds)
    assert res.best.f[0] - 0.13 < 1e-10
    assert np.allclose(res.best.u, [0.0, 0.4, 1.0, 0.5], atol=1e-5)
    assert all(np.all((e.u >= 0) & (e.u <= 1)) for e in res.evaluations)
    with pytest.raises(ValueError):
        de(p, 100, bounds="wrap")


def test_initial_designs_are_evaluated_first_and_help():
    p = B.rosenbrock(4)
    near = {f"x{i + 1}": 1.02 for i in range(4)}
    res = de(p, 300, seed=0, initial=[near, p.space.encode(near) * 0.99])
    assert res.evaluations[0].design == pytest.approx(near)
    cold = de(B.rosenbrock(4), 300, seed=0)
    assert res.best.f[0] < 0.1 * cold.best.f[0]
    with pytest.raises(ValueError):
        de(B.rosenbrock(4), 100, initial=[[0.5, 0.5]])


def test_population_size_reduction_and_defaults():
    assert [default_pop_size(d) for d in (1, 2, 5, 10, 30)] == [20, 20, 50, 100, 100]
    res = de(B.sphere(5), 3000, seed=0, tol=0.0)
    sizes = [t["pop_size"] for t in res.trace]
    assert sizes[0] == 50 and sizes[-1] <= 8 and all(a >= b for a, b in zip(sizes, sizes[1:]))
    fixed = de(B.sphere(5), 3000, seed=0, tol=0.0, pop_reduction=False)
    assert {t["pop_size"] for t in fixed.trace} == {50}
    assert res.best.f[0] < fixed.best.f[0]               # converges further within the same budget


def test_parameter_adaptation_moves_memory_towards_successful_values():
    """Sphere favours greedy settings: the adapted CR drifts well above its initial 0.5."""
    res = de(B.sphere(5), 3000, seed=0)
    cr = [t["mean_CR"] for t in res.trace]
    assert np.mean(cr[:3]) == pytest.approx(0.5, abs=0.1) and np.mean(cr[-20:]) > 0.7
    w = _improvement_weights(np.array([1.0, 3.0, np.nan]), np.array([np.nan, np.nan, 0.2]))
    assert w == pytest.approx([1 / 6, 3 / 6, 1 / 3]) and w.sum() == pytest.approx(1.0)
    w = _improvement_weights(np.array([np.nan, np.nan]), np.array([np.inf, 0.5]))   # failed parent
    assert w == pytest.approx([0.5, 0.5])


def test_convergence_stop_and_stagnation_stop():
    res = de(B.sphere(3), 20000, seed=0, tol=1e-6)
    assert res.message.startswith("converged") and res.n_calls < 20000
    assert res.trace[-1]["spread"] <= 1e-6 * (1 + abs(res.best.f[0]))
    # a needle: the seeded design is unbeatable, everything else is >= 1 away, so the best
    # never improves while the population keeps a non-zero spread
    needle = Problem(Space([Real("x", 0, 1), Real("y", 0, 1)]), [Objective("f")],
                     fn=lambda d: {"f": 0.0 if (d["x"], d["y"]) == (0.5, 0.5)
                                   else 1.0 + (d["x"] - 0.2) ** 2 + (d["y"] - 0.7) ** 2})
    res = de(needle, 5000, seed=0, initial=[[0.5, 0.5]], stall_generations=7)
    assert res.message.startswith("stagnation") and res.n_calls < 300 and res.best.f[0] == 0.0


# ---------------------------------------------------------------------------
# contract shared by all optimizers
# ---------------------------------------------------------------------------
def test_deterministic_for_equal_seeds_and_different_otherwise():
    a, b, c = (de(B.g06(), 800, seed=s) for s in (3, 3, 4))
    assert [e.u.tolist() for e in a.evaluations] == [e.u.tolist() for e in b.evaluations]
    assert a.best.f[0] == b.best.f[0]
    assert [e.u.tolist() for e in a.evaluations] != [e.u.tolist() for e in c.evaluations]


@pytest.mark.parametrize("budget", [1, 3, 7, 50, 333])
def test_never_exceeds_budget(budget):
    for p in (B.rosenbrock(4), B.mixed_integer_quadratic(), B.g06()):
        res = de(p, budget, seed=0)
        assert res.n_calls <= budget and p.n_calls <= budget
        assert 1 <= res.n_evals <= budget and res.best is not None


@pytest.mark.parametrize("name", ["rosenbrock", "rastrigin", "g06", "mixed_integer_quadratic"])
def test_beats_random_search_at_equal_budget(name):
    wins = 0
    for seed in range(5):
        a = run(B.get(name), "de", 1000, seed=seed)
        r = run(B.get(name), "random", 1000, seed=seed)
        wins += rank_key(a.best) < rank_key(r.best)
        assert a.algorithm == "de" and a.n_calls <= 1000
    assert wins == 5


def test_unknown_option_and_bad_arguments():
    with pytest.raises(TypeError, match="unknown options"):
        de(B.sphere(2), 100, populaton=20)
    with pytest.raises(ValueError):
        de(B.sphere(2), 100, pop_size=3)


def test_callback_stops_the_run():
    seen = []

    def cb(evals):
        seen.append(len(evals))
        return len(evals) >= 37

    res = de(B.sphere(3), 1000, seed=0, callback=cb)
    assert res.message == "stopped by callback" and res.n_evals == 37 and seen == list(range(1, 38))


def test_result_only_contains_this_runs_evaluations_on_a_used_problem():
    p = B.sphere(3)
    first = de(p, 200, seed=0)
    second = de(p, 200, seed=1)
    assert second.n_calls <= 200 and p.n_calls == first.n_calls + second.n_calls
    assert len({e.index for e in second.evaluations}) == second.n_evals
