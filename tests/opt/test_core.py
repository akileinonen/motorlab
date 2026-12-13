"""Core optimization layer: spaces, problems, ranking, benchmark definitions."""
import math

import numpy as np
import pytest

from motorlab.opt import benchmarks as B
from motorlab.opt.problem import (Constraint, EvaluationError, Objective, Problem, best_of,
                                  nondominated_mask, pareto_of)
from motorlab.opt.optimizers import run
from motorlab.opt.space import Choice, Integer, Real, Space


def test_real_roundtrip_linear_and_log():
    for v in (Real("a", -2.0, 6.0), Real("b", 1e-3, 10.0, log=True)):
        for u in (0.0, 0.123, 0.5, 1.0):
            assert v.encode(v.decode(u)) == pytest.approx(u, abs=1e-12)
    assert Real("b", 1e-3, 10.0, log=True).decode(0.5) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        Real("a", 0.0, 1.0).encode(1.5)


def test_integer_bins_are_equal_width():
    v = Integer("n", 3, 12)
    u = (np.arange(100000) + 0.5) / 100000
    counts = np.bincount([v.decode(x) for x in u])[3:]
    assert len(counts) == 10 and counts.min() == counts.max()
    assert v.decode(0.0) == 3 and v.decode(1.0) == 12
    assert Integer("n", 2, 10, step=2).decode(0.99) == 10
    with pytest.raises(ValueError):
        Integer("n", 2, 10, step=2).encode(3)


def test_choice_and_snap():
    wires = (0.2, 0.25, 0.315, 0.4)
    s = Space([Real("x", 0, 1), Integer("n", 1, 4), Choice("d", wires)])
    u = np.array([0.3, 0.6, 0.99])
    assert s.decode(u) == {"x": 0.3, "n": 3, "d": 0.4}
    us = s.snap(u)
    assert s.decode(us) == s.decode(u)
    assert np.allclose(us, [0.3, 0.625, 0.875])
    assert np.allclose(s.encode(s.decode(u)), us)
    assert Space.from_dict(s.to_dict()).decode(u) == s.decode(u)


@pytest.mark.parametrize("method", ["lhs", "sobol", "uniform"])
def test_sampling_is_reproducible_and_in_bounds(method):
    s = Space([Real(f"x{i}", 0, 1) for i in range(4)])
    a, b = s.sample(32, 7, method), s.sample(32, 7, method)
    assert a.shape == (32, 4) and np.array_equal(a, b)
    assert a.min() >= 0 and a.max() <= 1


def test_lhs_stratification():
    u = Space([Real(f"x{i}", 0, 1) for i in range(3)]).sample(50, 1, "lhs")
    for j in range(3):
        assert sorted(np.floor(u[:, j] * 50).astype(int)) == list(range(50))


def _toy():
    def fn(d):
        if d["x"] > 0.9:
            raise EvaluationError("too big")
        return {"cost": d["x"] ** 2, "gain": d["x"], "load": 2 * d["x"]}
    return Problem(Space([Real("x", 0, 1)]), [Objective("cost"), Objective("gain", "max")],
                   [Constraint("load", ">=", 0.5), Constraint("load", "<=", 1.5)], fn=fn)


def test_problem_signs_constraints_cache_and_failures():
    p = _toy()
    e = p.evaluate({"x": 0.5})
    assert np.allclose(e.f, [0.25, -0.5]) and np.allclose(e.g, [-1.0, -1 / 3]) and e.feasible
    assert p.evaluate_u([0.5]) is e and p.n_evals == 1 and p.n_calls == 2
    lo = p.evaluate({"x": 0.1})
    assert not lo.feasible and lo.cv == pytest.approx(0.6) and lo.to_dict(p)["violated"] == ["load"]
    bad = p.evaluate({"x": 0.95})
    assert bad.failed and math.isinf(bad.cv) and "too big" in bad.error
    assert best_of(p.history) is e
    d = e.to_dict(p)
    assert d["objectives"] == {"cost": 0.25, "gain": 0.5}


def test_missing_metric_is_a_programming_error():
    p = Problem(Space([Real("x", 0, 1)]), [Objective("nope")], fn=lambda d: {"f": 1.0})
    with pytest.raises(KeyError):
        p.evaluate({"x": 0.2})


def test_nondominated_mask_and_pareto():
    F = np.array([[1, 5], [2, 2], [5, 1], [3, 3], [2, 2], [1, 6]])
    assert nondominated_mask(F).tolist() == [True, True, True, False, False, False]
    p = _toy()
    for x in (0.1, 0.3, 0.5, 0.7):
        p.evaluate({"x": x})
    assert [e.design["x"] for e in pareto_of(p.history)] == [0.3, 0.5, 0.7]


@pytest.mark.parametrize("name", sorted(B.SINGLE))
def test_single_objective_benchmarks_have_correct_optima(name):
    p = B.get(name)
    rng = np.random.default_rng(0)
    for x in p.x_opt:
        e = p.evaluate(dict(zip(p.space.names, x.tolist())))
        assert e.f[0] == pytest.approx(p.f_opt, abs=1e-6 * max(1, abs(p.f_opt)))
        assert e.cv <= 1e-9
    # nothing feasible in a random sample beats the stated optimum
    for e in p.evaluate_batch(rng.random((2000, p.dim))):
        assert not (e.feasible and e.f[0] < p.f_opt - 1e-9)


def test_mixed_integer_optimum_by_enumeration():
    best = min(((a - 7) ** 2 + (b + 3) ** 2 + 0.5 * (a - 7) * (b + 3), a, b)
               for a in range(21) for b in range(-10, 11) if a + b <= 2)
    assert best == (2.5, 6, -4) and B.mixed_integer_quadratic().f_opt == 2.5


@pytest.mark.parametrize("name", sorted(B.MULTI))
def test_no_random_point_dominates_the_true_front(name):
    p = B.get(name)
    front = p.pareto_front(400)
    assert np.all(front <= p.hv_ref + 1e-12)
    for e in p.evaluate_batch(np.random.default_rng(1).random((1500, p.dim))):
        if e.feasible:
            dominated_front = np.all(e.f < front - 1e-9, axis=1)
            assert not dominated_front.any()


def test_analytic_hypervolumes():
    assert B.zdt1().hv_opt == pytest.approx(0.21 + 2 / 3)
    assert B.zdt2().hv_opt == pytest.approx(0.21 + 1 / 3)
    assert B.dtlz2().hv_opt == pytest.approx(1.1 ** 3 - math.pi / 6)


def test_random_search_baseline():
    p = B.branin()
    r = run(p, "random", 100, seed=3)
    assert r.n_evals == 100 and r.best.f[0] < 2.0 and r.summary()["best"]["feasible"]
    r2 = run(B.branin(), "random", 100, seed=3)
    assert r2.best.design == r.best.design


@pytest.mark.parametrize("algo,budget,opts", [
    ("random", 40, {}), ("nsga2", 120, {"pop_size": 20}), ("de", 120, {}), ("cmaes", 120, {}),
    ("bayes", 20, {"n_init": 8, "batch_size": 4}),
])
def test_parallel_evaluation_reproduces_the_serial_run(algo, budget, opts):
    """prefetch() only changes where models are computed, never the trajectory."""
    from motorlab.opt import parallel
    serial = run(B.rosenbrock_disk(), algo, budget, seed=5, **opts)
    p = B.rosenbrock_disk()
    p.workers = 3
    par = run(p, algo, budget, seed=5, **opts)
    parallel.close(p)
    assert par.n_calls <= budget and par.n_evals == serial.n_evals
    assert all(np.array_equal(a.u, b.u) and np.array_equal(a.f, b.f)
               for a, b in zip(serial.evaluations, par.evaluations))
