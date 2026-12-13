"""NSGA-II: variation operators, selection machinery and benchmark performance."""
import math

import numpy as np
import pytest
from scipy import stats

from motorlab.opt import benchmarks as B
from motorlab.opt.optimizers import run
from motorlab.opt.optimizers.nsga2 import (_survive, _tournament_parents, default_pop_size,
                                           nsga2, polynomial_mutation, sbx_crossover)
from motorlab.opt.pareto import hypervolume, igd, igd_plus, pareto_mask
from motorlab.opt.problem import Constraint, EvaluationError, Objective, Problem
from motorlab.opt.space import Choice, Integer, Real, Space


def front_of(result):
    """Feasible non-dominated objective vectors of a run (fast path, same set as .pareto)."""
    F = np.array([e.f for e in result.evaluations if e.feasible])
    return F[pareto_mask(F)] if len(F) else F.reshape(0, result.problem.n_obj)


# ---------------------------------------------------------------------------
# simulated binary crossover
# ---------------------------------------------------------------------------
def test_sbx_unbounded_preserves_the_mean_exactly():
    rng = np.random.default_rng(0)
    P1, P2 = rng.random((2000, 6)), rng.random((2000, 6))
    C1, C2 = sbx_crossover(P1, P2, rng, eta=5.0, bounded=False)
    assert np.allclose(C1 + C2, P1 + P2, rtol=0, atol=1e-13)
    assert not np.allclose(C1, P1)
    # children of the unbounded operator may leave the box; the bounded ones may not
    assert C1.min() < 0 or C2.max() > 1


@pytest.mark.parametrize("eta", [0.0, 2.0, 15.0, 40.0])
def test_sbx_bounded_children_stay_in_bounds(eta):
    rng = np.random.default_rng(1)
    P1, P2 = rng.random((4000, 5)), rng.random((4000, 5))
    P1[:500], P2[500:1000] = 0.0, 1.0                 # parents on the boundary
    P1[1000:1200] = P2[1000:1200]                     # identical parents
    C1, C2 = sbx_crossover(P1, P2, rng, eta=eta)
    for C in (C1, C2):
        assert C.min() >= 0.0 and C.max() <= 1.0 and np.isfinite(C).all()
    assert np.array_equal(C1[1000:1200], P1[1000:1200])
    assert np.array_equal(C2[1000:1200], P2[1000:1200])
    # other bounds
    lo, hi = -3.0, 7.0
    Q1, Q2 = lo + 10 * rng.random((2000, 3)), lo + 10 * rng.random((2000, 3))
    D1, D2 = sbx_crossover(Q1, Q2, rng, eta=eta, lo=lo, hi=hi)
    assert min(D1.min(), D2.min()) >= lo and max(D1.max(), D2.max()) <= hi


def test_sbx_bounded_mean_preservation():
    rng = np.random.default_rng(2)
    n = 200_000
    # parents symmetric about the centre of the box: both truncations coincide -> exact
    h = 0.05 + 0.4 * rng.random((n, 1))
    C1, C2 = sbx_crossover(0.5 - h, 0.5 + h, rng, eta=3.0)
    assert np.allclose(C1 + C2, 1.0, atol=1e-13)
    # general parents: the population mean is preserved statistically
    P1, P2 = 0.2 + 0.6 * rng.random((n, 1)), 0.2 + 0.6 * rng.random((n, 1))
    C1, C2 = sbx_crossover(P1, P2, rng, eta=15.0)
    parents, children = np.concatenate([P1, P2]), np.concatenate([C1, C2])
    se = children.std() / math.sqrt(children.size)
    assert abs(children.mean() - parents.mean()) < 5 * se
    assert np.allclose((C1 + C2).mean(), (P1 + P2).mean(), atol=2e-3)


@pytest.mark.parametrize("eta", [1.0, 5.0, 15.0])
def test_sbx_spread_factor_follows_the_published_distribution(eta):
    """beta = |c2 - c1| / |p2 - p1| has CDF 0.5 beta^(eta+1) (beta <= 1), 1 - 0.5 beta^-(eta+1)."""
    rng = np.random.default_rng(3)
    n = 40_000
    P1, P2 = np.full((n, 1), 0.3), np.full((n, 1), 0.7)
    C1, C2 = sbx_crossover(P1, P2, rng, eta=eta, prob_var=1.0, bounded=False)
    beta = np.abs(C2 - C1).ravel() / 0.4

    def cdf(b):
        b = np.asarray(b, dtype=float)
        return np.where(b <= 1, 0.5 * b ** (eta + 1), 1 - 0.5 * np.maximum(b, 1e-300) ** -(eta + 1))

    assert stats.kstest(beta, cdf).pvalue > 1e-3
    assert abs(np.mean(beta <= 1) - 0.5) < 4 * 0.5 / math.sqrt(n)     # contracting half the time
    # the children are swapped with probability 1/2
    assert abs(np.mean(C1 < C2) - 0.5) < 4 * 0.5 / math.sqrt(n)


def test_sbx_bounded_spread_is_the_truncated_distribution():
    """Lower child of parents y1 < y2: beta_q has CDF b^(eta+1)/alpha up to 1 and
    (2 - b^-(eta+1))/alpha up to beta_max = 1 + 2 (y1 - lo)/(y2 - y1), alpha = 2 - beta_max^-(eta+1)."""
    rng = np.random.default_rng(4)
    n, eta, y1, y2 = 40_000, 2.0, 0.1, 0.5
    C1, C2 = sbx_crossover(np.full((n, 1), y1), np.full((n, 1), y2), rng, eta=eta, prob_var=1.0)
    lower = np.minimum(C1, C2).ravel()
    bq = ((y1 + y2) - 2 * lower) / (y2 - y1)
    bmax = 1 + 2 * y1 / (y2 - y1)
    alpha = 2 - bmax ** -(eta + 1)
    assert bq.max() <= bmax + 1e-12

    def cdf(b):
        b = np.clip(np.asarray(b, dtype=float), 1e-300, bmax)
        return np.where(b <= 1, b ** (eta + 1) / alpha, (2 - b ** -(eta + 1)) / alpha)

    assert stats.kstest(bq, cdf).pvalue > 1e-3


def test_sbx_spread_decreases_with_eta_and_respects_prob_var():
    rng = np.random.default_rng(5)
    P1, P2 = np.full((30_000, 1), 0.4), np.full((30_000, 1), 0.6)
    spread = []
    for eta in (1.0, 5.0, 20.0, 80.0):
        C1, _ = sbx_crossover(P1, P2, rng, eta=eta, prob_var=1.0)
        spread.append(np.mean(np.minimum(np.abs(C1 - 0.4), np.abs(C1 - 0.6))))
    assert np.all(np.diff(spread) < 0) and spread[-1] < 0.1 * spread[0]
    C1, C2 = sbx_crossover(P1, P2, rng, prob_var=0.0)
    assert np.array_equal(C1, P1) and np.array_equal(C2, P2)
    C1, _ = sbx_crossover(P1, P2, rng, prob_var=0.5)
    assert abs(np.mean(C1 != P1) - 0.5) < 0.02
    with pytest.raises(ValueError):
        sbx_crossover(P1, P2[:5], rng)


# ---------------------------------------------------------------------------
# polynomial mutation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("eta", [0.0, 5.0, 20.0, 100.0])
def test_polynomial_mutation_stays_in_bounds(eta):
    rng = np.random.default_rng(6)
    X = rng.random((5000, 4))
    X[:300], X[300:600] = 0.0, 1.0
    Y, mask = polynomial_mutation(X, rng, eta=eta, prob=1.0, return_mask=True)
    assert mask.all() and Y.min() >= 0.0 and Y.max() <= 1.0 and np.isfinite(Y).all()
    assert np.all(Y[:300] >= 0.0) and np.all(Y[300:600] <= 1.0)
    Z = polynomial_mutation(-2 + 5 * X, rng, eta=eta, prob=1.0, lo=-2.0, hi=3.0)
    assert Z.min() >= -2.0 and Z.max() <= 3.0


def test_polynomial_mutation_probability():
    rng = np.random.default_rng(7)
    X = rng.random((20_000, 8))
    Y, mask = polynomial_mutation(X, rng, return_mask=True)          # default 1/d
    assert abs(mask.mean() - 1 / 8) < 4 * math.sqrt(0.125 * 0.875 / mask.size)
    assert np.array_equal(Y[~mask], X[~mask])
    assert np.all(Y[mask] != X[mask])
    assert np.array_equal(polynomial_mutation(X, rng, prob=0.0), X)


@pytest.mark.parametrize("y", [0.5, 0.3, 0.05])
def test_polynomial_mutation_follows_the_published_distribution(y):
    """Invert the formulas: for dq < 0, r = [(1+dq)^e - (1-d1)^e] / (2 [1 - (1-d1)^e]);
    for dq >= 0, r = [2 - (1-d2)^e - (1-dq)^e] / (2 [1 - (1-d2)^e]) with e = eta + 1."""
    rng = np.random.default_rng(8)
    n, eta = 40_000, 6.0
    e = eta + 1
    dq = polynomial_mutation(np.full((n, 1), y), rng, eta=eta, prob=1.0).ravel() - y
    a, b = (1 - y) ** e, y ** e          # (1 - d1)^e and (1 - d2)^e on the unit interval

    def cdf(t):
        t = np.clip(np.asarray(t, dtype=float), -y, 1 - y)
        return np.where(t < 0, ((1 + t) ** e - a) / (2 * (1 - a)),
                        (2 - b - (1 - t) ** e) / (2 * (1 - b)))

    assert stats.kstest(dq, cdf).pvalue > 1e-3
    assert abs(np.mean(dq < 0) - 0.5) < 4 * 0.5 / math.sqrt(n)        # symmetric in probability
    if y == 0.5:
        assert abs(dq.mean()) < 5 * dq.std() / math.sqrt(n)           # and in value at the centre


def test_polynomial_mutation_spread_decreases_with_eta():
    rng = np.random.default_rng(9)
    X = np.full((30_000, 1), 0.5)
    step = [np.mean(np.abs(polynomial_mutation(X, rng, eta=eta, prob=1.0) - 0.5))
            for eta in (1.0, 5.0, 20.0, 100.0)]
    assert np.all(np.diff(step) < 0)
    # E|dq| at the centre of the box, from the density: 0.5/(eta+2) * (1 - 0.5^(eta+1)) / ... ~ 1/(eta+2)
    # for large eta the truncation is negligible and E|dq| -> 1/(eta+2)
    assert step[-1] == pytest.approx(1 / 102, rel=0.03)


# ---------------------------------------------------------------------------
# selection machinery
# ---------------------------------------------------------------------------
def _evaluated(problem, U):
    return problem.evaluate_batch(np.asarray(U, dtype=float))


def test_environmental_selection_prefers_fronts_then_crowding():
    p = Problem(Space([Real("a", 0, 1), Real("b", 0, 1)]), [Objective("a"), Objective("b")],
                fn=lambda d: {"a": d["a"], "b": d["b"]})
    front = [[0.0, 1.0], [0.1, 0.9], [0.12, 0.88], [0.5, 0.5], [1.0, 0.0]]
    dominated = [[0.6, 0.6], [0.9, 0.9]]
    evals = _evaluated(p, front + dominated)
    pop = _survive(evals, 6)
    assert [e.index for e in pop.evals[:5]] == [0, 1, 2, 3, 4] and pop.evals[5].index == 5
    assert pop.rank.tolist() == [0, 0, 0, 0, 0, 1]
    # truncating the first front removes the most crowded interior point, keeps the extremes
    pop = _survive(evals, 4)
    kept = sorted(e.index for e in pop.evals)
    assert 0 in kept and 4 in kept and 3 in kept and len(kept) == 4
    assert (1 in kept) != (2 in kept)
    assert np.all(pop.rank == 0)


def test_environmental_selection_uses_constrained_domination():
    def fn(d):
        if d["x"] > 0.95:
            raise EvaluationError("no geometry")
        return {"f1": d["x"], "f2": 1 - d["x"], "c": d["x"]}
    p = Problem(Space([Real("x", 0, 1)]), [Objective("f1"), Objective("f2")],
                [Constraint("c", ">=", 0.5)], fn=fn)
    evals = _evaluated(p, [[0.1], [0.4], [0.6], [0.8], [0.99], [0.97]])
    pop = _survive(evals, 6)
    order = [e.index for e in pop.evals]
    assert set(order[:2]) == {2, 3}                 # feasible first
    assert order[2:4] == [1, 0]                     # then by increasing violation
    assert set(order[4:]) == {4, 5}                 # failed designs last
    assert pop.rank.tolist() == [0, 0, 1, 2, 3, 3]
    assert [e.index for e in _survive(evals, 3).evals][2] == 1


def test_tournament_favours_rank_then_crowding():
    class Pop:
        evals = list(range(8))
        rank = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        crowd = np.array([np.inf, 1.0, 0.5, 0.2, 1.0, 1.0, 0.3, 0.1])
    rng = np.random.default_rng(0)
    wins = np.bincount(_tournament_parents(Pop, 40_000, rng), minlength=8) / 40_000
    # each member meets a uniformly random *other* member: P(win) = (#members it beats)/7 * 2/8,
    # with ties (4 vs 5) split evenly
    beats = np.array([7, 6, 5, 4, 2.5, 2.5, 1, 0])
    assert np.allclose(wins, beats / 7 * 2 / 8, atol=0.01)


def test_default_pop_size():
    assert default_pop_size(8000, 12, 2) == 100
    assert default_pop_size(8000, 7, 3) == 120
    assert default_pop_size(400, 12, 2) == 20                # ~20 generations in the budget
    assert default_pop_size(5000, 3, 1) == 32 and default_pop_size(5000, 30, 1) == 60
    for budget in (1, 2, 5, 50, 333, 10_000):
        for dim in (1, 4, 40):
            for m in (1, 2, 3, 5):
                n = default_pop_size(budget, dim, m)
                assert 2 <= n <= max(budget, 2) and n <= 200


# ---------------------------------------------------------------------------
# benchmark performance
# ---------------------------------------------------------------------------
# name: (budget, min HV / hv_opt, max IGD, max IGD+).  Measured over seeds 0-9 with these
# budgets (worst case): zdt1 0.9941 / 3.0e-3, zdt2 0.9957 / 1.4e-3, zdt3 0.9987 / 1.1e-3,
# dtlz2 0.9667 / 1.8e-2, bnh 0.9989 / 0.105 (objective scale ~140 x 50), constr_ex 0.9887 / 3.5e-2.
TARGETS = {
    "zdt1": (8000, 0.990, 5e-3, 5e-3),
    "zdt2": (12000, 0.990, 4e-3, 4e-3),
    "zdt3": (12000, 0.995, 4e-3, 3e-3),
    "dtlz2": (8000, 0.955, 3e-2, 2e-2),
    "bnh": (3000, 0.998, 0.2, 0.08),
    "constr_ex": (4000, 0.980, 6e-2, 1e-2),
}


@pytest.mark.parametrize("name", sorted(TARGETS))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_nsga2_reaches_the_true_front(name, seed):
    budget, hv_min, igd_max, igdp_max = TARGETS[name]
    p = B.get(name)
    r = run(p, "nsga2", budget, seed=seed)
    assert r.algorithm == "nsga2" and r.n_calls <= budget and r.n_evals == r.n_calls == budget
    F = front_of(r)
    Z = p.pareto_front(500)
    ratio = hypervolume(F, p.hv_ref) / p.hv_opt
    assert hv_min <= ratio <= 1.0 + 1e-9, ratio
    assert igd(F, Z) <= igd_max
    assert igd_plus(F, Z) <= igdp_max
    # nothing the optimizer found may lie beyond the true front
    assert not np.any(np.all(F[:, None, :] < Z[None, :, :] - 1e-6, axis=2))


@pytest.mark.parametrize("name", sorted(TARGETS))
def test_nsga2_beats_random_search_at_equal_budget(name):
    budget = min(TARGETS[name][0], 4000)
    hv, dist = {}, {}
    for alg in ("nsga2", "random"):
        p = B.get(name)
        r = run(p, alg, budget, seed=11)
        assert r.n_calls <= budget
        F = front_of(r)
        hv[alg] = hypervolume(F, p.hv_ref)
        dist[alg] = igd_plus(F, p.pareto_front(500))
    assert hv["nsga2"] > hv["random"]
    assert dist["nsga2"] < dist["random"]


@pytest.mark.parametrize("name", ["bnh", "constr_ex"])
def test_returned_pareto_set_is_feasible_and_non_dominated(name):
    p = B.get(name)
    r = run(p, "nsga2", 1500, seed=4)
    par = r.pareto
    assert len(par) > 50
    assert all(e.feasible and not e.failed and e.cv <= 1e-8 and np.all(e.g <= 1e-9) for e in par)
    F = np.array([e.f for e in par])
    assert pareto_mask(F).all()
    assert np.allclose(np.sort(F, axis=0), np.sort(front_of(r), axis=0))
    # the run did visit infeasible designs, so the filter was actually exercised
    assert r.n_feasible < r.n_evals
    # constraints of the original problem hold for the decoded designs
    for e in par[:: max(1, len(par) // 25)]:
        x1, x2 = e.design["x1"], e.design["x2"]
        if name == "bnh":
            assert (x1 - 5) ** 2 + x2 ** 2 <= 25 + 1e-9 and (x1 - 8) ** 2 + (x2 + 3) ** 2 >= 7.7 - 1e-9
        else:
            assert x2 + 9 * x1 >= 6 - 1e-9 and -x2 + 9 * x1 >= 1 - 1e-9


def test_trace_and_hypervolume_history():
    p = B.zdt1()
    r = run(p, "nsga2", 3000, seed=0, pop_size=60, hv_ref=p.hv_ref)
    t = r.trace
    assert [e["generation"] for e in t] == list(range(len(t))) and len(t) == 50
    assert t[0]["n_evals"] == 60 and t[-1]["n_evals"] == 3000
    assert all(b["n_evals"] - a["n_evals"] == 60 for a, b in zip(t, t[1:]))
    assert all(e["n_feasible"] == 60 and 1 <= e["front_size"] <= 60 for e in t)
    hv = np.array([e["hv"] for e in t])
    assert np.all((hv >= 0) & (hv <= p.hv_opt))
    assert hv[-1] > 0.9 * p.hv_opt > hv[0]
    # elitism: the population's hypervolume is nearly monotone (crowding truncation may cost
    # a little once the first front overflows the population)
    assert np.all(np.diff(hv) > -0.01 * p.hv_opt)
    # before the first front overflows the population, elitism makes it exactly monotone
    k = next(i for i, e in enumerate(t) if e["front_size"] == 60)
    assert np.all(np.diff(hv[:k]) >= -1e-12)
    # the archive returned as Result.pareto is at least as good as the final population
    assert hypervolume(front_of(r), p.hv_ref) >= hv[-1] - 1e-12
    assert r.options["pop_size"] == 60 and r.options["hv_ref"] == [1.1, 1.1]
    assert "hv" not in run(B.zdt1(), "nsga2", 200, seed=0).trace[0]


# ---------------------------------------------------------------------------
# contract: determinism, budget, options, callback, seeding
# ---------------------------------------------------------------------------
def test_determinism():
    runs = [run(B.zdt3(), "nsga2", 1500, seed=s) for s in (5, 5, 6)]
    U = [np.array([e.u for e in r.evaluations]) for r in runs]
    assert np.array_equal(U[0], U[1]) and not np.array_equal(U[0], U[2])
    assert runs[0].trace == runs[1].trace
    a = run(B.mixed_integer_quadratic(), "nsga2", 400, seed=3)
    b = run(B.mixed_integer_quadratic(), "nsga2", 400, seed=3)
    assert [e.design for e in a.evaluations] == [e.design for e in b.evaluations]
    # a Generator is accepted as seed
    c = nsga2(B.zdt3(), 300, seed=np.random.default_rng(5))
    d = nsga2(B.zdt3(), 300, seed=np.random.default_rng(5))
    assert [e.design for e in c.evaluations] == [e.design for e in d.evaluations]


@pytest.mark.parametrize("budget", [0, 1, 2, 3, 7, 37, 101, 250])
def test_budget_is_respected(budget):
    for name in ("zdt1", "constr_ex", "mixed_integer_quadratic", "dtlz2"):
        p = B.get(name)
        r = run(p, "nsga2", budget, seed=1)
        assert r.n_calls == p.n_calls <= budget
        assert r.n_calls == budget                   # continuous variable present: no stalling
        assert r.n_evals == budget == len({e.index for e in r.evaluations})
    p = B.zdt1()
    r = run(p, "nsga2", budget, seed=1, pop_size=64)       # population larger than the budget
    assert r.n_calls == budget


def test_unknown_and_invalid_options():
    with pytest.raises(TypeError):
        run(B.zdt1(), "nsga2", 50, popsize=20)
    with pytest.raises(TypeError):
        nsga2(B.zdt1(), 50, 0, None, eta=3)
    for bad in (dict(pop_size=1), dict(p_c=1.5), dict(p_m=-0.1), dict(hv_ref=[1.0]),
                dict(initial=[[0.5, 0.5]]), dict(initial=[[2.0] * 12]),
                dict(initial=[{"x1": 0.5}])):
        with pytest.raises(ValueError):
            run(B.zdt1(), "nsga2", 50, **bad)


def test_callback_stops_the_run():
    seen = []

    def cb(evals):
        seen.append(len(evals))
        return len(evals) >= 130

    r = run(B.zdt1(), "nsga2", 2000, seed=0, callback=cb)
    assert r.n_evals == 130 and seen == list(range(1, 131))
    assert r.message == "stopped by callback"
    assert run(B.zdt1(), "nsga2", 200, seed=0).message == "budget exhausted"


def test_initial_designs_seed_the_population():
    p = B.zdt1()
    # points of the true Pareto set (x2..xn = 0), as design dicts and as unit vectors
    xs = np.linspace(0, 1, 16)
    designs = [dict({f"x{i + 1}": 0.0 for i in range(12)}, x1=float(x)) for x in xs[:8]]
    vectors = [np.concatenate([[x], np.zeros(11)]) for x in xs[8:]]
    r = run(p, "nsga2", 400, seed=0, pop_size=40, initial=designs + vectors)
    assert r.options["n_initial"] == 16
    assert [e.design["x1"] for e in r.evaluations[:16]] == pytest.approx(xs.tolist())
    seeded = hypervolume(front_of(r), p.hv_ref) / p.hv_opt
    q = B.zdt1()
    plain = hypervolume(front_of(run(q, "nsga2", 400, seed=0, pop_size=40)), q.hv_ref) / q.hv_opt
    assert seeded > 0.95 > plain
    # the seeds are optimal, so they (or equally good designs) survive in the final front
    assert seeded >= hypervolume(np.column_stack([xs, 1 - np.sqrt(xs)]), p.hv_ref) / p.hv_opt - 1e-12
    # duplicates in ``initial`` are evaluated once; more seeds than pop_size are all evaluated
    r2 = run(B.zdt1(), "nsga2", 100, seed=0, pop_size=8, initial=designs + designs + vectors)
    assert r2.options["n_initial"] == 16 and r2.n_calls == 100 and r2.n_evals == 100


def test_initial_designs_already_in_the_problem_cache_belong_to_the_run():
    p = B.bnh()
    first = run(p, "nsga2", 300, seed=0)
    best = [e.design for e in first.pareto[:10]]
    n_before = p.n_evals
    second = run(p, "nsga2", 200, seed=1, initial=best)
    assert second.n_calls == 200 and p.n_evals <= n_before + 200
    idx = {e.index for e in second.evaluations}
    assert {e.index for e in first.pareto[:10]} <= idx
    assert len(idx) == len(second.evaluations)


# ---------------------------------------------------------------------------
# single objective, discrete variables, failures
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_mixed_integer_single_objective_finds_the_optimum(seed):
    p = B.mixed_integer_quadratic()
    r = run(p, "nsga2", 1000, seed=seed)
    best = r.best
    assert best.feasible and best.design["n1"] == 6 and best.design["n2"] == -4
    assert best.f[0] == pytest.approx(p.f_opt, abs=1e-4)       # measured: < 2e-5 over 10 seeds
    assert best.design["x"] == pytest.approx(0.3, abs=1e-2)
    assert r.n_calls == r.n_evals == 1000                      # no budget spent on duplicates
    assert len({tuple(e.u.tolist()) for e in r.evaluations}) == 1000
    # single objective: the "front" is one design, and the best-so-far never gets worse
    assert all(e["front_size"] >= 1 for e in r.trace)
    best_f = [e["best_f"] for e in r.trace if e["best_f"] is not None]
    assert np.all(np.diff(best_f) <= 1e-15)
    assert r.summary()["pareto"] is None


@pytest.mark.parametrize("name,budget,tol", [("sphere", 3000, 5e-3), ("rosenbrock_disk", 3000, 2e-2),
                                             ("rastrigin", 4000, 0.2)])
def test_single_objective_continuous(name, budget, tol):
    # measured worst case over 10 seeds: sphere 1.1e-3, rosenbrock_disk 6.5e-3, rastrigin 0.03
    p = B.get(name)
    r = run(p, "nsga2", budget, seed=2)
    assert r.best.feasible and 0 <= r.best.f[0] - p.f_opt < tol
    q = B.get(name)
    assert r.best.f[0] < run(q, "random", budget, seed=2).best.f[0]


def test_all_discrete_space_is_enumerated_without_wasting_budget():
    space = Space([Integer("a", 0, 5), Choice("w", (0.2, 0.25, 0.315, 0.4, 0.5)), Integer("k", 1, 2)])

    def fn(d):
        return {"f1": (d["a"] - 4) ** 2 + 10 * abs(d["w"] - 0.315), "f2": d["a"] + d["k"] + d["w"]}
    p = Problem(space, [Objective("f1"), Objective("f2")], fn=fn)
    r = run(p, "nsga2", 500, seed=0, pop_size=12)
    # 6 * 5 * 2 = 60 designs in total: every one is evaluated exactly once, then the run stops
    assert r.n_evals == 60 and r.n_calls == 60 and p.n_calls == 60
    assert "exhausted" in r.message
    brute = Problem(space, [Objective("f1"), Objective("f2")], fn=fn)
    grid = [brute.evaluate({"a": a, "w": w, "k": k}) for a in range(6)
            for w in space["w"].values for k in (1, 2)]
    F_true = np.array([e.f for e in grid])
    F_true = F_true[pareto_mask(F_true)]
    assert np.allclose(np.sort(front_of(r), axis=0), np.sort(F_true, axis=0))
    # with a small budget no evaluation is a repeat either
    q = Problem(space, [Objective("f1"), Objective("f2")], fn=fn)
    r = run(q, "nsga2", 40, seed=1, pop_size=12)
    assert r.n_calls == r.n_evals == 40 == len({tuple(sorted(e.design.items())) for e in r.evaluations})


def test_mutation_moves_discrete_variables_to_neighbouring_levels():
    # one integer with many levels: SBX on identical parents cannot create new levels, so the
    # optimum 37 is only reachable through mutation steps to neighbouring bins
    space = Space([Integer("n", 0, 99)])
    p = Problem(space, [Objective("f")], fn=lambda d: {"f": float((d["n"] - 37) ** 2)})
    r = run(p, "nsga2", 60, seed=0, pop_size=4, p_c=0.0, initial=[{"n": 80}, {"n": 81}])
    assert r.n_evals == r.n_calls == 60
    assert r.best.design["n"] == 37 or abs(r.best.design["n"] - 37) <= 2
    levels = sorted({e.design["n"] for e in r.evaluations})
    assert len(levels) == 60


def test_failed_evaluations_are_tolerated():
    def fn(d):
        x, y = d["x"], d["y"]
        if (x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.04:
            raise EvaluationError("geometry does not close")
        if x > 0.9:
            return {"f1": float("nan"), "f2": 0.0, "c": 1.0}
        return {"f1": x, "f2": (1 + y) * (1 - math.sqrt(x / (1 + y))), "c": x + y}
    p = Problem(Space([Real("x", 0, 1), Real("y", 0, 1)]), [Objective("f1"), Objective("f2")],
                [Constraint("c", ">=", 0.2)], fn=fn)
    r = run(p, "nsga2", 1500, seed=0, hv_ref=[1.1, 1.1])
    n_failed = sum(e.failed for e in r.evaluations)
    assert 0 < n_failed < 0.5 * r.n_evals and r.n_calls == 1500
    par = r.pareto
    assert len(par) > 30 and all(e.feasible and not e.failed and np.isfinite(e.f).all() for e in par)
    assert all(np.isfinite(e["hv"]) for e in r.trace)
    assert r.trace[-1]["n_feasible"] == r.options["pop_size"]
    # f2 decreases with y at fixed x, so the Pareto set is the lower edge of the feasible
    # region: y = max(0.2 - x, 0) (constraint active for x < 0.2), for x in [0, 0.9]
    X = np.array([[e.design["x"], e.design["y"]] for e in par])
    assert np.mean(np.abs(X[:, 1] - np.maximum(0.2 - X[:, 0], 0.0)) < 0.01) > 0.9
    assert X[:, 0].min() < 0.01 and X[:, 0].max() == pytest.approx(0.9, abs=0.01)
    F = np.array([e.f for e in par])
    on_axis = X[:, 0] >= 0.2
    assert np.mean(np.abs(F[on_axis, 1] - (1 - np.sqrt(F[on_axis, 0]))) < 0.02) > 0.9


def test_everything_fails_gracefully():
    def fn(d):
        raise EvaluationError("never works")
    p = Problem(Space([Real("x", 0, 1), Real("y", 0, 1)]), [Objective("f1"), Objective("f2")], fn=fn)
    r = run(p, "nsga2", 120, seed=0, hv_ref=[1.0, 1.0])
    assert r.n_calls == 120 and r.pareto == [] and r.n_feasible == 0
    assert all(e["n_feasible"] == 0 and e["hv"] == 0.0 and e["best_f"] is None for e in r.trace)


def test_max_objective_and_feasibility_first_start():
    # maximise area subject to perimeter <= 4 and minimise aspect penalty; the initial sample is
    # mostly infeasible, so the first generations must be driven by the violation alone
    def fn(d):
        a, b = d["a"], d["b"]
        return {"area": a * b, "skew": abs(a - b), "perimeter": 2 * (a + b)}
    space = Space([Real("a", 0.1, 10), Real("b", 0.1, 10)])
    p = Problem(space, [Objective("area", "max"), Objective("skew")],
                [Constraint("perimeter", "<=", 4.0)], fn=fn)
    r = run(p, "nsga2", 2000, seed=0)
    assert r.trace[0]["n_feasible"] < 0.2 * r.options["pop_size"]
    assert r.trace[-1]["n_feasible"] == r.options["pop_size"]
    best = min(r.pareto, key=lambda e: e.f[0])
    # the square a = b = 1 maximises the area (1) with zero skew: a single ideal point
    # (area >= 0.99 with a + b <= 2 implies |a - b| <= 0.2)
    assert 0.99 <= best.metrics["area"] <= 1.0
    assert best.metrics["skew"] <= 0.2 and best.metrics["perimeter"] <= 4.0
    assert best.f[0] == -best.metrics["area"]                 # "max" objectives are negated
