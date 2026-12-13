"""Pareto tools: sorting, crowding, exact hypervolume, IGD, knee point."""
import itertools
import math

import numpy as np
import pytest
from scipy import integrate

from motorlab.opt import benchmarks as B
from motorlab.opt.pareto import (constrained_dominates, crowding_distance, domination_matrix,
                                 fast_non_dominated_sort, hypervolume, igd, igd_plus,
                                 knee_point, non_dominated_ranks, pareto_mask)
from motorlab.opt.problem import dominates, nondominated_mask


# ---------------------------------------------------------------------------
# independent reference implementations
# ---------------------------------------------------------------------------
def brute_force_ranks(F, cv=None, feasible=None):
    """Peel fronts one by one using the scalar definition of (constrained) domination."""
    n = len(F)
    cv = np.zeros(n) if cv is None else cv
    feasible = (cv <= 0) if feasible is None else feasible

    def dom(i, j):
        if feasible[i] != feasible[j]:
            return bool(feasible[i])
        if not feasible[i]:
            return cv[i] < cv[j]
        return dominates(F[i], F[j])

    rank = np.full(n, -1)
    left = set(range(n))
    k = 0
    while left:
        front = [j for j in left if not any(dom(i, j) for i in left if i != j)]
        assert front
        rank[front] = k
        left -= set(front)
        k += 1
    return rank


def hv_inclusion_exclusion(F, ref):
    """vol(union of boxes) = sum over non-empty subsets S of (-1)^(|S|+1) vol(intersection)."""
    F = np.asarray(F, dtype=float)
    ref = np.asarray(ref, dtype=float)
    F = F[np.all(F < ref, axis=1)]
    total = 0.0
    for k in range(1, len(F) + 1):
        for S in itertools.combinations(range(len(F)), k):
            total += (-1) ** (k + 1) * np.prod(ref - F[list(S)].max(axis=0))
    return total


def hv_monte_carlo(F, ref, n, seed):
    """Estimate and its standard error by uniform sampling of the box [min F, ref]."""
    F = np.asarray(F, dtype=float)
    ref = np.asarray(ref, dtype=float)
    lo = F.min(axis=0)
    X = lo + np.random.default_rng(seed).random((n, F.shape[1])) * (ref - lo)
    hit = np.zeros(n, dtype=bool)
    for p in F:
        hit |= np.all(X >= p, axis=1)
    box = np.prod(ref - lo)
    frac = hit.mean()
    return box * frac, box * math.sqrt(frac * (1 - frac) / n)


def sphere_points(n, m, seed):
    v = np.abs(np.random.default_rng(seed).normal(size=(n, m)))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# domination and sorting
# ---------------------------------------------------------------------------
def test_constrained_domination_rules():
    a, b = [1.0, 1.0], [2.0, 2.0]
    assert constrained_dominates(a, b) and not constrained_dominates(b, a)
    assert not constrained_dominates(a, a)                       # equal: no domination
    assert not constrained_dominates([1, 3], [3, 1]) and not constrained_dominates([3, 1], [1, 3])
    # feasible beats infeasible whatever the objectives
    assert constrained_dominates(b, a, 0.0, 0.5) and not constrained_dominates(a, b, 0.5, 0.0)
    # both infeasible: smaller violation wins, objectives are irrelevant
    assert constrained_dominates(b, a, 0.1, 0.5) and not constrained_dominates(a, b, 0.5, 0.1)
    assert not constrained_dominates(a, b, 0.5, 0.5)
    # failed designs (cv = inf, f = inf) are dominated by anything finite, never by each other
    bad = [np.inf, np.inf]
    assert constrained_dominates(a, bad, 3.0, np.inf)
    assert not constrained_dominates(bad, bad, np.inf, np.inf)
    # explicit feasibility flags override cv (problem with a feasibility tolerance)
    assert constrained_dominates(a, b, 1e-9, 1e-9, feasible_a=True, feasible_b=True)
    assert constrained_dominates(b, a, 1e-9, 0.0, feasible_a=True, feasible_b=False)


@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("ties", [False, True])
def test_non_dominated_sort_matches_brute_force(m, ties):
    rng = np.random.default_rng(100 * m + ties)
    for n in (1, 2, 7, 40, 90):
        F = rng.integers(0, 6, size=(n, m)).astype(float) if ties else rng.random((n, m))
        expected = brute_force_ranks(F)
        fronts = fast_non_dominated_sort(F)
        assert sorted(np.concatenate(fronts).tolist()) == list(range(n))     # a partition
        assert all(np.all(np.diff(f) > 0) for f in fronts)                   # ascending indices
        got = non_dominated_ranks(F)
        assert np.array_equal(got, expected)
        for k, front in enumerate(fronts):
            assert np.all(expected[front] == k)
        # the first front is the non-dominated set of the core helper (which drops duplicates)
        first = set(fronts[0].tolist())
        assert set(np.flatnonzero(nondominated_mask(F)).tolist()) <= first


def test_constrained_sort_matches_brute_force_and_orders_feasible_first():
    rng = np.random.default_rng(7)
    for trial in range(6):
        n = 60
        F = rng.integers(0, 8, size=(n, 3)).astype(float)
        cv = np.where(rng.random(n) < 0.5, 0.0, rng.integers(1, 5, size=n) * 0.25)
        cv[rng.random(n) < 0.1] = np.inf                 # failed evaluations
        F[np.isinf(cv)] = np.inf
        rank = non_dominated_ranks(F, cv)
        assert np.array_equal(rank, brute_force_ranks(F, cv))
        feas = cv <= 0
        assert rank[feas].max() < rank[~feas].min()
        # infeasible designs are layered by violation: rank is a monotone function of cv
        order = np.argsort(cv[~feas], kind="stable")
        assert np.all(np.diff(rank[~feas][order]) >= 0)
        for c in np.unique(cv[~feas]):
            assert len(set(rank[cv == c].tolist())) == 1
        # all failed designs share the last front
        if np.isinf(cv).any():
            assert np.all(rank[np.isinf(cv)] == rank.max())


def test_sort_with_explicit_feasibility_flags_and_matrix():
    F = np.array([[1.0, 1.0], [0.0, 0.0], [2.0, 2.0]])
    cv = np.array([1e-9, 0.3, 1e-9])
    # with a tolerance the first and third are feasible although cv > 0
    rank = non_dominated_ranks(F, cv, feasible=[True, False, True])
    assert rank.tolist() == [0, 2, 1]
    assert non_dominated_ranks(F, cv).tolist() == [0, 1, 0]      # all infeasible: cv only
    D = domination_matrix(F)
    assert D.tolist() == [[False, False, True], [True, False, True], [False, False, False]]
    assert fast_non_dominated_sort(np.empty((0, 2))) == []
    with pytest.raises(ValueError):
        fast_non_dominated_sort([[np.nan, 1.0]])


@pytest.mark.parametrize("m", [1, 2, 3, 5])
def test_pareto_mask_equals_core_reference(m):
    rng = np.random.default_rng(m)
    for n in (1, 2, 30, 300):
        for F in (rng.random((n, m)), rng.integers(0, 5, size=(n, m)).astype(float)):
            assert np.array_equal(pareto_mask(F), nondominated_mask(F))
    assert pareto_mask(np.empty((0, m))).shape == (0,)


# ---------------------------------------------------------------------------
# crowding distance
# ---------------------------------------------------------------------------
def test_crowding_distance_hand_computed():
    F = np.array([[0.0, 10.0], [2.0, 6.0], [5.0, 3.0], [9.0, 0.0]])
    d = crowding_distance(F)
    assert np.isinf(d[0]) and np.isinf(d[3])
    # point 1: (5 - 0)/9 + (10 - 3)/10 ; point 2: (9 - 2)/9 + (6 - 0)/10
    assert d[1] == pytest.approx(5 / 9 + 7 / 10, rel=1e-14)
    assert d[2] == pytest.approx(7 / 9 + 6 / 10, rel=1e-14)
    # independent of the order of the rows
    perm = np.array([2, 0, 3, 1])
    assert np.allclose(crowding_distance(F[perm])[np.argsort(perm)][1:3], d[1:3])
    # invariant to positive affine rescaling of the objectives
    assert np.allclose(crowding_distance(F * [3.0, 0.01] + [5.0, -2.0])[1:3], d[1:3])


def test_crowding_distance_edge_cases():
    assert np.all(np.isinf(crowding_distance(np.array([[1.0, 2.0]]))))
    assert np.all(np.isinf(crowding_distance(np.array([[1.0, 2.0], [2.0, 1.0]]))))
    assert crowding_distance(np.empty((0, 2))).shape == (0,)
    # a constant objective contributes nothing to interior points
    F = np.array([[0.0, 7.0], [1.0, 7.0], [4.0, 7.0]])
    d = crowding_distance(F)
    assert d[1] == pytest.approx(1.0)
    # equally spaced points on a line all have distance 2/(n-1) per objective
    t = np.linspace(0, 1, 11)
    d = crowding_distance(np.column_stack([t, 1 - t]))
    assert np.allclose(d[1:-1], 2 * 0.2)
    # non-finite values (failed designs) must not produce NaN
    d = crowding_distance(np.array([[0.0, 1.0], [np.inf, np.inf], [np.inf, np.inf], [1.0, 0.0]]))
    assert not np.isnan(d).any()


# ---------------------------------------------------------------------------
# hypervolume: analytic cases
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 6])
def test_hypervolume_single_box(m):
    rng = np.random.default_rng(m)
    p, r = rng.random(m), 1.0 + rng.random(m)
    for method in ("auto", "hso", "wfg"):
        assert hypervolume([p], r, method=method) == pytest.approx(np.prod(r - p), rel=1e-14)


@pytest.mark.parametrize("k", [1, 2, 5, 50])
def test_hypervolume_staircase(k):
    # points (i, k+1-i), i = 1..k, reference (k+1, k+1): rows of k, k-1, ..., 1 unit squares
    i = np.arange(1, k + 1)
    F = np.column_stack([i, k + 1 - i]).astype(float)
    assert hypervolume(F, [k + 1, k + 1]) == pytest.approx(k * (k + 1) / 2, rel=1e-14)
    # 3-D staircase: extrude along a third objective with two levels
    G = np.vstack([np.column_stack([F, np.full(k, 1.0)]),          # z in [1, 3]: full staircase
                   np.column_stack([F[:1] * 0 + 0.5, [0.0]])])     # box [0.5, k+1]^2 x [0, 3]
    full = (k + 0.5) ** 2
    expected = full * 3.0                                          # the big box covers everything
    assert hypervolume(G, [k + 1, k + 1, 3.0]) == pytest.approx(expected, rel=1e-13)
    H = np.column_stack([F, np.linspace(0.0, 1.0, k)])             # each step at its own height
    vol = hv_inclusion_exclusion(H, [k + 1, k + 1, 2.0]) if k <= 5 else None
    if vol is not None:
        assert hypervolume(H, [k + 1, k + 1, 2.0]) == pytest.approx(vol, rel=1e-13)


def test_hypervolume_three_boxes_by_hand():
    # union of [1,4]x[3,4], [2,4]x[2,4], [3,4]x[1,4], counted by vertical strips:
    # x in [1,2]: height 1; x in [2,3]: height 2; x in [3,4]: height 3  -> area 6
    assert hypervolume([[1, 3], [2, 2], [3, 1]], [4, 4]) == pytest.approx(6.0)
    # 3-D: two overlapping boxes, |A| + |B| - |A n B|
    a, b, r = np.array([0, 0, 2.0]), np.array([1, 1, 0.0]), np.array([3, 3, 3.0])
    expected = 9 * 1 + 4 * 3 - 4 * 1
    assert hypervolume([a, b], r) == pytest.approx(expected)
    assert hypervolume([a, b], r, method="wfg") == pytest.approx(expected)


def test_hypervolume_reference_point_handling():
    r = [1.0, 1.0]
    assert hypervolume(np.empty((0, 2)), r) == 0.0
    assert hypervolume([[1.0, 0.0]], r) == 0.0                     # on the boundary: zero width
    assert hypervolume([[2.0, 0.0], [0.0, 1.5], [3.0, 3.0]], r) == 0.0
    inside = [[0.25, 0.5], [0.5, 0.25]]
    base = hypervolume(inside, r)
    assert base == pytest.approx(0.75 * 0.5 + 0.5 * 0.25)
    # points beyond the reference point in any coordinate contribute nothing
    assert hypervolume(inside + [[-5.0, 1.0], [0.0, 1.2], [1.0001, -9.0]], r) == base
    r3 = [1.0, 1.0, 1.0]
    in3 = [[0.2, 0.5, 0.5], [0.5, 0.2, 0.6]]
    assert hypervolume(in3 + [[0.0, 0.0, 1.0], [-1.0, 2.0, 0.0]], r3) == hypervolume(in3, r3)
    with pytest.raises(ValueError):
        hypervolume(inside, [1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        hypervolume(inside, [1.0, np.inf])
    with pytest.raises(ValueError):
        hypervolume([[np.nan, 0.0]], r)
    with pytest.raises(ValueError):
        hypervolume(inside, r, method="magic")
    # 1-D: distance from the best point to the reference
    assert hypervolume([[3.0], [1.5], [7.0]], [5.0]) == pytest.approx(3.5)


@pytest.mark.parametrize("m", [2, 3, 4, 5])
def test_hypervolume_invariances(m):
    rng = np.random.default_rng(10 + m)
    n = 40 if m < 5 else 25
    F = sphere_points(n, m, m) * (0.6 + 0.4 * rng.random((n, 1)))   # several fronts
    ref = np.full(m, 1.1)
    hv = hypervolume(F, ref)
    front = F[pareto_mask(F)]
    assert len(front) < n
    assert hypervolume(front, ref) == pytest.approx(hv, rel=1e-12)   # dominated points
    assert hypervolume(np.vstack([F, F, F[:5]]), ref) == pytest.approx(hv, rel=1e-12)  # duplicates
    assert hypervolume(F[rng.permutation(n)], ref) == pytest.approx(hv, rel=1e-12)     # row order
    perm = rng.permutation(m)
    assert hypervolume(F[:, perm], ref[perm]) == pytest.approx(hv, rel=1e-12)   # objective order
    extra = front[:3] + 0.05                                         # explicitly dominated
    assert hypervolume(np.vstack([F, extra]), ref) == pytest.approx(hv, rel=1e-12)
    # scaling and translation: volume scales with the product of the factors
    a, b = 0.5 + rng.random(m), rng.normal(size=m)
    assert hypervolume(F * a + b, ref * a + b) == pytest.approx(hv * np.prod(a), rel=1e-11)
    # strict monotonicity: a new non-dominated point strictly increases the hypervolume
    better = front[0] - 0.01
    assert hypervolume(np.vstack([F, better]), ref) > hv
    # and removing a front point never increases it
    assert hypervolume(front[1:], ref) <= hv + 1e-15
    # bounded by the box of the ideal point
    assert hv < np.prod(ref - F.min(axis=0))


# ---------------------------------------------------------------------------
# hypervolume: cross-checks in 3-D and beyond
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("m", [2, 3, 4, 5])
def test_hypervolume_matches_inclusion_exclusion(m):
    rng = np.random.default_rng(20 + m)
    for trial in range(8):
        n = int(rng.integers(1, 10))
        F = rng.random((n, m))
        if trial % 2:
            F = np.round(F * 4) / 4                    # ties and duplicates
        ref = np.full(m, 1.0) if trial % 3 else 0.6 + 0.5 * rng.random(m)   # some points outside
        exact = hv_inclusion_exclusion(F, ref)
        for method in ("auto", "hso", "wfg"):
            assert hypervolume(F, ref, method=method) == pytest.approx(exact, rel=1e-11, abs=1e-13)


@pytest.mark.parametrize("m,n", [(3, 60), (4, 40)])
def test_hypervolume_matches_monte_carlo(m, n):
    F = sphere_points(n, m, 30 + m)
    ref = np.full(m, 1.1)
    hv = hypervolume(F, ref)
    est, se = hv_monte_carlo(F, ref, 400_000, seed=m)
    assert se < 2e-3
    assert abs(hv - est) < 4 * se
    assert hypervolume(F, ref, method="wfg") == pytest.approx(hv, rel=1e-11)
    assert hypervolume(F, ref, method="hso") == pytest.approx(hv, rel=1e-11)


def test_hso_and_wfg_agree_on_larger_sets():
    for m, n in ((3, 300), (4, 120), (5, 50), (6, 25)):
        F = sphere_points(n, m, m * n)
        ref = np.full(m, 1.05)
        assert hypervolume(F, ref, method="hso") == pytest.approx(
            hypervolume(F, ref, method="wfg"), rel=1e-11)


# ---------------------------------------------------------------------------
# hypervolume: true fronts of the benchmarks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["zdt1", "zdt2"])
def test_true_front_hypervolume_converges_to_analytic_value(name):
    p = B.get(name)
    ks = [100, 1000, 10_000, 100_000]
    err = [p.hv_opt - hypervolume(p.pareto_front(k), p.hv_ref) for k in ks]
    # a finite sample of the front always under-estimates, with first-order convergence
    assert all(e > 0 for e in err)
    for coarse, fine in zip(err, err[1:]):
        assert coarse / fine == pytest.approx(10.0, rel=0.08)
    assert err[-1] < 1e-5


def test_dtlz2_two_objective_front_converges():
    p = B.dtlz2(m=2)
    assert p.hv_opt == pytest.approx(1.21 - math.pi / 4)
    err = []
    for k in (100, 1000, 10_000):
        t = np.linspace(0, math.pi / 2, k)
        err.append(p.hv_opt - hypervolume(np.column_stack([np.cos(t), np.sin(t)]), p.hv_ref))
    assert all(e > 0 for e in err) and err[0] > 9 * err[1] > 81 * err[2] * 0.9
    assert err[-1] < 2e-4


def test_dtlz2_three_objective_front_converges():
    p = B.dtlz2()
    ratios = []
    for k in (8, 16, 32, 64):
        t = np.linspace(0, math.pi / 2, k)
        a, b = np.meshgrid(t, t)
        F = np.column_stack([(np.cos(a) * np.cos(b)).ravel(), (np.cos(a) * np.sin(b)).ravel(),
                             np.sin(a).ravel()])
        assert np.allclose(np.linalg.norm(F, axis=1), 1.0)
        ratios.append(hypervolume(F, p.hv_ref) / p.hv_opt)
    assert all(r < 1 for r in ratios) and np.all(np.diff(ratios) > 0)
    gaps = 1 - np.array(ratios)
    # first-order convergence in the grid spacing: the gap roughly halves when k doubles
    assert np.all(gaps[1:] / gaps[:-1] < 0.6)
    assert ratios[-1] > 0.985
    # the random sample used by the benchmark's pareto_front() is consistent with it
    assert 0.93 < hypervolume(p.pareto_front(400), p.hv_ref) / p.hv_opt < 1.0


def test_zdt3_reference_hypervolume():
    """benchmarks.zdt3().hv_opt against an independent, much denser evaluation.

    HV = integral over f1 in [0, 1.1] of (1.1 - m(f1)) with m the running minimum of
    f2(t) = 1 - sqrt(t) - t sin(10 pi t).  Left and right Riemann sums of the monotone
    integrand bracket the exact value.
    """
    p = B.zdt3()
    n = 2_000_001
    f1 = np.linspace(0.0, 1.0, n)
    f2 = 1 - np.sqrt(f1) - f1 * np.sin(10 * math.pi * f1)
    run_min = np.minimum.accumulate(f2)
    lower = float(np.sum(np.diff(np.append(f1, 1.1)) * (1.1 - run_min)))
    upper = float(np.sum(np.diff(f1) * (1.1 - run_min[1:])) + 0.1 * (1.1 - run_min[-1]))
    assert 0 <= upper - lower < 1e-5
    hv = hypervolume(np.column_stack([f1, f2]), p.hv_ref)        # dominated points are ignored
    assert hv == pytest.approx(lower, abs=1e-10)
    assert lower == pytest.approx(1.3317627, abs=2e-6)
    assert abs(p.hv_opt - hv) < 1e-3                             # required agreement
    assert abs(p.hv_opt - hv) < 1e-4                             # actual: about 4.4e-5
    # the benchmark's own front sample reproduces its hv_opt exactly through our sweep
    assert hypervolume(p.pareto_front(20001), p.hv_ref) == pytest.approx(p.hv_opt, rel=1e-12)


def test_constrained_benchmark_hypervolumes_are_analytic():
    # CONSTR: f2 = (7 - 9a)/a on [7/18, 2/3], 1/b on [2/3, 1], plus the strip [1, 1.1] x [1, 10]
    c = B.constr_ex()
    exact = 19 * (5 / 18) - 7 * math.log(12 / 7) + 10 / 3 + math.log(2 / 3) + 0.1 * 9
    assert c.hv_opt == pytest.approx(exact, abs=1e-4)
    assert hypervolume(c.pareto_front(20000), c.hv_ref) == pytest.approx(exact, abs=3e-4)
    # BNH: integral of (55 - f2) df1 along both branches, plus the strip [136, 140] x [4, 55]
    b = B.bnh()
    i1 = integrate.quad(lambda a: (55 - 2 * (a - 5) ** 2) * 16 * a, 0, 3)[0]
    i2 = integrate.quad(lambda x: (51 - (x - 5) ** 2) * 8 * x, 3, 5)[0]
    exact = i1 + i2 + 4 * 51
    assert exact == pytest.approx(17956 / 3, rel=1e-12)
    assert b.hv_opt == pytest.approx(exact, rel=2e-5)
    assert hypervolume(b.pareto_front(20000), b.hv_ref) == pytest.approx(exact, rel=1e-4)


# ---------------------------------------------------------------------------
# IGD and IGD+
# ---------------------------------------------------------------------------
def test_igd_hand_computed():
    Z = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
    A = np.array([[0.0, 2.0], [1.0, 1.0]])
    # nearest distances: 1 (to (0,2) or (1,1)), sqrt(0.5), 1
    assert igd(A, Z) == pytest.approx((1 + math.sqrt(0.5) + 1) / 3, rel=1e-14)
    # d+: only the components where a is worse count
    #  z1: (0,2)->(0,1) = 1 ; (1,1)->(1,0) = 1          -> 1
    #  z2: (0,2)->(0,1.5) = 1.5 ; (1,1)->(.5,.5)        -> sqrt(.5)
    #  z3: (1,1)->(0,1) = 1                             -> 1
    assert igd_plus(A, Z) == pytest.approx((1 + math.sqrt(0.5) + 1) / 3, rel=1e-14)
    B2 = np.array([[0.0, 1.5], [2.0, 0.0]])
    #  IGD : 0.5, min(|(-.5,1)|, |(1.5,-.5)|) = sqrt(1.25), 1
    assert igd(B2, Z) == pytest.approx((0.5 + math.sqrt(1.25) + 1.0) / 3, rel=1e-14)
    #  IGD+: 0.5, min(|(0,1)|, |(1.5,0)|) = 1, 1
    assert igd_plus(B2, Z) == pytest.approx((0.5 + 1.0 + 1.0) / 3, rel=1e-14)


def test_igd_properties():
    p = B.zdt1()
    Z = p.pareto_front(300)
    assert igd(Z, Z) == 0.0 and igd_plus(Z, Z) == 0.0
    rng = np.random.default_rng(0)
    A = Z[::7] + 0.05 * rng.random((len(Z[::7]), 2))
    assert 0 < igd_plus(A, Z) <= igd(A, Z)
    # a set that dominates the reference front has IGD+ = 0 but IGD > 0
    D = Z - 0.1
    assert igd_plus(D, Z) == 0.0 and igd(D, Z) > 0.05
    # weak Pareto compliance of IGD+: shifting a set towards worse values cannot reduce it
    assert igd_plus(A + 0.02, Z) > igd_plus(A, Z)
    # coverage matters: half of the front is worse than the full front
    assert igd(Z[: len(Z) // 2], Z) > 0.1
    # a uniform shift by s gives exactly s*sqrt(m) when every point shifts identically
    assert igd(Z[:1] + 0.3, Z[:1]) == pytest.approx(0.3 * math.sqrt(2))
    assert igd(np.empty((0, 2)), Z) == math.inf and igd_plus(np.empty((0, 2)), Z) == math.inf
    with pytest.raises(ValueError):
        igd(A, np.empty((0, 2)))
    with pytest.raises(ValueError):
        igd_plus(np.ones((3, 3)), Z)


# ---------------------------------------------------------------------------
# knee point
# ---------------------------------------------------------------------------
def test_knee_point_picks_the_compromise():
    # quarter circle bulging towards the ideal point: the knee is the 45 degree point
    t = np.linspace(0, math.pi / 2, 91)
    F = np.column_stack([1 - np.sin(t), 1 - np.cos(t)])
    assert knee_point(F) == 45
    # normalisation: rescaling an objective does not change the choice
    assert knee_point(F * [1000.0, 0.01] + [5.0, -3.0]) == 45
    # an L-shaped front has its knee at the corner
    L = np.array([[0.0, 10.0], [0.1, 5.0], [0.2, 0.3], [5.0, 0.2], [10.0, 0.0]])
    assert knee_point(L) == 2
    assert knee_point(L, p=np.inf) == 2
    # weights pull towards the favoured objective
    i1 = knee_point(F, weights=[4.0, 1.0])
    i2 = knee_point(F, weights=[1.0, 4.0])
    assert F[i1, 0] < F[45, 0] < F[i2, 0]
    assert knee_point(F, weights=[1.0, 0.0]) == int(np.argmin(F[:, 0]))
    idx, d = knee_point(F, return_distances=True)
    assert idx == 45 and d.shape == (91,) and d[45] == d.min()
    # hand value: normalised point (1 - sin45, 1 - cos45)
    assert d[45] == pytest.approx(math.sqrt(2) * (1 - math.sqrt(0.5)), rel=1e-12)


def test_knee_point_bounds_and_errors():
    F = np.array([[1.0, 4.0], [2.0, 2.0], [4.0, 1.0]])
    assert knee_point(F) == 1
    # explicit ideal / nadir change the metric: objective 2 becomes negligible
    assert knee_point(F, ideal=[1.0, 0.0], nadir=[4.0, 1000.0]) == 0
    # constant objective is ignored
    assert knee_point(np.array([[3.0, 1.0], [1.0, 1.0], [2.0, 1.0]])) == 1
    assert knee_point(np.array([[5.0, 5.0]])) == 0
    for bad in (dict(weights=[1.0]), dict(weights=[-1.0, 1.0]), dict(weights=[0.0, 0.0]),
                dict(p=0.5), dict(ideal=[0.0])):
        with pytest.raises(ValueError):
            knee_point(F, **bad)
    with pytest.raises(ValueError):
        knee_point(np.empty((0, 2)))
