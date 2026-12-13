"""Pareto tools: non-dominated sorting, crowding, hypervolume, IGD, knee point.

Everything here is in *minimisation* form (the convention of
:class:`motorlab.opt.problem.Evaluation`): ``F`` is an ``(n, m)`` array whose
row ``i`` holds the ``m`` objective values of design ``i``.

Definitions
-----------
Pareto dominance
    ``a`` dominates ``b`` (``a < b``) iff ``a_k <= b_k`` for every objective
    and ``a_k < b_k`` for at least one.

Constrained domination (Deb et al. 2002, section VI)
    ``a`` constrained-dominates ``b`` iff

    1. ``a`` is feasible and ``b`` is not, or
    2. both are infeasible and ``cv(a) < cv(b)``, or
    3. both are feasible and ``a`` Pareto-dominates ``b``.

    Infeasible designs with the same violation (e.g. two failed evaluations,
    both ``cv = inf``) do not dominate each other.

Hypervolume (Zitzler & Thiele 1998)
    The Lebesgue measure of the region dominated by the set and bounded by a
    reference point ``r``::

        HV(S, r) = vol( U_{p in S} [p_1, r_1] x ... x [p_m, r_m] )

    Only points with ``p < r`` in *every* coordinate contribute.

References
----------
* K. Deb, A. Pratap, S. Agarwal, T. Meyarivan, "A fast and elitist
  multiobjective genetic algorithm: NSGA-II", IEEE Trans. Evol. Comput. 6(2),
  2002.
* L. While, P. Hingston, L. Barone, S. Huband, "A faster algorithm for
  calculating hypervolume", IEEE Trans. Evol. Comput. 10(1), 2006 (HSO).
* L. While, L. Bradstreet, L. Barone, "A fast way of calculating exact
  hypervolumes", IEEE Trans. Evol. Comput. 16(1), 2012 (WFG).
* C. A. Coello Coello, N. Cruz Cortes, "Solving multiobjective optimization
  problems using an artificial immune system", GPEM 6, 2005 (IGD).
* H. Ishibuchi, H. Masuda, Y. Tanigaki, Y. Nojima, "Modified distance
  calculation in generational distance and inverted generational distance",
  EMO 2015 (IGD+).
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "pareto_mask", "constrained_dominates", "domination_matrix", "fast_non_dominated_sort",
    "non_dominated_ranks", "crowding_distance", "hypervolume", "igd", "igd_plus",
    "knee_point",
]


# ---------------------------------------------------------------------------
# input handling
# ---------------------------------------------------------------------------
def _as_matrix(F, name: str = "F") -> np.ndarray:
    F = np.asarray(F, dtype=float)
    if F.ndim == 1:
        F = F.reshape(-1, 1) if F.size else F.reshape(0, 1)
    if F.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array (n points x m objectives)")
    if np.isnan(F).any():
        raise ValueError(f"{name} contains NaN")
    return F


def _feasibility(n: int, cv, feasible):
    """Return (feasible mask, cv array) with consistent defaults."""
    if cv is None:
        cv_arr = np.zeros(n)
    else:
        cv_arr = np.asarray(cv, dtype=float).reshape(-1)
        if cv_arr.shape != (n,):
            raise ValueError("cv must have one entry per point")
        if np.isnan(cv_arr).any():
            raise ValueError("cv contains NaN")
    if feasible is None:
        feas = cv_arr <= 0.0
    else:
        feas = np.asarray(feasible, dtype=bool).reshape(-1)
        if feas.shape != (n,):
            raise ValueError("feasible must have one entry per point")
    return feas, cv_arr


# ---------------------------------------------------------------------------
# domination
# ---------------------------------------------------------------------------
def constrained_dominates(fa, fb, cva: float = 0.0, cvb: float = 0.0,
                          feasible_a: bool | None = None,
                          feasible_b: bool | None = None) -> bool:
    """Does design ``a`` constrained-dominate design ``b``?  (Deb et al. 2002.)

    ``fa``/``fb`` are objective vectors (minimisation), ``cva``/``cvb`` the
    total constraint violations.  ``feasible_*`` default to ``cv <= 0``; pass
    them explicitly when the problem uses a feasibility tolerance.
    With all-feasible inputs this is plain Pareto dominance.
    """
    fa = np.asarray(fa, dtype=float)
    fb = np.asarray(fb, dtype=float)
    a_ok = (cva <= 0.0) if feasible_a is None else bool(feasible_a)
    b_ok = (cvb <= 0.0) if feasible_b is None else bool(feasible_b)
    if a_ok != b_ok:
        return a_ok
    if not a_ok:
        return bool(cva < cvb)
    return bool(np.all(fa <= fb) and np.any(fa < fb))


def pareto_mask(F) -> np.ndarray:
    """Boolean mask of the non-dominated rows of ``F``; duplicates are kept once (first one).

    Same contract as :func:`motorlab.opt.problem.nondominated_mask` but fast
    enough for archives of 10^4-10^5 points.  The rows are visited in
    lexicographic order.  If ``q`` dominates ``p`` then ``q`` precedes ``p``
    in that order, so (i) a row is non-dominated iff no previously *kept* row
    ``q`` satisfies ``q <= p`` component-wise, and (ii) a kept row is never
    removed later.  For two objectives the test reduces to "f2 is strictly
    below the running minimum of f2" and the whole filter is one sort
    (O(n log n)); for more objectives it costs O(n * |front|) vectorised.
    """
    F = _as_matrix(F)
    n, m = F.shape
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return mask
    order = np.lexsort(F.T[::-1], axis=0)        # primary key: first objective
    S = F[order]
    if m == 1:
        mask[order[0]] = True
        return mask
    if m == 2:
        f2 = S[:, 1]
        prev = np.concatenate([[np.inf], np.minimum.accumulate(f2)[:-1]])
        keep = f2 < prev
        keep[0] = True                           # also when f2 = +inf
        mask[order[keep]] = True
        return mask
    front = np.empty((max(16, n // 8), m - 1))
    k = 0
    for i in range(n):
        q = S[i, 1:]                             # first objective is already ordered
        if k and np.any(np.all(front[:k] <= q, axis=1)):
            continue
        if k == len(front):
            front = np.vstack([front, np.empty_like(front)])
        front[k] = q
        k += 1
        mask[order[i]] = True
    return mask


def domination_matrix(F, cv=None, feasible=None) -> np.ndarray:
    """Boolean matrix ``D`` with ``D[i, j]`` true iff point ``i`` constrained-dominates ``j``.

    With ``cv`` and ``feasible`` omitted this is plain Pareto dominance.
    Cost O(m n^2) time, O(n^2) memory (vectorised).
    """
    F = _as_matrix(F)
    n, m = F.shape
    feas, cv_arr = _feasibility(n, cv, feasible)
    le = np.ones((n, n), dtype=bool)
    lt = np.zeros((n, n), dtype=bool)
    for k in range(m):
        col = F[:, k]
        le &= col[:, None] <= col[None, :]
        lt |= col[:, None] < col[None, :]
    D = le & lt
    if feas.all():
        return D
    both_feas = feas[:, None] & feas[None, :]
    both_inf = (~feas)[:, None] & (~feas)[None, :]
    D = (both_feas & D) | (feas[:, None] & (~feas)[None, :]) \
        | (both_inf & (cv_arr[:, None] < cv_arr[None, :]))
    return D


def fast_non_dominated_sort(F, cv=None, feasible=None) -> list[np.ndarray]:
    """Partition the points into non-domination fronts.

    Returns a list of index arrays ``[front_0, front_1, ...]``; ``front_0`` is
    the non-dominated set, ``front_k`` is the non-dominated set once fronts
    ``0..k-1`` are removed.  Indices inside a front are ascending.  When ``cv``
    (and optionally ``feasible``) are given, constrained domination is used, so
    all feasible fronts precede all infeasible ones and infeasible points are
    layered by increasing violation.

    This is the "fast non-dominated sort" of Deb et al. (2002): for every
    point ``p`` the domination count ``n_p`` (number of points dominating
    ``p``) and the dominated set ``S_p`` are obtained from the domination
    matrix; front 0 is ``{p : n_p = 0}``; removing a front decrements ``n_q``
    for each ``q`` in the ``S_p`` of its members and the points reaching zero
    form the next front.  O(m n^2).

    Duplicate points do not dominate each other and land in the same front.
    """
    F = _as_matrix(F)
    n = len(F)
    if n == 0:
        return []
    D = domination_matrix(F, cv, feasible)
    count = D.sum(axis=0).astype(np.int64)       # n_p
    fronts: list[np.ndarray] = []
    current = np.flatnonzero(count == 0)
    assigned = 0
    while current.size:
        fronts.append(current)
        assigned += current.size
        # Dominated points lose their dominators.  Members of this and earlier fronts are
        # not dominated by anything in ``current``, so the -1 marker below is never undone.
        count -= D[current].sum(axis=0)
        count[current] = -1                      # never selected again
        current = np.flatnonzero(count == 0)
    if assigned != n:                            # pragma: no cover - dominance is acyclic
        raise RuntimeError("non-dominated sorting failed to assign every point")
    return fronts


def non_dominated_ranks(F, cv=None, feasible=None) -> np.ndarray:
    """Front index (0 = best) of every point; see :func:`fast_non_dominated_sort`."""
    F = _as_matrix(F)
    rank = np.zeros(len(F), dtype=np.int64)
    for k, front in enumerate(fast_non_dominated_sort(F, cv, feasible)):
        rank[front] = k
    return rank


# ---------------------------------------------------------------------------
# crowding distance
# ---------------------------------------------------------------------------
def crowding_distance(F) -> np.ndarray:
    """Crowding distance of each point of one front (Deb et al. 2002, section III-B).

    For every objective ``k`` the points are sorted by ``f_k``; the two extreme
    points get an infinite distance and an interior point at sorted position
    ``i`` accumulates::

        d_i += (f_k[i+1] - f_k[i-1]) / (f_k^max - f_k^min)

    i.e. the normalised half-perimeter of the cuboid spanned by its two
    neighbours.  Objectives with zero (or non-finite) range contribute nothing
    to interior points.  Fronts with one or two points are all-infinite.
    """
    F = _as_matrix(F)
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        d[:] = np.inf
        return d
    for k in range(m):
        order = np.argsort(F[:, k], kind="stable")
        f = F[order, k]
        d[order[0]] = d[order[-1]] = np.inf
        if not (np.isfinite(f[0]) and np.isfinite(f[-1])) or f[-1] <= f[0]:
            continue
        span = f[-1] - f[0]
        d[order[1:-1]] += (f[2:] - f[:-2]) / span
    return d


# ---------------------------------------------------------------------------
# hypervolume
# ---------------------------------------------------------------------------
def _hv2d(P: np.ndarray, r: np.ndarray) -> float:
    """Exact 2-D hypervolume by a sweep; all rows of ``P`` are strictly below ``r``.

    Sort by f1 ascending.  Sweeping left to right, a point is non-dominated iff
    its f2 is below the running minimum ``h`` of the f2 seen so far, and then it
    adds the rectangle ``[f1, r1] x [f2, h]`` that no earlier point covers:

        HV = sum_i (r1 - f1_i) * max(h_{i-1} - f2_i, 0),   h_0 = r2.

    O(n log n).
    """
    if len(P) == 0:
        return 0.0
    order = np.lexsort((P[:, 1], P[:, 0]))
    f1, f2 = P[order, 0], P[order, 1]
    h = np.minimum.accumulate(f2)
    prev = np.concatenate([[r[1]], h[:-1]])
    return float(np.sum((r[0] - f1) * np.maximum(prev - f2, 0.0)))


def _nd_filter(P: np.ndarray) -> np.ndarray:
    """Non-dominated, de-duplicated rows of ``P``."""
    if len(P) <= 1:
        return P
    return P[pareto_mask(P)]


def _hv_hso(P: np.ndarray, r: np.ndarray) -> float:
    """Hypervolume by Slicing Objectives (While et al. 2006), m >= 2.

    Sort the points by the last objective, ``z_1 <= ... <= z_n`` and set
    ``z_{n+1} = r_m``.  Between ``z_i`` and ``z_{i+1}`` the cross-section of
    the dominated region is the (m-1)-dimensional region dominated by the
    first ``i`` points projected on the remaining objectives, hence

        HV_m(S) = sum_i HV_{m-1}(proj(S_{1..i})) * (z_{i+1} - z_i).

    The projected prefix is kept as an incrementally updated non-dominated
    set, so each slice only works on the points that matter.
    """
    m = P.shape[1]
    if m == 2:
        return _hv2d(P, r)
    order = np.argsort(P[:, -1], kind="stable")
    P = P[order]
    z = np.append(P[:, -1], r[-1])
    rr = r[:-1]
    front = np.empty((0, m - 1))
    area = 0.0
    total = 0.0
    for i in range(len(P)):
        q = P[i, :-1]
        if not (len(front) and np.any(np.all(front <= q, axis=1))):
            # q is new in the projection: drop what it dominates, recompute the slice
            if len(front):
                front = front[~np.all(q <= front, axis=1)]
            front = np.vstack([front, q])
            area = _hv2d(front, rr) if m == 3 else _hv_hso(front, rr)
        depth = z[i + 1] - z[i]
        if depth > 0.0:
            total += area * depth
    return float(total)


def _hv_wfg(P: np.ndarray, r: np.ndarray) -> float:
    """WFG exact hypervolume (While, Bradstreet & Barone 2012), m >= 2.

    With the points in any order,

        HV(S) = sum_i exclhv(p_i, {p_{i+1}, ..., p_n}),
        exclhv(p, T) = inclhv(p) - HV( nds( limit(T, p) ) ),
        inclhv(p) = prod_k (r_k - p_k),
        limit(T, p) = { max(q, p) componentwise : q in T }     (minimisation),

    i.e. the volume dominated exclusively by ``p`` is its box minus the part
    of the box that the other points also dominate; that part is the
    hypervolume of the other points "limited" to the box of ``p``.  Taking
    the non-dominated subset (``nds``) of the limited set shrinks the
    recursion quickly.  Points are processed in ascending order of the last
    objective, the ordering recommended by the authors.
    """
    n, m = P.shape
    if n == 0:
        return 0.0
    if n == 1:
        return float(np.prod(r - P[0]))
    if m == 2:
        return _hv2d(P, r)
    P = P[np.argsort(P[:, -1], kind="stable")]
    total = 0.0
    for i in range(n):
        p = P[i]
        incl = float(np.prod(r - p))
        if i + 1 < n:
            limited = _nd_filter(np.maximum(P[i + 1:], p))
            incl -= _hv_wfg(limited, r)
        total += incl
    return total


def hypervolume(F, ref, method: str = "auto") -> float:
    """Exact hypervolume dominated by the rows of ``F`` w.r.t. reference point ``ref``.

    Minimisation: a point contributes only if it is strictly below ``ref`` in
    every objective (points at or beyond the reference point are ignored).
    Dominated and duplicate points never change the value.  Works for any
    number of objectives ``m >= 1``.

    ``method``
        ``"auto"`` (default): ``m = 1`` closed form, ``m = 2`` sort-and-sweep
        (O(n log n)), ``m = 3, 4`` slicing objectives with an incrementally
        maintained lower-dimensional front, ``m >= 5`` WFG (the faster of
        the two in this implementation from five objectives on).
        ``"hso"``: hypervolume by slicing objectives (While et al. 2006).
        ``"wfg"``: WFG inclusion-exclusion recursion (While et al. 2012).
        Both are exact; they are exposed to allow cross-validation.

    Exact algorithms are exponential in ``m`` in the worst case; they are
    meant for the 2-4 objectives typical of design studies.
    """
    r = np.asarray(ref, dtype=float).reshape(-1)
    P = _as_matrix(F)
    if P.shape[0] == 0:
        return 0.0
    if P.shape[1] != r.size:
        raise ValueError(f"F has {P.shape[1]} objectives but ref has {r.size}")
    if not np.all(np.isfinite(r)):
        raise ValueError("the reference point must be finite")
    if method not in ("auto", "hso", "wfg"):
        raise ValueError("method must be 'auto', 'hso' or 'wfg'")
    P = P[np.all(P < r, axis=1)]
    if len(P) == 0:
        return 0.0
    if np.isinf(P).any():
        raise ValueError("a point with an objective of -inf has unbounded hypervolume")
    m = r.size
    if m == 1:
        return float(r[0] - P[:, 0].min())
    if m == 2:
        return _hv2d(P, r)
    P = _nd_filter(P)
    if method == "wfg" or (method == "auto" and m >= 5):
        return _hv_wfg(P, r)
    return _hv_hso(P, r)


# ---------------------------------------------------------------------------
# distance indicators
# ---------------------------------------------------------------------------
def _pairwise(F, reference):
    A = _as_matrix(F)
    Z = _as_matrix(reference, "reference")
    if len(Z) == 0:
        raise ValueError("the reference front is empty")
    if len(A) and A.shape[1] != Z.shape[1]:
        raise ValueError("F and the reference front have different numbers of objectives")
    return A, Z


def igd(F, reference) -> float:
    """Inverted generational distance (Coello Coello & Cruz Cortes 2005).

        IGD(A, Z) = (1 / |Z|) * sum_{z in Z} min_{a in A} || a - z ||_2

    ``Z`` is a sample of the true front, ``A`` the approximation.  Small IGD
    needs both convergence and coverage of the whole front.  Returns ``inf``
    for an empty ``A``.  IGD is not Pareto compliant; prefer :func:`igd_plus`
    or the hypervolume for comparing algorithms.
    """
    A, Z = _pairwise(F, reference)
    if len(A) == 0:
        return float("inf")
    d = np.sqrt(((Z[:, None, :] - A[None, :, :]) ** 2).sum(axis=2))
    return float(d.min(axis=1).mean())


def igd_plus(F, reference) -> float:
    """IGD+ (Ishibuchi et al. 2015), weakly Pareto compliant.

        IGD+(A, Z) = (1 / |Z|) * sum_{z in Z} min_{a in A} d+(a, z),
        d+(a, z)   = || max(a - z, 0) ||_2            (minimisation)

    Only the amount by which ``a`` is *worse* than the reference point counts,
    so a set that dominates another never gets a larger value.
    """
    A, Z = _pairwise(F, reference)
    if len(A) == 0:
        return float("inf")
    d = np.sqrt((np.maximum(A[None, :, :] - Z[:, None, :], 0.0) ** 2).sum(axis=2))
    return float(d.min(axis=1).mean())


# ---------------------------------------------------------------------------
# choosing one design
# ---------------------------------------------------------------------------
def knee_point(F, weights=None, ideal=None, nadir=None, p: float = 2.0,
               return_distances: bool = False):
    """Index of the compromise ("knee") point of a front.

    Objectives are normalised with the ideal point ``z*`` (component-wise
    minimum) and the nadir point ``z^nad`` (component-wise maximum of the
    front)::

        fbar_ik = (f_ik - z*_k) / (z^nad_k - z*_k)

    and the point minimising the weighted L_p distance to the ideal point

        d_i = ( sum_k (w_k * fbar_ik)^p )^(1/p)

    is returned (compromise programming, Zeleny 1973; ``p = 2`` Euclidean,
    ``p = inf`` Chebyshev / min-max regret).  ``weights`` express relative
    importance (default: equal); a larger weight pulls the choice towards
    small values of that objective.  Objectives that are constant over the
    front are ignored.  Pass ``ideal`` / ``nadir`` to normalise with known
    bounds instead of those of the given points.  Ties go to the lowest index.

    Returns the row index, or ``(index, distances)`` if ``return_distances``.
    """
    F = _as_matrix(F)
    n, m = F.shape
    if n == 0:
        raise ValueError("cannot choose from an empty front")
    if not np.all(np.isfinite(F)):
        raise ValueError("F must be finite")
    lo = F.min(axis=0) if ideal is None else np.asarray(ideal, dtype=float).reshape(-1)
    hi = F.max(axis=0) if nadir is None else np.asarray(nadir, dtype=float).reshape(-1)
    w = np.ones(m) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    if lo.shape != (m,) or hi.shape != (m,) or w.shape != (m,):
        raise ValueError("ideal, nadir and weights need one entry per objective")
    if np.any(w < 0) or not np.any(w > 0):
        raise ValueError("weights must be non-negative and not all zero")
    if not p >= 1:
        raise ValueError("p must be >= 1")
    span = hi - lo
    ok = span > 0
    Fn = np.zeros_like(F)
    Fn[:, ok] = (F[:, ok] - lo[ok]) / span[ok]
    X = np.abs(Fn) * w
    d = X.max(axis=1) if np.isinf(p) else (X ** p).sum(axis=1) ** (1.0 / p)
    idx = int(np.argmin(d))
    return (idx, d) if return_distances else idx
