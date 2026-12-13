"""Benchmark problems with known optima, used to validate the optimizers.

Single objective: sphere, rosenbrock, rastrigin, ackley, branin, hartmann6,
g06, rosenbrock_disk, mixed_integer_quadratic.
Multi objective: zdt1, zdt2, zdt3, dtlz2, bnh, constr_ex.

Each factory returns a :class:`~motorlab.opt.problem.Problem` with extra
attributes ``f_opt`` (optimal value, single objective), ``x_opt`` (list of
optimal designs as arrays) and, for multi-objective problems,
``pareto_front(n)`` returning points on the true front and ``hv_ref`` /
``hv_opt`` (reference point and the exact hypervolume of the true front).
"""
from __future__ import annotations

from math import pi

import numpy as np

from .problem import Constraint, Objective, Problem
from .space import Integer, Real, Space


def _x(design: dict) -> np.ndarray:
    return np.array([design[k] for k in design], dtype=float)


def _box(n: int, lo: float, hi: float) -> Space:
    return Space([Real(f"x{i + 1}", lo, hi) for i in range(n)])


def _single(name, space, fn, f_opt, x_opt, constraints=()):
    p = Problem(space, [Objective("f")], constraints, fn=fn, name=name)
    p.f_opt = float(f_opt)
    p.x_opt = [np.asarray(x, dtype=float) for x in x_opt]
    return p


# ---------------------------------------------------------------------------
# single objective, box constrained
# ---------------------------------------------------------------------------
def sphere(n: int = 5) -> Problem:
    """f = sum x_i^2 on [-5, 5]^n, minimum 0 at the origin (offset so it is not at the centre)."""
    c = np.linspace(-1.5, 2.0, n)
    return _single(f"sphere{n}", _box(n, -5, 5),
                   lambda d: {"f": float(np.sum((_x(d) - c) ** 2))}, 0.0, [c])


def rosenbrock(n: int = 4) -> Problem:
    """f = sum 100 (x_{i+1} - x_i^2)^2 + (1 - x_i)^2 on [-2, 2]^n, minimum 0 at (1, ..., 1)."""
    def fn(d):
        x = _x(d)
        return {"f": float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))}
    return _single(f"rosenbrock{n}", _box(n, -2, 2), fn, 0.0, [np.ones(n)])


def rastrigin(n: int = 4) -> Problem:
    """f = 10 n + sum x_i^2 - 10 cos(2 pi x_i) on [-5.12, 5.12]^n, minimum 0 at the origin."""
    def fn(d):
        x = _x(d)
        return {"f": float(10 * n + np.sum(x * x - 10 * np.cos(2 * pi * x)))}
    # shifted box so the optimum is not at the cube centre
    return _single(f"rastrigin{n}", _box(n, -4.12, 6.12), fn, 0.0, [np.zeros(n)])


def ackley(n: int = 4) -> Problem:
    """Ackley function on [-22, 32]^n, minimum 0 at the origin."""
    def fn(d):
        x = _x(d)
        f = (-20 * np.exp(-0.2 * np.sqrt(np.mean(x * x))) - np.exp(np.mean(np.cos(2 * pi * x)))
             + 20 + np.e)
        return {"f": float(f)}
    return _single(f"ackley{n}", _box(n, -22, 32), fn, 0.0, [np.zeros(n)])


def branin() -> Problem:
    """Branin-Hoo on [-5, 10] x [0, 15]; three global minima with f = 0.39788735772973816."""
    a, b, c, r, s, t = 1.0, 5.1 / (4 * pi ** 2), 5 / pi, 6.0, 10.0, 1 / (8 * pi)

    def fn(d):
        x1, x2 = d["x1"], d["x2"]
        return {"f": float(a * (x2 - b * x1 ** 2 + c * x1 - r) ** 2 + s * (1 - t) * np.cos(x1) + s)}
    space = Space([Real("x1", -5, 10), Real("x2", 0, 15)])
    return _single("branin", space, fn, 0.39788735772973816,
                   [[-pi, 12.275], [pi, 2.275], [9.42477796076938, 2.475]])


_H6_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])
_H6_A = np.array([[10, 3, 17, 3.5, 1.7, 8],
                  [0.05, 10, 17, 0.1, 8, 14],
                  [3, 3.5, 1.7, 10, 17, 8],
                  [17, 8, 0.05, 10, 0.1, 14]])
_H6_P = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886],
                         [2329, 4135, 8307, 3736, 1004, 9991],
                         [2348, 1451, 3522, 2883, 3047, 6650],
                         [4047, 8828, 8732, 5743, 1091, 381]])


def hartmann6() -> Problem:
    """Hartmann 6-D on [0, 1]^6, global minimum -3.32236801141551."""
    def fn(d):
        x = _x(d)
        return {"f": float(-np.sum(_H6_ALPHA * np.exp(-np.sum(_H6_A * (x - _H6_P) ** 2, axis=1))))}
    return _single("hartmann6", _box(6, 0, 1), fn, -3.32236801141551,
                   [[0.20168952, 0.15001069, 0.47687398, 0.27533243, 0.31165162, 0.65730054]])


# ---------------------------------------------------------------------------
# single objective, constrained
# ---------------------------------------------------------------------------
def g06() -> Problem:
    """CEC-2006 g06: cubic objective, feasible region a thin crescent between two circles.

    min (x1-10)^3 + (x2-20)^3  s.t.  (x1-5)^2 + (x2-5)^2 >= 100,  (x1-6)^2 + (x2-5)^2 <= 82.81
    13 <= x1 <= 100, 0 <= x2 <= 100.  f* = -6961.813875580138 at (14.095, 0.842960789), both active.
    """
    def fn(d):
        x1, x2 = d["x1"], d["x2"]
        return {"f": (x1 - 10) ** 3 + (x2 - 20) ** 3,
                "c1": (x1 - 5) ** 2 + (x2 - 5) ** 2,
                "c2": (x1 - 6) ** 2 + (x2 - 5) ** 2}
    space = Space([Real("x1", 13, 100), Real("x2", 0, 100)])
    cons = [Constraint("c1", ">=", 100.0), Constraint("c2", "<=", 82.81)]
    return _single("g06", space, fn, -6961.813875580138, [[14.095, 0.8429607892154796]], cons)


def rosenbrock_disk() -> Problem:
    """Rosenbrock restricted to the disk x^2 + y^2 <= 2; minimum 0 at (1, 1) on the boundary."""
    def fn(d):
        x, y = d["x1"], d["x2"]
        return {"f": (1 - x) ** 2 + 100 * (y - x * x) ** 2, "r2": x * x + y * y}
    space = Space([Real("x1", -1.5, 1.5), Real("x2", -1.5, 1.5)])
    return _single("rosenbrock_disk", space, fn, 0.0, [[1.0, 1.0]], [Constraint("r2", "<=", 2.0)])


def mixed_integer_quadratic() -> Problem:
    """Mixed problem: two integers, one real.

    f = (n1 - 7)^2 + (n2 + 3)^2 + (x - 0.3)^2 + 0.5 (n1 - 7)(n2 + 3), subject to n1 + n2 <= 2.
    The unconstrained minimum (7, -3, 0.3) has n1 + n2 = 4 and is infeasible; enumerating the
    integer grid gives the constrained optimum n1 = 6, n2 = -4, x = 0.3 with f = 2.5 (unique).
    """
    def fn(d):
        a, b, x = d["n1"] - 7, d["n2"] + 3, d["x"]
        return {"f": a * a + b * b + (x - 0.3) ** 2 + 0.5 * a * b, "s": d["n1"] + d["n2"]}
    space = Space([Integer("n1", 0, 20), Integer("n2", -10, 10), Real("x", -1, 1)])
    return _single("mixed_integer_quadratic", space, fn, 2.5, [[6, -4, 0.3]],
                   [Constraint("s", "<=", 2.0, scale=1.0)])


# ---------------------------------------------------------------------------
# multi objective
# ---------------------------------------------------------------------------
def _multi(name, space, fn, m, front, hv_ref, hv_opt, constraints=()):
    p = Problem(space, [Objective(f"f{i + 1}") for i in range(m)], constraints, fn=fn, name=name)
    p.pareto_front = front
    p.hv_ref = np.asarray(hv_ref, dtype=float)
    p.hv_opt = hv_opt
    return p


def _zdt_g(x):
    return 1 + 9 * np.mean(x[1:])


def zdt1(n: int = 12) -> Problem:
    """Convex front f2 = 1 - sqrt(f1).  HV w.r.t. (1.1, 1.1) is 0.21 + 2/3."""
    def fn(d):
        x = _x(d)
        g = _zdt_g(x)
        return {"f1": x[0], "f2": g * (1 - np.sqrt(x[0] / g))}

    def front(k=200):
        f1 = np.linspace(0, 1, k)
        return np.column_stack([f1, 1 - np.sqrt(f1)])
    return _multi(f"zdt1_{n}", _box(n, 0, 1), fn, 2, front, [1.1, 1.1], 0.21 + 2 / 3)


def zdt2(n: int = 12) -> Problem:
    """Concave front f2 = 1 - f1^2.  HV w.r.t. (1.1, 1.1) is 0.21 + 1/3."""
    def fn(d):
        x = _x(d)
        g = _zdt_g(x)
        return {"f1": x[0], "f2": g * (1 - (x[0] / g) ** 2)}

    def front(k=200):
        f1 = np.linspace(0, 1, k)
        return np.column_stack([f1, 1 - f1 ** 2])
    return _multi(f"zdt2_{n}", _box(n, 0, 1), fn, 2, front, [1.1, 1.1], 0.21 + 1 / 3)


def zdt3(n: int = 12) -> Problem:
    """Disconnected front: non-dominated part of f2 = 1 - sqrt(f1) - f1 sin(10 pi f1)."""
    def fn(d):
        x = _x(d)
        g = _zdt_g(x)
        h = 1 - np.sqrt(x[0] / g) - (x[0] / g) * np.sin(10 * pi * x[0])
        return {"f1": x[0], "f2": g * h}

    def front(k=200):
        f1 = np.linspace(0, 1, 20001)
        f2 = 1 - np.sqrt(f1) - f1 * np.sin(10 * pi * f1)
        # f1 is ascending, so a point is non-dominated iff f2 is below every earlier f2
        keep = f2 < np.concatenate([[np.inf], np.minimum.accumulate(f2)[:-1]])
        F = np.column_stack([f1, f2])[keep]
        return F[np.linspace(0, len(F) - 1, min(k, len(F))).astype(int)]
    # hypervolume of the true front w.r.t. (1.1, 1.1), integrated numerically below
    p = _multi(f"zdt3_{n}", _box(n, 0, 1), fn, 2, front, [1.1, 1.1], None)
    F = front(20001)
    order = np.argsort(F[:, 0])
    F = F[order]
    widths = np.diff(np.append(F[:, 0], 1.1))
    p.hv_opt = float(np.sum(widths * (1.1 - F[:, 1])))
    return p


def dtlz2(n: int = 7, m: int = 3) -> Problem:
    """Spherical front sum f_i^2 = 1 in the positive orthant.

    For m = 3 the HV w.r.t. (1.1, 1.1, 1.1) is 1.1^3 - pi/6; for m = 2 it is 1.1^2 - pi/4.
    """
    def fn(d):
        x = _x(d)
        g = np.sum((x[m - 1:] - 0.5) ** 2)
        f = np.full(m, 1 + g)
        for i in range(m):
            f[i] *= np.prod(np.cos(0.5 * pi * x[: m - 1 - i]))
            if i > 0:
                f[i] *= np.sin(0.5 * pi * x[m - 1 - i])
        return {f"f{i + 1}": float(f[i]) for i in range(m)}

    def front(k=200):
        rng = np.random.default_rng(0)
        v = np.abs(rng.normal(size=(k, m)))
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    hv = {2: 1.1 ** 2 - pi / 4, 3: 1.1 ** 3 - pi / 6}.get(m)
    return _multi(f"dtlz2_{n}_{m}", _box(n, 0, 1), fn, m, front, [1.1] * m, hv)


def bnh() -> Problem:
    """Binh-Korn constrained problem.

    f1 = 4 x1^2 + 4 x2^2, f2 = (x1-5)^2 + (x2-5)^2,
    (x1-5)^2 + x2^2 <= 25, (x1-8)^2 + (x2+3)^2 >= 7.7, 0 <= x1 <= 5, 0 <= x2 <= 3.
    Pareto set: x2 = x1 for x1 in [0, 3], then x2 = 3 for x1 in [3, 5].
    """
    def fn(d):
        x1, x2 = d["x1"], d["x2"]
        return {"f1": 4 * x1 ** 2 + 4 * x2 ** 2, "f2": (x1 - 5) ** 2 + (x2 - 5) ** 2,
                "c1": (x1 - 5) ** 2 + x2 ** 2, "c2": (x1 - 8) ** 2 + (x2 + 3) ** 2}

    def front(k=200):
        k1 = int(k * 0.6)
        a = np.linspace(0, 3, k1)
        b = np.linspace(3, 5, k - k1)
        x1 = np.concatenate([a, b])
        x2 = np.concatenate([a, np.full(len(b), 3.0)])
        return np.column_stack([4 * x1 ** 2 + 4 * x2 ** 2, (x1 - 5) ** 2 + (x2 - 5) ** 2])
    space = Space([Real("x1", 0, 5), Real("x2", 0, 3)])
    cons = [Constraint("c1", "<=", 25.0), Constraint("c2", ">=", 7.7)]
    p = _multi("bnh", space, fn, 2, front, [140.0, 55.0], None, cons)
    F = front(40001)
    F = F[np.argsort(F[:, 0])]
    widths = np.diff(np.append(F[:, 0], 140.0))
    p.hv_opt = float(np.sum(widths * (55.0 - F[:, 1])))
    return p


def constr_ex() -> Problem:
    """Deb's CONSTR problem; part of the front lies on the constraint boundary.

    f1 = x1, f2 = (1 + x2) / x1,  x2 + 9 x1 >= 6,  -x2 + 9 x1 >= 1,
    0.1 <= x1 <= 1, 0 <= x2 <= 5.
    Front: x2 = 6 - 9 x1 for x1 in [7/18, 2/3] (first constraint active), x2 = 0 for x1 in [2/3, 1].
    """
    def fn(d):
        x1, x2 = d["x1"], d["x2"]
        return {"f1": x1, "f2": (1 + x2) / x1, "c1": x2 + 9 * x1, "c2": -x2 + 9 * x1}

    def front(k=200):
        k1 = k // 2
        a = np.linspace(7 / 18, 2 / 3, k1)
        b = np.linspace(2 / 3, 1, k - k1)
        return np.column_stack([np.concatenate([a, b]),
                                np.concatenate([(7 - 9 * a) / a, 1 / b])])
    space = Space([Real("x1", 0.1, 1.0), Real("x2", 0, 5)])
    cons = [Constraint("c1", ">=", 6.0), Constraint("c2", ">=", 1.0)]
    p = _multi("constr_ex", space, fn, 2, front, [1.1, 10.0], None, cons)
    F = front(40001)
    F = F[np.argsort(F[:, 0])]
    widths = np.diff(np.append(F[:, 0], 1.1))
    p.hv_opt = float(np.sum(widths * (10.0 - F[:, 1])))
    return p


SINGLE = {"sphere": sphere, "rosenbrock": rosenbrock, "rastrigin": rastrigin, "ackley": ackley,
          "branin": branin, "hartmann6": hartmann6, "g06": g06,
          "rosenbrock_disk": rosenbrock_disk, "mixed_integer_quadratic": mixed_integer_quadratic}
MULTI = {"zdt1": zdt1, "zdt2": zdt2, "zdt3": zdt3, "dtlz2": dtlz2, "bnh": bnh,
         "constr_ex": constr_ex}
ALL = {**SINGLE, **MULTI}


def get(name: str, **kwargs) -> Problem:
    if name not in ALL:
        raise KeyError(f"unknown benchmark {name!r}; available: {sorted(ALL)}")
    return ALL[name](**kwargs)
