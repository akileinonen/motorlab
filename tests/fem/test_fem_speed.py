"""The fast paths must give the same numbers as the plain ones.

Covers the cached assembler, both direct-solver backends, warm starts, parallel
rotor-position sweeps, the coarse preview mesh and the pixel rasteriser.
"""
import importlib.util

import numpy as np
import pytest
import scipy.sparse as sp
from fem_helpers import make_machine

from motorlab.fem import MeshParams, MotorFEM
from motorlab.fem import core
from motorlab.fem.core import Assembler, LinearSolver

HAVE_PARDISO = importlib.util.find_spec("pypardiso") is not None


@pytest.fixture(scope="module")
def fem():
    return MotorFEM(make_machine())


def test_assembler_matches_reference_assembly(fem):
    el, n = fem.static, fem.mesh.n_dof
    rng = np.random.default_rng(1)
    nu = rng.uniform(1e2, 8e5, len(el.area))
    asm = Assembler(el, n)
    S = np.empty((len(el.area), 3, 3))
    S[:, core._PI, core._PJ] = asm.S6
    S[:, core._PJ, core._PI] = asm.S6
    ref = el.matrix(nu[:, None, None] * S, n).tocsr()
    U = asm.upper(nu[:, None] * asm.S6).tocsr()
    full = U + sp.triu(U, 1).T
    assert abs(full - ref).max() <= 1e-12 * abs(ref).max()


@pytest.mark.skipif(not HAVE_PARDISO, reason="pypardiso not installed")
def test_pardiso_and_superlu_give_the_same_solution(monkeypatch):
    m = make_machine()
    res = {}
    for backend in ("pardiso", "superlu"):
        monkeypatch.setenv("MOTORLAB_FEM_SOLVER", backend)
        monkeypatch.setattr(LinearSolver, "backend", None)      # re-read the environment
        assert LinearSolver.pick_backend() == backend
        f = MotorFEM(m, warm_start=False)
        s = f.solve(0.013, currents=(8.0, -3.0, -5.0))
        assert s.converged
        res[backend] = (s.u.copy(), s.torque, np.array(s.flux_linkage))
    u1, t1, p1 = res["pardiso"]
    u2, t2, p2 = res["superlu"]
    assert np.max(np.abs(u1 - u2)) <= 1e-9 * np.max(np.abs(u2))
    assert t1 == pytest.approx(t2, rel=1e-8)
    assert p1 == pytest.approx(p2, rel=1e-8)


def test_warm_start_converges_to_the_cold_solution():
    m = make_machine()
    cold, warm = MotorFEM(m, warm_start=False), MotorFEM(m, warm_start=True)
    step = warm.mesh.ring_pitch
    cur = (8.0, -3.0, -5.0)
    for k in range(4):
        a = warm.solve(k * step, currents=cur)
        b = cold.solve(k * step, currents=cur)
        assert a.converged and b.converged
        assert a.torque == pytest.approx(b.torque, rel=1e-6, abs=1e-9)
        assert np.array(a.flux_linkage) == pytest.approx(np.array(b.flux_linkage), rel=1e-7, abs=1e-12)
        assert np.max(np.abs(a.u - b.u)) <= 1e-6 * np.max(np.abs(b.u))


def _cur(alpha):
    return (10 * np.cos(5 * alpha), 10 * np.cos(5 * alpha - 2.0944), 10 * np.cos(5 * alpha + 2.0944))


def test_parallel_sweep_equals_serial(fem):
    alphas = np.arange(8) * 2 * fem.mesh.ring_pitch
    ser = fem.sweep(alphas, _cur, workers=1)
    par = fem.sweep(alphas, _cur, workers=2)
    for a, b in zip(ser, par):
        assert b.converged
        assert a.torque == pytest.approx(b.torque, rel=1e-6, abs=1e-9)
        assert np.array(a.flux_linkage) == pytest.approx(np.array(b.flux_linkage), rel=1e-7, abs=1e-12)


def test_fast_preset_stays_close_to_the_default_mesh(fem):
    fast = MotorFEM(make_machine(), mesh=MeshParams.fast())
    assert fast.mesh.n_dof < 0.6 * fem.mesh.n_dof
    cur = (10.0, -5.0, -5.0)
    a, b = fem.solve(0.0, currents=cur), fast.solve(0.0, currents=cur)
    assert np.array(b.flux_linkage) == pytest.approx(np.array(a.flux_linkage), rel=0.01, abs=1e-5)
    assert b.torque == pytest.approx(a.torque, rel=0.03)


def test_field_image_is_the_element_solution(fem):
    sol = fem.solve(0.021, currents=(10.0, -5.0, -5.0))
    n = 96
    img = fem.field_image(sol, n=n)
    assert img["bmag"].shape == (n, n) and img["region"].shape == (n, n)
    fm = fem.field_map(sol, full_circle=True, decimals=12)
    nodes, tri = np.array(fm["nodes"]), np.array(fm["triangles"])
    A, Bmag, reg = np.array(fm["A"]), np.array(fm["Bmag"]), np.array(fm["region"])
    xs = np.linspace(-img["extent"], img["extent"], n)
    rng = np.random.default_rng(0)
    rows, cols = rng.integers(0, n, 300), rng.integers(0, n, 300)
    span = img["a_max"] - img["a_min"]
    checked = 0
    for r, c in zip(rows, cols):
        x, y = xs[c], xs[::-1][r]
        if np.hypot(x, y) > 0.98 * img["outer_radius"]:
            continue
        # brute-force point location in the replicated mesh
        p = nodes[tri]
        d = ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
             - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
        l1 = ((x - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (y - p[:, 0, 1])) / d
        l2 = ((p[:, 1, 0] - p[:, 0, 0]) * (y - p[:, 0, 1]) - (x - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])) / d
        hit = np.flatnonzero((l1 >= 1e-6) & (l2 >= 1e-6) & (l1 + l2 <= 1 - 1e-6))
        if len(hit) != 1:
            continue                      # on an edge, or in the re-meshed band
        t = hit[0]
        a_ref = A[tri[t, 0]] * (1 - l1[t] - l2[t]) + A[tri[t, 1]] * l1[t] + A[tri[t, 2]] * l2[t]
        if abs(img["a"][r, c] - a_ref) > 1e-4 * span:
            # only pixels in the sliding band (extrapolated from the neighbour) may differ
            rr = np.hypot(x, y)
            assert abs(rr - 0.5 * (fem.mesh.r_ring_s + fem.mesh.r_ring_r)) < fem.geom.airgap
            continue
        assert img["bmag"][r, c] == pytest.approx(Bmag[t], rel=1e-5, abs=1e-6)
        assert img["region"][r, c] == reg[t]
        checked += 1
    assert checked > 150
