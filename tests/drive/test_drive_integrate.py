"""Integrators: formal order, stiff behaviour, events, agreement with SciPy."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from motorlab.drive import integrate as I


def osc(t, y):
    return np.array([y[1], -y[0]])


def osc_exact(t):
    return np.array([np.cos(t), -np.sin(t)])


def _fixed(method, h, T=2.0):
    y, t = np.array([1.0, 0.0]), 0.0
    f0 = osc(t, y)
    st = I._RadauState()
    err = None
    for _ in range(int(round(T / h))):
        if method == "dopri5":
            y, f0, err, _ = I._dopri_step(osc, t, y, h, f0)
        else:
            st.J = None
            ok, y, err, _, _ = I._radau_step(osc, t, y, h, f0, st, np.full(2, 1e-13), 1e-3)
            assert ok
            f0 = osc(t + h, y)
        t += h
    return np.abs(y - osc_exact(T)).max(), np.abs(err).max()


@pytest.mark.parametrize("method,order,est_order", [("dopri5", 5, 5), ("radau5", 5, 4)])
def test_formal_order(method, order, est_order):
    """Global error ~ h^5 for both methods; local error estimate ~ h^5 (DP) / h^4 (Radau)."""
    hs = [0.2, 0.1, 0.05, 0.025]
    e = [_fixed(method, h) for h in hs]
    p_glob = [np.log2(e[i][0] / e[i + 1][0]) for i in range(3)]
    p_est = [np.log2(e[i][1] / e[i + 1][1]) for i in range(3)]
    assert abs(p_glob[-1] - order) < 0.1
    assert abs(p_est[-1] - est_order) < 0.1


def test_dopri_tables_match_scipy():
    from scipy.integrate._ivp import rk
    assert np.allclose(I._DP_P, rk.RK45.P, rtol=0, atol=1e-15)
    assert np.allclose(I._DP_E, rk.RK45.E, rtol=0, atol=1e-15)
    assert np.allclose(I._DP_B, rk.RK45.B, rtol=0, atol=1e-15)


def test_radau_collocation_conditions():
    """Radau IIA: sum_j a_ij c_j^(k-1) = c_i^k / k for k = 1..3 (stage order 3), b = last row."""
    A, c = I._RD_A, I._RD_C
    for k in (1, 2, 3):
        assert np.allclose(A @ c ** (k - 1), c ** k / k, atol=1e-15)
    for k in range(1, 6):                       # quadrature order 5
        assert abs(A[2] @ c ** (k - 1) - 1 / k) < 1e-14
    # stability function at infinity is zero (L-stable): R(inf) = 1 - b' A^-1 1
    assert abs(1 - A[2] @ np.linalg.solve(A, np.ones(3))) < 1e-13


@pytest.mark.parametrize("method", ["dopri5", "radau5"])
def test_tolerance_proportionality(method):
    errs = []
    for tol in (1e-5, 1e-7, 1e-9):
        t, y, _ = I.solve(osc, (0, 10), [1, 0], method=method, rtol=tol, atol=tol)
        errs.append(np.abs(y[-1] - osc_exact(10)).max())
        assert errs[-1] < 20 * tol
    assert errs[0] > errs[1] > errs[2]


def test_stiff_prothero_robinson():
    """y' = lam (y - cos t) - sin t, lam = -1e6: Radau takes few steps and stays accurate."""
    lam = -1e6
    f = lambda t, y: np.array([lam * (y[0] - np.cos(t)) - np.sin(t)])
    t, y, r = I.solve(f, (0, 10), [1.0], method="radau5", rtol=1e-6, atol=1e-9)
    assert r.nsteps < 60
    assert abs(y[-1, 0] - np.cos(10)) < 1e-6
    # initial condition off the slow manifold: fast transient is damped (L-stability)
    t, y, r = I.solve(f, (0, 1), [2.0], method="radau5", rtol=1e-6, atol=1e-9)
    assert abs(y[-1, 0] - np.cos(1)) < 1e-6


def test_stiff_linear_system_exact():
    """Stiff RL-RC type linear system against the matrix exponential."""
    from scipy.linalg import expm
    Amat = np.array([[-1e5, 1e5, 0.0], [10.0, -20.0, 10.0], [0.0, 1.0, -1.0]])
    y0 = np.array([1.0, 0.0, -1.0])
    f = lambda t, y: Amat @ y
    t, y, r = I.solve(f, (0, 2), y0, method="radau5", rtol=1e-8, atol=1e-11)
    ex = expm(Amat * 2) @ y0
    assert np.abs(y[-1] - ex).max() < 1e-7
    assert r.nsteps < 600        # SciPy Radau needs ~440 for the same tolerances


def test_nonlinear_against_scipy():
    def vdp(t, y):
        return np.array([y[1], 50 * (1 - y[0] ** 2) * y[1] - y[0]])
    ref = solve_ivp(vdp, (0, 5), [2.0, 0.0], method="Radau", rtol=1e-11, atol=1e-13).y[:, -1]
    for method in ("dopri5", "radau5"):
        t, y, _ = I.solve(vdp, (0, 5), [2.0, 0.0], method=method, rtol=1e-8, atol=1e-10)
        assert np.abs(y[-1] - ref).max() < 2e-6


@pytest.mark.parametrize("method", ["dopri5", "radau5"])
def test_event_location(method):
    """Falling zero crossing of cos(t) at pi/2, located on the dense output."""
    ev = lambda t, y: np.array([y[0], 5.0])
    t, y, r = I.solve(osc, (0, 10), [1, 0], method=method, rtol=1e-9, atol=1e-11, events=ev)
    assert r.event == 0
    assert abs(t[-1] - np.pi / 2) < 1e-8
    assert abs(y[-1, 0]) < 1e-8


@pytest.mark.parametrize("method", ["dopri5", "radau5"])
def test_dense_output_accuracy(method):
    t, y, r = I.solve(osc, (0, 1.0), [1, 0], method=method, rtol=1e-8, atol=1e-10, h0=0.2)
    # rebuild one step and sample the interpolant
    y0, f0 = np.array([1.0, 0.0]), osc(0, np.array([1.0, 0.0]))
    h = 0.1
    if method == "dopri5":
        _, _, _, K = I._dopri_step(osc, 0.0, y0, h, f0)
        dense = I._DenseDP(0.0, h, y0, K)
    else:
        st = I._RadauState()
        _, _, _, Zs, _ = I._radau_step(osc, 0.0, y0, h, f0, st, np.full(2, 1e-13), 1e-3)
        dense = I._DenseRadau(0.0, h, y0, Zs)
    for s in (0.25, 0.5, 0.8):
        assert np.abs(dense(s * h) - osc_exact(s * h)).max() < 5e-7
