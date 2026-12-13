"""ODE integrators for the drive simulation, with dense output and event location.

Two one-step methods are provided, both with embedded error estimates,
adaptive step size and a continuous extension used to locate events:

``dopri5``
    Dormand-Prince explicit Runge-Kutta 5(4) with the 4th-order dense output
    of Shampine.  Used for switched-inverter simulations, where the time
    between switching instants is far shorter than any time constant.

``radau5``
    3-stage Radau IIA collocation (order 5, stage order 3, L-stable and
    stiffly accurate) with a simplified Newton iteration and the embedded
    3rd-order error estimator of Hairer & Wanner (Solving ODEs II, IV.8).
    Used when the problem is stiff: averaged-inverter runs over mechanical
    time scales, small L/R, DC-link RC networks.

Both are verified in ``tests/drive/test_drive_integrate.py``: observed order of
convergence against closed-form solutions, stiff test problems
(Prothero-Robinson), event-time accuracy and agreement with SciPy.

The solvers work on one *smooth segment* at a time: the hybrid simulation
(:mod:`motorlab.drive.sim`) restarts them at every discontinuity, so the
right-hand side seen by a step is always smooth and the formal order holds.
"""
from __future__ import annotations

from math import sqrt

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.optimize import brentq

# --------------------------------------------------------------------------
# Dormand-Prince 5(4)
# --------------------------------------------------------------------------
_DP_C = np.array([0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0])
_DP_A = [
    np.array([]),
    np.array([1 / 5]),
    np.array([3 / 40, 9 / 40]),
    np.array([44 / 45, -56 / 15, 32 / 9]),
    np.array([19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729]),
    np.array([9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656]),
    np.array([35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84]),
]
_DP_B = _DP_A[6]
# b - b_hat (5th minus embedded 4th order weights), 7 stages (FSAL)
_DP_E = np.array([-71 / 57600, 0.0, 71 / 16695, -71 / 1920, 17253 / 339200, -22 / 525, 1 / 40])
# dense output: y(t0 + s h) = y0 + h * K^T (P @ [s, s^2, s^3, s^4])
_DP_P = np.array([
    [1, -8048581381 / 2820520608, 8663915743 / 2820520608, -12715105075 / 11282082432],
    [0, 0, 0, 0],
    [0, 131558114200 / 32700410799, -68118460800 / 10900136933, 87487479700 / 32700410799],
    [0, -1754552775 / 470086768, 14199869525 / 1410260304, -10690763975 / 1880347072],
    [0, 127303824393 / 49829197408, -318862633887 / 49829197408, 701980252875 / 199316789632],
    [0, -282668133 / 205662961, 2019193451 / 616988883, -1453857185 / 822651844],
    [0, 40617522 / 29380423, -110615467 / 29380423, 69997945 / 29380423]])


class _DenseDP:
    __slots__ = ("t0", "h", "y0", "Q")

    def __init__(self, t0, h, y0, K):
        self.t0, self.h, self.y0 = t0, h, y0
        self.Q = K.T @ _DP_P                       # (n, 4)

    def __call__(self, t):
        s = (t - self.t0) / self.h
        return self.y0 + self.h * (self.Q @ np.array([s, s * s, s ** 3, s ** 4]))


def _dopri_step(f, t, y, h, f0):
    n = y.size
    K = np.empty((7, n))
    K[0] = f0
    for i in range(1, 7):
        K[i] = f(t + _DP_C[i] * h, y + h * (_DP_A[i] @ K[:i]))
    y_new = y + h * (_DP_B @ K[:6])
    # K[6] was evaluated at y_new (FSAL)
    err = h * (_DP_E @ K)
    return y_new, K[6], err, K


# --------------------------------------------------------------------------
# Radau IIA, 3 stages
# --------------------------------------------------------------------------
_S6 = sqrt(6.0)
_RD_C = np.array([(4 - _S6) / 10, (4 + _S6) / 10, 1.0])
_RD_A = np.array([
    [(88 - 7 * _S6) / 360, (296 - 169 * _S6) / 1800, (-2 + 3 * _S6) / 225],
    [(296 + 169 * _S6) / 1800, (88 + 7 * _S6) / 360, (-2 - 3 * _S6) / 225],
    [(16 - _S6) / 36, (16 + _S6) / 36, 1 / 9]])
_RD_E = np.array([-13 - 7 * _S6, -13 + 7 * _S6, -1.0]) / 3
_RD_MU = 3 + 3 ** (2 / 3) - 3 ** (1 / 3)          # real eigenvalue of A^-1
# Lagrange basis on nodes (0, c1, c2, 1) for the collocation polynomial of Z
_RD_NODES = np.array([0.0, _RD_C[0], _RD_C[1], 1.0])


class _DenseRadau:
    __slots__ = ("t0", "h", "y0", "Z")

    def __init__(self, t0, h, y0, Z):
        self.t0, self.h, self.y0, self.Z = t0, h, y0, Z

    def __call__(self, t):
        s = (t - self.t0) / self.h
        x = _RD_NODES
        out = self.y0.copy()
        for i in (1, 2, 3):
            li = 1.0
            for m in range(4):
                if m != i:
                    li *= (s - x[m]) / (x[i] - x[m])
            out = out + li * self.Z[i - 1]
        return out


def numerical_jacobian(f, t, y, f0, scale):
    n = y.size
    J = np.empty((n, n))
    for k in range(n):
        d = 1e-7 * max(abs(y[k]), scale[k])
        yp = y.copy()
        yp[k] += d
        J[:, k] = (f(t, yp) - f0) / d
    return J


class _RadauState:
    """Jacobian and LU factors reused across steps while they remain valid."""
    __slots__ = ("J", "h", "LU", "LU_real", "fresh")

    def __init__(self):
        self.J = None
        self.h = None
        self.LU = None
        self.LU_real = None
        self.fresh = False


def _radau_step(f, t, y, h, f0, st: _RadauState, scale, newton_tol, jac=None):
    """One Radau IIA step.  Returns (ok, y_new, err, Z, n_iter)."""
    n = y.size
    if st.J is None:
        st.J = jac(t, y) if jac is not None else numerical_jacobian(f, t, y, f0, scale)
        st.fresh = True
        st.h = None
    if st.h != h:
        M = np.eye(3 * n) - h * np.kron(_RD_A, st.J)
        st.LU = lu_factor(M)
        st.LU_real = lu_factor(_RD_MU / h * np.eye(n) - st.J)
        st.h = h
    Z = np.zeros((3, n))
    F = np.empty((3, n))
    dnorm_old = None
    converged = False
    for it in range(8):
        for i in range(3):
            F[i] = f(t + _RD_C[i] * h, y + Z[i])
        res = Z - h * (_RD_A @ F)
        dZ = lu_solve(st.LU, -res.ravel()).reshape(3, n)
        Z += dZ
        dnorm = sqrt(np.mean((dZ / scale) ** 2))
        if dnorm_old is not None and dnorm_old > 0:
            rate = dnorm / dnorm_old
            if rate >= 1.0:
                break
            if rate / (1 - rate) * dnorm < newton_tol:
                converged = True
                break
        elif dnorm < 1e-3 * newton_tol or dnorm == 0.0:
            converged = True
            break
        dnorm_old = dnorm
    if not converged:
        return False, None, None, None, it + 1
    y_new = y + Z[2]
    ZE = (_RD_E @ Z) / h
    err = lu_solve(st.LU_real, f0 + ZE)
    # filtered estimate (Hairer & Wanner eq. IV.8.20): removes the stiff overestimate
    if sqrt(np.mean((err / scale) ** 2)) > 1.0:
        err = lu_solve(st.LU_real, f(t, y + err) + ZE)
    return True, y_new, err, Z, it + 1


# --------------------------------------------------------------------------
# segment driver
# --------------------------------------------------------------------------
class SegmentResult:
    __slots__ = ("t", "y", "event", "h_next", "nfev", "nsteps", "nrej")

    def __init__(self):
        self.t = []
        self.y = []
        self.event = None       # index of the terminal event that fired, or None
        self.h_next = None
        self.nfev = 0
        self.nsteps = 0
        self.nrej = 0


def integrate_segment(f, t0, y0, t1, *, method="dopri5", rtol=1e-6, atol=1e-9,
                      h0=None, h_max=np.inf, events=None, jac=None,
                      radau_state=None, max_steps=10_000_000):
    """Integrate y' = f(t, y) from t0 to t1 (smooth right-hand side).

    events : callable (t, y) -> array, or None.  The integration stops at the
        first time any component changes from >= 0 to < 0 (falling zero
        crossing).  The event time is refined on the dense output to machine
        precision of the interpolant.

    Returns a :class:`SegmentResult` with the accepted step end points (the
    initial point is not included).
    """
    y = np.array(y0, dtype=float)
    atol = np.broadcast_to(np.asarray(atol, float), y.shape)
    t = float(t0)
    res = SegmentResult()
    span = t1 - t0
    if span <= 0:
        res.h_next = h0
        return res
    nfev = [0]

    def fun(tt, yy):
        nfev[0] += 1
        return f(tt, yy)

    f0 = fun(t, y)
    radau = method == "radau5"
    if not radau and method != "dopri5":
        raise ValueError("method must be 'dopri5' or 'radau5'")
    order_exp = -0.25 if radau else -0.2
    if h0 is None:
        sc = atol + rtol * np.abs(y)
        d0 = sqrt(np.mean((y / sc) ** 2))
        d1 = sqrt(np.mean((f0 / sc) ** 2))
        h = 0.01 * d0 / d1 if (d0 > 1e-5 and d1 > 1e-5) else 1e-6 * max(span, 1e-12)
        h = min(h, span)
    else:
        h = min(h0, span)
    h = min(h, h_max)
    st = radau_state if radau_state is not None else _RadauState()
    if radau:
        st.J = None            # new segment: the mode (hence J) may have changed
    g0 = events(t, y) if events is not None else None
    tiny = 16 * np.finfo(float).eps
    h_keep = h
    while True:
        if res.nsteps + res.nrej > max_steps:
            raise RuntimeError("integrate_segment: too many steps")
        last = False
        if t + h >= t1 - tiny * max(abs(t1), 1.0) * 4:
            h = t1 - t
            last = True
        if h <= tiny * max(abs(t), 1e-300):
            raise RuntimeError(f"integrate_segment: step size underflow at t={t}")
        scale = atol + rtol * np.abs(y)
        if radau:
            ok, y_new, err, Z, nit = _radau_step(fun, t, y, h, f0, st, scale,
                                                 newton_tol=max(10 * tiny / rtol, min(0.03, sqrt(rtol))),
                                                 jac=jac)
            if not ok:
                if not st.fresh:
                    st.J = None            # retry with a fresh Jacobian first
                else:
                    h *= 0.5
                    st.fresh = False
                res.nrej += 1
                continue
        else:
            y_new, f_new, err, K = _dopri_step(fun, t, y, h, f0)
        scale_e = atol + rtol * np.maximum(np.abs(y), np.abs(y_new))
        en = sqrt(np.mean((err / scale_e) ** 2))
        if not np.isfinite(en):
            h *= 0.25
            res.nrej += 1
            continue
        if en > 1.0:
            h *= max(0.2, 0.9 * en ** order_exp)
            res.nrej += 1
            if radau:
                st.fresh = False if st.fresh else st.fresh
            continue
        # accepted
        dense = _DenseRadau(t, h, y, Z) if radau else _DenseDP(t, h, y, K)
        t_new = t1 if last else t + h
        fired = None
        if events is not None:
            g1 = events(t_new, y_new)
            cand = np.nonzero((g0 >= 0) & (g1 < 0))[0]
            if cand.size:
                t_ev, fired = t_new, None
                for idx in cand:
                    gi = lambda tt: events(tt, dense(tt))[idx]
                    ta = t
                    if g0[idx] == 0.0:
                        # the function starts exactly on zero (e.g. a path that has just
                        # begun to conduct): look for the crossing after it has left zero
                        ta = None
                        for frac in (1e-6, 1e-3, 0.1, 0.5):
                            tb = t + frac * (t_new - t)
                            if gi(tb) > 0:
                                ta = tb
                                break
                    if ta is None:
                        te = t
                    else:
                        te = brentq(gi, ta, t_new, xtol=4 * tiny * max(abs(t_new), 1e-30), rtol=4 * tiny)
                    if fired is None or te < t_ev:
                        t_ev, fired = te, int(idx)
                # step to just past the root so that the event has happened
                y_new = dense(t_ev)
                t_new = t_ev
        res.nsteps += 1
        res.t.append(t_new)
        res.y.append(y_new)
        fac = 5.0 if en == 0 else min(5.0, max(0.2, 0.9 * en ** order_exp))
        if not last:
            h_keep = min(h * fac, h_max)
        else:
            h_keep = max(h_keep, min(h * fac, h_max))
        if fired is not None:
            res.event = fired
            break
        if last:
            break
        t, y = t_new, y_new
        if radau:
            f0 = fun(t, y)
            if nit > 3 or fac < 0.9 or fac > 1.5:
                # refresh the Jacobian when convergence was slow; refactor on step change
                if nit > 3:
                    st.J = None
                h = h_keep
            # else keep h (and the LU factors)
            st.fresh = False
        else:
            f0 = f_new
            h = h_keep
        g0 = g1 if events is not None else None
    res.h_next = h_keep
    res.nfev = nfev[0]
    return res


def solve(f, t_span, y0, *, method="dopri5", rtol=1e-6, atol=1e-9, h0=None, h_max=np.inf,
          events=None, jac=None):
    """Convenience wrapper: integrate over t_span, return (t, y) arrays incl. the start."""
    r = integrate_segment(f, t_span[0], y0, t_span[1], method=method, rtol=rtol, atol=atol,
                          h0=h0, h_max=h_max, events=events, jac=jac)
    t = np.concatenate([[t_span[0]], r.t])
    y = np.vstack([np.asarray(y0, float)[None, :], np.array(r.y).reshape(len(r.t), -1)])
    return t, y, r
