"""Rotor-frame (dq) model of the equivalent star machine and analytic steady state.

Continuous-time model with ideal (averaged) voltages, used for fast studies
and as an independent formulation against which the phase-variable model is
validated.  With the amplitude-invariant Park transform K(theta) applied to
the star-equivalent machine:

    v_d = R i_d + L_d di_d/dt - w L_q i_q + w k_d(theta)
    v_q = R i_q + L_q di_q/dt + w L_d i_d + w k_q(theta)
    T   = 3/2 p [ k_d i_d + k_q i_q + (L_d - L_q) i_d i_q ] + T_cog

where (k_d, k_q) = K(theta) dpsi_abc/dtheta is the back-EMF per rad/s
electrical in the rotor frame.  For a sinusoidal machine k_d = 0, k_q = psi_m;
EMF harmonics 6k -+ 1 appear as ripple of order 6k.  (Triplen harmonics have
no dq component: with an isolated star point they do nothing, in a delta
they drive a circulating current that only the phase-variable model has.)
"""
from __future__ import annotations

from math import pi, sqrt

import numpy as np
from scipy.optimize import brentq

from .integrate import integrate_segment
from .machine import DriveMachine, _PH


class DQModel:
    def __init__(self, machine: DriveMachine):
        st = machine.star
        self.m = machine
        self.R, self.Ld, self.Lq, self.psi, self.p = st["R"], st["Ld"], st["Lq"], st["psi_m"], st["p"]
        c = machine.star_psi_h
        n = np.arange(1, c.size + 1)
        shift = np.exp(-1j * np.outer(_PH, n))
        self._n = n
        self._dpsiM = shift * (c * 1j * n)[None, :]

    def emf_dq(self, theta: float):
        """(k_d, k_q): back-EMF per electrical rad/s in the rotor frame at angle theta."""
        e = (self._dpsiM @ np.exp(1j * self._n * theta)).real
        th = theta - _PH
        return 2 / 3 * float(np.cos(th) @ e), -2 / 3 * float(np.sin(th) @ e)

    def torque(self, i_d, i_q, theta):
        kd, kq = self.emf_dq(theta)
        offs = self.m.star["angle_offset"]
        return 1.5 * self.p * (kd * i_d + kq * i_q + (self.Ld - self.Lq) * i_d * i_q) \
            + self.m.cogging((theta - offs) / self.p)

    def rhs(self, t, y, v_dq, load=None, fixed_speed=False, J=None):
        i_d, i_q, w, th = y
        we = self.p * w
        v_d, v_q = v_dq(t, y) if callable(v_dq) else v_dq
        kd, kq = self.emf_dq(th)
        did = (v_d - self.R * i_d + we * self.Lq * i_q - we * kd) / self.Ld
        diq = (v_q - self.R * i_q - we * self.Ld * i_d - we * kq) / self.Lq
        if fixed_speed:
            dw = 0.0
        else:
            Tl = load(t, w, th / self.p) if load is not None else 0.0
            dw = (self.torque(i_d, i_q, th) - self.m.friction(w) - Tl) / (J or self.m.J)
        return np.array([did, diq, dw, we])

    def simulate(self, v_dq, t_end, *, y0=(0.0, 0.0, 0.0, 0.0), load=None, fixed_speed=False,
                 J=None, method="radau5", rtol=1e-7, atol=None, h_max=np.inf):
        """Integrate; y = (i_d, i_q, omega_m, theta_e).  Returns (t, y)."""
        if atol is None:
            atol = rtol * np.array([1e-2, 1e-2, 1e-2, 1e-3])
        f = lambda t, y: self.rhs(t, y, v_dq, load, fixed_speed, J)
        r = integrate_segment(f, 0.0, np.array(y0, float), t_end, method=method, rtol=rtol,
                              atol=atol, h_max=h_max)
        return np.concatenate([[0.0], r.t]), np.vstack([np.array(y0, float), np.array(r.y)])

    # ------------------------------------------------------------ steady state
    def steady_currents(self, omega_m: float, v_d: float, v_q: float):
        """Fundamental steady-state (i_d, i_q) for given voltages (phasor solution)."""
        we = self.p * omega_m
        Amat = np.array([[self.R, -we * self.Lq], [we * self.Ld, self.R]])
        return tuple(np.linalg.solve(Amat, [v_d, v_q - we * self.psi]))

    def steady_voltages(self, omega_m: float, i_d: float, i_q: float):
        we = self.p * omega_m
        return (self.R * i_d - we * self.Lq * i_q, self.R * i_q + we * (self.Ld * i_d + self.psi))

    def torque_fund(self, i_d, i_q):
        return 1.5 * self.p * (self.psi * i_q + (self.Ld - self.Lq) * i_d * i_q)

    def operating_point(self, omega_m: float, torque: float, v_max: float, i_max: float) -> dict:
        """Minimum-current steady state delivering ``torque`` at ``omega_m``.

        MTPA when the voltage allows it, otherwise the point on the voltage
        limit |v| = v_max with the least negative i_d (field weakening).
        ``feasible`` is False when the current or voltage limit prevents it.
        """
        dL = self.Lq - self.Ld
        k = 1.5 * self.p

        def iq_for(i_d):
            den = k * (self.psi - dL * i_d)
            return torque / den if den > 0 else float("inf")

        def vmag(i_d):
            v = self.steady_voltages(omega_m, i_d, iq_for(i_d))
            return sqrt(v[0] ** 2 + v[1] ** 2)

        # MTPA: minimise i_d^2 + i_q^2 on the torque hyperbola
        if abs(dL) < 1e-12 * self.Lq:
            id0 = 0.0
        else:
            from scipy.optimize import minimize_scalar
            lo = -4 * max(i_max, abs(torque) / (k * self.psi) if self.psi else i_max)
            id0 = minimize_scalar(lambda x: x * x + iq_for(x) ** 2, bounds=(lo, 0.0) if dL > 0 else (0.0, -lo),
                                  method="bounded", options={"xatol": 1e-10}).x
        i_d = id0
        fw = False
        if vmag(id0) > v_max:
            fw = True
            lo = -self.psi / self.Ld if self.Ld > 0 else -i_max      # characteristic current
            lo = min(lo, -i_max) * 1.0
            xs = np.linspace(id0, lo, 400)
            vs = np.array([vmag(x) for x in xs])
            below = np.nonzero(vs <= v_max)[0]
            if below.size == 0:
                i_d = float(xs[np.argmin(vs)])
            else:
                j = below[0]
                i_d = brentq(lambda x: vmag(x) - v_max, xs[j - 1], xs[j], xtol=1e-12)
        i_q = iq_for(i_d)
        v_d, v_q = self.steady_voltages(omega_m, i_d, i_q)
        i_mag, v_mag = sqrt(i_d ** 2 + i_q ** 2), sqrt(v_d ** 2 + v_q ** 2)
        return {"i_d": i_d, "i_q": i_q, "v_d": v_d, "v_q": v_q, "i_peak": i_mag, "v_peak": v_mag,
                "field_weakening": fw,
                "feasible": bool(i_mag <= i_max * (1 + 1e-9) and v_mag <= v_max * (1 + 1e-6)),
                "power_factor": (v_d * i_d + v_q * i_q) / (v_mag * i_mag) if v_mag * i_mag > 0 else 1.0,
                "P_copper": 1.5 * self.R * i_mag ** 2,
                "P_mech": torque * omega_m}
