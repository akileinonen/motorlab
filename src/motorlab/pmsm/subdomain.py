"""Exact slotted open-circuit field by the subdomain (harmonic) method.

Infinitely permeable iron, 2-D, vector potential A_z with
``B_r = (1/r) dA/dtheta``, ``B_theta = -dA/dr``.  Three kinds of region:

* magnet ring  (R_r .. R_m):  laplace(A) = -(mu0/r) sum_k (M_tk + k M_rk) sin(k(theta - alpha))
* air gap      (R_m .. R_s):  laplace(A) = 0
* Q slots, each a radial-sided slot of angular width ``beta = b_o / R_s``
  between R_s and the slot bottom R_b (the widening of real slots behind the
  tooth tips is ignored; the field has decayed by exp(-pi h_tip / b_o) there).

Slot j (centre theta_j, x = theta - theta_j + beta/2), with H_r = 0 on the
slot walls and H_theta = 0 on the slot bottom:

    A_j = A0_j + sum_m A_jm w_m(r) cos(F_m x),    F_m = m pi / beta,
    w_m(r) = cosh(F_m ln(r/R_b)) / cosh(F_m ln(R_s/R_b))

Gap, per harmonic k, cos and sin parts:  A = [a u(r) + b v(r)] cos / sin (k theta),
u = (r/R_hi)^k, v = (r/R_lo)^(-k).

Magnet: homogeneous part f(r) = (r/R_r)^k + (r/R_r)^(-k) (zero slope at the
rotor iron) plus a particular solution Pi_k(r) sin(k(theta - alpha)),

    Pi_k = c_k r + e_k (r/R_r)^(-s k),  c_k = mu0 (M_tk + k M_rk) / (k^2 - 1),
    e_k chosen so that -Pi'(R_r) = mu0 M_tk   (H_theta = 0 on the rotor iron)
    (k = 1:  c_1 r ln(r/R_r),  c_1 = -mu0 (M_t1 + M_r1) / 2)

Interface at R_m: A continuous and dA_gap/dr = (dA_mag/dr + mu0 M_theta) / mu_r.
Eliminating the magnet and gap unknowns gives, per harmonic, a relation on the
bore between X = A(R_s) and Y = dA/dr(R_s):

    Y_k = p_k X_k + q_k Gamma_k * (sin(k alpha) | -cos(k alpha))

On the bore, Y vanishes on the teeth and equals the slot field in the
openings, and A is continuous across each opening.  Projecting both conditions
(Galerkin) eliminates the slot unknowns:

    Y = (2 / (pi beta)) G diag(w'_m) G^T X,     G = slot-mode / gap-harmonic overlap integrals

so  ``(N - P) X = q Gamma`` is one dense linear system whose matrix does not
depend on the rotor position; it is factorised once and solved for all
positions.  Torque follows from the Maxwell stress in the gap,

    T = sgn * (pi L r / mu0) sum_k k (A_ck A_sk' - A_sk A_ck')     (any gap radius r),

and the flux linkage of a coil from the slot constants A0_j.
"""
from __future__ import annotations

from math import pi, gcd, log

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from ..core.materials import MU0
from .field import magnetization_harmonics, _sinc


class SubdomainModel:
    def __init__(self, machine, T_magnet: float = 20.0, n_slot_modes: int = 8,
                 k_max: int | None = None, slot_opening: float | None = None):
        self.m = machine
        g = machine.geom
        self.g = g
        self.T_magnet = T_magnet
        Q, p = g.slots, g.p
        self.t = gcd(Q, p)
        b0 = slot_opening if slot_opening is not None else g.slot_opening
        self.beta = beta = b0 / g.R_s
        M = n_slot_modes
        F = np.arange(1, M + 1) * pi / beta
        if k_max is None:
            k_max = int(min(max(3.0 * F[-1], 40 * p), 1400 * self.t))
        K = max(k_max // self.t, 4)
        k = self.t * np.arange(1, K + 1, dtype=float)
        self.k, self.F = k, F
        Rs, Rm, Rr, Rb = g.R_s, g.R_m, g.R_r, g.R_slot_bottom
        s = float(g.sgn)
        mu_r = machine.magnet.mu_r
        R_hi, R_lo = max(Rm, Rs), min(Rm, Rs)
        self.R_hi, self.R_lo = R_hi, R_lo

        def u(r):
            return (r / R_hi) ** k

        def v(r):
            return (r / R_lo) ** (-k)

        def du(r):
            return k / r * u(r)

        def dv(r):
            return -k / r * v(r)
        self._u, self._v, self._du, self._dv = u, v, du, dv

        # ---- magnet source terms ------------------------------------------
        n = k / p
        is_pm = (np.abs(n - np.round(n)) < 1e-9) & (np.round(n).astype(int) % 2 == 1)
        Mr = np.zeros_like(k)
        Mt = np.zeros_like(k)
        if is_pm.any():
            mr, mt = magnetization_harmonics(machine.magnet.Br(T_magnet), p, g.magnet_arc_ratio,
                                             np.round(n[is_pm]).astype(int), g.magnetization)
            Mr[is_pm], Mt[is_pm] = mr, mt
        x = Rm / Rr
        one = np.abs(k - 1.0) < 1e-9
        k_safe = np.where(one, 2.0, k)
        c = np.where(one, -MU0 * (Mt + Mr) / 2.0, MU0 * (Mt + k * Mr) / (k_safe ** 2 - 1.0))
        dec = x ** (-s * k)                                     # (R_m/R_r)^(-s k) <= 1
        # k != 1: Pi = c r + e (r/R_r)^(-s k), e = (c + mu0 Mt) R_r / (s k)
        e = (c + MU0 * Mt) * Rr / (s * k)
        Pi = np.where(one, c * Rm * log(x) + s * Rr * (c + MU0 * Mt) * dec, c * Rm + e * dec)
        dPi = np.where(one, c * (log(x) + 1.0) - (c + MU0 * Mt) * dec / x * 1.0,
                       c + e * (-s * k / Rm) * dec)
        # k = 1 derivative of e (r/R_r)^(-s): e = s R_r (c + mu0 Mt) -> d/dr = -(c + mu0 Mt) (r/R_r)^(-s-1)
        if one.any():
            dPi[one] = c[one] * (log(x) + 1.0) - (c[one] + MU0 * Mt[one]) * x ** (-s - 1.0)
        fpf = k / Rm * np.tanh(k * log(x))                      # f'/f at R_m
        Gamma = (Pi * fpf - dPi - MU0 * Mt) / mu_r
        self.Gamma = Gamma

        # ---- bore relation Y = p X + q Gamma ----------------------------------
        phi = fpf / mu_r
        us, vs, dus, dvs = u(Rs), v(Rs), du(Rs), dv(Rs)
        rho_u = du(Rm) - u(Rm) * phi
        rho_v = dv(Rm) - v(Rm) * phi
        D = us * rho_v - vs * rho_u
        self._us, self._vs, self._rho_u, self._rho_v, self._D = us, vs, rho_u, rho_v, D
        self.p_k = (dus * rho_v - dvs * rho_u) / D
        self.q_k = (dvs * us - dus * vs) / D

        # ---- slot overlap integrals ---------------------------------------------
        theta0 = 2 * pi * np.arange(Q) / Q - beta / 2          # slot start angles
        sign = (-1.0) ** np.arange(1, M + 1)
        kk, FF = k[:, None], F[None, :]
        den = kk ** 2 - FF ** 2
        res = np.abs(den) < 1e-9 * kk ** 2
        E = kk * (sign[None, :] * np.exp(1j * kk * beta) - 1.0) / (1j * np.where(res, 1.0, den))
        E = np.where(res, beta / 2, E)                           # (K, M)
        ph = np.exp(1j * np.outer(k, theta0))                    # (K, Q)
        Z = ph[:, :, None] * E[:, None, :]                       # (K, Q, M): Ic + j Is
        G = np.concatenate([Z.real, Z.imag], axis=0).reshape(2 * len(k), Q * M)
        dw = F / Rs * np.tanh(F * log(Rs / Rb))                  # w_m'(R_s)
        N = (2.0 / (pi * beta)) * (G * np.tile(dw, Q)[None, :]) @ G.T
        Pm = np.concatenate([self.p_k, self.p_k])
        self._lu = lu_factor(N - np.diag(Pm))
        E0 = (np.exp(1j * k * beta) - 1.0) / (1j * k)            # m = 0 overlap
        self._Z0 = ph * E0[:, None]                               # (K, Q)
        self._G = G
        self._Q, self._M = Q, M

    # ------------------------------------------------------------------
    def solve(self, alpha) -> dict:
        """Bore coefficients for rotor angle(s) alpha [rad mech].

        Returns arrays with a leading axis over alpha: Xc, Xs (A on the bore),
        Yc, Ys (dA/dr on the bore) per harmonic, and A0 per slot.
        """
        alpha = np.atleast_1d(np.asarray(alpha, float))
        k = self.k
        K = len(k)
        ka = np.outer(alpha, k)
        qG = self.q_k * self.Gamma
        rhs = np.concatenate([qG * np.sin(ka), -qG * np.cos(ka)], axis=1)       # (na, 2K)
        X = lu_solve(self._lu, rhs.T).T
        Xc, Xs = X[:, :K], X[:, K:]
        Yc = self.p_k * Xc + qG * np.sin(ka)
        Ys = self.p_k * Xs - qG * np.cos(ka)
        A0 = (Xc @ self._Z0.real + Xs @ self._Z0.imag) / self.beta              # (na, Q)
        return {"alpha": alpha, "Xc": Xc, "Xs": Xs, "Yc": Yc, "Ys": Ys, "A0": A0}

    def _gap_coefficients(self, sol):
        """(a, b, c, d) of A = [a u + b v] cos + [c u + d v] sin in the gap."""
        k = self.k
        ka = np.outer(sol["alpha"], k)
        Gs, Gc = self.Gamma * np.sin(ka), -self.Gamma * np.cos(ka)
        a = (sol["Xc"] * self._rho_v - self._vs * Gs) / self._D
        b = (self._us * Gs - self._rho_u * sol["Xc"]) / self._D
        c = (sol["Xs"] * self._rho_v - self._vs * Gc) / self._D
        d = (self._us * Gc - self._rho_u * sol["Xs"]) / self._D
        return a, b, c, d

    def torque(self, alpha, r: float | None = None) -> np.ndarray:
        """Torque on the rotor [N m] at rotor angle(s) alpha (open circuit = cogging, no skew)."""
        g = self.g
        sol = self.solve(alpha)
        r = 0.5 * (g.R_m + g.R_s) if r is None else r
        a, b, c, d = self._gap_coefficients(sol)
        u, v, du, dv = self._u(r), self._v(r), self._du(r), self._dv(r)
        Ac, As = a * u + b * v, c * u + d * v
        dAc, dAs = a * du + b * dv, c * du + d * dv
        T_inner = pi * g.stack_length * r / MU0 * np.sum(self.k * (Ac * dAs - As * dAc), axis=1)
        return g.sgn * T_inner

    def gap_field(self, alpha: float, r: float, theta: np.ndarray):
        """(B_r, B_theta) [T] in the air gap at radius r."""
        sol = self.solve(alpha)
        a, b, c, d = (x[0] for x in self._gap_coefficients(sol))
        k = self.k
        u, v, du, dv = self._u(r), self._v(r), self._du(r), self._dv(r)
        Ac, As, dAc, dAs = a * u + b * v, c * u + d * v, a * du + b * dv, c * du + d * dv
        ck, sk = np.cos(np.outer(theta, k)), np.sin(np.outer(theta, k))
        Br = (-(sk * (k * Ac)) + ck * (k * As)).sum(axis=1) / r
        Bt = -(ck * dAc + sk * dAs).sum(axis=1)
        return Br, Bt

    def flux_linkage(self, alpha) -> np.ndarray:
        """Open-circuit phase flux linkages [Wb] including slotting, shape (3, n)."""
        sol = self.solve(alpha)
        C = self.m.winding.conductor_matrix()
        return self.m.turns_eff * self.g.stack_length * (C @ sol["A0"].T)

    def cogging(self, n_points: int = 48) -> dict:
        """Cogging torque over one period (lcm(Qs, 2p) per revolution), skew included."""
        NL = self.m.winding.cogging_periods_per_rev
        alpha = np.linspace(0, 2 * pi / NL, n_points, endpoint=False)
        T = self.torque(alpha)
        skew = self.g.skew_deg
        if skew:
            h = np.fft.rfft(T)
            order = np.arange(len(h)) * NL
            T = np.fft.irfft(h * _sinc(order * np.deg2rad(skew) / 2.0), n=n_points)
        return {"alpha": alpha, "torque": T, "peak": float(np.abs(T).max()),
                "peak_to_peak": float(np.ptp(T))}
