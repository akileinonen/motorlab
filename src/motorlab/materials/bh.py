"""Single-valued (anhysteretic) B-H curves for nonlinear field solvers.

Construction
------------
Inside the tabulated range H(B) is a shape-preserving piecewise cubic Hermite
interpolant (PCHIP, Fritsch & Carlson 1980): C1 and strictly increasing, so
the magnetic energy density w(B) = int H dB is strictly convex and Newton
iterations on the reluctivity nu(B^2) are well posed.

Above the last table point (B_n, H_n) the curve follows the 1/H law of
approach to saturation,

    J(H) = Js - c / (H - H0),            B = mu0 H + J(H),

with c and H0 fixed by continuity of J and dJ/dH at H_n:

    H_n - H0 = (Js - J_n) / J'_n,        c = (Js - J_n)^2 / J'_n.

Hence the whole curve is C1, dB/dH > mu0 everywhere, dB/dH -> mu0 and
J -> Js as H -> inf.  Solving B = mu0 H + Js - c/(H - H0) for x = H - H0:

    mu0 x^2 + q x - c = 0,   q = mu0 H0 + Js - B,
    x = 2c / (q + sqrt(q^2 + 4 mu0 c))          (cancellation-free form).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import PchipInterpolator

MU0 = 4e-7 * math.pi
NU0 = 1.0 / MU0


class BHCurve:
    """Monotone C1 B-H curve valid for any flux density.

    Parameters
    ----------
    B, H : increasing table starting at (0, 0) [T], [A/m].
    Js   : saturation polarisation [T]; must exceed J at the last point.
    """

    def __init__(self, B, H, Js: float, name: str = ""):
        B = np.asarray(B, dtype=float)
        H = np.asarray(H, dtype=float)
        if B.ndim != 1 or B.shape != H.shape or B.size < 3:
            raise ValueError("B and H must be 1-D arrays of equal length >= 3")
        if B[0] != 0.0 or H[0] != 0.0:
            raise ValueError("table must start at (0, 0)")
        dB, dH = np.diff(B), np.diff(H)
        if np.any(dB <= 0) or np.any(dH <= 0):
            raise ValueError(f"{name}: B and H must be strictly increasing")
        if np.any(dB / dH <= MU0):
            raise ValueError(f"{name}: table has a chord with dB/dH <= mu0 (unphysical)")
        self.name = name
        self.B_table, self.H_table = B, H
        self.Js = float(Js)
        self._p = PchipInterpolator(B, H)
        self._dp = self._p.derivative()
        self._ip = self._p.antiderivative()
        self.B_max, self.H_max = float(B[-1]), float(H[-1])
        s_n = float(self._dp(self.B_max))
        J_n = self.B_max - MU0 * self.H_max
        if not 0.0 < s_n < NU0:
            raise ValueError(f"{name}: end slope dH/dB={s_n:g} outside (0, 1/mu0)")
        if self.Js <= J_n:
            raise ValueError(f"{name}: Js={Js} must exceed last-point polarisation {J_n:.4f}")
        Jp = 1.0 / s_n - MU0
        self._xn = (self.Js - J_n) / Jp
        self._c = (self.Js - J_n) ** 2 / Jp
        self._H0 = self.H_max - self._xn
        self.nu_initial = float(self._dp(0.0))
        # guard: differential reluctivity must stay in (0, 1/mu0) between nodes too
        t = np.linspace(0.0, 1.0, 33)[1:-1]
        Bs = (B[:-1, None] + dB[:, None] * t[None, :]).ravel()
        d = self._dp(Bs)
        if self.nu_initial <= 0 or d.min() <= 0 or d.max() >= NU0:
            raise ValueError(f"{name}: interpolant violates 0 < dH/dB < 1/mu0")
        self._w_max = float(self._ip(self.B_max) - self._ip(0.0))

    # -- constructors ------------------------------------------------------
    @classmethod
    def from_JH(cls, J, H, Js, name=""):
        """Build from a polarisation table J(H) (how EN/IEC datasheets quote it)."""
        J, H = np.asarray(J, float), np.asarray(H, float)
        return cls(J + MU0 * H, H, Js, name)

    # -- core evaluation ---------------------------------------------------
    def _tail_x(self, B):
        q = MU0 * self._H0 + self.Js - B
        return 2.0 * self._c / (q + np.sqrt(q * q + 4.0 * MU0 * self._c))

    def _eval(self, Babs):
        """H and dH/dB for B >= 0 (arrays)."""
        inside = Babs <= self.B_max
        Bc = np.minimum(Babs, self.B_max)
        x = self._tail_x(np.maximum(Babs, self.B_max))
        H = np.where(inside, self._p(Bc), self._H0 + x)
        dH = np.where(inside, self._dp(Bc), 1.0 / (MU0 + self._c / (x * x)))
        return H, dH

    def H(self, B):
        """Field strength [A/m]; odd in B."""
        B = np.asarray(B, dtype=float)
        H, _ = self._eval(np.abs(B))
        return np.sign(B) * H

    def dH_dB(self, B):
        """Differential reluctivity dH/dB [m/H]; even in B, in (0, 1/mu0)."""
        _, d = self._eval(np.abs(np.asarray(B, dtype=float)))
        return d

    def nu(self, B):
        """Chord reluctivity H/B [m/H] (finite limit dH/dB(0) at B = 0)."""
        Ba = np.abs(np.asarray(B, dtype=float))
        H, _ = self._eval(Ba)
        small = Ba < 1e-9
        return np.where(small, self.nu_initial, H / np.where(small, 1.0, Ba))

    def nu_of_B2(self, B2):
        """(nu, d nu / d(B^2)) as functions of B^2 - the pair a Newton solver needs.

        d nu/d(B^2) = (dH/dB - nu) / (2 B^2).  Below |B| = 1e-6 T the
        derivative is evaluated at 1e-6 T (it multiplies B (x) B in the
        Jacobian, so this has no effect on the assembled matrix).
        """
        B2 = np.asarray(B2, dtype=float)
        Ba = np.sqrt(np.maximum(B2, 0.0))
        Bs = np.maximum(Ba, 1e-6)
        H, dH = self._eval(Bs)
        nu = H / Bs
        return nu, (dH - nu) / (2.0 * Bs * Bs)

    def mu_r(self, B):
        """Relative chord permeability B/(mu0 H)."""
        return NU0 / self.nu(B)

    def mu_r_diff(self, B):
        """Relative differential permeability (dB/dH)/mu0 (> 1 everywhere)."""
        return NU0 / self.dH_dB(B)

    def J(self, B):
        """Polarisation J = B - mu0 H [T]."""
        B = np.asarray(B, dtype=float)
        return B - MU0 * self.H(B)

    def B_of_H(self, H):
        """Inverse curve B(H) [T]; odd in H.  Exact in the tail, bisection inside."""
        H = np.asarray(H, dtype=float)
        Ha = np.abs(H)
        Hc = np.minimum(Ha, self.H_max)
        lo = np.zeros_like(Hc)
        hi = np.full_like(Hc, self.B_max)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            below = self._p(mid) < Hc
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        Bin = 0.5 * (lo + hi)
        xt = np.maximum(Ha, self.H_max) - self._H0
        Bt = MU0 * np.maximum(Ha, self.H_max) + self.Js - self._c / xt
        return np.sign(H) * np.where(Ha <= self.H_max, Bin, Bt)

    def energy(self, B):
        """Magnetic energy density w = int_0^B H dB' [J/m^3] (even in B)."""
        Ba = np.abs(np.asarray(B, dtype=float))
        Bc = np.minimum(Ba, self.B_max)
        w_in = self._ip(Bc) - self._ip(0.0)
        H = self._H0 + self._tail_x(np.maximum(Ba, self.B_max))
        x, xn = H - self._H0, self._xn
        w_tail = (0.5 * MU0 * (H * H - self.H_max ** 2)
                  + self._c * (np.log(x / xn) - self._H0 / x + self._H0 / xn))
        return np.where(Ba <= self.B_max, w_in, self._w_max + w_tail)

    def coenergy(self, B):
        """Coenergy density H B - w [J/m^3] at flux density B."""
        Ba = np.abs(np.asarray(B, dtype=float))
        H, _ = self._eval(Ba)
        return H * Ba - self.energy(Ba)

    def table(self, B_max: float = 2.4, n: int = 121):
        """Resampled (B, H) arrays, e.g. for export to another FEM package."""
        B = np.linspace(0.0, B_max, n)
        return B, self.H(B)
