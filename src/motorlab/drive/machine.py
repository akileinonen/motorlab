"""Circuit-level machine model used by the drive simulation.

:class:`DriveMachine` holds everything the time-domain simulation needs and
nothing else: resistance, the dq0 inductances, the PM flux linkage as a
Fourier series of the electrical angle (so the back-EMF is *not* assumed
sinusoidal), cogging torque harmonics and the mechanical constants.  It is
built from a core machine model with :meth:`DriveMachine.from_spm`, or from
datasheet-style numbers with :meth:`DriveMachine.from_parameters`.

Conventions
-----------
* Winding quantities (``j``: winding currents, ``psi``: winding flux linkages)
  are per phase winding *as wound*, for both star and delta connection.
* ``theta`` is the electrical angle with the d-axis on the axis of winding A:
  the fundamental PM flux linkage is ``psi_a = psi_m cos(theta)``, winding B
  lags by 120 degrees: ``psi_b(theta) = psi_a(theta - 2 pi/3)``.
* Motor sign convention ``v = R j + d(lambda)/dt`` with
  ``lambda = L(theta) j + psi(theta)``.
* Amplitude-invariant Park transform ``K(theta)``; the inductance matrix is
  ``L_abc(theta) = K^-1 diag(L_d, L_q, L_0) K``, i.e.

      L_kl = [(L_d + L_q) cos(th_k - th_l) + (L_d - L_q) cos(th_k + th_l) + L_0] / 3,
      th_k = theta - 2 pi k / 3.

* Torque from the co-energy with linear magnetics (theta electrical, p pole
  pairs):

      T = p [ 1/2 j' (dL/dtheta) j + j' (dpsi/dtheta) ] + T_cog(theta / p).

  The energy balance  sum(v j) = R |j|^2 + d/dt(1/2 j' L j) + T omega_m  holds
  identically and is checked by the tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import pi, sqrt, cos, sin

import numpy as np

TWO_PI_3 = 2 * pi / 3
_PH = np.array([0.0, TWO_PI_3, 2 * TWO_PI_3])           # th_k = theta - _PH[k]
_SUM_PH = _PH[:, None] + _PH[None, :]
_DIF_PH = _PH[:, None] - _PH[None, :]
_COS_DIF = np.cos(_DIF_PH)

# line current = D_LINE @ winding current for delta (winding 1 = a->b, 2 = b->c, 3 = c->a)
D_LINE = np.array([[1.0, 0.0, -1.0], [-1.0, 1.0, 0.0], [0.0, -1.0, 1.0]])


def park(theta: float) -> np.ndarray:
    """Amplitude-invariant Park matrix K: x_dq0 = K x_abc."""
    th = theta - _PH
    return np.array([2 / 3 * np.cos(th), -2 / 3 * np.sin(th), np.full(3, 1 / 3)])


def park_inv(theta: float) -> np.ndarray:
    th = theta - _PH
    return np.column_stack([np.cos(th), -np.sin(th), np.ones(3)])


@dataclass
class DriveMachine:
    p: int                                   # pole pairs
    R: float                                 # resistance per winding [ohm]
    Ld: float                                # winding-level d inductance [H]
    Lq: float
    L0: float                                # zero-sequence inductance [H]
    psi_h: np.ndarray                        # complex, psi_a = Re sum_n psi_h[n-1] exp(j n theta)
    connection: str = "star"                 # "star" (isolated neutral) | "delta"
    J: float = 1e-5                          # rotor inertia [kg m^2]
    B: float = 0.0                           # viscous friction [N m s/rad]
    T_coulomb: float = 0.0                   # Coulomb friction [N m]
    cog_m: np.ndarray = field(default_factory=lambda: np.zeros(0))   # mechanical orders
    cog_c: np.ndarray = field(default_factory=lambda: np.zeros(0, complex))  # T = Re sum c exp(j m th_m)
    name: str = ""

    def __post_init__(self):
        if self.connection not in ("star", "delta"):
            raise ValueError("connection must be 'star' or 'delta'")
        self.psi_h = np.atleast_1d(np.asarray(self.psi_h, complex))
        n = np.arange(1, self.psi_h.size + 1)
        self._n = n
        shift = np.exp(-1j * np.outer(_PH, n))               # winding k: theta -> theta - _PH[k]
        self._psiM = shift * self.psi_h[None, :]             # (3, N)
        self._dpsiM = self._psiM * (1j * n)[None, :]
        self._d2psiM = self._dpsiM * (1j * n)[None, :]
        self.cog_m = np.atleast_1d(np.asarray(self.cog_m, float))
        self.cog_c = np.atleast_1d(np.asarray(self.cog_c, complex))
        self.salient = abs(self.Ld - self.Lq) > 1e-12 * max(self.Ld, self.Lq)
        self._L_const = ((self.Ld + self.Lq) * _COS_DIF + self.L0) / 3
        self._dL_amp = (self.Ld - self.Lq) / 3
        if min(self.R, self.Ld, self.Lq, self.L0, self.J) <= 0 or self.p < 1:
            raise ValueError("R, Ld, Lq, L0, J must be positive and p >= 1")

    # ---------------------------------------------------------------- flux
    @property
    def psi_m(self) -> float:
        """Peak fundamental PM flux linkage per winding [Wb]."""
        return float(abs(self.psi_h[0]))

    def psi_abc(self, theta: float) -> np.ndarray:
        return (self._psiM @ np.exp(1j * self._n * theta)).real

    def dpsi_abc(self, theta: float) -> np.ndarray:
        """d psi / d theta [Wb/rad el]: back-EMF of each winding is omega_e * this."""
        return (self._dpsiM @ np.exp(1j * self._n * theta)).real

    def d2psi_abc(self, theta: float) -> np.ndarray:
        return (self._d2psiM @ np.exp(1j * self._n * theta)).real

    def L_abc(self, theta: float) -> np.ndarray:
        if not self.salient:
            return self._L_const
        return self._L_const + self._dL_amp * np.cos(2 * theta - _SUM_PH)

    def dL_abc(self, theta: float) -> np.ndarray:
        """dL/dtheta (zero matrix for a non-salient machine)."""
        return -2 * self._dL_amp * np.sin(2 * theta - _SUM_PH)

    # -------------------------------------------------------------- torque
    def cogging(self, theta_m: float) -> float:
        if self.cog_m.size == 0:
            return 0.0
        return float((self.cog_c * np.exp(1j * self.cog_m * theta_m)).real.sum())

    def torque(self, j: np.ndarray, theta: float) -> float:
        """Electromagnetic torque [N m] incl. cogging, theta electrical."""
        T = float(j @ self.dpsi_abc(theta))
        if self.salient:
            T += 0.5 * float(j @ self.dL_abc(theta) @ j)
        return self.p * T + self.cogging(theta / self.p)

    def friction(self, omega_m: float) -> float:
        """Friction torque opposing rotation (Coulomb part smoothed over ~0.1 rad/s)."""
        t = self.B * omega_m
        if self.T_coulomb:
            t += self.T_coulomb * np.tanh(omega_m / 0.1)
        return t

    # ---------------------------------------- equivalent-star (terminal) view
    @property
    def is_delta(self) -> bool:
        return self.connection == "delta"

    @property
    def star(self) -> dict:
        """Parameters of the equivalent star machine seen from the terminals.

        ``angle_offset`` is added to theta to obtain the electrical angle of
        the equivalent star machine (its phase-a axis): a delta winding's
        line-to-neutral quantities lag the winding quantities by 30 degrees.
        """
        k = 3.0 if self.is_delta else 1.0
        return {"R": self.R / k, "Ld": self.Ld / k, "Lq": self.Lq / k,
                "psi_m": self.psi_m / sqrt(k), "p": self.p,
                "angle_offset": -pi / 6 if self.is_delta else 0.0}

    @property
    def star_psi_h(self) -> np.ndarray:
        """Flux-linkage harmonics of the equivalent star machine in its own angle.

        Star: identical to ``psi_h``.  Delta: winding 1 sits between terminals
        a and b, psi_w1 = psi*_a - psi*_b, hence c_n = psi_n / (1 - exp(-j n 2pi/3))
        for n not a multiple of 3 (triplen EMFs only drive the circulating
        current inside the delta and do not appear at the terminals), and
        the angle shift of -30 degrees multiplies c_n by exp(j n pi/6).
        """
        if not self.is_delta:
            return self.psi_h.copy()
        n = self._n
        c = np.zeros_like(self.psi_h)
        ok = n % 3 != 0
        c[ok] = self.psi_h[ok] / (1 - np.exp(-1j * n[ok] * TWO_PI_3)) * np.exp(1j * n[ok] * pi / 6)
        return c

    @property
    def kt(self) -> float:
        """Torque constant [N m / A peak line current], sinusoidal drive, i_d = 0."""
        return 1.5 * self.p * self.star["psi_m"]

    @property
    def ke_line(self) -> float:
        """Peak line-line fundamental back-EMF constant [V s / rad mech]."""
        return sqrt(3) * self.p * self.star["psi_m"]

    def line_currents(self, j: np.ndarray) -> np.ndarray:
        return D_LINE @ j if self.is_delta else j

    # ---------------------------------------------------------- dq helpers
    def psi_dq(self, theta: float) -> np.ndarray:
        """PM flux linkage in the rotor frame (d, q, 0); constant (psi_m, 0, 0) if sinusoidal."""
        return park(theta) @ self.psi_abc(theta)

    def dpsi_dq_emf(self, theta: float) -> np.ndarray:
        """Park transform of dpsi_abc/dtheta (the back-EMF per rad/s electrical) in dq0."""
        return park(theta) @ self.dpsi_abc(theta)

    # ------------------------------------------------------------ builders
    @classmethod
    def from_parameters(cls, p: int, R: float, L: float | None = None, psi_m: float = 0.0, *,
                        Ld: float | None = None, Lq: float | None = None, L0: float | None = None,
                        emf: str | dict | np.ndarray = "sine", flat_deg: float = 120.0,
                        n_harm: int = 61, **kw) -> "DriveMachine":
        """Machine from winding-level parameters.

        emf : "sine", "trapezoid" (flat top of ``flat_deg`` electrical degrees,
            unit fundamental amplitude scaled to ``psi_m``), a dict
            ``{harmonic order: relative EMF amplitude}`` (cosine-phase EMF
            harmonics relative to the fundamental), or an array of complex
            flux-linkage harmonics in Wb.
        ``psi_m`` is the peak *fundamental* flux linkage per winding.
        """
        Ld = L if Ld is None else Ld
        Lq = L if Lq is None else Lq
        if Ld is None or Lq is None:
            raise ValueError("give L, or Ld and Lq")
        if L0 is None:
            L0 = 0.4 * min(Ld, Lq)      # typical: leakage dominated
        if isinstance(emf, str):
            if emf == "sine":
                psi_h = np.array([psi_m], complex)
            elif emf == "trapezoid":
                psi_h = psi_m * trapezoid_flux_harmonics(flat_deg, n_harm)
            else:
                raise ValueError("emf must be 'sine', 'trapezoid', a dict or an array")
        elif isinstance(emf, dict):
            N = max(emf)
            psi_h = np.zeros(N, complex)
            psi_h[0] = psi_m
            for n, a in emf.items():
                if n != 1:
                    # e_n = -n psi_n sin(n theta) relative to e_1 = -psi_m sin(theta)
                    psi_h[n - 1] = psi_m * a / n
        else:
            psi_h = np.asarray(emf, complex)
        return cls(p=p, R=R, Ld=Ld, Lq=Lq, L0=L0, psi_h=psi_h, **kw)

    @classmethod
    def from_spm(cls, machine, T_winding: float = 20.0, T_magnet: float = 20.0,
                 cogging: bool = True, n_cog: int = 8, J_extra: float = 0.0,
                 **kw) -> "DriveMachine":
        """Build from a core :class:`motorlab.pmsm.machine.SPMMachine`.

        Takes the full non-sinusoidal flux-linkage series, the self/mutual
        inductances (hence L_s and L_0), the DC resistance at ``T_winding``,
        the analytic cogging harmonics and the rotor inertia.
        """
        m = machine
        k, Psi = m.psi_coefficients(T_magnet)
        p = m.p
        n = np.rint(k / p).astype(int)
        if not np.allclose(k, n * p):
            raise ValueError("flux harmonics are not multiples of the pole-pair number")
        a0 = m.d_axis_angle(T_magnet)
        # psi_a(alpha) = Re sum Psi exp(-j k alpha) = Re sum conj(Psi) exp(j n theta) exp(j k a0)
        coef = np.conj(Psi[0]) * np.exp(1j * k * a0)
        psi_h = np.zeros(int(n.max()), complex)
        psi_h[n - 1] = coef
        # the three windings must be 120-degree shifted copies; verify on the given series
        for ph, sh in ((1, -TWO_PI_3), (2, TWO_PI_3)):
            want = coef * np.exp(1j * n * sh)
            got = np.conj(Psi[ph]) * np.exp(1j * k * a0)
            if not np.allclose(got, want, atol=1e-9 * abs(coef[0]) + 1e-15):
                raise ValueError("winding is not a balanced abc sequence in +theta; "
                                 "the drive model needs psi_b(theta) = psi_a(theta - 120 deg)")
        ind = m.inductances()
        Ls = ind["L_sync"]
        L0 = ind["L_self"] + 2 * ind["M_mutual"]
        if L0 <= 0:
            raise ValueError("non-positive zero-sequence inductance from the core model")
        cm, cc = np.zeros(0), np.zeros(0, complex)
        if cogging:
            NL = m.winding.cogging_periods_per_rev
            M = 16 * n_cog
            al = 2 * pi / NL * np.arange(M) / M
            tc = np.asarray(m.cogging_torque(al, T_magnet))
            F = np.fft.rfft(tc) / M
            idx = np.arange(1, n_cog + 1)
            cm = idx * NL
            # T(alpha) = Re sum 2 F_i exp(j i NL alpha), alpha = theta_m + a0
            cc = 2 * F[idx] * np.exp(1j * cm * a0)
        return cls(p=p, R=m.phase_resistance(T_winding), Ld=Ls, Lq=Ls, L0=L0, psi_h=psi_h,
                   connection=m.wspec.connection, J=m.rotor_inertia() + J_extra,
                   cog_m=cm, cog_c=cc, name=kw.pop("name", "spm"), **kw)

    def to_dict(self) -> dict:
        return {"p": self.p, "R": self.R, "Ld": self.Ld, "Lq": self.Lq, "L0": self.L0,
                "psi_m": self.psi_m, "connection": self.connection, "J": self.J, "B": self.B,
                "T_coulomb": self.T_coulomb, "kt": self.kt, "ke_line": self.ke_line,
                "emf_harmonics_rel": {int(n): float(abs(c) * n / self.psi_m)
                                      for n, c in zip(self._n, self.psi_h)
                                      if abs(c) * n > 1e-4 * self.psi_m} if self.psi_m else {},
                "cogging_peak": float(np.abs(self.cog_c).sum())}


def trapezoid_flux_harmonics(flat_deg: float = 120.0, n_harm: int = 61) -> np.ndarray:
    """Flux-linkage harmonics (unit fundamental) whose back-EMF is an ideal trapezoid.

    The EMF per rad/s, dpsi_a/dtheta = -sum a_n sin(n theta), is an odd
    trapezoid with flat tops of ``flat_deg`` electrical degrees and linear
    flanks of half-width w = (180 - flat)/2:

        a_n = 4 sin(n w) / (pi n^2 w)      (n odd; unit flat-top height)

    so that psi_a = sum (a_n / n) cos(n theta).  The result is normalised to
    psi_1 = 1; the flat-top EMF height is then (pi w / (4 sin w)) per unit
    of fundamental EMF.
    """
    w = np.deg2rad((180.0 - flat_deg) / 2.0)
    n = np.arange(1, n_harm + 1)
    odd = n % 2 == 1
    no = n[odd]
    a = 4 * np.sin(no * w) / (pi * no ** 2 * w) if w > 1e-9 else 4 / (pi * no)
    psi = np.zeros(n_harm, complex)
    psi[odd] = a / no
    return psi / psi[0]
