"""Analytical open-circuit air-gap field of a surface-PM machine.

The model is the exact 2-D solution of the scalar magnetic potential in
polar coordinates for a slotless machine with infinitely permeable iron
(the problem solved in closed form by Zhu, Howe et al., IEEE Trans. Magn.
29(1), 1993, "Instantaneous magnetic field distribution in brushless
permanent magnet DC motors, Part I").  Instead of transcribing the closed
form (one variant per rotor type and a special case for np = 1), the two
interface conditions are solved numerically per harmonic, which is the
same mathematics and covers inner and outer rotors with one code path.

Derivation
----------
Regions: I = air gap (between magnet surface R_m and stator iron R_s),
II = magnet (between rotor iron R_r and R_m).  With H = -grad(phi):

    B_I  = mu0 H_I
    B_II = mu0 mu_r H_II + mu0 M

    laplace(phi_I)  = 0
    laplace(phi_II) = div(M) / mu_r

Magnetisation (theta measured from the centre of a north pole)

    M = sum_n [ M_rn cos(k theta) r^ + M_tn sin(k theta) theta^ ],  k = n p,  n odd
    div M = (1/r) sum_n (M_rn + k M_tn) cos(k theta) = (1/r) sum_n M_n cos(k theta)

A particular solution of the Poisson equation for harmonic k is
``a r cos(k theta)`` with ``a = M_n / (mu_r (1 - k^2))`` (k != 1) and
``M_n/(2 mu_r) r ln(r/R_r) cos(theta)`` for k = 1.

Boundary conditions: phi = 0 on both iron surfaces (H_theta = 0), and at
r = R_m continuity of phi (H_theta) and of B_r:

    -phi_I'  =  -mu_r phi_II' + M_rn

Slotting is included through Carter's coefficient (effective air gap) for
flux/EMF, and through a relative-permeance function for cogging estimates.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import pi, atan, log, sqrt

import numpy as np

from ..core.materials import MU0


# ---------------------------------------------------------------------------
# Magnetisation harmonics
# ---------------------------------------------------------------------------
def _sinc(x):
    """sin(x)/x with the removable singularity handled."""
    return np.sinc(np.asarray(x, dtype=float) / pi)


def magnetization_harmonics(Br: float, p: int, alpha_p: float, n: np.ndarray,
                            kind: str = "radial"):
    """Fourier coefficients (M_rn, M_tn) [A/m] of the magnetisation.

    radial   : M_r = +-Br/mu0 over the pole arc, M_theta = 0
    parallel : M is uniform inside each magnet block and parallel to the
               block's centre line: M_r = M cos(theta), M_theta = -M sin(theta)
    """
    M = Br / MU0
    n = np.asarray(n)
    k = n * p
    if kind == "radial":
        Mr = 2.0 * M * alpha_p * _sinc(n * pi * alpha_p / 2.0)
        return Mr, np.zeros_like(Mr)
    if kind == "parallel":
        a = alpha_p * pi / (2.0 * p)          # half magnet angle
        A1 = _sinc((k + 1) * a)
        A2 = _sinc((k - 1) * a)
        return M * alpha_p * (A1 + A2), M * alpha_p * (A1 - A2)
    raise ValueError("magnetization kind must be 'radial' or 'parallel'")


# ---------------------------------------------------------------------------
# Slotless field solution
# ---------------------------------------------------------------------------
@dataclass
class GapField:
    """Harmonic description of the open-circuit field in the air gap.

    B_r(r, theta) = sum_i Br_i(r) cos(k_i (theta - alpha))
    B_t(r, theta) = sum_i Bt_i(r) sin(k_i (theta - alpha))
    where alpha is the rotor (north pole centre) position.
    """
    k: np.ndarray          # mechanical harmonic orders (n*p)
    A: np.ndarray          # air-gap potential coefficients
    C: np.ndarray          # magnet potential coefficients
    R_s: float
    R_m: float
    R_r: float
    mu_r: float
    Mr: np.ndarray
    Mn: np.ndarray

    def Br(self, r: float) -> np.ndarray:
        """Radial flux density harmonic amplitudes [T] at radius r in the air gap."""
        x = r / self.R_s
        return -MU0 * self.A * (self.k / r) * (x ** self.k + x ** (-self.k))

    def Bt(self, r: float) -> np.ndarray:
        x = r / self.R_s
        return MU0 * (self.k / r) * self.A * (x ** self.k - x ** (-self.k))

    def _phi2(self, r):
        """phi_II and d(phi_II)/dr per harmonic in the magnet region."""
        k, Rr = self.k, self.R_r
        s = 1.0 if self.R_m > Rr else -1.0          # decay direction
        x = r / Rr
        a = np.where(k != 1, self.Mn / (self.mu_r * (1.0 - np.where(k == 1, 2, k) ** 2.0)), 0.0)
        php = np.where(k != 1, a * r, self.Mn / (2 * self.mu_r) * r * np.log(x))
        dphp = np.where(k != 1, a, self.Mn / (2 * self.mu_r) * (np.log(x) + 1.0))
        php_Rr = np.where(k != 1, a * Rr, 0.0)
        phi = self.C * (x ** k - x ** (-k)) + php - php_Rr * x ** (-s * k)
        dphi = self.C * (k / r) * (x ** k + x ** (-k)) + dphp + php_Rr * s * (k / r) * x ** (-s * k)
        return phi, dphi

    def Br_magnet(self, r: float) -> np.ndarray:
        """Radial flux density harmonic amplitudes inside the magnet region."""
        _, dphi = self._phi2(r)
        return MU0 * (-self.mu_r * dphi + self.Mr)

    def waveform(self, r: float, theta: np.ndarray, alpha: float = 0.0, component="r"):
        amp = self.Br(r) if component == "r" else self.Bt(r)
        ang = np.outer(theta - alpha, self.k)
        f = np.cos(ang) if component == "r" else np.sin(ang)
        return f @ amp


def slotless_field(R_s: float, R_m: float, R_r: float, p: int, Br: float,
                   mu_r: float, alpha_p: float, kind: str = "radial",
                   n_harm: int = 60) -> GapField:
    """Solve the slotless open-circuit field.

    Works for inner rotors (R_r < R_m < R_s) and outer rotors (R_r > R_m > R_s).
    ``n_harm`` odd electrical harmonics (1, 3, 5, ...) are retained, subject
    to a numerical-range limit for very high orders.
    """
    if not ((R_r < R_m < R_s) or (R_r > R_m > R_s)):
        raise ValueError("radii must be ordered R_r < R_m < R_s or R_r > R_m > R_s")
    n = 2 * np.arange(n_harm) + 1
    k = n * p
    # keep harmonics whose power terms stay in floating-point range
    span = max(abs(log(R_m / R_s)), abs(log(R_m / R_r)), abs(log(R_s / R_r)))
    keep = k * span < 300.0
    n, k = n[keep], k[keep]
    Mr, Mt = magnetization_harmonics(Br, p, alpha_p, n, kind)
    Mn = Mr + k * Mt

    s = 1.0 if R_m > R_r else -1.0
    xs = R_m / R_s
    xr = R_m / R_r
    kk = k.astype(float)
    # particular solution and its derivative at R_m, incl. the term that makes
    # phi_II vanish on the rotor iron
    k_safe = np.where(k == 1, 2.0, kk)
    a = np.where(k != 1, Mn / (mu_r * (1.0 - k_safe ** 2)), 0.0)
    php = np.where(k != 1, a * R_m, Mn / (2 * mu_r) * R_m * np.log(xr))
    dphp = np.where(k != 1, a, Mn / (2 * mu_r) * (np.log(xr) + 1.0))
    php_Rr = np.where(k != 1, a * R_r, 0.0)
    P = php - php_Rr * xr ** (-s * kk)
    dP = dphp + php_Rr * s * (kk / R_m) * xr ** (-s * kk)

    f1 = xs ** kk - xs ** (-kk)                 # phi_I  = A f1
    df1 = (kk / R_m) * (xs ** kk + xs ** (-kk))
    f2 = xr ** kk - xr ** (-kk)                 # phi_II = C f2 + P
    df2 = (kk / R_m) * (xr ** kk + xr ** (-kk))
    # (1) A f1 - C f2 = P
    # (2) -A df1 + mu_r C df2 = Mr - mu_r dP
    det = f1 * mu_r * df2 - f2 * df1
    A = (P * mu_r * df2 + f2 * (Mr - mu_r * dP)) / det
    C = (f1 * (Mr - mu_r * dP) + df1 * P) / det
    return GapField(k=k, A=A, C=C, R_s=R_s, R_m=R_m, R_r=R_r, mu_r=mu_r, Mr=Mr, Mn=Mn)


# ---------------------------------------------------------------------------
# Slotting
# ---------------------------------------------------------------------------
def carter_coefficient(slot_pitch: float, slot_opening: float, g_eff: float) -> float:
    """Carter coefficient for an effective gap ``g_eff = g + h_m/mu_r``."""
    u = slot_opening / (2.0 * g_eff)
    gamma = (4.0 / pi) * (u * atan(u) - log(sqrt(1.0 + u * u)))
    return slot_pitch / (slot_pitch - gamma * g_eff)


def _zhu_beta(y: np.ndarray, slot_opening: float, g_eff: float) -> np.ndarray:
    """Slot-centre field reduction beta at distance y from the smooth surface.

    Conformal-map result for a single infinitely deep slot facing a smooth
    surface at distance g_eff (Zhu & Howe 1993, Part III):

        beta = 1/2 [1 - 1/sqrt(1 + (b0/2g')^2 (1 + v^2))]
        y pi / b0 = 1/2 ln[(sqrt(a^2+v^2)+v)/(sqrt(a^2+v^2)-v)]
                    + (2g'/b0) arctan[(2g'/b0) v / sqrt(a^2+v^2)],   a^2 = 1 + (2g'/b0)^2

    y = 0 is the smooth (rotor iron) surface, y = g_eff the slotted bore.
    """
    from scipy.optimize import brentq
    u = 2.0 * g_eff / slot_opening
    a2 = 1.0 + u * u

    def f(v, target):
        q = np.sqrt(a2 + v * v)
        return 0.5 * np.log((q + v) / (q - v)) + u * np.arctan(u * v / q) - target
    out = []
    for yy in np.atleast_1d(y):
        target = yy * pi / slot_opening
        if target <= 0:
            v = 0.0
        else:
            hi = 1.0
            while f(hi, target) < 0 and hi < 1e12:
                hi *= 4.0
            v = brentq(f, 0.0, hi, args=(target,))
        out.append(0.5 * (1.0 - 1.0 / sqrt(1.0 + (1.0 + v * v) / (u * u))))
    return np.array(out)


def relative_permeance(theta: np.ndarray, Qs: int, R_s: float, slot_opening: float,
                       g_eff: float, y: float | None = None) -> np.ndarray:
    """Relative air-gap permeance lambda(theta) (1 under teeth), slot centres at 2 pi s / Qs.

    Zhu & Howe's single-slot conformal-map model: over +-0.8 slot-opening
    angles around each slot centre

        lambda = 1 - beta - beta cos(pi theta / (0.8 alpha_0)),   alpha_0 = b0 / R_s

    evaluated at distance ``y`` from the smooth rotor-iron surface of the
    equivalent gap (default: the middle of the equivalent gap).
    """
    y = 0.5 * g_eff if y is None else y
    beta = float(_zhu_beta(np.array([y]), slot_opening, g_eff)[0])
    tau = 2 * pi / Qs
    th = (np.asarray(theta) + tau / 2) % tau - tau / 2      # angle from nearest slot centre
    a0 = slot_opening / R_s
    w = min(0.8 * a0, tau / 2)
    lam = np.ones_like(th)
    inside = np.abs(th) <= w
    lam[inside] = 1.0 - beta - beta * np.cos(pi * th[inside] / w)
    return lam
