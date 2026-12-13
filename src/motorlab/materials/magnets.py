"""Permanent magnets: grade data, temperature dependence and demagnetisation.

Second-quadrant model (exponential knee, after Ruoho et al. 2007), with
h = -H >= 0 the demagnetising field and all parameters at temperature T:

    J(h) = Br - mu0 (mu_r - 1) h - Jc exp(K (h - Hcj)),   Jc = Br - mu0 (mu_r - 1) Hcj
    B(h) = J(h) - mu0 h

so that J(Hcj) = 0 exactly and, far from the knee, B = Br - mu0 mu_r h (the
straight recoil line).  The sharpness K follows from the loop squareness
s = Hk/Hcj, where Hk is taken as the field at which J has dropped 0.1 Br
*below the reversible line*  Br - mu0 (mu_r - 1) h:

    Jc exp(K (Hk - Hcj)) = 0.1 Br   =>   K = ln(0.1 Br / Jc) / (Hk - Hcj).

(IEC 60404-5 defines Hk at J = 0.9 Br; the two agree for mu_r -> 1.  Measuring
from the reversible line keeps the model valid for very high coercivity
grades, where the reversible slope alone exceeds 10 % of Br before the knee.)

After an excursion to h the magnet recoils along a line of slope mu0 mu_r, so
its remanence becomes  Br' = B(h) + mu0 mu_r h = Br - Jc exp(K (h - Hcj)).
The "knee" for a tolerated irreversible loss fraction eps is therefore

    h_knee = Hcj + ln(eps Br / Jc) / K.

Temperature: Br(T) = Br20 [1 + alpha (T - 20)], Hcj(T) = Hcj20 [1 + beta (T - 20)]
(linear reversible coefficients as quoted on datasheets for 20 C .. T_max).
Note beta > 0 for ferrite: it demagnetises most easily when *cold*.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field

import numpy as np

from .bh import MU0
from .losses import _out


@dataclass(frozen=True)
class PermanentMagnet:
    name: str
    family: str             # NdFeB | SmCo5 | Sm2Co17 | ferrite
    Br_20: float            # remanence at 20 C [T] (typical/nominal)
    Hcj_20: float           # intrinsic coercivity at 20 C [A/m] (minimum where the source gives one)
    Hcb_20: float           # normal coercivity at 20 C [A/m] from the source (information)
    alpha_Br: float         # reversible temperature coefficient of Br [1/K]
    beta_Hcj: float         # temperature coefficient of Hcj [1/K]
    T_max: float            # maximum recommended working temperature [C]
    mu_r: float = 1.05      # recoil permeability
    squareness: float = 0.95  # Hk/Hcj
    density: float = 7600.0   # [kg/m^3]
    resistivity: float = 1.4e-6  # [ohm m]
    thermal_k: float = 6.5    # [W/m/K]
    cp: float = 460.0         # [J/kg/K]
    BHmax: float = 0.0        # [J/m^3] typical
    sources: tuple = ()
    notes: str = ""

    # -- temperature dependence -------------------------------------------
    def Br(self, T: float = 20.0) -> float:
        return self.Br_20 * (1.0 + self.alpha_Br * (T - 20.0))

    def Hcj(self, T: float = 20.0) -> float:
        return max(self.Hcj_20 * (1.0 + self.beta_Hcj * (T - 20.0)), 0.0)

    def _par(self, T):
        Br, Hcj = self.Br(T), self.Hcj(T)
        a = MU0 * (self.mu_r - 1.0)
        Jc = Br - a * Hcj
        Hk = self.squareness * Hcj
        num = 0.1 * Br
        if Hcj <= 0 or Jc <= num:
            raise ValueError(f"{self.name}: no valid knee model at T={T} C "
                             f"(Br={Br:.3f} T, Hcj={Hcj:.3g} A/m)")
        return Br, Hcj, a, Jc, math.log(num / Jc) / (Hk - Hcj)

    # -- demagnetisation curve --------------------------------------------
    def J_of_H(self, H, T: float = 20.0):
        """Polarisation J [T] on the major loop for H <= 0 [A/m] (linear recoil for H > 0)."""
        Br, Hcj, a, Jc, K = self._par(T)
        h = -np.asarray(H, dtype=float)
        return _out(Br - a * h - Jc * np.exp(np.minimum(K * (h - Hcj), 50.0)))

    def B_of_H(self, H, T: float = 20.0):
        """Normal demagnetisation curve B(H) [T] at temperature T, H in A/m (negative = demag)."""
        return _out(np.asarray(self.J_of_H(H, T)) + MU0 * np.asarray(H, dtype=float))

    def Hcb(self, T: float = 20.0) -> float:
        """Normal coercivity [A/m] of the model curve: B(-Hcb) = 0 (bisection)."""
        lo, hi = 0.0, self.Hcj(T)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if self.B_of_H(-mid, T) > 0 else (lo, mid)
        return 0.5 * (lo + hi)

    def H_knee(self, T: float = 20.0, loss_fraction: float = 0.01) -> float:
        """Demagnetising field magnitude [A/m] that costs ``loss_fraction`` of Br irreversibly."""
        Br, Hcj, a, Jc, K = self._par(T)
        return max(Hcj + math.log(loss_fraction * Br / Jc) / K, 0.0)

    def B_knee(self, T: float = 20.0, loss_fraction: float = 0.01) -> float:
        """Flux density in the magnet at the knee [T]; keep the working point above this."""
        return float(self.B_of_H(-self.H_knee(T, loss_fraction), T))

    def Br_after(self, H_min, T: float = 20.0):
        """Remanence [T] left after the magnet has seen field H_min (<0) at temperature T."""
        Br, Hcj, a, Jc, K = self._par(T)
        h = np.maximum(-np.asarray(H_min, dtype=float), 0.0)
        return _out(Br - Jc * np.exp(np.minimum(K * (h - Hcj), 50.0)))

    def BH_max(self, T: float = 20.0) -> float:
        """Maximum energy product [J/m^3] of the model curve."""
        h = np.linspace(0.0, self.Hcb(T), 4001)
        return float(np.max(self.B_of_H(-h, T) * h))

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(Hcb_model_20=self.Hcb(20.0), B_knee_20=self.B_knee(20.0),
                 B_knee_Tmax=self.B_knee(self.T_max), Br_Tmax=self.Br(self.T_max),
                 Hcj_Tmax=self.Hcj(self.T_max))
        return d


# ---------------------------------------------------------------------------
# Sintered NdFeB (Arnold catalogue): grade, Br typ [mT], Hcb min [kA/m], Hcj min [kA/m],
# BHmax typ [kJ/m3], beta [%/K], T_max [C].  alpha = -0.12 %/K for all.
# ---------------------------------------------------------------------------
_NDFEB = [
    ("N35", 1210, 860, 955, 282.5, -0.618, 80), ("N38", 1260, 860, 955, 306, -0.618, 80),
    ("N40", 1270, 923, 955, 318, -0.618, 80), ("N42", 1315, 860, 955, 334, -0.618, 80),
    ("N45", 1350, 860, 955, 350, -0.618, 80), ("N48", 1400, 836, 875, 374, -0.618, 80),
    ("N50", 1425, 836, 875, 390, -0.618, 80), ("N52", 1450, 836, 875, 406, -0.618, 60),
    ("N42M", 1315, 955, 1114, 338, -0.595, 100), ("N45M", 1350, 971, 1114, 354, -0.595, 100),
    ("N48M", 1395, 995, 1114, 378, -0.595, 100),
    ("N35H", 1210, 868, 1353, 282.5, -0.572, 120), ("N38H", 1260, 899, 1353, 306.5, -0.572, 120),
    ("N42H", 1300, 955, 1353, 330, -0.572, 120), ("N45H", 1350, 971, 1353, 354, -0.572, 120),
    ("N48H", 1390, 1011, 1273, 378, -0.572, 120),
    ("N35SH", 1210, 876, 1592, 282.5, -0.549, 150), ("N38SH", 1260, 907, 1592, 306.5, -0.549, 150),
    ("N40SH", 1270, 939, 1592, 322, -0.549, 150), ("N42SH", 1310, 955, 1592, 330, -0.549, 150),
    ("N45SH", 1350, 979, 1592, 354, -0.549, 150),
    ("N28UH", 1075, 764, 1990, 227, -0.51, 180), ("N30UH", 1125, 812, 1990, 243, -0.51, 180),
    ("N33UH", 1175, 852, 1990, 267, -0.51, 180), ("N35UH", 1210, 860, 1990, 282.5, -0.51, 180),
    ("N38UH", 1260, 876, 1990, 306.5, -0.51, 180), ("N40UH", 1270, 915, 1990, 318, -0.51, 180),
    ("N42UH", 1310, 955, 1990, 330, -0.51, 180), ("N45UH", 1350, 995, 1910, 358, -0.51, 180),
    ("N28EH", 1085, 780, 2388, 227, -0.472, 200), ("N30EH", 1125, 812, 2388, 243, -0.472, 200),
    ("N33EH", 1165, 820, 2388, 267, -0.472, 200), ("N35EH", 1200, 836, 2388, 279, -0.472, 200),
    ("N38EH", 1235, 899, 2388, 302.5, -0.472, 200), ("N40EH", 1270, 915, 2388, 314, -0.465, 200),
    ("N28AH", 1075, 780, 2706, 223, -0.449, 220), ("N30AH", 1120, 812, 2706, 239, -0.449, 220),
    ("N35AH", 1195, 883, 2706, 269, -0.375, 220),
]
_OE = 1000.0 / (4.0 * math.pi)      # 1 Oe in A/m


def _nd(g, br, hcb, hcj, bh, beta, tmax):
    return PermanentMagnet(
        g, "NdFeB", br * 1e-3, hcj * 1e3, hcb * 1e3, -0.0012, beta * 1e-2, tmax, mu_r=1.05,
        squareness=0.95, density=7600.0, resistivity=1.4e-6, thermal_k=6.5, cp=460.0,
        BHmax=bh * 1e3, sources=("arnold_neo", "magnet_typ", "ruoho2007"),
        notes="Br typical, Hcj minimum (conservative for demagnetisation). mu_r = 1.05 and "
              "squareness Hk/Hcj = 0.95 are typical assumptions. Resistivity is the mean of "
              "150 (parallel) and 130 (perpendicular) micro-ohm cm.")


def _mmpa(name, family, br_g, hc_oe, hci_oe, bh_mgoe, alpha_pct, beta_pct, tmax, sq, rho, k, cp,
          dens, mu_r=None, note=""):
    Br, Hcb = br_g * 1e-4, hc_oe * _OE
    return PermanentMagnet(
        name, family, Br, hci_oe * _OE, Hcb, alpha_pct * 1e-2, beta_pct * 1e-2, tmax,
        mu_r=mu_r if mu_r else round(Br / (MU0 * Hcb), 3), squareness=sq, density=dens,
        resistivity=rho, thermal_k=k, cp=cp, BHmax=bh_mgoe * 1e5 / (4 * math.pi),
        sources=("mmpa0100", "magnet_typ", "ruoho2007"), notes=note)


_N517 = ("Nominal MMPA values. mu_r = Br/(mu0 Hcb) from the nominal figures. beta(Hcj), "
         "squareness, thermal conductivity and specific heat are typical assumptions.")
_NFER = ("Nominal MMPA values. alpha = -0.2 %/K; beta = +0.3 %/K chosen inside the MMPA range "
         "+0.2..+0.5 %/K: ferrite is weakest against demagnetisation when cold. mu_r = 1.1 "
         "(MMPA range 1.05..1.2). T_max is a practical limit (Curie point 450 C).")
_OTHER = [
    _mmpa("SmCo5-18/30", "SmCo5", 8700, 8500, 30000, 18, -0.040, -0.30, 250, 0.9, 5.3e-7, 11.0, 370, 8400, note=_N517),
    _mmpa("SmCo5-22/16", "SmCo5", 9500, 9000, 16000, 22, -0.040, -0.30, 250, 0.9, 5.3e-7, 11.0, 370, 8400, note=_N517),
    _mmpa("Sm2Co17-24/26", "Sm2Co17", 10000, 9300, 26000, 24, -0.035, -0.25, 300, 0.85, 8.6e-7, 10.0, 350, 8400, note=_N517),
    _mmpa("Sm2Co17-26/26", "Sm2Co17", 10700, 9750, 26000, 26, -0.035, -0.25, 300, 0.85, 8.6e-7, 10.0, 350, 8400, note=_N517),
    _mmpa("Sm2Co17-28/26", "Sm2Co17", 11000, 10300, 26000, 28, -0.035, -0.25, 300, 0.85, 8.6e-7, 10.0, 350, 8400, note=_N517),
    _mmpa("Sm2Co17-30/24", "Sm2Co17", 11600, 10600, 24000, 30, -0.035, -0.25, 300, 0.85, 8.6e-7, 10.0, 350, 8400, note=_N517),
    _mmpa("Ceramic5", "ferrite", 3800, 2400, 2500, 3.40, -0.2, 0.3, 250, 0.9, 1e4, 2.9, 800, 4900, mu_r=1.1, note=_NFER),
    _mmpa("Ceramic7", "ferrite", 3400, 3250, 4000, 2.75, -0.2, 0.3, 250, 0.9, 1e4, 2.9, 800, 4900, mu_r=1.1, note=_NFER),
    _mmpa("Ceramic8", "ferrite", 3850, 2950, 3050, 3.50, -0.2, 0.3, 250, 0.9, 1e4, 2.9, 800, 4900, mu_r=1.1, note=_NFER),
]
MAGNETS: dict[str, PermanentMagnet] = {m.name: m for m in [_nd(*r) for r in _NDFEB] + _OTHER}
ALIASES = {"SmCo28": "Sm2Co17-28/26", "SmCo30": "Sm2Co17-30/24", "SmCo26": "Sm2Co17-26/26",
           "SmCo24": "Sm2Co17-24/26", "Ferrite_C5": "Ceramic5", "Ferrite_C8": "Ceramic8",
           "C5": "Ceramic5", "C8": "Ceramic8", "Y30": "Ceramic5", "Ferrite_Y30": "Ceramic5"}


def register_magnet(m: PermanentMagnet) -> None:
    MAGNETS[m.name] = m


def magnet_names() -> list[str]:
    return list(MAGNETS)


def get_magnet(spec) -> PermanentMagnet:
    """Look up a magnet grade by name or alias; dicts build a custom grade."""
    if isinstance(spec, PermanentMagnet):
        return spec
    if isinstance(spec, dict):
        return PermanentMagnet(**spec)
    try:
        return MAGNETS[ALIASES.get(spec, spec)]
    except KeyError:
        raise KeyError(f"unknown magnet '{spec}'. Known: {magnet_names()}; "
                       f"aliases: {sorted(ALIASES)}") from None
