"""Material database: permanent magnets, electrical steels, conductors.

All values are typical datasheet figures. Real material varies by supplier
and batch, so treat results as +-5..10 % unless you enter measured data.
Custom materials can be registered with :func:`register_magnet` /
:func:`register_steel` or passed as dicts in a design file.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import math

import numpy as np

MU0 = 4e-7 * math.pi


# ---------------------------------------------------------------------------
# Permanent magnets
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Magnet:
    name: str
    Br_20: float            # remanence at 20 C [T]
    mu_r: float             # recoil permeability [-]
    Hcj_20: float           # intrinsic coercivity at 20 C [A/m]
    alpha_Br: float         # reversible temp. coefficient of Br [1/K]
    beta_Hcj: float         # temp. coefficient of Hcj [1/K]
    density: float          # [kg/m^3]
    resistivity: float      # [ohm m]
    T_max: float            # max recommended working temperature [C]

    def Br(self, T: float = 20.0) -> float:
        return self.Br_20 * (1.0 + self.alpha_Br * (T - 20.0))

    def Hcj(self, T: float = 20.0) -> float:
        return max(self.Hcj_20 * (1.0 + self.beta_Hcj * (T - 20.0)), 0.0)

    def B_knee(self, T: float = 20.0) -> float:
        """Flux density at the knee of the normal B-H curve [T].

        For a magnet with a straight recoil line the normal curve is
        B = Br + mu0*mu_r*H until H = -Hcj where the polarisation collapses.
        Operating below this B causes irreversible demagnetisation.
        A 10 % margin on Hcj is applied because the knee is rounded.
        """
        return self.Br(T) - MU0 * self.mu_r * 0.9 * self.Hcj(T)


def _ndfeb(name, Br, Hcj_kA, T_max, beta=-0.0060):
    return Magnet(name, Br, 1.05, Hcj_kA * 1e3, -0.0012, beta, 7500.0, 1.4e-6, T_max)


MAGNETS: dict[str, Magnet] = {m.name: m for m in [
    _ndfeb("N35", 1.20, 955, 80),
    _ndfeb("N38", 1.25, 955, 80),
    _ndfeb("N42", 1.30, 955, 80),
    _ndfeb("N45", 1.35, 955, 80),
    _ndfeb("N48", 1.39, 955, 80),
    _ndfeb("N52", 1.44, 876, 70),
    _ndfeb("N35SH", 1.20, 1592, 150, -0.0055),
    _ndfeb("N42SH", 1.30, 1592, 150, -0.0055),
    _ndfeb("N45SH", 1.35, 1592, 150, -0.0055),
    _ndfeb("N38UH", 1.25, 1990, 180, -0.0050),
    _ndfeb("N35EH", 1.20, 2388, 200, -0.0045),
    Magnet("SmCo28", 1.07, 1.05, 1500e3, -0.00035, -0.0020, 8400.0, 0.86e-6, 300),
    Magnet("Ferrite_Y30", 0.39, 1.10, 240e3, -0.0020, +0.0030, 4900.0, 1e4, 200),
    Magnet("Bonded_NdFeB", 0.68, 1.20, 720e3, -0.0011, -0.0040, 6000.0, 2e-5, 120),
]}


def register_magnet(m: Magnet) -> None:
    MAGNETS[m.name] = m


def get_magnet(spec) -> Magnet:
    if isinstance(spec, Magnet):
        return spec
    if isinstance(spec, dict):
        return Magnet(**spec)
    if not isinstance(spec, str):
        return spec                      # duck-typed object, e.g. motorlab.materials.PermanentMagnet
    if spec in MAGNETS:
        return MAGNETS[spec]
    try:                                 # extended, cited library
        from ..materials import get_magnet as _lib
        return _lib(spec)
    except Exception:
        raise KeyError(f"unknown magnet '{spec}'. Known: {sorted(MAGNETS)}") from None


# ---------------------------------------------------------------------------
# Electrical steels
# ---------------------------------------------------------------------------
# Generic non-oriented silicon steel B-H curve (close to M270-35A / M19).
_BH_SI = np.array([
    (0.0, 0.0), (0.2, 30.0), (0.4, 45.0), (0.6, 58.0), (0.8, 73.0),
    (1.0, 96.0), (1.1, 114.0), (1.2, 142.0), (1.3, 195.0), (1.4, 320.0),
    (1.5, 720.0), (1.6, 1850.0), (1.7, 4050.0), (1.8, 7800.0),
    (1.9, 14500.0), (2.0, 29000.0), (2.1, 66000.0),
])
# Mild steel (rotor back iron, solid): lower initial permeability.
_BH_MILD = np.array([
    (0.0, 0.0), (0.2, 150.0), (0.4, 230.0), (0.6, 300.0), (0.8, 390.0),
    (1.0, 520.0), (1.2, 760.0), (1.4, 1300.0), (1.5, 1900.0), (1.6, 3100.0),
    (1.7, 5200.0), (1.8, 8800.0), (1.9, 15000.0), (2.0, 27000.0),
    (2.1, 62000.0),
])


@dataclass(frozen=True)
class Steel:
    name: str
    thickness: float        # lamination thickness [m] (0 = solid)
    resistivity: float      # [ohm m]
    density: float          # [kg/m^3]
    k_h: float              # hysteresis coefficient [W/kg / (Hz T^alpha)]
    alpha: float            # Steinmetz exponent on B for hysteresis
    k_e: float              # eddy coefficient [W/kg / (Hz^2 T^2)]
    stacking: float = 0.96  # stacking factor
    bh: tuple = field(default=tuple(map(tuple, _BH_SI)), repr=False)
    thermal_k: float = 28.0  # in-plane thermal conductivity [W/m/K]

    # -- iron loss ---------------------------------------------------------
    def loss_density(self, f: float, B: float) -> float:
        """Specific iron loss [W/kg] for sinusoidal peak flux density B at f."""
        B = abs(B)
        return self.k_h * f * B ** self.alpha + self.k_e * f * f * B * B

    # -- B-H curve ---------------------------------------------------------
    def _bh_arrays(self):
        a = np.asarray(self.bh, dtype=float)
        return a[:, 0], a[:, 1]

    def H_of_B(self, B):
        """H [A/m] for flux density magnitude B [T]; linear mu0 slope beyond table."""
        Bt, Ht = self._bh_arrays()
        B = np.abs(np.asarray(B, dtype=float))
        H = np.interp(B, Bt, Ht)
        over = B > Bt[-1]
        H = np.where(over, Ht[-1] + (B - Bt[-1]) / MU0, H)
        return H

    def nu_of_B2(self, B2):
        """Reluctivity nu = H/B [m/H] and d(nu)/d(B^2) as functions of B^2.

        Uses a smooth monotone (PCHIP) H(B) for Newton-Raphson stability.
        """
        from scipy.interpolate import PchipInterpolator
        cache = _NU_CACHE.get(self.name)
        if cache is None:
            Bt, Ht = self._bh_arrays()
            pch = PchipInterpolator(Bt, Ht)
            cache = (pch, pch.derivative(), Bt[-1], Ht[-1], Ht[1] / Bt[1])
            _NU_CACHE[self.name] = cache
        pch, dpch, Bmax, Hmax, nu0 = cache
        B2 = np.asarray(B2, dtype=float)
        B = np.sqrt(np.maximum(B2, 0.0))
        small = B < 1e-6
        Bs = np.where(small, 1e-6, B)
        inside = Bs <= Bmax
        Bc = np.minimum(Bs, Bmax)
        H = np.where(inside, pch(Bc), Hmax + (Bs - Bmax) / MU0)
        dH = np.where(inside, dpch(Bc), 1.0 / MU0)
        nu = H / Bs
        dnu_dB = (dH * Bs - H) / (Bs * Bs)
        dnu_dB2 = dnu_dB / (2.0 * Bs)
        nu = np.where(small, nu0, nu)
        dnu_dB2 = np.where(small, 0.0, dnu_dB2)
        return nu, dnu_dB2

    def mu_r_of_B(self, B):
        B = np.maximum(np.abs(np.asarray(B, dtype=float)), 1e-3)
        return B / (MU0 * self.H_of_B(B))


_NU_CACHE: dict = {}


def steel_from_datasheet(name: str, thickness_mm: float, p15_50: float,
                         resistivity: float = 5.2e-7, density: float = 7650.0,
                         alpha: float = 2.0, stacking: float = 0.96, bh=None) -> Steel:
    """Build a Steel from the usual datasheet figure: W/kg at 1.5 T, 50 Hz.

    The classical eddy coefficient follows from thickness and resistivity,
    k_e = pi^2 d^2 / (6 rho density); the remainder of the datasheet loss is
    attributed to hysteresis (which absorbs the excess loss).
    """
    d = thickness_mm * 1e-3
    k_e = math.pi ** 2 * d ** 2 / (6.0 * resistivity * density)
    p_eddy = k_e * 50.0 ** 2 * 1.5 ** 2
    p_h = max(p15_50 - p_eddy, 0.1 * p15_50)
    k_h = p_h / (50.0 * 1.5 ** alpha)
    kw = dict(bh=tuple(map(tuple, bh))) if bh is not None else {}
    return Steel(name, d, resistivity, density, k_h, alpha, k_e, stacking, **kw)


STEELS: dict[str, Steel] = {s.name: s for s in [
    steel_from_datasheet("M270-35A", 0.35, 2.70, 5.2e-7, 7650),
    steel_from_datasheet("M330-35A", 0.35, 3.30, 4.4e-7, 7650),
    steel_from_datasheet("M400-50A", 0.50, 4.00, 4.2e-7, 7700),
    steel_from_datasheet("M800-50A", 0.50, 8.00, 2.5e-7, 7800),
    steel_from_datasheet("M19-29G", 0.35, 2.90, 5.0e-7, 7650),
    steel_from_datasheet("NO20", 0.20, 2.10, 5.2e-7, 7650, stacking=0.95),
    steel_from_datasheet("NO10", 0.10, 1.90, 5.2e-7, 7650, stacking=0.92),
    Steel("MildSteel", 0.0, 1.6e-7, 7850.0, 0.06, 2.0, 2e-3, 1.0,
          tuple(map(tuple, _BH_MILD)), 50.0),
]}


def register_steel(s: Steel) -> None:
    STEELS[s.name] = s


def get_steel(spec) -> Steel:
    if isinstance(spec, Steel):
        return spec
    if isinstance(spec, dict):
        d = dict(spec)
        if "p15_50" in d:
            return steel_from_datasheet(**d)
        return Steel(**d)
    if not isinstance(spec, str):
        return spec                      # duck-typed object, e.g. motorlab.materials.SoftMagnetic
    if spec in STEELS:
        return STEELS[spec]
    try:                                 # extended, cited library
        from ..materials import get_steel as _lib
        return _lib(spec)
    except Exception:
        raise KeyError(f"unknown steel '{spec}'. Known: {sorted(STEELS)}") from None


# ---------------------------------------------------------------------------
# Conductors and magnet wire
# ---------------------------------------------------------------------------
RHO_CU_20 = 1.724e-8      # [ohm m]
ALPHA_CU = 0.00393        # [1/K]
DENSITY_CU = 8960.0       # [kg/m^3]
CP_CU = 385.0             # [J/kg/K]
CP_FE = 460.0


def rho_cu(T: float = 20.0) -> float:
    """Copper resistivity [ohm m] at temperature T [C]."""
    return RHO_CU_20 * (1.0 + ALPHA_CU * (T - 20.0))


def awg_to_mm(awg: float) -> float:
    """Bare copper diameter [mm] of an AWG gauge."""
    return 0.127 * 92.0 ** ((36.0 - awg) / 39.0)


def mm_to_awg(d_mm: float) -> float:
    return 36.0 - 39.0 * math.log(d_mm / 0.127) / math.log(92.0)


def insulated_diameter_mm(d_mm: float, grade: int = 2) -> float:
    """Approximate overall diameter of enamelled wire (IEC 60317 grade 1/2/3)."""
    build = {1: 0.6, 2: 1.0, 3: 1.45}[grade] * (0.020 + 0.055 * d_mm ** 0.75)
    return d_mm + build


# Commonly stocked metric magnet wire sizes [mm]
METRIC_WIRE_MM = [
    0.10, 0.112, 0.125, 0.14, 0.15, 0.16, 0.18, 0.20, 0.224, 0.25, 0.28,
    0.30, 0.315, 0.335, 0.355, 0.40, 0.45, 0.475, 0.50, 0.53, 0.56, 0.60,
    0.63, 0.67, 0.71, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.06, 1.12, 1.18,
    1.25, 1.32, 1.40, 1.50, 1.60, 1.70, 1.80, 1.90, 2.00,
]
AWG_WIRE_MM = [round(awg_to_mm(g), 4) for g in range(10, 39)]


def wire_sizes(system: str = "metric") -> list[float]:
    if system == "metric":
        return list(METRIC_WIRE_MM)
    if system == "awg":
        return sorted(AWG_WIRE_MM)
    if system == "both":
        return sorted(set(METRIC_WIRE_MM) | set(AWG_WIRE_MM))
    raise ValueError("system must be metric, awg or both")


def material_catalog() -> dict:
    """Machine-readable listing of built-in materials."""
    return {
        "magnets": {k: asdict(v) for k, v in MAGNETS.items()},
        "steels": {k: {kk: vv for kk, vv in asdict(v).items() if kk != "bh"}
                   for k, v in STEELS.items()},
    }
