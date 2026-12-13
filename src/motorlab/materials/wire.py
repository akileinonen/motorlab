"""Conductors and enamelled round magnet wire (AWG / NEMA MW 1000 and IEC 60317).

Resistivity:  rho(T) = rho20 [1 + alpha20 (T - 20)]  (IEC 60028 for copper:
rho20 = 1/58 micro-ohm m, alpha20 = 0.00393 /K, i.e. R ~ (234.5 + T)).
AWG:          d = 0.005 in * 92^((36 - n)/39)        (ASTM B258).
Skin depth:   delta = sqrt(rho / (pi f mu0)).
AC resistance of an isolated round wire of radius a (exact, Bessel):
              R_ac/R_dc = Re[ (k a / 2) J0(k a) / J1(k a) ],   k = (1 - j)/delta.
(Proximity loss from the slot field is a machine-level effect and is not part
of this module.)
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, asdict

import numpy as np
from scipy.special import jve

from . import _wire_data as W
from .bh import MU0

INCH = 0.0254


@dataclass(frozen=True)
class Conductor:
    name: str
    rho_20: float       # [ohm m]
    alpha_20: float     # [1/K]
    density: float      # [kg/m^3]
    cp: float           # [J/kg/K]
    thermal_k: float    # [W/m/K]
    source: str

    def rho(self, T: float = 20.0) -> float:
        """Resistivity [ohm m] at temperature T [C]."""
        return self.rho_20 * (1.0 + self.alpha_20 * (T - 20.0))

    def skin_depth(self, f: float, T: float = 20.0) -> float:
        """Skin depth [m] at frequency f [Hz]."""
        return math.sqrt(self.rho(T) / (math.pi * f * MU0))


COPPER = Conductor("copper", 1.0 / 58.0e6, 0.00393, 8890.0, 385.0, 390.0, "iec60028")
ALUMINIUM = Conductor("aluminium", 2.8264e-8, 0.00403, 2703.0, 900.0, 230.0, "iec60889")
CONDUCTORS = {"copper": COPPER, "cu": COPPER, "aluminium": ALUMINIUM, "aluminum": ALUMINIUM,
              "al": ALUMINIUM}
RHO_CU_20, ALPHA_CU, DENSITY_CU, CP_CU = COPPER.rho_20, COPPER.alpha_20, COPPER.density, COPPER.cp
ENAMEL_DENSITY = 1350.0   # [kg/m^3] typical polyester-imide / polyurethane film (insulation_typ)


def rho_cu(T: float = 20.0) -> float:
    """Copper resistivity [ohm m] at T [C] (100 % IACS)."""
    return COPPER.rho(T)


def awg_to_mm(awg: float) -> float:
    """Bare diameter [mm] of an AWG size (ASTM B258 geometric series)."""
    return 0.127 * 92.0 ** ((36.0 - awg) / 39.0)


def mm_to_awg(d_mm: float) -> float:
    """(Fractional) AWG number of a bare diameter [mm]."""
    return 36.0 - 39.0 * math.log(d_mm / 0.127) / math.log(92.0)


def rac_over_rdc(d: float, f: float, T: float = 20.0, conductor: Conductor = COPPER) -> float:
    """Skin-effect resistance ratio of an isolated round wire, diameter d [m] at f [Hz]."""
    if f <= 0:
        return 1.0
    ka = (1.0 - 1.0j) * (0.5 * d) / conductor.skin_depth(f, T)
    return float(np.real(0.5 * ka * jve(0, ka) / jve(1, ka)))


_BUILD_IEC = {"grade1": 0, "grade2": 1, "grade3": 2, "g1": 0, "g2": 1, "g3": 2, 1: 0, 2: 1, 3: 2}
_BUILD_EQUIV = {"grade1": "single", "grade2": "heavy", "grade3": "triple"}
_IEC_D = np.array(sorted(W.IEC))
_IEC_T = np.array([W.IEC[d] for d in _IEC_D])


def iec_overall_diameter_mm(d_mm: float, grade: int = 2) -> tuple[float, float]:
    """(min, max) overall diameter [mm] of IEC 60317 grade 1/2/3 wire.

    Exact for tabulated sizes; other diameters are linearly interpolated in the
    insulation increase (outside 0.05..2.0 mm the end increase is held).
    """
    g = _BUILD_IEC[grade]
    inc = _IEC_T - _IEC_D[:, None]
    lo = float(np.interp(d_mm, _IEC_D, inc[:, 2 * g]))
    hi = float(np.interp(d_mm, _IEC_D, inc[:, 2 * g + 1]))
    return d_mm + lo, d_mm + hi


def insulated_diameter_mm(d_mm: float, grade: int = 2) -> float:
    """Nominal overall diameter [mm] (mid-tolerance) of IEC grade 1/2/3 enamelled wire."""
    lo, hi = iec_overall_diameter_mm(d_mm, grade)
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class MagnetWire:
    """One enamelled round wire: bare size, insulation build, conductor."""
    label: str              # "AWG 20" or "0.500 mm"
    system: str             # "awg" | "iec"
    d_bare: float           # nominal bare diameter [m]
    build: str              # single|heavy|triple (NEMA) or grade1|grade2|grade3 (IEC)
    d_min: float            # minimum overall diameter [m]
    d_max: float            # maximum overall diameter [m]
    d_nom: float            # nominal overall diameter [m]
    conductor: Conductor = COPPER
    source: str = ""

    @property
    def area(self) -> float:
        """Conductor cross-section [m^2]."""
        return math.pi * self.d_bare ** 2 / 4.0

    @property
    def area_insulated(self) -> float:
        """Cross-section of the insulated wire (nominal OD) [m^2]."""
        return math.pi * self.d_nom ** 2 / 4.0

    @property
    def enamel_thickness(self) -> float:
        """Nominal radial enamel thickness [m]."""
        return 0.5 * (self.d_nom - self.d_bare)

    @property
    def awg(self) -> float:
        return mm_to_awg(self.d_bare * 1e3)

    def resistance_per_m(self, T: float = 20.0) -> float:
        """DC resistance [ohm/m] at conductor temperature T [C]."""
        return self.conductor.rho(T) / self.area

    def resistance_ac_per_m(self, f: float, T: float = 20.0) -> float:
        """Resistance [ohm/m] including skin effect only (isolated wire)."""
        return self.resistance_per_m(T) * rac_over_rdc(self.d_bare, f, T, self.conductor)

    def mass_per_m(self) -> float:
        """Mass [kg/m] of conductor plus enamel."""
        return (self.conductor.density * self.area
                + ENAMEL_DENSITY * (self.area_insulated - self.area))

    def current_at(self, J_A_mm2: float) -> float:
        """Current [A] at current density J [A/mm^2]."""
        return J_A_mm2 * 1e6 * self.area

    def max_frequency_skin(self, T: float = 20.0, ratio: float = 1.0) -> float:
        """Frequency [Hz] at which the skin depth equals ratio * wire radius."""
        return self.conductor.rho(T) / (math.pi * MU0 * (ratio * 0.5 * self.d_bare) ** 2)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["conductor"] = self.conductor.name
        d.update(area_mm2=self.area * 1e6, awg_equivalent=round(self.awg, 2),
                 ohm_per_m_20C=self.resistance_per_m(20.0),
                 ohm_per_m_100C=self.resistance_per_m(100.0), g_per_m=self.mass_per_m() * 1e3)
        return d


def _conductor(c):
    return c if isinstance(c, Conductor) else CONDUCTORS[str(c).lower()]


def awg_wire(awg: int, build: str = "heavy", conductor=COPPER) -> MagnetWire:
    """NEMA MW 1000 wire by AWG number; build = single | heavy | triple."""
    build = _BUILD_EQUIV.get(build, build)
    try:
        lo, nom, hi = W.NEMA[int(awg)][build]
    except KeyError:
        raise KeyError(f"no NEMA data for AWG {awg} build '{build}' "
                       f"(AWG 8-44; triple only AWG 14-24)") from None
    return MagnetWire(f"AWG {int(awg)}", "awg", awg_to_mm(awg) * 1e-3, build, lo * INCH,
                      hi * INCH, nom * INCH, _conductor(conductor),
                      "mws_nema" if awg <= 24 else "elektrisola_nema")


def iec_wire(d_mm: float, build="grade2", conductor=COPPER) -> MagnetWire:
    """IEC 60317 wire by nominal bare diameter [mm]; build = grade1 | grade2 | grade3.

    Non-tabulated diameters are allowed (insulation increase interpolated).
    """
    g = _BUILD_IEC[build]
    lo, hi = iec_overall_diameter_mm(d_mm, g + 1)
    src = "elektrisola_iec" if d_mm <= W.IEC_SOURCE_SPLIT_MM else "iec60317_0_1"
    return MagnetWire(f"{d_mm:.3f} mm", "iec", d_mm * 1e-3, f"grade{g + 1}", lo * 1e-3, hi * 1e-3,
                      0.5e-3 * (lo + hi), _conductor(conductor), src)


def wire(spec, build: str | None = None, conductor=COPPER) -> MagnetWire:
    """Flexible lookup: ``wire("AWG 20")``, ``wire("22awg", "single")``, ``wire(0.5)``,
    ``wire("0.5mm", "grade1")``.  Numbers are IEC diameters in mm."""
    if isinstance(spec, MagnetWire):
        return spec
    if isinstance(spec, (int, float)):
        return iec_wire(float(spec), build or "grade2", conductor)
    s = str(spec).strip().lower().replace(" ", "")
    m = re.fullmatch(r"(?:awg(\d+)|(\d+)awg)", s)
    if m:
        return awg_wire(int(m.group(1) or m.group(2)), build or "heavy", conductor)
    m = re.fullmatch(r"(\d*\.?\d+)(?:mm)?", s)
    if m:
        return iec_wire(float(m.group(1)), build or "grade2", conductor)
    raise ValueError(f"cannot parse wire spec '{spec}' (use 'AWG 20' or '0.5 mm')")


def wire_sizes(system: str = "iec") -> list[float]:
    """Stocked bare diameters [mm]: 'iec' (tabulated), 'awg' (8-44) or 'both'."""
    iec = [float(d) for d in _IEC_D]
    awg = [round(awg_to_mm(g), 4) for g in sorted(W.NEMA, reverse=True)]
    if system in ("iec", "metric"):
        return iec
    if system == "awg":
        return awg
    if system == "both":
        return sorted(set(iec) | set(awg))
    raise ValueError("system must be 'iec', 'awg' or 'both'")


def list_wires(system: str = "iec", build: str | None = None, conductor=COPPER) -> list[MagnetWire]:
    """All tabulated wires of a system (thin to thick) in the given build."""
    if system in ("iec", "metric"):
        return [iec_wire(float(d), build or "grade2", conductor) for d in _IEC_D]
    b = _BUILD_EQUIV.get(build or "heavy", build or "heavy")
    return [awg_wire(g, b, conductor) for g in sorted(W.NEMA, reverse=True) if b in W.NEMA[g]]


def nearest_wire(d_mm: float, system: str = "iec", build: str | None = None,
                 mode: str = "nearest") -> MagnetWire:
    """Stock wire closest to a bare diameter [mm]; mode = nearest | up | down."""
    ws = list_wires(system, build)
    d = np.array([w.d_bare for w in ws]) * 1e3
    if mode == "up":
        ok = np.where(d >= d_mm - 1e-9)[0]
        i = ok[0] if ok.size else len(ws) - 1
    elif mode == "down":
        ok = np.where(d <= d_mm + 1e-9)[0]
        i = ok[-1] if ok.size else 0
    else:
        i = int(np.argmin(np.abs(d - d_mm)))
    return ws[int(i)]


def strands_for_area(area_mm2: float, system: str = "iec", build: str | None = None,
                     max_strands: int = 12, f: float = 0.0, T: float = 100.0) -> list[dict]:
    """Ways to reach a copper area with parallel strands ("strands in hand").

    Returns options sorted by area error; each has the wire, strand count,
    total copper area, total insulated area and, if ``f`` > 0, the ratio of
    strand radius to skin depth (keep it below ~1).
    """
    out = []
    for n in range(1, max_strands + 1):
        w = nearest_wire(math.sqrt(4.0 * area_mm2 / (n * math.pi)), system, build)
        a = n * w.area * 1e6
        o = {"wire": w.label, "build": w.build, "strands": n, "area_mm2": a,
             "area_error": a / area_mm2 - 1.0, "insulated_area_mm2": n * w.area_insulated * 1e6,
             "copper_to_insulated": w.area / w.area_insulated}
        if f > 0:
            o["radius_over_skin_depth"] = 0.5 * w.d_bare / w.conductor.skin_depth(f, T)
        out.append(o)
    return sorted(out, key=lambda o: abs(o["area_error"]))


PACKING_SQUARE = math.pi / 4.0                 # round wires on a square grid
PACKING_HEX = math.pi / (2.0 * math.sqrt(3.0))  # ideal hexagonal (orthocyclic) packing


def slot_fill(n_conductors: int, w: MagnetWire, slot_area: float) -> dict:
    """Fill factors of n wires in a slot of usable area ``slot_area`` [m^2].

    ``copper``: bare copper area / slot area.  ``insulated``: area of the
    insulated wires (max OD, conservative) / slot area; geometric limits are
    0.785 (square) and 0.907 (hexagonal), hand winding rarely exceeds ~0.6-0.65.
    """
    ins = n_conductors * math.pi * w.d_max ** 2 / 4.0 / slot_area
    return {"copper": n_conductors * w.area / slot_area, "insulated": ins,
            "fits_hex_limit": ins <= PACKING_HEX, "fits_hand_winding": ins <= 0.62}


def max_conductors(w: MagnetWire, slot_area: float, insulated_fill: float = 0.60) -> int:
    """Largest number of wires that fit ``slot_area`` [m^2] at a given insulated fill."""
    return int(insulated_fill * slot_area / (math.pi * w.d_max ** 2 / 4.0))
