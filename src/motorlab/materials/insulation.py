"""Insulation systems: thermal classes, enamel types, slot liners, thermal life."""
from __future__ import annotations

from dataclasses import dataclass, asdict

# IEC 60085 thermal classes: designation -> maximum continuous temperature [C]
THERMAL_CLASSES = {"Y": 90, "A": 105, "E": 120, "B": 130, "F": 155, "H": 180, "N": 200,
                   "R": 220, "250": 250}


def thermal_class_temperature(cls) -> float:
    """Temperature limit [C] of a thermal class given as letter ('F') or number (155)."""
    if isinstance(cls, (int, float)):
        return float(cls)
    c = str(cls).upper().replace("CLASS", "").strip()
    return float(THERMAL_CLASSES[c]) if c in THERMAL_CLASSES else float(c)


def thermal_life_hours(T_hot: float, thermal_class, life_at_class: float = 20000.0,
                       halving_interval: float = 10.0) -> float:
    """Expected insulation life [h] at hot-spot temperature T_hot [C].

    Arrhenius ageing linearised as the "10 K rule" (Montsinger): life halves
    for every ``halving_interval`` K above the class temperature, at which the
    life is 20 000 h by definition of the temperature index (IEC 60172):

        L = L_class * 2^((T_class - T_hot) / HIC).

    The halving interval of real enamels is 8..14 K; this is an estimate.
    """
    return life_at_class * 2.0 ** ((thermal_class_temperature(thermal_class) - T_hot)
                                   / halving_interval)


@dataclass(frozen=True)
class Enamel:
    name: str
    thermal_class: int      # [C]
    iec: str                # IEC 60317 part
    nema: str               # NEMA MW 1000 type
    solderable: bool        # can be tinned through the enamel (handy for hand winding)
    notes: str = ""
    source: str = "enamel_types"


ENAMELS = {e.name: e for e in [
    Enamel("PU155", 155, "IEC 60317-20", "MW 79-C", True, "polyurethane; solders at ~390 C"),
    Enamel("PU180", 180, "IEC 60317-51", "MW 82-C", True, "polyurethane 180"),
    Enamel("PU155+PA", 155, "IEC 60317-21", "MW 80-C", True, "polyurethane with nylon overcoat"),
    Enamel("PEI180", 180, "IEC 60317-8", "MW 30-C", False, "polyester-imide; strip mechanically"),
    Enamel("PEI180-solderable", 180, "IEC 60317-23", "MW 77-C", True, "solderable polyester-imide"),
    Enamel("PEI+PAI200", 200, "IEC 60317-13", "MW 35-C", False,
           "polyester(-imide) with polyamide-imide overcoat; the standard motor wire"),
    Enamel("PAI220", 220, "IEC 60317-26", "MW 81-C", False, "polyamide-imide"),
    Enamel("PI240", 240, "IEC 60317-46", "MW 16-C", False, "aromatic polyimide"),
]}


@dataclass(frozen=True)
class SheetInsulation:
    name: str
    thermal_class: int          # [C]
    thermal_k: float            # [W/m/K]
    dielectric_strength: float  # [V/m] short-time, typical
    thicknesses_mm: tuple       # commonly stocked
    notes: str = ""
    source: str = "insulation_typ"


SLOT_LINERS = {s.name: s for s in [
    SheetInsulation("Nomex410", 220, 0.13, 27e6, (0.05, 0.08, 0.13, 0.18, 0.25, 0.38),
                    "aramid paper; conductivity rises with thickness (0.10..0.16 W/m/K)"),
    SheetInsulation("KaptonHN", 240, 0.12, 200e6, (0.025, 0.05, 0.075, 0.125),
                    "polyimide film; thin and strong, good for small slots"),
    SheetInsulation("MylarA", 130, 0.155, 150e6, (0.05, 0.075, 0.125, 0.19, 0.25), "PET film"),
    SheetInsulation("DMD", 155, 0.17, 20e6, (0.15, 0.18, 0.25, 0.30),
                    "polyester fleece / PET film / fleece laminate"),
    SheetInsulation("NMN", 180, 0.14, 25e6, (0.15, 0.18, 0.25, 0.30),
                    "Nomex / PET film / Nomex laminate"),
]}


def insulation_catalog() -> dict:
    return {"thermal_classes_C": dict(THERMAL_CLASSES),
            "enamels": {k: asdict(v) for k, v in ENAMELS.items()},
            "slot_liners": {k: asdict(v) for k, v in SLOT_LINERS.items()}}
