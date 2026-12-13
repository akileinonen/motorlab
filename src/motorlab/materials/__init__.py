"""Cited material library for motor design.

    from motorlab import materials as mat
    steel = mat.get_steel("M270-35A")       # B-H curve + measured loss table + Bertotti fit
    nu, dnu = steel.nu_of_B2(B**2)          # for a Newton FEM solver
    p = steel.loss_density(400.0, 1.2)      # W/kg
    mag = mat.get_magnet("N42SH")           # Br(T), Hcj(T), B_of_H(H, T), B_knee(T)
    w = mat.wire("AWG 20")                  # or mat.wire(0.5) for 0.5 mm grade 2
    w.resistance_per_m(100.0), w.d_max
    mat.catalog()                           # everything, JSON-serialisable, with sources

All quantities are SI (m, T, A/m, ohm m, kg/m^3, W/kg) unless a name says
otherwise (``_mm``); temperatures are in degrees Celsius.  Every dataset
names its sources; see :mod:`motorlab.materials.sources`.
"""
from .bh import BHCurve, MU0
from .losses import (LossModel, LossTable, SMCLoss, classical_eddy_coefficient,
                     fit_loss_model)
from .steels import (SoftMagnetic, get_steel, register_steel, steel_names, steel_from_tables,
                     js_from_resistivity)
from .steels import ALIASES as STEEL_ALIASES
from .magnets import PermanentMagnet, get_magnet, register_magnet, magnet_names, MAGNETS
from .wire import (Conductor, COPPER, ALUMINIUM, MagnetWire, wire, awg_wire, iec_wire,
                   list_wires, nearest_wire, wire_sizes, strands_for_area, slot_fill,
                   max_conductors, awg_to_mm, mm_to_awg, insulated_diameter_mm,
                   iec_overall_diameter_mm, rho_cu, rac_over_rdc, RHO_CU_20, ALPHA_CU,
                   DENSITY_CU, CP_CU, PACKING_HEX, PACKING_SQUARE)
from .insulation import (THERMAL_CLASSES, ENAMELS, SLOT_LINERS, thermal_life_hours,
                         thermal_class_temperature, insulation_catalog)
from .thermal import (THERMAL, ThermalMaterial, air_properties, winding_conductivity,
                      winding_axial_conductivity, stack_normal_conductivity, thermal_catalog)
from .sources import SOURCES, Source, cite


def catalog(detail: bool = True) -> dict:
    """Machine-readable listing of the whole library (JSON-serialisable).

    ``detail=False`` returns only the names in each category.
    """
    if not detail:
        return {"steels": steel_names(), "steel_aliases": {k: v[0] for k, v in STEEL_ALIASES.items()},
                "magnets": magnet_names(), "wires_iec_mm": wire_sizes("iec"),
                "wires_awg": [w.label for w in list_wires("awg")],
                "enamels": list(ENAMELS), "slot_liners": list(SLOT_LINERS),
                "thermal": list(THERMAL)}
    from dataclasses import asdict
    return {
        "steels": {n: get_steel(n).to_dict() for n in steel_names()},
        "steel_aliases": {k: {"maps_to": v[0], "note": v[1]} for k, v in STEEL_ALIASES.items()},
        "magnets": {n: get_magnet(n).to_dict() for n in magnet_names()},
        "wires_iec_grade2": [w.to_dict() for w in list_wires("iec", "grade2")],
        "wires_awg_heavy": [w.to_dict() for w in list_wires("awg", "heavy")],
        "insulation": insulation_catalog(),
        "thermal": thermal_catalog(),
        "sources": {k: asdict(v) for k, v in SOURCES.items()},
    }
