"""Thermal properties and effective-conductivity models for windings and stacks."""
from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class ThermalMaterial:
    name: str
    k: float          # thermal conductivity [W/m/K]
    cp: float         # specific heat [J/kg/K]
    density: float    # [kg/m^3]
    notes: str = ""
    source: str = "thermal_typ"


THERMAL = {m.name: m for m in [
    ThermalMaterial("copper", 390.0, 385.0, 8890.0, "ETP copper"),
    ThermalMaterial("aluminium_1050", 230.0, 900.0, 2705.0, "conductor-grade aluminium"),
    ThermalMaterial("aluminium_6061", 167.0, 896.0, 2700.0, "6061-T6 housing"),
    ThermalMaterial("aluminium_cast", 150.0, 960.0, 2680.0, "A356-type casting alloy"),
    ThermalMaterial("lamination_in_plane", 28.0, 460.0, 7650.0, "Si steel, in plane",
                    "cogent_thin_no"),
    ThermalMaterial("lamination_normal", 0.37, 460.0, 7650.0,
                    "through the stack (varnish and contact resistance)", "cogent_thin_no"),
    ThermalMaterial("mild_steel", 50.0, 480.0, 7850.0, "low-carbon steel"),
    ThermalMaterial("stainless_304", 16.0, 500.0, 8000.0),
    ThermalMaterial("NdFeB", 6.5, 460.0, 7600.0,
                    "5.3/5.8 kcal/(m h C) parallel/perpendicular, 0.11 cal/(g C)", "arnold_neo"),
    ThermalMaterial("SmCo", 10.0, 350.0, 8400.0),
    ThermalMaterial("ferrite", 2.9, 800.0, 4900.0, "k from MMPA 0100-00", "mmpa0100"),
    ThermalMaterial("SMC", 25.0, 450.0, 7500.0, "Somaloy 3P: 25 W/m/K", "hoganas_3p"),
    ThermalMaterial("enamel", 0.25, 1100.0, 1350.0, "wire enamel film", "insulation_typ"),
    ThermalMaterial("varnish", 0.20, 1400.0, 1100.0, "impregnating varnish", "insulation_typ"),
    ThermalMaterial("epoxy", 0.20, 1200.0, 1200.0, "unfilled epoxy", "insulation_typ"),
    ThermalMaterial("epoxy_filled", 1.0, 1000.0, 1900.0,
                    "thermally conductive potting compound (0.8..1.5 W/m/K)", "insulation_typ"),
    ThermalMaterial("Nomex410", 0.13, 1300.0, 950.0, "", "insulation_typ"),
    ThermalMaterial("KaptonHN", 0.12, 1090.0, 1420.0, "", "insulation_typ"),
    ThermalMaterial("MylarA", 0.155, 1170.0, 1390.0, "", "insulation_typ"),
    ThermalMaterial("air", 0.0262, 1006.0, 1.16, "at 27 C, 1 atm; see air_properties(T)",
                    "sutherland"),
]}


def air_properties(T: float = 20.0, p: float = 101325.0) -> dict:
    """Dry air at temperature T [C] and pressure p [Pa] (Sutherland's law, ideal gas).

        mu = 1.716e-5 (Tk/273.15)^1.5 (273.15 + 110.4)/(Tk + 110.4)   [Pa s]
        k  = 0.0241   (Tk/273.15)^1.5 (273.15 + 194  )/(Tk + 194  )   [W/m/K]
        rho = p / (287.05 Tk),  cp = 1006 J/kg/K
    """
    Tk = T + 273.15
    mu = 1.716e-5 * (Tk / 273.15) ** 1.5 * (273.15 + 110.4) / (Tk + 110.4)
    k = 0.0241 * (Tk / 273.15) ** 1.5 * (273.15 + 194.0) / (Tk + 194.0)
    rho = p / (287.05 * Tk)
    cp = 1006.0
    return {"k": k, "mu": mu, "rho": rho, "cp": cp, "nu": mu / rho, "Pr": mu * cp / k,
            "alpha": k / (rho * cp), "beta": 1.0 / Tk}


def winding_conductivity(fill: float, k_conductor: float = 390.0, k_matrix: float = 0.2) -> float:
    """Transverse thermal conductivity [W/m/K] of a bundle of round wires in a matrix.

    Hashin-Shtrikman lower bound for parallel cylinders at conductor volume
    fraction ``fill`` (exact for dilute, well separated wires; the estimate
    recommended by Simpson, Wrobel & Mellor 2013 for impregnated windings):

        k_eq = k_m [(1 + F) k_c + (1 - F) k_m] / [(1 - F) k_c + (1 + F) k_m].

    ``k_matrix`` is the impregnation (0.2 varnish/epoxy, ~0.03 if only air).
    """
    F, kc, km = fill, k_conductor, k_matrix
    return km * ((1 + F) * kc + (1 - F) * km) / ((1 - F) * kc + (1 + F) * km)


def winding_axial_conductivity(fill: float, k_conductor: float = 390.0,
                               k_matrix: float = 0.2) -> float:
    """Conductivity along the wires [W/m/K]: parallel (rule of mixtures) model."""
    return fill * k_conductor + (1.0 - fill) * k_matrix


def stack_normal_conductivity(stacking: float, k_steel: float = 28.0,
                              k_gap: float = 0.2) -> float:
    """Through-stack conductivity [W/m/K] of ideal steel/coating layers in series:

        1/k = s/k_steel + (1 - s)/k_gap.

    An upper bound; measured values (0.37 W/m/K in the Cogent catalogue) are
    lower because of contact resistance between laminations.
    """
    return 1.0 / (stacking / k_steel + (1.0 - stacking) / k_gap)


def thermal_catalog() -> dict:
    return {k: asdict(v) for k, v in THERMAL.items()}
