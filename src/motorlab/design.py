"""Canonical design file and the one-call evaluation used by agents, CLI and UI.

Design file (JSON, SI units)::

    {
      "machine_type": "spm",
      "geometry": { ...SPMGeometry fields... },
      "winding":  { ...WindingSpec fields... },
      "magnet": "N42", "steel": "M270-35A", "rotor_steel": "MildSteel",
      "drive":   { "v_dc": 24, "i_max": 20, "control": "sine" },
      "thermal": { "ambient": 25, "h_conv": 15, "T_winding_max": 120 },
      "rotor":   { "back_iron": "solid", "magnet_segments_circumferential": 1,
                   "magnet_segments_axial": 1 },                    (optional)
      "operating": { "speed_rpm": 1000, "torque_Nm": 0.5 }      (optional)
    }

``evaluate(design)`` returns a flat dict of metrics whose keys carry their
units, plus ``warnings`` and ``feasible``.  New machine types register a
loader and an evaluator in :data:`MACHINE_TYPES`.
"""
from __future__ import annotations

import copy
import json
from math import pi, sqrt
from pathlib import Path

import numpy as np

from .pmsm.geometry import SPMGeometry, GeometryError
from .pmsm.machine import SPMMachine, WindingSpec
from .pmsm.performance import Performance, Drive, Thermal, RotorConstruction
from .winding.layout import WindingError

SCHEMA_VERSION = 1


class DesignError(ValueError):
    """The design cannot be built (bad geometry, impossible winding, ...)."""


def _as_dict(design) -> dict:
    if isinstance(design, (str, Path)):
        with open(design) as fh:
            return json.load(fh)
    return copy.deepcopy(design)


# ---------------------------------------------------------------------------
# SPM
# ---------------------------------------------------------------------------
def _load_spm(d: dict):
    try:
        geom = SPMGeometry.from_dict(d["geometry"])
        wspec = WindingSpec.from_dict(d["winding"])
        machine = SPMMachine(geom, wspec, magnet=d.get("magnet", "N42"),
                             steel=d.get("steel", "M270-35A"),
                             rotor_steel=d.get("rotor_steel", "MildSteel"),
                             saturation=d.get("saturation", True))
    except (GeometryError, WindingError, KeyError, ValueError, TypeError) as e:
        raise DesignError(f"{type(e).__name__}: {e}") from e
    return machine, Drive.from_dict(d.get("drive", {})), Thermal.from_dict(d.get("thermal", {}))


def _evaluate_spm(d: dict, detail: bool = False) -> dict:
    machine, drive, thermal = _load_spm(d)
    try:
        rotor = RotorConstruction.from_dict(d.get("rotor", {}))
    except (ValueError, TypeError) as e:
        raise DesignError(f"{type(e).__name__}: {e}") from e
    perf = Performance(machine, drive, thermal, rotor)
    g, w = machine.geom, machine.wspec
    amb = thermal.ambient
    out: dict = {"machine_type": "spm", "schema_version": SCHEMA_VERSION}
    warn: list[str] = []

    # --- winding ---------------------------------------------------------
    wd = machine.winding
    out.update({
        "slots": g.slots, "poles": g.poles, "slots_per_pole_per_phase": wd.q,
        "winding_factor": wd.winding_factor(),
        "cogging_periods_per_rev": wd.cogging_periods_per_rev,
        "force_symmetry_gcd": wd.symmetry,
        "tooth_layout": wd.tooth_string() if wd.is_concentrated else None,
        "series_turns_per_phase": machine.series_turns_per_phase,
        "copper_fill": machine.copper_fill,
        "insulated_fill": machine.insulated_fill,
        "wire_diameter_mm": w.wire_diameter * 1e3,
        "wire_insulated_diameter_mm": w.insulated_diameter * 1e3,
        "mean_turn_length_mm": machine.mean_turn_length * 1e3,
    })
    if wd.symmetry == 1:
        warn.append("unbalanced magnetic pull: gcd(slots, poles) = 1")
    if machine.insulated_fill > 0.62:
        warn.append(f"slot fill {machine.insulated_fill:.2f} is beyond what can be hand wound (~0.60)")
    if w.insulated_diameter > g.slot_opening - 0.2e-3:
        warn.append("wire does not pass through the slot opening with 0.2 mm clearance")

    # --- circuit parameters (ambient) --------------------------------------
    par = machine.parameters(amb, amb)
    for k in ("psi_m_Wb", "R_phase_ohm", "R_line_line_ohm", "L_sync_H", "L_line_line_H",
              "electrical_time_constant_ms", "ke_line_peak_Vs_per_rad", "kv_rpm_per_V",
              "kt_Nm_per_Apeak", "kt_Nm_per_Arms", "motor_constant_Nm_per_sqrtW",
              "characteristic_current_A", "carter_coefficient"):
        out[k] = par[k]

    # --- magnetic loading ---------------------------------------------------
    fl = machine.iron_flux_densities(amb)
    out.update({
        "B_gap_fundamental_T": fl["B_gap_fund"], "B_gap_mean_T": fl["B_gap_mean_over_magnet"],
        "B_tooth_T": fl["B_tooth"], "B_stator_yoke_T": fl["B_stator_yoke"],
        "B_rotor_yoke_T": fl["B_rotor_yoke"], "saturation_factor": fl["saturation_factor"],
        "flux_per_pole_Wb": fl["flux_per_pole"],
    })
    if fl["B_tooth"] > 1.8:
        warn.append(f"teeth are heavily saturated ({fl['B_tooth']:.2f} T); analytic results optimistic")
    if max(fl["B_stator_yoke"], fl["B_rotor_yoke"]) > 1.8:
        warn.append("yoke is heavily saturated (> 1.8 T)")
    emf = machine.emf_harmonics(amb)
    out["emf_thd_phase"] = emf["thd_phase"]
    out["emf_thd_line"] = emf["thd_line"]
    out["cogging_torque_peak_Nm"] = machine.cogging_peak(amb)      # ideal iron (subdomain model)
    # the cogging / ripple model assumes ideal iron: flag designs where saturated tooth
    # tips or teeth change the slot-edge field (measured: 2.9x low on a 12s14p at ratio 2.8)
    tip_ratio = machine.tip_saturation(amb)["tip_flux_ratio"]
    out["tooth_tip_flux_ratio"] = tip_ratio
    out["cogging_ripple_reliable"] = bool(tip_ratio <= 1.0 and fl["B_tooth"] <= 1.7)
    if not out["cogging_ripple_reliable"]:
        warn.append(f"cogging torque and torque ripple are ideal-iron values; tooth tips or teeth saturate "
                    f"(tip flux ratio {tip_ratio:.1f}, B_tooth {fl['B_tooth']:.2f} T), the real values can be "
                    "2-4x different: confirm with 'motorlab fem'")

    # --- masses --------------------------------------------------------------
    ms = machine.masses()
    out.update({f"mass_{k}_kg": v for k, v in ms.items()})
    out["rotor_inertia_kgm2"] = machine.rotor_inertia()
    out.update(g.derived())

    # --- performance -----------------------------------------------------------
    n0 = perf.no_load_speed(amb)
    out["no_load_speed_rpm"] = n0
    op = d.get("operating", {})
    speed = float(op.get("speed_rpm", 0.5 * n0))
    out["operating_speed_rpm"] = speed
    peak = perf.max_torque(speed, amb, amb)
    out["peak_torque_Nm"] = peak["torque_Nm"]
    out["peak_power_W"] = peak.get("power_out_W", 0.0)
    out["stall_torque_Nm"] = perf.max_torque(1e-3 * n0, amb, amb)["torque_Nm"]
    cont = perf.continuous_torque(speed)
    out.update({
        "continuous_torque_Nm": cont["torque_Nm"], "continuous_power_W": cont["power_out_W"],
        "continuous_current_Apeak": cont["i_peak_A"], "continuous_efficiency": cont["efficiency"],
        "continuous_current_density_A_per_mm2": cont["current_density_A_per_mm2"],
        "continuous_thermally_limited": cont["thermally_limited"],
        "continuous_T_winding_C": cont["T_winding_C"], "continuous_T_magnet_C": cont["T_magnet_C"],
        "torque_density_Nm_per_kg": cont["torque_Nm"] / ms["active_total"],
    })
    out.update({f"continuous_loss_{k}_W": v for k, v in cont["losses_W"].items()})
    if cont["T_winding_C"] > thermal.T_winding_max + 1.0:
        warn.append("cannot run continuously at this speed even with zero torque (overheats)")
    if "torque_Nm" in op or "i_q_A" in op:
        r = perf.solve(speed, torque=op.get("torque_Nm"), i_q=op.get("i_q_A"),
                       i_d=op.get("i_d_A"), thermal=True)
        out.update({
            "op_torque_Nm": r["torque_Nm"], "op_power_out_W": r["power_out_W"],
            "op_efficiency": r["efficiency"], "op_current_Apeak": r["i_peak_A"],
            "op_i_d_A": r["i_d_A"], "op_i_q_A": r["i_q_A"],
            "op_voltage_peak_phase_V": r["v_peak_phase_V"], "op_power_factor": r["power_factor"],
            "op_current_density_A_per_mm2": r["current_density_A_per_mm2"],
            "op_T_winding_C": r["T_winding_C"], "op_T_magnet_C": r["T_magnet_C"],
            "op_feasible": bool(r["feasible"] and r["thermal_ok"]), "op_limit": r["limit"],
        })
        out.update({f"op_loss_{k}_W": v for k, v in r["losses_W"].items()})
        if not r["feasible"]:
            warn.append(f"operating point not reachable ({r['limit']} limit)")
        elif not r["thermal_ok"]:
            warn.append("operating point overheats in steady state")
        T_ripple_I, T_m_hot = r["i_peak_A"], r["T_magnet_C"]
    else:
        T_ripple_I, T_m_hot = cont["i_peak_A"], cont["T_magnet_C"]

    tw = machine.torque_waveform(max(T_ripple_I, 1e-6), drive.control, T_magnet=amb)
    out["torque_ripple_pct"] = tw["ripple_pct"]

    dm = machine.demag_check(drive.i_max, max(T_m_hot, amb))
    out.update({"demag_B_min_T": dm["B_magnet_min"], "demag_B_knee_T": dm["B_knee"],
                "demag_margin_T": dm["margin_T"], "demag_safe": dm["safe"]})
    if not dm["safe"]:
        warn.append("magnets can demagnetise at i_max and operating temperature")

    th = perf.thermal.to_dict()
    out["thermal_time_constant_s"] = th["time_constant_s"]
    out["warnings"] = warn
    out["feasible"] = bool(dm["safe"] and machine.insulated_fill <= 0.62
                           and out.get("op_feasible", True))
    if detail:
        out["detail"] = {
            "winding": wd.to_dict(), "parameters": par, "emf_harmonics": emf,
            "thermal_network": th, "peak_point": _clean(peak), "continuous_point": _clean(cont),
        }
    return _clean(out)


def _clean(o):
    """Convert numpy scalars/arrays to plain JSON types."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


MACHINE_TYPES = {
    "spm": {"load": _load_spm, "evaluate": _evaluate_spm},
}


def load_design(design):
    """Build (machine, drive, thermal) from a design dict or JSON file path."""
    d = _as_dict(design)
    mt = d.get("machine_type", "spm")
    if mt not in MACHINE_TYPES:
        raise DesignError(f"unknown machine_type '{mt}'. Known: {sorted(MACHINE_TYPES)}")
    return MACHINE_TYPES[mt]["load"](d)


def evaluate(design, detail: bool = False) -> dict:
    """Evaluate a design; returns a flat, JSON-serialisable dict of metrics.

    Raises :class:`DesignError` if the design cannot be built at all.
    """
    d = _as_dict(design)
    mt = d.get("machine_type", "spm")
    if mt not in MACHINE_TYPES:
        raise DesignError(f"unknown machine_type '{mt}'. Known: {sorted(MACHINE_TYPES)}")
    return MACHINE_TYPES[mt]["evaluate"](d, detail=detail)


def set_path(design: dict, path: str, value) -> None:
    """Set a nested value with a dotted path, e.g. ``geometry.tooth_width``."""
    keys = path.split(".")
    node = design
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def get_path(design: dict, path: str):
    node = design
    for k in path.split("."):
        node = node[k]
    return node


def example_design(kind: str = "outrunner") -> dict:
    """Ready-made starting points."""
    if kind == "outrunner":       # 12N14P, 62 mm OD hobby outrunner
        return {
            "machine_type": "spm",
            "geometry": dict(slots=12, poles=14, rotor_type="outer", stator_gap_radius=0.025,
                             airgap=0.0007, magnet_thickness=0.0025, magnet_arc_ratio=0.85,
                             stack_length=0.020, tooth_width=0.0055, slot_depth=0.010,
                             stator_yoke=0.004, rotor_yoke=0.003, slot_opening=0.0022,
                             tooth_tip_height=0.001, magnetization="radial"),
            "winding": dict(turns_per_coil=20, wire_diameter=0.5e-3, strands=2, layers=2,
                            connection="star", parallel_paths=1),
            "magnet": "N42SH", "steel": "M270-35A", "rotor_steel": "MildSteel",
            "drive": dict(v_dc=24.0, i_max=25.0, control="sine"),
            "thermal": dict(ambient=25.0, h_conv=40.0, T_winding_max=120.0),
            "operating": dict(speed_rpm=600.0, torque_Nm=0.6),
        }
    if kind == "inrunner":        # 12N10P, 80 mm OD inner-rotor servo style
        return {
            "machine_type": "spm",
            "geometry": dict(slots=12, poles=10, rotor_type="inner", stator_gap_radius=0.022,
                             airgap=0.0008, magnet_thickness=0.003, magnet_arc_ratio=0.83,
                             stack_length=0.040, tooth_width=0.0062, slot_depth=0.011,
                             stator_yoke=0.0055, rotor_yoke=0.006, slot_opening=0.0025,
                             tooth_tip_height=0.0012, magnetization="parallel"),
            "winding": dict(turns_per_coil=14, wire_diameter=1.0e-3, strands=1, layers=2,
                            connection="star", parallel_paths=1),
            "magnet": "N42SH", "steel": "M270-35A", "rotor_steel": "MildSteel",
            "drive": dict(v_dc=48.0, i_max=20.0, control="sine"),
            "thermal": dict(ambient=25.0, h_conv=15.0, T_winding_max=120.0),
            "operating": dict(speed_rpm=1500.0, torque_Nm=1.0),
        }
    raise ValueError("kind must be 'outrunner' or 'inrunner'")
