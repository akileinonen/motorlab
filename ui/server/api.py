"""JSON bridge between the motorlab core and the web UI.

Every public function takes plain dicts (parsed JSON) and returns plain,
JSON-serialisable dicts.  No physics lives here: this module only calls the
core package and reshapes its results.  The two exceptions are clearly
marked: the hand-winding connection plan (pure bookkeeping on the coil list)
and the sampling of the analytic field on a polar grid for the field map.

Design document (SI units, exactly the core's dataclass fields)::

    {
      "machine_type": "spm",
      "geometry": {SPMGeometry fields},
      "winding":  {WindingSpec fields},
      "magnet": "N42", "steel": "M270-35A", "rotor_steel": "MildSteel",
      "drive":   {Drive fields},
      "thermal": {Thermal fields}
    }
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import base64
import copy
import hashlib
import inspect
import io
import json
import shutil
import tempfile
import threading
import uuid
import time
import traceback
import zipfile
from math import pi, sqrt
import math

import numpy as np

from motorlab.core.materials import MU0, material_catalog, wire_sizes
from motorlab.pmsm.geometry import SPMGeometry
from motorlab.pmsm.machine import SPMMachine, WindingSpec
from motorlab.pmsm.performance import Drive, Performance, Thermal
from motorlab.winding.layout import PHASES, Winding

API_VERSION = 1


class DesignError(ValueError):
    """The design document is invalid (bad field, impossible geometry, ...)."""


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def jsonable(x):
    """Recursively convert numpy types; NaN/inf become None (valid JSON)."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else None
    return x


def default_design() -> dict:
    return PRESETS[0]["design"]


def _design(geometry: dict, winding: dict, magnet="N42", drive=None, thermal=None) -> dict:
    return {
        "machine_type": "spm",
        "geometry": SPMGeometry(**geometry).to_dict(),
        "winding": WindingSpec(**winding).to_dict(),
        "magnet": magnet, "steel": "M270-35A", "rotor_steel": "MildSteel",
        "drive": asdict(Drive(**(drive or {}))),
        "thermal": asdict(Thermal(**(thermal or {}))),
    }


def _presets() -> list[dict]:
    return [
        {"name": "12s14p outrunner (50 mm)", "description": "Tooth-wound outrunner, drone / gimbal class",
         "design": _design(
             dict(slots=12, poles=14, stator_gap_radius=0.025, airgap=0.0007, magnet_thickness=0.003,
                  stack_length=0.020, tooth_width=0.005, slot_depth=0.010, stator_yoke=0.004,
                  rotor_yoke=0.003, slot_opening=0.002, rotor_type="outer"),
             dict(turns_per_coil=20, wire_diameter=0.0005, strands=2),
             drive=dict(v_dc=24.0, i_max=20.0))},
        {"name": "9s6p inrunner (60 mm)", "description": "Small tooth-wound inner-rotor servo motor",
         "design": _design(
             dict(slots=9, poles=6, stator_gap_radius=0.016, airgap=0.0008, magnet_thickness=0.003,
                  stack_length=0.030, tooth_width=0.0055, slot_depth=0.009, stator_yoke=0.004,
                  rotor_yoke=0.005, slot_opening=0.0022, rotor_type="inner"),
             dict(turns_per_coil=30, wire_diameter=0.00056),
             drive=dict(v_dc=24.0, i_max=15.0))},
        {"name": "12s8p inrunner (80 mm)", "description": "Classic 3:2 slot/pole tooth-wound inrunner",
         "design": _design(
             dict(slots=12, poles=8, stator_gap_radius=0.022, airgap=0.0008, magnet_thickness=0.0035,
                  stack_length=0.040, tooth_width=0.0055, slot_depth=0.012, stator_yoke=0.005,
                  rotor_yoke=0.006, slot_opening=0.0025, rotor_type="inner"),
             dict(turns_per_coil=18, wire_diameter=0.0008),
             drive=dict(v_dc=48.0, i_max=30.0))},
        {"name": "24s4p distributed (90 mm)", "description": "Lap-wound distributed winding, 2 slots per pole per phase",
         "design": _design(
             dict(slots=24, poles=4, stator_gap_radius=0.025, airgap=0.0008, magnet_thickness=0.004,
                  stack_length=0.050, tooth_width=0.0032, slot_depth=0.011, stator_yoke=0.009,
                  rotor_yoke=0.008, slot_opening=0.002, rotor_type="inner"),
             dict(turns_per_coil=12, wire_diameter=0.00071),
             drive=dict(v_dc=48.0, i_max=20.0))},
        {"name": "36s42p hub outrunner (150 mm)", "description": "Direct-drive hub-motor style outrunner",
         "design": _design(
             dict(slots=36, poles=42, stator_gap_radius=0.070, airgap=0.0008, magnet_thickness=0.003,
                  stack_length=0.025, tooth_width=0.0055, slot_depth=0.016, stator_yoke=0.006,
                  rotor_yoke=0.004, slot_opening=0.0025, rotor_type="outer"),
             dict(turns_per_coil=10, wire_diameter=0.0008, strands=3),
             drive=dict(v_dc=48.0, i_max=40.0))},
    ]


def build(design: dict):
    """design dict -> (SPMMachine, Drive, Thermal).  Raises DesignError."""
    if not isinstance(design, dict):
        raise DesignError("design must be a JSON object")
    mt = design.get("machine_type", "spm")
    if mt != "spm":
        raise DesignError(f"machine_type '{mt}' is not supported yet (only 'spm')")
    try:
        geom = SPMGeometry.from_dict(dict(design["geometry"]))
        wspec = WindingSpec.from_dict(dict(design["winding"]))
        machine = SPMMachine(geom, wspec,
                             magnet=design.get("magnet", "N42"),
                             steel=design.get("steel", "M270-35A"),
                             rotor_steel=design.get("rotor_steel", "MildSteel"))
        drive = Drive.from_dict(design.get("drive") or {})
        thermal = Thermal.from_dict(design.get("thermal") or {})
    except DesignError:
        raise
    except (ValueError, KeyError, TypeError) as e:     # GeometryError, WindingError, bad fields
        msg = str(e.args[0] if e.args else e).strip()
        if isinstance(e, KeyError):
            msg = f"missing field '{msg}'"
        msg = msg[:1].upper() + msg[1:]
        raise DesignError(msg if msg.endswith((".", "!", "?")) else msg + ".") from e
    return machine, drive, thermal


def _rotor(design: dict):
    """Rotor construction (optional "rotor" section of the design); affects rotor losses."""
    from motorlab.pmsm.performance import RotorConstruction
    try:
        return RotorConstruction.from_dict(design.get("rotor") or {})
    except (ValueError, TypeError) as e:
        raise DesignError(f"Rotor section: {e}.") from e


def _performance(design: dict):
    machine, drive, thermal = build(design)
    return machine, drive, thermal, Performance(machine, drive, thermal, _rotor(design))


# ---------------------------------------------------------------------------
# catalog
# ---------------------------------------------------------------------------
def catalog() -> dict:
    cat = material_catalog()
    return jsonable({
        "api_version": API_VERSION,
        "magnets": cat["magnets"],
        "steels": cat["steels"],
        "wire_sizes_mm": {"metric": wire_sizes("metric"), "awg": wire_sizes("awg")},
        "presets": PRESETS,
        "default_design": default_design(),
    })


# ---------------------------------------------------------------------------
# hand-winding connection plan (bookkeeping only)
# ---------------------------------------------------------------------------
def connection_plan(machine: SPMMachine) -> dict:
    """Which coil goes where, in which sense, and how the coils join up.

    Conventions (the core's, see ``motorlab.winding.layout``): the stator is
    viewed from the +z end with angles counter-clockwise; slot ``s`` (0-based
    here, shown 1-based in the UI) is centred at ``360*s/Qs`` degrees and tooth
    ``s`` sits between slot ``s`` and ``s+1``.  A coil with sign +1 carries
    positive phase current toward the viewer (+z, dot, upper case in the layout
    string) in ``slot_in`` and away from the viewer (cross) in ``slot_out``.

    ``direction`` is the winding sense seen from the air gap, looking along the
    radius at the tooth tip: a +1 coil is counter-clockwise seen from the bore
    (inner rotor) and clockwise seen from outside the stator (outer rotor).
    All coils have the same turns.

    Parallel paths are formed exactly like the core's
    ``Winding.valid_parallel_paths`` check: coils of a phase are sorted by the
    angle of their EMF phasor and dealt round-robin, so that every path has
    the same EMF and no circulating current flows.
    """
    w, ws = machine.winding, machine.wspec
    a = ws.parallel_paths
    outer = machine.geom.rotor_type == "outer"
    phases = []
    for ph in range(3):
        idx = [i for i, c in enumerate(w.coils) if c.phase == ph]
        ang = np.array([w.coils[i].sign * np.exp(1j * w.p * 2 * pi * w.coils[i].slot_in / w.Qs)
                        for i in idx])
        order = np.argsort(np.round(np.angle(ang), 9), kind="stable")
        paths = []
        for k in range(a):
            members = sorted(idx[j] for j in order[k::a])
            steps = []
            for n, ci in enumerate(members):
                c = w.coils[ci]
                steps.append({
                    "coil": ci,
                    "tooth": c.slot_in if w.is_concentrated else None,
                    "slot_in": c.slot_in, "slot_out": c.slot_out,
                    "sign": c.sign,
                    "direction": "CCW" if (c.sign > 0) != outer else "CW",
                    "turns": ws.turns_per_coil,
                    "order": n + 1,
                })
            paths.append({"path": k + 1, "coils": steps})
        phases.append({"phase": PHASES[ph], "paths": paths})
    mtl = machine.mean_turn_length
    wire_per_coil = ws.turns_per_coil * mtl
    return {
        "concentrated": w.is_concentrated,
        "layers": w.layers,
        "coil_span_slots": w.coil_span,
        "parallel_paths": a,
        "connection": ws.connection,
        "turns_per_coil": ws.turns_per_coil,
        "strands_in_hand": ws.strands,
        "wire_diameter_mm": ws.wire_diameter * 1e3,
        "insulated_diameter_mm": ws.insulated_diameter * 1e3,
        "mean_turn_length_mm": mtl * 1e3,
        "wire_length_per_coil_m": wire_per_coil,
        "wire_length_per_phase_m": wire_per_coil * w.coils_per_phase * ws.strands,
        "wire_length_total_m": wire_per_coil * len(w.coils) * ws.strands,
        "direction_convention": "CCW/CW as seen from the air gap, looking along the radius at the tooth tip; "
                                "slots numbered counter-clockwise seen from the +z end (dot = current toward the viewer)",
        "phases": phases,
    }


# ---------------------------------------------------------------------------
# evaluate: fast summary used on every parameter change
# ---------------------------------------------------------------------------
def _warnings(machine: SPMMachine, iron: dict, wd: dict) -> list[dict]:
    out = []

    def add(level, code, message):
        out.append({"level": level, "code": code, "message": message})
    fill = machine.insulated_fill
    if fill > 0.75:
        add("error", "fill", f"Slot fill {100 * fill:.0f} % of the lined slot: the wire will not fit.")
    elif fill > 0.60:
        add("warning", "fill", f"Slot fill {100 * fill:.0f} % is above the ~60 % that is practical by hand.")
    for key, name, lim in (("B_tooth", "Tooth", 1.8), ("B_stator_yoke", "Stator yoke", 1.6),
                           ("B_rotor_yoke", "Rotor yoke", 1.8)):
        if iron[key] > lim:
            add("warning", "saturation",
                f"{name} flux density {iron[key]:.2f} T is above {lim} T: the iron is saturating.")
    if wd["unbalanced_magnetic_pull"]:
        add("warning", "ump", "gcd(slots, poles) = 1: unbalanced magnetic pull (noise, bearing load).")
    kw = wd["winding_factor_fundamental"]
    if kw < 0.85:
        add("warning", "kw", f"Fundamental winding factor is only {kw:.3f}.")
    g = machine.geom
    if g.slot_opening < machine.wspec.insulated_diameter * 1.5:
        add("warning", "slot_opening",
            "Slot opening is narrower than 1.5 wire diameters: hard to feed the wire through.")
    return out


def evaluate(design: dict, T_winding: float = 20.0, T_magnet: float = 20.0) -> dict:
    machine, drive, thermal = build(design)
    rotor = _rotor(design)
    g = machine.geom
    wd = machine.winding.to_dict()
    iron = machine.iron_flux_densities(T_magnet)
    radii = {
        "R_rotor_back": g.R_rotor_back, "R_r": g.R_r, "R_m": g.R_m, "R_s": g.R_s,
        "R_slot_top": g.R_slot_top, "R_slot_bottom": g.R_slot_bottom,
        "R_stator_back": g.R_stator_back, "outer_radius": g.outer_radius,
    }
    return jsonable({
        "design": {
            "machine_type": "spm", "geometry": g.to_dict(), "winding": machine.wspec.to_dict(),
            "magnet": machine.magnet.name, "steel": machine.steel.name,
            "rotor_steel": machine.rotor_steel.name,
            "drive": asdict(drive), "thermal": asdict(thermal),
            **({"rotor": design["rotor"]} if design.get("rotor") else {}),
        },
        "radii": radii,
        "geometry_derived": g.derived(),
        "winding": wd,
        "plan": connection_plan(machine),
        "parameters": machine.parameters(T_winding, T_magnet),
        "fill": {
            "copper_fill": machine.copper_fill, "insulated_fill": machine.insulated_fill,
            "conductors_per_slot": machine.conductors_per_slot,
            "slot_area_mm2": g.slot_area * 1e6,
            "slot_liner_area_mm2": machine.slot_liner_area * 1e6,
        },
        "masses_kg": machine.masses(),
        "rotor_inertia_kgm2": machine.rotor_inertia(),
        "iron": iron,
        "cogging_peak_Nm": machine.cogging_peak(T_magnet),
        "drive": {"v_max_phase_peak_V": drive.v_max,
                  "no_load_speed_rpm": Performance(machine, drive, thermal, rotor).no_load_speed(T_magnet)},
        "warnings": _warnings(machine, iron, wd),
    })


# ---------------------------------------------------------------------------
# waveforms: back-EMF, flux linkage, torque, cogging
# ---------------------------------------------------------------------------
def waveforms(design: dict, speed_rpm: float = 1000.0, i_peak: float | None = None,
              mode: str | None = None, gamma_deg: float = 0.0, T_magnet: float = 20.0,
              n: int = 360) -> dict:
    """All waveforms over one electrical period (x axis: electrical degrees)."""
    machine, drive, _ = build(design)
    n = int(min(max(n, 60), 2880))
    mode = mode or drive.control
    i_peak = drive.i_max if i_peak is None else float(i_peak)
    p = machine.p
    alpha = np.linspace(0, 2 * pi / p, n, endpoint=False)
    w_m = speed_rpm * 2 * pi / 60
    ke = machine.dpsi_dalpha(alpha, T_magnet)                 # V s/rad per phase winding
    psi = machine.flux_linkage(alpha, T_magnet)
    e_ph = ke * w_m
    if machine.wspec.connection == "delta":
        e_ll = e_ph                                           # terminals see the phase windings
    else:
        e_ll = np.stack([e_ph[0] - e_ph[1], e_ph[1] - e_ph[2], e_ph[2] - e_ph[0]])
    tw = machine.torque_waveform(i_peak, mode, gamma_deg, T_magnet, n_pos=n)
    i_ph_amp = i_peak / (sqrt(3) if machine.wspec.connection == "delta" else 1.0)
    cur = machine.phase_currents(alpha, i_ph_amp, mode, gamma_deg, T_magnet)
    NL = machine.winding.cogging_periods_per_rev
    a_c = np.linspace(0, 2 * pi / NL, 181)
    cog = machine.cogging_torque(a_c, T_magnet)
    return jsonable({
        "speed_rpm": speed_rpm, "i_peak_A": i_peak, "mode": mode, "gamma_deg": gamma_deg,
        "T_magnet_C": T_magnet,
        "theta_e_deg": np.degrees(alpha * p),
        "rotor_angle_deg": np.degrees(alpha),
        "emf_phase_V": e_ph, "emf_line_V": e_ll,
        "emf_line_labels": ["A", "B", "C"] if machine.wspec.connection == "delta" else ["A-B", "B-C", "C-A"],
        "flux_linkage_Wb": psi,
        "phase_current_A": cur,
        "torque_Nm": tw["torque"], "torque_cogging_Nm": tw["cogging"],
        "torque_mean_Nm": tw["mean"], "torque_ripple_pp_Nm": tw["ripple_pp"],
        "torque_ripple_pct": tw["ripple_pct"],
        "emf_harmonics": machine.emf_harmonics(T_magnet),
        "emf_phase_peak_V": float(np.abs(e_ph).max()),
        "emf_line_peak_V": float(np.abs(e_ll).max()),
        "emf_line_rms_V": float(sqrt(np.mean(e_ll[0] ** 2))),
        "cogging": {"rotor_angle_deg": np.degrees(a_c), "torque_Nm": cog,
                    "period_deg": 360.0 / NL, "peak_Nm": float(np.abs(cog).max()),
                    "note": "Analytical estimate: period exact, amplitude within about a factor of two."},
    })


# ---------------------------------------------------------------------------
# field: air-gap waveform + polar map of the analytic open-circuit field
# ---------------------------------------------------------------------------
def _field_at(f, r: float, theta: np.ndarray, alpha: float):
    """(B_r, B_t) of the slotless analytic solution at radius r (gap or magnet).

    In the magnet region B = mu0 mu_r H + mu0 M with H = -grad(phi), so
    B_t = mu0 mu_r (k/r) phi_k sin(k theta) + mu0 M_tk sin(k theta), where the
    tangential magnetisation harmonic follows from M_n = M_rn + k M_tn.
    """
    k = f.k
    ang = np.outer(theta - alpha, k)
    lo, hi = sorted((f.R_m, f.R_s))
    in_gap = lo - 1e-12 <= r <= hi + 1e-12
    if in_gap:
        br, bt = f.Br(r), f.Bt(r)
    else:
        phi, _ = f._phi2(r)
        Mt = (f.Mn - f.Mr) / k
        br = f.Br_magnet(r)
        bt = MU0 * (f.mu_r * (k / r) * phi + Mt)
    return np.cos(ang) @ br, np.sin(ang) @ bt


def field(design: dict, rotor_angle_deg: float = 0.0, T_magnet: float = 20.0,
          n_theta: int = 361, n_r: int = 24, span: str = "pole_pair") -> dict:
    """Open-circuit field of the slotless analytic model.

    ``span``: "pole_pair" (two pole pitches) or "full" (360 degrees).
    Angles are mechanical degrees measured in the stator frame; the rotor
    (north-pole centre) sits at ``rotor_angle_deg``.
    """
    machine, _, _ = build(design)
    g = machine.geom
    f = machine.field(T_magnet)
    sat = machine.saturation_factor(T_magnet) if machine.saturation else 1.0
    alpha = math.radians(rotor_angle_deg)
    width = 2 * pi if span == "full" else 2 * pi / g.p
    n_theta = int(min(max(n_theta, 61), 1441))
    n_r = int(min(max(n_r, 6), 80))
    theta = alpha - width / 2 + np.linspace(0.0, width, n_theta)
    # air-gap line at mid gap of the equivalent slotless machine
    r_gap = 0.5 * (f.R_m + f.R_s)
    br_g, bt_g = _field_at(f, r_gap, theta, alpha)
    # polar grid: rotor iron surface -> magnet -> gap -> stator surface
    r_lo, r_hi = sorted((f.R_r, f.R_s))
    radii = np.linspace(r_lo, r_hi, n_r)
    Br = np.empty((n_r, n_theta))
    Bt = np.empty((n_r, n_theta))
    for i, r in enumerate(radii):
        Br[i], Bt[i] = _field_at(f, float(r), theta, alpha)
    # the magnetisation exists only under the magnet arc, the harmonic series
    # already contains that; saturation scales everything uniformly
    Br *= sat
    Bt *= sat
    return jsonable({
        "model": "analytic slotless (Zhu/Howe), Carter-corrected gap, open circuit",
        "rotor_angle_deg": rotor_angle_deg, "T_magnet_C": T_magnet,
        "saturation_factor": sat,
        "theta_deg": np.degrees(theta),
        "gap": {"radius_m": r_gap, "Br_T": sat * br_g, "Bt_T": sat * bt_g,
                "Br_fundamental_T": sat * float(abs(f.Br(r_gap)[0])),
                "Br_peak_T": float(np.abs(sat * br_g).max())},
        "harmonics": {"order_electrical": (f.k // g.p), "Br_T": sat * np.abs(f.Br(r_gap))},
        "map": {"r_m": radii, "Br_T": Br, "Bt_T": Bt, "Bmag_T": np.hypot(Br, Bt),
                "R_r": f.R_r, "R_m": f.R_m, "R_s_eff": f.R_s, "R_s": g.R_s},
        "iron": machine.iron_flux_densities(T_magnet),
    })


# ---------------------------------------------------------------------------
# operating points and maps
# ---------------------------------------------------------------------------
def operating_point(design: dict, speed_rpm: float, torque_Nm: float | None = None,
                    i_q: float | None = None, i_d: float | None = None,
                    thermal: bool = True) -> dict:
    machine, drive, th, perf = _performance(design)
    if torque_Nm is None and i_q is None:
        i_q = drive.i_max
    res = perf.solve(float(speed_rpm), torque=torque_Nm, i_q=i_q, i_d=i_d, thermal=bool(thermal))
    i_pk = res["i_peak_A"]
    res["demag"] = machine.demag_check(i_pk, res["T_magnet_C"])
    res["thermal_network"] = perf.thermal.to_dict()
    res["limits"] = {"T_winding_max_C": th.T_winding_max, "T_magnet_max_C": machine.magnet.T_max,
                     "i_max_A": drive.i_max, "v_max_V": drive.v_max}
    return jsonable(res)


def efficiency_map(design: dict, n_speed: int = 25, n_torque: int = 25,
                   max_speed_rpm: float | None = None) -> dict:
    machine, drive, th, perf = _performance(design)
    n_speed = int(min(max(n_speed, 5), 60))
    n_torque = int(min(max(n_torque, 5), 60))
    res = perf.efficiency_map(n_speed, n_torque, max_speed_rpm)
    res["no_load_speed_rpm"] = perf.no_load_speed(res["T_magnet_C"])
    res["power_W"] = [[None if e is None else t * n * 2 * pi / 60 for n, e in zip(res["speed_rpm"], row)]
                      for t, row in zip(res["torque_Nm"], res["efficiency"])]
    res["envelope_power_W"] = [t * n * 2 * pi / 60 for t, n in zip(res["envelope_torque_Nm"], res["speed_rpm"])]
    return jsonable(res)


def combos(max_slots: int = 36, max_poles: int = 42, layers: int = 2,
           concentrated_only: bool = False) -> dict:
    from motorlab.winding.layout import combo_table
    rows = combo_table(range(3, int(min(max_slots, 72)) + 1, 3), range(2, int(min(max_poles, 80)) + 1, 2),
                       layers=int(layers), concentrated_only=bool(concentrated_only))
    return jsonable({"rows": rows})


# ---------------------------------------------------------------------------
# finite-element field (motorlab.fem), resampled on a square grid for the browser
# ---------------------------------------------------------------------------
_FEM_CACHE: dict = {}
_FEM_LOCK = threading.Lock()
B_SCALE_T = 2.4          # colour-scale ceiling for |B|, fixed so animation frames compare


def _fem_for(design: dict, mesh: str = "full"):
    """(machine, drive, MotorFEM) for a design, cached (meshing is done once).

    mesh: "full" (the validated default mesh) or "fast" (MeshParams.fast(), a
    coarser preview mesh: same solver, about 2.4x fewer unknowns).
    """
    from motorlab.fem import MeshParams, MotorFEM
    if mesh not in ("full", "fast"):
        raise DesignError("mesh must be 'full' or 'fast'")
    key = mesh + json.dumps(design, sort_keys=True)
    hit = _FEM_CACHE.get(key)
    if hit is None:
        machine, drive, _ = build(design)
        hit = (machine, drive, MotorFEM(machine, mesh=MeshParams.fast() if mesh == "fast" else None))
        if len(_FEM_CACHE) >= 4:
            _FEM_CACHE.pop(next(iter(_FEM_CACHE)))
        _FEM_CACHE[key] = hit
    return hit


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def fem_field(design: dict, rotor_angle_deg: float = 0.0, mode: str = "load",
              i_peak: float | None = None, gamma_deg: float = 0.0, n: int = 320, mesh: str = "full") -> dict:
    """One nonlinear FEM solution, resampled to an n x n image of the cross-section.

    mesh: "full" (default, the validated mesh) or "fast" (coarser preview mesh,
    roughly 3x quicker; flux and torque within about 0.5 %, see docs/FEM.md).

    mode: "open" (magnets only), "load" (magnets + phase currents for this rotor
    angle, as the drive would apply them) or "armature" (currents only, magnets
    switched off, to see the stator's own field).

    The grid covers [-extent, +extent] in x and y (stator frame, x to the right,
    row 0 at the TOP, i.e. y = +extent).  ``bmag`` is |B| as uint8 (0..255 maps
    to 0..b_scale_T), ``a`` the vector potential A_z as little-endian uint16
    (0..65535 maps to a_min..a_max, Wb/m; its contour lines are the flux lines)
    and ``region`` the material per pixel as uint8 (see region_names; 255 =
    outside the machine).  All three are base64 of row-major arrays.
    """
    if mode not in ("open", "load", "armature"):
        raise DesignError("mode must be 'open', 'load' or 'armature'")
    n = int(min(max(n, 96), 640))
    with _FEM_LOCK:
        machine, drive, fem = _fem_for(design, mesh)
        alpha = math.radians(rotor_angle_deg)
        delta = machine.wspec.connection == "delta"
        i_line = drive.i_max if i_peak is None else float(i_peak)
        if mode == "open":
            cur = np.zeros(3)
        else:
            i_ph = i_line / (sqrt(3) if delta else 1.0)
            cur = machine.phase_currents(np.array([alpha]), i_ph, drive.control, gamma_deg)[:, 0]
        t0 = time.perf_counter()
        sol = fem.solve(alpha, currents=tuple(float(c) for c in cur), magnets=(mode != "armature"))
        t_solve = time.perf_counter() - t0
        img = fem.field_image(sol, n=n)          # exact point location, no re-triangulation
        iron = fem.iron_flux_densities(sol)
        n_sec = int(fem.mesh.n_sectors)
        n_nodes = int(len(fem.mesh.x)) * n_sec
        n_tri = (int(len(fem.mesh.tri)) + 2 * int(fem.mesh.N)) * n_sec
    r_out, extent = img["outer_radius"], img["extent"]
    bm, a_img, reg = img["bmag"], img["a"], img["region"]
    a_min, a_max = img["a_min"], img["a_max"]
    span = (a_max - a_min) or 1.0
    return jsonable({
        "model": "2-D nonlinear finite elements (motorlab.fem.MotorFEM), sliding air-gap band",
        "mode": mode, "rotor_angle_deg": rotor_angle_deg, "gamma_deg": gamma_deg,
        "i_peak_A": 0.0 if mode == "open" else i_line,
        "currents_A": cur, "torque_Nm": sol.torque, "flux_linkage_Wb": sol.flux_linkage,
        "converged": bool(sol.converged), "solve_time_s": t_solve,
        "n": n, "extent_m": extent, "outer_radius_m": r_out,
        "b_scale_T": B_SCALE_T, "b_max_T": img["b_max"],
        "a_min": a_min, "a_max": a_max,
        "bmag": _b64(np.clip(bm / B_SCALE_T * 255.0, 0, 255).astype(np.uint8)),
        "a": _b64(np.clip((a_img - a_min) / span * 65535.0, 0, 65535).astype("<u2")),
        "region": _b64(reg),
        "region_names": img["region_names"],
        "iron": iron,
        "mesh": {"nodes": n_nodes, "triangles": n_tri, "sectors": n_sec, "density": mesh},
    })


# ---------------------------------------------------------------------------
# 3-D finite-element field (motorlab.fem3d): background jobs, frame by frame
# ---------------------------------------------------------------------------
_FEM3D_JOBS: dict = {}           # only the newest job keeps its model and fields (they are large)
_FEM3D_STAGES = ["Waiting for the solver", "Building the 3D mesh", "Solving the 3D field",
                 "Solving the same motor without ends", "Done"]
H_LOG_RANGE = (1.0, 6.0)         # colour scale of |H|: 10^1 .. 10^6 A/m, logarithmic
MU_LOG_RANGE = (0.0, 4.0)        # colour scale of mu_r: 1 .. 10^4, logarithmic
FEM3D_MAX_FRAMES = 48


def _u8(a, lo: float, hi: float, log: bool = False) -> np.ndarray:
    a = np.asarray(a, float)
    if log:
        a = np.log10(np.maximum(a, 1e-30))
    return np.clip((a - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def _fem3d_encode_lines(lines: list, bound: float) -> dict:
    if not lines:
        return {"n_lines": 0, "n_points": 0, "bound_m": bound, "pos": "", "b": "", "start": ""}
    pts = np.concatenate([ln["points"] for ln in lines])
    start = np.cumsum([0] + [len(ln["points"]) for ln in lines])
    return {"n_lines": len(lines), "n_points": int(len(pts)), "bound_m": bound,
            "pos": _b64(np.clip(np.round(pts / bound * 32767.0), -32767, 32767).astype("<i2")),
            "b": _b64(_u8(np.concatenate([ln["b"] for ln in lines]), 0.0, B_SCALE_T)),
            "start": _b64(start.astype("<u4"))}


def _fem3d_run(job: dict, design: dict, o: dict):
    from motorlab.fem import MeshParams
    from motorlab.fem3d import MotorFEM3D, post
    from motorlab.fem.mesh import P_TOOTH

    def stage(i):
        job["step"], job["stage"], job["stage_started"] = i, _FEM3D_STAGES[i], time.time()

    try:
        with _FEM_LOCK:                           # one FEM solve at a time (2-D or 3-D) in this process
            if job.get("cancel"):
                raise DesignError("replaced by a newer 3D solve")
            machine, drive, _ = build(design)
            stage(1)
            fem = MotorFEM3D(machine, mesh=MeshParams() if o["quality"] == "fine" else MeshParams.fast(),
                             magnet_overhang=o["overhang_mm"] * 1e-3)
            job["fem"] = fem
            g = machine.geom
            geo = post.slice_geometry(fem)
            skewed = bool(np.any(fem.mesh.shift != 0))
            bound = 1.05 * max(g.outer_radius, float(fem.mesh.z[-1]))
            delta = machine.wspec.connection == "delta"
            i_line = drive.i_max if o["i_peak"] is None else float(o["i_peak"])
            i_ph = i_line / (sqrt(3) if delta else 1.0)
            if o["mode"] == "open":
                i_line = i_ph = 0.0
            n = o["frames"]
            period_deg = 360.0 / g.p
            job["meta"] = jsonable({
                "model": "3-D nonlinear finite elements (motorlab.fem3d.MotorFEM3D), scalar potential on tetrahedra",
                "mode": o["mode"], "gamma_deg": o["gamma_deg"], "i_peak_A": i_line,
                "quality": o["quality"], "overhang_mm": o["overhang_mm"], "n_frames": n,
                "period_deg": period_deg, "mirror": geo["mirror"], "skewed": skewed,
                "b_scale_T": B_SCALE_T, "h_log_range": H_LOG_RANGE, "mu_log_range": MU_LOG_RANGE,
                "stack_length_m": g.stack_length, "outer_radius_m": g.outer_radius, "lines": o["lines"] and not skewed, "line_cutoff": post.LINE_CUTOFF,
                "mesh": fem.summary(), "end_effects": None, "end_effects_note": None,
                "slice": {"n_nodes": int(len(geo["x"])), "n_triangles": int(len(geo["tri"])),
                          "x": _b64(geo["x"].astype("<f4")), "y": _b64(geo["y"].astype("<f4")),
                          "tri": _b64(geo["tri"].astype("<u4")), "node_rotor": _b64(geo["node_rotor"]),
                          "z_m": geo["z"], "n_sectors": geo["n_sectors"], "region_names": geo["region_names"]},
            })
            stage(2)
            for i in range(n):
                if job.get("cancel"):
                    raise DesignError("replaced by a newer 3D solve")
                ang = o["rotor_angle_deg"] + (i * period_deg / n if n > 1 else 0.0)
                alpha = math.radians(ang)
                cur = (np.zeros(3) if o["mode"] == "open" else
                       machine.phase_currents(np.array([alpha]), i_ph, drive.control, o["gamma_deg"])[:, 0])
                t0 = time.perf_counter()
                sol = fem.solve(alpha, currents=tuple(float(x) for x in cur))
                t_solve = time.perf_counter() - t0
                fr = post.FieldFrame.from_solution(sol)
                prof = fem.axial_profile(sol, P_TOOTH)
                lines = []
                if o["lines"] and not skewed:
                    smp = post.FieldSampler(fem, fr)
                    lines = post.trace_lines(smp, post.seed_points(fem, alpha, with_currents=o["mode"] != "open"))
                sv = post.slice_values(fem, fr)
                if i == 0:
                    job["meta"]["slice"]["region"] = _b64(sv["region"])
                job["frames"].append({
                    "field": fr,
                    "info": jsonable({
                        "index": i, "rotor_angle_deg": ang, "currents_A": cur, "torque_Nm": sol.torque,
                        "flux_linkage_Wb": sol.flux_linkage, "converged": bool(sol.converged),
                        "iterations": int(getattr(sol.info, "iterations", 0) or 0), "solve_time_s": t_solve,
                        "iron": fem.iron_flux_densities(sol), "regions": post.region_stats(fem, fr),
                        "tooth_profile": {"z_mm": prof["z"] * 1e3, "B_T": prof["B_mean"]},
                        "lines": _fem3d_encode_lines(lines, bound),
                        "slice": {"b": _b64(_u8(sv["b"], 0.0, B_SCALE_T)), "h": _b64(_u8(sv["h"], *H_LOG_RANGE, log=True)),
                                  "mu": _b64(_u8(sv["mu_r"], *MU_LOG_RANGE, log=True))},
                    }),
                    "surf": {},
                })
                job["frames_ready"] = i + 1
            if o["compare"]:
                stage(3)
                try:
                    job["meta"]["end_effects"] = jsonable(fem.end_effects(i_q=i_ph))
                except Exception as e:  # noqa: BLE001 - the field is still worth showing
                    job["meta"]["end_effects_note"] = f"{type(e).__name__}: {e}"
            stage(4)
            job["state"] = "done"
    except DesignError as e:
        job["state"], job["error"] = "error", str(e)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        job["state"], job["error"] = "error", f"{type(e).__name__}: {e}"
    job["finished"] = time.time()


def fem3d_start(design: dict, mode: str = "load", i_peak: float | None = None, gamma_deg: float = 0.0,
                rotor_angle_deg: float = 0.0, overhang_mm: float = 0.0, quality: str = "fast",
                compare: bool = True, frames: int = 1, lines: bool = True) -> dict:
    """Start 3-D field solutions in the background; poll ``fem3d_status`` with the returned job
    and fetch each solved rotor position with ``fem3d_frame``.

    mode: "open" (magnets only) or "load" (magnets + the phase currents of each rotor
    angle).  overhang_mm: magnets longer than the stack by this much per end.
    quality: "fast" (preview cross-section mesh, about 100k unknowns) or "fine"
    (the validated 2-D default mesh extruded, about 2.5x more unknowns and 4 GB).
    frames: 1, or the number of rotor positions across one electrical period starting
    at rotor_angle_deg.  lines: trace flux lines in every frame.  compare: also solve
    the same model without ends, for the end-effect numbers.

    Only the newest job keeps its fields; starting a job with the inputs of the newest
    one returns that job again.
    """
    if mode not in ("open", "load"):
        raise DesignError("mode must be 'open' or 'load'")
    if quality not in ("fast", "fine"):
        raise DesignError("quality must be 'fast' or 'fine'")
    if not (-20.0 <= overhang_mm <= 20.0):
        raise DesignError("overhang_mm must be between -20 and 20")
    frames = int(frames)
    if not (1 <= frames <= FEM3D_MAX_FRAMES):
        raise DesignError(f"frames must be between 1 and {FEM3D_MAX_FRAMES}")
    build(design)                                  # validation errors surface here, not in the job
    o = dict(mode=mode, i_peak=i_peak, gamma_deg=float(gamma_deg), rotor_angle_deg=float(rotor_angle_deg),
             overhang_mm=float(overhang_mm), quality=quality, compare=bool(compare), frames=frames, lines=bool(lines))
    key = json.dumps([design, o], sort_keys=True)
    for jid, j in _FEM3D_JOBS.items():
        if j["key"] == key and j["state"] != "error" and not j.get("cancel"):
            return {"job": jid}
    for j in _FEM3D_JOBS.values():                 # free the previous model and fields
        j["cancel"] = True
        if j["state"] != "running":
            j["frames"], j["fem"] = [], None
    for k in [k for k, j in _FEM3D_JOBS.items() if j["state"] != "running"]:
        _FEM3D_JOBS.pop(k, None)
    now = time.time()
    job = {"key": key, "state": "running", "step": 0, "stage": _FEM3D_STAGES[0], "started": now,
           "stage_started": now, "frames": [], "frames_ready": 0, "n_frames": frames, "meta": None, "fem": None,
           "compare": bool(compare)}
    jid = uuid.uuid4().hex[:12]
    _FEM3D_JOBS[jid] = job
    threading.Thread(target=_fem3d_run, args=(job, design, o), daemon=True).start()
    return {"job": jid}


def _fem3d_job(job: str) -> dict:
    j = _FEM3D_JOBS.get(job)
    if j is None:
        raise DesignError("this 3D result is no longer on the server (a newer solve replaced it, or the server restarted)")
    return j


def fem3d_status(job: str) -> dict:
    """State of a 3-D job: running or done, the current stage, how many frames are ready,
    and ``meta`` (everything that does not change from frame to frame) once the mesh exists."""
    j = _fem3d_job(job)
    now = j.get("finished") or time.time()
    out = {"state": j["state"], "step": j["step"], "stage": j["stage"], "compare": j["compare"],
           "frames_ready": j["frames_ready"], "n_frames": j["n_frames"],
           "elapsed_s": now - j["started"], "stage_elapsed_s": now - j["stage_started"], "meta": j["meta"]}
    if j["state"] == "error":
        out["error"] = j["error"]
    return out


def _fem3d_frame_rec(job: str, index: int):
    j = _fem3d_job(job)
    if not (0 <= int(index) < j["frames_ready"]) or not j["frames"]:
        raise DesignError("that frame is not solved yet")
    return j, j["frames"][int(index)]


def fem3d_frame(job: str, index: int = 0, cut_start_deg: float = 0.0, cut_deg: float = 90.0) -> dict:
    """One solved rotor position: numbers, region statistics, the surface of iron and magnets
    with |B|, |H| and mu_r per vertex (a wedge of cut_deg removed), flux lines and the
    values of every axial slice.  Byte arrays are base64; scales are in the job's meta."""
    j, rec = _fem3d_frame_rec(job, index)
    ck = (round(float(cut_start_deg), 6), round(float(cut_deg), 6))
    if ck not in rec["surf"]:
        cut = None
        if cut_deg > 0:
            a0 = math.radians(cut_start_deg)
            cut = (a0, a0 + math.radians(min(float(cut_deg), 359.0)))
        surf = j["fem"].field_surface(rec["field"], cut)
        rec["surf"] = {ck: {name: {"n_vertices": int(len(p["pos"])), "n_triangles": int(len(p["tri"])),
                                   "n_triangles_mid": int(len(p["tri_mid"])),
                                   "pos": _b64(p["pos"].astype("<f4")),
                                   "b": _b64(_u8(p["b"], 0.0, B_SCALE_T)),
                                   "h": _b64(_u8(p["h"], *H_LOG_RANGE, log=True)),
                                   "mu": _b64(_u8(p["mu_r"], *MU_LOG_RANGE, log=True)),
                                   "tri": _b64(p["tri"].astype("<u4")), "tri_mid": _b64(p["tri_mid"].astype("<u4"))}
                            for name, p in surf["parts"].items()}}
    return {**rec["info"], "cut_start_deg": cut_start_deg, "cut_deg": cut_deg, "parts": rec["surf"][ck]}


def fem3d_probe(job: str, index: int, x_mm: float, y_mm: float, z_mm: float) -> dict:
    """The field vector at one point (stator frame, z from mid-stack): B in tesla as
    x, y, z and as radial, tangential, axial components, from the nodal interpolation
    of the solution."""
    from motorlab.fem3d import post
    j, rec = _fem3d_frame_rec(job, index)
    with _FEM_LOCK:
        if "sampler" not in rec:
            for r in j["frames"]:
                r.pop("sampler", None)
            rec["sampler"] = post.FieldSampler(j["fem"], rec["field"])
        P = np.array([[x_mm, y_mm, z_mm]]) * 1e-3
        B, ok = rec["sampler"].B(P)
    if not ok[0]:
        raise DesignError("that point is outside the solved region")
    th = math.atan2(y_mm, x_mm)
    b = B[0]
    return jsonable({"x_mm": x_mm, "y_mm": y_mm, "z_mm": z_mm, "B_T": b, "B_abs_T": float(np.linalg.norm(b)),
                     "B_radial_T": b[0] * math.cos(th) + b[1] * math.sin(th),
                     "B_tangential_T": -b[0] * math.sin(th) + b[1] * math.cos(th), "B_axial_T": b[2]})


def fem3d_export(job: str, index: int = 0) -> dict:
    """Write one frame as a VTK unstructured grid (.vtu) for ParaView and return its download URL."""
    from motorlab.fem3d import post
    j, rec = _fem3d_frame_rec(job, index)
    token = hashlib.sha1(f"{job}:{int(index)}".encode()).hexdigest()[:16]
    out = BUILD_ROOT / token
    out.mkdir(parents=True, exist_ok=True)
    name = f"motor-3d-field-{int(index):02d}.vtu"
    info = post.write_vtu(j["fem"], rec["field"], out / name)
    return {"url": f"api/build/{token}/{name}", "name": name, "bytes": (out / name).stat().st_size, **info}


# ---------------------------------------------------------------------------
# build kit: winding plan, diagrams and downloadable files (motorlab.buildkit)
# ---------------------------------------------------------------------------
BUILD_ROOT = Path(tempfile.gettempdir()) / "motorlab-ui-build"
_NAMINGS = ("ABC", "UVW", "RST")


def _build_options(naming: str) -> dict:
    if naming not in _NAMINGS:
        raise DesignError(f"naming must be one of {_NAMINGS}")
    return {"naming": naming}


def build_plan(design: dict, naming: str = "ABC") -> dict:
    """The build kit's winding plan (JSON) and its two SVG diagrams."""
    import motorlab.buildkit as bk
    build(design)                                   # validate with clear messages first
    opts = _build_options(naming)
    try:
        plan = bk.winding_plan(copy.deepcopy(design), opts)
        return jsonable({
            "plan": plan,
            "winding_svg": bk.winding_diagram_svg(copy.deepcopy(design), options=opts)
            if "options" in inspect.signature(bk.winding_diagram_svg).parameters
            else bk.winding_diagram_svg(copy.deepcopy(design)),
            "connection_svg": bk.connection_diagram_svg(copy.deepcopy(design), options=opts)
            if "options" in inspect.signature(bk.connection_diagram_svg).parameters
            else bk.connection_diagram_svg(copy.deepcopy(design)),
        })
    except (bk.BuildError, bk.ProfileError) as e:
        raise DesignError(str(e)) from e


def build_files(design: dict, naming: str = "ABC") -> dict:
    """Write the whole build package (guide, BOM, DXF, STEP, STL) and list it.

    Files are served by the HTTP server under ``/api/build/<token>/<path>`` and
    as one archive under ``/api/build/<token>.zip``.
    """
    import motorlab.buildkit as bk
    build(design)
    opts = _build_options(naming)
    token = hashlib.sha1(json.dumps([design, opts], sort_keys=True).encode()).hexdigest()[:16]
    out = BUILD_ROOT / token
    marker = out / ".complete"
    if not marker.is_file():
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        try:
            manifest = bk.build_package(copy.deepcopy(design), str(out), opts)
        except (bk.BuildError, bk.ProfileError) as e:
            shutil.rmtree(out, ignore_errors=True)
            raise DesignError(str(e)) from e
        marker.write_text(json.dumps(manifest.get("files", {})))
    described = json.loads(marker.read_text())
    files = []
    for f in sorted(p for p in out.rglob("*") if p.is_file() and p.name != ".complete"):
        rel = f.relative_to(out).as_posix()
        files.append({"path": rel, "description": described.get(rel, ""), "bytes": f.stat().st_size,
                      "url": f"api/build/{token}/{rel}"})
    g = design["geometry"]
    name = f"motor-{g['slots']}s{g['poles']}p-build.zip"
    return {"token": token, "files": files, "zip_url": f"api/build/{token}.zip?name={name}", "zip_name": name}


def build_file_path(token: str, rel: str) -> Path | None:
    """Resolve a download path inside the build cache; None if it is not a file there."""
    if not token.isalnum():
        return None
    root = (BUILD_ROOT / token).resolve()
    target = (root / rel).resolve()
    if root not in target.parents or not target.is_file() or target.name == ".complete":
        return None
    return target


def build_zip(token: str) -> bytes | None:
    if not token.isalnum() or not (BUILD_ROOT / token / ".complete").is_file():
        return None
    root = BUILD_ROOT / token
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(p for p in root.rglob("*") if p.is_file() and p.name != ".complete"):
            z.write(f, f.relative_to(root).as_posix())
    return buf.getvalue()


PRESETS = _presets()

# ---------------------------------------------------------------------------
# "Design for me": thin wrappers over motorlab.opt.tools (the same calls the
# MCP server offers to an LLM, so studies started by either side show up here)
# ---------------------------------------------------------------------------
OPT_MAX_BUDGET = 20000


def _opt_call(name: str, args: dict | None = None) -> dict:
    try:
        from motorlab.opt import tools
    except Exception as e:  # noqa: BLE001 - optional part of the core
        raise DesignError(f"The optimizer is not available in this installation ({type(e).__name__}: {e}).") from e
    try:
        return jsonable(tools.call(name, args or {}))
    except tools.ToolError as e:
        msg = str(e).split(": ", 1)[-1] if str(e).startswith(("SpecError", "ToolError")) else str(e)
        raise DesignError(msg[:1].upper() + msg[1:]) from e


def _opt_args(study: str, run: str | None = None) -> dict:
    if not isinstance(study, str) or not study:
        raise DesignError("No study given.")
    args: dict = {"study": study}
    if run:
        args["run"] = str(run)
    return args


def opt_schema() -> dict:
    """Requirement fields (JSON schema with units and defaults), objective names, an example."""
    out = _opt_call("requirements_schema")
    out["algorithms"] = _opt_call("algorithms")
    out["mcp_command"] = "claude mcp add motorlab -- python -m motorlab.opt.mcp_server"
    return out


def opt_spec(requirements: dict) -> dict:
    """Requirements -> study description, assumptions and notes (no run)."""
    r = _opt_call("spec_from_requirements", {"requirements": requirements})
    return {"description": r["spec"].get("description", ""), "assumptions": r["assumptions"], "notes": r["notes"]}


def opt_start(requirements: dict, budget: int = 600, algorithm: str | None = None, seed: int = 0) -> dict:
    """Create a study from requirements and start a background run."""
    if not isinstance(budget, int) or isinstance(budget, bool) or not 20 <= budget <= OPT_MAX_BUDGET:
        raise DesignError(f"The number of designs to try must be between 20 and {OPT_MAX_BUDGET}.")
    r = _opt_call("spec_from_requirements", {"requirements": requirements})
    study = _opt_call("create_study", {"spec": r["spec"]})
    args = {"study": study["study"], "budget": budget, "seed": int(seed), "background": True}
    if algorithm:
        args["algorithm"] = algorithm
    run = _opt_call("run", args)
    return {"study": study["study"], "run": run["run"], "state": run["state"], "budget": budget,
            "algorithm": run.get("algorithm"), "description": r["spec"].get("description", ""),
            "assumptions": r["assumptions"], "notes": r["notes"]}


def opt_continue(study: str, budget: int = 600, algorithm: str | None = None) -> dict:
    """Another background run on an existing study, starting from its best designs."""
    if not isinstance(budget, int) or isinstance(budget, bool) or not 20 <= budget <= OPT_MAX_BUDGET:
        raise DesignError(f"The number of designs to try must be between 20 and {OPT_MAX_BUDGET}.")
    args = {**_opt_args(study), "budget": budget, "background": True, "warm_start": True}
    if algorithm:
        args["algorithm"] = algorithm
    return _opt_call("run", args)


def opt_status(study: str, run: str | None = None) -> dict:
    return _opt_call("status", _opt_args(study, run))


def opt_results(study: str, run: str | None = None, top: int = 12) -> dict:
    """Candidates (Pareto spread or ranking); each carries a design the viewer can open."""
    return _opt_call("results", {**_opt_args(study, run), "top": max(1, min(int(top), 40))})


def opt_studies() -> dict:
    return _opt_call("list_studies")


ROUTES = {
    "evaluate": evaluate,
    "waveforms": waveforms,
    "field": field,
    "operating_point": operating_point,
    "efficiency_map": efficiency_map,
    "combos": combos,
    "fem_field": fem_field,
    "fem3d_start": fem3d_start,
    "fem3d_status": fem3d_status,
    "fem3d_frame": fem3d_frame,
    "fem3d_probe": fem3d_probe,
    "fem3d_export": fem3d_export,
    "build_plan": build_plan,
    "build_files": build_files,
    "opt_schema": opt_schema,
    "opt_spec": opt_spec,
    "opt_start": opt_start,
    "opt_continue": opt_continue,
    "opt_status": opt_status,
    "opt_results": opt_results,
    "opt_studies": opt_studies,
}


def call_route(name: str, body: dict) -> dict:
    """Dispatch one API call; always returns the response envelope
    ``{"ok": true, "data": ...}`` or ``{"ok": false, "error": {"type", "message"}}``."""
    try:
        if name == "catalog":
            return {"ok": True, "data": catalog()}
        fn = ROUTES.get(name)
        if fn is None:
            return {"ok": False, "error": {"type": "not_found", "message": f"unknown route '{name}'"}}
        if not isinstance(body, dict):
            raise DesignError("request body must be a JSON object")
        params = inspect.signature(fn).parameters
        unknown = set(body) - set(params)
        if unknown:
            raise DesignError(f"unknown options for {name}: {sorted(unknown)}")
        return {"ok": True, "data": fn(**body)}
    except DesignError as e:
        return {"ok": False, "error": {"type": "design", "message": str(e)}}
    except Exception as e:  # noqa: BLE001 - report every failure to the UI
        traceback.print_exc()
        return {"ok": False, "error": {"type": "internal", "message": f"{type(e).__name__}: {e}"}}
