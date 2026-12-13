"""Manufacturable winding specification for hand winding.

* :func:`fit_wire` - largest wire (optionally several strands in hand) that
  fits the slot for a given number of turns.
* :func:`design_winding` - choose turns for a target Kv / no-load speed and
  then fit the wire; returns an updated design dict.
* :func:`winding_plan` - coil-by-coil winding instructions and the per-phase
  connection plan (series order, parallel paths, start/finish leads).
"""
from __future__ import annotations

import copy
from math import pi

import numpy as np

from ..core.materials import (wire_sizes, insulated_diameter_mm, mm_to_awg, DENSITY_CU,
                              rho_cu)
from .machine import SPMMachine, WindingSpec

PH = "ABC"


def fit_wire(machine: SPMMachine, turns_per_coil: int, max_fill: float = 0.58,
             max_strands: int = 4, system: str = "metric", opening_clearance: float = 0.2e-3,
             min_diameter: float = 0.15e-3) -> dict | None:
    """Pick wire diameter and strand count maximising copper area.

    Constraints: insulated-wire fill of the lined slot <= ``max_fill`` (0.55-0.60
    is realistic for careful hand winding, 0.45 for a first attempt) and the
    insulated wire must pass through the slot opening.  Among options within
    3 % of the best copper area the one with the fewest strands is preferred
    (easier to wind).  Returns None if nothing fits.
    """
    g, w = machine.geom, machine.wspec
    usable = g.slot_area - machine.slot_liner_area
    n_cond = w.layers * turns_per_coil
    best = []
    for d_mm in wire_sizes(system):
        d = d_mm * 1e-3
        if d < min_diameter:
            continue
        d_ins = 1e-3 * insulated_diameter_mm(d_mm, w.insulation_grade)
        if d_ins > g.slot_opening - opening_clearance:
            continue
        for n in range(1, max_strands + 1):
            fill = n_cond * n * pi * d_ins ** 2 / 4 / usable
            if fill <= max_fill:
                best.append((n * pi * d * d / 4, -n, d, n, fill))
    if not best:
        return None
    a_max = max(b[0] for b in best)
    near = [b for b in best if b[0] >= 0.97 * a_max]
    a, _, d, n, fill = max(near, key=lambda b: (b[1], b[0]))
    return {"wire_diameter": d, "strands": n, "copper_area_mm2": a * 1e6,
            "insulated_fill": fill, "awg_equivalent": round(mm_to_awg(d * 1e3), 1)}


def design_winding(design: dict, target_kv: float | None = None,
                   target_no_load_rpm: float | None = None, turns_per_coil: int | None = None,
                   max_fill: float = 0.58, max_strands: int = 4, system: str = "metric") -> dict:
    """Return a copy of ``design`` with turns and wire chosen.

    Give one of ``target_kv`` [rpm/V, peak line-line back-EMF], or
    ``target_no_load_rpm`` at the design's bus voltage, or ``turns_per_coil``.
    Flux linkage is proportional to turns, so turns follow from one evaluation
    (saturation makes this exact because the open-circuit field does not depend
    on the winding).
    """
    from ..design import load_design
    d = copy.deepcopy(design)
    machine, drive, _ = load_design(d)
    N0 = machine.wspec.turns_per_coil
    if turns_per_coil is None:
        kv0 = machine.kv_rpm_per_volt()
        if target_no_load_rpm is not None:
            from .performance import Performance
            n0 = Performance(machine, drive).no_load_speed(20.0)
            target_kv = kv0 * target_no_load_rpm / n0
        if target_kv is None:
            raise ValueError("give target_kv, target_no_load_rpm or turns_per_coil")
        turns_per_coil = max(1, int(round(N0 * kv0 / target_kv)))
    fit = fit_wire(machine, turns_per_coil, max_fill, max_strands, system)
    if fit is None:
        raise ValueError(f"no wire fits {turns_per_coil} turns per coil in this slot")
    d["winding"].update(turns_per_coil=int(turns_per_coil), wire_diameter=fit["wire_diameter"],
                        strands=fit["strands"])
    return d


def winding_plan(machine: SPMMachine, length_allowance: float = 0.10) -> dict:
    """Coil-by-coil winding and connection instructions.

    Teeth and slots are numbered from 1, counter-clockwise when looking at the
    stator from the side the lead wires come out.  For tooth coils,
    "CCW"/"CW" is the winding direction seen looking at the tooth tip from the
    air gap.  Following the coil order given, the finish lead of each coil
    joins the start lead of the next; the plan lists which leads go to the
    terminals and which form the star point (or the delta corners).

    This is the compact electromagnetic summary; :mod:`motorlab.buildkit` produces
    the full build package (diagrams, jumpers, bill of materials, CAD files).
    """
    wd, w, g = machine.winding, machine.wspec, machine.geom
    a = w.parallel_paths
    plan_phases = {}
    for ph in range(3):
        coils = [c for c in wd.coils if c.phase == ph]
        ang = np.array([c.sign * np.exp(1j * machine.p * 2 * pi * c.slot_in / g.slots) for c in coils])
        order = np.argsort(np.round(np.angle(ang), 9), kind="stable")
        paths = []
        for k in range(a):
            members = sorted((coils[i] for i in order[k::a]), key=lambda c: c.slot_in)
            paths.append([{
                "tooth": c.slot_in + 1 if wd.is_concentrated else None,
                "slot_go": c.slot_in + 1, "slot_return": c.slot_out + 1,
                # a positive coil (go = +z in slot_in, normal pointing radially inward) is
                # CCW seen from inside the bore and CW seen from outside the stator
                "direction": "CCW" if (c.sign > 0) == (g.rotor_type == "inner") else "CW",
                "turns": w.turns_per_coil,
            } for c in members])
        plan_phases[PH[ph]] = {
            "paths": paths,
            "start_lead": f"{PH[ph]}1 (start of first coil in each path)",
            "finish_lead": f"{PH[ph]}2 (finish of last coil in each path)",
        }
    if w.connection == "star":
        term = {"terminals": {"U": "A1", "V": "B1", "W": "C1"},
                "join": [["A2", "B2", "C2"]], "note": "A2, B2, C2 soldered together form the star point"}
    else:
        term = {"terminals": {"U": "A1+C2", "V": "B1+A2", "W": "C1+B2"},
                "join": [["A1", "C2"], ["B1", "A2"], ["C1", "B2"]],
                "note": "delta: finish of each phase joins the start of the next"}
    n_coils_phase = wd.coils_per_phase
    len_phase = n_coils_phase * w.turns_per_coil * machine.mean_turn_length * w.strands
    len_total = 3 * len_phase * (1 + length_allowance)
    a_strand = pi * w.wire_diameter ** 2 / 4
    return {
        "slots": g.slots, "poles": g.poles, "layers": w.layers,
        "connection": w.connection, "parallel_paths": a,
        "tooth_layout": wd.tooth_string() if wd.is_concentrated else None,
        "slot_layout": wd.layout_string(),
        "turns_per_coil": w.turns_per_coil,
        "strands_in_hand": w.strands,
        "wire_bare_diameter_mm": w.wire_diameter * 1e3,
        "wire_insulated_diameter_mm": w.insulated_diameter * 1e3,
        "wire_awg_equivalent": round(mm_to_awg(w.wire_diameter * 1e3), 1),
        "conductors_per_slot": machine.conductors_per_slot,
        "copper_fill": machine.copper_fill,
        "insulated_fill": machine.insulated_fill,
        "slot_area_mm2": g.slot_area * 1e6,
        "slot_opening_mm": g.slot_opening * 1e3,
        "slot_liner_mm": w.slot_liner * 1e3,
        "mean_turn_length_mm": machine.mean_turn_length * 1e3,
        "wire_length_per_phase_m": len_phase,
        "wire_length_total_with_allowance_m": len_total,
        "copper_mass_g": 1e3 * DENSITY_CU * 3 * len_phase * a_strand,
        "phase_resistance_20C_ohm": machine.phase_resistance(20.0),
        "line_line_resistance_20C_ohm": 2 * machine.resistance_star(20.0),
        "expected_line_line_inductance_uH": 2e6 * machine.inductance_star(),
        "expected_kv_rpm_per_V": machine.kv_rpm_per_volt(),
        "phases": plan_phases,
        "termination": term,
        "checks_after_winding": [
            "line-line resistance of all three pairs equal within 3 % and near the value above",
            "line-line inductance of all three pairs equal within 5 %",
            "insulation to the stator core > 10 Mohm",
            "spin the rotor with a drill: the three line-line back-EMF amplitudes are equal "
            "and match rpm / Kv",
        ],
    }
