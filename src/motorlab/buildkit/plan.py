"""Hand-winding plan: what to wind where, how to connect it, what to measure.

Frame of reference (the same as the simulator)
----------------------------------------------
Look at the stator from the **lead end** (the axial end where all connections
are made).  Slots are numbered counter-clockwise, slot 1 at angle zero; tooth
``k`` sits between slot ``k`` and slot ``k+1``.  Internally slots are 0-based
(``slot s`` at ``2*pi*s/Qs``, as in :mod:`motorlab.winding.layout`); every
human-readable label is 1-based.

Coil polarity
-------------
The simulator counts a conductor as positive ("go") when positive phase current
flows along +z, towards the viewer at the lead end (flux linkage is
right-handed, ``psi = L (A_go - A_return)``).  A coil with ``sign = +1`` has its
go side in ``slot_in``.  Current enters a coil at its *start* lead, so the
start lead of a positive coil dives into ``slot_out`` (away from the viewer),
crosses the far end, and comes back towards the viewer through ``slot_in``.
After N turns the *finish* lead emerges from ``slot_in``.  A negative coil is
the mirror image.  All start/finish slots, CW/CCW directions and the dot/cross
marks in the diagram follow from this one rule, so a motor wound from the guide
has the phase sequence and polarity the simulator computed.

Seen from the air gap, looking radially at the coil, the turns of a positive
coil run counter-clockwise on an inner-rotor stator and clockwise on an
outer-rotor stator (the viewer stands on opposite sides of the coil).

Resistance
----------
``R_coil = rho(T) N l_turn / (n_strands pi d^2 / 4)`` with the same mean turn
length as :class:`~motorlab.pmsm.machine.SPMMachine`, so the "active" phase
resistance equals the simulator's.  The values to expect on the meter add the
jumpers and leads.  Line-to-line: star ``R_a + R_b``; delta
``R_ab || (R_bc + R_ca)``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from math import asin, ceil, floor, pi, sqrt
from pathlib import Path

import numpy as np

from ..core.materials import (ALPHA_CU, DENSITY_CU, rho_cu, insulated_diameter_mm,
                              mm_to_awg)
from ..pmsm.geometry import SPMGeometry
from ..pmsm.machine import WindingSpec
from ..winding.layout import Winding
from . import parts as _parts

NAMING = {"ABC": "ABC", "UVW": "UVW", "RST": "RST", "L1L2L3": ("L1", "L2", "L3")}


class BuildError(ValueError):
    pass


@dataclass
class BuildOptions:
    naming: str = "ABC"            # phase / terminal letters: ABC, UVW, RST
    lead_length: float = 0.15      # free length of every terminal lead [m]
    wire_allowance: float = 0.10   # extra wire to cut on top of the estimate
    ambient_C: float = 20.0        # temperature at which you will measure
    jumper_slack: float = 0.010    # extra length per jumper for bends [m]
    liner_overhang: float = 2.0e-3  # slot liner sticking out per end [m]
    stator_bolt_holes: tuple | None = None   # (count, pitch_dia_mm, hole_dia_mm)
    shaft_diameter_mm: float | None = None
    rotor_rib_height_mm: float | None = None
    magnet_block_width_mm: float | None = None
    fixture_clearance_mm: float = 0.15
    fixture_wall_mm: float = 3.0
    fixture_height_mm: float | None = None
    stl_tolerance_mm: float = 0.02

    @classmethod
    def from_any(cls, o) -> "BuildOptions":
        if o is None:
            return cls()
        if isinstance(o, cls):
            return o
        names = {f for f in cls.__dataclass_fields__}
        unknown = set(o) - names
        if unknown:
            raise BuildError(f"unknown build options: {sorted(unknown)}; known: {sorted(names)}")
        return cls(**o)


@dataclass
class Inputs:
    geometry: SPMGeometry
    wspec: WindingSpec
    winding: Winding
    magnet: object
    steel: object
    rotor_steel: object
    name: str = "motor"
    machine: object | None = None
    design: dict | None = None


def resolve(design) -> Inputs:
    """Accept a design dict, a path to a design JSON, or an ``SPMMachine``."""
    name = "motor"
    if isinstance(design, Inputs):
        return design
    if isinstance(design, (str, Path)):
        name = Path(design).stem
        with open(design) as f:
            design = json.load(f)
    if isinstance(design, dict):
        mt = design.get("machine_type", "spm")
        if mt != "spm":
            raise BuildError(f"build outputs are implemented for machine_type 'spm', not '{mt}'")
        for key in ("geometry", "winding"):
            if key not in design:
                raise BuildError(f"design is missing the '{key}' section")
        from ..design import load_design          # the canonical loader (validates everything)
        m = load_design(design)[0]
        return Inputs(m.geom, m.wspec, m.winding, m.magnet, m.steel, m.rotor_steel,
                      design.get("name", name), m, dict(design))
    if hasattr(design, "geom") and hasattr(design, "wspec"):
        m = design
        return Inputs(m.geom, m.wspec, m.winding, m.magnet, m.steel, m.rotor_steel,
                      getattr(m, "name", name), m, None)
    raise BuildError("design must be a dict, a JSON path or an SPMMachine")


# ---------------------------------------------------------------------------
# layout helpers
# ---------------------------------------------------------------------------
def coil_phasor(winding: Winding, coil) -> complex:
    """Fundamental EMF phasor of a one-turn coil (unit magnitude per coil side pair)."""
    return coil.sign * np.exp(1j * winding.p * 2 * pi * coil.slot_in / winding.Qs)


def group_parallel_paths(winding: Winding, phase: int, paths: int) -> tuple[list[list[int]], str]:
    """Split the coils of one phase into ``paths`` groups with identical EMF phasor sums.

    Returns coil indices (into ``winding.coils``) per path and the grouping kind:
    ``"adjacent"`` (neighbouring coils, shortest jumpers) or ``"interleaved"``.
    Identical complex sums are required: equal magnitude alone would still
    drive circulating currents between the paths.
    """
    idx = sorted((i for i, c in enumerate(winding.coils) if c.phase == phase),
                 key=lambda i: winding.coils[i].slot_in)
    n = len(idx)
    if paths < 1 or n % paths:
        raise BuildError(f"{n} coils per phase cannot be split into {paths} parallel paths")
    e = {i: coil_phasor(winding, winding.coils[i]) for i in idx}
    if paths == 1:
        return [_shortest_order(winding, idx)], "series"
    m = n // paths

    def equal(groups):
        sums = [sum(e[i] for i in g) for g in groups]
        return all(abs(s - sums[0]) < 1e-9 for s in sums) and abs(sums[0]) > 1e-9

    for off in range(m):
        order = idx[off:] + idx[:off]
        groups = [order[k * m:(k + 1) * m] for k in range(paths)]
        if equal(groups):
            return [_shortest_order(winding, g) for g in groups], "adjacent"
    ang = np.round(np.angle([e[i] for i in idx]), 9)
    order = [idx[k] for k in np.argsort(ang, kind="stable")]
    groups = [_shortest_order(winding, sorted(order[k::paths],
                                               key=lambda i: winding.coils[i].slot_in))
              for k in range(paths)]
    if equal(groups):
        return groups, "interleaved"
    raise BuildError(f"no circulating-current-free grouping into {paths} parallel paths; "
                     f"valid values are {winding.valid_parallel_paths()}")


def _shortest_order(winding: Winding, idx: list[int]) -> list[int]:
    """Rotate a slot-ordered coil list so the longest gap is not jumpered."""
    n, Qs = len(idx), winding.Qs
    if n < 3:
        return list(idx)
    gaps = [(winding.coils[idx[(k + 1) % n]].slot_in - winding.coils[idx[k]].slot_in) % Qs
            for k in range(n)]
    k = max(range(n), key=lambda i: (gaps[i], -i))
    return idx[k + 1:] + idx[:k + 1]


def rotation_sense(winding: Winding) -> int:
    """+1 if the phase order A, B, C turns the rotor counter-clockwise seen from
    the lead end (towards higher slot numbers), -1 if clockwise.

    With ``S_ph = sum_s C[ph, s] exp(-j p theta_s)`` the PM flux linkage is
    ``psi_ph ~ Re(c conj(S_ph) exp(-j p alpha))``, so ``S_b = S_a exp(-j delta)``
    makes phase B lag phase A by ``delta`` when the rotor angle alpha grows.
    """
    S = winding.harmonic_sum(winding.p)
    return 1 if np.angle(S[1] / S[0]) < 0 else -1


def airgap_direction(sign: int, rotor_type: str) -> str:
    """Winding sense of a coil seen from the air gap: 'CW' or 'CCW'."""
    ccw = (sign > 0) == (rotor_type == "inner")
    return "CCW" if ccw else "CW"


def _slot_gap(Qs: int, a: int, b: int) -> int:
    d = abs(a - b) % Qs
    return min(d, Qs - d)


def exact_slot_area(g: SPMGeometry) -> float:
    """Gross slot area [m^2] between tooth-tip underside and slot bottom,
    exact for parallel-sided teeth (see ``parts.stator_area_exact``)."""
    Rt, Rb, wt = g.R_slot_top, g.R_slot_bottom, g.tooth_width

    def S(R, w):
        return 0.5 * w * sqrt(R * R - 0.25 * w * w) + R * R * asin(0.5 * w / R)

    return pi * abs(Rb * Rb - Rt * Rt) / g.slots - abs(S(Rb, wt) - S(Rt, wt))


def mean_turn_length(g: SPMGeometry, w: WindingSpec, winding: Winding) -> dict:
    """Mean turn geometry [m]; same model as ``SPMMachine.mean_turn_length``."""
    if winding.is_concentrated:
        share = 0.5 if w.layers == 2 else 1.0
        width = g.tooth_width + share * g.slot_width_mean
    else:
        width = winding.coil_span * 2 * pi * g.R_slot_mid / g.slots
    end = 0.5 * pi * width + 2 * w.end_extension
    return {"coil_width": width, "end_turn": end, "mean_turn": 2 * g.stack_length + 2 * end}


def _parallel(values) -> float:
    return 1.0 / sum(1.0 / v for v in values)


def scheme_string(winding: Winding, rotor_type: str) -> str | None:
    """Hobby notation per tooth: upper case = clockwise, lower case =
    counter-clockwise (seen from the air gap), '-' = unwound tooth."""
    if not winding.is_concentrated:
        return None
    t = ["-"] * winding.Qs
    for c in winding.coils:
        L = "ABC"[c.phase]
        t[c.slot_in] = L if airgap_direction(c.sign, rotor_type) == "CW" else L.lower()
    return "".join(t)


def scheme_family(winding: Winding) -> str:
    if not winding.is_concentrated:
        return (f"distributed, coil span {winding.coil_span} slots, "
                f"{'double' if winding.layers == 2 else 'single'} layer")
    if winding.layers == 1:
        return "LRK style: concentrated, every second tooth wound (single layer)"
    s = winding.tooth_string().upper()
    paired = any(s[i] == s[(i + 1) % len(s)] for i in range(len(s)))
    if paired:
        return "dLRK style: concentrated, all teeth wound, same-phase teeth side by side"
    return "concentrated, all teeth wound (double layer)"


# ---------------------------------------------------------------------------
# the plan
# ---------------------------------------------------------------------------
def winding_plan(design, options=None) -> dict:
    """Complete, JSON-serialisable hand-winding plan for a design.

    See the module docstring for conventions.  Keys: ``summary``, ``conventions``,
    ``phases`` (ordered coils per parallel path), ``connection``, ``wire``,
    ``resistance``, ``slot_fill``, ``checks``, ``bom``, ``steps``, ``warnings``.
    """
    inp = resolve(design)
    opt = BuildOptions.from_any(options)
    g, w, wd = inp.geometry, inp.wspec, inp.winding
    Qs = wd.Qs
    try:
        letters = NAMING[opt.naming.upper()]
    except KeyError:
        raise BuildError(f"naming must be one of {sorted(NAMING)}") from None
    warnings: list[str] = []
    conc = wd.is_concentrated
    N = w.turns_per_coil
    a1 = pi * w.wire_diameter ** 2 / 4                  # one strand
    d_ins = 1e-3 * insulated_diameter_mm(w.wire_diameter * 1e3, w.insulation_grade)
    mt = mean_turn_length(g, w, wd)
    T = opt.ambient_C
    r_per_m = rho_cu(T) / (w.strands * a1)              # bundle of strands in hand
    coil_len = N * mt["mean_turn"]
    r_coil = r_per_m * coil_len
    slot_pitch_mid = 2 * pi * g.R_slot_mid / Qs

    # ---- coils, paths, jumpers -----------------------------------------
    phases = []
    for ph in range(3):
        L = letters[ph]
        groups, kind = group_parallel_paths(wd, ph, w.parallel_paths)
        paths_out = []
        k = 0
        for pi_, grp in enumerate(groups, 1):
            coils_out, jumpers = [], []
            for ci in grp:
                c = wd.coils[ci]
                k += 1
                start = c.slot_out if c.sign > 0 else c.slot_in
                finish = c.slot_in if c.sign > 0 else c.slot_out
                coils_out.append({
                    "id": f"{L}{k}", "phase": L, "path": pi_, "coil_index": ci,
                    "sign": c.sign, "slot_in": c.slot_in, "slot_out": c.slot_out,
                    "tooth": c.slot_in + 1 if conc else None,
                    "slots": [c.slot_in + 1, c.slot_out + 1],
                    "start_slot": start + 1, "finish_slot": finish + 1,
                    "direction": airgap_direction(c.sign, g.rotor_type),
                    "turns": N,
                    "emf_angle_deg": float(np.degrees(np.angle(coil_phasor(wd, c)))) % 360.0,
                    "wire_length_m": coil_len,
                    "resistance_ohm": r_coil,
                })
            for c0, c1 in zip(coils_out, coils_out[1:]):
                gap = _slot_gap(Qs, c0["finish_slot"], c1["start_slot"])
                length = gap * slot_pitch_mid + opt.jumper_slack
                jumpers.append({"from": c0["id"], "to": c1["id"],
                                "from_slot": c0["finish_slot"], "to_slot": c1["start_slot"],
                                "slot_pitches": gap, "length_m": length,
                                "sleeve": gap > 1})
            wire = (len(coils_out) * coil_len + sum(j["length_m"] for j in jumpers)
                    + 2 * opt.lead_length)
            paths_out.append({
                "path": pi_, "coils": coils_out, "jumpers": jumpers,
                "start_lead": f"{coils_out[0]['id']}-S", "end_lead": f"{coils_out[-1]['id']}-F",
                "start_slot": coils_out[0]["start_slot"], "end_slot": coils_out[-1]["finish_slot"],
                "wire_length_m": wire,
                "cut_length_m": wire * (1 + opt.wire_allowance),
                "resistance_active_ohm": len(coils_out) * r_coil,
                "resistance_ohm": r_per_m * wire,
            })
        phases.append({
            "phase": L, "index": ph, "grouping": kind, "paths": paths_out,
            "resistance_active_ohm": _parallel([p["resistance_active_ohm"] for p in paths_out]),
            "resistance_ohm": _parallel([p["resistance_ohm"] for p in paths_out]),
        })

    # ---- connection ----------------------------------------------------
    def leads(ph, which):
        return [p[which] for p in phases[ph]["paths"]]

    if w.connection == "star":
        terminals = [{"terminal": letters[i], "join": leads(i, "start_lead")} for i in range(3)]
        neutral = [l for i in range(3) for l in leads(i, "end_lead")]
        joints = [{"name": "star point", "join": neutral, "insulate": True}]
    else:
        terminals = [{"terminal": letters[i],
                      "join": leads(i, "start_lead") + leads((i + 2) % 3, "end_lead")}
                     for i in range(3)]
        joints = []
    sense = rotation_sense(wd)
    order = "".join(letters) if isinstance(letters, str) else " ".join(letters)
    connection = {
        "type": w.connection, "parallel_paths": w.parallel_paths,
        "terminals": terminals, "joints": joints,
        "rotation": {
            "phase_order": order,
            "direction_from_lead_end": "counter-clockwise" if sense > 0 else "clockwise",
            "note": "Swap any two motor leads to reverse the direction.",
        },
    }

    # ---- wire ------------------------------------------------------------
    total_len = sum(p["wire_length_m"] for ph in phases for p in ph["paths"])
    strand_len = total_len * w.strands
    buy_len = strand_len * (1 + opt.wire_allowance)
    cu_mass = DENSITY_CU * a1 * strand_len
    wire = {
        "bare_diameter_mm": w.wire_diameter * 1e3,
        "insulated_diameter_mm": d_ins * 1e3,
        "awg_equivalent": round(mm_to_awg(w.wire_diameter * 1e3), 1),
        "insulation_grade": w.insulation_grade,
        "strands_in_hand": w.strands,
        "copper_area_mm2": w.strands * a1 * 1e6,
        "mean_turn_length_mm": mt["mean_turn"] * 1e3,
        "end_turn_length_mm": mt["end_turn"] * 1e3,
        "length_per_coil_m": coil_len,
        "length_per_path_m": phases[0]["paths"][0]["wire_length_m"],
        "cut_length_per_path_m": max(p["cut_length_m"] for ph in phases for p in ph["paths"]),
        "pieces_to_cut": 3 * w.parallel_paths * w.strands,
        "total_length_m": strand_len,
        "length_to_buy_m": buy_len,
        "copper_mass_g": cu_mass * 1e3,
        "mass_to_buy_g": DENSITY_CU * a1 * buy_len * 1e3,
        "resistance_per_m_ohm": rho_cu(T) / a1,
    }

    # ---- resistance check values -----------------------------------------
    R = [ph["resistance_ohm"] for ph in phases]
    Ra = [ph["resistance_active_ohm"] for ph in phases]

    def line_line(Rp):
        out = {}
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            key = f"{letters[i]}-{letters[j]}"
            if w.connection == "star":
                out[key] = Rp[i] + Rp[j]
            else:   # branch i lies between terminal i and terminal j
                out[key] = Rp[i] * (Rp[j] + Rp[k]) / (Rp[i] + Rp[j] + Rp[k])
        return out

    ll = line_line(R)
    scale = lambda t: (1 + ALPHA_CU * (t - 20.0)) / (1 + ALPHA_CU * (T - 20.0))
    resistance = {
        "temperature_C": T,
        "coil_ohm": r_coil,
        "path_ohm": phases[0]["paths"][0]["resistance_ohm"],
        "phase_ohm": dict(zip(letters, R)),
        "phase_active_ohm": dict(zip(letters, Ra)),
        "line_to_line_ohm": ll,
        "line_to_line_active_ohm": line_line(Ra),
        "terminal_to_star_point_ohm": dict(zip(letters, R)) if w.connection == "star" else None,
        "tolerance": "absolute value within about +-10 % (end-turn length is an estimate); "
                     "the three readings must agree within 2 %",
        "temperature_coefficient_per_K": ALPHA_CU,
        "at_other_temperatures": {f"{t:g}": {k: v * scale(t) for k, v in ll.items()}
                                  for t in (10.0, 20.0, 30.0, 40.0)},
        "four_wire_test": {
            "current_A": 1.0,
            "expected_mV": {k: v * 1e3 for k, v in ll.items()},
            "how": "Pass 1.00 A DC through two motor leads from a current-limited supply "
                   "and measure the voltage directly at the leads; mV equals milliohm.",
        } if max(ll.values()) < 2.0 else None,
        "faults": _fault_table(w.connection, max(ll.values())),
    }

    # ---- slot fill -------------------------------------------------------
    A_slot = exact_slot_area(g)
    liner = w.slot_liner
    perim = 2 * g.slot_depth + g.slot_width_top + g.slot_width_bottom
    sep = (g.slot_depth if conc else g.slot_width_mean) * liner if w.layers == 2 else 0.0
    A_liner = perim * liner + sep
    A_net = A_slot - A_liner
    n_wires = w.layers * N * w.strands
    cu_fill = n_wires * a1 / A_slot
    ins_fill = n_wires * pi * d_ins ** 2 / 4 / max(A_net, 1e-12)
    if A_net <= 0:
        verdict, level = "impossible: the slot liner alone fills the slot", 4
    elif ins_fill < 0.40:
        verdict, level = "easy: plenty of room, turns need not be laid neatly", 0
    elif ins_fill < 0.50:
        verdict, level = "comfortable for hand winding with reasonably tidy layers", 1
    elif ins_fill < 0.60:
        verdict, level = "tight: lay every turn side by side and keep tension even", 2
    elif ins_fill < 0.68:
        verdict, level = ("very tight: at the limit of hand winding, expect to rewind; "
                          "consider one wire size smaller"), 3
    else:
        verdict, level = ("will not fit: more wire than a hand-wound slot can hold; "
                          "reduce turns or wire diameter"), 4
    if level >= 3:
        warnings.append(f"Slot fill {ins_fill:.0%} of the lined slot: {verdict}.")
    side_w = (0.5 if w.layers == 2 and conc else 1.0) * g.slot_width_mean - 1.5 * liner
    depth = g.slot_depth - 2 * liner
    if w.layers == 2 and not conc:
        depth = 0.5 * depth - 0.5 * liner
    per_layer = max(int(floor(depth / d_ins)), 0)
    n_layers = int(ceil(N * w.strands / per_layer)) if per_layer else None
    build = d_ins * (1 + (n_layers - 1) * sqrt(3) / 2) if n_layers else None
    opening_ok = d_ins <= 0.9 * g.slot_opening
    if not opening_ok:
        warnings.append(
            f"Insulated wire ({d_ins * 1e3:.2f} mm) does not pass the slot opening "
            f"({g.slot_opening * 1e3:.2f} mm) with clearance; wind on a split or segmented "
            "stator, or use more strands of thinner wire.")
    slot_fill = {
        "slot_area_mm2": A_slot * 1e6, "liner_area_mm2": A_liner * 1e6,
        "net_area_mm2": A_net * 1e6,
        "wires_per_slot": n_wires, "coil_sides_per_slot": w.layers,
        "copper_fill": cu_fill, "insulated_fill": ins_fill,
        "verdict": verdict, "level": level,
        "limits": "insulated wire area / lined slot area: below 0.40 easy, 0.40-0.50 "
                  "comfortable, 0.50-0.60 tight, 0.60-0.68 very tight, above 0.68 not "
                  "achievable by hand (rule of thumb for round wire)",
        "layer_plan": {
            "turns_per_layer": per_layer, "layers": n_layers,
            "build_mm": None if build is None else build * 1e3,
            "available_width_mm": side_w * 1e3,
            "fits": None if build is None else bool(build <= side_w),
            "note": "estimate for neatly layered wire in a slot of mean width",
        },
        "slot_opening_mm": g.slot_opening * 1e3,
        "wire_passes_slot_opening": bool(opening_ok),
    }
    if build is not None and build > side_w and level < 3:
        warnings.append("Neat layers would be wider than the space beside the tooth "
                        f"({build * 1e3:.2f} mm needed, {side_w * 1e3:.2f} mm available): "
                        "expect a tight fit near the tooth tips.")

    # ---- simulator cross-checks and bench tests --------------------------
    checks = {"resistance": resistance}
    m = inp.machine
    if m is not None:
        try:
            p = m.parameters(T_winding=T, T_magnet=T)
            ke = p["ke_line_peak_Vs_per_rad"]
            checks["simulator"] = {
                "phase_resistance_ohm": m.phase_resistance(T),
                "line_to_line_inductance_uH": p["L_line_line_H"] * 1e6,
                "kv_rpm_per_V": p["kv_rpm_per_V"],
                "back_emf_line_to_line_Vrms_per_1000rpm": ke * (1000 * 2 * pi / 60) / sqrt(2),
                "electrical_frequency_Hz_per_1000rpm": g.p * 1000 / 60,
                "note": "Spin the finished motor with a drill at a known speed and measure "
                        "AC volts between two leads; it should match within about 5 %. "
                        "A low reading on one pair means a reversed or shorted coil.",
            }
        except Exception as e:     # field model problems must not block the build guide
            warnings.append(f"Simulator check values unavailable: {e}")
    if wd.symmetry == 1:
        warnings.append("This slot/pole combination has unbalanced magnetic pull "
                        "(gcd(slots, poles) = 1): expect more bearing load and noise.")

    summary = {
        "name": inp.name, "slots": Qs, "poles": wd.poles, "rotor_type": g.rotor_type,
        "layers": w.layers, "coil_span_slots": wd.coil_span, "concentrated": conc,
        "coils_total": len(wd.coils), "coils_per_phase": wd.coils_per_phase,
        "turns_per_coil": N, "strands_in_hand": w.strands,
        "parallel_paths": w.parallel_paths, "connection": w.connection,
        "series_turns_per_phase": wd.coils_per_phase * N / w.parallel_paths,
        "winding_factor": wd.winding_factor(),
        "scheme": scheme_string(wd, g.rotor_type), "family": scheme_family(wd),
        "wound_teeth": sorted(c.slot_in + 1 for c in wd.coils) if conc else None,
        "naming": list(letters),
    }
    conventions = {
        "view": "from the lead end (the side where the connections are made)",
        "slot_numbering": "slot 1 at 3 o'clock, counting counter-clockwise",
        "tooth_numbering": "tooth k lies between slot k and slot k+1",
        "direction": "CW / CCW as seen from the air gap, looking at the tooth face",
        "scheme": "upper case = clockwise, lower case = counter-clockwise, - = empty tooth",
        "start_finish": "S = start lead (goes into its slot away from you), "
                        "F = finish lead (comes out of its slot towards you)",
        "polarity_marks": "dot = current towards you, cross = current away from you, "
                          "for positive current into the phase terminal",
        "indices": "slot_in / slot_out / coil_index are 0-based as in the simulator; "
                   "slots, tooth, start_slot, finish_slot are 1-based labels",
    }
    plan = {
        "summary": summary, "conventions": conventions, "phases": phases,
        "connection": connection, "wire": wire, "resistance": resistance,
        "slot_fill": slot_fill, "checks": checks, "warnings": warnings,
    }
    plan["bom"] = bill_of_materials(inp, plan, opt)
    plan["steps"] = _steps(inp, plan, opt)
    return plan


def _fault_table(connection: str, r_ll: float) -> list[dict]:
    if connection == "star":
        return [
            {"reading": "two pairs open circuit, one pair normal",
             "cause": "the phase common to the two open pairs is broken or not joined to the star point"},
            {"reading": "one pair clearly lower than the other two",
             "cause": "shorted turns in one of the two phases of that pair, or a coil missing"},
            {"reading": "all three equal but far from the expected value",
             "cause": "wrong wire size, wrong turn count, or wrong number of parallel paths"},
        ]
    return [
        {"reading": f"one pair about {2 * r_ll * 1.5:.3g} ohm (twice the phase value), "
                    f"two pairs about {r_ll * 1.5:.3g} ohm",
         "cause": "one delta branch is open: the high reading is across the broken phase"},
        {"reading": "one pair clearly lower than the other two",
         "cause": "shorted turns in the phase between those two terminals"},
        {"reading": "all three equal but far from the expected value",
         "cause": "wrong wire size, wrong turn count, or wrong number of parallel paths"},
    ]


# ---------------------------------------------------------------------------
def bill_of_materials(inp: Inputs, plan: dict, opt: BuildOptions) -> list[dict]:
    g, w = inp.geometry, inp.wspec
    wire, steel, rsteel, mag = plan["wire"], inp.steel, inp.rotor_steel, inp.magnet
    L = g.stack_length
    rows = []

    def row(item, qty, unit, spec, note=""):
        rows.append({"item": item, "quantity": qty, "unit": unit, "spec": spec, "note": note})

    grade = {1: "grade 1 (single build)", 2: "grade 2 (heavy build)", 3: "grade 3 (triple build)"}
    row("Enamelled copper wire", round(wire["length_to_buy_m"], 1), "m",
        f"{wire['bare_diameter_mm']:.3g} mm bare (about AWG {wire['awg_equivalent']:g}), "
        f"{grade.get(w.insulation_grade, '')}, class 180 or better",
        f"{wire['mass_to_buy_g']:.0f} g including {opt.wire_allowance:.0%} allowance; "
        f"cut {wire['pieces_to_cut']} pieces of {wire['cut_length_per_path_m']:.2f} m")
    area_mm2 = _parts.stator_area_exact(g)
    thick = getattr(steel, "thickness", 0.0) or 0.0
    stacking = getattr(steel, "stacking", 1.0)
    od = 2e3 * max(g.R_stator_back, g.R_s)
    if thick > 0:
        n_lam = int(round(L * stacking / thick))
        row("Stator laminations", n_lam, "pcs",
            f"{steel.name}, {thick * 1e3:.2f} mm, cut from stator_lamination.dxf "
            f"(outside diameter {od:.2f} mm)",
            f"stack height {L * 1e3:.1f} mm at stacking factor {stacking:.2f}; "
            f"{area_mm2 * 1e-6 * L * stacking * steel.density * 1e3:.0f} g of steel; "
            f"cut length {_parts.stator_profile(g).cut_length() / 1e3:.2f} m per lamination")
    else:
        row("Stator core", 1, "pc", f"{steel.name}, solid, {L * 1e3:.1f} mm long",
            f"{area_mm2 * 1e-6 * L * steel.density * 1e3:.0f} g")
    rp = _parts.rotor_profile(g, opt.shaft_diameter_mm)
    rt = getattr(rsteel, "thickness", 0.0) or 0.0
    r_mass = rp.area() * 1e-6 * L * rsteel.density * 1e3
    r_od, r_id = 2e3 * max(g.R_r, g.R_rotor_back), 2e3 * min(g.R_r, g.R_rotor_back)
    if rt > 0:
        row("Rotor laminations", int(round(L * getattr(rsteel, "stacking", 1.0) / rt)), "pcs",
            f"{rsteel.name}, {rt * 1e3:.2f} mm, cut from rotor_lamination.dxf", f"{r_mass:.0f} g")
    else:
        kind = "ring" if g.rotor_type == "outer" else "core"
        row(f"Rotor back-iron {kind}", 1, "pc",
            f"{rsteel.name}, outside {r_od:.2f} mm, inside {r_id:.2f} mm, length {L * 1e3:.1f} mm",
            f"{r_mass:.0f} g; turn from solid bar or tube")
    md = _parts.magnet_dimensions(g)
    row("Magnets", md["count"], "pcs",
        f"{mag.name} arc segment, outer radius {md['outer_radius_mm']:.2f} mm, inner radius "
        f"{md['inner_radius_mm']:.2f} mm, {md['arc_angle_deg']:.2f} deg, length "
        f"{md['length_mm']:.1f} mm, {md['magnetization']} magnetisation",
        f"{md['count'] // 2} north-out and {md['count'] // 2} south-out; "
        f"{md['volume_each_mm3'] * 1e-9 * mag.density * 1e3:.1f} g each; "
        f"temperature rating at least {mag.T_max:g} C")
    liner_len = L + 2 * opt.liner_overhang
    perim = 2 * g.slot_depth + g.slot_width_top + g.slot_width_bottom
    row("Slot liner", g.slots, "pcs",
        f"insulation paper (Nomex 410 or similar) {w.slot_liner * 1e3:.2f} mm, "
        f"{perim * 1e3 + 4:.1f} x {liner_len * 1e3:.1f} mm each",
        f"folded into a U; total {g.slots * (perim + 4e-3) * liner_len * 1e4:.0f} cm2")
    if w.layers == 2:
        row("Phase separators", g.slots, "pcs",
            f"insulation paper {w.slot_liner * 1e3:.2f} mm, "
            f"{(g.slot_depth if plan['summary']['concentrated'] else g.slot_width_mean) * 1e3:.1f}"
            f" x {liner_len * 1e3:.1f} mm", "between the two coil sides sharing a slot")
    n_j = sum(len(p["jumpers"]) for ph in plan["phases"] for p in ph["paths"])
    n_sleeve = sum(j["sleeve"] for ph in plan["phases"] for p in ph["paths"] for j in p["jumpers"])
    row("Insulation sleeving", round(0.05 * (n_sleeve + 6 * w.parallel_paths) + 0.1, 2), "m",
        "glass-fibre or silicone sleeve to suit the wire bundle",
        f"for {n_sleeve} of {n_j} jumpers, the leads and the joints")
    row("Lead wire", 3, "pcs", f"flexible silicone wire, at least "
        f"{wire['copper_area_mm2'] * (1.0 if w.connection == 'star' else sqrt(3)) * w.parallel_paths:.2f}"
        " mm2 copper", "one per motor terminal, soldered or crimped to the winding ends")
    row("Lacing cord and tape", 1, "set", "polyester lacing cord, polyimide tape", "tie the end turns")
    row("Impregnating varnish or epoxy", 1, "set", "class F or H", "locks the turns and improves cooling")
    row("Magnet adhesive", 1, "set", "structural epoxy or anaerobic retaining compound",
        "rated above the magnet working temperature")
    row("Shaft, bearings, housing", 1, "set", "not part of the electromagnetic design",
        f"rotor core bore {2e3 * g.R_rotor_back:.2f} mm" if g.rotor_type == "inner" else
        f"stator bore {2e3 * g.R_stator_back:.2f} mm")
    return rows


# ---------------------------------------------------------------------------
def _steps(inp: Inputs, plan: dict, opt: BuildOptions) -> list[dict]:
    g, w = inp.geometry, inp.wspec
    s, wire, conn = plan["summary"], plan["wire"], plan["connection"]
    conc = s["concentrated"]
    steps = []

    def add(title, text, items=None, kind="step"):
        steps.append({"n": len(steps) + 1, "title": title, "text": text,
                      "items": items or [], "kind": kind})

    bundle = (f"{w.strands} wires in hand (side by side, treated as one conductor)"
              if w.strands > 1 else "a single wire")
    add("Mark the stator",
        "Decide which end is the lead end and keep it facing you. Mark slot 1 with a paint "
        f"pen and number the slots 1 to {s['slots']} counter-clockwise. Tooth k is the tooth "
        "between slot k and slot k+1.")
    add("Insulate the slots",
        f"Fit a liner in each of the {s['slots']} slots, sticking out "
        f"{opt.liner_overhang * 1e3:.0f} mm at both ends. Check that no bare steel edge can "
        "touch the wire, the corners at the slot ends are where shorts to the core happen.")
    add("Cut the wire",
        f"Cut {wire['pieces_to_cut']} pieces of {wire['cut_length_per_path_m']:.2f} m "
        f"({wire['bare_diameter_mm']:.3g} mm wire). Each "
        f"{'parallel path of a phase' if w.parallel_paths > 1 else 'phase'} is wound with "
        f"{bundle} without a break, so the jumpers between coils are simply the wire "
        "carried on to the next coil.")
    for ph in plan["phases"]:
        for p in ph["paths"]:
            tag = f"Phase {ph['phase']}" + (f", path {p['path']}" if w.parallel_paths > 1 else "")
            items = []
            jmap = {j["from"]: j for j in p["jumpers"]}
            for c in p["coils"]:
                where = (f"tooth {c['tooth']}" if conc else
                         f"slots {c['start_slot']} and {c['finish_slot']}")
                txt = (f"Coil {c['id']} on {where}: take the wire down slot {c['start_slot']} "
                       f"away from you, wind {c['turns']} turns {_word(c['direction'])} "
                       f"(seen from the air gap), ending with the wire coming up out of slot "
                       f"{c['finish_slot']}.")
                j = jmap.get(c["id"])
                if j:
                    nxt = next(x for x in p["coils"] if x["id"] == j["to"])
                    if j["slot_pitches"] == 0:
                        txt += (f" Carry straight on: the wire turns round at the lead end and "
                                f"goes back down the same slot {j['to_slot']} for coil {nxt['id']}.")
                    else:
                        txt += (f" Jumper {j['length_m'] * 1e3:.0f} mm along the lead end to slot "
                                f"{j['to_slot']}" + (", in sleeving." if j["sleeve"] else "."))
                items.append(txt)
            add("Wind " + tag[0].lower() + tag[1:],
                f"Leave {opt.lead_length * 1e3:.0f} mm free and tag it {p['start_lead']} "
                f"(start). After the last coil leave {opt.lead_length * 1e3:.0f} mm and tag it "
                f"{p['end_lead']} (finish).", items, kind="wind")
    if conn["type"] == "star":
        items = [f"Terminal {t['terminal']}: " + " + ".join(t["join"]) for t in conn["terminals"]]
        items.append("Star point: join " + " + ".join(conn["joints"][0]["join"])
                     + ", solder, sleeve it and tie it to the end turns.")
        add("Connect in star", "Strip the enamel, twist, solder and insulate each joint.", items,
            kind="connect")
    else:
        items = [f"Terminal {t['terminal']}: join " + " + ".join(t["join"])
                 for t in conn["terminals"]]
        add("Connect in delta",
            "The finish of each phase joins the start of the next. Strip the enamel, twist, "
            "solder and insulate each joint.", items, kind="connect")
    r = plan["resistance"]
    items = [f"{k}: {_ohm(v)}" for k, v in r["line_to_line_ohm"].items()]
    if r["four_wire_test"]:
        items.append("These values are too low for a two-wire multimeter. "
                     + r["four_wire_test"]["how"] + " Expect "
                     + ", ".join(f"{k} {v:.1f} mV" for k, v in
                                 r["four_wire_test"]["expected_mV"].items()) + ".")
    add("Measure the resistance",
        f"Before varnishing, measure between each pair of leads at about {r['temperature_C']:g} C. "
        "The three readings must agree with each other within 2 %; the absolute value may be "
        "off by about 10 %.", items, kind="check")
    add("Test the insulation",
        "Measure from each lead to the bare stator steel: it must read open circuit "
        "(above 20 megohm on a multimeter, or above 100 megohm at 500 V with an insulation "
        "tester). Any reading means the enamel is damaged against the core; find it now.",
        kind="check")
    sim = plan["checks"].get("simulator")
    if sim:
        add("Check the back-EMF",
            "Assemble the rotor, spin the motor with a drill and measure AC volts between two "
            f"leads. Expect {sim['back_emf_line_to_line_Vrms_per_1000rpm']:.2f} V rms per "
            f"1000 rpm on every pair (Kv about {sim['kv_rpm_per_V']:.0f} rpm/V, "
            f"{sim['electrical_frequency_Hz_per_1000rpm']:.1f} Hz per 1000 rpm). Equal readings "
            "on all three pairs confirm that no coil is reversed.", kind="check")
    add("Finish",
        "Lace the end turns, fit sleeved lead wires, then varnish or epoxy the winding and "
        "cure it. Measure the resistance and insulation once more after curing. With the "
        f"phase order {conn['rotation']['phase_order']} the rotor turns "
        f"{conn['rotation']['direction_from_lead_end']} seen from the lead end; swap any two "
        "leads to reverse it.")
    return steps


def _word(d: str) -> str:
    return "clockwise" if d == "CW" else "counter-clockwise"


def _ohm(v: float) -> str:
    if v < 1.0:
        return f"{v * 1e3:.1f} milliohm"
    return f"{v:.3f} ohm"
