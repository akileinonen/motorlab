"""From plain requirements to a study specification.

``spec_from_requirements`` turns "0.6 N m at 600 rpm from 24 V inside 63 mm"
into a complete, robustly parametrised study for :class:`MotorProblem`: the
envelope is fixed, all inner dimensions are ratios (so almost every sampled
design has a valid geometry), the turns per coil follow from a no-load speed ratio (so
the voltage always roughly matches the speed) and the wire is fitted to the
slot automatically for hand winding.
"""
from __future__ import annotations

import copy
from math import pi

from .. import design as D
from .motor import MotorProblem, SpecError

REQUIREMENTS_SCHEMA = {
    "type": "object",
    "required": ["torque_Nm", "speed_rpm", "v_dc", "max_outer_diameter_mm"],
    "additionalProperties": False,
    "properties": {
        "name": {"type": "string", "description": "Study name."},
        "torque_Nm": {"type": "number", "exclusiveMinimum": 0,
                      "description": "Continuous shaft torque at the rated speed [N m]."},
        "speed_rpm": {"type": "number", "exclusiveMinimum": 0,
                      "description": "Rated speed [rpm]."},
        "v_dc": {"type": "number", "exclusiveMinimum": 0,
                 "description": "DC bus / battery voltage [V]."},
        "max_outer_diameter_mm": {"type": "number", "exclusiveMinimum": 0,
                                  "description": "Outer diameter of the active parts [mm]. "
                                                 "The design uses all of it."},
        "max_stack_length_mm": {"type": "number", "exclusiveMinimum": 0,
                                "description": "Longest allowed lamination stack [mm]. "
                                               "Default: half the outer diameter."},
        "rotor_type": {"type": "string", "enum": ["outer", "inner"], "default": "outer",
                       "description": "outer = outrunner, inner = inrunner."},
        "slots": {"type": "integer", "description": "Stator slots. Default 12."},
        "poles": {"type": "integer",
                  "description": "Magnet poles. Default 14 (outer rotor) or 10 (inner rotor)."},
        "i_max_A": {"type": "number", "exclusiveMinimum": 0,
                    "description": "Peak phase current the controller can deliver [A]. Default: "
                                   "three times the estimated rated current."},
        "peak_torque_Nm": {"type": "number",
                           "description": "Short-time torque that must be reachable at the "
                                          "rated speed [N m]. Optional."},
        "target_kv_rpm_per_V": {"type": "number",
                                "description": "Required Kv, held within 7 %. Optional."},
        "max_mass_kg": {"type": "number", "description": "Limit on active mass [kg]. Optional."},
        "max_material_cost": {"type": "number",
                              "description": "Limit on material cost (spec prices). Optional."},
        "min_bore_diameter_mm": {"type": "number",
                                 "description": "Outer rotor only: smallest stator bore for the "
                                                "bearing tube [mm]. Default 20 % of the diameter."},
        "ambient_C": {"type": "number", "default": 25.0, "description": "Ambient temperature [C]."},
        "h_conv_W_per_m2K": {"type": "number",
                             "description": "Surface heat-transfer coefficient [W/m2/K]: about 15 "
                                            "in still air, 30-60 with airflow. Default 30 (outer "
                                            "rotor) or 15 (inner rotor)."},
        "T_winding_max_C": {"type": "number", "default": 120.0,
                            "description": "Allowed winding temperature [C]."},
        "magnet": {"type": "string", "default": "N42SH", "description": "Magnet grade."},
        "steel": {"type": "string", "default": "M270-35A", "description": "Lamination grade."},
        "control": {"type": "string", "enum": ["sine", "six_step"], "default": "sine",
                    "description": "sine = FOC, six_step = trapezoidal BLDC controller."},
        "skill": {"type": "string", "enum": ["beginner", "experienced"], "default": "beginner",
                  "description": "Hand-winding skill: beginner allows 45 % slot fill and two "
                                 "wires in hand, experienced 55 % and four."},
        "objectives": {"type": "array", "default": ["efficiency", "mass"],
                       "items": {"type": ["string", "object"]},
                       "description": "One to three of: efficiency, mass, cost, torque_ripple, "
                                      "cogging, continuous_torque, torque_density, volume, "
                                      "winding_effort, loss; or {metric, sense} objects."},
    },
}

OBJECTIVE_ALIASES = {
    "efficiency": ("op_efficiency", "max"),
    "mass": ("mass_active_total_kg", "min"),
    "cost": ("material_cost", "min"),
    "torque_ripple": ("torque_ripple_pct", "min"),
    "cogging": ("cogging_torque_peak_Nm", "min"),
    "continuous_torque": ("continuous_torque_Nm", "max"),
    "torque_density": ("torque_density_Nm_per_kg", "max"),
    "volume": ("active_volume_L", "min"),
    "winding_effort": ("total_turns_wound", "min"),
    "loss": ("op_loss_total_W", "min"),
}


def _check(req: dict) -> dict:
    if not isinstance(req, dict):
        raise SpecError("requirements must be a JSON object")
    props = REQUIREMENTS_SCHEMA["properties"]
    unknown = set(req) - set(props)
    if unknown:
        raise SpecError(f"unknown requirement fields {sorted(unknown)}; known: {sorted(props)}")
    for k in REQUIREMENTS_SCHEMA["required"]:
        if k not in req:
            raise SpecError(f"requirement {k!r} is missing")
    out = {k: v["default"] for k, v in props.items() if "default" in v}
    out.update(req)
    for k, v in out.items():
        t = props[k].get("type")
        if t == "number" and (isinstance(v, bool) or not isinstance(v, (int, float))):
            raise SpecError(f"{k} must be a number")
        if t == "number" and "exclusiveMinimum" in props[k] and not v > 0:
            raise SpecError(f"{k} must be positive")
        if "enum" in props[k] and v not in props[k]["enum"]:
            raise SpecError(f"{k} must be one of {props[k]['enum']}")
    return out


def spec_from_requirements(requirements: dict) -> dict:
    """Return ``{"spec": ..., "assumptions": ..., "notes": [...]}``."""
    r = _check(requirements)
    outer = r["rotor_type"] == "outer"
    R = 0.5e-3 * r["max_outer_diameter_mm"]
    L_max = 1e-3 * r.get("max_stack_length_mm", 0.5 * r["max_outer_diameter_mm"])
    slots = int(r.get("slots", 12))
    poles = int(r.get("poles", 14 if outer else 10))
    T, n, V = r["torque_Nm"], r["speed_rpm"], r["v_dc"]
    P = T * n * 2 * pi / 60
    notes: list[str] = []
    # rated peak phase current of a sine drive: P / eta = 3/2 V_ph I, V_ph ~ 0.8 V_dc / sqrt(3)
    i_rated = P / 0.8 / (1.5 * 0.8 * V / 3 ** 0.5)
    i_max = float(r.get("i_max_A", max(3.0 * i_rated, 2.0)))
    if "i_max_A" not in r:
        notes.append(f"i_max_A was not given; assumed {i_max:.1f} A peak (three times the "
                     f"estimated rated current of {i_rated:.1f} A). Set it to your controller's limit.")
    h = float(r.get("h_conv_W_per_m2K", 30.0 if outer else 15.0))
    airgap = min(max(0.5e-3, 0.012 * R), 1.0e-3)
    skill = {"beginner": (0.45, 2), "experienced": (0.55, 4)}[r["skill"]]

    base = D.example_design("outrunner" if outer else "inrunner")
    base["geometry"].update(slots=slots, poles=poles, airgap=airgap,
                            rotor_type=r["rotor_type"])
    base["magnet"], base["steel"] = r["magnet"], r["steel"]
    base["drive"] = {"v_dc": V, "i_max": i_max, "control": r["control"]}
    base["thermal"] = {"ambient": r["ambient_C"], "h_conv": h,
                       "T_winding_max": r["T_winding_max_C"]}
    base["operating"] = {"speed_rpm": n, "torque_Nm": T}
    base["winding"].update(turns_per_coil=10, wire_diameter=0.3e-3, strands=1, parallel_paths=1)

    hm_lo, hm_hi = max(1.5e-3, 0.05 * R), max(2.5e-3, 0.14 * R)
    variables = [
        {"path": "geometry.magnet_thickness", "type": "real", "lo": hm_lo, "hi": hm_hi, "unit": "m"},
        {"path": "geometry.magnet_arc_ratio", "type": "real", "lo": 0.70, "hi": 0.95},
        {"path": "geometry.stack_length", "type": "real", "lo": max(0.15 * L_max, 3e-3),
         "hi": L_max, "unit": "m"},
    ]
    opening = "max(0.0018, 0.2 * 2*pi*geometry.stator_gap_radius / geometry.slots)"
    if outer:
        variables += [
            {"path": "geometry.rotor_yoke", "type": "real", "lo": max(1.5e-3, 0.05 * R),
             "hi": max(2.5e-3, 0.16 * R), "unit": "m"},
            {"name": "slot_depth_ratio", "type": "real", "lo": 0.20, "hi": 0.50,
             "doc": "slot depth / stator radius"},
            {"name": "stator_yoke_ratio", "type": "real", "lo": 0.08, "hi": 0.25,
             "doc": "stator yoke thickness / stator radius"},
            {"name": "tooth_ratio", "type": "real", "lo": 0.35, "hi": 0.85,
             "doc": "tooth width / slot pitch at the slot bottom"},
        ]
        assign = {
            "geometry.stator_gap_radius":
                f"{R!r} - geometry.rotor_yoke - geometry.magnet_thickness - geometry.airgap",
            "geometry.tooth_tip_height": "max(0.0008, 0.035 * geometry.stator_gap_radius)",
            "geometry.slot_depth": "slot_depth_ratio * geometry.stator_gap_radius",
            "geometry.stator_yoke": "stator_yoke_ratio * geometry.stator_gap_radius",
            "geometry.tooth_width": "tooth_ratio * 2*pi*(geometry.stator_gap_radius - "
                                    "geometry.tooth_tip_height - geometry.slot_depth) / geometry.slots",
            "geometry.slot_opening": opening,
        }
    else:
        variables += [
            {"name": "split_ratio", "type": "real", "lo": 0.45, "hi": 0.68,
             "doc": "stator bore diameter / outer diameter"},
            {"name": "stator_yoke_ratio", "type": "real", "lo": 0.07, "hi": 0.20,
             "doc": "stator yoke thickness / outer radius"},
            {"name": "tooth_ratio", "type": "real", "lo": 0.30, "hi": 0.65,
             "doc": "tooth width / slot pitch at the air gap"},
        ]
        assign = {
            "geometry.stator_gap_radius": f"split_ratio * {R!r}",
            "geometry.tooth_tip_height": "max(0.0008, 0.04 * geometry.stator_gap_radius)",
            "geometry.stator_yoke": f"stator_yoke_ratio * {R!r}",
            "geometry.slot_depth": f"{R!r} - geometry.stator_gap_radius - "
                                   "geometry.tooth_tip_height - geometry.stator_yoke",
            "geometry.tooth_width":
                "tooth_ratio * 2*pi*geometry.stator_gap_radius / geometry.slots",
            "geometry.rotor_yoke": "max(0.003, 0.35 * (geometry.stator_gap_radius - "
                                   "geometry.airgap - geometry.magnet_thickness))",
            "geometry.slot_opening": opening,
        }

    objectives = []
    for o in r["objectives"]:
        if isinstance(o, str):
            if o not in OBJECTIVE_ALIASES:
                raise SpecError(f"unknown objective {o!r}; known: {sorted(OBJECTIVE_ALIASES)}")
            metric, sense = OBJECTIVE_ALIASES[o]
            objectives.append({"metric": metric, "sense": sense})
        else:
            objectives.append(dict(o))
    if not 1 <= len(objectives) <= 3:
        raise SpecError("give one to three objectives")

    constraints = [{"name": "voltage headroom", "metric": "speed_margin", "op": ">=", "limit": 1.1}]
    metrics = {}
    if "peak_torque_Nm" in r:
        constraints.append({"name": "peak torque", "metric": "peak_torque_Nm", "op": ">=",
                            "limit": r["peak_torque_Nm"]})
    if "target_kv_rpm_per_V" in r:
        kv = r["target_kv_rpm_per_V"]
        constraints += [{"name": "Kv not too low", "metric": "kv_rpm_per_V", "op": ">=", "limit": 0.93 * kv},
                        {"name": "Kv not too high", "metric": "kv_rpm_per_V", "op": "<=", "limit": 1.07 * kv}]
    if "max_mass_kg" in r:
        constraints.append({"name": "mass", "metric": "mass_active_total_kg", "op": "<=",
                            "limit": r["max_mass_kg"]})
    if "max_material_cost" in r:
        constraints.append({"name": "material cost", "metric": "material_cost", "op": "<=",
                            "limit": r["max_material_cost"]})
    if any(o["metric"] in ("cogging_torque_peak_Nm", "torque_ripple_pct") for o in objectives):
        # the analytic cogging / ripple figures assume unsaturated tooth tips
        constraints.append({"name": "tooth tips unsaturated (cogging model valid)",
                            "metric": "tooth_tip_flux_ratio", "op": "<=", "limit": 1.0})
        notes.append("Cogging torque and torque ripple come from an ideal-iron model that is only "
                     "reliable while the tooth tips are unsaturated, so the study keeps "
                     "tooth_tip_flux_ratio <= 1. Confirm the chosen design with fem_check.")
    if outer:
        bore = float(r.get("min_bore_diameter_mm", 0.2 * r["max_outer_diameter_mm"]))
        metrics["stator_bore_mm"] = ("2e3*(geometry.stator_gap_radius - geometry.tooth_tip_height"
                                     " - geometry.slot_depth - geometry.stator_yoke)")
        constraints.append({"name": "stator bore", "metric": "stator_bore_mm", "op": ">=",
                            "limit": bore})

    spec = {
        "name": r.get("name", f"{'outrunner' if outer else 'inrunner'}_{slots}N{poles}P"),
        "description": (f"{T:g} N m continuous at {n:g} rpm from {V:g} V inside "
                        f"{r['max_outer_diameter_mm']:g} mm diameter, {slots} slots / {poles} poles, "
                        f"{r['rotor_type']} rotor, hand wound ({r['skill']})."),
        "base_design": base,
        "variables": variables + [
            {"name": "no_load_speed_ratio", "type": "real", "lo": 1.1, "hi": 2.2,
             "doc": "no-load speed / rated speed; sets the turns per coil (fewer turns = faster)"}],
        "assign": assign,
        "auto_winding": {"max_fill": skill[0], "max_strands": skill[1],
                         "target_no_load_rpm": f"no_load_speed_ratio * {float(n)!r}"},
        "metrics": metrics,
        "objectives": objectives,
        "constraints": constraints,
        "presets": ["hand_winding", "thermal", "electrical", "demagnetization", "saturation"],
        "limits": {"max_fill": skill[0], "max_strands": skill[1]},
    }

    # turns needed at the centre of the ranges (no-load speed is inversely proportional to turns)
    probe = copy.deepcopy(spec)
    probe.pop("auto_winding")
    pp = MotorProblem(probe)
    try:
        machine, drive, thermal = D.load_design(pp.build_design(pp.space.decode([0.5] * pp.dim)))
    except ValueError as exc:
        raise SpecError(f"the envelope does not give a valid geometry: {exc}") from None
    from ..pmsm.performance import Performance
    n0 = Performance(machine, drive, thermal).no_load_speed()
    n_turns = 10 * n0 / (1.5 * n)
    spec["base_design"]["winding"]["turns_per_coil"] = max(int(round(n_turns)), 1)
    if n_turns < 2.5:
        notes.append("Very few turns per coil are needed (low voltage for this size and speed): "
                     "the turn count is coarse. Consider a higher voltage, fewer poles or a "
                     "delta connection.")
    if n_turns > 150:
        notes.append("Hundreds of thin turns per coil are needed (high voltage for this size "
                     "and speed); winding by hand will be slow.")
    g = machine.geom
    shear = T / (2 * pi * g.R_s ** 2 * L_max)
    limit = 12e3 if h < 25 else 25e3
    if shear > limit:
        notes.append(f"Demanding size: the air-gap shear stress at full stack length is about "
                     f"{shear / 1e3:.0f} kPa, above the roughly {limit / 1e3:.0f} kPa that this "
                     "cooling usually sustains continuously. Expect no feasible design unless the "
                     "diameter, length or cooling increases.")
    return {
        "spec": spec, "notes": notes,
        "assumptions": {"i_max_A": i_max, "h_conv_W_per_m2K": h, "airgap_mm": 1e3 * airgap,
                        "max_stack_length_mm": 1e3 * L_max, "slots": slots, "poles": poles,
                        "max_fill": skill[0], "max_strands": skill[1],
                        "turns_for_required_speed": round(n_turns, 1),
                        "rated_power_W": P, "estimated_rated_current_A": i_rated,
                        "shear_stress_kPa": shear / 1e3},
    }
