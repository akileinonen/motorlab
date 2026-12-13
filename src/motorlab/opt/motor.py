"""Motor design problems defined by a JSON study specification.

A specification names a base design, the design variables, optional geometry
relations, and the objectives and constraints as metric names.  It is plain
data, so an agent can write, store and modify it without writing Python::

    {
      "name": "outrunner_efficiency",
      "base_design": "outrunner",                      # example name, design dict or file path
      "variables": [
        {"path": "geometry.magnet_thickness", "type": "real", "lo": 0.0015, "hi": 0.004},
        {"name": "tooth_ratio", "type": "real", "lo": 0.3, "hi": 0.65},   # free parameter
        {"path": "winding.turns_per_coil", "type": "integer", "lo": 8, "hi": 40},
        {"path": "winding.wire_diameter", "type": "wire", "lo": 0.3e-3, "hi": 1.0e-3},
        {"path": "magnet", "type": "choice", "values": ["N35SH", "N42SH"]}
      ],
      "assign": {            # evaluated in order after the variables are written
        "geometry.tooth_width": "tooth_ratio * 2*pi*geometry.stator_gap_radius/geometry.slots"
      },
      "auto_winding": {"max_fill": 0.55, "max_strands": 3},   # optional: fit the wire to the slot;
                    # with "target_kv" or "target_no_load_rpm" (number or expression) also the turns
      "duty_cycle": [{"speed_rpm": 600, "torque_Nm": 0.6, "weight": 0.7}, ...],   # optional
      "metrics": {"copper_share": "op_loss_copper_dc_W / op_loss_total_W"},       # optional
      "objectives": [{"metric": "op_efficiency", "sense": "max"}],
      "constraints": [{"metric": "outer_diameter_mm", "op": "<=", "limit": 63}],
      "presets": ["hand_winding", "thermal", "electrical", "demagnetization", "saturation"],
      "limits": {"max_fill": 0.5},                    # overrides of the preset limits
      "prices": {"magnet_per_kg": 90}
    }

Metric names are the keys returned by :func:`motorlab.evaluate` plus the
derived metrics documented in :data:`DERIVED_METRICS`.
"""
from __future__ import annotations

import copy
import json
from math import pi, sqrt
from pathlib import Path

from .. import design as D
from ..core.materials import wire_sizes
from .expr import Expression, ExpressionError
from .problem import Constraint, EvaluationError, Objective, Problem
from .space import Choice, Integer, Real, Space

DEFAULT_LIMITS = {
    # hand winding
    "max_fill": 0.55,                  # insulated wire area / lined slot area
    "min_opening_clearance_mm": 0.2,   # slot opening minus insulated wire diameter
    "max_strands": 4,                  # wires in hand
    "min_wire_mm": 0.2,                # thinner wire breaks easily when pulled tight
    "max_wire_mm": 1.25,               # thicker wire is too stiff to lay by hand on small teeth
    "min_bend_ratio": 4.0,             # tooth width / insulated wire diameter
    # magnetic loading (the analytic model is optimistic above ~1.8 T)
    "B_tooth_max": 1.8,
    "B_stator_yoke_max": 1.7,
    "B_rotor_yoke_max": 1.8,
    # magnets and temperature
    "demag_margin_T": 0.1,             # distance of the worst-case magnet flux density from the knee
    "winding_temperature_margin_C": 0.0,
    # drive
    "max_voltage_utilisation": 1.0,
    "max_current_utilisation": 1.0,
}

# Rough hobby-quantity prices in one currency unit per kg.  They only matter
# for the ``material_cost`` metric; override them in the spec under "prices".
DEFAULT_PRICES = {"magnet_per_kg": 90.0, "copper_per_kg": 14.0, "steel_per_kg": 4.0,
                  "rotor_steel_per_kg": 2.0}

DERIVED_METRICS = {
    "turns_per_coil": "turns of each coil",
    "strands": "wires in hand per turn",
    "wire_opening_clearance_mm": "slot opening minus insulated wire diameter",
    "wire_bend_ratio": "tooth width / insulated wire diameter (bending the wire round the tooth)",
    "total_turns_wound": "turns to wind by hand over the whole stator",
    "wire_length_m": "length of wire needed, all strands",
    "voltage_utilisation": "operating-point phase voltage / drive voltage limit (needs 'operating')",
    "current_utilisation": "operating-point current / drive current limit (needs 'operating')",
    "speed_margin": "no-load speed / operating speed",
    "active_volume_L": "pi R_outer^2 L of the active parts",
    "torque_density_Nm_per_L": "continuous torque / active volume",
    "material_cost": "magnets + copper + laminations + rotor steel at the spec prices",
    "winding_temperature_limit_C": "allowed winding temperature of the design",
    "cycle_efficiency": "energy efficiency over the duty cycle (needs 'duty_cycle')",
    "cycle_loss_W": "time-averaged loss over the duty cycle",
    "cycle_T_winding_C": "steady winding temperature under the cycle-average losses",
    "cycle_T_magnet_C": "steady magnet temperature under the cycle-average losses",
    "cycle_voltage_utilisation": "largest voltage utilisation over the cycle points",
    "cycle_current_utilisation": "largest current utilisation over the cycle points",
    "cycle_rms_torque_Nm": "time-weighted rms torque of the cycle",
}

PRESETS = ("hand_winding", "thermal", "electrical", "demagnetization", "saturation")

SPEC_KEYS = {"name", "description", "base_design", "variables", "assign", "auto_winding",
             "duty_cycle", "metrics", "objectives", "constraints", "presets", "limits", "prices"}


class SpecError(ValueError):
    """The study specification is not valid."""


# ---------------------------------------------------------------------------
# specification handling
# ---------------------------------------------------------------------------
def _base_design(spec_value) -> dict:
    if isinstance(spec_value, dict):
        return copy.deepcopy(spec_value)
    if isinstance(spec_value, str) and spec_value in ("outrunner", "inrunner"):
        return D.example_design(spec_value)
    if isinstance(spec_value, (str, Path)):
        try:
            with open(spec_value) as fh:
                return json.load(fh)
        except OSError as exc:
            raise SpecError(f"cannot read base design {spec_value!r}: {exc}") from None
    raise SpecError("base_design must be 'outrunner', 'inrunner', a design dict or a file path")


def _variable(item: dict, taken: set):
    item = dict(item)
    path = item.pop("path", None)
    paths = [path] if isinstance(path, str) else list(path or [])
    name = item.pop("name", None) or (paths[0].split(".")[-1] if paths else None)
    if not name:
        raise SpecError("a variable needs a 'name' or a 'path'")
    if not name.isidentifier():
        raise SpecError(f"variable name {name!r} must be an identifier")
    if name in taken:
        raise SpecError(f"duplicate variable name {name!r}")
    taken.add(name)
    kind = item.pop("type", "real")
    unit, doc = item.pop("unit", ""), item.pop("doc", "")
    try:
        if kind == "real":
            var = Real(name, float(item.pop("lo")), float(item.pop("hi")),
                       bool(item.pop("log", False)), unit, doc)
        elif kind == "integer":
            var = Integer(name, int(item.pop("lo")), int(item.pop("hi")),
                          int(item.pop("step", 1)), unit, doc)
        elif kind == "choice":
            var = Choice(name, tuple(item.pop("values")), unit, doc)
        elif kind == "wire":
            lo, hi = float(item.pop("lo")), float(item.pop("hi"))
            sizes = [round(d * 1e-3, 9) for d in wire_sizes(item.pop("system", "metric"))
                     if lo - 1e-12 <= d * 1e-3 <= hi + 1e-12]
            if not sizes:
                raise SpecError(f"{name}: no catalogue wire between {lo} and {hi} m")
            var = Choice(name, tuple(sorted(set(sizes))), unit or "m",
                         doc or "bare copper diameter from the wire catalogue")
        else:
            raise SpecError(f"{name}: unknown variable type {kind!r} "
                            "(real, integer, choice, wire)")
    except KeyError as exc:
        raise SpecError(f"variable {name!r} is missing {exc}") from None
    except ValueError as exc:
        raise SpecError(str(exc)) from None
    if item:
        raise SpecError(f"variable {name!r} has unknown fields {sorted(item)}")
    return var, paths


def example_spec(kind: str = "outrunner_efficiency") -> dict:
    """Ready-made study specifications to start from."""
    outrunner_vars = [
        {"path": "geometry.magnet_thickness", "type": "real", "lo": 0.0015, "hi": 0.004, "unit": "m"},
        {"path": "geometry.rotor_yoke", "type": "real", "lo": 0.002, "hi": 0.005, "unit": "m"},
        {"path": "geometry.magnet_arc_ratio", "type": "real", "lo": 0.7, "hi": 0.95},
        {"name": "tooth_ratio", "type": "real", "lo": 0.35, "hi": 0.85,
         "doc": "tooth width / slot pitch at the slot bottom (the narrow end in an outrunner)"},
        {"path": "geometry.slot_depth", "type": "real", "lo": 0.006, "hi": 0.014, "unit": "m"},
        {"path": "geometry.stator_yoke", "type": "real", "lo": 0.0025, "hi": 0.007, "unit": "m"},
        {"path": "winding.turns_per_coil", "type": "integer", "lo": 8, "hi": 45},
        {"path": "winding.wire_diameter", "type": "wire", "lo": 0.3e-3, "hi": 1.0e-3},
        {"path": "winding.strands", "type": "integer", "lo": 1, "hi": 3},
    ]
    outrunner_assign = {
        # the rotor outer diameter is fixed at 62.4 mm: the stator shrinks when magnets
        # or rotor yoke grow
        "geometry.stator_gap_radius":
            "0.0312 - geometry.rotor_yoke - geometry.magnet_thickness - geometry.airgap",
        "geometry.tooth_width": "tooth_ratio * 2*pi*(geometry.stator_gap_radius"
                                " - geometry.tooth_tip_height - geometry.slot_depth) / geometry.slots",
    }
    bore = {"stator_bore_mm": "2e3*(geometry.stator_gap_radius - geometry.tooth_tip_height"
                              " - geometry.slot_depth - geometry.stator_yoke)"}
    presets = list(PRESETS)
    if kind == "outrunner_efficiency":
        return {
            "name": kind,
            "description": "12N14P outrunner, 62.4 mm rotor OD, 24 V: best efficiency at "
                           "600 rpm / 0.6 N m that can be wound by hand.",
            "base_design": "outrunner", "variables": outrunner_vars, "assign": outrunner_assign,
            "metrics": bore,
            "objectives": [{"metric": "op_efficiency", "sense": "max"}],
            "constraints": [{"metric": "stator_bore_mm", "op": ">=", "limit": 16.0},
                            {"metric": "speed_margin", "op": ">=", "limit": 1.2}],
            "presets": presets,
        }
    if kind == "outrunner_pareto":
        return {
            "name": kind,
            "description": "Same outrunner: trade-off between efficiency at the operating "
                           "point and active mass.",
            "base_design": "outrunner", "variables": outrunner_vars, "assign": outrunner_assign,
            "metrics": bore,
            "objectives": [{"metric": "op_efficiency", "sense": "max"},
                           {"metric": "mass_active_total_kg", "sense": "min"}],
            "constraints": [{"metric": "stator_bore_mm", "op": ">=", "limit": 16.0},
                            {"metric": "speed_margin", "op": ">=", "limit": 1.2}],
            "presets": presets,
        }
    if kind == "inrunner_torque_density":
        return {
            "name": kind,
            "description": "12N10P inrunner in an 80 mm frame, 48 V: continuous torque per "
                           "kg against torque ripple, wire fitted to the slot automatically.",
            "base_design": "inrunner",
            "variables": [
                {"name": "split", "type": "real", "lo": 0.45, "hi": 0.68,
                 "doc": "stator bore diameter / stator outer diameter"},
                {"path": "geometry.magnet_thickness", "type": "real", "lo": 0.002, "hi": 0.005},
                {"path": "geometry.magnet_arc_ratio", "type": "real", "lo": 0.7, "hi": 0.95},
                {"name": "tooth_ratio", "type": "real", "lo": 0.35, "hi": 0.65},
                {"path": "geometry.stator_yoke", "type": "real", "lo": 0.003, "hi": 0.009},
                {"path": "geometry.slot_opening", "type": "real", "lo": 0.0018, "hi": 0.0035},
                {"path": "winding.turns_per_coil", "type": "integer", "lo": 6, "hi": 40},
            ],
            "assign": {
                "geometry.stator_gap_radius": "split * 0.040",
                "geometry.tooth_width":
                    "tooth_ratio * 2*pi*geometry.stator_gap_radius / geometry.slots",
                "geometry.slot_depth": "0.040 - geometry.stator_gap_radius "
                                       "- geometry.tooth_tip_height - geometry.stator_yoke",
                "geometry.rotor_yoke": "max(0.004, 0.3*(geometry.stator_gap_radius "
                                       "- geometry.airgap - geometry.magnet_thickness))",
            },
            "auto_winding": {"max_fill": 0.55, "max_strands": 3},
            "objectives": [{"metric": "torque_density_Nm_per_kg", "sense": "max"},
                           {"metric": "torque_ripple_pct", "sense": "min"}],
            "constraints": [{"metric": "speed_margin", "op": ">=", "limit": 1.3}],
            "presets": presets,
        }
    raise SpecError("kind must be one of " + ", ".join(EXAMPLE_SPECS))


EXAMPLE_SPECS = ("outrunner_efficiency", "outrunner_pareto", "inrunner_torque_density")


# ---------------------------------------------------------------------------
# the problem
# ---------------------------------------------------------------------------
class MotorProblem(Problem):
    """Optimization problem built from a study specification (see module docstring)."""

    def __init__(self, spec: dict, workers: int = 1):
        if not isinstance(spec, dict):
            raise SpecError("the specification must be a JSON object")
        unknown = set(spec) - SPEC_KEYS
        if unknown:
            raise SpecError(f"unknown specification fields {sorted(unknown)}; "
                            f"allowed: {sorted(SPEC_KEYS)}")
        self.spec = copy.deepcopy(spec)
        self.base = _base_design(spec.get("base_design", "outrunner"))
        if not spec.get("variables"):
            raise SpecError("the specification needs at least one variable")
        taken: set = set()
        variables, self._paths = [], {}
        for item in spec["variables"]:
            var, paths = _variable(item, taken)
            variables.append(var)
            self._paths[var.name] = paths
        try:
            self._assign = [(p, Expression(e)) for p, e in (spec.get("assign") or {}).items()]
            self._metric_expr = [(k, Expression(e)) for k, e in (spec.get("metrics") or {}).items()]
        except ExpressionError as exc:
            raise SpecError(str(exc)) from None
        self.auto_winding = spec.get("auto_winding") or None
        if self.auto_winding is not None:
            bad = set(self.auto_winding) - {"max_fill", "max_strands", "wire_system", "target_kv",
                                            "target_no_load_rpm"}
            if bad:
                raise SpecError(f"unknown auto_winding fields {sorted(bad)}")
            try:
                for k in ("target_kv", "target_no_load_rpm"):
                    if self.auto_winding.get(k) is not None:
                        Expression(self.auto_winding[k])
            except ExpressionError as exc:
                raise SpecError(str(exc)) from None
        self.duty_cycle = [dict(pt) for pt in (spec.get("duty_cycle") or [])]
        for pt in self.duty_cycle:
            if "speed_rpm" not in pt or "torque_Nm" not in pt:
                raise SpecError("each duty_cycle point needs speed_rpm and torque_Nm")
        unknown = set(spec.get("limits") or {}) - set(DEFAULT_LIMITS)
        if unknown:
            raise SpecError(f"unknown limits {sorted(unknown)}; known: {sorted(DEFAULT_LIMITS)}")
        self.limits = {**DEFAULT_LIMITS, **(spec.get("limits") or {})}
        self.prices = {**DEFAULT_PRICES, **(spec.get("prices") or {})}
        presets = list(spec.get("presets", PRESETS))
        bad = [p for p in presets if p not in PRESETS]
        if bad:
            raise SpecError(f"unknown presets {bad}; known: {list(PRESETS)}")
        self.presets = presets

        objectives = []
        for o in spec.get("objectives") or []:
            try:
                objectives.append(Objective(o.get("name") or o["metric"], o.get("sense", "min"),
                                            o["metric"], o.get("unit", "")))
            except (KeyError, ValueError) as exc:
                raise SpecError(f"bad objective {o}: {exc}") from None
        if not objectives:
            raise SpecError("the specification needs at least one objective")
        constraints = self._preset_constraints()
        for c in spec.get("constraints") or []:
            try:
                constraints.append(Constraint(c.get("name") or f"{c['metric']} {c['op']} {c['limit']:g}",
                                              c["op"], float(c["limit"]), c["metric"],
                                              c.get("scale"), c.get("unit", "")))
            except (KeyError, ValueError, TypeError) as exc:
                raise SpecError(f"bad constraint {c}: {exc}") from None
        super().__init__(Space(variables), objectives, constraints,
                         name=spec.get("name", "motor_study"), workers=workers)

    # -- constraints from presets -------------------------------------------------
    def _preset_constraints(self) -> list[Constraint]:
        L, out = self.limits, []
        has_op = bool(self.base.get("operating")) and not self.duty_cycle
        pre = "cycle_" if self.duty_cycle else ""
        loaded = has_op or bool(self.duty_cycle)

        def add(name, op, limit, key, scale=None):
            out.append(Constraint(name, op, float(limit), key, scale))
        if "hand_winding" in self.presets:
            add("slot fill", "<=", L["max_fill"], "insulated_fill")
            add("wire passes slot opening", ">=", L["min_opening_clearance_mm"],
                "wire_opening_clearance_mm", 1.0)
            add("strands in hand", "<=", L["max_strands"], "strands")
            add("wire not too thin", ">=", L["min_wire_mm"], "wire_diameter_mm")
            add("wire not too stiff", "<=", L["max_wire_mm"], "wire_diameter_mm")
            add("wire bends round the tooth", ">=", L["min_bend_ratio"], "wire_bend_ratio")
        if "saturation" in self.presets:
            add("tooth flux density", "<=", L["B_tooth_max"], "B_tooth_T")
            add("stator yoke flux density", "<=", L["B_stator_yoke_max"], "B_stator_yoke_T")
            add("rotor yoke flux density", "<=", L["B_rotor_yoke_max"], "B_rotor_yoke_T")
        if "demagnetization" in self.presets:
            add("demagnetization margin", ">=", L["demag_margin_T"], "demag_margin_T", 0.5)
        if "thermal" in self.presets and loaded:
            add("winding temperature", "<=", -L["winding_temperature_margin_C"],
                "winding_temperature_excess_C" if not pre else "cycle_winding_temperature_excess_C",
                100.0)
        if "electrical" in self.presets and loaded:
            add("voltage limit", "<=", L["max_voltage_utilisation"], pre + "voltage_utilisation")
            add("current limit", "<=", L["max_current_utilisation"], pre + "current_utilisation")
        return out

    # -- design construction --------------------------------------------------------
    def build_design(self, values: dict) -> dict:
        """Full design file for the given variable values."""
        d = copy.deepcopy(self.base)
        for name, paths in self._paths.items():
            for p in paths:
                D.set_path(d, p, values[name])

        def resolve(name):
            if name in values:
                return values[name]
            try:
                return D.get_path(d, name)
            except (KeyError, TypeError):
                raise KeyError(f"unknown name {name!r}") from None
        for path, expr in self._assign:
            try:
                D.set_path(d, path, expr(resolve))
            except (ExpressionError, ZeroDivisionError, ValueError, OverflowError) as exc:
                raise EvaluationError(f"assign {path}: {exc}") from None
        if self.auto_winding is not None:
            from ..pmsm.spec import design_winding
            a = self.auto_winding
            try:
                kv, n0 = (None if a.get(k) is None else float(Expression(a[k])(resolve))
                          for k in ("target_kv", "target_no_load_rpm"))
            except (ExpressionError, ZeroDivisionError, ValueError) as exc:
                raise EvaluationError(f"auto_winding: {exc}") from None
            try:
                d = design_winding(
                    d, target_kv=kv, target_no_load_rpm=n0,
                    turns_per_coil=None if (kv or n0) else d["winding"]["turns_per_coil"],
                    max_fill=a.get("max_fill", self.limits["max_fill"]),
                    max_strands=int(a.get("max_strands", self.limits["max_strands"])),
                    system=a.get("wire_system", "metric"))
            except (ValueError, KeyError) as exc:
                raise EvaluationError(f"auto_winding: {exc}") from None
        return d

    def base_values(self) -> dict | None:
        """Variable values of the base design, when every variable has a path and is in range."""
        vals = {}
        try:
            for v in self.space.variables:
                paths = self._paths[v.name]
                if not paths:
                    return None
                vals[v.name] = D.get_path(self.base, paths[0])
            self.space.encode(vals)
        except (KeyError, ValueError, TypeError):
            return None
        return vals

    # -- model ------------------------------------------------------------------------
    def compute(self, values: dict) -> dict:
        d = self.build_design(values)
        m = D.evaluate(d)                       # DesignError is a ValueError: failed design
        m.update(self._derived(d, m))
        if self.duty_cycle:
            m.update(self._cycle(d))
            m["cycle_winding_temperature_excess_C"] = (m["cycle_T_winding_C"]
                                                       - m["winding_temperature_limit_C"])

        def resolve(name):
            if name in m:
                return m[name]
            if name in values:
                return values[name]
            try:
                return D.get_path(d, name)
            except (KeyError, TypeError):
                raise KeyError(f"unknown name {name!r}") from None
        for key, expr in self._metric_expr:
            try:
                m[key] = float(expr(resolve))
            except (ExpressionError, ZeroDivisionError, ValueError, OverflowError) as exc:
                raise EvaluationError(f"metric {key}: {exc}") from None
        return m

    def _derived(self, d: dict, m: dict) -> dict:
        from ..pmsm.performance import Drive, Thermal
        g, w = d["geometry"], d["winding"]
        drive = Drive.from_dict(d.get("drive", {}))
        thermal = Thermal.from_dict(d.get("thermal", {}))
        d_ins = m["wire_insulated_diameter_mm"]
        strands = int(w.get("strands", 1))
        layers = int(w.get("layers", 2))
        turns = int(w["turns_per_coil"])
        total_turns = turns * g["slots"] * layers // 2
        vol = pi * (0.5e-3 * m["outer_diameter_mm"]) ** 2 * g["stack_length"] * 1e3
        P = self.prices
        out = {
            "turns_per_coil": turns, "strands": strands,
            "wire_opening_clearance_mm": 1e3 * g["slot_opening"] - d_ins,
            "wire_bend_ratio": 1e3 * g["tooth_width"] / d_ins,
            "total_turns_wound": total_turns,
            "wire_length_m": total_turns * strands * 1e-3 * m["mean_turn_length_mm"],
            "speed_margin": m["no_load_speed_rpm"] / max(m["operating_speed_rpm"], 1e-9),
            "active_volume_L": vol,
            "torque_density_Nm_per_L": m["continuous_torque_Nm"] / vol,
            "material_cost": (m["mass_magnets_kg"] * P["magnet_per_kg"]
                              + m["mass_copper_kg"] * P["copper_per_kg"]
                              + (m["mass_teeth_kg"] + m["mass_stator_yoke_kg"]) * P["steel_per_kg"]
                              + m["mass_rotor_yoke_kg"] * P["rotor_steel_per_kg"]),
            "winding_temperature_limit_C": thermal.T_winding_max,
        }
        if "op_voltage_peak_phase_V" in m:
            out["voltage_utilisation"] = m["op_voltage_peak_phase_V"] / drive.v_max
            out["current_utilisation"] = m["op_current_Apeak"] / drive.i_max
            out["winding_temperature_excess_C"] = m["op_T_winding_C"] - thermal.T_winding_max
        return out

    def _cycle(self, d: dict) -> dict:
        """Duty-cycle figures with the temperatures set by the cycle-average losses.

        The cycle is assumed to repeat much faster than the thermal time
        constant (minutes), so the winding and magnets sit at the steady
        temperatures of the time-averaged copper and iron losses.  Each point
        is solved at those temperatures and the temperatures are iterated to
        a fixed point (damped, tolerance 0.05 K).

            eta_cycle = sum_i w_i P_out,i / sum_i w_i P_in,i     (motoring points)
        """
        from ..pmsm.performance import Performance
        machine, drive, thermal = D.load_design(d)
        perf = Performance(machine, drive, thermal)
        pts = self.duty_cycle
        wsum = sum(float(p.get("weight", 1.0)) for p in pts)
        if wsum <= 0:
            raise EvaluationError("duty_cycle weights must sum to a positive value")
        ws = [float(p.get("weight", 1.0)) / wsum for p in pts]
        T_w = T_m = thermal.ambient
        res = []
        for _ in range(60):
            res = [perf.solve(float(p["speed_rpm"]), torque=float(p["torque_Nm"]),
                              T_w=T_w, T_m=T_m, thermal=False) for p in pts]
            p_cu = sum(w * (r["losses_W"]["copper_dc"] + r["losses_W"]["copper_ac"])
                       for w, r in zip(ws, res))
            p_fe = sum(w * r["losses_W"]["iron"] for w, r in zip(ws, res))
            t = perf.thermal.solve(p_cu, p_fe)
            Tw_new, Tm_new = min(t["T_winding"], 600.0), min(t["T_magnet"], 400.0)
            done = abs(Tw_new - T_w) < 0.05 and abs(Tm_new - T_m) < 0.05
            T_w, T_m = 0.5 * (T_w + Tw_new), 0.5 * (T_m + Tm_new)
            if done:
                break
        p_out = sum(w * r["power_out_W"] for w, r in zip(ws, res))
        p_in = sum(w * r["power_in_W"] for w, r in zip(ws, res))
        return {
            "cycle_efficiency": p_out / p_in if p_in > 0 else 0.0,
            "cycle_loss_W": sum(w * r["losses_W"]["total"] for w, r in zip(ws, res)),
            "cycle_power_out_W": p_out,
            "cycle_T_winding_C": T_w, "cycle_T_magnet_C": T_m,
            "cycle_voltage_utilisation": max(r["v_peak_phase_V"] / drive.v_max for r in res),
            "cycle_current_utilisation": max(r["i_peak_A"] / drive.i_max for r in res),
            "cycle_rms_torque_Nm": sqrt(sum(w * float(p["torque_Nm"]) ** 2
                                            for w, p in zip(ws, pts))),
            "cycle_points_feasible": sum(w for w, r in zip(ws, res) if r["feasible"]),
        }

    # -- description -------------------------------------------------------------------
    def to_dict(self) -> dict:
        d = super().to_dict()
        for v in d["variables"]:
            v["paths"] = self._paths[v["name"]]
        d["assign"] = {p: e.source for p, e in self._assign}
        d["auto_winding"] = self.auto_winding
        d["presets"] = self.presets
        return d
