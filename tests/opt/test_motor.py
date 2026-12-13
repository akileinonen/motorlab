"""Motor study layer: expressions, specifications, derived metrics, requirements."""
import copy
import math

import numpy as np
import pytest

import motorlab
from motorlab import design as D
from motorlab.opt.expr import Expression, ExpressionError
from motorlab.opt.motor import (DEFAULT_PRICES, EXAMPLE_SPECS, MotorProblem, SpecError,
                                example_spec)
from motorlab.opt.requirements import REQUIREMENTS_SCHEMA, spec_from_requirements

REQ_OUT = {"torque_Nm": 0.6, "speed_rpm": 600, "v_dc": 24, "max_outer_diameter_mm": 63,
           "max_stack_length_mm": 25}
REQ_IN = {"torque_Nm": 1.0, "speed_rpm": 1500, "v_dc": 48, "max_outer_diameter_mm": 80,
          "max_stack_length_mm": 45, "rotor_type": "inner"}


# ---------------------------------------------------------------------------
# expressions
# ---------------------------------------------------------------------------
def test_expression_arithmetic_names_and_functions():
    env = {"a": 3.0, "geometry.slots": 12, "x.y.z": 2}
    assert Expression("a * 2*pi / geometry.slots")(env.__getitem__) == pytest.approx(math.pi / 2)
    assert Expression("max(a, 5) if a < 4 else -1")(env.__getitem__) == 5
    assert Expression("sqrt(a**2 + 16) // 1 + x.y.z % 2")(env.__getitem__) == 5
    assert Expression("1 < a <= 3 and not a == 4")(env.__getitem__) is True
    assert Expression("a + geometry.slots").names == {"a", "geometry.slots"}


@pytest.mark.parametrize("bad", [
    "__import__('os').system('true')", "a.__class__", "open('x')", "'text'", "a[0]",
    "lambda: 1", "[1, 2]", "a if", "x.real()", "f'{a}'", "_private + 1", "(a := 2)",
])
def test_expression_rejects_anything_but_arithmetic(bad):
    with pytest.raises(ExpressionError):
        Expression(bad)


def test_expression_unknown_name_and_huge_power():
    with pytest.raises(ExpressionError):
        Expression("nope + 1")({}.__getitem__)
    with pytest.raises(ExpressionError):
        Expression("2 ** 4000")({}.__getitem__)


# ---------------------------------------------------------------------------
# specification handling
# ---------------------------------------------------------------------------
def _mini_spec(**over):
    spec = {
        "name": "mini", "base_design": "outrunner",
        "variables": [{"path": "geometry.magnet_thickness", "type": "real", "lo": 0.0018, "hi": 0.0035},
                      {"path": "winding.turns_per_coil", "type": "integer", "lo": 14, "hi": 26}],
        "objectives": [{"metric": "op_efficiency", "sense": "max"}],
    }
    spec.update(over)
    return spec


@pytest.mark.parametrize("change,match", [
    ({"bogus": 1}, "unknown specification fields"),
    ({"variables": []}, "at least one variable"),
    ({"objectives": []}, "at least one objective"),
    ({"presets": ["thermal", "magic"]}, "unknown presets"),
    ({"limits": {"max_filll": 0.4}}, "unknown limits"),
    ({"assign": {"geometry.tooth_width": "import os"}}, "cannot parse"),
    ({"variables": [{"path": "geometry.airgap", "lo": 1e-3, "hi": 5e-4}]}, "hi > lo"),
    ({"variables": [{"path": "geometry.airgap", "type": "real", "lo": 1e-4}]}, "missing"),
    ({"variables": [{"path": "a.x", "lo": 0, "hi": 1}, {"path": "b.x", "lo": 0, "hi": 1}]}, "duplicate"),
    ({"variables": [{"path": "winding.wire_diameter", "type": "wire", "lo": 5e-3, "hi": 6e-3}]}, "no catalogue wire"),
    ({"auto_winding": {"fill": 0.5}}, "unknown auto_winding"),
    ({"constraints": [{"metric": "B_tooth_T", "op": "<", "limit": 1}]}, "bad constraint"),
    ({"base_design": "/nonexistent/design.json"}, "cannot read"),
])
def test_bad_specifications_are_rejected_with_a_reason(change, match):
    with pytest.raises(SpecError, match=match):
        MotorProblem(_mini_spec(**change))


def test_wire_variable_uses_catalogue_sizes_in_range():
    p = MotorProblem(_mini_spec(variables=[
        {"path": "winding.wire_diameter", "type": "wire", "lo": 0.4e-3, "hi": 0.6e-3}]))
    vals = p.space["wire_diameter"].values
    assert vals == tuple(sorted(vals)) and vals[0] == 0.4e-3 and vals[-1] == 0.6e-3
    cat = {round(d * 1e-3, 9) for d in motorlab.core.materials.wire_sizes("metric")}
    assert set(vals) <= cat and len(vals) >= 5


def test_assignments_are_applied_in_order_and_keep_the_outer_diameter():
    p = MotorProblem(example_spec("outrunner_efficiency"))
    rng = np.random.default_rng(0)
    n_valid = 0
    for u in rng.random((60, p.dim)):
        vals = p.space.decode(p.space.snap(u))
        d = p.build_design(vals)
        g = d["geometry"]
        assert g["stator_gap_radius"] == pytest.approx(
            0.0312 - g["rotor_yoke"] - g["magnet_thickness"] - g["airgap"], abs=1e-15)
        pitch_bottom = 2 * math.pi * (g["stator_gap_radius"] - g["tooth_tip_height"]
                                      - g["slot_depth"]) / g["slots"]
        assert g["tooth_width"] == pytest.approx(vals["tooth_ratio"] * pitch_bottom)
        try:
            geom = motorlab.SPMGeometry.from_dict(g)
        except ValueError:
            continue
        n_valid += 1
        assert geom.outer_diameter == pytest.approx(0.0624, abs=1e-12)
    assert n_valid >= 55                 # the ratio parametrisation almost never breaks the geometry


def test_problem_metrics_equal_a_direct_evaluation_of_the_built_design():
    p = MotorProblem(_mini_spec())
    vals = {"magnet_thickness": 0.0027, "turns_per_coil": 19}
    ev = p.evaluate(vals)
    d = p.build_design(vals)
    assert d["geometry"]["magnet_thickness"] == 0.0027 and d["winding"]["turns_per_coil"] == 19
    ref = motorlab.evaluate(d)
    for k in ("op_efficiency", "continuous_torque_Nm", "B_tooth_T", "insulated_fill",
              "demag_margin_T", "kv_rpm_per_V", "mass_active_total_kg"):
        assert ev.metrics[k] == ref[k]
    assert ev.f[0] == -ref["op_efficiency"]
    # derived metrics, recomputed by hand
    g, m = d["geometry"], ev.metrics
    assert m["wire_opening_clearance_mm"] == pytest.approx(
        1e3 * g["slot_opening"] - ref["wire_insulated_diameter_mm"])
    assert m["wire_bend_ratio"] == pytest.approx(1e3 * g["tooth_width"] / ref["wire_insulated_diameter_mm"])
    assert m["total_turns_wound"] == 19 * 12                       # 12 tooth coils
    assert m["wire_length_m"] == pytest.approx(19 * 12 * 2 * ref["mean_turn_length_mm"] * 1e-3)
    v_max = motorlab.Drive.from_dict(d["drive"]).v_max
    assert m["voltage_utilisation"] == pytest.approx(ref["op_voltage_peak_phase_V"] / v_max)
    assert m["current_utilisation"] == pytest.approx(ref["op_current_Apeak"] / d["drive"]["i_max"])
    assert m["speed_margin"] == pytest.approx(ref["no_load_speed_rpm"] / 600.0)
    cost = (ref["mass_magnets_kg"] * DEFAULT_PRICES["magnet_per_kg"]
            + ref["mass_copper_kg"] * DEFAULT_PRICES["copper_per_kg"]
            + (ref["mass_teeth_kg"] + ref["mass_stator_yoke_kg"]) * DEFAULT_PRICES["steel_per_kg"]
            + ref["mass_rotor_yoke_kg"] * DEFAULT_PRICES["rotor_steel_per_kg"])
    assert m["material_cost"] == pytest.approx(cost)
    vol = math.pi * (0.5e-3 * ref["outer_diameter_mm"]) ** 2 * g["stack_length"] * 1e3
    assert m["torque_density_Nm_per_L"] == pytest.approx(ref["continuous_torque_Nm"] / vol)


def test_preset_constraints_flag_what_they_should():
    p = MotorProblem(_mini_spec(limits={"max_fill": 0.40, "B_tooth_max": 1.5}))
    ev = p.evaluate({"magnet_thickness": 0.0025, "turns_per_coil": 20})     # the base design
    names = [c.name for c in p.constraints]
    g = dict(zip(names, ev.g))
    m = ev.metrics
    assert m["insulated_fill"] > 0.40 and g["slot fill"] == pytest.approx(m["insulated_fill"] / 0.40 - 1)
    assert m["B_tooth_T"] > 1.5 and g["tooth flux density"] > 0
    assert g["winding temperature"] == pytest.approx((m["op_T_winding_C"] - 120.0) / 100.0)
    assert g["demagnetization margin"] == pytest.approx((0.1 - m["demag_margin_T"]) / 0.5)
    assert g["voltage limit"] == pytest.approx(m["voltage_utilisation"] - 1)
    assert max(g["winding temperature"], g["demagnetization margin"], g["voltage limit"]) < 0
    assert not ev.feasible and set(ev.to_dict(p)["violated"]) == {"slot fill", "tooth flux density"}
    relaxed = MotorProblem(_mini_spec(presets=["thermal"]))
    assert [c.name for c in relaxed.constraints] == ["winding temperature"]


def test_unbuildable_design_is_a_failed_evaluation_not_an_exception():
    p = MotorProblem(_mini_spec(variables=[
        {"path": "geometry.tooth_width", "type": "real", "lo": 0.004, "hi": 0.03}]))
    ev = p.evaluate({"tooth_width": 0.03})
    assert ev.failed and not ev.feasible and "DesignError" in ev.error and math.isinf(ev.cv)


def test_user_metrics_can_be_objectives_and_constraints():
    spec = _mini_spec(metrics={"copper_share": "op_loss_copper_dc_W / op_loss_total_W",
                               "turns_x2": "2 * turns_per_coil + 0 * geometry.slots"},
                      objectives=[{"metric": "copper_share"}],
                      constraints=[{"metric": "turns_x2", "op": "<=", "limit": 30}])
    p = MotorProblem(spec)
    ev = p.evaluate({"magnet_thickness": 0.0025, "turns_per_coil": 20})
    m = ev.metrics
    assert ev.f[0] == pytest.approx(m["op_loss_copper_dc_W"] / m["op_loss_total_W"])
    assert m["turns_x2"] == 40 and "turns_x2 <= 30" in ev.to_dict(p)["violated"]


def test_auto_winding_fits_the_wire_and_hits_the_speed_target():
    spec = _mini_spec(variables=[{"name": "ratio", "type": "real", "lo": 1.2, "hi": 2.5}],
                      auto_winding={"max_fill": 0.5, "max_strands": 2,
                                    "target_no_load_rpm": "ratio * 600"},
                      limits={"max_fill": 0.5, "max_strands": 2})
    p = MotorProblem(spec)
    turns = []
    for ratio in (1.3, 1.8, 2.4):
        ev = p.evaluate({"ratio": ratio})
        m = ev.metrics
        assert m["insulated_fill"] <= 0.5 and m["strands"] <= 2 and m["wire_opening_clearance_mm"] >= 0.2
        # turns are rounded to an integer: the speed is off by at most half a turn
        assert abs(m["speed_margin"] / ratio - 1) <= 0.5 / m["turns_per_coil"] + 0.02
        turns.append(m["turns_per_coil"])
    assert turns[0] > turns[1] > turns[2]


def test_duty_cycle_of_one_point_equals_the_operating_point():
    spec = _mini_spec(duty_cycle=[{"speed_rpm": 600, "torque_Nm": 0.6}])
    p = MotorProblem(spec)
    ev = p.evaluate({"magnet_thickness": 0.0025, "turns_per_coil": 20})
    m = ev.metrics
    assert m["cycle_efficiency"] == pytest.approx(m["op_efficiency"], rel=2e-4)
    assert m["cycle_T_winding_C"] == pytest.approx(m["op_T_winding_C"], abs=0.2)
    assert m["cycle_loss_W"] == pytest.approx(m["op_loss_total_W"], rel=2e-3)
    assert m["cycle_voltage_utilisation"] == pytest.approx(m["voltage_utilisation"], rel=2e-3)
    assert "winding temperature" in [c.name for c in p.constraints]
    assert p.constraints[[c.name for c in p.constraints].index("voltage limit")].metric == \
        "cycle_voltage_utilisation"


def test_duty_cycle_weights_energy_and_averages_losses():
    pts = [{"speed_rpm": 300, "torque_Nm": 0.9, "weight": 1}, {"speed_rpm": 900, "torque_Nm": 0.2, "weight": 3}]
    p = MotorProblem(_mini_spec(duty_cycle=pts))
    vals = {"magnet_thickness": 0.0025, "turns_per_coil": 20}
    m = p.evaluate(vals).metrics
    machine, drive, thermal = D.load_design(p.build_design(vals))
    perf = motorlab.Performance(machine, drive, thermal)
    rs = [perf.solve(q["speed_rpm"], torque=q["torque_Nm"], T_w=m["cycle_T_winding_C"],
                     T_m=m["cycle_T_magnet_C"], thermal=False) for q in pts]
    w = [0.25, 0.75]
    p_out = sum(a * r["power_out_W"] for a, r in zip(w, rs))
    p_in = sum(a * r["power_in_W"] for a, r in zip(w, rs))
    assert m["cycle_efficiency"] == pytest.approx(p_out / p_in, rel=1e-3)
    assert m["cycle_power_out_W"] == pytest.approx(
        0.25 * 0.9 * 300 * 2 * math.pi / 60 + 0.75 * 0.2 * 900 * 2 * math.pi / 60, rel=1e-6)
    assert m["cycle_rms_torque_Nm"] == pytest.approx(math.sqrt(0.25 * 0.81 + 0.75 * 0.04))
    # the reported temperatures are the fixed point of the thermal network under the mean losses
    p_cu = sum(a * (r["losses_W"]["copper_dc"] + r["losses_W"]["copper_ac"]) for a, r in zip(w, rs))
    p_fe = sum(a * r["losses_W"]["iron"] for a, r in zip(w, rs))
    assert perf.thermal.solve(p_cu, p_fe)["T_winding"] == pytest.approx(m["cycle_T_winding_C"], abs=0.2)


@pytest.mark.parametrize("kind", EXAMPLE_SPECS)
def test_example_specs_build_and_their_start_is_evaluable(kind):
    p = MotorProblem(example_spec(kind))
    ev = p.evaluate_u(np.full(p.dim, 0.5))
    assert not ev.failed and np.all(np.isfinite(ev.f)) and np.all(np.isfinite(ev.g))


# ---------------------------------------------------------------------------
# requirements
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("req,match", [
    ({"speed_rpm": 600, "v_dc": 24, "max_outer_diameter_mm": 63}, "torque_Nm"),
    ({**REQ_OUT, "torque_Nm": -1}, "positive"),
    ({**REQ_OUT, "rotor_type": "sideways"}, "one of"),
    ({**REQ_OUT, "colour": "red"}, "unknown requirement"),
    ({**REQ_OUT, "objectives": ["speed"]}, "unknown objective"),
    ({**REQ_OUT, "v_dc": "24"}, "must be a number"),
])
def test_bad_requirements_are_rejected(req, match):
    with pytest.raises(SpecError, match=match):
        spec_from_requirements(req)


@pytest.mark.parametrize("req", [REQ_OUT, REQ_IN], ids=["outer", "inner"])
def test_requirement_specs_fill_the_envelope_and_rarely_fail(req):
    out = spec_from_requirements(req)
    spec = out["spec"]
    assert set(REQUIREMENTS_SCHEMA["required"]) <= set(req)
    assert out["assumptions"]["i_max_A"] > 0 and any("i_max_A" in n for n in out["notes"])
    p = MotorProblem(spec)
    rng = np.random.default_rng(3)
    ok = 0
    for u in rng.random((40, p.dim)):
        try:
            d = p.build_design(p.space.decode(p.space.snap(u)))
            machine, drive, thermal = D.load_design(d)
        except ValueError:
            continue
        ok += 1
        g = machine.geom
        assert g.outer_diameter * 1e3 == pytest.approx(req["max_outer_diameter_mm"], abs=1e-9)
        assert g.stack_length * 1e3 <= req["max_stack_length_mm"] + 1e-9
        assert drive.v_dc == req["v_dc"] and d["operating"]["torque_Nm"] == req["torque_Nm"]
        assert machine.insulated_fill <= 0.45 + 1e-9 and machine.wspec.strands <= 2   # beginner
    assert ok >= 38


def test_requirement_options_become_constraints_and_objectives():
    out = spec_from_requirements({**REQ_OUT, "peak_torque_Nm": 1.5, "max_mass_kg": 0.4,
                                  "target_kv_rpm_per_V": 60, "skill": "experienced",
                                  "objectives": ["cost", {"metric": "torque_ripple_pct", "sense": "min"}]})
    spec = out["spec"]
    cons = {c["name"]: c for c in spec["constraints"]}
    assert cons["peak torque"]["limit"] == 1.5 and cons["mass"]["limit"] == 0.4
    assert cons["Kv not too low"]["limit"] == pytest.approx(55.8)
    assert [o["metric"] for o in spec["objectives"]] == ["material_cost", "torque_ripple_pct"]
    assert spec["limits"] == {"max_fill": 0.55, "max_strands": 4}
    assert cons["tooth tips unsaturated (cogging model valid)"]["metric"] == "tooth_tip_flux_ratio"
    assert any("fem_check" in n for n in out["notes"])
    assert "tooth tips unsaturated (cogging model valid)" not in [
        c["name"] for c in spec_from_requirements(REQ_OUT)["spec"]["constraints"]]
    p = MotorProblem(spec)
    assert not p.evaluate_u(np.full(p.dim, 0.5)).failed        # the metric exists in the model


def test_demanding_requirements_produce_a_warning_note():
    out = spec_from_requirements({**REQ_OUT, "torque_Nm": 6.0})
    assert any("Demanding size" in n for n in out["notes"])
    assert not any("Demanding size" in n for n in spec_from_requirements(REQ_OUT)["notes"])


# ---------------------------------------------------------------------------
# optimizers on the real motor model
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_optimizers_find_the_brute_force_optimum_of_a_two_variable_motor_problem():
    """Dense grid over (magnet thickness, tooth width) versus four optimizers."""
    from motorlab.opt import parallel
    from motorlab.opt.optimizers import run
    spec = {
        "name": "two_var", "base_design": "outrunner",
        "variables": [{"path": "geometry.magnet_thickness", "type": "real", "lo": 0.0015, "hi": 0.004},
                      {"path": "geometry.tooth_width", "type": "real", "lo": 0.0035, "hi": 0.0075}],
        "objectives": [{"metric": "continuous_torque_Nm", "sense": "max"}],
        "presets": ["hand_winding", "saturation", "demagnetization"],
    }
    grid = MotorProblem(spec, workers=4)
    n = 17
    a, b = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n)
    U = np.column_stack([a.ravel(), b.ravel()])
    grid.prefetch(U)
    evs = grid.evaluate_batch(U)
    parallel.close(grid)
    feas = [e for e in evs if e.feasible]
    assert 10 < len(feas) < n * n                     # the constraints really cut the space
    best_grid = min(e.f[0] for e in feas)
    # Measured (seeds 0 and 1): the grid's best point gives 1.0706 N m, and bayes (45 evaluations),
    # gradient (60), cmaes (150) and de (300) all end between 1.0709 and 1.0717 N m.  The optimum
    # lies on a flat ridge (tooth flux density limit active), so positions differ more than values.
    for algo, budget in (("bayes", 45), ("gradient", 60), ("cmaes", 150), ("de", 300)):
        p = MotorProblem(spec, workers=4)
        r = run(p, algo, budget, seed=0)
        parallel.close(p)
        assert r.best.feasible, algo
        # as good as the best grid point, and no better than a smooth function can be between
        # grid points: an optimizer "beating" the grid by a lot would mean a constraint leak
        assert r.best.f[0] <= best_grid + 0.001 * abs(best_grid), algo
        assert r.best.f[0] >= best_grid - 0.003 * abs(best_grid), algo
        assert r.n_calls <= budget
