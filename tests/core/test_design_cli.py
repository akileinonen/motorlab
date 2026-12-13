"""Design file, evaluate(), winding spec and CLI."""
import json
import math

import pytest

import motorlab
from motorlab import design as D
from motorlab.cli import main
from motorlab.pmsm.spec import fit_wire, design_winding, winding_plan


@pytest.mark.parametrize("kind", ["outrunner", "inrunner"])
def test_evaluate_examples(kind):
    d = motorlab.example_design(kind)
    r = motorlab.evaluate(d)
    json.dumps(r)                                              # plain JSON types only
    for k, v in r.items():
        if isinstance(v, float):
            assert math.isfinite(v), k
    # both examples have tooth tips at or beyond saturation: the cogging caveat is expected
    assert r["feasible"] and [w for w in r["warnings"] if not w.startswith("cogging torque")] == []
    assert r["cogging_ripple_reliable"] is False and r["tooth_tip_flux_ratio"] > 1
    assert 0.5 < r["op_efficiency"] < 1
    assert r["continuous_torque_Nm"] > 0
    assert r["continuous_T_winding_C"] <= d["thermal"]["T_winding_max"] + 1
    assert r["peak_torque_Nm"] >= r["continuous_torque_Nm"]
    assert 0.2 < r["B_gap_mean_T"] < 1.3 and 0.5 < r["B_tooth_T"] < 2.2
    # Kv and Kt are two views of the same flux linkage: Kt[Nm/Apk] = sqrt(3)/2 * 60/(2 pi Kv)
    assert r["kt_Nm_per_Apeak"] == pytest.approx(math.sqrt(3) / 2 * 60 / (2 * math.pi * r["kv_rpm_per_V"]))
    det = motorlab.evaluate(d, detail=True)
    assert "winding" in det["detail"]


def test_design_errors_and_warnings():
    d = motorlab.example_design()
    bad = json.loads(json.dumps(d)); bad["geometry"]["tooth_width"] = 0.05
    with pytest.raises(motorlab.DesignError):
        motorlab.evaluate(bad)
    bad = json.loads(json.dumps(d)); bad["geometry"]["slots"] = 10
    with pytest.raises(motorlab.DesignError):
        motorlab.evaluate(bad)
    bad = json.loads(json.dumps(d)); bad["geometry"]["nonsense"] = 1
    with pytest.raises(motorlab.DesignError):
        motorlab.evaluate(bad)
    with pytest.raises(motorlab.DesignError):
        motorlab.evaluate({**d, "machine_type": "warp_drive"})
    over = json.loads(json.dumps(d)); over["winding"]["turns_per_coil"] = 60
    r = motorlab.evaluate(over)
    assert not r["feasible"] and any("fill" in w for w in r["warnings"])
    weak = json.loads(json.dumps(d)); weak["magnet"] = "N52"; weak["drive"]["i_max"] = 300
    weak["thermal"]["ambient"] = 70
    assert not motorlab.evaluate(weak)["demag_safe"]


def test_set_get_path():
    d = motorlab.example_design()
    D.set_path(d, "geometry.airgap", 0.001)
    assert D.get_path(d, "geometry.airgap") == 0.001


def test_fit_wire_and_design_winding():
    d = motorlab.example_design("outrunner")
    machine, _, _ = motorlab.load_design(d)
    fit = fit_wire(machine, 20, max_fill=0.55)
    assert fit["insulated_fill"] <= 0.55
    assert fit["wire_diameter"] * 1e3 + 0.2 < machine.geom.slot_opening * 1e3   # passes the opening
    more = fit_wire(machine, 40, max_fill=0.55)
    assert more["copper_area_mm2"] < fit["copper_area_mm2"]                    # more turns, thinner wire
    assert fit_wire(machine, 5000) is None
    kv0 = machine.kv_rpm_per_volt()
    d2 = design_winding(d, target_kv=2 * kv0)
    m2, _, _ = motorlab.load_design(d2)
    assert d2["winding"]["turns_per_coil"] == 10
    assert m2.kv_rpm_per_volt() == pytest.approx(2 * kv0, rel=0.02)
    assert m2.insulated_fill <= 0.58 + 1e-9
    d3 = design_winding(d, target_no_load_rpm=3000)
    r3 = motorlab.evaluate(d3)
    assert r3["no_load_speed_rpm"] == pytest.approx(3000, rel=0.12)             # whole turns only


def test_winding_plan():
    machine, _, _ = motorlab.load_design(motorlab.example_design("outrunner"))
    plan = winding_plan(machine)
    json.dumps(plan)
    assert plan["tooth_layout"] == "ACcbBAacCBba"
    for ph in "ABC":
        coils = [c for path in plan["phases"][ph]["paths"] for c in path]
        assert len(coils) == 4 and all(c["turns"] == 20 for c in coils)
    teeth = sorted(c["tooth"] for ph in "ABC" for path in plan["phases"][ph]["paths"] for c in path)
    assert teeth == list(range(1, 13))
    assert plan["wire_length_per_phase_m"] == pytest.approx(4 * 20 * machine.mean_turn_length * 2)
    assert plan["line_line_resistance_20C_ohm"] == pytest.approx(2 * machine.phase_resistance(20))


def test_cli(tmp_path, capsys):
    f = tmp_path / "d.json"
    assert main(["example", "inrunner"]) == 0
    f.write_text(capsys.readouterr().out)
    assert main(["evaluate", str(f), "--set", "geometry.airgap=0.001"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["feasible"] in (True, False) and "kv_rpm_per_V" in r
    assert main(["evaluate", str(f), "--set", "geometry.tooth_width=0.05"]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "DesignError"
    assert main(["winding", "12", "14"]) == 0
    assert json.loads(capsys.readouterr().out)["winding_factor_fundamental"] == pytest.approx(0.933, abs=1e-3)
    assert main(["winding", "12", "12"]) == 2
    capsys.readouterr()
    assert main(["combos", "--max-slots", "12", "--max-poles", "14", "--concentrated"]) == 0
    assert len(json.loads(capsys.readouterr().out)) >= 5
    assert main(["plan", str(f)]) == 0
    assert "phases" in json.loads(capsys.readouterr().out)
    assert main(["autowind", str(f), "--kv", "100"]) == 0
    assert "design" in json.loads(capsys.readouterr().out)
    assert main(["point", str(f), "--speed", "1000", "--torque", "0.5"]) == 0
    assert json.loads(capsys.readouterr().out)["torque_Nm"] == pytest.approx(0.5, rel=1e-4)
    assert main(["sweep", str(f), "--param", "geometry.magnet_thickness", "--values", "0.002,0.003",
                 "--metrics", "kt_Nm_per_Apeak"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows[1]["kt_Nm_per_Apeak"] > rows[0]["kt_Nm_per_Apeak"]
    assert main(["schema"]) == 0
    assert "continuous_torque_Nm" in json.loads(capsys.readouterr().out)["metrics"]
    assert main(["materials"]) == 0
    assert "N42" in json.loads(capsys.readouterr().out)["magnets"]
