"""Design-file entry point: core design -> drive simulation -> JSON, checked against the dq solution."""
import json

import numpy as np
import pytest

from motorlab.design import example_design, load_design
from motorlab.drive.api import simulate, machine_from


def test_simulate_design_foc_matches_analytic_operating_point():
    d = example_design()
    out = simulate(d, {"speed_rpm": 1500, "load": {"torque": 0.3, "J": 1e-4}, "t_end": 0.3})
    json.dumps(out)                                              # serialisable
    s, an = out["summary"], out["analytic"]
    assert s["speed_rpm"] == pytest.approx(1500, rel=1e-4)
    assert s["torque_mean_Nm"] == pytest.approx(0.3, rel=2e-3)
    assert an["feasible"]
    assert s["i_d_mean_A"] == pytest.approx(an["i_d"], abs=0.02 * an["i_peak"])
    assert s["i_q_mean_A"] == pytest.approx(an["i_q"], rel=5e-3)
    # copper loss: the simulation includes the EMF-harmonic currents, so it is slightly higher
    assert an["P_copper"] <= s["P_copper_W"] < 1.02 * an["P_copper"]
    # agrees with the core analytic operating-point solver's torque constant
    core, _, _ = load_design(d)
    assert s["i_q_mean_A"] == pytest.approx(0.3 / core.kt_per_amp_peak(), rel=5e-3)


def test_simulate_six_step_with_mosfets_and_waveforms():
    d = example_design()
    out = simulate(d, {"control": "six_step", "mode": "duty", "duty": 0.8, "pwm": "switched",
                       "load": {"fan": 2e-6, "J": 1e-4}, "t_end": 0.12, "waveforms": True,
                       "max_points": 500,
                       "inverter": {"device": "mosfet", "rds_on": 0.01, "t_rise": 3e-8, "t_fall": 3e-8,
                                    "v_ref": 24, "i_ref": 10, "dead_time": 5e-7}})
    json.dumps(out)
    s = out["summary"]
    assert s["speed_rpm"] > 300
    assert s["P_inverter_conduction_W"] > 0 and s["P_inverter_switching_W"] > 0
    assert 0.5 < s["efficiency_system"] < 1.0
    # power balance of the whole chain in steady state
    assert s["P_source_W"] == pytest.approx(
        s["P_inverter_conduction_W"] + s["P_copper_W"] + s["P_load_W"] + s["P_friction_W"], rel=0.03)
    assert len(out["waveforms"]["t"]) <= 500
    m, drive = machine_from(d)
    assert drive["v_dc"] == out["config"]["v_dc"]
