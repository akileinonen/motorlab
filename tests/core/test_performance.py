"""Losses, thermal network and dq operating-point solver."""
from math import pi, sqrt

import numpy as np
import pytest

from motorlab import Performance, Drive, Thermal
from motorlab.core.materials import STEELS, MU0, rho_cu, awg_to_mm, mm_to_awg, MAGNETS
from motorlab.pmsm.performance import LossModel, ThermalModel
from core_helpers import make_machine


@pytest.fixture
def perf():
    return Performance(make_machine(saturation=True), Drive(v_dc=48, i_max=25), Thermal(h_conv=25))


def test_voltage_and_power_balance(perf):
    r = perf.solve(1500, i_q=12.0, i_d=-3.0, T_w=60, T_m=40)
    R, L, psi = perf._params(60, 40)
    we = perf.m.p * 1500 * 2 * pi / 60
    vd, vq = perf.voltage(1500, -3.0, 12.0, 60, 40)
    assert vd == pytest.approx(R * -3 - we * L * 12)
    assert vq == pytest.approx(R * 12 + we * (L * -3 + psi))
    # electrical input power = air-gap power + copper loss
    p_el = 1.5 * (vd * -3.0 + vq * 12.0)
    assert p_el == pytest.approx(r["torque_em_Nm"] * 1500 * 2 * pi / 60 + r["losses_W"]["copper_dc"], rel=1e-9)
    # shaft power + all losses = input power (AC copper, iron, magnet, mechanical are added on top)
    ls = r["losses_W"]
    assert r["power_in_W"] == pytest.approx(r["power_out_W"] + ls["total"])
    assert r["power_in_W"] == pytest.approx(p_el + ls["copper_ac"], rel=1e-9)
    assert 0 < r["efficiency"] < 1


def test_torque_target_and_field_weakening(perf):
    n0 = perf.no_load_speed()
    assert perf.drive.v_max == pytest.approx(0.95 * 48 / sqrt(3))
    assert n0 == pytest.approx(perf.drive.v_max / (perf.m.p * perf.m.psi_m_star(25)) * 60 / (2 * pi))
    low = perf.solve(0.5 * n0, torque=0.5)
    assert low["feasible"] and low["i_d_A"] == 0 and low["torque_Nm"] == pytest.approx(0.5, rel=1e-6)
    high = perf.solve(1.2 * n0, torque=0.2)
    assert high["feasible"] and high["i_d_A"] < 0
    assert high["v_peak_phase_V"] == pytest.approx(perf.drive.v_max, rel=1e-6)   # on the voltage limit
    assert high["torque_Nm"] == pytest.approx(0.2, rel=1e-6)
    nofw = Performance(perf.m, Drive(v_dc=48, i_max=25, field_weakening=False), perf.thermal_cfg)
    assert not nofw.solve(1.2 * n0, torque=0.2)["feasible"]


def test_max_torque_envelope(perf):
    n0 = perf.no_load_speed()
    stall = perf.max_torque(1.0)
    assert stall["i_peak_A"] == pytest.approx(25.0, rel=1e-6)
    assert stall["torque_em_Nm"] == pytest.approx(perf.m.kt_per_amp_peak(25) * 25, rel=1e-6)
    env = [perf.max_torque(n)["torque_Nm"] for n in np.linspace(0.1, 1.6, 12) * n0]
    assert all(a >= b - 1e-6 for a, b in zip(env, env[1:]))          # never increases with speed
    r = perf.max_torque(1.3 * n0)
    assert r["i_peak_A"] <= 25 * (1 + 1e-6) and r["v_peak_phase_V"] <= perf.drive.v_max * (1 + 1e-5)


def test_thermal_network_energy_balance(perf):
    th = perf.thermal
    t = th.solve(30.0, 8.0)
    Ta = perf.thermal_cfg.ambient
    q_out = (t["T_winding"] - Ta) / th.R_wa + (t["T_stator"] - Ta) / th.R_sa
    assert q_out == pytest.approx(38.0, rel=1e-9)
    assert t["T_winding"] > t["T_stator"] > Ta
    assert th.solve(60.0, 16.0)["T_winding"] - Ta == pytest.approx(2 * (t["T_winding"] - Ta))  # linear
    assert th.time_constant() > 30


def test_thermal_iteration_and_continuous_rating(perf):
    r = perf.solve(800, torque=0.6, thermal=True)
    ls = r["losses_W"]
    t = perf.thermal.solve(ls["copper_dc"] + ls["copper_ac"], ls["iron"])
    assert r["T_winding_C"] == pytest.approx(t["T_winding"], abs=0.2)      # self-consistent
    cold = perf.solve(800, torque=0.6)
    assert ls["copper_dc"] > cold["losses_W"]["copper_dc"]                 # hot copper is more resistive
    c = perf.continuous_torque(800)
    if c["thermally_limited"]:
        assert c["T_winding_C"] == pytest.approx(perf.thermal_cfg.T_winding_max, abs=1.0)
    assert c["i_peak_A"] <= 25


def test_copper_losses(perf):
    L = LossModel(perf.m)
    assert L.copper_dc(10 / sqrt(2), 20) == pytest.approx(1.5 * 100 * perf.m.resistance_star(20))
    # six-step blocks with the same fundamental have pi^2/9 times the rms^2 of the sine
    a = L.all(1000, 0, 10, 20, 20, "sine")["copper_dc"]
    b = L.all(1000, 0, 10, 20, 20, "six_step")["copper_dc"]
    assert b / a == pytest.approx(pi ** 2 / 9, rel=1e-9)
    # proximity loss scales with f^2, I^2 and d^4
    p1 = L.copper_ac(10, 100, 20)
    assert L.copper_ac(10, 200, 20) == pytest.approx(4 * p1)
    assert L.copper_ac(20, 100, 20) == pytest.approx(4 * p1)
    thick = LossModel(make_machine(wire_diameter=1e-3, strands=1, turns_per_coil=20))
    thin = LossModel(make_machine(wire_diameter=0.5e-3, strands=1, turns_per_coil=20))
    assert thick.copper_ac(10, 100, 20) == pytest.approx(16 * thin.copper_ac(10, 100, 20))


def test_proximity_loss_single_wire_formula():
    """One round wire in a uniform field: P' = pi d^4 w^2 B^2 / (128 rho)  [W/m]."""
    d, B, f = 1e-3, 0.1, 1000.0
    # derive from first principles: E = w B x, J = E / rho, integrate J^2 rho over the circle
    w = 2 * pi * f
    r = np.linspace(0, d / 2, 2001)
    # mean of x^2 over a disc of radius a is a^2/4; time-average of sin^2 is 1/2
    P = (w * B) ** 2 / rho_cu(20) * (d / 2) ** 2 / 4 * 0.5 * pi * (d / 2) ** 2
    assert pi * d ** 4 * w ** 2 * B ** 2 / (128 * rho_cu(20)) == pytest.approx(P, rel=1e-12)


def test_iron_loss_model():
    for name, p15 in [("M270-35A", 2.7), ("M400-50A", 4.0), ("M800-50A", 8.0)]:
        assert STEELS[name].loss_density(50, 1.5) == pytest.approx(p15, rel=1e-9)
    st = STEELS["M270-35A"]
    # classical eddy coefficient pi^2 d^2 / (6 rho density)
    assert st.k_e == pytest.approx(pi ** 2 * 0.35e-3 ** 2 / (6 * 5.2e-7 * 7650))
    assert st.loss_density(400, 1.0) > 8 * st.loss_density(50, 1.0)      # more than linear in f
    perf = Performance(make_machine(saturation=True))
    assert perf.losses.iron(2000) > perf.losses.iron(1000) > 0
    assert perf.losses.iron(1000, i_d=-10) < perf.losses.iron(1000)        # field weakening lowers B


def test_bh_curve_consistency():
    for st in STEELS.values():
        B = np.linspace(0.05, 2.4, 60)
        H = st.H_of_B(B)
        assert np.all(np.diff(H) > 0)
        nu, dnu = st.nu_of_B2(B ** 2)
        # smooth PCHIP curve (used by Newton) vs piecewise-linear table lookup
        assert np.allclose(nu * B, H, rtol=0.3)
        Bt = np.array(st.bh)[1:, 0]
        assert np.allclose(st.nu_of_B2(Bt ** 2)[0] * Bt, st.H_of_B(Bt), rtol=1e-9)   # exact at table points
        h = 1e-5
        num = (st.nu_of_B2((B + h) ** 2)[0] - st.nu_of_B2((B - h) ** 2)[0]) / (4 * B * h)
        ok = np.abs(B - 2.1) > 0.02                         # derivative jumps where the table ends
        assert np.allclose(dnu[ok], num[ok], rtol=1e-3, atol=1e-3 * np.abs(num).max())
        assert st.H_of_B(3.0) - st.H_of_B(2.5) == pytest.approx(0.5 / MU0, rel=1e-6)


def test_materials_basics():
    assert awg_to_mm(20) == pytest.approx(0.812, abs=0.001)
    assert awg_to_mm(30) == pytest.approx(0.255, abs=0.001)
    assert mm_to_awg(awg_to_mm(24)) == pytest.approx(24)
    assert rho_cu(100) / rho_cu(20) == pytest.approx(1.3144)
    n42 = MAGNETS["N42"]
    assert n42.Br(120) == pytest.approx(1.30 * (1 - 0.12))
    assert n42.B_knee(120) > n42.B_knee(20)        # hot NdFeB demagnetises more easily
    assert MAGNETS["N42SH"].B_knee(120) < n42.B_knee(120)


def test_magnet_loss_estimate_trends(perf):
    L = perf.losses
    b1, b2, b3 = (L.magnet_breakdown(*a) for a in ((1000, 10), (2000, 10), (1000, 20)))
    # resistance-limited regime: both parts ~ speed^2 (skin factor slightly below 1)
    assert b2["total"] == pytest.approx(4 * b1["total"], rel=0.02)
    assert b2["total"] <= 4 * b1["total"]
    # armature part ~ I^2 exactly; slot ripple is a no-load loss, independent of current
    assert b3["armature_harmonics"] == pytest.approx(4 * b1["armature_harmonics"], rel=1e-9)
    assert b3["slot_ripple"] == pytest.approx(b1["slot_ripple"], rel=1e-9)
    # distributed integer-slot winding has far weaker asynchronous harmonics than 12s/10p
    m = make_machine(slots=36, poles=6, tooth_width=0.002, coil_span=5, slot_opening=0.001)
    scale = (m.kt_per_amp_peak() / perf.m.kt_per_amp_peak())
    assert LossModel(m).magnet(1000, 10 / scale) < 0.2 * L.magnet(1000, 10)


def test_efficiency_map(perf):
    em = perf.efficiency_map(8, 8)
    eff = np.array([[np.nan if x is None else x for x in row] for row in em["efficiency"]])
    assert np.isfinite(eff).sum() > 20
    assert np.nanmax(eff) < 1 and np.nanmin(eff) > 0
    assert em["peak_efficiency"] > 0.8
