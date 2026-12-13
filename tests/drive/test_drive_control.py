"""Closed-loop drives: FOC and six-step against analytic steady states."""
import numpy as np
import pytest
from scipy.optimize import brentq

from motorlab.drive import (DriveMachine, DriveSimulation, Inverter, DCBus, Load, FOCController,
                            SixStepController, sector_of, hall_state)
from motorlab.drive.control import _HALL_DECODE, _HI, _LO
from motorlab.drive.dqmodel import DQModel

P, R, LS, PSI = 4, 0.1, 1e-4, 0.01


def spm(**kw):
    kw.setdefault("J", 2e-5)
    return DriveMachine.from_parameters(P, R, LS, PSI, **kw)


# ---------------------------------------------------------------- FOC
def test_foc_current_loop_step_response():
    """Pole-zero cancelled PI: first-order response with tau = 1/w_c plus the 1.5 Ts loop delay."""
    bw, fpwm = 1000.0, 20e3
    m = spm()
    c = FOCController(m, fpwm, mode="current", iq_ref=lambda t: 5.0 if t >= 1e-3 else 0.0,
                      pwm="average", bandwidth_hz=bw)
    r = DriveSimulation(m, c, Inverter(bus=DCBus(24.0)), omega0=100.0, fixed_speed=True).run(4e-3)
    lg = r.controller_log
    t, iq = lg["t"], lg["i_q"]
    t63 = t[np.argmax(iq > 5 * (1 - np.exp(-1)))] - 1e-3
    tau = 1 / (2 * np.pi * bw)
    assert tau + 0.5 / fpwm <= t63 <= tau + 2.5 / fpwm          # sampled at 50 us resolution
    assert iq.max() < 5 * 1.05                                   # well damped
    assert iq[-1] == pytest.approx(5.0, abs=5e-3)
    assert np.abs(lg["i_d"]).max() < 0.15                        # decoupling holds i_d near 0


@pytest.mark.parametrize("pwm", ["average", "switched"])
def test_foc_speed_loop_steady_state(pwm):
    """Speed regulated exactly; i_q = T/(1.5 p psi), i_d = 0; power balance closes."""
    m = spm()
    c = FOCController(m, 20e3, mode="speed", speed_ref=300.0, i_max=15, pwm=pwm)
    r = DriveSimulation(m, c, Inverter(bus=DCBus(24.0)), load=Load(torque=0.1)).run(0.08)
    s = r.summary(0.06)
    assert s["speed_rpm"] == pytest.approx(300 * 30 / np.pi, rel=1e-4)
    assert s["i_q_mean_A"] == pytest.approx(0.1 / (1.5 * P * PSI), rel=2e-3)
    assert abs(s["i_d_mean_A"]) < 0.05
    assert s["torque_mean_Nm"] == pytest.approx(0.1, rel=2e-3)
    assert s["P_load_W"] == pytest.approx(30.0, rel=1e-3)
    assert s["P_source_W"] == pytest.approx(s["P_copper_W"] + s["P_load_W"], rel=2e-3)
    if pwm == "average":
        assert s["P_copper_W"] == pytest.approx(1.5 * R * (0.1 / (1.5 * P * PSI)) ** 2, rel=5e-3)
    else:
        # PWM ripple adds copper loss on top of the fundamental
        assert s["P_copper_W"] > 1.5 * R * (0.1 / (1.5 * P * PSI)) ** 2


@pytest.mark.parametrize("pwm", ["average", "switched"])
def test_foc_field_weakening_matches_voltage_limit_solution(pwm):
    """Above base speed the drive settles where |v| = fw_margin v_dc/sqrt(3) with i_q = T/(1.5 p psi)."""
    m = spm()
    w, T, vdc = 420.0, 0.05, 24.0                                # base speed ~ 13.9/(p psi) = 346 rad/s
    c = FOCController(m, 20e3, mode="speed", speed_ref=w, i_max=30, pwm=pwm)
    r = DriveSimulation(m, c, Inverter(bus=DCBus(vdc)), load=Load(torque=T)).run(0.3 if pwm == "average" else 0.2)
    s = r.summary(r.t[-1] - 0.03)
    v_fw = 0.95 * vdc / np.sqrt(3)
    op = DQModel(m).operating_point(w, T, v_fw, 30.0)
    assert op["field_weakening"] and op["feasible"]
    iq = T / (1.5 * P * PSI)
    we = P * w
    id_an = brentq(lambda x: np.hypot(R * x - we * LS * iq, R * iq + we * (LS * x + PSI)) - v_fw, -60, 0)
    assert op["i_d"] == pytest.approx(id_an, rel=1e-8)
    assert s["speed_rpm"] == pytest.approx(w * 30 / np.pi, rel=1e-4)
    assert s["i_d_mean_A"] == pytest.approx(id_an, rel=3e-3)
    assert s["i_q_mean_A"] == pytest.approx(iq, rel=1e-2)
    lg = r.controller_log
    assert lg["v_mag"][-100:].mean() == pytest.approx(v_fw, rel=1e-4)


def test_foc_without_field_weakening_saturates_at_base_speed():
    m = spm()
    c = FOCController(m, 20e3, mode="speed", speed_ref=600.0, i_max=30, pwm="average", field_weakening=False)
    r = DriveSimulation(m, c, Inverter(bus=DCBus(24.0)), load=Load(torque=0.02)).run(0.2)
    w = r.omega_m[-1]
    # voltage limit v_dc/sqrt(3) with i_d ~ 0:  w_e psi ~ v  (minus the small R i_q, w L i_q terms)
    assert 0.9 * 24 / np.sqrt(3) / (P * PSI) < w < 1.01 * 24 / np.sqrt(3) / (P * PSI)


def test_foc_mtpa_salient_machine():
    """IPM-like machine: steady currents lie on the MTPA curve and deliver the load torque."""
    m = DriveMachine.from_parameters(4, 0.1, Ld=1e-4, Lq=3e-4, psi_m=0.01, J=2e-5)
    T = 0.6
    c = FOCController(m, 20e3, mode="speed", speed_ref=100.0, i_max=60, pwm="average")
    r = DriveSimulation(m, c, Inverter(bus=DCBus(48.0)), load=Load(torque=T)).run(0.08)
    s = r.summary(0.06)
    op = DQModel(m).operating_point(100.0, T, 1e9, 60.0)
    assert not op["field_weakening"]
    # independent MTPA condition: d|i|^2/d(i_d) = 0 on the torque hyperbola
    i_d, i_q = op["i_d"], op["i_q"]
    dL = 3e-4 - 1e-4
    assert i_d == pytest.approx(PSI / (2 * dL) - np.sqrt(PSI ** 2 / (4 * dL ** 2) + i_q ** 2), rel=1e-5)
    assert s["i_d_mean_A"] == pytest.approx(i_d, rel=5e-3)
    assert s["i_q_mean_A"] == pytest.approx(i_q, rel=5e-3)
    assert s["torque_mean_Nm"] == pytest.approx(T, rel=2e-3)
    assert np.hypot(i_d, i_q) < T / (1.5 * 4 * PSI)              # reluctance torque saves current


def test_foc_delta_machine_same_terminal_behaviour():
    """A delta machine and its equivalent star machine are indistinguishable from the terminals."""
    md = DriveMachine.from_parameters(P, 3 * R, 3 * LS, np.sqrt(3) * PSI, L0=1e-4, connection="delta", J=2e-5)
    out = []
    for m in (spm(), md):
        c = FOCController(m, 20e3, mode="speed", speed_ref=250.0, i_max=15, pwm="average")
        # start both with the same terminal-side angle (the delta's is shifted by -30 degrees)
        r = DriveSimulation(m, c, Inverter(bus=DCBus(24.0)), load=Load(torque=0.1),
                            theta0=-m.star["angle_offset"], rtol=1e-8).run(0.06)
        out.append(r.summary(0.05))
    for k in ("speed_rpm", "i_q_mean_A", "i_line_rms_A", "P_copper_W", "P_source_W"):
        assert out[0][k] == pytest.approx(out[1][k], rel=1e-6, abs=1e-9)


def test_foc_current_limit_and_torque_mode():
    m = spm(J=1e-3)
    c = FOCController(m, 20e3, mode="torque", torque_ref=5.0, i_max=8.0, pwm="average")
    r = DriveSimulation(m, c, Inverter(bus=DCBus(24.0))).run(0.01)
    s = r.summary(0.005)
    assert s["i_line_peak_A"] < 8.0 * 1.02
    assert s["torque_mean_Nm"] == pytest.approx(1.5 * P * PSI * 8.0, rel=5e-3)
    # acceleration follows T/J
    assert (r.omega_m[-1] - r.omega_m[len(r.t) // 2]) / (r.t[-1] - r.t[len(r.t) // 2]) == \
        pytest.approx(1.5 * P * PSI * 8.0 / 1e-3, rel=1e-2)


# ---------------------------------------------------------------- six-step
def test_sector_table_and_hall_decode():
    for s in range(6):
        th = (s + 0.5) * np.pi / 3 - np.pi / 3 - np.pi / 2       # sector centre
        assert sector_of(th) == s
        assert _HALL_DECODE[hall_state(th)] == s
        # the two driven phases are those with the largest |EMF|: e_k ~ cos(x - 2 pi k/3)
        x = th + np.pi / 2
        e = np.cos(x - 2 * np.pi / 3 * np.arange(3))
        assert _HI[s] == int(np.argmax(e)) and _LO[s] == int(np.argmin(e))
    assert len(set(_HALL_DECODE)) == 6


def test_six_step_ideal_bldc_matches_closed_form():
    """Trapezoidal EMF (120 deg flat top), negligible inductance, full duty, fixed speed:

    i = (v_dc - 2 E)/(2 R) in the conducting pair,  T = 2 E i / w,  i_rms = i sqrt(2/3).
    """
    Rm, w, vdc = 0.5, 150.0, 24.0
    m = DriveMachine.from_parameters(P, Rm, 2e-6, PSI, emf="trapezoid", n_harm=151)
    E = P * w * abs(m.dpsi_abc(-np.pi / 2)[0])
    c = SixStepController(m, 20e3, mode="duty", duty=1.0, commutation="ideal", pwm="average", i_max=1e3)
    r = DriveSimulation(m, c, Inverter(bus=DCBus(vdc)), omega0=w, fixed_speed=True, rtol=1e-7).run(0.02)
    s = r.summary(0.02 - 2 * np.pi / (P * w))
    i = (vdc - 2 * E) / (2 * Rm)
    assert s["torque_mean_Nm"] == pytest.approx(2 * E * i / w, rel=2e-3)
    assert s["i_line_rms_A"] == pytest.approx(i * np.sqrt(2 / 3), rel=2e-3)
    assert s["P_source_W"] == pytest.approx(vdc * i, rel=2e-3)


def test_six_step_sinusoidal_emf_speed_torque_line():
    """Sinusoidal EMF, small L: mean block current i = (d v_dc - (3/pi) K w)/(2R), T = (3/pi) K i.

    K = sqrt(3) p psi is the peak line-line EMF constant; 3/pi is its mean over the
    60-degree conduction interval.  Free-running with a constant load torque.
    """
    Rm, d, vdc, T = 0.2, 0.7, 24.0, 0.08
    m = DriveMachine.from_parameters(P, Rm, 2e-6, PSI, J=5e-5)
    K = np.sqrt(3) * P * PSI * 3 / np.pi
    c = SixStepController(m, 20e3, mode="duty", duty=d, commutation="ideal", pwm="average", i_max=1e3)
    r = DriveSimulation(m, c, Inverter(bus=DCBus(vdc)), load=Load(torque=T), rtol=1e-7).run(0.1)
    w_an = (d * vdc - 2 * Rm * T / K) / K
    s = r.summary(0.1 - 10 * 2 * np.pi / (P * r.omega_m[-1]))     # ten electrical periods
    assert s["speed_rpm"] * np.pi / 30 == pytest.approx(w_an, rel=3e-3)
    # commutation instants are quantised to the 50 us sample grid, which slowly modulates the torque
    assert s["torque_mean_Nm"] == pytest.approx(T, rel=5e-3)


@pytest.mark.parametrize("pwm", ["average", "switched"])
def test_six_step_hall_speed_loop(pwm):
    m = spm(emf={5: 0.05, 7: 0.02})
    c = SixStepController(m, 20e3, mode="speed", speed_ref=200.0, commutation="hall", pwm=pwm, i_max=12)
    r = DriveSimulation(m, c, Inverter(bus=DCBus(24.0)), load=Load(torque=0.08)).run(0.15)
    s = r.summary(0.12)
    assert s["speed_rpm"] == pytest.approx(200 * 30 / np.pi, rel=5e-3)
    assert s["torque_mean_Nm"] == pytest.approx(0.08, rel=0.02)
    assert s["i_line_peak_A"] < 12 * 1.5
    assert s["P_source_W"] == pytest.approx(s["P_copper_W"] + s["P_load_W"], rel=0.02)


def test_six_step_switched_and_averaged_pwm_agree():
    m = spm(emf="trapezoid", n_harm=41)
    sp = {}
    for pwm in ("switched", "average"):
        c = SixStepController(m, 20e3, mode="duty", duty=0.6, commutation="hall", pwm=pwm, i_max=1e3)
        r = DriveSimulation(m, c, Inverter(bus=DCBus(24.0)), load=Load(torque=0.05)).run(0.1)
        sp[pwm] = r.summary(0.08)["speed_rpm"]
    assert sp["switched"] == pytest.approx(sp["average"], rel=5e-3)


def test_six_step_current_limiter():
    """Start from standstill at full duty command: the block current is held at i_max."""
    m = spm(J=5e-4)
    c = SixStepController(m, 20e3, mode="duty", duty=1.0, commutation="hall", pwm="average", i_max=6.0)
    r = DriveSimulation(m, c, Inverter(bus=DCBus(24.0))).run(0.02)
    lg = r.controller_log
    late = lg["t"] > 0.005
    assert np.median(lg["i_block"][late]) == pytest.approx(6.0, rel=0.05)
    assert np.abs(r.i).max() < 6.0 * 1.6


@pytest.mark.slow
def test_sensorless_start_and_run_matches_hall():
    """Align, forced ramp, hand-over, then zero-crossing commutation: same speed as with Halls."""
    m = spm(emf={5: 0.05, 7: 0.02}, B=1e-5)
    load = Load(fan=3e-7, torque=0.01)
    c = SixStepController(m, 20e3, mode="duty", duty=0.6, commutation="sensorless", pwm="switched", i_max=10)
    r = DriveSimulation(m, c, Inverter(bus=DCBus(24.0)), load=load).run(0.45)
    lg = r.controller_log
    assert lg["phase"][-1] == 2
    s = r.summary(0.42)
    c2 = SixStepController(m, 20e3, mode="duty", duty=0.6, commutation="hall", pwm="switched", i_max=10)
    s2 = DriveSimulation(m, c2, Inverter(bus=DCBus(24.0)), load=load).run(0.2).summary(0.17)
    assert s["speed_rpm"] == pytest.approx(s2["speed_rpm"], rel=0.01)
    assert s["i_line_rms_A"] == pytest.approx(s2["i_line_rms_A"], rel=0.1)
    # the speed estimate from the commutation times is right
    assert lg["omega_est"][-1] == pytest.approx(r.omega_m[-1], rel=0.03)
    # commutations happen at the ideal sector boundaries within a few degrees
    k = np.nonzero(np.diff(lg["sector"][lg["t"] > 0.42]) != 0)[0]
    th = np.interp(lg["t"][lg["t"] > 0.42][k + 1], r.t, r.theta_e)
    x = np.degrees((th + np.pi / 2) % (np.pi / 3))
    err = np.minimum(x, 60 - x)
    assert err.max() < 8.0


def test_phase_advance_raises_speed_at_full_duty():
    """Commutation advance acts like field weakening: higher no-load speed at the voltage limit."""
    m = spm(J=5e-5)
    w = []
    for adv in (0.0, 20.0):
        c = SixStepController(m, 20e3, mode="duty", duty=1.0, commutation="ideal", pwm="average",
                              i_max=1e3, advance_deg=adv)
        r = DriveSimulation(m, c, Inverter(bus=DCBus(24.0)), load=Load(viscous=2e-5)).run(0.15)
        w.append(r.summary(0.13)["speed_rpm"])
    assert w[1] > 1.02 * w[0]
