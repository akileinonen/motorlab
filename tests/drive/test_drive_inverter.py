"""Inverter: device losses against textbook formulas, dead time, diode conduction, DC link."""
import numpy as np
import pytest

from motorlab.drive import (DriveMachine, DriveSimulation, Inverter, Device, DCBus, Load, FixedLegs,
                            VoltageVF, FOCController, H, L, Z, A, center_aligned, duties, dq_to_abc)


def _fundamental(r, fe, t0):
    s = r.window(t0)
    t = r.t[s]
    a1 = 2 * np.trapezoid(r.i[s, 0] * np.exp(-2j * np.pi * fe * t), t) / (t[-1] - t[0])
    return abs(a1), -np.angle(a1)


@pytest.mark.parametrize("pwm", ["switched", "average"])
def test_igbt_losses_match_analytic_spwm(pwm):
    """Sinusoidal PWM into an R-L load: conduction and switching losses per the standard formulas.

    P_igbt  = V_ce0 I (1/(2 pi) + M cos(phi)/8) + r_ce I^2 (1/8 + M cos(phi)/(3 pi))
    P_diode = V_f0  I (1/(2 pi) - M cos(phi)/8) + r_f  I^2 (1/8 - M cos(phi)/(3 pi))
    P_sw    = f_sw (E_on + E_off + E_rr) (V_dc/V_ref) (2 I / pi) / I_ref       per leg
    """
    m = DriveMachine.from_parameters(2, 0.5, 2e-3, 0.0)
    dev = Device.igbt(1.0, 0.05, 0.8, 0.03, e_on=1e-3, e_off=0.8e-3, e_rr=0.3e-3, v_ref=300, i_ref=10)
    Vdc, fe, M, fsw = 300.0, 50.0, 0.8, 10e3
    c = VoltageVF(M * Vdc / 2, fe, Ts=1 / fsw, pwm=pwm, modulation="spwm")
    sim = DriveSimulation(m, c, Inverter(device=dev, bus=DCBus(Vdc)), fixed_speed=True, rtol=1e-7)
    r = sim.run(0.1)
    s = r.summary(0.06, 0.1)                                   # two fundamental periods
    I, phi = _fundamental(r, fe, 0.06)
    cp = M * np.cos(phi)
    P_i = 1.0 * I * (1 / (2 * np.pi) + cp / 8) + 0.05 * I ** 2 * (1 / 8 + cp / (3 * np.pi))
    P_d = 0.8 * I * (1 / (2 * np.pi) - cp / 8) + 0.03 * I ** 2 * (1 / 8 - cp / (3 * np.pi))
    P_sw = 3 * fsw * 2.1e-3 * (Vdc / 300) * (2 * I / np.pi) / 10
    assert s["P_inverter_conduction_W"] == pytest.approx(6 * (P_i + P_d), rel=2e-4)
    assert s["P_inverter_switching_W"] == pytest.approx(P_sw, rel=5e-3)
    # the loss is real: it is missing at the motor terminals
    assert s["P_dc_link_W"] - s["P_terminal_W"] == pytest.approx(s["P_inverter_conduction_W"])


def test_mosfet_conduction_loss_is_rds_i2():
    m = DriveMachine.from_parameters(2, 0.5, 2e-3, 0.0)
    dev = Device.mosfet(rds_on=0.02)
    c = VoltageVF(8.0, 50.0, Ts=1e-4, pwm="switched", modulation="svpwm")
    sim = DriveSimulation(m, c, Inverter(device=dev, bus=DCBus(24.0)), fixed_speed=True, rtol=1e-7)
    r = sim.run(0.06)
    s = r.summary(0.02, 0.06)
    assert s["P_inverter_conduction_W"] == pytest.approx(3 * 0.02 * s["i_line_rms_A"] ** 2, rel=1e-3)


def test_mosfet_switching_energy_definition():
    dev = Device.mosfet(rds_on=0.01, t_rise=20e-9, t_fall=30e-9, q_rr=50e-9, v_ref=24, i_ref=10)
    inv = Inverter(device=dev)
    assert dev.e_on == pytest.approx(0.5 * 24 * 10 * 20e-9)
    # i > 0, L -> H: top switch turns on against the bottom diode: E_on + E_rr
    assert inv.commutation_energy(L, H, 5.0, 48.0) == pytest.approx((dev.e_on + dev.e_rr) * 2 * 0.5)
    # i > 0, H -> L: top switch turns off
    assert inv.commutation_energy(H, L, 5.0, 48.0) == pytest.approx(dev.e_off * 2 * 0.5)
    # i > 0, Z -> L: current already in the bottom diode, soft
    assert inv.commutation_energy(Z, L, 5.0, 48.0) == 0.0
    # i < 0, H -> Z: stays in the top diode
    assert inv.commutation_energy(H, Z, -5.0, 48.0) == 0.0
    assert inv.commutation_energy(Z, L, -5.0, 48.0) == pytest.approx((dev.e_on + dev.e_rr) * 2 * 0.5)


def test_svpwm_modulator():
    """Duties reproduce the reference line-line voltages up to |v| = v_dc/sqrt(3)."""
    vdc = 24.0
    for mag, sat_expected in ((0.99 * vdc / np.sqrt(3), False), (1.02 * vdc / np.sqrt(3), True)):
        any_sat = False
        for th in np.linspace(0, 2 * np.pi, 49):
            v = dq_to_abc(mag, 0.0, th)
            d, sat = duties(v, vdc, "svpwm")
            any_sat |= sat
            if not sat_expected:
                assert np.allclose((d[0] - d[1]) * vdc, v[0] - v[1], atol=1e-12)
                assert np.allclose((d[1] - d[2]) * vdc, v[1] - v[2], atol=1e-12)
                assert d.min() == pytest.approx(1 - d.max())      # centred zero vectors
        assert any_sat == sat_expected
    d, sat = duties(dq_to_abc(0.51 * vdc, 0, 0.0), vdc, "spwm")
    assert sat
    # centre-aligned schedule: on-time d Ts centred in the period
    sch = center_aligned([0.25, 0.5, 1.0], 1e-4)
    assert sch[0][1][2][0] == H and sch[0][1][0][0] == L
    t_on = {k: [t for t, c in sch if c[k][0] == H][0] for k in (0, 1)}
    assert t_on[0] == pytest.approx(0.5e-4 * 0.75) and t_on[1] == pytest.approx(0.5e-4 * 0.5)


@pytest.mark.parametrize("pwm", ["switched", "average"])
def test_dead_time_voltage_error(pwm):
    """Dead time lowers the mean leg voltage by sign(i) t_d f_sw v_dc.

    DC test: duties (0.6, 0.4, 0.4) on a locked R-L load:
    i_a = (0.2 - 2 t_d f_sw) v_dc / (1.5 R).
    """
    R, V, fsw, td = 0.5, 24.0, 10e3, 2e-6

    class Const:
        Ts, delay_samples, f_sw = 1 / fsw, 0, fsw

        def step(self, meas):
            d = [0.6, 0.4, 0.4]
            return center_aligned(d, self.Ts) if pwm == "switched" else [(0.0, [(A, x) for x in d])]
    m = DriveMachine.from_parameters(2, R, 1e-3, 0.0)
    sim = DriveSimulation(m, Const(), Inverter(bus=DCBus(V), dead_time=td), fixed_speed=True, rtol=1e-8)
    r = sim.run(0.03)
    s = r.summary(0.02)
    ia = r.energy  # noqa: F841  (waveform mean below)
    sl = r.window(0.02)
    i_mean = np.trapezoid(r.i[sl, 0], r.t[sl]) / (r.t[sl][-1] - r.t[sl][0])
    assert i_mean == pytest.approx((0.2 - 2 * td * fsw) * V / (1.5 * R), rel=2e-4)
    assert s["i_line_peak_A"] > i_mean


def test_freewheel_diode_demagnetisation_time():
    """Turn-off of a conducting pair: current decays through the diodes against v_dc + 2 V_f.

    2 L di/dt = -(v_dc + 2 V_f) - 2 R i  ->  i(t) = (I0 + I_x) exp(-R t / L) - I_x,
    I_x = (v_dc + 2 V_f)/(2R); conduction stops exactly at the zero crossing.
    """
    R, Ls, V, Vf = 0.2, 3e-4, 12.0, 0.7
    m = DriveMachine.from_parameters(4, R, Ls, 0.0)
    dev = Device(v_d=Vf)

    class OnOff:
        Ts, delay_samples = 1e-3, 0

        def step(self, meas):
            return [(0.0, [(H, 0), (L, 0), (Z, 0)] if meas.t < 2.5e-3 else [(Z, 0)] * 3)]
    sim = DriveSimulation(m, OnOff(), Inverter(device=dev, bus=DCBus(V)), fixed_speed=True, rtol=1e-9)
    r = sim.run(6e-3)
    I0 = V / (2 * R) * (1 - np.exp(-3e-3 * R / Ls))
    Ix = (V + 2 * Vf) / (2 * R)
    t_off = Ls / R * np.log((I0 + Ix) / Ix)
    k = np.nonzero((r.t > 3e-3) & (np.abs(r.i[:, 0]) == 0.0))[0][0]
    assert r.t[k] - 3e-3 == pytest.approx(t_off, rel=1e-7)
    dec = (r.t > 3e-3) & (r.t < 3e-3 + t_off)
    i_an = (I0 + Ix) * np.exp(-(r.t[dec] - 3e-3) * R / Ls) - Ix
    assert np.abs(r.i[dec, 0] - i_an).max() < 1e-6
    assert np.all(r.i[r.t > 3e-3 + t_off + 1e-9] == 0.0)        # stays off, no chatter
    # energy returned to the DC link during freewheeling is negative link power
    assert r.energy[-1, 1] < r.energy[np.searchsorted(r.t, 3e-3), 1]


def test_generator_rectification_onset():
    """All switches off: the diode bridge conducts only when the line-line EMF exceeds v_dc + 2 V_f."""
    p, psi, V, Vf = 4, 0.01, 12.0, 0.6
    m = DriveMachine.from_parameters(p, 0.2, 3e-4, psi)
    ke_ll = np.sqrt(3) * p * psi
    w_on = (V + 2 * Vf) / ke_ll
    for w, conducts in ((0.98 * w_on, False), (1.05 * w_on, True)):
        sim = DriveSimulation(m, FixedLegs([(Z, 0)] * 3, Ts=1e-4), Inverter(device=Device(v_d=Vf), bus=DCBus(V)),
                              omega0=w, fixed_speed=True, rtol=1e-8)
        r = sim.run(0.02)
        assert (np.abs(r.i).max() > 1e-3) == conducts
        if conducts:
            s = r.summary(0.01)
            assert s["P_dc_link_W"] < 0 and s["P_electromagnetic_W"] < 0      # generating into the link
            assert r.u.max() <= V + Vf + 1e-6 and r.u.min() >= -Vf - 1e-6


def test_dc_link_rc_and_power_balance():
    """Source resistance + capacitor: v_dc = v_s - r i_dc in the mean, P_source = P_dc + r i^2."""
    m = DriveMachine.from_parameters(4, 0.1, 1e-4, 0.01, J=2e-5)
    bus = DCBus(24.0, r_source=0.05, capacitance=2e-3)
    c = FOCController(m, 20e3, mode="speed", speed_ref=250.0, i_max=20, pwm="switched", field_weakening=False)
    sim = DriveSimulation(m, c, Inverter(bus=bus), load=Load(torque=0.15))
    r = sim.run(0.12)
    s = r.summary(0.09)
    i_dc = s["P_dc_link_W"] / s["v_dc_mean_V"]
    assert s["v_dc_mean_V"] == pytest.approx(24.0 - 0.05 * i_dc, rel=2e-4)
    assert s["P_source_W"] - s["P_dc_link_W"] == pytest.approx(0.05 * i_dc ** 2, rel=0.05)
    assert s["speed_rpm"] == pytest.approx(250 * 30 / np.pi, rel=1e-3)


def test_braking_pumps_unidirectional_link_and_chopper_clamps():
    """Diode-fed link: braking energy charges the capacitor, 1/2 C dv^2 = energy returned."""
    m = DriveMachine.from_parameters(4, 0.1, 1e-4, 0.01, J=4e-4)
    C = 1e-3

    def run(v_brake):
        bus = DCBus(24.0, r_source=0.05, capacitance=C, regen=False, v_brake=v_brake, r_brake=0.5)
        c = FOCController(m, 20e3, mode="torque", torque_ref=-0.3, i_max=20, pwm="average")
        sim = DriveSimulation(m, c, Inverter(bus=bus), omega0=300.0, rtol=1e-7)
        return sim.run(0.02)
    r = run(None)
    assert r.v_dc.max() > 30.0
    k = int(np.argmax(r.v_dc))
    k0 = np.nonzero(r.v_dc > 24.0 + 1e-6)[0][0]                 # source diode blocks from here on
    dE_cap = 0.5 * C * (r.v_dc[k] ** 2 - r.v_dc[k0] ** 2)
    returned = -(r.energy[k, 1] - r.energy[k0, 1])
    assert dE_cap == pytest.approx(returned, rel=1e-4)
    r2 = run(30.0)
    assert r2.v_dc.max() < 30.0 + 0.5 * 20                      # v_brake + r_brake * i
    assert r2.v_dc.max() < r.v_dc.max()
    assert r2.energy[-1, 8] > 0                                 # brake resistor dissipation


def test_radau_handles_stiff_link_and_matches_explicit():
    """Tiny RC time constant on the link (0.1 us): implicit solver agrees and needs far fewer steps."""
    m = DriveMachine.from_parameters(4, 0.1, 1e-4, 0.01, J=2e-5)
    out = {}
    for method in ("radau5", "dopri5"):
        bus = DCBus(24.0, r_source=1e-3, capacitance=1e-4)
        c = FOCController(m, 20e3, mode="speed", speed_ref=200.0, i_max=20, pwm="average")
        sim = DriveSimulation(m, c, Inverter(bus=bus), load=Load(torque=0.1), method=method, rtol=1e-6)
        r = sim.run(0.02)
        out[method] = (r.omega_m[-1], r.i[-1].copy(), r.stats["rhs"])
    assert out["radau5"][0] == pytest.approx(out["dopri5"][0], rel=1e-5)
    assert np.allclose(out["radau5"][1], out["dopri5"][1], atol=2e-4)
    assert out["radau5"][2] < 0.5 * out["dopri5"][2]
