"""Phase-variable electrical model against closed-form results and the dq model."""
import numpy as np
import pytest

from motorlab.drive import (DriveMachine, DriveSimulation, Inverter, DCBus, Load, FixedLegs,
                            VoltageDQ, H, L, Z)
from motorlab.drive.dqmodel import DQModel


def test_rl_step_star_exact():
    """Locked rotor, a high / b,c low: i_a = V/(1.5R) (1 - exp(-R t / L_s))."""
    R, Ls, V = 0.2, 3e-4, 12.0
    m = DriveMachine.from_parameters(4, R, Ls, 0.0)
    sim = DriveSimulation(m, FixedLegs([(H, 0), (L, 0), (L, 0)]), Inverter(bus=DCBus(V)),
                          fixed_speed=True, rtol=1e-9)
    r = sim.run(5e-3)
    ia = V / (1.5 * R) * (1 - np.exp(-r.t * R / Ls))
    assert np.abs(r.i[:, 0] - ia).max() < 1e-7
    assert np.abs(r.i.sum(axis=1)).max() < 1e-12            # isolated star point
    assert np.allclose(r.i[:, 1], r.i[:, 2])


def test_rl_step_two_phase_with_floating_leg():
    """a high, b low, c off: series circuit 2R, 2L_s; the floating terminal sits at V/2."""
    R, Ls, V = 0.2, 3e-4, 12.0
    m = DriveMachine.from_parameters(4, R, Ls, 0.0)
    sim = DriveSimulation(m, FixedLegs([(H, 0), (L, 0), (Z, 0)]), Inverter(bus=DCBus(V)),
                          fixed_speed=True, rtol=1e-9)
    r = sim.run(5e-3)
    ia = V / (2 * R) * (1 - np.exp(-r.t * R / Ls))
    assert np.abs(r.i[:, 0] - ia).max() < 1e-7
    assert np.abs(r.i[:, 2]).max() < 1e-13
    assert np.allclose(r.u[5:, 2], V / 2, atol=1e-9)


def test_rl_step_delta_exact():
    """Delta, a high / b,c low: windings ab and ca carry V/R (1-exp(-R t/L)), bc nothing.

    With L_ab-self = (2 L_s + L_0)/3 and mutual (L_0 - L_s)/3 the driven pair
    (j_ab = -j_ca = j) sees L_s per winding:  L_s dj/dt + R j = V.
    """
    R, Ls, V = 0.3, 6e-4, 10.0
    m = DriveMachine.from_parameters(2, R, Ls, 0.0, L0=2e-4, connection="delta")
    sim = DriveSimulation(m, FixedLegs([(H, 0), (L, 0), (L, 0)]), Inverter(bus=DCBus(V)),
                          fixed_speed=True, rtol=1e-9)
    r = sim.run(1e-2)
    j = V / R * (1 - np.exp(-r.t * R / Ls))
    assert np.abs(r.j[:, 0] - j).max() < 1e-7
    assert np.abs(r.j[:, 2] + j).max() < 1e-7
    assert np.abs(r.j[:, 1]).max() < 1e-9
    assert np.abs(r.i[:, 0] - 2 * j).max() < 2e-7           # line current = j_ab - j_ca


@pytest.mark.parametrize("conn", ["star", "delta"])
def test_sinusoidal_steady_state_phasor(conn):
    """Fixed speed, constant (v_d, v_q): currents and torque equal the phasor solution."""
    m = DriveMachine.from_parameters(4, 0.2, Ld=3e-4, Lq=5e-4, psi_m=0.01, connection=conn)
    dq = DQModel(m)
    w, vd, vq = 200.0, -1.0, 5.0
    Ts = 1e-5
    c = VoltageDQ(vd, vq, Ts=Ts)
    c.p = m.p
    sim = DriveSimulation(m, c, Inverter(bus=DCBus(24.0)), omega0=w, fixed_speed=True, rtol=1e-8)
    r = sim.run(0.04)
    i_d, i_q = r.dq_currents()
    id0, iq0 = dq.steady_currents(w, vd, vq)
    # the voltage is held over Ts = 10 us while the rotor turns 0.46 deg: an O((w_e Ts)^2)
    # effect on the ripple: 7e-6 of |i| for star (3e-5 at Ts = 20 us, i.e. ~Ts^2), 3e-5 for delta
    tol = 5e-5 * np.hypot(id0, iq0)
    assert abs(i_d[-1] - id0) < tol and abs(i_q[-1] - iq0) < tol
    assert r.torque[-1] == pytest.approx(dq.torque_fund(i_d[-1], i_q[-1]), rel=1e-9)
    s = r.summary(r.t[-1] - 2 * np.pi / (m.p * w))
    assert s["P_copper_W"] == pytest.approx(1.5 * m.star["R"] * (id0 ** 2 + iq0 ** 2), rel=1e-4)


@pytest.mark.parametrize("conn", ["star", "delta"])
def test_phase_variable_equals_dq_model_with_harmonics(conn):
    """Free acceleration with EMF harmonics, saliency, cogging: abc and dq formulations agree."""
    m = DriveMachine.from_parameters(3, 0.3, Ld=4e-4, Lq=7e-4, psi_m=0.02,
                                     emf={5: 0.06, 7: 0.03, 11: 0.01}, J=5e-5, connection=conn,
                                     cog_m=[18], cog_c=[0.004j])
    dq = DQModel(m)
    vd, vq = -2.0, 6.0
    ld = Load(torque=0.02, viscous=1e-5)
    c = VoltageDQ(vd, vq, Ts=1e-5)
    c.p = m.p
    sim = DriveSimulation(m, c, Inverter(bus=DCBus(48.0)), load=ld, rtol=1e-9)
    r = sim.run(0.02)
    t, y = dq.simulate((vd, vq), 0.02, y0=(0, 0, 0, m.star["angle_offset"]), load=ld,
                       rtol=1e-10, method="dopri5")
    i_d, i_q = r.dq_currents()
    # the only difference is the 10 us voltage hold in the sampled simulation
    assert i_d[-1] == pytest.approx(y[-1, 0], rel=2e-4)
    assert i_q[-1] == pytest.approx(y[-1, 1], rel=2e-3)
    assert r.omega_m[-1] == pytest.approx(y[-1, 2], rel=1e-5)
    if conn == "delta":
        assert np.abs(r.j.mean(axis=1)).max() < 1e-10       # no triplen EMF -> no circulating current


def test_delta_circulating_current_from_third_harmonic():
    """Open-circuit delta at speed: 3rd-harmonic EMF drives i0 = -E3 / (R + j 3 w L0)."""
    R, L0, psi, a3, p, w = 0.3, 2e-4, 0.02, 0.1, 3, 150.0
    m = DriveMachine.from_parameters(p, R, 6e-4, psi, L0=L0, emf={3: a3}, connection="delta")
    sim = DriveSimulation(m, FixedLegs([(Z, 0)] * 3), Inverter(bus=DCBus(1000.0)), omega0=w,
                          fixed_speed=True, rtol=1e-9)
    r = sim.run(0.05)
    we = p * w
    E3 = we * psi * a3                                        # peak 3rd-harmonic winding EMF
    I0 = E3 / np.hypot(R, 3 * we * L0)
    s = r.window(0.03)
    i0 = r.j[s].mean(axis=1)
    assert np.abs(r.i).max() < 1e-9                           # nothing leaves the terminals
    assert i0.max() == pytest.approx(I0, rel=1e-4)
    assert np.abs(r.j[s] - i0[:, None]).max() < 1e-9
    # the loss it causes: 3 R I0^2 / 2, supplied mechanically (drag torque)
    sm = r.summary(0.05 - 2 * np.pi / (3 * we) * 5)
    assert sm["P_copper_W"] == pytest.approx(1.5 * R * I0 ** 2, rel=1e-3)
    assert sm["P_electromagnetic_W"] == pytest.approx(-1.5 * R * I0 ** 2, rel=1e-2)   # window not an exact period


@pytest.mark.parametrize("conn", ["star", "delta"])
def test_energy_balance(conn):
    """Electrical: E_term = E_cu + dW_mag + E_em.  Mechanical: E_em + E_cog = dKE + E_load + E_fric."""
    m = DriveMachine.from_parameters(3, 0.3, Ld=4e-4, Lq=7e-4, psi_m=0.02,
                                     emf={3: 0.08, 5: 0.06, 7: 0.03}, J=5e-5, B=2e-5,
                                     connection=conn, cog_m=[18], cog_c=[0.004j])
    c = VoltageDQ(-2.0, 6.0, Ts=5e-5, pwm="switched")
    c.p = m.p
    sim = DriveSimulation(m, c, Inverter(bus=DCBus(48.0)), load=Load(torque=0.02, fan=1e-7), rtol=1e-8)
    r = sim.run(0.01)
    E = dict(zip(("source", "dc", "term", "cu", "em", "load", "fric", "sw", "brake"), r.energy[-1]))
    W = r.magnetic_energy()[-1]
    KE = 0.5 * r.J * r.omega_m[-1] ** 2
    cog = (m.cog_c / (1j * m.cog_m) * (np.exp(1j * m.cog_m * r.theta_m[-1]) - 1)).real.sum()
    assert E["term"] > 0.5
    assert abs(E["term"] - (E["cu"] + W + E["em"])) < 2e-7 * E["term"]
    assert abs(E["em"] + cog - (KE + E["load"] + E["fric"])) < 2e-7 * E["term"]
    assert E["dc"] == pytest.approx(E["term"], rel=1e-12)     # ideal switches are lossless
