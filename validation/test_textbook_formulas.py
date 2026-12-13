"""Circuit parameters, losses and operating points against hand calculations
with textbook formulas.  Every expected value is computed here from first
principles, never by calling the function under test."""
from math import pi, sqrt, log, sin
import numpy as np
import pytest

from motorlab.core.materials import (MU0, MAGNETS, STEELS, rho_cu, awg_to_mm, mm_to_awg,
                                     insulated_diameter_mm, steel_from_datasheet)
from motorlab.pmsm.geometry import SPMGeometry
from motorlab.pmsm.machine import SPMMachine, WindingSpec
from motorlab.pmsm.performance import Performance, Drive, Thermal, LossModel, ThermalModel
from motorlab.pmsm.field import slotless_field
from refs.cases import magnet_dict


def outrunner(connection="star", turns=12, paths=1, **kw):
    g = SPMGeometry(slots=12, poles=14, stator_gap_radius=0.025, airgap=0.0007, magnet_thickness=0.0025,
                    stack_length=0.02, tooth_width=0.005, slot_depth=0.010, stator_yoke=0.004,
                    rotor_yoke=0.003, slot_opening=0.002, rotor_type="outer")
    w = WindingSpec(turns_per_coil=turns, wire_diameter=0.5e-3, connection=connection, parallel_paths=paths)
    return SPMMachine(g, w, **kw)


def thin_gap_machine(Qs=36, poles=4, span=None, turns=5):
    """Large radius, thin gap, hair-line slot openings: textbook formulas become exact."""
    g = SPMGeometry(slots=Qs, poles=poles, stator_gap_radius=1.0, airgap=0.0005, magnet_thickness=0.002,
                    stack_length=0.1, tooth_width=0.08, slot_depth=0.05, stator_yoke=0.2, rotor_yoke=0.2,
                    slot_opening=1e-5, magnet_arc_ratio=1.0)
    w = WindingSpec(turns_per_coil=turns, wire_diameter=1e-3, coil_span=span)
    return SPMMachine(g, w, magnet=magnet_dict(1.2, 1.05), saturation=False, n_harm=40)


# ---------------------------------------------------------------------------
# flux linkage and constants
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("Qs,poles,span", [(36, 4, None), (36, 4, 7), (12, 10, None), (24, 4, 5)])
def test_psi_m_textbook_formula(Qs, poles, span):
    """psi_m = k_w N_ph Phi_1,  Phi_1 = (2/pi) B_1 tau_p L = 2 B_1 R L / p
    (Pyrhonen eq. 7.3; Hanselman eq. 4.20 for the fundamental)."""
    m = thin_gap_machine(Qs, poles, span)
    g = m.geom
    B1 = slotless_field(m.R_s_eff, g.R_m, g.R_r, g.p, 1.2, 1.05, 1.0, "radial", 1).Br(m.R_s_eff)[0]
    expect = m.winding.winding_factor() * m.series_turns_per_phase * 2 * B1 * m.R_s_eff * g.stack_length / g.p
    # psi_m now comes from the exact slotted model; with hair-line openings it must
    # still land on the textbook slotless value
    assert m.psi_m() == pytest.approx(expect, rel=1e-4)


def test_terminal_constants_are_mutually_consistent():
    """Kt [N m/A peak] = (sqrt(3)/2) * Ke_LL,peak [V s/rad];  Kv = 60 / (2 pi Ke)."""
    for conn in ("star", "delta"):
        m = outrunner(conn)
        assert m.kt_per_amp_peak() == pytest.approx(sqrt(3) / 2 * m.ke_line_peak(), rel=1e-12)
        assert m.kv_rpm_per_volt() == pytest.approx(60 / (2 * pi * m.ke_line_peak()), rel=1e-12)


def test_star_delta_equivalence():
    """Delta: line EMF = phase EMF (Kv up by sqrt 3), R and L seen per star phase / 3,
    motor constant Km unchanged."""
    s, d = outrunner("star"), outrunner("delta")
    assert d.kv_rpm_per_volt() == pytest.approx(sqrt(3) * s.kv_rpm_per_volt(), rel=1e-12)
    assert d.resistance_star() == pytest.approx(s.resistance_star() / 3, rel=1e-12)
    assert d.inductance_star() == pytest.approx(s.inductance_star() / 3, rel=1e-12)
    ps, pd = s.parameters(), d.parameters()
    assert pd["motor_constant_Nm_per_sqrtW"] == pytest.approx(ps["motor_constant_Nm_per_sqrtW"], rel=1e-12)


def test_parallel_paths_scale_like_turns():
    """2 parallel paths with twice the turns per coil = same Kv, half the resistance."""
    a, b = outrunner(turns=12, paths=1), outrunner(turns=24, paths=2)
    assert b.psi_m() == pytest.approx(a.psi_m(), rel=1e-12)
    assert b.phase_resistance() == pytest.approx(a.phase_resistance() / 2, rel=1e-12)
    assert b.inductances()["L_sync"] == pytest.approx(a.inductances()["L_sync"], rel=1e-12)


def test_mean_torque_equals_kt_times_current_and_six_step_ratio():
    m = outrunner(saturation=False)
    I = 10.0
    sine = m.torque_waveform(I, with_cogging=False)["mean"]
    assert sine == pytest.approx(m.kt_per_amp_peak() * I, rel=1e-6)
    # 120-degree blocks of height I: fundamental amplitude (2 sqrt3/pi) I acts on the
    # fundamental EMF; EMF harmonics 5, 7 add a little (few %).
    six = m.torque_waveform(I, mode="six_step", with_cogging=False)["mean"]
    assert six == pytest.approx(2 * sqrt(3) / pi * sine, rel=0.02)


# ---------------------------------------------------------------------------
# resistance
# ---------------------------------------------------------------------------
def test_copper_properties():
    """IACS annealed copper: 1.7241e-8 ohm m at 20 C, alpha_20 = 0.00393 /K."""
    assert rho_cu(20) == pytest.approx(1.7241e-8, rel=1e-3)
    assert rho_cu(100) / rho_cu(20) == pytest.approx(1 + 0.00393 * 80, rel=1e-9)


def test_phase_resistance_hand_calculation():
    m = outrunner()
    g, w = m.geom, m.wspec
    # tooth coil, double layer: coil width = tooth + half the mean slot width
    R_top = g.R_s - g.tooth_tip_height
    R_bot = R_top - g.slot_depth
    w_mean = 0.5 * ((2 * pi * R_top / 12 - g.tooth_width) + (2 * pi * R_bot / 12 - g.tooth_width))
    coil_w = g.tooth_width + 0.5 * w_mean
    mlt = 2 * g.stack_length + 2 * (0.5 * pi * coil_w + 2 * w.end_extension)
    R = 1.7241e-8 * (4 * 12) * mlt / (pi * (0.5e-3) ** 2 / 4)
    assert m.phase_resistance(20) == pytest.approx(R, rel=1e-3)


def test_awg_definition():
    """ASTM B258: d = 0.127 mm * 92^((36-n)/39).  AWG 10 = 2.588 mm, 20 = 0.8118, 30 = 0.2546."""
    for n, d in ((10, 2.588), (20, 0.8118), (30, 0.2546), (36, 0.127)):
        assert awg_to_mm(n) == pytest.approx(d, rel=5e-4)
        assert mm_to_awg(d) == pytest.approx(n, abs=0.01)


@pytest.mark.parametrize("d,grade2_min,grade2_max", [(0.200, 0.221, 0.239), (0.500, 0.537, 0.566), (1.000, 1.050, 1.093)])
def test_enamelled_wire_overall_diameter_within_iec_60317_grade2(d, grade2_min, grade2_max):
    """IEC 60317-0-1 grade 2: overall diameter between d + min. increase and the max. OD."""
    assert grade2_min <= insulated_diameter_mm(d, 2) <= grade2_max


# ---------------------------------------------------------------------------
# inductance
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("Qs,poles,span", [(36, 4, None), (36, 4, 7), (24, 4, 5)])
def test_magnetising_inductance_textbook(Qs, poles, span):
    """L_m = (3/2)(4/pi) mu0 (k_w N_ph)^2 R L / (pi p^2 g_e) * (pi/2)
           = 6 mu0 R L (k_w N_ph)^2 / (pi p^2 g_e)        (Pyrhonen eq. 3.110, m = 3)."""
    m = thin_gap_machine(Qs, poles, span)
    g = m.geom
    ge = g.airgap * m.carter + g.magnet_thickness / 1.05
    Lm = 6 * MU0 * g.R_s * g.stack_length * (m.winding.winding_factor() * m.series_turns_per_phase) ** 2 \
        / (pi * g.p ** 2 * ge)
    # curvature of the 2.4 mm gap on a 1 m radius: < 0.3 %
    assert m.inductances()["L_gap_fundamental"] == pytest.approx(Lm, rel=3e-3)


def test_air_gap_self_inductance_winding_function():
    """Thin uniform gap: L_aa = (mu0 R L / g) * integral (N(theta) - <N>)^2 dtheta, with N the
    staircase turns function (Lipo, 'Analysis of Synchronous Machines', winding-function method)."""
    m = thin_gap_machine(12, 2, 5, turns=3)
    g = m.geom
    C = m.winding.conductor_matrix()
    ge = g.airgap * m.carter + g.magnet_thickness / 1.05
    N = np.cumsum(C[0]) * 3.0                       # turns function, constant over each tooth
    N -= N.mean()
    Laa = MU0 * g.R_s * g.stack_length / ge * np.sum(N ** 2) * (2 * pi / 12)
    k = MU0 * g.stack_length / pi * 3.0 ** 2
    nu = np.arange(1, 40 * 12 + 1)
    S = m.winding.harmonic_sum(nu)
    L_gap_self = k * float(np.sum(np.abs(S[0]) ** 2 * m._gap_function(nu) * m._slot_opening_factor(nu) ** 2 / nu))
    # series truncated at nu = 480 (tail ~ 1/nu_max) and thin-gap limit: 1 %
    assert L_gap_self == pytest.approx(Laa, rel=0.01)


def test_slot_leakage_permeance():
    """lambda = integral (I(y)/I)^2 / w(y) dy over the slot depth + h_tip/b_o
    (Pyrhonen ch. 4.3; = h/(3 w) for a rectangular slot), L = mu0 L lambda n^2 per slot."""
    from refs.compare import trapezoid_slot_permeance
    assert trapezoid_slot_permeance(0.004, 0.004, 0.012) == pytest.approx(0.012 / (3 * 0.004), rel=1e-9)
    m = outrunner()
    g = m.geom
    C = m.winding.conductor_matrix()
    lam = trapezoid_slot_permeance(g.slot_width_bottom, g.slot_width_top, g.slot_depth) \
        + g.tooth_tip_height / g.slot_opening
    Lss = MU0 * g.stack_length * lam * 12 ** 2 * float(np.sum(C[0] ** 2 - C[0] * C[1]))
    assert m.inductances()["L_slot_sync"] == pytest.approx(Lss, rel=1e-4)


# ---------------------------------------------------------------------------
# dq model and operating points
# ---------------------------------------------------------------------------
def test_dq_power_balance_and_phasor_voltage():
    """Terminal power 3/2 (v_d i_d + v_q i_q) = copper loss + T_em * omega_m, and the
    voltage magnitude equals the phasor result |E + (R + jX) I|."""
    m = outrunner()
    perf = Performance(m, Drive(v_dc=48, i_max=40))
    n = 4000.0
    r = perf.solve(n, i_q=8.0, i_d=-3.0)
    R, L, psi = m.resistance_star(25.0), m.inductance_star(), m.psi_m_star(25.0)
    we = m.p * n * 2 * pi / 60
    I = -3.0 + 8.0j                        # i_d + j i_q
    V = 1j * we * psi + (R + 1j * we * L) * I
    assert r["v_peak_phase_V"] == pytest.approx(abs(V), rel=1e-9)
    P_el = 1.5 * (V * I.conjugate()).real
    assert P_el == pytest.approx(1.5 * R * abs(I) ** 2 + r["torque_em_Nm"] * n * 2 * pi / 60, rel=1e-9)
    assert r["torque_em_Nm"] == pytest.approx(1.5 * m.p * psi * 8.0, rel=1e-9)
    assert r["power_factor"] == pytest.approx(P_el / (1.5 * abs(V) * abs(I)), rel=1e-9)
    # reported input power = shaft power + all losses, and differs from the terminal
    # power only by the AC copper loss that the R-L model does not contain
    ls = r["losses_W"]
    assert r["power_in_W"] == pytest.approx(P_el + ls["copper_ac"], rel=1e-6)
    assert r["power_out_W"] + ls["total"] == pytest.approx(r["power_in_W"], rel=1e-12)


def test_voltage_limits():
    """SVPWM: V_phase,peak = V_dc/sqrt(3).  Six-step: fundamental = 2 V_dc/pi (Mohan, ch. 8)."""
    assert Drive(v_dc=100, modulation=1.0).v_max == pytest.approx(100 / sqrt(3))
    assert Drive(v_dc=100, modulation=1.0, control="six_step").v_max == pytest.approx(200 / pi)


def test_field_weakening_solution_sits_on_the_voltage_circle():
    m = outrunner(paths=2, turns=24)
    perf = Performance(m, Drive(v_dc=24, i_max=30))
    r = perf.solve(3000, torque=0.3)
    assert r["feasible"] and r["i_d_A"] < 0
    assert r["v_peak_phase_V"] == pytest.approx(perf.drive.v_max, rel=1e-6)
    assert r["torque_Nm"] == pytest.approx(0.3, rel=1e-6)
    # no smaller |i_d| satisfies the limit
    vd, vq = perf.voltage(3000, 0.98 * r["i_d_A"], r["i_q_A"], 25.0, 25.0)
    assert sqrt(vd ** 2 + vq ** 2) > perf.drive.v_max


def test_no_load_speed():
    m = outrunner()
    perf = Performance(m, Drive(v_dc=24, modulation=1.0))
    # line-line peak EMF = bus voltage  ->  n0 = Kv * V_dc
    assert perf.no_load_speed(20.0) == pytest.approx(m.kv_rpm_per_volt(20.0) * 24, rel=1e-9)


def test_six_step_rms_current():
    """Block height I_b has fundamental (2 sqrt3/pi) I_b and rms sqrt(2/3) I_b."""
    m = outrunner()
    lm = LossModel(m)
    ipk = 10.0
    out = lm.all(1000, 0.0, ipk, 20.0, 20.0, control="six_step")
    Ib = ipk * pi / (2 * sqrt(3))
    assert out["copper_dc"] == pytest.approx(3 * (Ib * sqrt(2 / 3)) ** 2 * m.resistance_star(20.0), rel=1e-9)
    # numerical cross-check of both factors
    x = np.linspace(0, 2 * pi, 200000, endpoint=False)
    blk = np.where((x % pi > pi / 6) & (x % pi < 5 * pi / 6), np.sign(sin(1) * np.sin(x)), 0.0)
    assert 2 * np.mean(blk * np.sin(x)) == pytest.approx(2 * sqrt(3) / pi, rel=1e-4)
    assert sqrt(np.mean(blk ** 2)) == pytest.approx(sqrt(2 / 3), rel=1e-4)


# ---------------------------------------------------------------------------
# losses
# ---------------------------------------------------------------------------
def test_proximity_loss_hand_calculation():
    """Round wire in a uniform transverse AC field (Sullivan, IEEE TPEL 16(1), 2001, eq. 2;
    Ferreira 1994): P' = pi w^2 B^2 d^4 / (128 rho) per unit length, B = peak."""
    m = outrunner()
    lm = LossModel(m)
    g = m.geom
    I, f, T = 20.0, 1000.0, 20.0
    C = m.winding.conductor_matrix()
    # slot ampere-turn amplitude for balanced sinusoidal currents
    at = 12 * I * np.abs((C * np.exp(-2j * pi * np.arange(3) / 3)[:, None]).sum(axis=0))
    B_top = MU0 * at / g.slot_width_mean
    per_len = pi * (2 * pi * f) ** 2 * (B_top ** 2 / 3) * (0.5e-3) ** 4 / (128 * 1.7241e-8)
    expect = float(per_len.sum()) * (2 * 12) * g.stack_length
    assert lm.copper_ac(I, f, T) == pytest.approx(expect, rel=1e-3)


def test_classical_eddy_coefficient():
    """k_e = pi^2 d^2 / (6 rho density) (Bertotti; Pyrhonen eq. 3.7x): 0.35 mm, 52 uohm cm,
    7650 kg/m3 -> 5.07e-5 W/kg/(Hz T)^2, i.e. 0.285 W/kg at 1.5 T, 50 Hz."""
    s = steel_from_datasheet("x", 0.35, 2.70, 5.2e-7, 7650)
    assert s.k_e == pytest.approx(pi ** 2 * 0.35e-3 ** 2 / (6 * 5.2e-7 * 7650), rel=1e-12)
    assert s.k_e * 50 ** 2 * 1.5 ** 2 == pytest.approx(0.285, abs=2e-3)


@pytest.mark.parametrize("name,p15", [("M270-35A", 2.70), ("M330-35A", 3.30), ("M400-50A", 4.00), ("M800-50A", 8.00)])
def test_steel_grades_meet_en10106_guarantee(name, p15):
    """EN 10106 grade name = max. specific loss in W/kg x 100 at 1.5 T, 50 Hz."""
    assert STEELS[name].loss_density(50, 1.5) == pytest.approx(p15, rel=1e-9)
    assert STEELS[name].thickness == pytest.approx(float(name[-3:-1]) * 1e-5)


@pytest.mark.parametrize("name,p10_max", [("M270-35A", 1.10), ("M330-35A", 1.30), ("M400-50A", 1.70)])
def test_steel_loss_at_1T_50Hz_close_to_en10106(name, p10_max):
    """EN 10106 max. loss at 1.0 T, 50 Hz.  The two-term model (B^2) may sit up to 15 % above."""
    assert STEELS[name].loss_density(50, 1.0) < 1.15 * p10_max


def test_steel_bh_curve_is_monotone_and_saturates():
    for s in STEELS.values():
        B = np.linspace(0, 2.3, 200)
        H = s.H_of_B(B)
        assert np.all(np.diff(H) > 0)
        # differential permeability tends to mu0 beyond the table
        assert (B[-1] - B[-2]) / (H[-1] - H[-2]) == pytest.approx(MU0, rel=1e-6)
    # M270-35A typical: 1.5 T needs roughly 1-2 kA/m... (J at 2500 A/m >= 1.49 T by EN 10106)
    assert STEELS["M270-35A"].H_of_B(1.49) <= 2500


@pytest.mark.parametrize("grade,br_min,br_max,hcj_min_kA", [
    ("N35", 1.17, 1.22, 955), ("N42", 1.28, 1.32, 955), ("N45", 1.32, 1.38, 955), ("N52", 1.43, 1.48, 876),
    ("N42SH", 1.28, 1.32, 1592), ("N38UH", 1.22, 1.25, 1990), ("N35EH", 1.17, 1.22, 2388)])
def test_ndfeb_grades_within_standard_ranges(grade, br_min, br_max, hcj_min_kA):
    """Sintered NdFeB grade tables (GB/T 13560; Arnold, Vacuumschmelze, K&J catalogues)."""
    m = MAGNETS[grade]
    assert br_min <= m.Br_20 <= br_max
    assert m.Hcj_20 >= hcj_min_kA * 1e3
    assert -0.0013 <= m.alpha_Br <= -0.0009
    assert 1.02 <= m.mu_r <= 1.10


def test_magnet_eddy_loss_density_formula():
    """Resistance-limited slab of width w in a uniform field B sin(wt):
    p = w^2 omega^2 B^2 / (24 rho) [W/m^3] (Pyrhonen ch. 9; Bolognani).  Check the
    code's scaling with speed^2 and current^2."""
    m = outrunner()
    lm = LossModel(m)
    base = lm.magnet(3000, 10.0)
    assert lm.magnet(6000, 10.0) == pytest.approx(4 * base, rel=1e-9)
    assert lm.magnet(3000, 20.0) == pytest.approx(4 * base, rel=1e-9)
    assert base > 0


# ---------------------------------------------------------------------------
# thermal network
# ---------------------------------------------------------------------------
def test_thermal_network_energy_balance():
    """All heat reaches ambient through the two ambient resistances."""
    m = outrunner()
    tm = ThermalModel(m, Thermal(ambient=25.0))
    Pcu, Pfe = 30.0, 10.0
    t = tm.solve(Pcu, Pfe)
    q = (t["T_winding"] - 25.0) / tm.R_wa + (t["T_stator"] - 25.0) / tm.R_sa
    assert q == pytest.approx(Pcu + Pfe, rel=1e-9)
    assert t["T_winding"] > t["T_stator"] > 25.0
    assert tm.adiabatic_rise_rate(Pcu) == pytest.approx(Pcu / (m.copper_mass * 385.0), rel=1e-9)


def test_winding_internal_resistance_slab_formula():
    """Uniformly heated slab of half-width b cooled on both faces: mean rise q''' b^2 / (3 k)
    (Incropera, ch. 3).  With P spread over slots * 2b * depth * L this is P b / (3 k A_sides)."""
    m = outrunner()
    cfg = Thermal()
    tm = ThermalModel(m, cfg)
    g = m.geom
    b = g.slot_width_mean / 2
    A_sides = g.slots * 2 * g.slot_depth * g.stack_length
    A_wall = g.slots * (2 * g.slot_depth + g.slot_width_bottom) * g.stack_length
    R = b / (3 * cfg.k_winding * A_sides) + m.wspec.slot_liner / (cfg.k_liner * A_wall) + 1 / (cfg.h_contact * A_wall)
    assert tm.R_ws == pytest.approx(R, rel=1e-9)
