"""Machine model: identities, textbook limits and scaling laws."""
from math import pi, sqrt

import numpy as np
import pytest

from motorlab import SPMGeometry, SPMMachine, WindingSpec
from motorlab.core.materials import MU0, rho_cu
from core_helpers import make_machine


@pytest.mark.parametrize("kw", [dict(rotor="inner"), dict(rotor="outer", poles=14),
                                dict(rotor="inner", slots=9, poles=8), dict(rotor="inner", magnetization="parallel")])
def test_fundamental_flux_linkage_textbook(kw):
    """psi_m = N_ph k_w * (flux of the fundamental per pole) = N k_w 2 R L B_1 / p."""
    m = make_machine(**kw)
    f = m.field()
    B1 = abs(f.Br(f.R_s)[0])
    expect = m.series_turns_per_phase * m.winding.winding_factor() * 2 * f.R_s * m.geom.stack_length * B1 / m.p
    # exact for the Carter-corrected slotless field ...
    assert abs(m.psi_coefficients_carter()[1][0, 0]) == pytest.approx(expect, rel=1e-12)
    # ... and the exact slotted solution used for psi_m stays within a few percent of it
    assert m.psi_m() == pytest.approx(expect, rel=0.04)


def test_three_phase_symmetry_and_emf_is_derivative(inner):
    a = np.linspace(0, 2 * pi / inner.p, 600, endpoint=False)
    psi = inner.flux_linkage(a)
    n = len(a) // 3
    assert np.allclose(psi[1], np.roll(psi[0], n), atol=1e-9)       # B lags A by 120 deg
    assert np.allclose(psi[2], np.roll(psi[0], -n), atol=1e-9)
    h = 1e-6
    num = (inner.flux_linkage(a + h) - inner.flux_linkage(a - h)) / (2 * h)
    assert np.allclose(num, inner.dpsi_dalpha(a), rtol=1e-6, atol=1e-8)
    # direct integration of B_r between the coil sides of one tooth coil (coil 0: slots 0 -> 1)
    f = inner.field()
    th = np.linspace(0, inner.geom.slot_pitch_angle, 4001)
    B = f.waveform(f.R_s, th, alpha=0.3)
    flux = -np.sum(0.5 * (B[1:] + B[:-1]) * np.diff(th)) * f.R_s * inner.geom.stack_length
    k = f.k
    coef = -inner.geom.stack_length * (1j * f.R_s * f.Br(f.R_s) / k) * (1 - np.exp(1j * k * th[-1]))
    assert (coef * np.exp(-1j * k * 0.3)).real.sum() == pytest.approx(flux, rel=1e-5)


@pytest.mark.parametrize("kw", [dict(rotor="inner"), dict(rotor="outer", poles=14), dict(rotor="inner", slots=9, poles=6)])
def test_mean_torque_equals_dq_formula(kw):
    m = make_machine(**kw)
    tw = m.torque_waveform(10.0, with_cogging=False)
    assert tw["mean"] == pytest.approx(1.5 * m.p * m.psi_m() * 10.0, rel=1e-9)
    # current advance: torque follows cos(gamma)
    t30 = m.torque_waveform(10.0, gamma_deg=30, with_cogging=False)["mean"]
    assert t30 == pytest.approx(tw["mean"] * np.cos(np.deg2rad(30)), rel=1e-9)


def test_six_step_torque_and_ripple(inner):
    """Ideal 120-degree blocks on a (nearly) sinusoidal EMF: mean = sqrt(3)*3/pi E I,
    ripple between cos(30 deg) and 1 of the peak (13.4 % of peak, ~14 % of mean)."""
    m = make_machine(magnet_arc_ratio=0.8)
    sine = m.torque_waveform(10.0, with_cogging=False)["mean"]
    six = m.torque_waveform(10.0, "six_step", with_cogging=False)
    assert six["mean"] / sine == pytest.approx((sqrt(3) * 3 / pi) / 1.5, rel=0.02)
    assert 10 < six["ripple_pct"] < 20


def test_scaling_with_turns_and_parallel_paths():
    m1 = make_machine(slots=12, poles=8, turns_per_coil=10)
    m2 = make_machine(slots=12, poles=8, turns_per_coil=20)
    assert m2.psi_m() / m1.psi_m() == pytest.approx(2)
    assert m2.inductances()["L_sync"] / m1.inductances()["L_sync"] == pytest.approx(4)
    assert m2.phase_resistance() / m1.phase_resistance() == pytest.approx(2)   # same wire, twice the length
    mp = make_machine(slots=12, poles=8, turns_per_coil=20, parallel_paths=2)
    assert mp.psi_m() == pytest.approx(m1.psi_m())
    assert mp.inductances()["L_sync"] == pytest.approx(m1.inductances()["L_sync"])
    assert mp.phase_resistance() == pytest.approx(m1.phase_resistance() / 2)


def test_delta_equals_star_with_sqrt3_turns():
    """A delta winding with sqrt(3) x turns and 1/sqrt(3) x copper area behaves like the star one."""
    star = make_machine(turns_per_coil=20, wire_diameter=0.6e-3, strands=1)
    delta = make_machine(turns_per_coil=20, wire_diameter=0.6e-3, strands=1, connection="delta")
    assert delta.psi_m_star() == pytest.approx(star.psi_m_star() / sqrt(3))
    assert delta.resistance_star() == pytest.approx(star.resistance_star() / 3)
    assert delta.inductance_star() == pytest.approx(star.inductance_star() / 3)
    assert delta.kv_rpm_per_volt() == pytest.approx(star.kv_rpm_per_volt() * sqrt(3))
    # torque per line amp drops by sqrt(3), consistent with power balance
    assert delta.torque_waveform(10, with_cogging=False)["mean"] == pytest.approx(
        star.torque_waveform(10, with_cogging=False)["mean"] / sqrt(3), rel=1e-9)


def test_resistance_from_first_principles(inner):
    w = inner.wspec
    length = inner.winding.coils_per_phase * w.turns_per_coil * inner.mean_turn_length
    area = 2 * pi * (0.5e-3) ** 2 / 4
    assert inner.phase_resistance(20) == pytest.approx(1.724e-8 * length / area, rel=1e-9)
    assert inner.phase_resistance(100) / inner.phase_resistance(20) == pytest.approx(1 + 0.00393 * 80)
    assert inner.mean_turn_length > 2 * inner.geom.stack_length + pi * inner.geom.tooth_width


def test_magnetising_inductance_textbook_thin_gap():
    """Distributed 24s/4p winding, thin gap: L_m = 6 mu0 R L (N kw)^2 / (pi p^2 g_eff)."""
    g = SPMGeometry(slots=24, poles=4, stator_gap_radius=0.2, airgap=0.0005, magnet_thickness=0.0015,
                    stack_length=0.1, tooth_width=0.025, slot_depth=0.03, stator_yoke=0.05,
                    rotor_yoke=0.05, slot_opening=0.002)
    m = SPMMachine(g, WindingSpec(turns_per_coil=5, wire_diameter=1e-3, coil_span=5), saturation=False)
    geff = m.carter * g.airgap + g.magnet_thickness / m.magnet.mu_r
    N = m.series_turns_per_phase * m.winding.winding_factor()
    so = np.sinc(2 * g.slot_opening / (2 * g.R_s) / pi) ** 2
    Lm = 6 * MU0 * g.R_s * g.stack_length * N ** 2 / (pi * 4 * geff) * so
    assert m.inductances()["L_gap_fundamental"] == pytest.approx(Lm, rel=0.01)
    # harmonic (differential) leakage of a q=2, 5/6-pitch winding is small (< 3 % of L_m)
    ind = m.inductances()
    assert 0 < ind["L_gap_total_sync"] / ind["L_gap_fundamental"] - 1 < 0.03


def test_mutual_inductance_ratio_integer_slot():
    """Sinusoidally distributed phases have M = -L/2; a 12s/10p tooth-coil winding is near zero."""
    g = SPMGeometry(slots=36, poles=4, stator_gap_radius=0.1, airgap=0.001, magnet_thickness=0.003,
                    stack_length=0.1, tooth_width=0.009, slot_depth=0.02, stator_yoke=0.03,
                    rotor_yoke=0.03, slot_opening=0.002)
    m = SPMMachine(g, WindingSpec(turns_per_coil=5, wire_diameter=1e-3, coil_span=7), saturation=False)
    nu = np.arange(1, 1441)
    S = m.winding.harmonic_sum(nu)
    w = m._gap_function(nu) * m._slot_opening_factor(nu) ** 2 / nu
    assert np.sum((S[0] * np.conj(S[1])).real * w) / np.sum(np.abs(S[0]) ** 2 * w) == pytest.approx(-0.5, abs=0.03)
    ind = make_machine().inductances()
    assert abs(ind["M_mutual"] / ind["L_self"]) < 0.15


def test_slot_permeance_rectangular_limit():
    """Nearly parallel slot (huge radius): lambda -> d/(3 w) + h_tip/b_o."""
    g = SPMGeometry(slots=600, poles=500, stator_gap_radius=2.0, airgap=0.001, magnet_thickness=0.003,
                    stack_length=0.03, tooth_width=0.0105, slot_depth=0.010, stator_yoke=0.005,
                    rotor_yoke=0.005, slot_opening=0.002)
    m = SPMMachine(g, WindingSpec(turns_per_coil=5, wire_diameter=5e-4), saturation=False)
    expect = g.slot_depth / (3 * g.slot_width_mean) + g.tooth_tip_height / g.slot_opening
    assert m.slot_permeance() == pytest.approx(expect, rel=2e-3)


def test_slot_area_and_fill(inner):
    g = inner.geom
    # numerical area of the slot region between two parallel-sided teeth
    r = np.linspace(g.R_slot_top, g.R_slot_bottom, 20001)
    width = r * (2 * pi / g.slots) - g.tooth_width          # arc approximation of the slot width
    area = np.sum(0.5 * (width[1:] + width[:-1]) * np.diff(r))
    assert g.slot_area == pytest.approx(area, rel=1e-6)
    cu = inner.conductors_per_slot * 2 * pi * (0.5e-3) ** 2 / 4
    assert inner.copper_fill == pytest.approx(cu / g.slot_area)
    assert inner.insulated_fill > inner.copper_fill


def test_tooth_flux_conservation(inner):
    """Sum of the peak-position tooth fluxes over a pole equals the flux per pole; yokes carry half."""
    fl = inner.iron_flux_densities()
    f = inner.field()
    th = np.linspace(-pi / inner.geom.poles, pi / inner.geom.poles, 20001)
    B = f.waveform(f.R_s, th)
    flux_pole = np.sum(0.5 * (B[1:] + B[:-1]) * np.diff(th)) * f.R_s * inner.geom.stack_length
    assert fl["flux_per_pole"] == pytest.approx(flux_pole, rel=1e-4)
    assert fl["B_stator_yoke"] == pytest.approx(
        0.5 * flux_pole / inner.geom.stack_length / (inner.geom.stator_yoke * inner.steel.stacking), rel=1e-4)


def test_saturation_reduces_flux_monotonically():
    wide = make_machine(saturation=True, tooth_width=0.007, tooth_tip_height=0.002)
    thin = make_machine(saturation=True, tooth_width=0.004, tooth_tip_height=0.002)
    assert 0.97 < wide.saturation_factor() <= 1.0
    assert thin.saturation_factor() < wide.saturation_factor() - 0.05
    # thin tips widen the effective slot opening, thick tips do not
    assert make_machine(saturation=True, tooth_tip_height=0.0006).tip_saturation()["slot_opening_eff"] > 0.002
    assert make_machine(saturation=True, tooth_tip_height=0.003).tip_saturation()["slot_opening_eff"] == 0.002
    # hot magnets are weaker
    assert wide.psi_m(100) / wide.psi_m(20) == pytest.approx(1 - 0.0012 * 80, abs=0.01)


def test_cogging_properties(inner):
    NL = inner.winding.cogging_periods_per_rev
    a = np.linspace(0, 2 * pi / NL, 200, endpoint=False)
    T = inner.cogging_torque(a)
    assert abs(T.mean()) < 1e-9 * max(np.abs(T).max(), 1)           # zero mean over a period
    assert np.allclose(inner.cogging_torque(a + 2 * pi / NL), T, atol=1e-12)
    assert np.allclose(inner.cogging_torque(-a), -T, atol=1e-9)        # odd about an aligned position
    # skewing by one cogging period removes it
    sk = make_machine(skew_deg=360 / NL)
    assert sk.cogging_peak() < 1e-6 * inner.cogging_peak() + 1e-12
    # closing the slots removes it
    assert make_machine(slot_opening=0.0003).cogging_peak() < 0.2 * inner.cogging_peak()
    # the old energy estimate has the same sign and period
    Te = inner.cogging_torque(a, method="energy")
    assert np.sign(Te[20]) == np.sign(T[20]) and abs(Te.mean()) < 1e-9


def test_skew_factor_on_emf():
    m0, m1 = make_machine(), make_machine(skew_deg=5.0)
    x = m0.p * np.deg2rad(5.0) / 2
    assert m1.psi_m() / m0.psi_m() == pytest.approx(np.sin(x) / x, rel=1e-9)


def test_demag_check_trends(inner):
    cold, hot = inner.demag_check(20, 20), inner.demag_check(20, 120)
    assert cold["safe"] and cold["margin_T"] > hot["margin_T"]
    assert inner.demag_check(200, 20)["B_magnet_min"] < cold["B_magnet_min"]
    # tooth-coil windings: the peak armature field exceeds the working harmonic alone
    assert 1.1 < cold["B_armature"] / (cold["B_armature_fundamental"]) < 1.6
    # armature field against the textbook thin-gap value B = mu0 * (3/2)(4/pi)(N kw / 2p) I / g
    m = make_machine(stator_gap_radius=0.5, slots=120, poles=20, tooth_width=0.012)
    geff = m.carter * m.geom.airgap + m.geom.magnet_thickness / m.magnet.mu_r
    F = 1.5 * (4 / pi) * m.series_turns_per_phase * m.winding.winding_factor() / (2 * m.p) * 10.0
    assert m.armature_gap_flux_density(10.0) == pytest.approx(MU0 * F / geff, rel=0.01)
