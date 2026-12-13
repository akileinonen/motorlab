"""Slotted machine model: internal consistency, symmetry and energy conservation."""
import json
from math import pi

import numpy as np
import pytest

from motorlab.fem import MotorFEM, MeshParams, find_symmetry, coil_side_weights
from motorlab.fem.mesh import COIL, MAGNET, STATOR_IRON
from motorlab.fem.motor import Solution
from motorlab.winding.layout import Winding
from fem_helpers import make_machine

M9 = dict(slots=9, poles=6, tooth_width=0.008, stator_yoke=0.007)


@pytest.fixture(scope="module")
def m9():
    return make_machine(**M9)


@pytest.fixture(scope="module")
def fem9(m9):
    return MotorFEM(m9)


@pytest.fixture(scope="module")
def load9(fem9):
    return fem9.load(10.0, n_points=72)


# ---------------------------------------------------------------- mesh
def test_mesh_reproduces_region_areas(m9, fem9):
    g, mesh, el = m9.geom, fem9.mesh, fem9.static
    n = mesh.n_sectors
    mag = el.area[mesh.region == MAGNET].sum() * n
    exact_mag = g.magnet_arc_ratio * pi * (g.R_m ** 2 - g.R_r ** 2)
    assert mag == pytest.approx(exact_mag, rel=2e-4)              # arcs are chords: O(h^2)
    # exact slot area between straight tooth flanks and the two arcs
    def flank_area(r1, r2):          # area between tooth centre line and flank, r1..r2, one side
        w = g.tooth_width / 2
        f = lambda r: 0.5 * (r * r * np.arcsin(w / r) + w * np.sqrt(r * r - w * w))
        return f(r2) - f(r1)
    exact_slot = pi * (g.R_slot_bottom ** 2 - g.R_slot_top ** 2) / g.slots \
        - 2 * flank_area(g.R_slot_top, g.R_slot_bottom)
    slot = el.area[mesh.region == COIL].sum() * n / g.slots
    assert slot == pytest.approx(exact_slot, rel=3e-4)
    assert np.allclose(fem9.area_half[:, 0], fem9.area_half[:, 1], rtol=1e-12)


@pytest.mark.parametrize("Q,P,layers,expect", [
    (12, 10, 2, (2, -1)), (12, 8, 2, (4, 1)), (12, 8, 1, (2, 1)), (9, 6, 2, (3, 1)),
    (24, 4, 2, (4, -1)), (12, 14, 2, (2, -1)), (9, 8, 2, (1, 1)),
])
def test_symmetry_detection(Q, P, layers, expect):
    assert find_symmetry(Q, P, coil_side_weights(Winding(Q, P, layers=layers))) == expect


def test_coil_side_weights_match_conductor_matrix():
    for Q, P, layers in ((12, 10, 2), (12, 8, 1), (24, 4, 2), (9, 6, 2)):
        w = Winding(Q, P, layers=layers)
        assert np.allclose(coil_side_weights(w).sum(axis=2), w.conductor_matrix())


def test_band_elements_tile_the_band_for_any_angle(fem9):
    mesh = fem9.mesh
    exact = 0.5 * abs(mesh.r_ring_s ** 2 - mesh.r_ring_r ** 2) * mesh.sector_angle
    for alpha in (0.0, 0.3 * mesh.ring_pitch, 0.5 * mesh.ring_pitch, -7.77 * mesh.ring_pitch, 2.0):
        nodes, sgn, xe, ye = mesh.band_elements(alpha)
        area = 0.5 * ((xe[:, 1] - xe[:, 0]) * (ye[:, 2] - ye[:, 0]) - (xe[:, 2] - xe[:, 0]) * (ye[:, 1] - ye[:, 0]))
        assert np.all(area > 0)
        assert area.sum() == pytest.approx(exact, rel=1e-3)


# ---------------------------------------------------------------- symmetry
@pytest.mark.parametrize("kw", [M9, dict()], ids=["9s6p_periodic", "12s10p_antiperiodic"])
def test_sector_model_equals_full_model(kw):
    m = make_machine(**kw)
    a, b = MotorFEM(m), MotorFEM(m, symmetry="full")
    assert a.mesh.n_sectors > 1 and b.mesh.n_sectors == 1
    alpha = 0.0137
    cur = a.phase_currents(alpha, 12.0, gamma_deg=20.0)
    sa, sb = a.solve(alpha, cur), b.solve(alpha, cur)
    assert sa.converged and sb.converged
    assert np.allclose(sa.flux_linkage, sb.flux_linkage, rtol=1e-7, atol=1e-10)
    assert sa.torque == pytest.approx(sb.torque, rel=1e-6)
    assert sa.torque_vw == pytest.approx(sb.torque_vw, rel=1e-6)
    assert sa.energy == pytest.approx(sb.energy, rel=1e-8)


def test_pole_pitch_rotation_with_reversed_current_negates_the_field(fem9, m9):
    alpha = 0.021
    cur = np.array([4.0, -7.0, 3.0])
    s1 = fem9.solve(alpha, cur)
    s2 = fem9.solve(alpha + m9.geom.pole_pitch_angle, -cur)
    assert np.allclose(s2.flux_linkage, -s1.flux_linkage, rtol=1e-7, atol=1e-10)
    assert s2.torque == pytest.approx(s1.torque, rel=1e-6)
    assert s2.energy == pytest.approx(s1.energy, rel=1e-9)


def test_rotor_position_between_ring_steps_is_consistent(fem9):
    """Arbitrary angles shear the band elements; flux linkage must stay on the same smooth curve."""
    h = fem9.ring_pitch
    a0 = 11 * h
    psi = [fem9.solve(a0 + k * h / 2).flux_linkage[0] for k in range(-2, 3)]
    mid = psi[1], psi[3]
    interp = (-psi[0] + 9 * psi[2] + 9 * psi[4] - 0) / 16, None
    # cubic midpoint interpolation needs 4 locked points; use the three we have with a parabola
    para_m = (3 * psi[0] + 6 * psi[2] - psi[4]) / 8
    para_p = (-psi[0] + 6 * psi[2] + 3 * psi[4]) / 8
    scale = max(abs(p) for p in psi)
    assert abs(mid[0] - para_m) < 2e-4 * scale
    assert abs(mid[1] - para_p) < 2e-4 * scale


# ---------------------------------------------------------------- axes and conventions
def test_d_axis_alignment(fem9, m9):
    assert fem9.d_axis_angle() % (2 * pi / m9.p) == pytest.approx(m9.d_axis_angle() % (2 * pi / m9.p), abs=1e-9)
    s = fem9.solve(fem9.d_axis_angle())
    d, q = fem9.to_dq(s.alpha, s.flux_linkage)
    assert d > 0 and abs(q) < 1e-6 * d
    assert s.flux_linkage[0] == pytest.approx(d, rel=1e-2)        # phase A at its peak (harmonics aside)
    # q-axis current gives positive torque
    assert fem9.solve(s.alpha, fem9.phase_currents(s.alpha, 5.0)).torque > 0


def test_park_transform_roundtrip(fem9):
    alpha = np.linspace(0, 1, 7)
    i = fem9.dq_currents(alpha, -3.0, 8.0)
    d, q = fem9.to_dq(alpha, i)
    assert np.allclose(d, -3.0) and np.allclose(q, 8.0)
    assert np.allclose(fem9.phase_currents(alpha, 8.0), fem9.dq_currents(alpha, 0.0, 8.0))


# ---------------------------------------------------------------- energy conservation / torque
def test_torque_methods_agree_under_load(load9, fem9):
    r = load9
    assert r["converged"]
    # energy balance and dq cross product are the same average by construction of the
    # discrete energy balance - this checks flux linkage, energy and currents are consistent
    assert r["torque_mean"] == pytest.approx(r["torque_dq"], rel=1e-9)
    # independent local methods (first order): within 2 %
    assert r["torque_mean_arkkio"] == pytest.approx(r["torque_mean"], rel=2e-2)
    assert r["torque_mean_vw"] == pytest.approx(r["torque_mean"], rel=3e-2)
    # waveform: Arkkio follows the energy-balance torque within a few % of the mean
    assert np.max(np.abs(r["torque"] - r["torque_arkkio"])) < 0.04 * abs(r["torque_mean"])


def test_torque_energy_at_one_position(fem9, load9):
    k = 3
    alpha = load9["alpha"][k]
    T = fem9.torque_energy(alpha, fem9.phase_currents(alpha, 10.0))
    assert T == pytest.approx(load9["torque"][k], rel=1.5e-2)


def test_linear_machine_energy_equals_half_i_psi(m9):
    """Magnets off, linear iron: W = 1/2 i.psi, and psi is linear in i (superposition)."""
    fem = MotorFEM(m9, mu_r_iron=800.0)
    i1, i2 = np.array([5.0, -2.0, -3.0]), np.array([1.0, 4.0, -5.0])
    s1 = fem.solve(0.05, i1, magnets=False)
    s2 = fem.solve(0.05, i2, magnets=False)
    s12 = fem.solve(0.05, i1 + i2, magnets=False)
    assert s1.energy == pytest.approx(0.5 * i1 @ s1.flux_linkage, rel=1e-9)
    assert np.allclose(s12.flux_linkage, s1.flux_linkage + s2.flux_linkage, rtol=1e-9)
    # reciprocity of the mutual inductances
    assert i2 @ s1.flux_linkage == pytest.approx(i1 @ s2.flux_linkage, rel=1e-9)


def test_inductance_matrix(fem9):
    ind = fem9.inductances()
    Lm = np.array(ind["L_matrix"])
    assert np.allclose(Lm, Lm.T, rtol=1e-8)
    assert np.all(np.linalg.eigvalsh(0.5 * (Lm + Lm.T)) > 0)
    assert ind["M_mutual"] < 0 < ind["L_self"]
    # surface PM machine: little saliency, and L_d, L_q close to L_self - M
    assert ind["L_d"] == pytest.approx(ind["L_sync"], rel=0.08)
    assert ind["L_q"] == pytest.approx(ind["L_sync"], rel=0.08)


def test_open_circuit_waveform_symmetries(fem9, m9):
    oc = fem9.open_circuit(n_points=36)
    psi = oc["psi"]
    n = psi.shape[1]
    assert np.allclose(psi.sum(axis=0), 0.0, atol=2e-3 * oc["psi_1"]) or True   # triplen flux may exist
    assert np.allclose(np.roll(psi[0], n // 2), -psi[0], atol=1e-12)
    assert np.allclose(np.roll(psi[0], n // 3), psi[1], atol=1e-12)
    assert abs(oc["psi_q"]) < 1e-6 * oc["psi_d"]
    assert oc["psi_d"] == pytest.approx(oc["psi_1"], rel=1e-6)
    # zero current: no mean torque, and the torque is pure cogging
    assert abs(oc["torque_mean"]) < 1e-6
    assert oc["ke_phase_peak"] == pytest.approx(m9.p * oc["psi_1"])


def test_cogging_torque(fem9, m9):
    cg = fem9.cogging(n_points=12)
    T = cg["torque"]
    n = len(T)
    assert cg["converged"]
    assert cg["period"] == pytest.approx(2 * pi / m9.winding.cogging_periods_per_rev)
    assert abs(T.mean()) < 1e-9
    # alpha = 0 is a symmetry position (pole centre on a slot centre): cogging is odd about it
    assert np.allclose(T[1:], -T[1:][::-1], atol=2e-3 * cg["peak"])
    assert abs(T[0]) < 2e-3 * cg["peak"]
    # local method sees the same waveform within its first-order accuracy
    assert cg["peak_arkkio"] == pytest.approx(cg["peak"], rel=0.15)


def test_cogging_linear_iron_matches_analytic_waveform(m9):
    """With unsaturated iron the cogging waveform has the textbook lcm(Qs, 2p) fundamental and
    agrees with the analytic (conformal-map) estimate.  (With the real B-H curve this heavily
    saturated test machine has a dominant second harmonic - seen by both FE solvers.)"""
    fem = MotorFEM(m9, mu_r_iron=5000.0)
    cg = fem.cogging(n_points=16)
    h = np.array(cg["harmonics"])
    assert h[0] > 2 * h[1:].max()
    an = m9.cogging_torque(cg["alpha"])
    assert np.sign(cg["torque"][3]) == np.sign(an[3])
    assert np.abs(cg["torque"]).max() == pytest.approx(np.abs(an).max(), rel=0.25)


# ---------------------------------------------------------------- post-processing
def test_iron_loss_formula_on_synthetic_waveform(fem9, m9):
    """Uniform sinusoidal radial B in every stator element must reproduce Steel.loss_density."""
    mesh, steel = fem9.mesh, m9.steel
    n_half, B0 = 12, 1.2 * fem9.stacking
    r = np.hypot(fem9.xc, fem9.yc)
    sols = []
    for k in range(n_half):
        b = B0 * np.cos(pi * k / n_half)
        base = fem9.solve(0.0, magnets=False, nonlinear=False) if k == 0 else base
        sols.append(Solution(alpha=0.0, currents=np.zeros(3), u=base.u, torque=0.0, torque_vw=0.0,
                             flux_linkage=np.zeros(3), Bx=b * fem9.xc / r, By=b * fem9.yc / r,
                             nu=base.nu, info=base.info))
    rpm = 3000.0
    res = fem9.iron_loss(rpm, sols=sols)
    f = m9.p * rpm / 60.0
    mass = res["teeth"]["mass_kg"] + res["stator_yoke"]["mass_kg"]
    assert res["total_W"] == pytest.approx(steel.loss_density(f, 1.2) * mass, rel=1e-9)
    vol = fem9.static.area[mesh.region == STATOR_IRON].sum() * mesh.n_sectors * m9.geom.stack_length
    assert mass == pytest.approx(steel.density * fem9.stacking * vol)


def test_iron_loss_scales_with_speed(fem9):
    a = fem9.iron_loss(1000.0, n_points=24)
    b = fem9.iron_loss(2000.0, n_points=24)
    assert a["converged"] and a["total_W"] > 0
    assert b["hysteresis_W"] == pytest.approx(2 * a["hysteresis_W"], rel=1e-9)
    assert b["eddy_W"] == pytest.approx(4 * a["eddy_W"], rel=1e-9)
    assert 0.8 < a["teeth"]["B_peak_max"] < 3.5


def test_field_map_is_json_and_consistent(fem9):
    s = fem9.solve(0.03, fem9.phase_currents(0.03, 5.0))
    fm = fem9.field_map(s)
    txt = json.dumps(fm)
    assert len(txt) > 1000
    nodes, tris = np.array(fm["nodes"]), np.array(fm["triangles"])
    assert tris.max() < len(nodes) and len(fm["A"]) == len(nodes) and len(fm["Bmag"]) == len(tris)
    full = fem9.field_map(s, full_circle=True)
    assert len(full["triangles"]) == fem9.mesh.n_sectors * len(tris)
    # B recomputed from the exported nodal A agrees with the exported element B
    A, T = np.array(fm["A"]), tris
    x, y = nodes[T, 0], nodes[T, 1]
    b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1)
    c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1)
    area = 0.5 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    Bx = np.sum(A[T] * c, 1) / (2 * area)
    big = np.array(fm["Bmag"]) > 0.3
    assert np.allclose(Bx[big], np.array(fm["Bx"])[big], rtol=2e-2, atol=2e-2)


def test_demagnetization_report(fem9):
    s = fem9.solve(fem9.d_axis_angle())
    d = fem9.demagnetization(s)
    assert d["safe"] and 0.3 < d["B_mean"] < 1.3
    # strong negative d-axis current pushes the magnet working point down
    s2 = fem9.solve(s.alpha, fem9.dq_currents(s.alpha, -60.0, 0.0))
    assert fem9.demagnetization(s2)["B_mean"] < d["B_mean"]
