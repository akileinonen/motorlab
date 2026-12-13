"""Slower validation runs: analytic model, the independent polar-grid solver, mesh convergence,
and the less common machine layouts.  Run with ``pytest -m slow`` (they are included by default)."""
import numpy as np
import pytest

from motorlab.fem import MotorFEM, MeshParams, PolarFEM
from fem_helpers import make_machine

pytestmark = pytest.mark.slow

LAYOUTS = {
    "12s10p_inner": dict(),
    "12s14p_outer": dict(poles=14, rotor_type="outer", tooth_width=0.005, stator_gap_radius=0.03,
                         slot_depth=0.01, stator_yoke=0.005, rotor_yoke=0.004),
    "12s8p_single_layer": dict(poles=8, winding=dict(layers=1)),
    "12s10p_open_slot": dict(slot_opening=0.0058),
    "24s4p_distributed": dict(slots=24, poles=4, tooth_width=0.0035, stator_yoke=0.009,
                              rotor_yoke=0.008, slot_opening=0.0015),
    "9s6p_parallel_magnets": dict(slots=9, poles=6, tooth_width=0.008, stator_yoke=0.007,
                                  magnetization="parallel"),
}


@pytest.mark.parametrize("name", list(LAYOUTS))
def test_layouts_against_analytic_model(name):
    kw = dict(LAYOUTS[name])
    m = make_machine(winding=kw.pop("winding", None), **kw)
    fem = MotorFEM(m)
    oc = fem.open_circuit(n_points=36)
    ld = fem.load(10.0, n_points=36)
    assert oc["converged"] and ld["converged"]
    # fundamental PM flux linkage: analytic model (Carter + lumped saturation) within 6 %
    assert oc["psi_1"] == pytest.approx(m.psi_m(), rel=0.06)
    # mean torque: FEM energy balance vs analytic
    assert ld["torque_mean"] == pytest.approx(m.torque_waveform(10.0, with_cogging=False)["mean"], rel=0.07)
    assert ld["torque_mean"] == pytest.approx(ld["torque_dq"], rel=1e-9)
    assert ld["torque_mean_arkkio"] == pytest.approx(ld["torque_mean"], rel=2e-2)
    # torque = 1.5 p psi i_q to within saturation and harmonics
    assert ld["torque_mean"] == pytest.approx(1.5 * m.p * oc["psi_1"] * 10.0, rel=0.05)


def test_unsaturated_inductance_matches_analytic():
    m = make_machine()
    fem = MotorFEM(m, mu_r_iron=5000.0)
    ind = fem.inductances()
    an = m.inductances()
    L_2d = an["L_sync"] - an["L_end"]                   # the 2-D model has no end windings
    assert ind["L_sync"] == pytest.approx(L_2d, rel=0.10)
    assert ind["L_self"] == pytest.approx(an["L_self"] - an["L_end"], rel=0.10)


def test_against_polar_grid_solver():
    """Two independent discretisations (body-fitted + sliding band vs. polar grid with snapped
    geometry).  The body-fitted model is built on the polar solver's snapped dimensions and
    without stacking factor so that both solve the same problem."""
    base = make_machine(slots=9, poles=6, tooth_width=0.008, stator_yoke=0.007)
    pf = PolarFEM(base)
    eff = pf.effective_geometry()
    m = make_machine(slots=9, poles=6, stator_yoke=0.007, tooth_width=float(eff["tooth_width"]),
                     magnet_arc_ratio=float(eff["magnet_arc_ratio"]), slot_opening=float(eff["slot_opening"]))
    fem = MotorFEM(m, stacking=False)
    k = 12
    alpha = k * pf.dth
    cur = fem.phase_currents(alpha, 10.0)
    a, b = pf.solve(k, cur), fem.solve(alpha, cur)
    assert np.allclose(a.flux_linkage, b.flux_linkage, rtol=0.02, atol=2e-4)
    assert b.torque == pytest.approx(a.torque, rel=0.03)
    assert fem.torque_energy(alpha, cur) == pytest.approx(a.torque, rel=0.03)


def test_mesh_convergence_of_machine_quantities():
    """Integral outputs change by well under 1 % when every element length is nearly halved."""
    m = make_machine(slots=9, poles=6, tooth_width=0.008, stator_yoke=0.007)
    res = []
    for refine in (1.0, 1.8):
        fem = MotorFEM(m, MeshParams(refine=refine))
        ld = fem.load(10.0, n_points=72)
        cg = fem.cogging(n_points=12)
        res.append((fem.mesh.n_dof, ld["psi_d"], ld["torque_mean"], cg["peak"], ld["torque_ripple_pp"]))
    (n1, psi1, T1, c1, r1), (n2, psi2, T2, c2, r2) = res
    assert n2 > 2.5 * n1
    assert psi2 == pytest.approx(psi1, rel=3e-3)
    assert T2 == pytest.approx(T1, rel=3e-3)
    assert c2 == pytest.approx(c1, rel=0.05)
    assert r2 == pytest.approx(r1, rel=0.05)


def test_dq_flux_map_and_saturation():
    m = make_machine(slots=9, poles=6, tooth_width=0.008, stator_yoke=0.007)
    fem = MotorFEM(m)
    a = fem.dq_flux(0.0, 10.0, n_avg=4)
    b = fem.dq_flux(0.0, 40.0, n_avg=4)
    assert a["converged"] and b["converged"]
    assert a["torque_dq"] == pytest.approx(a["torque"], rel=0.03)
    # saturation: torque per ampere drops at four times the current
    assert b["torque"] / 40.0 < a["torque"] / 10.0
    # negative d-axis current weakens the d-axis flux
    assert fem.dq_flux(-20.0, 0.0)["psi_d"] < fem.dq_flux(0.0, 0.0)["psi_d"]


def test_report_is_strict_json():
    import json
    m = make_machine(slots=9, poles=6, tooth_width=0.008, stator_yoke=0.007)
    rep = MotorFEM(m).report(i_peak=10.0, speed_rpm=3000.0, n_points=36)
    json.dumps(rep, allow_nan=False)
    assert rep["converged"]
    assert rep["load"]["torque_mean"] == pytest.approx(10.0 * rep["kt_no_load_Nm_per_A_peak"], rel=0.05)
    assert rep["iron_loss"]["total_W"] > 0 and rep["demagnetization"]["safe"]
    assert set(rep) >= {"mesh", "open_circuit", "cogging", "load", "inductances", "iron_loss"}
