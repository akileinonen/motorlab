"""Sliding-band motor model against the exact slotless solution (ideal iron).

In ``slotless_ideal`` mode only the magnet ring and the air gap are meshed and
both iron surfaces are natural boundaries (H_t = 0): exactly the problem
solved in closed form in motorlab.pmsm.field (Zhu & Howe 1993).
"""
import numpy as np
import pytest

from motorlab.fem import MotorFEM, MeshParams
from motorlab.pmsm.field import slotless_field
from fem_helpers import make_machine

CASES = {
    "inner_radial": dict(),
    "inner_parallel": dict(magnetization="parallel"),
    "outer_radial": dict(rotor_type="outer", tooth_width=0.005),
    "full_ring_8p": dict(poles=8, magnet_arc_ratio=1.0),
    "two_pole_parallel": dict(slots=6, poles=2, magnetization="parallel", magnet_arc_ratio=0.8),
}


def _harmonic_errors(m, refine=1.0, alpha=0.0171, symmetry="auto"):
    g = m.geom
    fem = MotorFEM(m, MeshParams(refine=refine), slotless_ideal=True, symmetry=symmetry)
    sol = fem.solve(alpha)
    h = fem.gap_flux_density_harmonics(sol)
    f = slotless_field(g.R_s, g.R_m, g.R_r, g.p, m.magnet.Br(), m.magnet.mu_r,
                       g.magnet_arc_ratio, g.magnetization, 40)
    an = f.Br(h["radius"])
    fe = np.array([h["coef"][k] * np.exp(1j * k * alpha) for k in f.k[:4]])
    return np.abs(fe - an[:4]) / abs(an[0]), sol, fem


@pytest.mark.parametrize("name", list(CASES))
def test_gap_field_harmonics_match_exact_solution(name):
    """Amplitude and phase of the first four field harmonics, rotor at an arbitrary angle."""
    err, sol, _ = _harmonic_errors(make_machine(airgap=0.001, **CASES[name]))
    assert err[0] < 2.5e-3 and np.all(err < 8e-3), err
    # a slotless machine has no torque
    assert abs(sol.torque) < 2e-2 and abs(sol.torque_vw) < 3e-2   # local methods: ~1 % of rated torque


def test_second_order_convergence_for_smooth_solution():
    """The fundamental is an integral quantity of the solution and converges as O(h^2)."""
    m = make_machine(airgap=0.001, poles=8, magnet_arc_ratio=1.0)
    e1 = _harmonic_errors(m, 1.0)[0][0]
    e2 = _harmonic_errors(m, 2.0)[0][0]
    assert e2 < 2e-4
    assert np.log2(e1 / e2) > 1.7, (e1, e2)


def test_sector_models_agree_with_full_model():
    m = make_machine(airgap=0.001)
    psi = []
    for sym in ("antiperiodic", "periodic", "full"):
        fem = MotorFEM(m, slotless_ideal=True, symmetry=sym)
        s = fem.solve(0.0123)
        psi.append(abs(fem.gap_flux_density_harmonics(s)["coef"][m.p]))
    assert psi[0] == pytest.approx(psi[2], rel=1e-4)
    assert psi[1] == pytest.approx(psi[2], rel=1e-4)


@pytest.mark.parametrize("kw,magnet", [
    (dict(poles=8, magnet_arc_ratio=1.0), "N42"),
    (dict(poles=8, magnet_arc_ratio=1.0, rotor_type="outer", tooth_width=0.005), "N42"),
    (dict(magnet_arc_ratio=0.8),
     dict(name="mu1", Br_20=1.2, mu_r=1.0, Hcj_20=9e5, alpha_Br=0.0, beta_Hcj=0.0,
          density=7500.0, resistivity=1.4e-6, T_max=80)),
])
def test_torque_on_current_sheet_matches_lorentz_force(kw, magnet):
    """Surface current K cos(p theta - beta) on the stator bore.  The Lorentz force on the
    sheet gives  T_rotor = -pi L R_s^2 K B_1(R_s) cos(p alpha - beta)  exactly, because the
    sheet's own field exerts no net torque on an isotropic rotor."""
    m = make_machine(airgap=0.001, magnet=magnet, **kw)
    g = m.geom
    fem = MotorFEM(m, slotless_ideal=True, symmetry="full")
    mesh = fem.mesh
    f1 = slotless_field(g.R_s, g.R_m, g.R_r, g.p, m.magnet.Br(), m.magnet.mu_r,
                        g.magnet_arc_ratio, g.magnetization, 40)
    B1 = f1.Br(g.R_s)[0]
    K, beta = 2.0e4, 0.4
    nodes = np.array(mesh.info["surface_nodes_stator"])[:-1]
    theta = mesh.th_s0 + np.arange(len(nodes)) * mesh.ring_pitch
    load = np.zeros(mesh.n_dof)
    np.add.at(load, mesh.dof[nodes], mesh.sign[nodes] * K * np.cos(g.p * theta - beta) * g.R_s * mesh.ring_pitch)
    scale = np.pi * g.stack_length * g.R_s ** 2 * K * B1
    h = fem.ring_pitch

    def coenergy(a):
        sol = fem.solve(a, extra_load=load)
        return fem.n_sec * fem.L * (load @ sol.u) - sol.energy, sol
    for alpha in (0.0, 9 * h, 21.37 * h):
        exact = -scale * np.cos(g.p * alpha - beta)
        (w1, _), (w0, sol), (w2, _) = coenergy(alpha - h), coenergy(alpha), coenergy(alpha + h)
        # energy balance: T = d(co-energy)/d(alpha) at constant current; second-order accurate
        fd = (w2 - w1) / (2 * h)
        fd_exact = exact * np.sinc(g.p * h / np.pi)          # central difference of a sinusoid
        assert abs(fd - fd_exact) < 5e-4 * scale, (alpha, fd, fd_exact)
        # local stress methods are first-order accurate (field singularities at the
        # magnet corners): 1-2 % on the default mesh
        assert abs(sol.torque - exact) < 2e-2 * scale, (alpha, sol.torque, exact)
        assert abs(sol.torque_vw - exact) < 2.5e-2 * scale, (alpha, sol.torque_vw, exact)


def test_local_torque_error_shrinks_with_refinement():
    m = make_machine(airgap=0.001, poles=8, magnet_arc_ratio=1.0)
    g = m.geom
    B1 = slotless_field(g.R_s, g.R_m, g.R_r, g.p, m.magnet.Br(), m.magnet.mu_r, 1.0, "radial", 40).Br(g.R_s)[0]
    K = 2.0e4
    err = []
    for refine in (1.0, 2.0):
        fem = MotorFEM(m, MeshParams(refine=refine), slotless_ideal=True)
        mesh = fem.mesh
        nodes = np.array(mesh.info["surface_nodes_stator"])[:-1]
        theta = mesh.th_s0 + np.arange(len(nodes)) * mesh.ring_pitch
        load = np.zeros(mesh.n_dof)
        ok = mesh.dof[nodes] >= 0
        np.add.at(load, mesh.dof[nodes][ok],
                  (mesh.sign[nodes] * K * np.cos(g.p * theta) * g.R_s * mesh.ring_pitch)[ok])
        exact = -np.pi * g.stack_length * g.R_s ** 2 * K * B1
        err.append(abs(fem.solve(0.0, extra_load=load).torque - exact) / abs(exact))
    assert err[1] < 0.6 * err[0] and err[1] < 8e-3, err
