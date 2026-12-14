"""Validation of the 3-D solver against exact solutions, the 2-D solver and its own identities."""
import dataclasses
import json

import numpy as np
import pytest
from scipy.special import iv, kv

from fem_helpers import make_machine
from motorlab.fem import MotorFEM, MeshParams
from motorlab.fem3d import MotorFEM3D, AxialMesh
from motorlab.pmsm.field import slotless_field
from ref_slotless3d import radial_mode, stator_flux_density_modes
from ref_biot_savart import winding_field

FAST = MeshParams.fast()


# ---------------------------------------------------------------------------
# exact 3-D solution: magnet ring of finite length between ideal iron cylinders
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("radii", [(0.0213, 0.0243, 0.025), (0.0287, 0.0257, 0.025)])
def test_reference_series(radii):
    """The reference itself: k = 0 is the published 2-D solution, k > 0 has the Bessel form in air."""
    Rr, Rm, Rs = radii
    f = slotless_field(Rs, Rm, Rr, 5, 1.3, 1.0, 0.85)
    b = stator_flux_density_modes(Rr, Rm, Rs, 5, 1.3, 0.85, 1.0, 1.0, n_list=(1, 3, 5), m_max=0)
    assert np.allclose([b[n][0] for n in (1, 3, 5)], f.Br(Rs)[:3], rtol=1e-8)
    k, nu = np.pi / 0.02, 5
    _, _, r2, R2, dR = radial_mode(Rr, Rm, Rs, nu, k, 1e6)
    form = iv(nu, k * r2) * kv(nu, k * Rs) - kv(nu, k * r2) * iv(nu, k * Rs)
    ratio = R2[1:] / form[1:]
    assert np.ptp(ratio) < 1e-8 * abs(ratio.mean())
    assert abs(radial_mode(Rr, Rm, Rs, nu, k, 1e6, n=24)[4] / dR - 1) < 1e-9


def _surface_modes(f, sol, m_list):
    """FE flux through the stator surface weighted with cos(p theta) cos(k_m z).

    The consistent nodal flux  q_i = int B . grad N_i dV = int N_i B.n dS  is used, so the
    result is  int B_n I_h[cos(p theta) cos(k_m z)] dS  without any post-processing error.
    """
    M, m2, g = f.mesh, f.mesh2, f.geom
    q = np.zeros((m2.n_nodes, M.nlev))
    np.add.at(q, (M.t_node, M.t_lev), f.static.vol[:, None] * np.einsum("tid,td->ti", f.static.G, sol.Bv))
    surf = np.flatnonzero(np.abs(np.hypot(m2.x, m2.y) - g.R_s) < 1e-9)
    th = np.arctan2(m2.y[surf], m2.x[surf])
    Z = M.z[-1]
    return np.array([g.sgn * np.sum(q[surf] * np.cos(f.p * th)[:, None] * np.cos(m * np.pi * M.z / Z)[None, :])
                     for m in m_list])


def _surface_modes_exact(f, b, m_list):
    """The same functional of the exact field  B_r = sum_j b_j cos(p theta) cos(k_j z)."""
    M, m2, g = f.mesh, f.mesh2, f.geom
    Z, z = M.z[-1], M.z
    x, w = np.polynomial.legendre.leggauss(12)
    zq = 0.5 * (z[:-1] + z[1:])[:, None] + 0.5 * np.diff(z)[:, None] * x[None, :]
    wq = 0.5 * np.diff(z)[:, None] * w[None, :]
    prof = sum(bj * np.cos(j * np.pi * zq / Z) for j, bj in enumerate(b))
    t = (zq - z[:-1, None]) / np.diff(z)[:, None]
    out = []
    for m in m_list:
        wn = np.cos(m * np.pi * z / Z)
        W = wn[:-1, None] * (1 - t) + wn[1:, None] * t                    # interpolant of the weight
        out.append(g.R_s * m2.sector_angle / 2 * np.sinc(f.p * m2.ring_pitch / (2 * np.pi)) ** 2 * np.sum(prof * W * wq))
    return np.array(out)


@pytest.mark.parametrize("rotor", ["inner", "outer"])
def test_finite_length_magnet_ring(rotor):
    """Axial modes 0..5 of the stator-surface flux of a 20 mm magnet ring in a 50 mm cavity."""
    m = make_machine(rotor_type=rotor, tooth_width=0.005)
    m.magnet = dataclasses.replace(m.magnet, mu_r=1.0)
    g = m.geom
    zm, Z = 0.010, 0.025
    b = stator_flux_density_modes(g.R_r, g.R_m, g.R_s, g.p, m.magnet.Br(20.0), g.magnet_arc_ratio,
                                  zm, Z, m_max=200)[1]
    assert abs(b[-5:]).max() < 1e-8 * abs(b[0])                           # series converged
    assert abs(b[1]) > abs(b[0])                                          # strongly three-dimensional
    errs = []
    for mp, ax in ((FAST, AxialMesh()), (MeshParams(refine=2), AxialMesh(refine=4))):
        f = MotorFEM3D(m, mp, ax, slotless_ideal=True, magnet_overhang=zm - g.stack_length / 2, z_top=Z)
        s = f.solve(0.0)
        F, A = _surface_modes(f, s, range(6)), _surface_modes_exact(f, b, range(6))
        errs.append(np.abs(F - A) / abs(A[0]))
    assert errs[0][:4].max() < 1.5e-3            # 8 levels: axial wavelengths down to 17 mm
    assert errs[1].max() < 5e-4                  # 18 levels: all six modes, down to 10 mm
    assert errs[1][:4].max() < 0.35 * errs[0][:4].max()


# ---------------------------------------------------------------------------
# the 2-D problem: complementary to the vector-potential solver
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def lin_pair():
    m = make_machine()
    return (MotorFEM(m, FAST, mu_r_iron=1000.0), MotorFEM3D(m, FAST, mu_r_iron=1000.0, end_effects=False))


def test_2d_limit_pm_flux_linear(lin_pair):
    f2, f3 = lin_pair
    for a in (0.01, 0.05):
        p2, p3 = f2.solve(a).flux_linkage, f3.solve(a).flux_linkage
        assert np.abs(p3 - p2).max() < 1.5e-3 * np.abs(p2).max()


def test_2d_limit_inductance_bounds(lin_pair):
    """A-formulation bounds the inductance from below, the scalar potential from above."""
    f2, f3 = lin_pair
    a = 0.01
    L2 = np.array([f2.solve(a, np.eye(3)[k], magnets=False).flux_linkage for k in range(3)])
    sols = [f3.solve(a, np.eye(3)[k], magnets=False) for k in range(3)]
    L3 = np.array([s.flux_linkage for s in sols])
    assert np.abs(L3 - L3.T).max() < 1e-12 * L3[0, 0]                     # reciprocity
    assert abs(sols[0].coenergy - 0.5 * L3[0, 0]) < 1e-11 * L3[0, 0]      # W' = L i^2 / 2
    for i in (np.array([1.0, 0, 0]), np.array([1.0, -0.5, -0.5]), np.array([0.0, 1.0, -1.0])):
        lo, hi = i @ L2 @ i, i @ L3 @ i
        assert lo < hi < 1.09 * lo
    f2f = MotorFEM(f2.machine, MeshParams(), mu_r_iron=1000.0)
    f3f = MotorFEM3D(f2.machine, MeshParams(), mu_r_iron=1000.0, end_effects=False)
    lo2 = f2f.solve(a, (1, 0, 0), magnets=False).flux_linkage[0]
    hi2 = f3f.solve(a, (1, 0, 0), magnets=False).flux_linkage[0]
    assert L2[0, 0] < lo2 < hi2 < L3[0, 0]                                # the bracket closes
    assert hi2 - lo2 < 0.55 * (L3[0, 0] - L2[0, 0])
    assert abs(0.5 * (lo2 + hi2) / (0.5 * (L2[0, 0] + L3[0, 0])) - 1) < 6e-3


@pytest.fixture(scope="module")
def nl_pair():
    m = make_machine()
    return MotorFEM(m, FAST), MotorFEM3D(m, FAST, end_effects=False)


def test_2d_limit_nonlinear(nl_pair):
    f2, f3 = nl_pair
    l2, l3 = f2.load(10.0, n_points=24), f3.load(10.0, n_points=24)
    assert l3["converged"]
    assert abs(l3["psi_1"] / l2["psi_1"] - 1) < 0.015
    assert abs(l3["torque_mean"] / l2["torque_mean"] - 1) < 0.015
    assert abs(l3["torque_dq"] / l3["torque_mean"] - 1) < 1e-6           # discrete energy balance
    assert abs(l3["torque_mean_arkkio"] / l3["torque_mean"] - 1) < 0.02


def test_torque_and_flux_are_coenergy_derivatives(nl_pair):
    f3 = nl_pair[1]
    h = f3.ring_pitch
    a = f3.d_axis_angle() + 0.3 * h
    cur = f3.dq_currents(a, -3.0, 10.0)
    s0 = f3.solve(a, cur)
    e = 1e-3 * h
    dW = (f3.solve(a + e, cur, u0=s0.u).coenergy - f3.solve(a - e, cur, u0=s0.u).coenergy) / (2 * e)
    assert abs(s0.torque_vw / dW - 1) < 1e-5
    for k in range(3):
        d = np.zeros(3)
        d[k] = 0.01
        dWi = (f3.solve(a, cur + d, u0=s0.u).coenergy - f3.solve(a, cur - d, u0=s0.u).coenergy) / 0.02
        assert abs(dWi - s0.flux_linkage[k]) < 2e-6 * np.abs(s0.flux_linkage).max()


def test_newton_variants_agree(nl_pair):
    """Both iterations reach the same solution; the B update needs fewer steps from a warm start."""
    f3 = nl_pair[1]
    a = f3.d_axis_angle()
    cur = f3.dq_currents(a, 0.0, 10.0)
    start = f3.solve(a - 2 * f3.ring_pitch, f3.dq_currents(a - 2 * f3.ring_pitch, 0.0, 10.0)).u
    sb = f3.solve(a, cur, u0=start)
    f3.method = "h"
    try:
        sh = f3.solve(a, cur, u0=start)
    finally:
        f3.method = "auto"
    assert sb.converged and sh.converged
    assert np.abs(sb.flux_linkage - sh.flux_linkage).max() < 1e-7 * np.abs(sb.flux_linkage).max()
    assert abs(sb.coenergy - sh.coenergy) < 1e-8 * abs(sb.coenergy)
    assert sb.info.iterations <= 10 and sb.info.iterations < sh.info.iterations


def test_source_field(nl_pair):
    """Ampere-turns of every coil, and no source field left in the iron."""
    f3 = nl_pair[1]
    g, m = f3.geom, f3.machine
    assert f3.T0_curl_residual_iron < 1e-8
    assert not f3._iron[f3.T0_idx].any()
    x, w = np.polynomial.legendre.leggauss(16)
    a, b = sorted((g.R_slot_top, g.R_slot_bottom))
    r = 0.5 * (a + b) + 0.5 * (b - a) * x
    tau = g.slot_pitch_angle
    for c in m.winding.coils:
        th = (c.slot_in + 0.5) * tau                                     # centre of the wound tooth
        nI = 0.5 * (b - a) * np.sum(w * f3._stream(r, np.full(len(r), th)), axis=1)
        assert abs(nI[c.phase] + c.sign) < 1e-10                        # int t dr = -N i per turn and ampere
    assert np.all(np.linalg.eigvalsh(f3.L_corr) > 0)


def test_report_is_json(nl_pair):
    rep = nl_pair[1].report(i_peak=10.0, n_points=6, end_effects=False)
    json.dumps(rep)
    assert rep["converged"] and rep["load"]["torque_mean"] > 1.5


# ---------------------------------------------------------------------------
# three-dimensional machine
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def fem3():
    return MotorFEM3D(make_machine(), FAST)


def test_end_effects_are_local():
    """The flux lost at the ends and the end inductance do not depend on the stack length."""
    out = {}
    for L in (0.02, 0.04):
        f = MotorFEM3D(make_machine(stack_length=L), FAST)
        e = f.end_effects()
        out[L] = ((1 - e["flux_factor"]) * L, e["L_end"], e["flux_factor"])
    assert 0.98 < out[0.02][2] < out[0.04][2] < 1.0
    assert abs(out[0.04][0] / out[0.02][0] - 1) < 0.1
    assert abs(out[0.04][1] / out[0.02][1] - 1) < 0.1
    assert out[0.02][1] > 0


def test_magnet_overhang(fem3):
    a = fem3.d_axis_angle()
    p0 = fem3.to_dq(a, fem3.solve(a).flux_linkage)[0]
    m = fem3.machine
    longer = MotorFEM3D(m, FAST, magnet_overhang=0.002)
    shorter = MotorFEM3D(m, FAST, magnet_overhang=-0.002)
    pl = longer.to_dq(a, longer.solve(a).flux_linkage)[0]
    ps = shorter.to_dq(a, shorter.solve(a).flux_linkage)[0]
    L = m.geom.stack_length
    assert 1.0 < pl / p0 < 1 + 2 * 0.002 / L                  # overhang helps, less than its length
    assert 1 - 2 * 0.002 / L * 1.15 < ps / p0 < 1.0
    assert (pl - p0) < (p0 - ps)                              # diminishing returns


def test_cogging_is_smooth_and_odd(fem3):
    """Alternating element diagonals leave no handedness: cogging is odd about its zero crossings."""
    cg = fem3.cogging(12)
    T = cg["torque"]
    even = 0.5 * (T + np.roll(T[::-1], 1))
    assert cg["converged"]
    assert np.abs(even).max() < 0.08 * np.abs(T).max()
    assert 0.03 < cg["peak"] < 0.07


def test_sector_equals_full_machine():
    m = make_machine()
    ax = AxialMesh(h_end=0.004, pad=0.006)
    a = 0.013
    cur = (4.0, -1.0, -3.0)
    fs = MotorFEM3D(m, FAST, ax, mu_r_iron=500.0)
    ff = MotorFEM3D(m, FAST, ax, mu_r_iron=500.0, symmetry="full")
    assert ff.mesh.n_dof > 1.9 * fs.mesh.n_dof
    ss, sf = fs.solve(a, cur), ff.solve(a, cur)
    assert np.abs(ss.flux_linkage - sf.flux_linkage).max() < 1e-9 * np.abs(sf.flux_linkage).max()
    assert abs(ss.coenergy / sf.coenergy - 1) < 1e-10
    assert abs(ss.torque - sf.torque) < 1e-8 * abs(sf.torque)


@pytest.mark.slow
def test_end_winding_field_biot_savart():
    """All materials replaced by air: the field of the winding model against Biot-Savart."""
    m = make_machine()
    m.magnet = dataclasses.replace(m.magnet, mu_r=1.0)
    g = m.geom
    I = 10.0
    f = MotorFEM3D(m, MeshParams.fast(pad_outer=1.0, pad_inner=0.2), AxialMesh(pad=0.05, refine=2), mu_r_iron=1.0)
    s = f.solve(0.0, (I, 0, 0), magnets=False)
    z1, z2 = f.z_end
    coils = [(c.sign, c.slot_in, c.slot_out) for c in m.winding.coils if c.phase == 0]
    thc = (coils[0][1] + 0.5) * g.slot_pitch_angle
    e = np.array([np.cos(thc), np.sin(thc), 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    probes = [((g.R_s - 0.5 * g.airgap) * e, 0.03),                    # air gap, mid-stack
              (g.R_slot_mid * e, 0.03),                                # inside the coil, mid-stack
              (g.R_slot_mid * e + (f.z_stack + 0.5 * (z1 - f.z_stack)) * ez, 0.03),   # under the end turn
              ((g.R_s - 0.004) * e + (f.z_stack + 0.003) * ez, 0.05),  # rotor side of the end turn
              (g.R_slot_mid * e + (z2 + 0.002) * ez, 0.12)]            # above the end turn
    M = f.mesh
    for x, tol in probes:
        sel = np.argsort(np.linalg.norm(M.t_centroid - x, axis=1))[:40]
        V = f.static.vol[sel]
        B_fe = (s.Bv[sel] * V[:, None]).sum(0) / V.sum()
        B_ref = winding_field(M.t_centroid[sel], coils, m.turns_eff, I, g.slots, g.tooth_width,
                              g.R_slot_top, g.R_slot_bottom, z1, z2)
        B_ref = (B_ref * V[:, None]).sum(0) / V.sum()
        assert np.linalg.norm(B_fe - B_ref) < tol * np.linalg.norm(B_ref)


@pytest.mark.slow
def test_skew_factor(fem3):
    """Rotor skew by one cogging period: PM flux linkage falls by the skew factor."""
    a = fem3.d_axis_angle()
    p0 = fem3.to_dq(a, fem3.solve(a).flux_linkage)[0]
    for skew in (6.0, -6.0):
        f = MotorFEM3D(fem3.machine, FAST, skew_deg=skew)
        assert abs(np.degrees(f.skew) - skew) < 1e-9 and f.mult_z == 1.0
        ps = f.to_dq(a, f.solve(a).flux_linkage)[0]
        x = f.p * np.deg2rad(skew) / 2
        assert abs(ps / p0 - np.sin(x) / x) < 6e-3


def test_field_surface_is_closed_and_has_the_part_volumes():
    """Display surface: every part is a closed, outward-oriented surface whose enclosed
    volume is the part's volume, with and without a cut-away wedge."""
    m = make_machine()
    f = MotorFEM3D(m, MeshParams.fast())
    sol = f.solve(0.03)
    g = m.geom
    full = None
    for cut in (None, (0.0, np.pi / 2)):
        r = f.field_surface(sol, cut)
        assert r["mirror"] and set(r["parts"]) == {"stator", "rotor", "magnet"}
        vols = {}
        for name, p in r["parts"].items():
            P = p["pos"].astype(float)
            F = np.concatenate([p["tri"], p["tri_mid"]]).astype(int)
            E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
            fwd = set(map(tuple, E))
            assert len(fwd) == len(E) and all((b, a) in fwd for a, b in fwd), name      # closed and consistently wound
            vols[name] = np.einsum("ij,ij->i", P[F[:, 0]], np.cross(P[F[:, 1]], P[F[:, 2]])).sum() / 6
            assert vols[name] > 0                                                         # outward
            assert 0.0 <= p["b"].min() and p["b"].max() < 4.0
        if cut is None:
            full = vols
            sel = f.region == 2                                                           # rotor iron
            assert vols["rotor"] == pytest.approx(f.n_sec * f.static.vol[sel].sum(), rel=1e-5)
            r_o = g.R_m - g.magnet_thickness if g.rotor_type == "inner" else None
            if r_o is not None:
                exact = np.pi * (r_o ** 2 - (r_o - g.rotor_yoke) ** 2) * g.stack_length / 2
                assert vols["rotor"] == pytest.approx(exact, rel=2e-3)                    # chords for arcs
        else:
            for name in vols:
                assert vols[name] == pytest.approx(0.75 * full[name], rel=0.03)           # a quarter removed
