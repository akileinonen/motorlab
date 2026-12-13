"""Finite-element core against closed-form solutions."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from motorlab.core.materials import get_steel
from motorlab.fem.core import BHCurve, LinearMaterial, Elements, solve_magnetostatic, MU0, NU0
from motorlab.fem.mesh import polar_patch, stitch, tri_geometry


def analytic_curve():
    """H = B / (mu0 mu_i) + c B^9: smooth, strongly saturating, invertible."""
    B = np.linspace(0.0, 2.4, 241)
    return BHCurve(B, B * NU0 / 3000.0 + 40.0 * B ** 9, "analytic")


def test_bh_curve_derivative_is_consistent():
    bh = BHCurve.from_material(get_steel("M270-35A"))
    B = np.linspace(0.05, 2.8, 300)
    nu, dnu = bh.nu_of_B2(B * B)
    e = 1e-6
    num = (bh.nu_of_B2(B * B + e)[0] - bh.nu_of_B2(B * B - e)[0]) / (2 * e)
    assert np.allclose(dnu, num, rtol=2e-4, atol=1e-3)
    # H(B) monotone => differential reluctivity nu + 2 B^2 nu' > 0 (convex energy, unique solution)
    assert np.all(nu + 2 * B * B * dnu > 0)
    # energy density is the integral of H dB
    for b in (0.8, 1.6, 2.6):
        assert bh.energy_density(b) == pytest.approx(quad(bh.H_of_B, 0, b, limit=200)[0], rel=1e-6)


def test_sampled_curve_reproduces_source():
    steel = get_steel("M270-35A")
    bh = BHCurve.from_material(steel)
    B = np.linspace(0.1, 2.05, 40)
    assert np.allclose(bh.H_of_B(B), steel.nu_of_B2(B * B)[0] * B, rtol=2e-3)


def test_stacking_factor_homogenisation():
    """B_avg = k B_fe(H) + (1 - k) mu0 H for a stack with in-plane flux."""
    steel, k = get_steel("M270-35A"), 0.9
    solid = BHCurve.from_material(steel)
    lam = BHCurve.from_material(steel, stacking=k)
    for B_fe in (0.5, 1.2, 1.7, 2.0):
        H = float(solid.H_of_B(B_fe))
        assert float(lam.H_of_B(k * B_fe + (1 - k) * MU0 * H)) == pytest.approx(H, rel=2e-3)


def _annulus(radii_blocks, n_theta):
    """Full annulus, rows by radial block.  Returns elements, n_dof, row block index, node helpers."""
    r, blk = [radii_blocks[0][0]], []
    for i, (a, b, n) in enumerate(radii_blocks):
        r.extend(np.linspace(a, b, n + 1)[1:])
        blk.extend([i] * n)
    r = np.array(r)
    T = np.tile(np.linspace(0, 2 * np.pi, n_theta + 1), (len(r), 1))
    x, y, tri, ci, _ = polar_patch(r, T)
    nrow, ncol = T.shape
    ids = np.arange(nrow * ncol).reshape(nrow, ncol)
    master = ids.copy()
    master[:, -1] = ids[:, 0]                       # close the circle
    free = np.ones(nrow * ncol, bool)
    free[ids[-1]] = False                            # A = 0 on the outer circle
    is_master = (master.ravel() == ids.ravel()) & free
    dofm = -np.ones(nrow * ncol, int)
    dofm[is_master] = np.arange(is_master.sum())
    dof = dofm[master.ravel()]
    dof[~free[master.ravel()]] = -1
    el = Elements.from_coords(x[tri], y[tri], dof[tri])
    return el, int(is_master.sum()), np.array(blk)[ci], dof[ids[:, 0]], r


def _coax(n_r, n_theta, bh, J, r0=0.01, r1=0.02, r2=0.04):
    el, n_dof, blk, dof_r, r = _annulus([(r0, r1, n_r), (r1, r2, 2 * n_r)], n_theta)
    f = el.scatter(np.where(blk == 0, J, 0.0)[:, None] * el.area[:, None] / 3.0 * np.ones((1, 3)), n_dof)
    nu_lin = np.full(len(el), NU0)
    mat_index = np.where(blk == 1, 0, -1)
    u, nu, info = solve_magnetostatic(el, n_dof, nu_lin, f, [bh], mat_index, tol=1e-9)
    return u[dof_r[0]], info


def _coax_exact(bh, J, r0=0.01, r1=0.02, r2=0.04):
    """A(r0) = int_r0^r2 B_theta dr with H_theta = I_enclosed / (2 pi r) (Ampere), B = B(H)."""
    def B_iron(r):
        H = J * (r1 ** 2 - r0 ** 2) / (2 * r)
        return brentq(lambda b: float(bh.H_of_B(b)) - H, 0.0, 5.0, xtol=1e-14)
    air = quad(lambda r: MU0 * J * (r * r - r0 * r0) / (2 * r), r0, r1)[0]
    return air + quad(B_iron, r1, r2, epsabs=1e-13, epsrel=1e-11)[0]


@pytest.mark.parametrize("J", [2e5, 3e6, 2e7])
def test_nonlinear_coaxial_conductor_matches_ampere_law(J):
    """Current-carrying tube inside a nonlinear iron tube: H is known exactly from Ampere's
    law whatever the B-H curve, so A follows by quadrature.  J spans linear to deep saturation."""
    bh = analytic_curve()
    A, info = _coax(24, 96, bh, J)
    assert info.converged
    assert A == pytest.approx(_coax_exact(bh, J), rel=4e-3)


def test_nonlinear_solution_converges_second_order():
    bh, J = analytic_curve(), 3e6
    exact = _coax_exact(bh, J)
    err = [abs(_coax(n, 4 * n, bh, J)[0] - exact) / exact for n in (6, 12, 24)]
    rates = np.log2(np.array(err[:-1]) / np.array(err[1:]))
    assert err[-1] < 2e-3
    assert np.all(rates > 1.7), (err, rates)


def test_newton_converges_quadratically():
    bh = analytic_curve()
    _, info = _coax(12, 48, bh, 3e6)
    h = np.array(info.history)
    assert info.converged and info.iterations <= 15
    tail = h[h < 1e-2]
    # once close, each iteration at least squares the residual (up to a constant)
    assert len(tail) >= 2 and tail[1] < 50 * tail[0] ** 2 + 1e-12


def test_linear_material_gives_one_step_solution():
    el, n_dof, blk, dof_r, r = _annulus([(0.01, 0.02, 8), (0.02, 0.04, 16)], 48)
    f = el.scatter(np.where(blk == 0, 1e6, 0.0)[:, None] * el.area[:, None] / 3.0 * np.ones((1, 3)), n_dof)
    mu_r = 500.0
    u, nu, info = solve_magnetostatic(el, n_dof, np.full(len(el), NU0), f,
                                      [LinearMaterial(mu_r)], np.where(blk == 1, 0, -1))
    r0, r1, r2, J = 0.01, 0.02, 0.04, 1e6
    air = quad(lambda r: MU0 * J * (r * r - r0 * r0) / (2 * r), r0, r1)[0]
    iron = MU0 * mu_r * J * (r1 ** 2 - r0 ** 2) / 2 * np.log(r2 / r1)
    assert u[dof_r[0]] == pytest.approx(air + iron, rel=5e-3)


def test_stitch_covers_the_strip_exactly():
    rng = np.random.default_rng(1)
    ap = np.concatenate([[0.0], np.sort(rng.uniform(0.02, 0.98, 17)), [1.0]])
    aq = np.linspace(0, 1, 41)
    x = np.concatenate([1.0 * np.cos(ap), 1.1 * np.cos(aq)])
    y = np.concatenate([1.0 * np.sin(ap), 1.1 * np.sin(aq)])
    tri = stitch(np.arange(len(ap)), ap, len(ap) + np.arange(len(aq)), aq)
    assert len(tri) == len(ap) + len(aq) - 2
    _, _, area = tri_geometry(x[tri], y[tri])
    poly_x = np.concatenate([x[:len(ap)], x[len(ap):][::-1]])
    poly_y = np.concatenate([y[:len(ap)], y[len(ap):][::-1]])
    shoelace = 0.5 * abs(np.sum(poly_x * np.roll(poly_y, -1) - poly_y * np.roll(poly_x, -1)))
    assert np.all(np.abs(area) > 0)
    assert np.sum(np.abs(area)) == pytest.approx(shoelace, rel=1e-12)
