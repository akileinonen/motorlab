"""Analytical air-gap field: limits, interface conditions and the published closed form."""
from math import pi

import numpy as np
import pytest

from motorlab.core.materials import MU0
from motorlab.pmsm.field import (slotless_field, magnetization_harmonics, carter_coefficient,
                                 relative_permeance, _zhu_beta)

CASES = [  # R_s, R_m, R_r, p, mu_r, alpha_p
    (0.030, 0.029, 0.025, 2, 1.05, 0.80),
    (0.030, 0.0292, 0.026, 5, 1.10, 0.90),
    (0.030, 0.031, 0.034, 7, 1.05, 0.85),     # outer rotor
    (0.050, 0.0515, 0.056, 20, 1.05, 1.00),   # outer rotor
    (0.020, 0.019, 0.012, 1, 1.05, 0.70),     # 2-pole (np = 1 special case)
]


def zhu_closed_form_inner_radial(R_s, R_m, R_r, p, Br, mu_r, alpha_p, n, r):
    """Zhu, Howe et al. 1993 (Part I), internal rotor, radial magnetisation, np != 1."""
    k = n * p
    Mn = 2 * Br / MU0 * alpha_p * np.sinc(n * alpha_p / 2)
    num = (k - 1) + 2 * (R_r / R_m) ** (k + 1) - (k + 1) * (R_r / R_m) ** (2 * k)
    den = ((mu_r + 1) / mu_r * (1 - (R_r / R_s) ** (2 * k))
           - (mu_r - 1) / mu_r * ((R_m / R_s) ** (2 * k) - (R_r / R_m) ** (2 * k)))
    return (MU0 * Mn / mu_r * k / (k * k - 1) * num / den
            * ((r / R_s) ** (k - 1) * (R_m / R_s) ** (k + 1) + (R_m / r) ** (k + 1)))


@pytest.mark.parametrize("R_s,R_m,R_r,p,mu_r,alpha_p", CASES[:2])
def test_matches_published_closed_form(R_s, R_m, R_r, p, mu_r, alpha_p):
    f = slotless_field(R_s, R_m, R_r, p, 1.2, mu_r, alpha_p, "radial", n_harm=15)
    n = f.k // p
    for r in (R_m, 0.5 * (R_m + R_s), R_s):
        ref = zhu_closed_form_inner_radial(R_s, R_m, R_r, p, 1.2, mu_r, alpha_p, n, r)
        assert np.allclose(f.Br(r), ref, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("kind", ["radial", "parallel"])
@pytest.mark.parametrize("R_s,R_m,R_r,p,mu_r,alpha_p", CASES)
def test_interface_and_boundary_conditions(R_s, R_m, R_r, p, mu_r, alpha_p, kind):
    f = slotless_field(R_s, R_m, R_r, p, 1.2, mu_r, alpha_p, kind, n_harm=12)
    scale = np.abs(f.Br(R_m)).max()
    # normal B continuous across the magnet surface
    assert np.allclose(f.Br(R_m), f.Br_magnet(R_m), atol=1e-9 * scale)
    # tangential H continuous: potential continuous at R_m
    phi1 = f.A * ((R_m / R_s) ** f.k - (R_m / R_s) ** (-f.k))
    phi2, _ = f._phi2(R_m)
    assert np.allclose(phi1, phi2, atol=1e-9 * np.abs(phi1).max())
    # tangential field vanishes on both iron surfaces
    assert np.allclose(f.Bt(R_s), 0, atol=1e-12)
    phi_r, _ = f._phi2(R_r)
    assert np.allclose(phi_r, 0, atol=1e-9 * np.abs(phi1).max())


@pytest.mark.parametrize("R_s,R_m,R_r,p,mu_r,alpha_p", CASES)
def test_poisson_equation_in_magnet(R_s, R_m, R_r, p, mu_r, alpha_p):
    """Finite-difference check that laplace(phi_II) = M_n / (mu_r r) per harmonic."""
    f = slotless_field(R_s, R_m, R_r, p, 1.2, mu_r, alpha_p, "parallel", n_harm=6)
    r = 0.5 * (R_m + R_r)
    h = 1e-4 * abs(R_m - R_r)
    p0, d0 = f._phi2(r)
    _, dp = f._phi2(r + h)
    _, dm = f._phi2(r - h)
    lap = (dp - dm) / (2 * h) + d0 / r - f.k ** 2 * p0 / r ** 2
    size = np.abs(f.k ** 2 * p0 / r ** 2) + np.abs(d0 / r) + np.abs(f.Mn / (mu_r * r))
    assert np.all(np.abs(lap - f.Mn / (mu_r * r)) < 1e-5 * size)


@pytest.mark.parametrize("radii", [(1.000, 1.003, 1.004), (1.004, 1.001, 1.000)])
def test_thin_gap_limit(radii):
    """Large radius, mu_r = 1, full pole arc: B = Br h_m / (h_m + g), a square wave."""
    R_r, R_m, R_s = radii
    f = slotless_field(R_s, R_m, R_r, 50, 1.2, 1.0, 1.0, "radial", n_harm=80)
    th = np.linspace(-0.25, 0.25, 11) * pi / 50
    assert np.allclose(f.waveform(R_s, th), 1.2 * 3 / 4, rtol=4e-3)
    assert abs(f.Br(R_s)[0]) == pytest.approx(4 / pi * 0.9, rel=6e-3)


def test_two_pole_parallel_ring_is_sinusoidal():
    f = slotless_field(0.03, 0.029, 0.02, 1, 1.2, 1.05, 1.0, "parallel", n_harm=10)
    B = f.Br(0.03)
    assert abs(B[0]) > 0.5 and np.all(np.abs(B[1:]) < 1e-12)


def test_magnetization_harmonics_by_quadrature():
    p, alpha_p, Br = 4, 0.8, 1.2
    n = np.array([1, 3, 5, 7])
    th = (np.arange(400000) + 0.5) / 400000 * 2 * pi / p
    pole = np.round(th / (pi / p))
    d = th - pole * pi / p
    inside = np.abs(d) < alpha_p * pi / (2 * p)
    sgn = np.where(pole % 2 == 0, 1, -1) * inside * Br / MU0
    for kind, Mr_w, Mt_w in (("radial", sgn, 0 * sgn), ("parallel", sgn * np.cos(d), -sgn * np.sin(d))):
        Mr, Mt = magnetization_harmonics(Br, p, alpha_p, n, kind)
        for i, nn in enumerate(n):
            assert 2 * np.mean(Mr_w * np.cos(nn * p * th)) == pytest.approx(Mr[i], rel=2e-4, abs=20)
            assert 2 * np.mean(Mt_w * np.sin(nn * p * th)) == pytest.approx(Mt[i], rel=2e-4, abs=20)


def test_carter_coefficient():
    assert carter_coefficient(0.01, 1e-9, 0.001) == pytest.approx(1.0, abs=1e-9)
    # agrees with the common engineering approximation kc = tau / (tau - b^2 / (5 g + b))
    for tau, b, g in [(0.012, 0.003, 0.001), (0.02, 0.006, 0.0015), (0.013, 0.002, 0.004)]:
        approx = tau / (tau - b * b / (5 * g + b))
        assert carter_coefficient(tau, b, g) == pytest.approx(approx, rel=0.02)
    # wide-slot limit: gamma -> (4/pi)(u pi/2 - ln u) -> effective loss of gap ~ b - ...
    assert carter_coefficient(0.02, 0.01, 0.0005) > carter_coefficient(0.02, 0.005, 0.0005) > 1


def test_relative_permeance_properties():
    # at the smooth surface the classic conformal result: beta = (1 - 1/sqrt(1+(b/2g)^2))/2
    b, g = 0.003, 0.002
    assert _zhu_beta(np.array([0.0]), b, g)[0] == pytest.approx(0.5 * (1 - 1 / np.sqrt(1 + (b / (2 * g)) ** 2)))
    # modulation grows towards the slotted surface
    beta = _zhu_beta(np.linspace(0, g, 6), b, g)
    assert np.all(np.diff(beta) > 0) and beta[-1] < 0.5
    th = np.linspace(0, 2 * pi, 2400, endpoint=False)
    lam = relative_permeance(th, 12, 0.025, b, g)
    assert lam.max() == pytest.approx(1.0) and 0 < lam.min() < 1
    assert np.allclose(lam, np.roll(lam, 200))            # slot-pitch periodic
