"""B-H curve maths: smoothness, monotonicity, saturation law, energy, inverses."""
import numpy as np
import pytest
from scipy.integrate import quad

from motorlab.materials import BHCurve, MU0, get_steel, steel_names

NU0 = 1 / MU0
ALL = steel_names()


@pytest.fixture(params=ALL)
def bh(request):
    return get_steel(request.param).bh


def test_passes_through_table(bh):
    assert np.allclose(bh.H(bh.B_table), bh.H_table, rtol=1e-12, atol=1e-9)


def test_monotone_and_physical_slope_everywhere(bh):
    B = np.linspace(0, 4.0, 40001)
    d = bh.dH_dB(B)
    assert np.all(np.diff(bh.H(B)) > 0)
    assert d.min() > 0 and d.max() < NU0          # dB/dH > mu0: polarisation never decreases
    assert np.all(np.diff(bh.J(B)) > -1e-12)


def test_c1_continuity_at_table_end(bh):
    e = 1e-7
    assert bh.H(bh.B_max + e) - bh.H(bh.B_max - e) == pytest.approx(0, abs=2 * e * NU0)
    assert bh.dH_dB(bh.B_max + e) == pytest.approx(bh.dH_dB(bh.B_max - e), rel=1e-4)


def test_derivative_matches_finite_difference(bh):
    B = np.array([0.03, 0.4, 1.0, 1.45, 1.75, bh.B_max + 0.05, 2.3, 3.0])
    h = 1e-6
    fd = (bh.H(B + h) - bh.H(B - h)) / (2 * h)
    assert np.allclose(bh.dH_dB(B), fd, rtol=2e-5)


def test_saturation_limit(bh):
    H = 1e9
    B = float(bh.B_of_H(H))
    assert B - MU0 * H == pytest.approx(bh.Js, abs=1e-4)      # J -> Js
    assert float(bh.dH_dB(B)) == pytest.approx(NU0, rel=1e-6)  # slope -> 1/mu0
    assert float(bh.J(3.5)) < bh.Js


def test_nu_of_B2_consistent(bh):
    B = np.array([1e-9, 1e-4, 0.2, 0.9, 1.5, 1.9, 2.5])
    nu, dnu = bh.nu_of_B2(B ** 2)
    assert np.all(np.isfinite(nu)) and np.all(np.isfinite(dnu))
    assert np.allclose(nu[1:] * B[1:], bh.H(B[1:]), rtol=1e-10)
    b2 = B[2:] ** 2
    h = 1e-6 * b2
    fd = (bh.nu_of_B2(b2 + h)[0] - bh.nu_of_B2(b2 - h)[0]) / (2 * h)
    assert np.allclose(dnu[2:], fd, rtol=1e-4, atol=1e-6)
    # Newton tangent d(nu B)/dB = nu + 2 B^2 dnu/dB2 = dH/dB > 0
    assert np.allclose(nu[2:] + 2 * b2 * dnu[2:], bh.dH_dB(B[2:]), rtol=1e-10)
    assert float(bh.nu(0.0)) == pytest.approx(bh.nu_initial)


def test_inverse_roundtrip_and_odd_symmetry(bh):
    B = np.array([-2.6, -1.2, -0.3, 0.0, 0.05, 0.8, 1.6, bh.B_max, 2.2, 3.0])
    assert np.allclose(bh.B_of_H(bh.H(B)), B, atol=1e-9)
    assert np.allclose(bh.H(-B), -bh.H(B))
    assert np.allclose(bh.dH_dB(-B), bh.dH_dB(B))


def test_energy_is_integral_of_H(bh):
    for B in (0.7, 1.6, bh.B_max + 0.1, 2.6):
        ref, _ = quad(lambda b: float(bh.H(b)), 0, B, points=list(bh.B_table[bh.B_table < B]),
                      limit=400)
        assert float(bh.energy(B)) == pytest.approx(ref, rel=1e-7)
        assert float(bh.coenergy(B)) == pytest.approx(float(bh.H(B)) * B - ref, rel=1e-6)


def test_analytic_tail_reproduces_a_known_law():
    """Table sampled from J = Js H/(H + a) = Js - Js a/(H + a): the 1/H extension is exact."""
    Js, a = 2.0, 300.0
    H = np.r_[0.0, np.geomspace(5, 2e4, 80)]
    bh = BHCurve.from_JH(Js * H / (H + a), H, Js)
    Ht = np.array([3e4, 1e5, 1e6, 1e8])
    assert np.allclose(bh.B_of_H(Ht), MU0 * Ht + Js * Ht / (Ht + a), rtol=1e-4)
    assert np.allclose(bh.H(bh.B_of_H(Ht)), Ht, rtol=1e-9)


@pytest.mark.parametrize("B,H", [([0, 1, 0.9], [0, 10, 20]), ([0, 1, 2], [0, 10, 5]),
                                 ([0.1, 1, 2], [0, 10, 20]), ([0, 1.0, 1.0001], [0, 100, 1e5])])
def test_rejects_bad_tables(B, H):
    with pytest.raises(ValueError):
        BHCurve(B, H, 2.1)


def test_rejects_js_below_table():
    with pytest.raises(ValueError):
        BHCurve([0, 1.0, 1.8], [0, 100, 1e4], Js=1.5)
