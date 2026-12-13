"""Permanent magnet data and the demagnetisation model."""
import math

import numpy as np
import pytest

from motorlab.materials import MAGNETS, MU0, SOURCES, get_magnet, magnet_names


@pytest.mark.parametrize("name", magnet_names())
def test_grade_sanity_and_citations(name):
    m = get_magnet(name)
    assert m.sources and all(k in SOURCES for k in m.sources)
    assert 0.3 < m.Br_20 < 1.5 and m.Hcj_20 > m.Hcb_20 * 0.99 and 1.0 < m.mu_r < 1.2
    assert m.alpha_Br < 0
    for T in (-40.0, 20.0, m.T_max):
        Br, Hcj = m.Br(T), m.Hcj(T)
        assert float(m.B_of_H(0.0, T)) == pytest.approx(Br, rel=2e-3)
        assert float(m.J_of_H(-Hcj, T)) == pytest.approx(0.0, abs=1e-9)   # J(Hcj) = 0 exactly
        H = -np.linspace(0, 1.2 * Hcj, 500)
        assert np.all(np.diff(m.B_of_H(H, T)) < 0)                         # B falls as |H| grows
        assert 0 < m.H_knee(T) < Hcj
        assert m.B_knee(T, 0.01) > m.B_knee(T, 0.05)


@pytest.mark.parametrize("name", magnet_names())
def test_model_reproduces_source_Hcb_and_BHmax(name):
    m = get_magnet(name)
    # NdFeB: the source quotes minimum Hcb and Hcj with typical Br.  The model uses typical Br
    # (Hcb up to 13 % above the minimum) and minimum Hcj (knee may trim Hcb by a few %, N40).
    lo, hi = (0.96, 1.13) if m.family == "NdFeB" else (0.93, 1.03)
    assert lo < m.Hcb() / m.Hcb_20 < hi
    assert m.BH_max() == pytest.approx(m.BHmax, rel=0.06)


def test_linear_region_is_the_recoil_line():
    m = get_magnet("N42SH")
    H = -np.linspace(0, 0.6 * m.Hcj(), 50)
    assert np.allclose(m.B_of_H(H), m.Br() + MU0 * m.mu_r * H, atol=2e-4)
    # BHmax of a straight line: Br^2 / (4 mu0 mu_r)
    assert m.BH_max() == pytest.approx(m.Br() ** 2 / (4 * MU0 * m.mu_r), rel=5e-3)


def test_squareness_definition():
    m = get_magnet("N42SH")
    Hk = m.squareness * m.Hcj()
    line = m.Br() - MU0 * (m.mu_r - 1) * Hk
    assert line - float(m.J_of_H(-Hk)) == pytest.approx(0.1 * m.Br(), rel=1e-9)


def test_knee_and_recoil_are_consistent():
    m = get_magnet("N42H")
    T = 120.0
    for eps in (0.01, 0.05):
        hk = m.H_knee(T, eps)
        assert float(m.Br_after(-hk, T)) == pytest.approx((1 - eps) * m.Br(T), rel=1e-9)
        # recoil line from the knee point back to H = 0
        assert float(m.B_of_H(-hk, T)) + MU0 * m.mu_r * hk == pytest.approx((1 - eps) * m.Br(T))
    assert float(m.Br_after(0.0, T)) == pytest.approx(m.Br(T), rel=1e-3)
    assert float(m.Br_after(+1e5, T)) == pytest.approx(float(m.Br_after(0.0, T)))
    assert float(m.Br_after(-m.Hcj(T), T)) == pytest.approx(MU0 * (m.mu_r - 1) * m.Hcj(T))


def test_temperature_coefficients():
    m = get_magnet("N42SH")
    assert m.Br(120) == pytest.approx(1.31 * (1 - 0.0012 * 100))
    assert m.Hcj(150) == pytest.approx(1592e3 * (1 - 0.00549 * 130))
    assert m.B_knee(150) > m.B_knee(20)            # NdFeB: hot is the dangerous case
    f = get_magnet("Ceramic8")
    assert f.Hcj(-40) < f.Hcj(20) and f.B_knee(-40) > f.B_knee(20)   # ferrite: cold is
    hot = get_magnet("N52")
    assert hot.Hcj(1000) == 0.0
    with pytest.raises(ValueError):
        hot.B_knee(400)


def test_unit_conversions_from_mmpa():
    m = get_magnet("Sm2Co17-28/26")
    assert m.Br_20 == pytest.approx(1.10)
    assert m.Hcj_20 == pytest.approx(26000 * 1000 / (4 * math.pi))     # 26 kOe = 2069 kA/m
    assert m.BHmax == pytest.approx(28 * 7957.7, rel=1e-4)             # 28 MGOe = 223 kJ/m3


def test_lookup():
    assert get_magnet("SmCo28").name == "Sm2Co17-28/26"
    assert get_magnet(get_magnet("N35")) is MAGNETS["N35"]
    with pytest.raises(KeyError):
        get_magnet("N99")
    # ordering within the NdFeB table
    assert get_magnet("N52").Br_20 > get_magnet("N35").Br_20
    assert get_magnet("N35EH").Hcj_20 > get_magnet("N35SH").Hcj_20 > get_magnet("N35").Hcj_20
