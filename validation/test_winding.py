"""Winding layout: published winding-factor tables and closed forms."""
from math import pi, sin
import numpy as np
import pytest

from motorlab.winding.layout import Winding
from refs import winding_ref as ref


@pytest.mark.parametrize("Qs,poles,kw", [(q, p, k) for (q, p), k in ref.LITERATURE_KW_DOUBLE_LAYER.items()])
def test_double_layer_tooth_coil_kw_matches_literature(Qs, poles, kw):
    w = Winding(Qs, poles, layers=2, coil_span=1)
    assert w.winding_factor() == pytest.approx(kw, abs=6e-4)          # tables print 3 decimals
    assert w.winding_factor() == pytest.approx(ref.kw_tooth_coil_double_layer(Qs, poles), abs=1e-12)


@pytest.mark.parametrize("Qs,poles,kw", [(q, p, k) for (q, p), k in ref.LITERATURE_KW_SINGLE_LAYER.items()])
def test_single_layer_tooth_coil_kw_matches_literature(Qs, poles, kw):
    assert Winding(Qs, poles, layers=1, coil_span=1).winding_factor() == pytest.approx(kw, abs=6e-4)


@pytest.mark.parametrize("q,h,kd", [(q, h, k) for (q, h), k in ref.TEXTBOOK_KD.items()])
def test_closed_form_reproduces_textbook_distribution_factors(q, h, kd):
    assert abs(ref.kd_integer(q, h)) == pytest.approx(kd, abs=6e-5)


@pytest.mark.parametrize("Qs,poles,span", [(12, 2, 6), (12, 2, 5), (24, 4, 5), (36, 4, 9), (36, 4, 7),
                                           (36, 6, 5), (48, 8, 5), (48, 4, 10), (18, 2, 7)])
def test_integer_slot_harmonic_winding_factors(Qs, poles, span):
    """Double-layer integer-slot winding: k_w(h) = k_d(h) k_p(h) for h = 1, 5, 7, 11, 13."""
    q = Qs // (3 * poles)
    w = Winding(Qs, poles, layers=2, coil_span=span)
    got = w.electrical_winding_factors((1, 5, 7, 11, 13))
    for h, val in got.items():
        assert val == pytest.approx(abs(ref.kd_integer(q, h) * ref.kp(span, Qs, poles, h)), abs=1e-9)


def test_prius_2004_stator_winding():
    """Toyota Prius 2004 traction motor (ORNL/TM-2004/185): 48 slots, 8 poles,
    single-layer distributed winding, q = 2 -> k_w1 = k_d(q=2) = 0.9659."""
    w = Winding(48, 8, layers=1)
    assert w.winding_factor() == pytest.approx(0.9659, abs=5e-5)
    # every slot holds exactly one coil side, phase groups of q = 2 adjacent slots
    C = w.conductor_matrix()
    assert np.all(np.abs(C).sum(axis=0) == 1)


def test_12s10p_mmf_harmonics_known_values():
    """12s/10p double layer: sub-harmonic nu=1 has k_w = 0.067, and nu=7 has the same
    k_w as the working nu=5 (EL-Refaie 2010; Bianchi 2006).  MMF amplitude ~ k_w / nu."""
    w = Winding(12, 10)
    assert w.winding_factor(1) == pytest.approx(0.0670, abs=5e-5)
    assert w.winding_factor(7) == pytest.approx(w.winding_factor(5), abs=1e-12)
    h = {d["order"]: d for d in w.mmf_harmonics(nu_max=20)}
    assert h[5]["working"] and h[5]["direction"] == +1
    assert h[7]["relative_amplitude"] == pytest.approx(5 / 7, rel=1e-9)
    assert h[1]["relative_amplitude"] == pytest.approx(0.0670 / 0.9330 * 5, rel=2e-3)
    assert h[7]["direction"] == -1 and h[1]["direction"] == -1       # 1, 7 against; 5, 11 with rotor
    assert h[11]["direction"] == +1
    assert h[7]["rotor_frequency_per_fe"] == pytest.approx(12 / 5)


@pytest.mark.parametrize("Qs,poles", [(12, 8), (12, 10), (12, 14), (9, 8)])
def test_reference_harmonic_leakage_matches_literature(Qs, poles):
    """The real-space reference itself reproduces Ponomarev et al. 2013, Table I."""
    C = Winding(Qs, poles).conductor_matrix()
    sig = ref.harmonic_leakage_exact(C, poles // 2)
    assert sig == pytest.approx(ref.LITERATURE_SIGMA_DELTA[(Qs, poles)], abs=0.06)


@pytest.mark.finding("W1")
@pytest.mark.xfail(strict=True, reason="FINDING W1: harmonic_leakage_factor truncates the harmonic series "
                                       "(nu_max and 1e-3 threshold) and reads 2-8 % low")
@pytest.mark.parametrize("Qs,poles,layers", [(12, 8, 2), (12, 10, 2), (12, 14, 2), (9, 8, 2), (12, 10, 1), (36, 4, 2)])
def test_harmonic_leakage_factor_exact(Qs, poles, layers):
    w = Winding(Qs, poles, layers=layers)
    assert w.harmonic_leakage_factor() == pytest.approx(
        ref.harmonic_leakage_exact(w.conductor_matrix(), w.p), rel=0.01)


@pytest.mark.parametrize("Qs,poles", [(12, 10), (12, 14), (9, 8), (24, 22), (36, 4), (18, 16), (6, 4)])
def test_phases_balanced_and_positive_sequence(Qs, poles):
    w = Winding(Qs, poles)
    S = w.harmonic_sum(w.p)
    assert np.allclose(np.abs(S), abs(S[0]))
    assert np.angle(S[1] / S[0]) == pytest.approx(-2 * pi / 3)
    assert np.angle(S[2] / S[0]) == pytest.approx(+2 * pi / 3)
    assert np.all(w.conductor_matrix().sum(axis=1) == 0)
