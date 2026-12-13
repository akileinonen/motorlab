"""Winding layout against textbook winding factors and structural invariants."""
from math import sin, pi, gcd

import numpy as np
import pytest

from motorlab.winding.layout import Winding, WindingError, combo_table, lcm


# (slots, poles, layers, span, expected fundamental winding factor)
KNOWN = [
    (12, 10, 2, None, 0.9330), (12, 14, 2, None, 0.9330), (12, 10, 1, None, 0.9659),
    (9, 8, 2, None, 0.9452), (9, 10, 2, None, 0.9452), (9, 6, 2, None, 0.8660),
    (12, 8, 2, None, 0.8660), (6, 4, 2, None, 0.8660), (3, 2, 2, None, 0.8660),
    (18, 16, 2, None, 0.9452), (24, 22, 2, None, 0.9495), (24, 20, 2, None, 0.9330),
    (27, 24, 2, None, 0.9452), (36, 30, 2, None, 0.9330), (15, 14, 2, None, 0.9514),
    (21, 20, 2, None, 0.9531), (36, 4, 2, 9, 0.9598), (24, 4, 2, 6, 0.9659),
    (24, 4, 2, 5, 0.9330), (48, 8, 2, 5, 0.9330), (6, 2, 2, 3, 1.0),
]


@pytest.mark.parametrize("Q,P,layers,span,kw", KNOWN)
def test_known_winding_factors(Q, P, layers, span, kw):
    assert Winding(Q, P, layers=layers, coil_span=span).winding_factor() == pytest.approx(kw, abs=6e-4)


def _kd_kp(Q, P, span, h):
    """Closed-form distribution x pitch factor of an integer-slot 60-degree-belt winding."""
    q = Q // (3 * P)
    gamma = pi * P / Q                      # electrical slot angle
    kd = sin(h * q * gamma / 2) / (q * sin(h * gamma / 2))
    kp = sin(h * span * gamma / 2)
    return abs(kd * kp)


@pytest.mark.parametrize("Q,P,span", [(24, 4, 6), (24, 4, 5), (36, 4, 8), (36, 6, 5), (48, 8, 5), (18, 2, 7)])
@pytest.mark.parametrize("h", [1, 3, 5, 7, 11, 13])
def test_integer_slot_harmonic_factors_closed_form(Q, P, span, h):
    w = Winding(Q, P, layers=2, coil_span=span)
    assert w.winding_factor(h * P // 2) == pytest.approx(_kd_kp(Q, P, span, h), abs=1e-9)


def test_all_feasible_combos_are_balanced_and_complete():
    n = 0
    for Q in range(3, 49, 3):
        for P in range(2, 53, 2):
            try:
                w = Winding(Q, P)
            except WindingError:
                # infeasible exactly when Q / gcd(Q, p) is not a multiple of 3
                assert (Q // gcd(Q, P // 2)) % 3 != 0
                continue
            n += 1
            C = w.conductor_matrix()
            assert np.all(C.sum(axis=1) == 0)                    # go = return per phase
            assert len(w.coils) == Q                             # one coil per slot pitch
            sides = np.bincount([c.slot_in for c in w.coils] + [c.slot_out for c in w.coils], minlength=Q)
            assert np.all(sides == 2)                            # two coil sides in every slot
            assert [sum(c.phase == ph for c in w.coils) for ph in range(3)] == [Q // 3] * 3
            S = w.harmonic_sum(w.p)
            assert np.abs(S[1] / S[0] - np.exp(-2j * pi / 3)) < 1e-9   # B lags A by 120 deg
            assert np.abs(S[2] / S[0] - np.exp(+2j * pi / 3)) < 1e-9
            assert 0 < w.winding_factor() <= 1 + 1e-12
            assert 1 in w.valid_parallel_paths()
    assert n > 150


def test_star_of_slots_is_optimal_for_tooth_coils():
    """No other assignment of tooth coils to phases beats the star-of-slots factor (12s10p)."""
    w = Winding(12, 10)
    ang = 5 * 2 * pi * np.arange(12) / 12
    # best possible distribution factor: for any phase axis, take the 4 coils whose
    # phasors (with free sign) project best onto it; maximise over the axis
    best = max(np.sort(np.abs(np.cos(ang - phi)))[::-1][:4].mean()
               for phi in np.linspace(0, pi, 3601))
    kp = sin(5 * pi / 12)
    assert w.winding_factor() == pytest.approx(kp * best, abs=1e-6)


def test_layout_strings():
    assert Winding(12, 10).tooth_string() == "AabBCcaABbcC"
    assert Winding(12, 8).tooth_string() == "ABC" * 4
    assert Winding(12, 10, layers=1).tooth_string() == "A-b-C-a-B-c-"


def test_single_layer_uses_each_slot_once():
    for Q, P in [(12, 10), (12, 14), (24, 20), (24, 4), (36, 4), (18, 16)]:
        C = Winding(Q, P, layers=1).conductor_matrix()
        assert np.all(np.abs(C).sum(axis=0) == 1)


def test_invalid():
    for args in [(12, 12), (10, 8), (12, 7), (9, 8, 1)]:
        with pytest.raises(WindingError):
            Winding(*args)


def test_metrics():
    w = Winding(12, 14)
    assert w.cogging_periods_per_rev == lcm(12, 14) == 84
    assert w.symmetry == 2 and Winding(9, 8).symmetry == 1
    assert w.q == pytest.approx(12 / 42)
    assert Winding(12, 8).valid_parallel_paths() == [1, 2, 4]
    assert Winding(9, 8).valid_parallel_paths() == [1]


def test_mmf_harmonics_12s10p():
    """12s/10p double layer: working 5th, sub-harmonic 1st, strong 7th travelling backwards."""
    h = {(x["order"], x["direction"]): x for x in Winding(12, 10).mmf_harmonics(20)}
    assert h[(5, 1)]["working"]
    assert (7, -1) in h and (7, 1) not in h
    assert (1, -1) in h and (1, 1) not in h
    # 7th has the same winding factor as the 5th -> amplitude ratio 5/7
    assert h[(7, -1)]["relative_amplitude"] == pytest.approx(5 / 7, rel=1e-9)
    # frequency seen by the rotor: |1 + 7/5| f
    assert h[(7, -1)]["rotor_frequency_per_fe"] == pytest.approx(12 / 5)
    # integer-slot winding has only 6k+-1 electrical harmonics, 5th backwards
    h2 = {(x["order"], x["direction"]) for x in Winding(24, 4).mmf_harmonics(30)}
    assert h2 == {(2, 1), (10, -1), (14, 1), (22, -1), (26, 1)}


def test_combo_table():
    rows = combo_table(range(3, 25, 3), range(2, 30, 2), min_kw=0.9, concentrated_only=True)
    pairs = {(r["slots"], r["poles"]) for r in rows}
    assert {(12, 10), (12, 14), (9, 8), (9, 10), (18, 16), (24, 22)} <= pairs
    assert (12, 8) not in pairs


def test_harmonic_leakage_factor_exact():
    """Parseval-exact values (Ponomarev 2013): 12s/8p 0.462, 12s/10p 0.968."""
    assert Winding(12, 8).harmonic_leakage_factor() == pytest.approx(0.462, abs=1e-3)
    assert Winding(12, 10).harmonic_leakage_factor() == pytest.approx(0.968, abs=1e-3)
    # the truncated harmonic series converges to it from below
    w = Winding(12, 10)
    part = sum(h["relative_amplitude"] ** 2 for h in w.mmf_harmonics(6000, threshold=0) if not h["working"])
    assert part == pytest.approx(w.harmonic_leakage_factor(), rel=2e-3) and part < w.harmonic_leakage_factor()
