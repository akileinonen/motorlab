"""motorlab's analytic SPM model against a direct numerical field solution of
the same slotted geometry (ideal iron, real slot openings): refs/polar_fv.py.

What is being checked, and the accuracy the analytic model should reach:

* PM flux linkage / back-EMF constant / torque constant ......... 1.5 %
* air-gap inductance incl. all space harmonics .................. 3 %
* cogging torque (subdomain model): sign, shape, amplitude ......... 8 %
* exact slotted flux linkage (subdomain model), whole waveform ... 1 %
* armature field inside the magnets (demagnetisation check)
"""
from math import lcm, pi
import numpy as np
import pytest

from conftest import case_params, FAST
from refs import compare
from refs.compare import fundamental


@pytest.mark.parametrize("bench", [pytest.param(n, id=n) for n in FAST] +
                         [pytest.param("12s10p_inner", id="12s10p_inner", marks=pytest.mark.slow)], indirect=True)
def test_pm_flux_linkage_fundamental(bench):
    a, psi = bench.flux_linkage()
    ref1 = fundamental(psi[0])
    ml1 = fundamental(bench.ml.flux_linkage(a)[0])
    assert abs(ml1) == pytest.approx(abs(ref1), rel=0.015)
    assert abs(np.angle(ml1 / ref1)) < np.deg2rad(0.5)          # d-axis position (electrical)
    assert bench.ml.psi_m() == pytest.approx(abs(ref1), rel=0.015)


@pytest.mark.slow
@pytest.mark.parametrize("bench", ["12s14p_outer"], indirect=True)
def test_pm_flux_linkage_12s14p_within_5pct(bench):
    a, psi = bench.flux_linkage()
    assert bench.ml.psi_m() == pytest.approx(abs(fundamental(psi[0])), rel=0.05)


@pytest.mark.slow
@pytest.mark.finding("M2")
@pytest.mark.xfail(strict=True, reason="FINDING M2: psi_m (Kv, Kt) still uses the Carter correction, which "
                                       "over-reduces the PM flux of 12s14p by 3-4 %; the subdomain flux "
                                       "linkage is exact but not used for psi_m")
@pytest.mark.parametrize("bench", ["12s14p_outer"], indirect=True)
def test_pm_flux_linkage_12s14p_within_1p5pct(bench):
    a, psi = bench.flux_linkage()
    assert bench.ml.psi_m() == pytest.approx(abs(fundamental(psi[0])), rel=0.015)


@pytest.mark.parametrize("bench", case_params(), indirect=True)
def test_three_phases_are_balanced_in_reference_and_model(bench):
    a, psi = bench.flux_linkage()
    amps = [abs(fundamental(psi[k])) for k in range(3)]
    assert np.ptp(amps) < 2e-3 * amps[0]
    ph = np.angle(fundamental(psi[1]) / fundamental(psi[0]))
    ml = bench.ml.flux_linkage(a)
    ph_ml = np.angle(fundamental(ml[1]) / fundamental(ml[0]))
    assert ph == pytest.approx(ph_ml, abs=0.01)                 # same phase sequence


@pytest.mark.parametrize("bench", [pytest.param(n, id=n) for n in FAST], indirect=True)
def test_torque_constant_vs_maxwell_stress(bench):
    """Mean torque with sinusoidal q-axis current, from the Maxwell stress tensor
    of the reference field, against kt * I."""
    m, I = bench.ml, 5.0
    a, T = compare.reference_torque(bench.case, bench.ref, bench.C,
                                    lambda al: m.phase_currents(np.array([al]), I)[:, 0], n_pos=24)
    assert m.kt_per_amp_peak() * I == pytest.approx(T.mean(), rel=0.015)
    assert T.mean() > 0                                          # +i_q gives +torque


@pytest.mark.parametrize("bench", case_params(), indirect=True)
def test_air_gap_inductance(bench):
    """Self and mutual phase inductance, magnets unmagnetised.  The reference
    notch and motorlab's parallel-tooth slot differ in shape, so the 1-D slot
    leakage of each geometry is removed and the air-gap parts are compared."""
    c, m, C = bench.case, bench.ml, bench.C
    Ls, M = bench.inductance()
    ss, sm = compare.notch_slot_inductance(c, C)
    ind = m.inductances()
    g = m.geom
    lam = compare.trapezoid_slot_permeance(g.slot_width_bottom, g.slot_width_top, g.slot_depth) \
        + g.tooth_tip_height / g.slot_opening
    ks = 4e-7 * pi * c.L * lam * c.turns ** 2
    ml_self = ind["L_self"] - ind["L_end"] - ks * float(np.sum(C[0] * C[0]))
    ml_mut = ind["M_mutual"] - ks * float(np.sum(C[0] * C[1]))
    assert ml_self == pytest.approx(Ls - ss, rel=0.03)
    assert ml_self - ml_mut == pytest.approx((Ls - ss) - (M - sm), rel=0.03)
    assert ml_mut == pytest.approx(M - sm, abs=0.02 * (Ls - ss))


@pytest.mark.parametrize("bench", case_params(), indirect=True)
def test_reference_cogging_has_the_expected_period(bench):
    """Sanity of the reference: zero mean, odd symmetry about the period centre."""
    a, T = bench.cogging()
    assert abs(T.mean()) < 0.02 * np.abs(T).max()
    assert np.allclose(T[1:], -T[1:][::-1], atol=0.03 * np.abs(T).max())


@pytest.mark.parametrize("bench", case_params(), indirect=True)
def test_cogging_torque_vs_field_solution(bench):
    """motorlab's subdomain cogging model against the finite-volume field solution:
    two unrelated methods (harmonic series with mode matching vs grid solve)."""
    a, T = bench.cogging()
    Tm = bench.ml.cogging_torque(a)
    assert np.corrcoef(T, Tm)[0, 1] > 0.995                      # shape and sign
    assert np.abs(Tm).max() == pytest.approx(np.abs(T).max(), rel=0.08)
    assert bench.ml.cogging_peak() == pytest.approx(np.abs(T).max(), rel=0.08)


@pytest.mark.parametrize("bench", case_params(), indirect=True)
def test_subdomain_flux_linkage_vs_field_solution(bench):
    """The exact slotted flux linkage (SubdomainModel.flux_linkage), all harmonics:
    compare the whole waveform of phase A, not only the fundamental."""
    a, psi = bench.flux_linkage()
    sd = bench.ml.subdomain().flux_linkage(a)
    scale = np.abs(psi[0]).max()
    assert np.abs(sd[0] - psi[0]).max() < 0.01 * scale
    assert abs(fundamental(sd[0])) == pytest.approx(abs(fundamental(psi[0])), rel=5e-3)


def _reference_peak_armature_field(bench, I):
    best = 0.0
    ref, c = bench.ref, bench.case
    for ang in np.linspace(0, pi / 3, 7):
        i = I * np.cos(ang - np.arange(3) * 2 * pi / 3)
        A = ref.solve(0, slot_current=compare.GO_SIGN * (bench.C[:, :ref.nq].T @ i) * c.turns, magnets=False)
        ir = ref.mag_rows[len(ref.mag_rows) // 2]
        Br = (np.roll(A[ir], -1) - np.roll(A[ir], 1)) / (2 * ref.dth) / ref.r[ir]
        best = max(best, float(np.abs(Br).max()))
    return best


@pytest.mark.finding("M3")
@pytest.mark.xfail(strict=True, reason="FINDING M3: demag_check uses only the working harmonic of the armature "
                                       "field; the true peak inside the magnet is 20-35 % higher (non-conservative)")
@pytest.mark.parametrize("bench", [pytest.param(n, id=n) for n in FAST], indirect=True)
def test_demag_armature_field_is_not_underestimated(bench):
    I = 10.0
    assert bench.ml.armature_gap_flux_density(I) >= 0.95 * _reference_peak_armature_field(bench, I)


@pytest.mark.parametrize("open_frac,airgap,h_m,depth", [(0.3, 0.001, 0.003, 0.006), (0.5, 0.0006, 0.002, 0.008)])
def test_carter_correction_for_distributed_winding(open_frac, airgap, h_m, depth):
    """36 slots / 4 poles (q = 3), full-arc magnets: with several slots per pole the
    Carter-corrected flux linkage matches the slotted field solution (without the
    correction it would be 2.7 % and 11.6 % high)."""
    from refs.cases import Case
    c = Case(36, 4, 0.040, airgap, h_m, 1.0, open_frac, depth)
    ref, m = c.reference(40), c.motorlab()
    a, psi = compare.reference_flux_linkage(c, ref, m.winding.conductor_matrix(), n_pos=12)
    assert m.psi_m() == pytest.approx(abs(fundamental(psi[0])), rel=0.01)
