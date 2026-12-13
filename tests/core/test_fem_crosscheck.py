"""Analytic model versus the independent polar-grid FEM (slower tests).

The FEM snaps magnet arc and slot opening to its grid, so the analytic model
is evaluated on the snapped geometry for a like-for-like comparison.
"""
import dataclasses

import numpy as np
import pytest

from motorlab import SPMMachine
from motorlab.fem.polar import PolarFEM
from conftest import make_machine

pytestmark = pytest.mark.slow

CASES = [dict(rotor="inner"), dict(rotor="outer", poles=14),
         dict(rotor="inner", slots=9, poles=6, tooth_width=0.008),
         dict(rotor="inner", magnetization="parallel", magnet_arc_ratio=0.9)]


def pair(kw, saturation=False, **fem_kw):
    m = make_machine(**kw)
    fem = PolarFEM(m, **fem_kw)
    eg = fem.effective_geometry()
    g2 = dataclasses.replace(m.geom, magnet_arc_ratio=eg["magnet_arc_ratio"], slot_opening=eg["slot_opening"])
    return SPMMachine(g2, m.wspec, magnet="N42", saturation=saturation), fem


@pytest.mark.parametrize("kw", CASES)
def test_open_circuit_flux_linkage_and_gap_field(kw):
    m, fem = pair(kw)
    for k in (0, 7, 19):
        s = fem.solve(k, mu_r_iron=1e5)
        ana = m.flux_linkage(k * fem.dth)[:, 0]
        assert np.allclose(s.flux_linkage, ana, atol=0.012 * np.abs(ana).max())
    # fundamental of the mid-gap radial field (slotless analytic with Carter-corrected bore)
    s = fem.solve(0, mu_r_iron=1e5)
    th, Br, _, r = fem.gap_field(s)
    n = len(Br) * fem.t
    Brf = np.tile(Br, fem.t)
    fund = 2 * abs(np.fft.rfft(Brf)[m.p]) / n
    assert fund == pytest.approx(abs(m.field().Br(r)[0]), rel=0.01)


@pytest.mark.parametrize("kw", CASES[:3])
def test_torque_under_load(kw):
    m, fem = pair(kw)
    I = 10.0
    n60 = fem.N_full // (m.p * 6)                     # cells in 60 electrical degrees
    ks = np.arange(0, n60, max(1, n60 // 8))
    sols = fem.sweep(ks, lambda a: tuple(m.phase_currents(a, I)[:, 0]), mu_r_iron=1e5)
    T = np.mean([s.torque for s in sols])
    assert T == pytest.approx(m.kt_per_amp_peak() * I, rel=0.02)
    assert T > 0                                       # same sign convention as the analytic model


@pytest.mark.parametrize("kw", CASES[:2])
def test_inductance(kw):
    m, fem = pair(kw)
    L = fem.inductance()
    ind = m.inductances()
    ana = ind["L_sync"] - ind["L_end"]                 # FEM is 2-D
    assert ana == pytest.approx(L["L_sync"], rel=0.12)
    assert np.sign(ind["M_mutual"]) == np.sign(L["M_mutual"])


@pytest.mark.parametrize("kw", CASES[:3])
def test_cogging_estimate_within_factor_of_fem(kw):
    m, fem = pair(kw, cells_per_cogging_period=16)
    cg = fem.cogging(mu_r_iron=1e5)
    ana = m.cogging_torque(cg["alpha"])
    # same period and sign; the analytic amplitude is only an order-of-magnitude
    # estimate (it tends to overestimate), so the band is wide on purpose
    i = np.argmax(np.abs(cg["torque"]))
    assert np.sign(ana[i]) == np.sign(cg["torque"][i])
    assert 0.5 < np.abs(ana).max() / cg["peak"] < 4.0
    assert abs(cg["torque"][0]) < 0.02 * cg["peak"] and abs(cg["torque"][-1]) < 0.02 * cg["peak"]


@pytest.mark.parametrize("kw", [dict(rotor="inner"), dict(rotor="outer", poles=14),
                                dict(rotor="inner", tooth_width=0.0045),
                                dict(rotor="inner", tooth_tip_height=0.002)])
def test_saturation_model(kw):
    """Nonlinear / linear flux ratio from FEM against the magnetic-circuit correction."""
    m_lin, fem = pair(kw)
    m_sat = SPMMachine(m_lin.geom, m_lin.wspec, magnet="N42", saturation=True)
    k0 = int(round(m_lin.d_axis_angle() / fem.dth))
    lin = fem.solve(k0, mu_r_iron=1e5)
    nl = fem.solve(k0)
    assert nl.converged
    ratio_fem = nl.flux_linkage[0] / lin.flux_linkage[0]
    assert m_sat.psi_m() / m_lin.psi_m() == pytest.approx(ratio_fem, abs=0.03)
