"""Subdomain (exact slotted field) model: limits and internal consistency."""
from math import pi

import numpy as np
import pytest

from motorlab.pmsm.subdomain import SubdomainModel
from motorlab.pmsm.field import slotless_field
from core_helpers import make_machine

KW = [dict(rotor="inner"), dict(rotor="outer", poles=14),
      dict(rotor="inner", magnetization="parallel"),
      dict(rotor="inner", slots=3, poles=2, tooth_width=0.02, magnetization="parallel")]


@pytest.mark.parametrize("kw", KW)
def test_vanishing_slots_give_slotless_field(kw):
    m = make_machine(**kw)
    g = m.geom
    sd = SubdomainModel(m, slot_opening=2e-5, n_slot_modes=2, k_max=400)
    f = slotless_field(g.R_s, g.R_m, g.R_r, g.p, m.magnet.Br(), m.magnet.mu_r,
                       g.magnet_arc_ratio, g.magnetization, 60)
    r = 0.5 * (g.R_m + g.R_s)
    th = np.linspace(0, 2 * pi / g.p, 9) + 0.01
    for alpha in (0.0, 0.07):
        Br, Bt = sd.gap_field(alpha, r, th)
        assert np.allclose(Br, f.waveform(r, th, alpha), atol=1.5e-3)
        assert np.allclose(Bt, f.waveform(r, th, alpha, component="t"), atol=1.5e-3)


@pytest.mark.parametrize("kw", KW[:3])
def test_torque_is_independent_of_integration_radius(kw):
    m = make_machine(**kw)
    g, sd = m.geom, m.subdomain()
    a = np.array([0.003, 0.011])
    T = [sd.torque(a, r=g.R_m + f * g.sgn * g.airgap) for f in (0.1, 0.5, 0.95)]
    assert np.allclose(T[0], T[1], rtol=1e-6, atol=1e-9) and np.allclose(T[1], T[2], rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("kw", KW[:2])
def test_boundary_conditions_on_the_bore(kw):
    """Tangential field vanishes on the tooth faces; flux through the bore is conserved."""
    m = make_machine(**kw)
    g, sd = m.geom, m.subdomain()
    tau = g.slot_pitch_angle
    th_tooth = tau * (np.arange(g.slots)[:, None] + np.linspace(0.3, 0.7, 9)[None, :]).ravel()
    Br, Bt = sd.gap_field(0.013, g.R_s, th_tooth)
    assert np.abs(Bt).max() < 0.03 * np.abs(Br).max()
    th = np.linspace(0, 2 * pi, 20000, endpoint=False)
    assert abs(sd.gap_field(0.013, 0.5 * (g.R_m + g.R_s), th)[0].mean()) < 1e-9     # div B = 0


@pytest.mark.parametrize("kw", KW[:3])
def test_convergence_and_symmetry(kw):
    m = make_machine(**kw)
    base = m.subdomain().cogging()
    fine = SubdomainModel(m, n_slot_modes=14, k_max=int(2 * m.subdomain().k[-1])).cogging()
    assert fine["peak"] == pytest.approx(base["peak"], rel=0.03)
    T = base["torque"]
    assert abs(T.mean()) < 1e-6 * base["peak"] and abs(T[0]) < 1e-6 * base["peak"]
    assert np.allclose(T[1:], -T[1:][::-1], atol=1e-6 * base["peak"])


def test_slotted_flux_linkage_close_to_carter_model():
    """Carter-corrected slotless linkage agrees with the exact slotted one within ~1.5 %."""
    for kw in KW[:3]:
        m = make_machine(**kw)
        a = np.linspace(0, 2 * pi / m.p, 60, endpoint=False)
        exact = m.subdomain().flux_linkage(a)
        approx = m.flux_linkage(a)
        assert np.allclose(exact, approx, atol=0.015 * np.abs(exact).max())
