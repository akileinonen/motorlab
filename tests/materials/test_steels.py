"""Steel and SMC data against independent datasheet summary values, and loss models."""
import math

import numpy as np
import pytest

from motorlab.materials import (LossModel, LossTable, MU0, classical_eddy_coefficient,
                                fit_loss_model, get_steel, steel_names, SOURCES)
from motorlab.materials.losses import C_EXCESS

# Datasheet "typical" summary rows (separate from the tables the curves are built from):
# name: (J at 2500, 5000, 10000 A/m [T], loss at 1.5 T and 1.0 T 50 Hz [W/kg])
SUMMARY = {
    "M235-35A": ((1.53, 1.64, 1.76), 2.25, 0.92),
    "M270-35A": ((1.54, 1.65, 1.77), 2.47, 1.01),
    "M330-35A": ((1.56, 1.66, 1.78), 2.93, 1.19),
    "M400-50A": ((1.58, 1.67, 1.79), 3.42, 1.46),
    "M800-50A": ((1.65, 1.74, 1.85), 6.60, 3.05),
    "M250-35A": ((1.53, 1.64, 1.76), 2.35, 0.98),
}


@pytest.mark.parametrize("name", SUMMARY)
def test_matches_datasheet_summary(name):
    s = get_steel(name)
    Jref, p15, p10 = SUMMARY[name]
    H = np.array([2500.0, 5000.0, 10000.0])
    J = s.bh.B_of_H(H) - MU0 * H
    assert np.allclose(J, Jref, atol=0.02)      # summary rows are rounded to 0.01 T
    # loss table is indexed by B = J + mu0 H; at 50 Hz the difference is < 0.2 %
    assert s.loss_density(50, 1.5) == pytest.approx(p15, rel=0.02)
    assert s.loss_density(50, 1.0) == pytest.approx(p10, rel=0.02)
    assert s.loss_density(50, 1.5) <= s.guaranteed_p15_50


@pytest.mark.parametrize("name,mu", [("M330-35A", 860), ("M400-50A", 1070), ("M250-35A", 660)])
def test_permeability_at_1p5T(name, mu):
    s = get_steel(name)
    H = float(s.bh.H(1.5 + MU0 * 1.5 / (MU0 * mu)))      # J = 1.5 T
    assert 1.5 / (MU0 * H) == pytest.approx(mu, rel=0.03)


@pytest.mark.parametrize("name,dens,B4k,B10k,p1T_400,p1T_1k", [
    ("Somaloy 700HR 3P", 7520, 1.31, 1.57, 45, 130),
    ("Somaloy 700 3P", 7570, 1.37, 1.61, 45, 132),
    ("Somaloy 700HR 5P", 7500, 1.33, 1.57, 30, 92),
    ("Somaloy 130i 5P", 7440, 1.14, 1.47, None, 93)])
def test_smc_summary(name, dens, B4k, B10k, p1T_400, p1T_1k):
    s = get_steel(name)
    assert s.kind == "smc" and s.density == dens
    assert float(s.bh.B_of_H(4000)) == pytest.approx(B4k, abs=0.05)
    assert float(s.bh.B_of_H(10000)) == pytest.approx(B10k, abs=0.03)
    assert s.loss_density(1000, 1.0) == pytest.approx(p1T_1k, rel=1e-6)
    if p1T_400:
        assert s.loss_density(400, 1.0) == pytest.approx(p1T_400, rel=1e-6)
    # Hoganas' own coefficients (+ bulk eddy term of the 5 mm test toroid) vs their table
    assert s.smc_loss.loss(1000, 1.0, d_mm=5.0) == pytest.approx(p1T_1k, rel=0.06)
    # high-field datasheet points are reproduced by the fitted approach law
    assert float(s.bh.B_of_H(150e3)) == pytest.approx(
        {"Somaloy 700HR 3P": 2.23, "Somaloy 700 3P": 2.25, "Somaloy 700HR 5P": 2.23,
         "Somaloy 130i 5P": 2.17}[name], abs=0.03)


@pytest.mark.parametrize("name", steel_names())
def test_every_grade_is_complete_and_cited(name):
    s = get_steel(name)
    assert s.sources and all(k in SOURCES for k in s.sources)
    assert 6000 < s.density < 8000 and s.resistivity > 0 and 0.85 <= s.stacking <= 1.0
    assert s.Js > s.bh.B_max - MU0 * s.bh.H_max
    d = s.to_dict()
    assert d["loss_W_kg"]["1.0T_50Hz"] > 0
    f = np.array([50, 200, 400, 1000.0])
    B = np.linspace(0.2, 1.6, 15)
    P = s.loss_density(f[:, None], B[None, :])
    assert np.all(np.diff(P, axis=0) > 0) and np.all(np.diff(P, axis=1) > 0)


@pytest.mark.parametrize("name", steel_names())
def test_table_interpolation_is_exact_at_nodes(name):
    s = get_steel(name)
    f, B, p = s.loss_table.points()
    assert np.allclose(s.loss_density(f, B), p, rtol=1e-9)
    assert s.loss_density(50, 0.0) == 0.0


@pytest.mark.parametrize("name", [n for n in steel_names() if "Somaloy" not in n])
def test_bertotti_fit_quality(name):
    s = get_steel(name)
    lf = s.loss_fit
    assert lf.k_c == pytest.approx(classical_eddy_coefficient(s.thickness, s.resistivity, s.density))
    assert lf.k_h > 0 and 1.5 < lf.alpha < 2.3 and lf.k_e >= 0 and abs(lf.beta) < 0.5
    assert lf.rms_rel_error < 0.10
    # at the main design points the smooth model stays within 15 % of the measurements
    for f, B in ((50, 1.0), (50, 1.5), (400, 1.0)):
        assert lf.loss(f, B) == pytest.approx(s.loss_density(f, B), rel=0.15)
    Bs = np.linspace(0.01, 2.2, 200)
    assert np.all(np.diff(lf.loss(50.0, Bs)) > 0)
    c = s.loss_components(400, 1.0)
    assert sum(c.values()) == pytest.approx(lf.loss(400, 1.0))


def test_core_compatible_coefficients():
    s = get_steel("M270-35A")
    two = s.k_h * 50 * 1.5 ** s.alpha + s.k_e * 50 ** 2 * 1.5 ** 2
    assert two == pytest.approx(s.loss_density(50, 1.5), rel=0.12)
    assert float(s.H_of_B(1.5)) == pytest.approx(1700, rel=0.03)
    assert isinstance(s.loss_density(50, 1.0), float)


def test_classical_eddy_coefficient_formula():
    # 0.35 mm, 52 micro-ohm cm, 7650 kg/m3 at 1 T, 400 Hz: sigma pi^2 d^2 f^2 B^2 / (6 rho_m)
    kc = classical_eddy_coefficient(0.35e-3, 52e-8, 7650)
    assert kc * 400 ** 2 == pytest.approx(math.pi ** 2 * 0.35e-3 ** 2 * 400 ** 2 / (6 * 52e-8 * 7650))
    assert kc * 400 ** 2 == pytest.approx(8.105, rel=1e-3)


def test_fit_recovers_known_coefficients():
    true = LossModel(0.02, 1.85, 5e-5, 3e-4)
    f, B = np.meshgrid([50, 100, 200, 400, 1000.0], np.linspace(0.1, 1.6, 16))
    p = true.loss(f, B)
    fit = fit_loss_model(f, B, p)
    assert (fit.k_h, fit.alpha, fit.k_c, fit.k_e) == pytest.approx((0.02, 1.85, 5e-5, 3e-4), rel=1e-4)
    assert fit.rms_rel_error < 1e-6
    fit2 = fit_loss_model(f, B, p, k_c=5e-5)
    assert (fit2.k_h, fit2.alpha, fit2.k_e) == pytest.approx((0.02, 1.85, 3e-4), rel=1e-4)
    true3 = LossModel(0.02, 1.7, 5e-5, 3e-4, beta=0.15)
    fit3 = fit_loss_model(f, B, true3.loss(f, B), k_c=5e-5, variable_exponent=True)
    assert (fit3.k_h, fit3.alpha, fit3.beta, fit3.k_e) == pytest.approx((0.02, 1.7, 0.15, 3e-4), rel=1e-3)


def test_single_frequency_grade_scales_with_fitted_frequency_law():
    s = get_steel("M800-50A")
    assert s.loss_density(50, 1.5) == pytest.approx(6.60, rel=0.01)       # exact at the table
    r = s.loss_density(400, 1.0) / s.loss_density(50, 1.0)
    lf = s.loss_fit
    assert r == pytest.approx(lf.loss(400, 1.0) / lf.loss(50, 1.0))
    assert r > 8.0                                # eddy loss makes it grow faster than f


def test_waveform_loss_reduces_to_sinusoid_and_adds_harmonic_eddy():
    m = LossModel(0.02, 1.8, 5e-5, 3e-4, beta=0.1)
    f, Bp = 200.0, 1.3
    t = np.arange(4096) / 4096
    w = m.loss_waveform(Bp * np.sin(2 * np.pi * t), f)
    c = m.components(f, Bp)
    for k in ("hysteresis", "classical", "excess"):
        assert w[k] == pytest.approx(c[k], rel=1e-6)
    assert C_EXCESS == pytest.approx(8.763363, rel=1e-6)
    # classical eddy loss superposes over harmonics (orthogonality of dB/dt)
    b = Bp * np.sin(2 * np.pi * t) + 0.1 * np.sin(2 * np.pi * 5 * t + 0.3)
    w5 = m.loss_waveform(b, f)
    assert w5["classical"] == pytest.approx(m.k_c * (f ** 2 * Bp ** 2 + (5 * f) ** 2 * 0.1 ** 2), rel=1e-9)


def test_loss_table_extrapolation_is_bounded():
    s = get_steel("M270-35A")
    p1, p2 = s.loss_density(2500, 1.0), s.loss_density(5000, 1.0)
    assert 2.0 <= p2 / p1 <= 4.0            # exponent on f limited to 1..2 outside the table
    assert s.loss_density(25, 1.0) < s.loss_density(50, 1.0)
    with pytest.raises(ValueError):
        LossTable({50: ([0.5, 1.0], [1.0, 0.5])})


def test_aliases_and_errors():
    assert get_steel("M19-29G") is get_steel("M270-35A")
    assert get_steel("0.2mm").name == "NO20"
    with pytest.raises(KeyError):
        get_steel("unobtainium")
