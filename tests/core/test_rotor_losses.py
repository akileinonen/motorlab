"""Rotor construction: magnet segmentation, slot ripple and back-iron eddy losses."""
from math import pi, sqrt

import numpy as np
import pytest

import motorlab
from motorlab import Performance
from motorlab.core.materials import MU0
from motorlab.pmsm.performance import (RotorConstruction, LossModel, slab_skin_factor,
                                       half_space_wave_loss)
from core_helpers import make_machine


def test_half_space_loss_equals_ohmic_dissipation():
    """Poynting-flux formula vs direct integration of sigma |E|^2 / 2 over depth, all regimes."""
    for omega, beta, mu_r, sigma in [(2e3, 200.0, 150, 6e6), (50.0, 800.0, 1, 7e5), (3e4, 50.0, 500, 6e6)]:
        mu, Bn = MU0 * mu_r, 0.02
        gamma = np.sqrt(beta ** 2 + 1j * omega * mu * sigma)
        y = np.linspace(0, 40 / gamma.real, 400001)
        E = omega * Bn / beta * np.exp(-gamma.real * y)          # |E| = omega |A|
        f = 0.5 * sigma * E ** 2
        P = np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(y))
        assert half_space_wave_loss(Bn, omega, beta, mu, sigma) == pytest.approx(P, rel=1e-4)


def test_half_space_loss_limits():
    Bn, beta, sigma = 0.02, 300.0, 6e6
    # resistance-limited: sigma w^2 B^2 / (4 beta^3)
    w, mu = 1.0, MU0
    assert half_space_wave_loss(Bn, w, beta, mu, sigma) == pytest.approx(sigma * w ** 2 * Bn ** 2 / (4 * beta ** 3), rel=1e-3)
    # skin-limited: w B^2 / (2 mu beta^2 delta)
    w, mu = 1e6, MU0 * 200
    delta = sqrt(2 / (w * mu * sigma))
    assert half_space_wave_loss(Bn, w, beta, mu, sigma) == pytest.approx(w * Bn ** 2 / (2 * mu * beta ** 2 * delta), rel=1e-2)


def test_slab_skin_factor():
    assert slab_skin_factor(1e-3) == pytest.approx(1.0)
    assert slab_skin_factor(0.5) == pytest.approx(1.0, abs=2e-3)       # 1 - xi^4/... small correction
    assert slab_skin_factor(40.0) == pytest.approx(3 / 40, rel=1e-6)
    x = np.linspace(0.01, 30, 300)
    assert np.all(np.diff(slab_skin_factor(x)) <= 1e-12)
    # exact solution of the diffusion equation in a slab with imposed mean flux density:
    # B(x) = B0 cosh(k x)/cosh(k w/2), k = (1+j)/delta; loss from J = dH/dx
    w_, delta, rho, om = 4e-3, 1.5e-3, 1.4e-6, 2 * pi * 500
    mu = 2 * rho / (om * delta ** 2)
    k = (1 + 1j) / delta
    xx = np.linspace(-w_ / 2, w_ / 2, 200001)
    shape = np.cosh(k * xx)
    Bmean = np.sum(0.5 * (shape[1:] + shape[:-1]) * np.diff(xx)) / w_
    B0 = 1.0 / abs(Bmean)                                             # mean flux density amplitude 1 T
    J = B0 * np.abs(k * np.sinh(k * xx)) / mu
    f = 0.5 * rho * J ** 2
    P = np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(xx)) / w_
    P_lf = w_ ** 2 * om ** 2 * 1.0 / (24 * rho)
    assert P / P_lf == pytest.approx(float(slab_skin_factor(w_ / delta)), rel=1e-3)


def test_low_frequency_slab_formula_from_first_principles():
    """Uniform dB/dt in a long slab: E = w B x, loss density = w^2 om^2 B^2 / (24 rho)."""
    w_, om, B, rho = 5e-3, 2 * pi * 300, 0.05, 1.4e-6
    x = np.linspace(-w_ / 2, w_ / 2, 100001)
    f = 0.5 * (om * B * x) ** 2 / rho
    assert np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(x)) / w_ == pytest.approx(w_ ** 2 * om ** 2 * B ** 2 / (24 * rho), rel=1e-6)


@pytest.fixture(scope="module")
def m():
    return make_machine(rotor="outer", poles=14, saturation=True)


def test_magnet_segmentation(m):
    one = LossModel(m, rotor=RotorConstruction())
    two = LossModel(m, rotor=RotorConstruction(magnet_segments_circumferential=2))
    four = LossModel(m, rotor=RotorConstruction(magnet_segments_circumferential=4, magnet_segments_axial=4))
    a, b, c = (x.magnet_breakdown(2000, 15)["total"] for x in (one, two, four))
    assert a > b > c > 0
    assert c < 0.2 * a
    # a single long-wavelength, low-frequency wave on narrow segments follows the w^2 law
    w = np.array([10.0])
    d1 = one._magnet_loss_density(w, np.array([0.01]), np.array([1.0]))
    d2 = two._magnet_loss_density(w, np.array([0.01]), np.array([1.0]))
    ws, L = m.geom.magnet_width, m.geom.stack_length
    expect = (ws ** 2 * L ** 2 / (ws ** 2 + L ** 2)) / ((ws / 2) ** 2 * L ** 2 / ((ws / 2) ** 2 + L ** 2))
    assert d1 / d2 == pytest.approx(expect, rel=1e-6)


def test_scaling_with_speed_and_current(m):
    L = LossModel(m, rotor=RotorConstruction(mu_r_incremental=150))
    mb1, mb2 = L.magnet_breakdown(1000, 10), L.magnet_breakdown(2000, 20)
    assert mb2["slot_ripple"] == pytest.approx(4 * mb1["slot_ripple"], rel=0.05)        # ~ speed^2, no current
    assert mb2["armature_harmonics"] == pytest.approx(16 * mb1["armature_harmonics"], rel=0.1)
    assert L.magnet_breakdown(1000, 0)["armature_harmonics"] == 0
    assert L.magnet_breakdown(1000, 0)["slot_ripple"] > 0                                  # present at no load
    r1, r2 = L.rotor_iron_breakdown(1000, 10), L.rotor_iron_breakdown(1000, 20)
    assert r2["armature_harmonics"] == pytest.approx(4 * r1["armature_harmonics"], rel=1e-6)
    # skin-limited solid iron: loss grows roughly as speed^1.5
    r3 = L.rotor_iron_breakdown(4000, 10)
    assert 4 ** 1.3 < r3["armature_harmonics"] / r1["armature_harmonics"] < 4 ** 2.0


def test_slot_ripple_field_amplitude(m):
    """Slot-passing ripple at the magnet surface: a few percent of the gap field, falling with harmonic number
    and vanishing with the slot opening."""
    L = LossModel(m)
    h, B = L._slot_ripple()
    assert 0.002 < B[0] < 0.15 and B[0] > B[2]
    closed = LossModel(make_machine(rotor="outer", poles=14, slot_opening=0.0004, saturation=True))
    assert closed._slot_ripple()[1][0] < 0.2 * B[0]


def test_solid_vs_laminated_back_iron(m):
    solid = LossModel(m, rotor=RotorConstruction())
    m2 = make_machine(rotor="outer", poles=14, saturation=True)
    m2.rotor_steel = motorlab.core.materials.get_steel("M270-35A")
    lam = LossModel(m2, rotor=RotorConstruction(back_iron="laminated"))
    ps, pl = solid.rotor_iron(2000, 15), lam.rotor_iron(2000, 15)
    assert ps > 10 * pl > 0
    # integer-slot distributed windings barely excite the rotor
    m3 = make_machine(slots=36, poles=6, tooth_width=0.002, coil_span=5, slot_opening=0.001, saturation=True)
    i3 = 15 * m.kt_per_amp_peak() / m3.kt_per_amp_peak()
    assert LossModel(m3).rotor_iron_breakdown(2000, i3)["armature_harmonics"] < 0.1 * \
        solid.rotor_iron_breakdown(2000, 15)["armature_harmonics"]
    # incremental permeability comes from the B-H slope at the DC working point
    assert 5 < solid.back_iron_mu_r() < 3000


def test_design_file_rotor_section():
    d = motorlab.example_design("outrunner")
    base = motorlab.evaluate(d)
    assert "op_loss_rotor_iron_W" in base and base["op_loss_rotor_iron_W"] > 0
    d["rotor"] = {"magnet_segments_circumferential": 3, "back_iron": "solid"}
    seg = motorlab.evaluate(d)
    assert seg["op_loss_magnet_W"] < base["op_loss_magnet_W"]
    d["rotor"] = {"back_iron": "papier-mache"}
    with pytest.raises(motorlab.DesignError):
        motorlab.evaluate(d)
    # losses still add up
    m_, dr, th = motorlab.load_design(motorlab.example_design("outrunner"))
    r = Performance(m_, dr, th).solve(800, torque=0.5)
    ls = r["losses_W"]
    assert ls["total"] == pytest.approx(sum(v for k, v in ls.items() if k != "total"))
    assert r["power_in_W"] == pytest.approx(r["power_out_W"] + ls["total"])


def test_slot_ripple_field_against_fem():
    """Independent check of the source of the no-load rotor loss: the slot-passing ripple
    seen by rotor-fixed points, subdomain model vs body-fitted FEM (unsaturated iron).
    Measured: 9 / 7 / 5 % (harmonics 1-3) at mesh refine 1, 6 / 5 / 3 % at refine 2."""
    fem_mod = pytest.importorskip("motorlab.fem")
    m = make_machine(rotor="inner")
    g = m.geom
    fem = fem_mod.MotorFEM(m)
    rp = fem.ring_pitch
    n = int(round(g.slot_pitch_angle / rp))
    assert abs(n * rp - g.slot_pitch_angle) < 1e-12
    rows = []
    for k in range(n):
        th, Br, _, r = fem.gap_field(fem.solve(alpha=k * rp, nonlinear=False), side="rotor")
        rows.append(Br)                                   # columns are rotor-fixed
        if k == 0:
            x = (th + np.pi) % (2 * np.pi) - np.pi        # rotor-frame angle, pole centre at 0
    sel = np.abs(x) < 0.92 * 0.5 * g.magnet_arc_ratio * g.pole_pitch_angle
    sd = m.subdomain(20.0)
    ref = np.array([sd.gap_field(k * rp, r, x[sel] + k * rp)[0] for k in range(n)])

    def ripple(B):
        H = np.fft.rfft(B, axis=0) / n
        return np.abs(H[0]).mean(), np.sqrt(np.mean((2 * np.abs(H[1:4])) ** 2, axis=1))
    (b0_f, a_f), (b0_s, a_s) = ripple(np.array(rows)[:, sel]), ripple(ref)
    assert b0_s == pytest.approx(b0_f, rel=0.005)
    assert a_s == pytest.approx(a_f, rel=0.12)
