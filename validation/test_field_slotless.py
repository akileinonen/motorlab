"""Open-circuit slotless field: three independent references (see refs/field_ref.py)."""
import numpy as np
import pytest

from motorlab.pmsm.field import slotless_field, magnetization_harmonics, carter_coefficient
from refs import field_ref as ref

N = np.array([1, 3, 5, 7, 9, 11, 13])
GEOMS = {
    "inner_p2": dict(R_s=0.030, R_m=0.029, R_r=0.026, p=2, Br=1.2, mu_r=1.05, alpha_p=0.8),
    "inner_p1": dict(R_s=0.030, R_m=0.029, R_r=0.026, p=1, Br=1.2, mu_r=1.05, alpha_p=0.8),
    "inner_p7_mu1.1": dict(R_s=0.050, R_m=0.0495, R_r=0.0465, p=7, Br=1.3, mu_r=1.1, alpha_p=0.9),
    "outer_p7": dict(R_s=0.030, R_m=0.0308, R_r=0.0338, p=7, Br=1.3, mu_r=1.05, alpha_p=0.9),
    "outer_p1": dict(R_s=0.030, R_m=0.0308, R_r=0.0338, p=1, Br=1.3, mu_r=1.05, alpha_p=0.6),
    "thick_p1_full_arc": dict(R_s=0.020, R_m=0.012, R_r=0.004, p=1, Br=1.0, mu_r=1.3, alpha_p=1.0),
    "inner_p4_full_arc": dict(R_s=0.040, R_m=0.0392, R_r=0.0352, p=4, Br=1.1, mu_r=1.0, alpha_p=1.0),
}


@pytest.mark.parametrize("kind", ["radial", "parallel"])
@pytest.mark.parametrize("p,alpha_p", [(1, 0.7), (2, 0.8), (4, 1.0), (7, 0.9), (20, 0.85)])
def test_magnetisation_harmonics_vs_quadrature(kind, p, alpha_p):
    Mr, Mt = magnetization_harmonics(1.2, p, alpha_p, N, kind)
    Mr_q, Mt_q = ref.magnetisation_harmonics_quad(1.2, p, alpha_p, N, kind)
    scale = 1.2 / ref.MU0
    assert np.allclose(Mr, Mr_q, atol=2e-5 * scale)
    assert np.allclose(Mt, Mt_q, atol=2e-5 * scale)


@pytest.mark.parametrize("kind", ["radial", "parallel"])
@pytest.mark.parametrize("name", list(GEOMS))
def test_scalar_potential_solution_vs_vector_potential(name, kind):
    """Different potential, different source term, different algebra - same field."""
    g = GEOMS[name]
    f = slotless_field(**g, kind=kind, n_harm=len(N))
    for r in (g["R_s"], 0.5 * (g["R_s"] + g["R_m"]), g["R_m"]):
        br, bt = ref.vector_potential_harmonics(g["R_s"], g["R_m"], g["R_r"], g["p"], g["Br"],
                                                g["mu_r"], g["alpha_p"], kind, N, r)
        scale = np.abs(br).max()
        assert np.allclose(f.Br(r), br, atol=3e-5 * scale)
        assert np.allclose(f.Bt(r), bt, atol=3e-5 * scale)


@pytest.mark.parametrize("name", ["inner_p2", "inner_p7_mu1.1", "inner_p4_full_arc"])
def test_vs_zhu_1993_closed_form(name):
    g = GEOMS[name]
    f = slotless_field(**g, kind="radial", n_harm=len(N))
    for r in (g["R_s"], 0.5 * (g["R_s"] + g["R_m"])):
        z = ref.zhu1993_radial_internal(g["R_s"], g["R_m"], g["R_r"], g["p"], g["Br"], g["mu_r"],
                                        g["alpha_p"], N, r)
        assert np.allclose(f.Br(r), z, rtol=1e-10, atol=1e-13)


@pytest.mark.parametrize("kind", ["radial", "parallel"])
@pytest.mark.parametrize("name", ["inner_p2", "outer_p7"])
def test_vs_finite_volume_solution(name, kind):
    """Brute-force numerical solve of the PDE (no Fourier series anywhere)."""
    g = GEOMS[name]
    th, B = ref.finite_volume_polar(**g, kind=kind, nr_mag=60, nr_gap=30, nth=400)
    f = slotless_field(**g, kind=kind, n_harm=200)
    Ba = f.waveform(g["R_s"], th)
    k = g["p"]
    b1 = 2 * np.mean(B * np.cos(k * th))
    assert b1 == pytest.approx(f.Br(g["R_s"])[0], rel=3e-3)
    assert np.sqrt(np.mean((B - Ba) ** 2)) < 5e-3 * np.sqrt(np.mean(Ba ** 2))


def test_thin_gap_limit_is_the_magnetic_circuit_result():
    """R >> gap, full arc: flat-top B = Br / (1 + mu_r g / h_m) (Hanselman, ch. 4;
    Gieras, eq. 2.14 with leakage 1)."""
    R, g, hm, Br, mur = 5.0, 0.001, 0.004, 1.2, 1.05
    f = slotless_field(R, R - g, R - g - hm, 2, Br, mur, 1.0, "radial", n_harm=400)
    B_centre = f.waveform(R, np.array([0.0]))[0]
    # Gibbs ripple of the truncated series at the centre is ~1e-3
    assert B_centre == pytest.approx(Br / (1 + mur * g / hm), rel=3e-3)


def test_two_pole_parallel_magnet_ring_is_sinusoidal():
    """A 2-pole diametrically magnetised full ring gives a pure sine field."""
    f = slotless_field(0.02, 0.012, 0.004, 1, 1.0, 1.3, 1.0, "parallel", n_harm=10)
    assert np.all(np.abs(f.Br(0.02)[1:]) < 1e-12)


def test_carter_coefficient_hand_calculation():
    """Classical Carter (1901/1926) as printed in Pyrhonen eq. 3.7b / Lipo:
    k_C = tau / (tau - gamma g), gamma = 4/pi [ u atan u - ln sqrt(1+u^2) ], u = b/2g.
    b = 3 mm, g = 1 mm, tau = 10 mm:  u = 1.5, gamma = 1.12664, k_C = 1.12697."""
    assert carter_coefficient(0.010, 0.003, 0.001) == pytest.approx(1.12697, abs=2e-5)
    # limits: no opening -> 1; small u -> gamma = (2/pi) u^2, k_C = 1/(1 - b^2/(2 pi g tau))
    assert carter_coefficient(0.010, 1e-9, 0.001) == pytest.approx(1.0, abs=1e-9)
    assert carter_coefficient(0.010, 0.003, 1.0) - 1 == pytest.approx(0.003 ** 2 / (2 * np.pi * 1.0 * 0.010), rel=1e-3)
