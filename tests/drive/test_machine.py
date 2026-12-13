"""Machine model identities: Park algebra, inductance matrix, torque, energy, adapters."""
import numpy as np
import pytest

from motorlab.drive import DriveMachine, park, park_inv, trapezoid_flux_harmonics
from motorlab.drive.dqmodel import DQModel


def salient(**kw):
    return DriveMachine.from_parameters(3, 0.3, Ld=4e-4, Lq=7e-4, psi_m=0.02,
                                        emf={5: 0.06, 7: 0.03, 11: 0.01}, J=5e-5, **kw)


def test_park_and_inductance_matrix():
    m = salient()
    for th in (0.0, 0.7, 2.9, -1.3):
        K, Ki = park(th), park_inv(th)
        assert np.allclose(K @ Ki, np.eye(3), atol=1e-14)
        assert np.allclose(m.L_abc(th), Ki @ np.diag([m.Ld, m.Lq, m.L0]) @ K, atol=1e-18)
        assert np.allclose(m.L_abc(th), m.L_abc(th).T)
        h = 1e-6
        assert np.allclose((m.L_abc(th + h) - m.L_abc(th - h)) / (2 * h), m.dL_abc(th), atol=1e-12)
        assert np.allclose((m.psi_abc(th + h) - m.psi_abc(th - h)) / (2 * h), m.dpsi_abc(th), atol=1e-10)
    assert np.all(np.linalg.eigvalsh(m.L_abc(0.3)) > 0)


def test_torque_equals_dq_formula_and_coenergy_derivative():
    m = DriveMachine.from_parameters(4, 0.1, Ld=1e-4, Lq=2e-4, psi_m=0.01)
    th, i_d, i_q = 0.7, -3.0, 5.0
    j = park_inv(th) @ np.array([i_d, i_q, 0.0])
    assert m.torque(j, th) == pytest.approx(1.5 * 4 * (0.01 * i_q + (1e-4 - 2e-4) * i_d * i_q), rel=1e-12)
    # T = p dW'/dtheta at constant current, W' = 1/2 j'Lj + j'psi
    m = salient()
    j = np.array([3.0, -1.0, -2.5])
    W = lambda t: 0.5 * j @ m.L_abc(t) @ j + j @ m.psi_abc(t)
    h = 1e-6
    assert m.torque(j, th) == pytest.approx(m.p * (W(th + h) - W(th - h)) / (2 * h), rel=1e-8)


def test_trapezoid_emf_shape():
    m = DriveMachine.from_parameters(2, 0.1, 1e-4, 0.01, emf="trapezoid", flat_deg=120, n_harm=401)
    x = np.linspace(-np.pi, np.pi, 721)
    e = np.array([-m.dpsi_abc(t)[0] for t in x])         # odd trapezoid in theta
    top = e[np.abs(np.abs(x) - np.pi / 2) < np.pi / 3 - 0.05]
    w = np.pi / 6
    h_top = 0.01 * np.pi * w / (4 * np.sin(w))           # flat-top height for unit fundamental
    assert np.allclose(np.abs(top), h_top, rtol=2e-3)
    psi = trapezoid_flux_harmonics(120, 13)
    assert psi[0] == 1 and abs(psi[1]) == 0 and abs(psi[2]) > 0


def test_equivalent_star_of_delta():
    """Delta winding flux = difference of the equivalent-star phase fluxes."""
    m = DriveMachine.from_parameters(2, 0.3, 1e-3, 0.05, emf={3: 0.1, 5: 0.05, 7: 0.02}, connection="delta")
    c = m.star_psi_h
    n = np.arange(1, c.size + 1)
    off = m.star["angle_offset"]
    for th in (0.2, 1.9, 4.0):
        ths = th + off
        a = (c * np.exp(1j * n * ths)).real.sum()
        b = (c * np.exp(1j * n * (ths - 2 * np.pi / 3))).real.sum()
        psi_w = m.psi_abc(th)[0]
        third = (m.psi_h[2] * np.exp(3j * th)).real      # triplen part is not visible at the terminals
        assert a - b == pytest.approx(psi_w - third, abs=1e-12)
    assert m.star["psi_m"] == pytest.approx(0.05 / np.sqrt(3))
    assert abs(c[0].imag) < 1e-15


def test_dq_emf_of_sinusoidal_machine():
    m = DriveMachine.from_parameters(4, 0.1, 1e-4, 0.01)
    dq = DQModel(m)
    for th in (0.0, 1.0, 2.5):
        kd, kq = dq.emf_dq(th)
        assert abs(kd) < 1e-15 and kq == pytest.approx(0.01)


def test_from_spm_matches_core_model():
    from motorlab.design import example_design, load_design
    core, _, _ = load_design(example_design())
    m = DriveMachine.from_spm(core)
    assert m.p == core.p
    assert m.R == pytest.approx(core.phase_resistance(20.0))
    assert m.star["psi_m"] == pytest.approx(core.psi_m_star())
    assert m.kt == pytest.approx(core.kt_per_amp_peak())
    assert m.star["Ld"] == pytest.approx(core.inductance_star())
    # flux linkage and EMF waveforms of all three windings agree with the core model
    a0 = core.d_axis_angle()
    for th in np.linspace(0, 2 * np.pi, 17):
        alpha = th / m.p + a0
        assert np.allclose(m.psi_abc(th), core.flux_linkage(alpha)[:, 0], atol=1e-9 * 1 + 1e-6 * m.psi_m)
        assert np.allclose(m.p * m.dpsi_abc(th), core.dpsi_dalpha(alpha)[:, 0], atol=1e-6 * m.p * m.psi_m)
        assert m.cogging(th / m.p) == pytest.approx(float(core.cogging_torque(alpha)[0]), abs=1e-6 * core.cogging_peak() + 1e-12)
    # torque with sinusoidal current equals the core torque waveform mean
    tw = core.torque_waveform(5.0, "sine", with_cogging=False)
    T = np.mean([m.torque(park_inv(th) @ np.array([0.0, 5.0, 0.0]), th) - m.cogging(th / m.p)
                 for th in np.linspace(0, 2 * np.pi, 360, endpoint=False)])
    assert T == pytest.approx(tw["mean"], rel=1e-6)
