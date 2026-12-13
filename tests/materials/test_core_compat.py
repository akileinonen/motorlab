"""The library objects are drop-in replacements for core.materials Steel / Magnet."""
import pytest

import motorlab.materials as mat

motorlab = pytest.importorskip("motorlab")
if not hasattr(motorlab, "SPMMachine"):
    pytest.skip("core machine model not available", allow_module_level=True)
from motorlab import SPMGeometry, SPMMachine, WindingSpec  # noqa: E402


def _machine():
    geo = SPMGeometry(slots=12, poles=10, stator_gap_radius=0.025, airgap=0.001,
                      magnet_thickness=0.003, stack_length=0.03, tooth_width=0.004,
                      slot_depth=0.010, stator_yoke=0.005, rotor_yoke=0.005, slot_opening=0.002,
                      rotor_type="inner", magnet_arc_ratio=0.8)
    return SPMMachine(geo, WindingSpec(turns_per_coil=20, wire_diameter=0.5e-3, strands=2),
                      magnet="N42", saturation=True)


def test_analytic_model_accepts_library_materials():
    ref, m = _machine(), _machine()
    m.steel, m.magnet = mat.get_steel("M270-35A"), mat.get_magnet("N42")
    assert m.psi_m(60.0) == pytest.approx(ref.psi_m(60.0), rel=0.05)
    assert 0.5 < m.saturation_factor(60.0) <= 1.0
    d = m.demag_check(40.0, 100.0)
    assert d["B_knee"] == pytest.approx(m.magnet.B_knee(100.0))


def test_nonlinear_fem_converges_with_library_bh_curve():
    fem_mod = pytest.importorskip("motorlab.fem.polar")
    m = _machine()
    m.steel = mat.get_steel("M270-35A")
    sol = fem_mod.PolarFEM(m).solve(nonlinear=True)
    assert sol.converged and sol.iterations <= 15
    assert 1.2 < sol.B_tooth < 2.2
