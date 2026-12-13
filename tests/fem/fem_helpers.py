"""Shared builders for the FEM tests (unique module name: no clash with other test folders)."""
from motorlab.pmsm.geometry import SPMGeometry
from motorlab.pmsm.machine import SPMMachine, WindingSpec

BASE = dict(slots=12, poles=10, stator_gap_radius=0.025, airgap=0.0007, magnet_thickness=0.003,
            stack_length=0.03, tooth_width=0.0075, slot_depth=0.012, stator_yoke=0.006,
            rotor_yoke=0.005, slot_opening=0.002)


def make_machine(winding=None, magnet="N42", **kw):
    d = dict(BASE)
    d.update(kw)
    w = dict(turns_per_coil=20, wire_diameter=0.5e-3)
    w.update(winding or {})
    return SPMMachine(SPMGeometry(**d), WindingSpec(**w), magnet=magnet)
