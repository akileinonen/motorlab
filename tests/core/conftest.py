import pytest
from motorlab import SPMGeometry, SPMMachine, WindingSpec


def make_machine(rotor="inner", slots=12, poles=10, saturation=False, **kw):
    geo = dict(slots=slots, poles=poles, stator_gap_radius=0.025, airgap=0.001,
               magnet_thickness=0.003, stack_length=0.03, tooth_width=0.006, slot_depth=0.010,
               stator_yoke=0.005, rotor_yoke=0.005, slot_opening=0.002, rotor_type=rotor,
               magnet_arc_ratio=0.8)
    wkw = dict(turns_per_coil=20, wire_diameter=0.5e-3, strands=2)
    for k, v in kw.items():
        (wkw if k in ("turns_per_coil", "wire_diameter", "strands", "parallel_paths",
                      "connection", "layers", "coil_span") else geo)[k] = v
    return SPMMachine(SPMGeometry(**geo), WindingSpec(**wkw), magnet="N42", saturation=saturation)


@pytest.fixture
def inner():
    return make_machine("inner")


@pytest.fixture
def outer():
    return make_machine("outer", poles=14)
