"""Shared designs and helpers for the build tests."""
import copy

BASE_GEOM = dict(slots=12, poles=10, stator_gap_radius=0.025, airgap=0.0008,
                 magnet_thickness=0.003, stack_length=0.03, tooth_width=0.006,
                 slot_depth=0.011, stator_yoke=0.005, rotor_yoke=0.005,
                 slot_opening=0.0025, magnet_arc_ratio=0.8)
BASE_WIND = dict(turns_per_coil=20, wire_diameter=0.5e-3, strands=2)


def make_design(rotor="inner", slots=12, poles=10, **kw):
    """Design dict; keyword arguments go to geometry or winding by name."""
    geo = dict(BASE_GEOM, slots=slots, poles=poles, rotor_type=rotor)
    wnd = dict(BASE_WIND)
    wkeys = {"turns_per_coil", "wire_diameter", "strands", "parallel_paths", "connection",
             "layers", "coil_span", "slot_liner", "end_extension", "insulation_grade"}
    for k, v in kw.items():
        (wnd if k in wkeys else geo)[k] = v
    return {"machine_type": "spm", "name": f"{slots}s{poles}p {rotor}", "geometry": geo,
            "winding": wnd, "magnet": "N42", "steel": "M270-35A", "rotor_steel": "MildSteel"}


# a spread of machines: concentrated / distributed, inner / outer, 1 and 2 layers,
# with and without tooth tips
CASES = {
    "12s10p_inner": make_design("inner", 12, 10),
    "12s14p_outer": make_design("outer", 12, 14),
    "9s6p_outer": make_design("outer", 9, 6, tooth_width=0.007),
    "12s14p_lrk": make_design("outer", 12, 14, layers=1),
    "36s4p_inner": make_design("inner", 36, 4, stator_gap_radius=0.04, tooth_width=0.0035,
                               slot_depth=0.014, stator_yoke=0.012, rotor_yoke=0.012,
                               slot_opening=0.0022, turns_per_coil=12, wire_diameter=0.56e-3,
                               strands=1),
    "24s4p_single": make_design("inner", 24, 4, stator_gap_radius=0.035, tooth_width=0.004,
                                slot_depth=0.012, stator_yoke=0.01, rotor_yoke=0.01,
                                slot_opening=0.002, layers=1, turns_per_coil=15, strands=1),
    "12s8p_open_slot": make_design("inner", 12, 8, slot_opening=0.0075, tooth_width=0.0055),
    "18s16p_outer": make_design("outer", 18, 16, stator_gap_radius=0.04, tooth_width=0.006),
}


def point_in_profile(profile, x, y, tol=0.002):
    """Even-odd point-in-region test on the finely tessellated loops."""
    inside = False
    for loop in profile.loops:
        pts = loop.polygon(tol)
        n = len(pts)
        for i in range(n):
            (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % n]
            if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
                inside = not inside
    return inside
