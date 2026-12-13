"""Geometry kernel and part profiles: exact areas against closed forms."""
from math import cos, pi, sin, sqrt

import numpy as np
import pytest

from motorlab.buildkit import parts as P
from motorlab.buildkit.plan import resolve, exact_slot_area
from motorlab.buildkit.profile import (Loop, Path, Profile, ProfileError, Seg, circle_loop,
                                    on_circle, polygon_loop, rounded_rect_loop)

from build_helpers import make_design, point_in_profile


def test_circle_area_length_bbox():
    c = circle_loop(7.5, 2.0, -1.0)
    assert c.area() == pytest.approx(pi * 7.5 ** 2, rel=1e-13)
    assert c.length() == pytest.approx(2 * pi * 7.5, rel=1e-13)
    assert c.bbox() == pytest.approx((-5.5, -8.5, 9.5, 6.5))
    assert c.circle() == ((2.0, -1.0), 7.5)
    assert c.reversed().area() == pytest.approx(-pi * 7.5 ** 2, rel=1e-13)


@pytest.mark.parametrize("sweep_deg", [10, 90, 179, 181, 270, 350])
def test_circular_segment_area_any_sweep(sweep_deg):
    """Chord + arc encloses the circular segment r^2 (phi - sin phi)/2, also beyond 180 deg."""
    r, phi = 3.0, np.radians(sweep_deg)
    a, b = (r, 0.0), (r * cos(phi), r * sin(phi))
    loop = Loop([Seg(a, b, (0, 0), True), Seg(b, a)])
    assert loop.area() == pytest.approx(0.5 * r * r * (phi - sin(phi)), rel=1e-12)
    # the same region traced the other way round with a clockwise arc
    loop2 = Loop([Seg(a, b), Seg(b, a, (0, 0), False)])
    assert loop2.area() == pytest.approx(-0.5 * r * r * (phi - sin(phi)), rel=1e-12)
    assert Seg(a, b, (0, 0), True).length == pytest.approx(r * phi)


def test_rounded_rect_area_and_tessellation_converges():
    L, W, r = 30.0, 12.0, 3.0
    loop = rounded_rect_loop(L, W, r)
    exact = L * W - (4 - pi) * r * r
    assert loop.area() == pytest.approx(exact, rel=1e-12)
    for tol, bound in ((0.1, 2e-2), (0.001, 2e-4)):
        pts = np.array(loop.polygon(tol))
        x, y = pts[:, 0], pts[:, 1]
        poly = 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))
        assert 0 < exact - poly < bound * exact      # inscribed polygon is always smaller


def test_profile_normalises_orientation_and_rejects_open_loops():
    p = Profile(circle_loop(10).reversed(), [circle_loop(3)])
    assert p.outer.is_ccw and not p.holes[0].is_ccw
    assert p.area() == pytest.approx(pi * (100 - 9))
    assert p.cut_length() == pytest.approx(2 * pi * 13)
    with pytest.raises(ProfileError):
        Loop([Seg((0, 0), (1, 0)), Seg((1, 0.5), (0, 0))])
    with pytest.raises(ProfileError):
        Seg((1, 0), (0, 2), (0, 0))               # end points on different radii


def test_bulge_is_tan_quarter_sweep():
    s = Seg((1, 0), (0, 1), (0, 0), True)
    assert s.bulge == pytest.approx(np.tan(pi / 8))
    assert s.reversed().bulge == pytest.approx(-np.tan(pi / 8))


# ---------------------------------------------------------------------------
def test_stator_area_matches_closed_form_and_simulator(design):
    g = resolve(design).geometry
    prof = P.stator_profile(g)
    exact = P.stator_area_exact(g)
    assert prof.area() == pytest.approx(exact, rel=1e-11)
    v = g.volumes()                                # the simulator's (approximate) iron volume
    sim = (v["teeth"] + v["stator_yoke"]) / g.stack_length * 1e6
    assert prof.area() == pytest.approx(sim, rel=0.01)
    w, h = prof.size()
    D = 2e3 * max(g.R_stator_back, g.R_s)       # slot openings may sit on the axes
    assert 0.99 * D < max(w, h) <= D + 1e-9


def test_stator_area_by_monte_carlo():
    """Independent of the Green's-theorem area: count random points inside."""
    g = resolve(make_design("inner")).geometry
    prof = P.stator_profile(g)
    R = g.R_stator_back * 1e3
    rng = np.random.default_rng(1)
    n = 12000
    pts = rng.uniform(-R, R, size=(n, 2))
    hits = sum(point_in_profile(prof, x, y, tol=0.02) for x, y in pts)
    est = hits / n * (2 * R) ** 2
    sigma = (2 * R) ** 2 * sqrt(hits / n * (1 - hits / n) / n)
    assert abs(est - prof.area()) < 4 * sigma


def test_stator_material_is_where_the_simulator_puts_it(design):
    g = resolve(design).geometry
    prof = P.stator_profile(g)
    Qs = g.slots
    Rmid, Ryoke = g.R_slot_mid * 1e3, 0.5 * (g.R_slot_bottom + g.R_stator_back) * 1e3
    Rtip = 0.5 * (g.R_s + g.R_slot_top) * 1e3
    for k in range(Qs):
        slot, tooth = 2 * pi * k / Qs, 2 * pi * (k + 0.5) / Qs
        assert not point_in_profile(prof, Rmid * cos(slot), Rmid * sin(slot))      # slot is open
        assert point_in_profile(prof, Rmid * cos(tooth), Rmid * sin(tooth))        # tooth is steel
        assert point_in_profile(prof, Ryoke * cos(slot), Ryoke * sin(slot))        # yoke behind slot
        assert not point_in_profile(prof, Rtip * cos(slot), Rtip * sin(slot))      # slot opening
        # just inside the tooth flank and just outside it, at mid slot depth
        for side in (-1, 1):
            xin = on_circle(Rmid, side * (0.5 * g.tooth_width * 1e3 - 0.01), tooth)
            xout = on_circle(Rmid, side * (0.5 * g.tooth_width * 1e3 + 0.01), tooth)
            assert point_in_profile(prof, *xin) and not point_in_profile(prof, *xout)
        # edge of the slot opening
        e_in = on_circle(Rtip, 0.5 * g.slot_opening * 1e3 + 0.01, slot)
        e_out = on_circle(Rtip, 0.5 * g.slot_opening * 1e3 - 0.01, slot)
        has_tip = g.slot_opening < g.slot_width_top
        assert point_in_profile(prof, *e_in) == has_tip
        assert not point_in_profile(prof, *e_out)


def test_exact_slot_area_close_to_simulator_and_consistent_with_profile(design):
    g = resolve(design).geometry
    assert exact_slot_area(g) == pytest.approx(g.slot_area, rel=0.01)
    # annulus between slot top and slot bottom = teeth + slots
    Rt, Rb = g.R_slot_top * 1e3, g.R_slot_bottom * 1e3
    yoke = pi * abs((g.R_stator_back * 1e3) ** 2 - Rb ** 2)
    tips = P.stator_area_exact(g) - yoke - (pi * abs(Rb ** 2 - Rt ** 2)
                                             - g.slots * exact_slot_area(g) * 1e6)
    assert tips >= -1e-9          # what is left is the tooth-tip ring, never negative


def test_rotor_profiles(design):
    g = resolve(design).geometry
    ring = pi * abs(g.R_r ** 2 - g.R_rotor_back ** 2) * 1e6
    assert P.rotor_profile(g).area() == pytest.approx(ring, rel=1e-12)
    assert P.rotor_profile(g).area() == pytest.approx(g.volumes()["rotor_yoke"] / g.stack_length * 1e6)
    h, clr = 1.0, 0.1
    ribbed = P.rotor_profile(g, rib_height=h, clearance=clr)
    Rr = g.R_r * 1e3
    gap = 2 * pi / g.poles * (1 - g.magnet_arc_ratio) - 2 * clr / Rr
    rib = 0.5 * gap * abs((Rr + g.sgn * h) ** 2 - Rr ** 2)
    assert ribbed.area() == pytest.approx(ring + g.poles * rib, rel=1e-11)


def test_magnet_fixture_pockets_clear_the_magnets_and_fingers_sit_between(design):
    g = resolve(design).geometry
    clr = 0.15
    fx = P.magnet_fixture_profile(g, clearance=clr, wall=3.0)
    Rr, Rm = g.R_r * 1e3, g.R_m * 1e3
    half = 0.5 * g.magnet_arc_ratio * 2 * pi / g.poles
    for k in range(g.poles):
        th = 2 * pi * k / g.poles
        for R in (Rr, 0.5 * (Rr + Rm), Rm):                 # all over the magnet section
            for a in (th - half, th, th + half):
                assert not point_in_profile(fx, R * cos(a), R * sin(a))
        mid = th + pi / g.poles                               # between two magnets
        assert point_in_profile(fx, 0.5 * (Rr + Rm) * cos(mid), 0.5 * (Rr + Rm) * sin(mid))
        # the finger must not rub on the rotor iron
        assert not point_in_profile(fx, Rr * cos(mid), Rr * sin(mid))
    md = P.magnet_dimensions(g)
    assert md["count"] == g.poles
    assert md["volume_each_mm3"] * g.poles == pytest.approx(g.volumes()["magnets"] * 1e9, rel=1e-9)


def test_block_magnet_fixture_and_touching_magnets():
    g = resolve(make_design("inner", 12, 10)).geometry
    w = 10.0
    fx = P.magnet_fixture_profile(g, clearance=0.2, block_width=w)
    Rr, h = g.R_r * 1e3, g.magnet_thickness * 1e3
    for k in range(g.poles):
        th = 2 * pi * k / g.poles
        for x, y in ((Rr, -w / 2), (Rr, w / 2), (Rr + h, -w / 2), (Rr + h, w / 2)):
            X, Y = x * cos(th) - y * sin(th), x * sin(th) + y * cos(th)
            assert not point_in_profile(fx, X, Y)             # block corners are free
    g2 = resolve(make_design("inner", 12, 10, magnet_arc_ratio=1.0)).geometry
    with pytest.raises(ProfileError):
        P.magnet_fixture_profile(g2)
    names = [p.name for p in P.all_parts(g2)]
    assert "magnet_fixture" not in names and "stator_core" in names


def test_bolt_holes_and_shaft():
    g = resolve(make_design("inner")).geometry
    base = P.stator_profile(g)
    pcd = 2e3 * (g.R_slot_bottom + 0.5 * g.stator_yoke)
    holed = P.stator_profile(g, bolt_holes=(6, pcd, 3.0))
    assert base.area() - holed.area() == pytest.approx(6 * pi * 1.5 ** 2)
    with pytest.raises(ProfileError):
        P.stator_profile(g, bolt_holes=(6, pcd, 12.0))
    solid = P.rotor_profile(g, shaft_diameter=8.0)
    assert solid.area() == pytest.approx(pi * ((g.R_r * 1e3) ** 2 - 16.0))


def test_coil_former_fits_the_tooth(design):
    inp = resolve(design)
    g, w, wd = inp.geometry, inp.wspec, inp.winding
    d = P.coil_dimensions(g, w.layers, wd.coil_span, w.slot_liner, w.end_extension)
    if wd.is_concentrated:
        assert d["inner_width_mm"] == pytest.approx((g.tooth_width + 2 * w.slot_liner) * 1e3)
    else:
        assert d["inner_width_mm"] > 0
    assert d["inner_length_mm"] == pytest.approx((g.stack_length + 2 * w.end_extension) * 1e3)
    core, cheek = P.coil_former_parts(g, w.layers, wd.coil_span, w.slot_liner, w.end_extension)
    cl, cw, ch = core.bbox()                      # x = along the stack, y = across the coil
    assert cw >= d["inner_width_mm"] and cl >= d["inner_length_mm"]
    assert ch == pytest.approx(d["radial_height_mm"])
    assert cheek.quantity == 2 and cheek.bbox()[1] > cw and cheek.bbox()[0] > cl
