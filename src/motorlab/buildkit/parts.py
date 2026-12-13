"""Buildable parts derived from an :class:`~motorlab.pmsm.geometry.SPMGeometry`.

Everything here is in **millimetres** and in the simulator's frame: slot ``s``
is centred at ``2*pi*s/Qs``, tooth ``s`` sits between slots ``s`` and ``s+1``,
and at rotor angle zero the centre of pole 0 (a north pole) is at angle zero.
The cross-sections are exactly the ones the field models assume (parallel-sided
teeth, tips of constant radial height, parallel-sided slot openings, concentric
slot bottoms), so a lamination cut from the DXF is the simulated machine.

2D profiles (:func:`stator_profile`, :func:`rotor_profile`, ...) feed the DXF
export; :class:`Part` objects are stacks of extruded profiles for STEP and STL.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import asin, pi, hypot, sin, sqrt

from .profile import (Loop, Path, Profile, ProfileError, bolt_circle, circle_loop,
                      on_circle, polar, rounded_rect_loop)

MM = 1e3


@dataclass
class Body:
    profile: Profile
    z0: float
    height: float

    @property
    def volume(self) -> float:
        return self.profile.area() * self.height


@dataclass
class Part:
    name: str                      # file stem
    title: str
    description: str
    bodies: list[Body]
    process: str = "print"         # "print" | "cut" | "machine"
    material: str = ""
    quantity: int = 1
    notes: list[str] = field(default_factory=list)

    @property
    def volume(self) -> float:
        """Volume in mm^3 (bodies are stacked, they do not overlap)."""
        return sum(b.volume for b in self.bodies)

    def bbox(self) -> tuple[float, float, float]:
        xs0, ys0, xs1, ys1 = zip(*(b.profile.bbox() for b in self.bodies))
        z0 = min(b.z0 for b in self.bodies)
        z1 = max(b.z0 + b.height for b in self.bodies)
        return max(xs1) - min(xs0), max(ys1) - min(ys0), z1 - z0

    def summary(self) -> dict:
        sx, sy, sz = self.bbox()
        return {"name": self.name, "title": self.title, "description": self.description,
                "process": self.process, "material": self.material, "quantity": self.quantity,
                "size_mm": [round(sx, 3), round(sy, 3), round(sz, 3)],
                "volume_cm3": round(self.volume / 1e3, 4), "notes": list(self.notes)}


# ---------------------------------------------------------------------------
# stator
# ---------------------------------------------------------------------------
def _toothed_loop(g) -> Loop:
    """The slotted boundary of the stator, traced with increasing angle."""
    Qs = g.slots
    Rs, Rt, Rb = g.R_s * MM, g.R_slot_top * MM, g.R_slot_bottom * MM
    wt, bo = g.tooth_width * MM, g.slot_opening * MM
    tip = g.tooth_tip_height > 0 and (
        asin(0.5 * bo / Rt) < pi / Qs - asin(0.5 * wt / Rt) - 1e-9)
    path = None
    for k in range(Qs):
        th_slot = 2 * pi * k / Qs
        th_tooth = 2 * pi * (k + 0.5) / Qs
        th_next = 2 * pi * (k + 1) / Qs
        p1 = on_circle(Rb, -0.5 * wt, th_tooth)          # slot-bottom corner, slot k side
        if path is None:
            path = Path(p1)
        else:
            path.arc(p1)                                  # slot bottom of slot k
        if tip:
            path.line(on_circle(Rt, -0.5 * wt, th_tooth))            # tooth flank
            path.arc(on_circle(Rt, +0.5 * bo, th_slot), ccw=False)   # underside of the tip
            path.line(on_circle(Rs, +0.5 * bo, th_slot))             # side of the slot opening
            path.arc(on_circle(Rs, -0.5 * bo, th_next))              # tooth face at the air gap
            path.line(on_circle(Rt, -0.5 * bo, th_next))
            path.arc(on_circle(Rt, +0.5 * wt, th_tooth), ccw=False)
        else:                                             # open slot: no tooth tips
            path.line(on_circle(Rs, -0.5 * wt, th_tooth))
            path.arc(on_circle(Rs, +0.5 * wt, th_tooth))
        path.line(on_circle(Rb, +0.5 * wt, th_tooth))
    path.arc(path.start)                                  # slot bottom of slot 0
    return path.close()


def stator_profile(g, bolt_holes: tuple[int, float, float] | None = None) -> Profile:
    """Stator lamination.  ``bolt_holes = (count, pitch_diameter_mm, hole_diameter_mm)``
    adds a bolt circle in the yoke, with the holes centred behind teeth."""
    toothed = _toothed_loop(g)
    back = circle_loop(g.R_stator_back * MM)
    if g.rotor_type == "inner":
        prof = Profile(back, [toothed], "stator_lamination")
    else:
        prof = Profile(toothed, [back], "stator_lamination")
    if bolt_holes:
        n, pcd, dia = bolt_holes
        lo, hi = sorted((g.R_slot_bottom * MM, g.R_stator_back * MM))
        if not (lo < 0.5 * pcd - 0.5 * dia and 0.5 * pcd + 0.5 * dia < hi):
            raise ProfileError("bolt holes do not fit inside the stator yoke")
        prof = prof.with_holes(bolt_circle(n, 0.5 * pcd, dia, phase=pi / g.slots))
    return prof


def stator_area_exact(g) -> float:
    """Closed-form lamination area [mm^2] for cross-checking the traced profile.

    Ring between slot bottom and stator back, plus per tooth the area between
    two concentric circles inside a strip of width w,
    ``S(R, w) = (w/2) sqrt(R^2 - w^2/4) + R^2 asin(w / 2R)`` being the area of
    the part of a disc of radius R within the strip on one side of the centre.
    """
    Qs = g.slots
    Rs, Rt, Rb, Rk = (g.R_s * MM, g.R_slot_top * MM, g.R_slot_bottom * MM,
                      g.R_stator_back * MM)
    wt, bo = g.tooth_width * MM, g.slot_opening * MM

    def S(R, w):
        return 0.5 * w * sqrt(R * R - 0.25 * w * w) + R * R * asin(0.5 * w / R)

    yoke = pi * abs(Rk * Rk - Rb * Rb)
    tip = g.tooth_tip_height > 0 and (
        asin(0.5 * bo / Rt) < pi / Qs - asin(0.5 * wt / Rt) - 1e-9)
    if tip:
        body = abs(S(Rb, wt) - S(Rt, wt))
        tips = pi * abs(Rt * Rt - Rs * Rs) / Qs - abs(S(Rt, bo) - S(Rs, bo))
    else:
        body = abs(S(Rb, wt) - S(Rs, wt))
        tips = 0.0
    return yoke + Qs * (body + tips)


# ---------------------------------------------------------------------------
# rotor
# ---------------------------------------------------------------------------
def _castellated_loop(n: int, R_pole: float, R_gap: float, half_angle: float | None = None,
                      half_width: float | None = None) -> Loop:
    """Closed loop alternating between radius ``R_pole`` (centred on each of the
    ``n`` pole axes) and ``R_gap`` (between poles).  The step between them is a
    radial line (``half_angle`` given) or a line parallel to the pole axis at
    ``half_width`` (for rectangular block magnets)."""
    def pt(R, k, side):
        th = 2 * pi * k / n
        if half_width is not None:
            return on_circle(R, side * half_width, th)
        return polar(R, th + side * half_angle)

    path = Path(pt(R_pole, 0, -1))
    for k in range(n):
        path.arc(pt(R_pole, k, +1))
        path.line(pt(R_gap, k, +1))
        path.arc(pt(R_gap, k + 1, -1))
        path.line(pt(R_pole, k + 1, -1))
    return path.close()


def magnet_dimensions(g) -> dict:
    """Arc (bread-loaf) magnet dimensions in mm, as ordered from a supplier."""
    Ro, Ri = sorted((g.R_m * MM, g.R_r * MM), reverse=True)
    ang = g.magnet_arc_ratio * 2 * pi / g.poles
    return {
        "count": g.poles, "outer_radius_mm": Ro, "inner_radius_mm": Ri,
        "thickness_mm": Ro - Ri, "arc_angle_deg": ang * 180 / pi,
        "length_mm": g.stack_length * MM,
        "chord_width_outer_mm": 2 * Ro * (1.0 if ang >= pi else sin(ang / 2)),
        "magnetization": g.magnetization,
        "volume_each_mm3": 0.5 * ang * (Ro * Ro - Ri * Ri) * g.stack_length * MM,
        "polarity": "half magnetised north-out, half south-out (alternate around the rotor)",
    }


def rotor_profile(g, shaft_diameter: float | None = None, rib_height: float = 0.0,
                  clearance: float = 0.1) -> Profile:
    """Rotor back-iron lamination (or printable rotor body).

    ``rib_height`` (mm) adds locating ribs between the magnets; keep ribs in
    steel low (they shunt magnet flux), in a printed plastic rotor they are free.
    ``shaft_diameter`` (mm, inner rotor only) overrides the bore.
    """
    Rr, Rback = g.R_r * MM, g.R_rotor_back * MM
    if rib_height > 0:
        half = 0.5 * g.magnet_arc_ratio * 2 * pi / g.poles + clearance / Rr
        gap_arc = (2 * pi / g.poles - 2 * half) * Rr
        if gap_arc < 0.6:
            raise ProfileError("magnets are too close together for locating ribs "
                               f"(gap {gap_arc:.2f} mm); lower magnet_arc_ratio or drop the ribs")
        seat = _castellated_loop(g.poles, Rr, Rr + g.sgn * rib_height, half_angle=half)
    else:
        seat = circle_loop(Rr)
    if g.rotor_type == "inner":
        bore = Rback if shaft_diameter is None else 0.5 * shaft_diameter
        if bore >= Rr:
            raise ProfileError("shaft does not fit inside the rotor")
        return Profile(seat, [circle_loop(bore)] if bore > 0 else [], "rotor_lamination")
    return Profile(circle_loop(Rback), [seat], "rotor_lamination")


def magnet_fixture_profile(g, clearance: float = 0.15, wall: float = 3.0,
                           block_width: float | None = None) -> Profile:
    """Ring that spaces the magnets evenly while the glue cures.

    Inner rotor: the ring slides over the rotor core; its fingers sit between
    the magnets and an outer rim ties them together.  Outer rotor: a plug that
    fits inside the rotor can with fingers pointing outwards.  ``block_width``
    (mm) switches from arc magnets to rectangular blocks of that width.
    """
    n = g.poles
    Rr, Rm, s = g.R_r * MM, g.R_m * MM, g.sgn
    R_finger = Rr + s * clearance
    if block_width is None:
        half = 0.5 * g.magnet_arc_ratio * 2 * pi / n + clearance / min(Rr, Rm)
        finger = (2 * pi / n - 2 * half) * min(R_finger, Rm)
        R_pocket = Rm + s * clearance
        loop = None if finger < 0.8 else _castellated_loop(n, R_pocket, R_finger, half_angle=half)
    else:
        hw = 0.5 * block_width + clearance
        h = g.magnet_thickness * MM
        if s > 0:   # block sits on the core; its outer corners set the pocket depth
            R_pocket = hypot(Rr + h + clearance, hw)
        else:       # block corners touch the inside of the can
            R_pocket = sqrt(Rr * Rr - (0.5 * block_width) ** 2) - h - clearance
        finger = 2 * (pi / n - asin(hw / R_finger)) * R_finger
        loop = None if finger < 0.8 else _castellated_loop(n, R_pocket, R_finger, half_width=hw)
    if loop is None:
        raise ProfileError(
            f"no room for fixture fingers between the magnets ({finger:.2f} mm); "
            "with magnets this close they locate each other, use a feeler shim instead")
    if s > 0:
        return Profile(circle_loop(R_pocket + wall), [loop], "magnet_fixture")
    hole = R_pocket - wall
    return Profile(loop, [circle_loop(hole)] if hole >= 1.5 else [], "magnet_fixture")


# ---------------------------------------------------------------------------
# 3D parts
# ---------------------------------------------------------------------------
def stator_part(g, **kw) -> Part:
    L = g.stack_length * MM
    return Part("stator_core", "Stator core",
                "Stator extruded to the stack length. Print it for fit checks, winding "
                "practice or an ironless test motor; a printed plastic core carries no flux, "
                "so performance figures only apply to the laminated steel core.",
                [Body(stator_profile(g, **kw), 0.0, L)], "print", "PETG or ABS")


def rotor_part(g, shaft_diameter: float | None = None, rib_height: float | None = None,
               clearance: float = 0.1) -> Part:
    L = g.stack_length * MM
    if rib_height is None:
        rib_height = 0.5 * g.magnet_thickness * MM
    try:
        prof = rotor_profile(g, shaft_diameter, rib_height, clearance)
        ribs = True
    except ProfileError:
        prof = rotor_profile(g, shaft_diameter, 0.0, clearance)
        ribs = False
    notes = ["A printed rotor has no back iron: expect roughly half the air-gap flux "
             "of the simulated steel rotor unless you add a steel ring behind the magnets."]
    if ribs:
        notes.append(f"Ribs {rib_height:.2f} mm high locate the magnets.")
    return Part("rotor_body", "Rotor body with magnet seats",
                "Rotor extruded to the stack length" + (" with locating ribs between the magnets."
                                                        if ribs else "."),
                [Body(prof, 0.0, L)], "print", "PETG, ABS or machined steel", notes=notes)


def magnet_fixture_part(g, clearance: float = 0.15, wall: float = 3.0,
                        height: float | None = None, block_width: float | None = None) -> Part:
    L = g.stack_length * MM
    h = min(max(0.4 * L, 4.0), 12.0) if height is None else height
    prof = magnet_fixture_profile(g, clearance, wall, block_width)
    where = "over the rotor core" if g.rotor_type == "inner" else "into the rotor can"
    return Part("magnet_fixture", "Magnet alignment fixture",
                f"Slide {where}, drop one magnet into each pocket, glue, and pull the fixture "
                "off after the glue has set.",
                [Body(prof, 0.0, h)], "print", "PETG (glue does not stick well to it)",
                notes=[f"Pocket clearance {clearance:.2f} mm per side.",
                       "Wax the fingers or wrap them in tape so stray glue does not bond them.",
                       "Magnets alternate N and S: mark the outward face of each before gluing."])


def coil_dimensions(g, layers: int, coil_span: int, slot_liner: float,
                    end_extension: float) -> dict:
    """Inner opening and build of one coil in mm (for the former and the guide)."""
    concentrated = coil_span == 1
    liner = slot_liner * MM
    if concentrated:
        inner_w = g.tooth_width * MM + 2 * liner
        side_w = (0.5 if layers == 2 else 1.0) * g.slot_width_mean * MM - 1.5 * liner
    else:
        pitch_chord = 2 * g.R_slot_mid * MM * sin(pi * coil_span / g.slots)
        side_w = (0.5 if layers == 2 else 1.0) * g.slot_width_mean * MM - 1.5 * liner
        inner_w = pitch_chord - g.slot_width_mean * MM
    return {
        "inner_width_mm": inner_w,
        "inner_length_mm": g.stack_length * MM + 2 * end_extension * MM,
        "side_width_mm": max(side_w, 0.5),
        "radial_height_mm": g.slot_depth * MM - 2 * liner,
        "concentrated": concentrated,
    }


def coil_former_parts(g, layers: int = 2, coil_span: int = 1, slot_liner: float = 0.2e-3,
                      end_extension: float = 2e-3, clearance: float = 0.3,
                      bolt_diameter: float = 4.0, cheek_thickness: float = 3.0) -> list[Part]:
    """Bobbin for winding coils off the stator: one core and two cheeks on a bolt."""
    d = coil_dimensions(g, layers, coil_span, slot_liner, end_extension)
    w = d["inner_width_mm"] + 2 * clearance
    l = d["inner_length_mm"] + 2 * clearance
    r = min(0.5 * w, max(1.0, 0.25 * w))
    hole_d = bolt_diameter + 0.3
    core_holes = [circle_loop(0.5 * hole_d)] if min(w, l) > hole_d + 2.4 else []
    core = Profile(rounded_rect_loop(l, w, r), core_holes, "coil_former_core")
    margin = d["side_width_mm"] + 3.0
    cheek = Profile(rounded_rect_loop(l + 2 * margin, w + 2 * margin, r + margin),
                    list(core_holes), "coil_former_cheek")
    h = max(d["radial_height_mm"], 1.0)
    note = ("No bolt hole fits through this core: glue it to one cheek and clamp the other."
            if not core_holes else f"Clamp core and cheeks on an M{bolt_diameter:g} bolt; chuck "
            "the bolt in a hand drill or winder.")
    return [
        Part("coil_former_core", "Coil former core",
             f"Former for one coil: opening {d['inner_width_mm']:.2f} x "
             f"{d['inner_length_mm']:.2f} mm plus {clearance:.2f} mm clearance, "
             f"{h:.2f} mm high (the radial height of the coil).",
             [Body(core, 0.0, h)], "print", "PETG or PLA",
             notes=[note, "Lay four lengths of lacing cord or thin tape across the core "
                          "before winding so the finished coil can be tied before removal."]),
        Part("coil_former_cheek", "Coil former cheek",
             "Side plate of the coil former.", [Body(cheek, 0.0, cheek_thickness)],
             "print", "PETG or PLA", quantity=2),
    ]


def stator_holder_part(g, clearance: float = 0.2, wall: float = 4.0,
                       bolt_diameter: float = 5.0) -> Part:
    """Holder that keeps the stator steady while winding.

    Outer-rotor stator: a mandrel through the stator bore with a flange.
    Inner-rotor stator: a cup around the outside with an open centre.
    """
    L = g.stack_length * MM
    Rback, Rb = g.R_stator_back * MM, g.R_slot_bottom * MM
    if g.rotor_type == "outer":
        boss_r = Rback - clearance
        hole = 0.5 * (bolt_diameter + 0.3)
        holes = [circle_loop(hole)] if boss_r > hole + 1.6 else []
        flange_r = Rback + 0.8 * (Rb - Rback)
        flange = Profile(circle_loop(flange_r), [circle_loop(hole)] if holes else [], "flange")
        boss = Profile(circle_loop(boss_r), holes, "boss")
        return Part("stator_holder", "Stator winding mandrel",
                    "Push the stator onto the boss; clamp the flange or the bolt in a vise. "
                    "The flange stays inside the slot bottoms so every slot is open at both ends.",
                    [Body(flange, 0.0, 4.0), Body(boss, 4.0, L + 2.0)], "print", "PETG or PLA")
    base = Profile(circle_loop(Rback + clearance + wall), [circle_loop(Rb)], "base")
    cup = Profile(circle_loop(Rback + clearance + wall), [circle_loop(Rback + clearance)], "cup")
    return Part("stator_holder", "Stator winding cradle",
                "Set the stator into the cup; the open centre leaves teeth and slots "
                "reachable from both ends. Clamp the cup in a vise.",
                [Body(base, 0.0, 3.0), Body(cup, 3.0, min(0.6 * L, 20.0) + 1.0)],
                "print", "PETG or PLA")


def all_parts(g, wspec=None, coil_span: int = 1, options: dict | None = None) -> list[Part]:
    """Every printable part that can be built for this geometry.  Parts that do
    not apply (for example no room for fixture fingers) are skipped."""
    o = options or {}
    parts = [stator_part(g, bolt_holes=o.get("stator_bolt_holes")),
             rotor_part(g, o.get("shaft_diameter_mm"), o.get("rotor_rib_height_mm"))]
    try:
        parts.append(magnet_fixture_part(g, o.get("fixture_clearance_mm", 0.15),
                                         o.get("fixture_wall_mm", 3.0),
                                         o.get("fixture_height_mm"),
                                         o.get("magnet_block_width_mm")))
    except ProfileError:
        pass
    layers = getattr(wspec, "layers", 2)
    liner = getattr(wspec, "slot_liner", 0.2e-3)
    ext = getattr(wspec, "end_extension", 2e-3)
    try:
        parts.extend(coil_former_parts(g, layers, coil_span, liner, ext))
    except ProfileError:
        pass
    parts.append(stator_holder_part(g))
    return parts
