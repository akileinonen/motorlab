"""Dependency-free STEP (ISO 10303-21, AP214) writer for extruded profiles.

Each :class:`~motorlab.buildkit.parts.Body` becomes an exact boundary
representation: planar end caps, a planar side face for every straight
segment and a cylindrical side face for every arc, with true circular edges.
CAD systems therefore see real cylinders (bores, slot bottoms, tooth faces)
that can be dimensioned, mated and machined, not triangle soup.

Orientation rules used below (material is on the left of every loop, see
:class:`~motorlab.buildkit.profile.Profile`):

* top cap: plane normal +z, loops as stored;
* bottom cap: same plane sense flag reversed, loops traversed backwards;
* side face of a segment: outward normal is to the right of travel.  Its edge
  loop is bottom edge forward, vertical edge up, top edge backward, vertical
  edge down, which is counter-clockwise seen from outside.  For an arc the
  cylinder's own normal points away from its axis, which is outward exactly
  when the arc is counter-clockwise, so ``same_sense = seg.ccw``.

Files are checked in the test-suite by reading them back with Open CASCADE
(valid closed solid, volume equal to profile area times height).
"""
from __future__ import annotations

from datetime import datetime, timezone
from math import hypot


def _r(v: float) -> str:
    s = f"{v:.9f}".rstrip("0")
    if s in ("-0.", "-."):
        s = "0."
    return s


class _Writer:
    def __init__(self):
        self.lines: list[str] = []
        self._cache: dict = {}

    def add(self, text: str) -> str:
        self.lines.append(text)
        return f"#{len(self.lines)}"

    def cached(self, text: str) -> str:
        ref = self._cache.get(text)
        if ref is None:
            ref = self._cache[text] = self.add(text)
        return ref

    def point(self, x, y, z) -> str:
        return self.cached(f"CARTESIAN_POINT('',({_r(x)},{_r(y)},{_r(z)}))")

    def direction(self, x, y, z) -> str:
        return self.cached(f"DIRECTION('',({_r(x)},{_r(y)},{_r(z)}))")

    def axis(self, origin, zdir=(0, 0, 1), xdir=(1, 0, 0)) -> str:
        return self.add(f"AXIS2_PLACEMENT_3D('',{self.point(*origin)},"
                        f"{self.direction(*zdir)},{self.direction(*xdir)})")


def _b(flag: bool) -> str:
    return ".T." if flag else ".F."


def _solid(w: _Writer, body, name: str) -> str:
    z0, z1 = body.z0, body.z0 + body.height
    faces: list[str] = []
    top_bounds, bot_bounds = [], []
    for li, loop in enumerate(body.profile.loops):
        segs = loop.segs
        n = len(segs)
        vb = [w.add(f"VERTEX_POINT('',{w.point(s.p0[0], s.p0[1], z0)})") for s in segs]
        vt = [w.add(f"VERTEX_POINT('',{w.point(s.p0[0], s.p0[1], z1)})") for s in segs]
        ev = []
        for i, s in enumerate(segs):
            line = w.add(f"LINE('',{w.point(s.p0[0], s.p0[1], z0)},"
                         f"{w.add(f'VECTOR({chr(39)}{chr(39)},{w.direction(0, 0, 1)},1.)')})")
            ev.append(w.add(f"EDGE_CURVE('',{vb[i]},{vt[i]},{line},.T.)"))
        eb, et = [], []
        for i, s in enumerate(segs):
            j = (i + 1) % n
            for z, verts, store in ((z0, vb, eb), (z1, vt, et)):
                if s.is_arc:
                    curve = w.add(f"CIRCLE('',{w.axis((s.center[0], s.center[1], z))},"
                                  f"{_r(s.radius)})")
                    sense = s.ccw
                else:
                    dx, dy = s.p1[0] - s.p0[0], s.p1[1] - s.p0[1]
                    ln = hypot(dx, dy)
                    vec = w.add(f"VECTOR('',{w.direction(dx / ln, dy / ln, 0)},1.)")
                    curve = w.add(f"LINE('',{w.point(s.p0[0], s.p0[1], z)},{vec})")
                    sense = True
                store.append(w.add(f"EDGE_CURVE('',{verts[i]},{verts[j]},{curve},{_b(sense)})"))

        def oe(edge, fwd):
            return w.add(f"ORIENTED_EDGE('',*,*,{edge},{_b(fwd)})")

        # side faces
        for i, s in enumerate(segs):
            j = (i + 1) % n
            loop_ref = w.add("EDGE_LOOP('',(%s))" % ",".join(
                [oe(eb[i], True), oe(ev[j], True), oe(et[i], False), oe(ev[i], False)]))
            bound = w.add(f"FACE_OUTER_BOUND('',{loop_ref},.T.)")
            if s.is_arc:
                surf = w.add(f"CYLINDRICAL_SURFACE('',{w.axis((s.center[0], s.center[1], z0))},"
                             f"{_r(s.radius)})")
                sense = s.ccw
            else:
                dx, dy = s.p1[0] - s.p0[0], s.p1[1] - s.p0[1]
                ln = hypot(dx, dy)
                surf = w.add("PLANE('',%s)" % w.axis((s.p0[0], s.p0[1], z0),
                                                    (dy / ln, -dx / ln, 0), (dx / ln, dy / ln, 0)))
                sense = True
            faces.append(w.add(f"ADVANCED_FACE('',({bound}),{surf},{_b(sense)})"))
        kind = "FACE_OUTER_BOUND" if li == 0 else "FACE_BOUND"
        top_loop = w.add("EDGE_LOOP('',(%s))" % ",".join(oe(e, True) for e in et))
        top_bounds.append(w.add(f"{kind}('',{top_loop},.T.)"))
        bot_loop = w.add("EDGE_LOOP('',(%s))" % ",".join(oe(e, False) for e in reversed(eb)))
        bot_bounds.append(w.add(f"{kind}('',{bot_loop},.T.)"))
    top_plane = w.add("PLANE('',%s)" % w.axis((0, 0, z1)))
    bot_plane = w.add("PLANE('',%s)" % w.axis((0, 0, z0)))
    faces.append(w.add(f"ADVANCED_FACE('',({','.join(top_bounds)}),{top_plane},.T.)"))
    faces.append(w.add(f"ADVANCED_FACE('',({','.join(bot_bounds)}),{bot_plane},.F.)"))
    shell = w.add(f"CLOSED_SHELL('',({','.join(faces)}))")
    return w.add(f"MANIFOLD_SOLID_BREP('{name}',{shell})")


def step_text(part, timestamp: str | None = None) -> str:
    """STEP file content for a :class:`~motorlab.buildkit.parts.Part` (millimetres)."""
    w = _Writer()
    name = part.name.replace("'", "")
    ctx = w.add("APPLICATION_CONTEXT('core data for automotive mechanical design processes')")
    w.add(f"APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,{ctx})")
    pctx = w.add(f"PRODUCT_CONTEXT('',{ctx},'mechanical')")
    prod = w.add(f"PRODUCT('{name}','{name}','',({pctx}))")
    w.add(f"PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,({prod}))")
    pdf = w.add(f"PRODUCT_DEFINITION_FORMATION('','',{prod})")
    pdc = w.add(f"PRODUCT_DEFINITION_CONTEXT('part definition',{ctx},'design')")
    pd = w.add(f"PRODUCT_DEFINITION('design','',{pdf},{pdc})")
    pds = w.add(f"PRODUCT_DEFINITION_SHAPE('','',{pd})")
    mm = w.add("(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.))")
    rad = w.add("(NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.))")
    sr = w.add("(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT())")
    unc = w.add(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-6),{mm},"
                "'distance_accuracy_value','confusion accuracy')")
    gctx = w.add(f"(GEOMETRIC_REPRESENTATION_CONTEXT(3) "
                 f"GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT(({unc})) "
                 f"GLOBAL_UNIT_ASSIGNED_CONTEXT(({mm},{rad},{sr})) "
                 f"REPRESENTATION_CONTEXT('',''))")
    origin = w.axis((0, 0, 0))
    solids = [_solid(w, b, f"{name}_{i + 1}" if len(part.bodies) > 1 else name)
              for i, b in enumerate(part.bodies)]
    rep = w.add(f"ADVANCED_BREP_SHAPE_REPRESENTATION('{name}',({origin},{','.join(solids)}),{gctx})")
    w.add(f"SHAPE_DEFINITION_REPRESENTATION({pds},{rep})")
    ts = timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    head = ["ISO-10303-21;", "HEADER;",
            "FILE_DESCRIPTION(('motorlab extruded part, units mm'),'2;1');",
            f"FILE_NAME('{name}.step','{ts}',('motorlab'),(''),'motorlab.buildkit','motorlab','');",
            "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));",
            "ENDSEC;", "DATA;"]
    body = [f"#{i + 1}={t};" for i, t in enumerate(w.lines)]
    return "\n".join(head + body + ["ENDSEC;", "END-ISO-10303-21;"]) + "\n"


def write_step(path, part, timestamp: str | None = None) -> None:
    with open(path, "w", encoding="ascii") as f:
        f.write(step_text(part, timestamp))
