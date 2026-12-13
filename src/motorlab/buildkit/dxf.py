"""Minimal, dependency-free DXF (R12 / AC1009) writer for cutting profiles.

Each loop becomes one closed POLYLINE whose arcs are stored as bulges
(``bulge = tan(sweep/4)``), full circles become CIRCLE entities.  Closed
contours with true arcs are what laser and waterjet software wants: no gaps to
heal and no faceted curves.  Drawing units are millimetres.

Layers: ``OUTER`` (outside contour, cut last) and ``INNER`` (holes and slots,
cut first).
"""
from __future__ import annotations

from .profile import Profile


def _f(v: float) -> str:
    s = f"{v:.9f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def dxf_text(profiles, layer_colors=(("OUTER", 7), ("INNER", 1))) -> str:
    if isinstance(profiles, Profile):
        profiles = [profiles]
    boxes = [p.bbox() for p in profiles]
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    o: list[str] = []

    def w(*pairs):
        for code, val in pairs:
            o.append(str(code)); o.append(val if isinstance(val, str) else _f(val))

    w((999, "motorlab cutting profile, units: millimetres"))
    w((0, "SECTION"), (2, "HEADER"), (9, "$ACADVER"), (1, "AC1009"),
      (9, "$EXTMIN"), (10, x0), (20, y0), (30, 0.0),
      (9, "$EXTMAX"), (10, x1), (20, y1), (30, 0.0), (0, "ENDSEC"))
    w((0, "SECTION"), (2, "TABLES"),
      (0, "TABLE"), (2, "LTYPE"), (70, "1"),
      (0, "LTYPE"), (2, "CONTINUOUS"), (70, "0"), (3, "Solid line"), (72, "65"),
      (73, "0"), (40, 0.0), (0, "ENDTAB"),
      (0, "TABLE"), (2, "LAYER"), (70, str(len(layer_colors))))
    for name, color in layer_colors:
        w((0, "LAYER"), (2, name), (70, "0"), (62, str(color)), (6, "CONTINUOUS"))
    w((0, "ENDTAB"), (0, "ENDSEC"), (0, "SECTION"), (2, "ENTITIES"))
    for prof in profiles:
        for i, loop in enumerate(prof.loops):
            layer = "OUTER" if i == 0 else "INNER"
            circ = loop.circle()
            if circ:
                (cx, cy), r = circ
                w((0, "CIRCLE"), (8, layer), (10, cx), (20, cy), (30, 0.0), (40, r))
                continue
            w((0, "POLYLINE"), (8, layer), (66, "1"), (10, 0.0), (20, 0.0), (30, 0.0), (70, "1"))
            for s in loop.segs:
                w((0, "VERTEX"), (8, layer), (10, s.p0[0]), (20, s.p0[1]), (30, 0.0))
                if s.is_arc:
                    o.append("42"); o.append(f"{s.bulge:.12g}")
            w((0, "SEQEND"), (8, layer))
    w((0, "ENDSEC"), (0, "EOF"))
    return "\n".join(o) + "\n"


def write_dxf(path, profiles) -> None:
    with open(path, "w", encoding="ascii", newline="\r\n") as f:
        f.write(dxf_text(profiles))
