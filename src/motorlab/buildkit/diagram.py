"""Printable SVG diagrams: stator cross-section with coil polarities, and the
connection schematic.  Pure string generation, no plotting library.

Both diagrams are drawn from the plan dict returned by
:func:`motorlab.buildkit.plan.winding_plan`, so they cannot disagree with the
written steps.  Colours are the Okabe-Ito colour-blind-safe set, and every
mark also carries a letter so a black-and-white print stays readable.
"""
from __future__ import annotations

from html import escape
from math import cos, pi, sin

from .plan import resolve, winding_plan
from .parts import stator_profile, MM
from .profile import Profile

PHASE_COLORS = ["#D55E00", "#0072B2", "#009E73"]
INK, MUTED, STEEL = "#1b1b1b", "#6b6b6b", "#dfe3e8"
FONT = "font-family='Helvetica,Arial,sans-serif'"


def _n(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def loop_path(loop, scale: float = 1.0, cx: float = 0.0, cy: float = 0.0) -> str:
    """SVG path data of a loop with true arcs (y axis flipped to screen coordinates)."""
    X = lambda p: _n(cx + scale * p[0])
    Y = lambda p: _n(cy - scale * p[1])
    d = [f"M{X(loop.segs[0].p0)} {Y(loop.segs[0].p0)}"]
    for s in loop.segs:
        if s.is_arc:
            r = _n(scale * s.radius)
            large = 1 if abs(s.sweep) > pi else 0
            d.append(f"A{r} {r} 0 {large} {0 if s.ccw else 1} {X(s.p1)} {Y(s.p1)}")
        else:
            d.append(f"L{X(s.p1)} {Y(s.p1)}")
    return " ".join(d) + " Z"


def profile_path(profile: Profile, scale=1.0, cx=0.0, cy=0.0) -> str:
    return " ".join(loop_path(l, scale, cx, cy) for l in profile.loops)


def profile_svg(profile: Profile, title: str = "", size: int = 480) -> str:
    """Stand-alone preview of a cutting profile with overall dimensions."""
    x0, y0, x1, y1 = profile.bbox()
    w, h = x1 - x0, y1 - y0
    s = (size - 60) / max(w, h)
    cx, cy = size / 2 - s * (x0 + x1) / 2, size / 2 + s * (y0 + y1) / 2
    return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {size} {size + 24}' "
            f"width='{size}' height='{size + 24}'>"
            f"<rect width='100%' height='100%' fill='#fff'/>"
            f"<path d='{profile_path(profile, s, cx, cy)}' fill='{STEEL}' stroke='{INK}' "
            f"stroke-width='1' fill-rule='evenodd'/>"
            f"<text x='{size / 2}' y='{size + 12}' text-anchor='middle' font-size='13' {FONT} "
            f"fill='{INK}'>{escape(title)}  {w:.2f} x {h:.2f} mm</text></svg>")


def _coil_side_positions(inp, plan) -> list[dict]:
    """Where each coil side sits in its slot (mm, simulator frame)."""
    g, wd = inp.geometry, inp.winding
    Qs = wd.Qs
    Rmid = g.R_slot_mid * MM
    depth = g.slot_depth * MM
    wmean = g.slot_width_mean * MM
    out = []
    for ph in plan["phases"]:
        for p in ph["paths"]:
            for c in p["coils"]:
                for which, slot in (("in", c["slot_in"]), ("out", c["slot_out"])):
                    th = 2 * pi * slot / Qs
                    r, t = Rmid, 0.0
                    if wd.layers == 2:
                        if wd.is_concentrated:      # side by side: hug the coil's own tooth
                            t = (+1 if which == "in" else -1) * 0.25 * wmean
                        else:                       # stacked: go side at the slot bottom
                            r = Rmid + g.sgn * (0.22 if which == "in" else -0.22) * depth
                    x = r * cos(th) - t * sin(th)
                    y = r * sin(th) + t * cos(th)
                    toward = c["sign"] if which == "in" else -c["sign"]
                    out.append({"coil": c["id"], "phase": ph["index"], "letter": ph["phase"],
                                "slot": slot, "x": x, "y": y, "toward_viewer": toward > 0})
    return out


def winding_diagram_svg(design, plan: dict | None = None, options=None, size: int = 860) -> str:
    """Stator seen from the lead end with numbered slots, coil sides marked
    dot (current towards you) / cross (away), coil labels with direction and
    turns, and the start/finish leads of every path."""
    inp = resolve(design)
    plan = plan or winding_plan(inp, options)
    g, wd = inp.geometry, inp.winding
    Qs = wd.Qs
    conc = wd.is_concentrated
    R_out = max(g.R_stator_back, g.R_s) * MM
    R_in = min(g.R_stator_back, g.R_s) * MM
    margin = 118 if conc else 150
    cx = cy = size / 2
    s = (size / 2 - margin) / R_out
    P = lambda x, y: (cx + s * x, cy - s * y)
    o = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {size} {size + 76}' "
         f"width='{size}' height='{size + 76}' {FONT}>",
         "<rect width='100%' height='100%' fill='#fff'/>",
         f"<path d='{profile_path(stator_profile(g), s, cx, cy)}' fill='{STEEL}' "
         f"stroke='{INK}' stroke-width='1.2' fill-rule='evenodd'/>"]
    fs = max(9.0, min(15.0, 150.0 / Qs + 6))
    # slot numbers on the air-gap side
    r_num = (g.R_s * MM - g.sgn * (10 + fs) / s)
    if g.rotor_type == "outer":
        r_num = g.R_s * MM + (8 + 0.5 * fs) / s
    for k in range(Qs):
        th = 2 * pi * k / Qs
        x, y = P(r_num * cos(th), r_num * sin(th))
        o.append(f"<text x='{_n(x)}' y='{_n(y + 0.35 * fs)}' text-anchor='middle' "
                 f"font-size='{_n(fs)}' fill='{MUTED}'>{k + 1}</text>")
    # coil sides
    sides = _coil_side_positions(inp, plan)
    wmean = g.slot_width_mean * MM
    share = 0.5 if (wd.layers == 2 and conc) else 1.0
    rad = max(3.0, min(0.36 * share * wmean * s, 0.2 * g.slot_depth * MM * s, 13.0))
    for sd in sides:
        x, y = P(sd["x"], sd["y"])
        col = PHASE_COLORS[sd["phase"]]
        o.append(f"<circle cx='{_n(x)}' cy='{_n(y)}' r='{_n(rad)}' fill='#fff' stroke='{col}' "
                 f"stroke-width='{_n(max(1.4, rad / 4))}'/>")
        if sd["toward_viewer"]:
            o.append(f"<circle cx='{_n(x)}' cy='{_n(y)}' r='{_n(rad * 0.32)}' fill='{col}'/>")
        else:
            k = rad * 0.5
            o.append(f"<path d='M{_n(x - k)} {_n(y - k)} L{_n(x + k)} {_n(y + k)} "
                     f"M{_n(x - k)} {_n(y + k)} L{_n(x + k)} {_n(y - k)}' stroke='{col}' "
                     f"stroke-width='{_n(max(1.2, rad / 4.5))}'/>")
    # coil labels
    lead = {}
    for ph in plan["phases"]:
        for p in ph["paths"]:
            lead[p["coils"][0]["id"]] = lead.get(p["coils"][0]["id"], []) + ["START"]
            lead[p["coils"][-1]["id"]] = lead.get(p["coils"][-1]["id"], []) + ["END"]
    r_lab = R_out + 16 / s
    side_xy = {}
    for sd in sides:
        side_xy.setdefault(sd["coil"], []).append((sd["x"], sd["y"]))
    stagger = {}
    for ph in plan["phases"]:
        col = PHASE_COLORS[ph["index"]]
        for p in ph["paths"]:
            for c in p["coils"]:
                span = (c["slot_out"] - c["slot_in"]) % Qs
                th = 2 * pi * (c["slot_in"] + 0.5 * span) / Qs
                rr = r_lab
                if not conc:      # end-turn chord, staggered so labels do not collide
                    key = round(th, 6)
                    lvl = stagger[key] = stagger.get(key, -1) + 1
                    lvl += (c["slot_in"] % 2) * (1 if wd.layers == 2 else 0)
                    rr = r_lab + (4 + 26 * (lvl % 3)) / s
                    (xa, ya), (xb, yb) = side_xy[c["id"]]
                    xm, ym = rr * cos(th), rr * sin(th)
                    A, B, M = P(xa, ya), P(xb, yb), P(2 * xm - 0.5 * (xa + xb), 2 * ym - 0.5 * (ya + yb))
                    o.append(f"<path d='M{_n(A[0])} {_n(A[1])} Q{_n(M[0])} {_n(M[1])} "
                             f"{_n(B[0])} {_n(B[1])}' fill='none' stroke='{col}' "
                             f"stroke-width='1.3' opacity='0.75'/>")
                    rr += 12 / s
                x, y = P((rr + fs / s) * cos(th), (rr + fs / s) * sin(th))
                anchor = "middle" if abs(cos(th)) < 0.35 else ("start" if cos(th) > 0 else "end")
                lines = [(c["id"], col, "bold", fs + 2)]
                if conc:
                    lines.append((f"{c['direction']} x{c['turns']}", INK, "normal", fs - 1))
                for tag in lead.get(c["id"], []):
                    lines.append((tag, col, "bold", fs - 2))
                y0 = y - 0.5 * (len(lines) - 1) * (fs + 1) + 0.35 * fs
                for i, (txt, fill, wt, sz) in enumerate(lines):
                    o.append(f"<text x='{_n(x)}' y='{_n(y0 + i * (fs + 1))}' text-anchor='{anchor}' "
                             f"font-size='{_n(sz)}' font-weight='{wt}' fill='{fill}'>{escape(txt)}</text>")
    # centre caption
    summ = plan["summary"]
    cap = [f"{summ['slots']} slots / {summ['poles']} poles",
           f"{summ['turns_per_coil']} turns per coil, {summ['connection']}",
           "seen from the lead end"]
    if R_in * s > 70 and g.rotor_type == "inner":
        for i, t in enumerate(cap):
            o.append(f"<text x='{cx}' y='{_n(cy - 16 + 18 * i)}' text-anchor='middle' "
                     f"font-size='13' fill='{INK}'>{escape(t)}</text>")
    # legend
    ly = size + 8
    o.append(f"<circle cx='40' cy='{ly}' r='8' fill='#fff' stroke='{INK}' stroke-width='1.6'/>"
             f"<circle cx='40' cy='{ly}' r='2.6' fill='{INK}'/>"
             f"<text x='56' y='{ly + 4}' font-size='12' fill='{INK}'>current towards you</text>")
    o.append(f"<circle cx='200' cy='{ly}' r='8' fill='#fff' stroke='{INK}' stroke-width='1.6'/>"
             f"<path d='M196 {ly - 4} L204 {ly + 4} M196 {ly + 4} L204 {ly - 4}' stroke='{INK}' "
             f"stroke-width='1.6'/>"
             f"<text x='216' y='{ly + 4}' font-size='12' fill='{INK}'>current away from you "
             f"(positive current into the phase terminal)</text>")
    x = 40
    for ph in plan["phases"]:
        o.append(f"<rect x='{x}' y='{ly + 18}' width='14' height='14' fill='{PHASE_COLORS[ph['index']]}'/>"
                 f"<text x='{x + 20}' y='{ly + 30}' font-size='12' fill='{INK}'>phase "
                 f"{escape(ph['phase'])}</text>")
        x += 90
    o.append(f"<text x='{x + 10}' y='{ly + 30}' font-size='12' fill='{MUTED}'>Grey numbers are "
             f"slots, counted counter-clockwise; view from the lead end.</text>")
    if conc:
        o.append(f"<text x='40' y='{ly + 52}' font-size='12' fill='{MUTED}'>CW / CCW is seen from "
                 f"the air gap, looking at the tooth face. Scheme from tooth 1: "
                 f"{escape(summ['scheme'] or '')}</text>")
    o.append("</svg>")
    return "\n".join(o)


def connection_diagram_svg(design, plan: dict | None = None, options=None) -> str:
    """Schematic: every phase as a chain of coils from its terminal to the star
    point (or to the next terminal for delta), parallel paths drawn as rows."""
    inp = resolve(design)
    plan = plan or winding_plan(inp, options)
    conn = plan["connection"]
    star = conn["type"] == "star"
    conc = plan["summary"]["concentrated"]
    rows = [(ph, p) for ph in plan["phases"] for p in ph["paths"]]
    n_max = max(len(p["coils"]) for _, p in rows)
    bw, bh, gap, x0, row_h = 96, 68, 26, 110, 92
    W = x0 + n_max * (bw + gap) + 150
    H = 40 + len(rows) * row_h + 40
    xr = x0 + n_max * (bw + gap) + 20
    o = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' "
         f"height='{H}' {FONT}>", "<rect width='100%' height='100%' fill='#fff'/>"]
    names = [t["terminal"] for t in conn["terminals"]]
    ys = {}
    for r, (ph, p) in enumerate(rows):
        y = 40 + r * row_h + bh / 2
        ys.setdefault(ph["index"], []).append(y)
        col = PHASE_COLORS[ph["index"]]
        xe = x0 + len(p["coils"]) * (bw + gap) - gap
        o.append(f"<path d='M70 {y} L{x0} {y} M{xe} {y} L{xr} {y}' stroke='{col}' stroke-width='2'/>")
        for i, c in enumerate(p["coils"]):
            x = x0 + i * (bw + gap)
            if i:
                o.append(f"<path d='M{x - gap} {y} L{x} {y}' stroke='{col}' stroke-width='2'/>")
            o.append(f"<rect x='{x}' y='{y - bh / 2}' width='{bw}' height='{bh}' rx='6' fill='#fff' "
                     f"stroke='{col}' stroke-width='2'/>")
            where = f"tooth {c['tooth']}" if conc else f"slots {c['slots'][0]}-{c['slots'][1]}"
            lines = ((c["id"], "bold", col, 13), (where, "normal", INK, 12.5),
                     (f"{c['direction']} x{c['turns']}", "normal", INK, 12.5),
                     (f"S {c['start_slot']}  F {c['finish_slot']}", "normal", MUTED, 11))
            for j, (txt, wt, fill, sz) in enumerate(lines):
                o.append(f"<text x='{x + bw / 2}' y='{y - 17 + 14.5 * j}' text-anchor='middle' "
                         f"font-size='{sz}' font-weight='{wt}' fill='{fill}'>{escape(txt)}</text>")
            o.append(f"<circle cx='{x}' cy='{y}' r='4' fill='{col}'/>")
    for i, ph in enumerate(plan["phases"]):
        col = PHASE_COLORS[ph["index"]]
        yy = ys[ph["index"]]
        ym = sum(yy) / len(yy)
        if len(yy) > 1:
            o.append(f"<path d='M70 {yy[0]} L70 {yy[-1]}' stroke='{col}' stroke-width='2'/>")
            if not star:
                o.append(f"<path d='M{xr} {yy[0]} L{xr} {yy[-1]}' stroke='{col}' stroke-width='2'/>")
        o.append(f"<path d='M40 {ym} L70 {ym}' stroke='{col}' stroke-width='2'/>"
                 f"<circle cx='34' cy='{ym}' r='13' fill='#fff' stroke='{col}' stroke-width='2.4'/>"
                 f"<text x='34' y='{ym + 5}' text-anchor='middle' font-size='14' font-weight='bold' "
                 f"fill='{col}'>{escape(ph['phase'])}</text>")
        if not star:
            nxt = names[(i + 1) % 3]
            o.append(f"<text x='{xr + 8}' y='{ym + 4}' font-size='12.5' fill='{INK}'>"
                     f"to terminal {escape(nxt)}</text>")
    if star:
        all_y = [y for v in ys.values() for y in v]
        o.append(f"<path d='M{xr} {min(all_y)} L{xr} {max(all_y)}' stroke='{INK}' stroke-width='3'/>"
                 f"<text x='{xr + 10}' y='{(min(all_y) + max(all_y)) / 2 + 4}' font-size='13' "
                 f"fill='{INK}'>star point</text>")
    note = ("Dot = start of the coil. S = slot the start lead goes down, F = slot the finish "
            "lead comes up. "
            + ("All finish leads join at the star point." if star else
               "Each phase finish joins the next phase start at a terminal."))
    o.append(f"<text x='20' y='{H - 14}' font-size='12' fill='{MUTED}'>{escape(note)}</text>")
    o.append("</svg>")
    return "\n".join(o)
