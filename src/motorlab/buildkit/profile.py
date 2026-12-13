"""Exact 2D profiles made of straight lines and circular arcs.

This is the small geometry kernel behind every CAD export in
:mod:`motorlab.buildkit`.  A :class:`Profile` is one outer :class:`Loop` plus any
number of hole loops; a loop is a closed chain of :class:`Seg` (line or arc).
Arcs stay arcs all the way into DXF (polyline bulges / circles) and STEP
(circles on cylindrical faces), so a laser cutter or CAM package receives true
curves, not facets.  Only STL and SVG previews are tessellated.

Units are whatever the caller uses; :mod:`motorlab.buildkit.parts` uses millimetres.

Area
----
The signed area of a loop follows from Green's theorem.  Each segment
contributes the shoelace term of its chord, and an arc adds the circular
segment between chord and arc,

    A_seg = r^2 (phi - sin phi) / 2,

with ``phi`` the signed sweep (positive counter-clockwise).  The formula is odd
in ``phi``, so clockwise arcs subtract, and it holds for sweeps beyond 180 deg.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import atan2, ceil, cos, hypot, pi, sin, acos, sqrt, tan
from typing import Iterable, Sequence

Point = tuple[float, float]

_TOL = 1e-7


class ProfileError(ValueError):
    pass


def _close(a: Point, b: Point, tol: float = _TOL) -> bool:
    return abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol


@dataclass(frozen=True)
class Seg:
    """Line from ``p0`` to ``p1``, or an arc about ``center`` if it is given."""
    p0: Point
    p1: Point
    center: Point | None = None
    ccw: bool = True

    def __post_init__(self):
        if self.center is not None:
            r0 = hypot(self.p0[0] - self.center[0], self.p0[1] - self.center[1])
            r1 = hypot(self.p1[0] - self.center[0], self.p1[1] - self.center[1])
            if abs(r0 - r1) > 1e-6 * max(1.0, r0):
                raise ProfileError(f"arc end points are not on one circle ({r0} vs {r1})")
            if r0 <= 0:
                raise ProfileError("arc radius must be positive")

    @property
    def is_arc(self) -> bool:
        return self.center is not None

    @property
    def radius(self) -> float:
        c = self.center
        return hypot(self.p0[0] - c[0], self.p0[1] - c[1])

    @property
    def start_angle(self) -> float:
        c = self.center
        return atan2(self.p0[1] - c[1], self.p0[0] - c[0])

    @property
    def sweep(self) -> float:
        """Signed sweep angle: (0, 2 pi] counter-clockwise, [-2 pi, 0) clockwise."""
        c = self.center
        a0 = atan2(self.p0[1] - c[1], self.p0[0] - c[0])
        a1 = atan2(self.p1[1] - c[1], self.p1[0] - c[0])
        d = a1 - a0
        if self.ccw:
            while d <= 1e-12:
                d += 2 * pi
        else:
            while d >= -1e-12:
                d -= 2 * pi
        return d

    @property
    def length(self) -> float:
        if self.is_arc:
            return abs(self.sweep) * self.radius
        return hypot(self.p1[0] - self.p0[0], self.p1[1] - self.p0[1])

    @property
    def bulge(self) -> float:
        """DXF polyline bulge, tan(sweep / 4); 0 for a line."""
        return tan(self.sweep / 4.0) if self.is_arc else 0.0

    def area_term(self) -> float:
        a = 0.5 * (self.p0[0] * self.p1[1] - self.p1[0] * self.p0[1])
        if self.is_arc:
            phi = self.sweep
            a += 0.5 * self.radius ** 2 * (phi - sin(phi))
        return a

    def reversed(self) -> "Seg":
        return Seg(self.p1, self.p0, self.center, not self.ccw)

    def point_at(self, t: float) -> Point:
        if not self.is_arc:
            return (self.p0[0] + t * (self.p1[0] - self.p0[0]),
                    self.p0[1] + t * (self.p1[1] - self.p0[1]))
        a = self.start_angle + t * self.sweep
        return (self.center[0] + self.radius * cos(a), self.center[1] + self.radius * sin(a))

    def points(self, tol: float = 0.01) -> list[Point]:
        """Start point plus interior tessellation points (end point excluded).

        ``tol`` is the largest allowed distance between chord and arc.
        """
        if not self.is_arc:
            return [self.p0]
        r = self.radius
        step = 2 * acos(max(1.0 - tol / r, -1.0)) if tol < 2 * r else pi
        step = min(step, pi / 6)
        n = max(1, int(ceil(abs(self.sweep) / step - 1e-9)))
        return [self.p0] + [self.point_at(i / n) for i in range(1, n)]

    def transformed(self, rot: float = 0.0, dx: float = 0.0, dy: float = 0.0,
                    mirror_y: bool = False) -> "Seg":
        def f(p):
            x, y = p
            if mirror_y:
                y = -y
            c, s = cos(rot), sin(rot)
            return (c * x - s * y + dx, s * x + c * y + dy)
        return Seg(f(self.p0), f(self.p1), None if self.center is None else f(self.center),
                   self.ccw != mirror_y)


@dataclass
class Loop:
    segs: list[Seg]

    def __post_init__(self):
        if not self.segs:
            raise ProfileError("empty loop")
        n = len(self.segs)
        for i, s in enumerate(self.segs):
            nxt = self.segs[(i + 1) % n]
            if not _close(s.p1, nxt.p0, 1e-6):
                raise ProfileError(f"loop is not closed between segment {i} and {(i + 1) % n}: "
                                   f"{s.p1} vs {nxt.p0}")
        # snap so that shared vertices are bit-identical (keeps meshes watertight)
        snapped = []
        for i, s in enumerate(self.segs):
            nxt = self.segs[(i + 1) % n]
            snapped.append(Seg(s.p0, nxt.p0, s.center, s.ccw) if s.p1 != nxt.p0 else s)
        self.segs = snapped

    def area(self) -> float:
        """Signed area (positive = counter-clockwise)."""
        return sum(s.area_term() for s in self.segs)

    def length(self) -> float:
        return sum(s.length for s in self.segs)

    @property
    def is_ccw(self) -> bool:
        return self.area() > 0

    def reversed(self) -> "Loop":
        return Loop([s.reversed() for s in reversed(self.segs)])

    def oriented(self, ccw: bool) -> "Loop":
        return self if self.is_ccw == ccw else self.reversed()

    def polygon(self, tol: float = 0.01) -> list[Point]:
        pts: list[Point] = []
        for s in self.segs:
            pts.extend(s.points(tol))
        return pts

    def circle(self) -> tuple[Point, float] | None:
        """(center, radius) if the loop is one full circle, else None."""
        s0 = self.segs[0]
        if not s0.is_arc:
            return None
        for s in self.segs:
            if (not s.is_arc or s.ccw != s0.ccw or not _close(s.center, s0.center, 1e-9)
                    or abs(s.radius - s0.radius) > 1e-9):
                return None
        if abs(abs(sum(s.sweep for s in self.segs)) - 2 * pi) > 1e-9:
            return None
        return s0.center, s0.radius

    def transformed(self, rot: float = 0.0, dx: float = 0.0, dy: float = 0.0,
                    mirror_y: bool = False) -> "Loop":
        return Loop([s.transformed(rot, dx, dy, mirror_y) for s in self.segs])

    def bbox(self) -> tuple[float, float, float, float]:
        xs, ys = [], []
        for s in self.segs:
            xs.append(s.p0[0]); ys.append(s.p0[1])
            if s.is_arc:
                # axis-extreme points that lie on the arc
                a0, sw, r, c = s.start_angle, s.sweep, s.radius, s.center
                for k in range(-4, 9):
                    a = k * pi / 2
                    t = (a - a0) / sw
                    if 0 < t < 1:
                        xs.append(c[0] + r * cos(a)); ys.append(c[1] + r * sin(a))
        return min(xs), min(ys), max(xs), max(ys)


class Path:
    """Incremental loop builder: ``Path(p).line(q).arc(r, center).close()``."""

    def __init__(self, start: Point):
        self.start = (float(start[0]), float(start[1]))
        self.cur = self.start
        self.segs: list[Seg] = []

    def line(self, p: Point) -> "Path":
        p = (float(p[0]), float(p[1]))
        if not _close(p, self.cur, 1e-9):
            self.segs.append(Seg(self.cur, p))
            self.cur = p
        return self

    def arc(self, p: Point, center: Point = (0.0, 0.0), ccw: bool = True) -> "Path":
        p = (float(p[0]), float(p[1]))
        if not _close(p, self.cur, 1e-9):
            self.segs.append(Seg(self.cur, p, (float(center[0]), float(center[1])), ccw))
            self.cur = p
        return self

    def close(self) -> Loop:
        if not _close(self.cur, self.start, 1e-9):
            self.segs.append(Seg(self.cur, self.start))
        else:
            last = self.segs[-1]
            self.segs[-1] = Seg(last.p0, self.start, last.center, last.ccw)
        return Loop(self.segs)


def circle_loop(r: float, cx: float = 0.0, cy: float = 0.0) -> Loop:
    if r <= 0:
        raise ProfileError("circle radius must be positive")
    a, b = (cx + r, cy), (cx - r, cy)
    return Loop([Seg(a, b, (cx, cy), True), Seg(b, a, (cx, cy), True)])


def polygon_loop(points: Sequence[Point]) -> Loop:
    n = len(points)
    return Loop([Seg(tuple(points[i]), tuple(points[(i + 1) % n])) for i in range(n)])


def rounded_rect_loop(length: float, width: float, radius: float = 0.0,
                      cx: float = 0.0, cy: float = 0.0) -> Loop:
    """Rectangle ``length`` (x) by ``width`` (y) centred on (cx, cy) with corner radius."""
    r = min(radius, 0.5 * length, 0.5 * width)
    hx, hy = 0.5 * length, 0.5 * width
    if r <= 1e-9:
        return polygon_loop([(cx - hx, cy - hy), (cx + hx, cy - hy),
                             (cx + hx, cy + hy), (cx - hx, cy + hy)])
    p = Path((cx - hx + r, cy - hy))
    p.line((cx + hx - r, cy - hy)).arc((cx + hx, cy - hy + r), (cx + hx - r, cy - hy + r))
    p.line((cx + hx, cy + hy - r)).arc((cx + hx - r, cy + hy), (cx + hx - r, cy + hy - r))
    p.line((cx - hx + r, cy + hy)).arc((cx - hx, cy + hy - r), (cx - hx + r, cy + hy - r))
    p.line((cx - hx, cy - hy + r)).arc((cx - hx + r, cy - hy), (cx - hx + r, cy - hy + r))
    return p.close()


def polar(r: float, ang: float) -> Point:
    return (r * cos(ang), r * sin(ang))


def on_circle(R: float, offset: float, ang: float) -> Point:
    """Point on the circle of radius R (about the origin) that lies on the line
    parallel to the direction ``ang`` at signed lateral distance ``offset``
    (positive = counter-clockwise side)."""
    if abs(offset) >= R:
        raise ProfileError(f"offset {offset} does not reach the circle of radius {R}")
    x = sqrt(R * R - offset * offset)
    c, s = cos(ang), sin(ang)
    return (c * x - s * offset, s * x + c * offset)


@dataclass
class Profile:
    """Planar region: one outer loop minus holes.  Loops are re-oriented on
    construction (outer counter-clockwise, holes clockwise) so that material is
    always on the left of the direction of travel."""
    outer: Loop
    holes: list[Loop] = field(default_factory=list)
    name: str = "profile"

    def __post_init__(self):
        self.outer = self.outer.oriented(True)
        self.holes = [h.oriented(False) for h in self.holes]

    @property
    def loops(self) -> list[Loop]:
        return [self.outer] + list(self.holes)

    def area(self) -> float:
        return sum(l.area() for l in self.loops)

    def cut_length(self) -> float:
        """Total contour length (what a laser or waterjet has to travel)."""
        return sum(l.length() for l in self.loops)

    def bbox(self) -> tuple[float, float, float, float]:
        return self.outer.bbox()

    def size(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.bbox()
        return x1 - x0, y1 - y0

    def transformed(self, rot: float = 0.0, dx: float = 0.0, dy: float = 0.0) -> "Profile":
        return Profile(self.outer.transformed(rot, dx, dy),
                       [h.transformed(rot, dx, dy) for h in self.holes], self.name)

    def with_holes(self, holes: Iterable[Loop]) -> "Profile":
        return Profile(self.outer, list(self.holes) + list(holes), self.name)


def bolt_circle(n: int, pitch_radius: float, hole_diameter: float,
                phase: float = 0.0) -> list[Loop]:
    return [circle_loop(0.5 * hole_diameter, *polar(pitch_radius, phase + 2 * pi * k / n))
            for k in range(n)]
