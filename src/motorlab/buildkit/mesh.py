"""Triangle meshes for STL: polygon triangulation with holes and extrusion.

Triangulation is ear clipping after bridging each hole to the outer boundary
(Eberly, "Triangulation by Ear Clipping", 2002).  It is only used for the flat
end caps of extrusions.  :func:`triangulate` verifies its own result: the
triangle areas must add up to the polygon area, otherwise it raises instead of
returning a wrong mesh.
"""
from __future__ import annotations

import struct
from math import atan2, hypot

import numpy as np

from .profile import Profile


class MeshError(RuntimeError):
    pass


def _area2(pts) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _in_cone(P, ring, k, m) -> bool:
    """Is point ``m`` inside the interior angle of the CCW ring at position k?"""
    a, v, b = P[ring[k - 1]], P[ring[k]], P[ring[(k + 1) % len(ring)]]
    if _cross(a, v, b) >= 0:                       # convex corner
        return _cross(v, b, m) >= 0 and _cross(a, v, m) >= 0
    return not (_cross(v, a, m) > 0 and _cross(b, v, m) > 0)


def _bridge(P, ring: list[int], hole: list[int]) -> list[int]:
    hm = max(range(len(hole)), key=lambda i: (P[hole[i]][0], -abs(P[hole[i]][1])))
    M = P[hole[hm]]
    n = len(ring)
    best_x, best = None, None
    for k in range(n):
        a, b = P[ring[k]], P[ring[(k + 1) % n]]
        if (a[1] - M[1]) * (b[1] - M[1]) > 0 or a[1] == b[1]:
            continue
        x = a[0] + (M[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
        if x >= M[0] - 1e-12 and (best_x is None or x < best_x):
            best_x, best = x, (k if a[0] >= b[0] else (k + 1) % n)
    if best is None:
        raise MeshError("hole is not inside the outer loop")
    I = (best_x, M[1])
    Pv = P[ring[best]]
    # any ring vertex inside triangle (M, I, Pv) may hide Pv: take the one with
    # the smallest angle to the ray, nearest first
    cand, cand_key = best, None
    tri_sign = _cross(M, I, Pv)
    if abs(tri_sign) > 1e-14:
        for k in range(n):
            v = P[ring[k]]
            if v[0] == Pv[0] and v[1] == Pv[1]:
                continue
            d1, d2, d3 = _cross(M, I, v), _cross(I, Pv, v), _cross(Pv, M, v)
            if tri_sign < 0:
                d1, d2, d3 = -d1, -d2, -d3
            if d1 >= 0 and d2 >= 0 and d3 >= 0:
                key = (abs(atan2(v[1] - M[1], v[0] - M[0])), hypot(v[0] - M[0], v[1] - M[1]))
                if cand_key is None or key < cand_key:
                    cand_key, cand = key, k
    # among coincident copies of that vertex pick the one whose corner sees M
    v = P[ring[cand]]
    same = [k for k in range(n) if P[ring[k]][0] == v[0] and P[ring[k]][1] == v[1]]
    k = next((k for k in same if _in_cone(P, ring, k, M)), cand)
    rot = hole[hm:] + hole[:hm]
    return ring[:k + 1] + rot + [rot[0]] + ring[k:]


def triangulate(outer, holes=()) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate a polygon (CCW ``outer``) with ``holes`` (any orientation).

    Returns ``(points (N,2), triangles (M,3) int)`` with CCW triangles.
    """
    loops = [np.asarray(outer, dtype=float)] + [np.asarray(h, dtype=float) for h in holes]
    if _area2(loops[0]) < 0:
        loops[0] = loops[0][::-1]
    for i in range(1, len(loops)):
        if _area2(loops[i]) > 0:
            loops[i] = loops[i][::-1]
    P = np.vstack(loops)
    target = 0.5 * sum(_area2(l) for l in loops)
    offs = np.cumsum([0] + [len(l) for l in loops])
    ring = list(range(offs[0], offs[1]))
    hole_rings = [list(range(offs[i], offs[i + 1])) for i in range(1, len(loops))]
    hole_rings.sort(key=lambda h: -max(P[j][0] for j in h))
    Pl = [tuple(p) for p in P]
    for h in hole_rings:
        ring = _bridge(Pl, ring, h)

    n = len(ring)
    R = np.array(ring)
    X, Y = P[R, 0], P[R, 1]
    prev = np.arange(-1, n - 1); prev[0] = n - 1
    nxt = np.arange(1, n + 1); nxt[-1] = 0
    alive = np.ones(n, dtype=bool)
    tris = []
    eps = 1e-12 * max(1.0, abs(target))
    i, remaining, fails = 0, n, 0
    while remaining > 3:
        a, c = prev[i], nxt[i]
        ax, ay, bx, by, cx, cy = X[a], Y[a], X[i], Y[i], X[c], Y[c]
        cr = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        ok = cr > eps
        if ok:
            d1 = (bx - ax) * (Y - ay) - (by - ay) * (X - ax)
            d2 = (cx - bx) * (Y - by) - (cy - by) * (X - bx)
            d3 = (ax - cx) * (Y - cy) - (ay - cy) * (X - cx)
            inside = alive & (d1 >= -eps) & (d2 >= -eps) & (d3 >= -eps)
            inside &= ~(((X == ax) & (Y == ay)) | ((X == bx) & (Y == by)) | ((X == cx) & (Y == cy)))
            ok = not inside.any()
        elif abs(cr) <= eps and fails > remaining:
            ok = True                                   # drop a collinear vertex
        if ok:
            if cr > eps:
                tris.append((R[a], R[i], R[c]))
            alive[i] = False
            nxt[a], prev[c] = c, a
            remaining -= 1
            fails = 0
            i = a
        else:
            i = c
            fails += 1
            if fails > 2 * remaining + 2:
                raise MeshError("ear clipping failed (self-intersecting profile?)")
    i = int(np.flatnonzero(alive)[0])
    a, c = prev[i], nxt[i]
    if _cross((X[a], Y[a]), (X[i], Y[i]), (X[c], Y[c])) > eps:
        tris.append((R[a], R[i], R[c]))
    T = np.array(tris, dtype=int).reshape(-1, 3)
    got = 0.5 * float(np.sum((P[T[:, 1], 0] - P[T[:, 0], 0]) * (P[T[:, 2], 1] - P[T[:, 0], 1])
                             - (P[T[:, 1], 1] - P[T[:, 0], 1]) * (P[T[:, 2], 0] - P[T[:, 0], 0])))
    if abs(got - target) > 1e-7 * max(1.0, abs(target)):
        raise MeshError(f"triangulation area {got} differs from polygon area {target}")
    return P, T


def extrude_mesh(profile: Profile, z0: float, height: float, tol: float = 0.02) -> np.ndarray:
    """Closed triangle mesh of an extruded profile, shape (n, 3, 3), outward normals."""
    polys = [l.polygon(tol) for l in profile.loops]
    P, T = triangulate(polys[0], polys[1:])
    z1 = z0 + height
    tri = []
    top = np.column_stack([P, np.full(len(P), z1)])
    bot = np.column_stack([P, np.full(len(P), z0)])
    tri.append(top[T])
    tri.append(bot[T[:, ::-1]])
    for poly in polys:                       # material is on the left of travel
        a = np.asarray(poly, dtype=float)
        b = np.roll(a, -1, axis=0)
        a0 = np.column_stack([a, np.full(len(a), z0)]); a1 = a0.copy(); a1[:, 2] = z1
        b0 = np.column_stack([b, np.full(len(b), z0)]); b1 = b0.copy(); b1[:, 2] = z1
        tri.append(np.stack([a0, b0, b1], axis=1))
        tri.append(np.stack([a0, b1, a1], axis=1))
    return np.concatenate(tri)


def part_mesh(part, tol: float = 0.02) -> np.ndarray:
    return np.concatenate([extrude_mesh(b.profile, b.z0, b.height, tol) for b in part.bodies])


def mesh_volume(tris: np.ndarray) -> float:
    """Signed volume by the divergence theorem (positive for outward normals)."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def mesh_is_watertight(tris: np.ndarray, decimals: int = 9) -> bool:
    """Every directed edge must be matched by exactly one opposite edge."""
    v = np.round(tris.reshape(-1, 3), decimals)
    _, idx = np.unique(v, axis=0, return_inverse=True)
    idx = idx.reshape(-1, 3)
    from collections import Counter
    edges = Counter()
    for t in idx:
        for k in range(3):
            edges[(int(t[k]), int(t[(k + 1) % 3]))] += 1
    return all(n == 1 and edges.get((b, a), 0) == 1 for (a, b), n in edges.items())


def write_stl(path, tris: np.ndarray, name: str = "motorlab") -> None:
    """Binary STL.  Coordinates are written as given (millimetres)."""
    tris = np.asarray(tris, dtype=np.float32)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(ln > 0, n / np.where(ln > 0, ln, 1), 0).astype(np.float32)
    rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tris
    with open(path, "wb") as f:
        f.write(name.encode("ascii", "replace")[:80].ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        f.write(rec.tobytes())
