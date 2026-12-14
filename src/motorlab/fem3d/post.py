"""Post-processing of 3-D solutions for inspection: point sampling, flux lines,
region statistics, axial slices and VTK export.

Everything here reads a solved field; nothing is re-modelled.  Two
representations of the same solution are used:

* element values (piecewise constant B, H, mu per tetrahedron): statistics,
  slices and the VTK export use these unchanged;
* nodal values (volume-weighted average of the adjacent elements, interpolated
  linearly inside each prism of the extrusion): a continuous field for flux
  lines and point probes.  Averaging smooths the jump of the tangential B
  across an iron surface over one element; lines are a picture of the field,
  the numbers come from the element values.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
from math import pi

import numpy as np

from ..fem.core import MU0
from ..fem.mesh import (AIR, STATOR_IRON, ROTOR_IRON, MAGNET, COIL, REGION_NAMES,
                        P_TOOTH, P_TIP, P_SYOKE, P_RYOKE)


@dataclass
class FieldFrame:
    """The element fields of one solution, compact (float32), enough for all post-processing."""
    alpha: float
    Bv: np.ndarray            # (n_static, 3) [T], body frame of each element
    Hv: np.ndarray            # (n_static, 3) [A/m]
    mu_r: np.ndarray          # (n_static,) in-plane relative permeability at the solution

    @classmethod
    def from_solution(cls, sol) -> "FieldFrame":
        return cls(float(sol.alpha), sol.Bv.astype(np.float32), sol.H.astype(np.float32),
                   (np.asarray(sol.mu[0]) / MU0).astype(np.float32))

    @property
    def B(self) -> np.ndarray:
        return np.linalg.norm(self.Bv, axis=1)

    @property
    def Hmag(self) -> np.ndarray:
        return np.linalg.norm(self.Hv, axis=1)


def _rot(v: np.ndarray, ang) -> np.ndarray:
    """Rotate the x, y components of vectors (n, 3) about z by ``ang`` (scalar or (n,))."""
    c, s = np.cos(ang), np.sin(ang)
    out = np.array(v, dtype=float, copy=True)
    out[..., 0] = v[..., 0] * c - v[..., 1] * s
    out[..., 1] = v[..., 0] * s + v[..., 1] * c
    return out


# ---------------------------------------------------------------------------
# continuous field: nodal averages + prism interpolation
# ---------------------------------------------------------------------------
class FieldSampler:
    """B at arbitrary points (stator frame) from one solution of a MotorFEM3D model."""

    def __init__(self, fem, frame):
        from scipy.spatial import cKDTree
        self.fem, self.frame = fem, frame
        M, m2 = fem.mesh, fem.mesh2
        if np.any(M.shift != 0):
            raise ValueError("point sampling is not available for skewed models")
        self.M, self.m2 = M, m2
        self.alpha = fem._alpha_eff(frame.alpha)
        self.mirror = fem.mult_z == 2.0
        n2, nlev = m2.n_nodes, M.nlev
        V = fem.static.vol
        acc = np.zeros((n2 * nlev, 3))
        w = np.zeros(n2 * nlev)
        gid = (M.t_node * nlev + M.t_lev)
        BV = frame.Bv.astype(float) * V[:, None]
        for j in range(4):
            np.add.at(w, gid[:, j], V)
            for d in range(3):
                acc[:, d] += np.bincount(gid[:, j], weights=BV[:, d], minlength=n2 * nlev)
        acc, w = acc.reshape(n2, nlev, 3), w.reshape(n2, nlev)
        # periodic pairs: the far column is the master column turned by the sector angle (times the sign)
        n_rot = int(m2.node_rotor.sum())
        ids = np.arange(n2)
        far = np.where(m2.node_rotor, ids, ids - n_rot) % (m2.N + 1) == m2.N
        mas = ids[far] - m2.N
        sg, sa = float(m2.sector_sign), m2.sector_angle
        acc[mas] += sg * _rot(acc[far], -sa)
        w[mas] += w[far]
        Bn = acc / np.maximum(w, 1e-300)[..., None]
        Bn[far] = sg * _rot(Bn[mas], sa)
        if self.mirror:
            Bn[:, 0, 2] = 0.0                    # mirror plane: B.n = 0
        self.Bn = Bn
        # 2-D point location per body, in mapped coordinates (grid row, angle / pitch)
        tri = m2.tri
        self.xc, self.yc = m2.x[tri].mean(axis=1), m2.y[tri].mean(axis=1)
        self._loc = {}
        for rotor in (False, True):
            idx = np.flatnonzero(m2.elem_rotor == rotor)
            sel = m2.node_rotor == rotor
            rows = np.unique(np.round(np.hypot(m2.x[sel], m2.y[sel]), 10))
            th0 = m2.th_r0 if rotor else m2.th_s0

            def mapped(x, y, rows=rows, th0=th0):
                return np.column_stack([np.interp(np.hypot(x, y), rows, np.arange(len(rows))),
                                        np.mod(np.arctan2(y, x) - th0, 2 * pi) / m2.ring_pitch])
            self._loc[rotor] = (cKDTree(mapped(self.xc[idx], self.yc[idx])), idx, mapped, rows[0], rows[-1], th0)
        self.r_split = 0.5 * (m2.r_ring_s + m2.r_ring_r)
        self.stator_outside = fem.geom.sgn > 0
        self.z_top = float(M.z[-1])
        self.z_bot = -self.z_top if self.mirror else float(M.z[0])

    def _bary(self, t, x, y):
        m2 = self.m2
        n = m2.tri[t]
        x0, y0 = m2.x[n[..., 0]], m2.y[n[..., 0]]
        x1, y1 = m2.x[n[..., 1]], m2.y[n[..., 1]]
        x2, y2 = m2.x[n[..., 2]], m2.y[n[..., 2]]
        det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        l1 = ((x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)) / det
        l2 = ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / det
        return np.stack([1 - l1 - l2, l1, l2], axis=-1)

    def _locate(self, rotor, x, y, k=6):
        tree, idx, mapped, *_ = self._loc[rotor]
        cand = idx[tree.query(mapped(x, y), k=k)[1]]                 # (n, k)
        lam = self._bary(cand, x[:, None], y[:, None])               # (n, k, 3)
        best = np.argmax(lam.min(axis=2), axis=1)
        r = np.arange(len(x))
        return cand[r, best], lam[r, best]

    def B(self, P: np.ndarray):
        """(B (n, 3) [T] in the stator frame, valid (n,) bool) at points P (n, 3) [m]."""
        P = np.atleast_2d(np.asarray(P, float))
        m2, M = self.m2, self.M
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        r, th = np.hypot(x, y), np.arctan2(y, x)
        za = np.abs(z) if self.mirror else z
        on_stator = (r > self.r_split) == self.stator_outside
        r_lo = min(self._loc[False][3], self._loc[True][3])
        r_hi = max(self._loc[False][4], self._loc[True][4])
        valid = (za <= self.z_top) & (za >= M.z[0]) & (r >= r_lo) & (r <= r_hi)
        out = np.zeros((len(P), 3))
        k = np.clip(np.searchsorted(M.z, za, side="right") - 1, 0, M.nlev - 2)
        t = np.clip((za - M.z[k]) / (M.z[k + 1] - M.z[k]), 0.0, 1.0)
        sec, sg = m2.sector_angle, float(m2.sector_sign)
        for rotor in (False, True):
            s = np.flatnonzero(valid & (on_stator != rotor))
            if not len(s):
                continue
            th0 = self._loc[rotor][5]
            turn = self.alpha if rotor else 0.0
            ks = np.floor((th[s] - turn - th0) / sec)
            thl = th[s] - turn - ks * sec
            xl, yl = r[s] * np.cos(thl), r[s] * np.sin(thl)
            tri, lam = self._locate(rotor, xl, yl)
            lam = np.clip(lam, -0.5, 1.5)                            # points in the band: mild extrapolation
            nodes = m2.tri[tri]                                       # (n, 3)
            b = np.einsum("ni,nid->nd", lam, (1 - t[s])[:, None, None] * self.Bn[nodes, k[s][:, None]]
                          + t[s][:, None, None] * self.Bn[nodes, k[s][:, None] + 1])
            b = _rot(b, (ks * sec + turn)) * (sg ** (ks % 2))[:, None]
            out[s] = b
        if self.mirror:
            out[z < 0, 2] *= -1.0
        return out, valid


def seed_points(fem, alpha: float, with_currents: bool = True, n_max: int = 90) -> np.ndarray:
    """Start points of flux lines: in the middle of the air gap under every pole (two per
    pole at mid-stack, one at 70 % of the half length, one just beyond the stack end and one
    beside an overhanging magnet), and inside the end-turn loops above the teeth when
    currents flow.  The gap seeds turn with the rotor.  Poles and teeth are thinned out
    evenly if there would be more than ``n_max`` seeds."""
    g, m2 = fem.geom, fem.mesh2
    r_gap = 0.5 * (m2.r_ring_s + m2.r_ring_r)
    zs = fem.z_stack
    per_pole = [(0.0, -0.25), (0.0, 0.25), (0.7 * zs, 0.25), (zs + 0.5 * (g.airgap + g.magnet_thickness), -0.25)]
    if fem.z_magnet > zs + 1e-9:
        per_pole.append((0.5 * (zs + fem.z_magnet), 0.0))
    n_pole = 2 * fem.p
    teeth = g.slots if with_currents else 0
    n_teeth = min(teeth, max(n_max // 6, 1))
    stride = int(np.ceil(n_pole * len(per_pole) / max(n_max - n_teeth, len(per_pole))))
    pts = []
    for j in range(0, n_pole, stride):
        for z, f in per_pole:
            th = fem._alpha_eff(alpha) + (j + f) * pi / fem.p
            pts.append((r_gap * np.cos(th), r_gap * np.sin(th), z))
    if teeth:
        r_slot = g.R_slot_top + g.sgn * 0.5 * g.slot_depth
        z_loop = fem.z_end[0] + 0.3 * fem.end_height
        for s in np.unique(np.round(np.linspace(0, teeth, n_teeth, endpoint=False)).astype(int)):
            th = 2 * pi * (s + 0.5) / g.slots                         # tooth centre (slots are centred at 2 pi s / Qs)
            pts.append((r_slot * np.cos(th), r_slot * np.sin(th), z_loop))
    return np.array(pts)


LINE_CUTOFF = 0.002      # flux lines end where |B| falls below this fraction of the strongest seed field


def trace_lines(sampler: FieldSampler, seeds: np.ndarray, step: float | None = None,
                max_length: float | None = None, keep_every: int = 2,
                cutoff: float = LINE_CUTOFF) -> list[dict]:
    """Flux lines through ``seeds``: integrate dx/ds = B/|B| both ways (midpoint rule).

    A line ends when it leaves the mesh, when |B| falls below ``cutoff`` times the
    largest |B| at the seeds (about the air-gap flux density), when it comes back
    to within 3.5 % of the outer radius of its start (closed: the interpolated field
    is not exactly divergence-free, so a loop does not meet itself to the digit) or
    after ``max_length`` (default 4.5 outer radii each way).

    Why the cutoff: far from the iron the model's field is a thousandth of the gap
    field or less.  It is a real part of the solution, but there the direction of B is
    set by the coarse outer mesh layers and by the flux walls that close the air
    region, and a line integrated through it for many radii wanders in loops that
    show the truncated domain, not the motor.  Fringing at the stack ends, flux around the end turns and
    overhang flux are above the cutoff (docs/FEM3D.md has the measured effect).  ``cutoff=0`` traces everything.  Returns one dict per seed:
    {"points" (n, 3) [m], "b" (n,) |B| [T], "closed" bool}.
    """
    fem = sampler.fem
    R = float(fem.geom.outer_radius)
    h = step or R / 90.0
    n_steps = int((max_length or 4.5 * R) / h)
    r_close = max(1.5 * h, 0.035 * R)
    seeds = np.atleast_2d(np.asarray(seeds, float))
    n = len(seeds)
    closed = np.zeros(n, bool)
    B_seed, ok_seed = sampler.B(seeds)
    b_ref = float(np.linalg.norm(B_seed[ok_seed], axis=1).max()) if ok_seed.any() else 0.0
    b_min = max(cutoff * b_ref, 1e-5)

    def march(sign):
        P = seeds.copy()
        B0, ok = sampler.B(P)
        alive = ok & (np.linalg.norm(B0, axis=1) > b_min)
        path = np.full((n_steps + 1, n, 3), np.nan)
        bm = np.full((n_steps + 1, n), np.nan)
        path[0], bm[0] = P, np.linalg.norm(B0, axis=1)
        Bc = B0
        for i in range(1, n_steps + 1):
            a = np.flatnonzero(alive)
            if not len(a):
                break
            d1 = sign * Bc[a] / np.linalg.norm(Bc[a], axis=1)[:, None]
            Bm, ok1 = sampler.B(P[a] + 0.5 * h * d1)
            nm = np.linalg.norm(Bm, axis=1)
            good = ok1 & (nm > b_min)
            d2 = sign * Bm / np.maximum(nm, 1e-300)[:, None]
            Pn = P[a] + h * d2
            Bn, ok2 = sampler.B(Pn)
            nn = np.linalg.norm(Bn, axis=1)
            good &= ok2 & (nn > b_min)
            g_ = a[good]
            P[g_], Bc[g_] = Pn[good], Bn[good]
            path[i, g_], bm[i, g_] = Pn[good], nn[good]
            alive[a[~good]] = False
            if sign > 0 and i * h > 4 * r_close:
                back = np.linalg.norm(P[g_] - seeds[g_], axis=1) < r_close
                closed[g_[back]] = True
                alive[g_[back]] = False
        return path, bm

    fwd, bf = march(+1.0)
    todo = ~closed
    bwd, bb = march(-1.0) if todo.any() else (None, None)
    lines = []
    for j in range(n):
        nf = int(np.isfinite(bf[:, j]).sum())
        pts, b = fwd[:nf, j], bf[:nf, j]
        if closed[j]:
            pts, b = np.vstack([pts, pts[:1]]), np.append(b, b[0])
        elif bwd is not None:
            nb = int(np.isfinite(bb[:, j]).sum())
            pts = np.vstack([bwd[1:nb, j][::-1], pts])
            b = np.concatenate([bb[1:nb, j][::-1], b])
        if len(pts) < 3:
            continue
        idx = np.unique(np.concatenate([np.arange(0, len(pts), keep_every), [len(pts) - 1]]))
        lines.append({"points": pts[idx], "b": b[idx], "closed": bool(closed[j])})
    return lines


# ---------------------------------------------------------------------------
# statistics, slices, export (element values, unchanged)
# ---------------------------------------------------------------------------
def region_stats(fem, frame) -> list[dict]:
    """Volume-weighted mean, peak and 99th percentile of |B|, and the lowest relative
    permeability, per region: tooth bodies, tooth tips, stator yoke, the last stack
    layer of the stator ("end laminations"), rotor yoke, magnets."""
    M = fem.mesh
    B, V, mu = frame.B.astype(float), fem.static.vol, frame.mu_r
    zc = np.abs(M.t_centroid[:, 2])
    stator = fem.region == STATOR_IRON
    last = stator & (M.t_lay == M.t_lay[stator & (zc < fem.z_stack)].max()) if stator.any() else stator
    rows = []
    for name, sel in (("Tooth bodies", fem.part == P_TOOTH), ("Tooth tips", fem.part == P_TIP),
                      ("Stator yoke", fem.part == P_SYOKE), ("End laminations (last layer)", last),
                      ("Rotor yoke", fem.part == P_RYOKE), ("Magnets", fem.region == MAGNET)):
        if not sel.any():
            continue
        b, v = B[sel], V[sel]
        order = np.argsort(b)
        cv = np.cumsum(v[order]) / v.sum()
        rows.append({"region": name, "B_mean": float(np.sum(b * v) / v.sum()), "B_max": float(b.max()),
                     "B_p99": float(b[order][np.searchsorted(cv, 0.99)]),
                     "mu_r_min": float(mu[sel].min()), "volume_m3": float(v.sum() * fem.n_sec * fem.mult_z)})
    return rows


def slice_geometry(fem) -> dict:
    """The cross-section mesh that every axial slice is drawn on (one periodic sector):
    node x, y [m] in the body frames, triangles, which nodes turn with the rotor, the
    region of each triangle and the layer boundaries z [m]."""
    m2, M = fem.mesh2, fem.mesh
    return {"x": m2.x.astype(np.float32), "y": m2.y.astype(np.float32), "tri": m2.tri.astype(np.uint32),
            "node_rotor": m2.node_rotor.astype(np.uint8), "region2d": m2.region.astype(np.uint8),
            "z": M.z.astype(float), "n_sectors": int(fem.n_sec), "mirror": bool(fem.mult_z == 2.0),
            "region_names": {str(k): v for k, v in REGION_NAMES.items()}}


def slice_values(fem, frame) -> dict:
    """Per mesh layer and cross-section triangle (the prism of the extrusion): volume mean
    of |B| [T], |H| [A/m] and relative permeability over the prism's three tetrahedra, and
    the material there (air above the stack).  Shapes (n_layers, n_triangles)."""
    M = fem.mesh
    nt, nlay = len(fem.mesh2.tri), M.nlay
    V = fem.static.vol
    cell = M.t_lay * nt + M.t_tri
    den = np.bincount(cell, weights=V, minlength=nlay * nt)

    def mean(a):
        return (np.bincount(cell, weights=a * V, minlength=nlay * nt) / den).reshape(nlay, nt)
    reg = np.zeros(nlay * nt, np.uint8)
    reg[cell] = fem.region
    return {"b": mean(frame.B.astype(float)), "h": mean(frame.Hmag.astype(float)),
            "mu_r": mean(frame.mu_r.astype(float)), "region": reg.reshape(nlay, nt)}


def write_vtu(fem, frame, path) -> dict:
    """Write the solved sector as a VTK unstructured grid (.vtu) for ParaView.

    One periodic sector (and half the length for unskewed models), stator frame, the
    rotor at its angle.  Cell data: B [T] and H [A/m] vectors, their magnitudes, relative
    permeability and region id (0 air, 1 stator iron, 2 rotor iron, 3 magnet, 4 coil).
    The thin sliding band in the air gap is not included.
    """
    M, m2 = fem.mesh, fem.mesh2
    nlev = M.nlev
    a = fem._alpha_eff(frame.alpha)
    X = M.X.reshape(-1, 3).copy()
    rot_node = np.repeat(m2.node_rotor, nlev)
    X[rot_node] = _rot(X[rot_node], a)
    conn = (M.t_node * nlev + M.t_lev).astype(np.int32)
    rot_el = m2.elem_rotor[M.t_tri]
    Bv, Hv = frame.Bv.astype(np.float32), frame.Hv.astype(np.float32)
    Bv[rot_el] = _rot(Bv[rot_el], a)
    Hv[rot_el] = _rot(Hv[rot_el], a)
    n = len(conn)

    def arr(name, data, comps=1, kind=None):
        data = np.ascontiguousarray(data)
        kind = kind or {"f": "Float32", "i": "Int32", "u": "UInt8"}[data.dtype.kind]
        raw = data.astype({"Float32": "<f4", "Int32": "<i4", "UInt8": "u1"}[kind]).tobytes()
        enc = base64.b64encode(np.array([len(raw)], "<u4").tobytes() + raw).decode()
        nm = f' Name="{name}"' if name else ""
        return f'<DataArray type="{kind}"{nm} NumberOfComponents="{comps}" format="binary">{enc}</DataArray>\n'
    with open(path, "w") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian" '
                'header_type="UInt32">\n<UnstructuredGrid>\n')
        f.write(f'<Piece NumberOfPoints="{len(X)}" NumberOfCells="{n}">\n<Points>\n')
        f.write(arr("", X.astype(np.float32), 3))
        f.write("</Points>\n<Cells>\n")
        f.write(arr("connectivity", conn.ravel()))
        f.write(arr("offsets", (4 * np.arange(1, n + 1)).astype(np.int32)))
        f.write(arr("types", np.full(n, 10, np.uint8)))
        f.write('</Cells>\n<CellData Vectors="B">\n')
        f.write(arr("B", Bv, 3))
        f.write(arr("H", Hv, 3))
        f.write(arr("B_magnitude", np.linalg.norm(Bv, axis=1)))
        f.write(arr("H_magnitude", np.linalg.norm(Hv, axis=1)))
        f.write(arr("mu_r", frame.mu_r))
        f.write(arr("region", fem.region.astype(np.int32)))
        f.write("</CellData>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n")
    return {"points": int(len(X)), "cells": int(n), "sector_fraction": 1.0 / fem.n_sec,
            "half_length": bool(fem.mult_z == 2.0)}
