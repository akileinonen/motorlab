"""Tetrahedral meshes of radial-flux machines by extruding the 2-D body-fitted mesh.

The cross-section mesh of :mod:`motorlab.fem.mesh` (triangles on a mapped polar
grid, exact material interfaces, sliding band in the air gap) is repeated on a
set of axial levels ``z_k``.  Every triangle and every pair of neighbouring
levels spans a prism, which is cut into three tetrahedra.  What the material of
a prism is depends on the level: beyond the end of the lamination stack a
"stator iron" triangle is air, magnets can be longer or shorter than the stack.

Splitting prisms consistently
-----------------------------
Every 2-D node gets a key.  In a prism with bottom vertices sorted by key
``v0 < v1 < v2`` and top vertices ``v'``, the tetrahedra are

    (v0, v1, v2, v2'),  (v0, v1, v1', v2'),  (v0, v0', v1', v2')

so the diagonal of every quadrilateral side face runs from the bottom vertex
with the smaller key to the top vertex with the larger key.  Two prisms that
share a face use the same keys, hence the same diagonal: the mesh is conforming.

Sliding band and skew
---------------------
Both band rings are uniform in angle with the same pitch h on every level, so
the band triangulation of the 2-D mesh is the same on all levels and the band
is a stack of straight prisms.  The rotor may be twisted by exactly one ring
pitch per layer (continuous skew): a ring-surface quadrilateral of the twisted
rotor, cut along the diagonal that leans against the twist, coincides with the
straight lattice of band nodes cut along the diagonal that leans with the
twist, so twisted rotor and straight band still share their faces.  The keys
select those diagonals (reversed node order for the rotor in layers twisted by
+1, reversed order along the rotor ring for band layers twisted by -1).
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, pi

import numpy as np

from ..fem.mesh import MotorMesh
from .core import Tets, tet_geometry


@dataclass
class AxialMesh:
    """Axial mesh density.

    refine   overall factor (2 = every axial length halved)
    h_end    layer thickness at the ends of the stack and of the magnets [m]
             (default: 0.4 x (air gap + magnet thickness))
    growth   growth of the layer thickness per unit distance from those planes
    h_max    largest layer thickness [m] (default: a quarter of the stack length)
    pad      air above the highest part [m] (default: 0.6 x outer radius of the machine)
    """
    refine: float = 1.0
    h_end: float | None = None
    growth: float = 0.6
    h_max: float | None = None
    pad: float | None = None


def graded_levels(breaks, fine, h0: float, growth: float, h_max: float) -> np.ndarray:
    """Levels through all ``breaks`` with thickness h0 at the ``fine`` planes, growing away from them.

    Target size  h(z) = min(h_max, h0 + growth * distance to the nearest fine plane);
    each segment between breaks gets round(int dz / h) layers placed at equal
    increments of that integral.
    """
    breaks = sorted(set(float(b) for b in breaks))
    fine = np.asarray(sorted(fine), float)
    out = [breaks[0]]
    for a, b in zip(breaks[:-1], breaks[1:]):
        z = np.linspace(a, b, 801)
        d = np.min(np.abs(z[:, None] - fine[None, :]), axis=1) if len(fine) else np.full(len(z), np.inf)
        h = np.minimum(h_max, h0 + growth * d)
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (1 / h[1:] + 1 / h[:-1]) * np.diff(z))])
        n = max(1, int(ceil(cum[-1] - 0.3)))
        out.extend(np.interp(np.arange(1, n + 1) / n * cum[-1], cum, z).tolist())
        out[-1] = b
    return np.array(out)


class ExtrudedMesh:
    """The 2-D sector mesh ``m2`` extruded over the levels ``z``.

    shift    (nlev,) integer rotor twist per level, in ring pitches
    dirichlet_nodes  2-D nodes on which phi = 0 on every level (ideal iron surfaces)
    """

    def __init__(self, m2: MotorMesh, z, shift=None, dirichlet_nodes=None, alternate: bool = True):
        self.m2 = m2
        self.alternate = alternate
        self.z = np.asarray(z, float)
        nlev = len(self.z)
        self.nlev, self.nlay = nlev, nlev - 1
        self.shift = np.zeros(nlev, int) if shift is None else np.asarray(shift, int)
        if np.any(np.abs(np.diff(self.shift)) > 1):
            raise ValueError("rotor twist must not exceed one ring pitch per layer")
        n2, N = m2.n_nodes, m2.N
        # ---- (anti)periodic node map of the 2-D mesh: the last column of each patch
        n_rot = int(m2.node_rotor.sum())
        ids = np.arange(n2)
        col = np.where(m2.node_rotor, ids, ids - n_rot) % (N + 1)
        far = col == N
        master = np.where(far, ids - N, ids)
        ca, sa = np.cos(m2.sector_angle), np.sin(m2.sector_angle)
        xm, ym = m2.x[master[far]], m2.y[master[far]]
        if not (np.allclose(ca * xm - sa * ym, m2.x[far], atol=1e-12) and
                np.allclose(sa * xm + ca * ym, m2.y[far], atol=1e-12)):
            raise RuntimeError("periodic node map of the 2-D mesh not recognised")
        self.sign2 = np.where(far, float(m2.sector_sign), 1.0)
        fixed = np.zeros(n2, bool)
        if dirichlet_nodes is not None:
            fixed[np.asarray(dirichlet_nodes, int)] = True
        fixed |= fixed[master]
        fixed[master[fixed]] = True
        free_m = (master == ids) & ~fixed
        dm = -np.ones(n2, int)
        dm[free_m] = np.arange(free_m.sum())
        nm = int(free_m.sum())
        d2 = dm[master]
        self.dof = np.where(d2[:, None] >= 0, d2[:, None] + nm * np.arange(nlev)[None, :], -1)   # (n2, nlev)
        self.n_dof = nm * nlev
        self.pinned = False
        if m2.sector_sign > 0 and not fixed.any():
            # pure Neumann problem with a periodic sector: phi is defined up to a constant
            self.dof = np.where(self.dof == 0, -1, self.dof - 1)
            self.n_dof -= 1
            self.pinned = True
        # ---- node coordinates per level in the body's own frame
        ang = self.shift * m2.ring_pitch
        rot = m2.node_rotor[:, None]
        c, s = np.where(rot, np.cos(ang)[None, :], 1.0), np.where(rot, np.sin(ang)[None, :], 0.0)
        self.X = np.stack([m2.x[:, None] * c - m2.y[:, None] * s,
                           m2.x[:, None] * s + m2.y[:, None] * c,
                           np.broadcast_to(self.z[None, :], (n2, nlev))], axis=2)             # (n2, nlev, 3)
        self._build_static()

    # ------------------------------------------------------------------
    def _build_static(self):
        m2 = self.m2
        tri = m2.tri
        nt, nlay = len(tri), self.nlay
        d = np.diff(self.shift)                                    # twist of each layer
        rot = m2.elem_rotor
        loc_parts, lev_parts = [], []
        order_fwd = np.argsort(tri, axis=1, kind="stable")
        order_rev = order_fwd[:, ::-1]
        self.flip = (np.arange(nlay) % 2 == 1) if self.alternate else np.zeros(nlay, bool)
        for k in range(nlay):
            rev_rot = d[k] > 0 or (d[k] == 0 and self.flip[k])
            o = np.where(np.where(rot, rev_rot, self.flip[k])[:, None], order_rev, order_fwd)   # by key
            v0, v1, v2 = o[:, 0], o[:, 1], o[:, 2]
            z0, z1 = np.zeros(nt, int), np.ones(nt, int)
            loc = np.stack([np.stack([v0, v1, v2, v2], 1), np.stack([v0, v1, v1, v2], 1),
                            np.stack([v0, v0, v1, v2], 1)], 1)                   # (nt, 3, 4)
            bit = np.stack([np.stack([z0, z0, z0, z1], 1), np.stack([z0, z0, z1, z1], 1),
                            np.stack([z0, z1, z1, z1], 1)], 1)
            loc_parts.append(loc.reshape(-1, 4))
            lev_parts.append(bit.reshape(-1, 4))
        self.t_loc = np.concatenate(loc_parts)                     # local triangle vertex of each tet vertex
        self.t_bit = np.concatenate(lev_parts)                     # 0 = bottom level of the layer, 1 = top
        self.t_tri = np.tile(np.repeat(np.arange(nt), 3), nlay)    # 2-D triangle of each tet
        self.t_lay = np.repeat(np.arange(nlay), 3 * nt)            # layer of each tet
        node = tri[self.t_tri[:, None], self.t_loc]
        lev = self.t_lay[:, None] + self.t_bit
        X = self.X[node, lev]
        _, V = tet_geometry(X)
        neg = V < 0
        for arr in (self.t_loc, self.t_bit, node, lev):
            arr[neg, 0], arr[neg, 1] = arr[neg, 1].copy(), arr[neg, 0].copy()
        X = self.X[node, lev]
        self.t_node, self.t_lev = node, lev
        self.static = Tets.from_coords(X, self.dof[node, lev], self.sign2[node])
        self.t_X = X
        self.t_centroid = X.mean(axis=1)

    # ------------------------------------------------------------------
    def band(self, alpha: float):
        """Tetrahedra of the sliding band for rotor angle ``alpha`` (stator frame).

        Returns (Tets, X (m, 4, 3), moving (m, 4) bool, layer (m,)).
        """
        m2 = self.m2
        N, h, s = m2.N, m2.ring_pitch, m2.sector_sign
        delta = (m2.th_r0 + alpha - m2.th_s0) / h
        mm = int(np.round(delta))
        f = delta - mm
        kk = np.arange(N)
        j0 = kk[None, :] - mm - self.shift[:, None]                # (nlev, N) rotor ring index at slot kk

        def rot(j):
            q, jj = np.divmod(j, N)
            sg = np.where(q % 2 == 0, 1.0, float(s)) if s < 0 else np.ones(j.shape)
            return m2.ring_r[jj], sg
        nlev = self.nlev
        one = np.ones((nlev, N))
        P = {"s0": (np.broadcast_to(m2.ring_s[kk], (nlev, N)), one, m2.r_ring_s, m2.th_s0 + kk * h, False, 0),
             "s1": (np.broadcast_to(m2.ring_s[kk + 1], (nlev, N)), one, m2.r_ring_s, m2.th_s0 + (kk + 1) * h, False, 1),
             "r0": rot(j0) + (m2.r_ring_r, m2.th_s0 + (kk + f) * h, True, 0),
             "r1": rot(j0 + 1) + (m2.r_ring_r, m2.th_s0 + (kk + 1 + f) * h, True, 1)}
        combos = [("s0", "s1", "r0"), ("s1", "r1", "r0")] if f >= 0 else \
                 [("s0", "s1", "r1"), ("s0", "r1", "r0")]
        d = np.diff(self.shift)
        nodes, levs, sgns, Xs, mov, lay = [], [], [], [], [], []
        sig_s = np.where(self.flip, -1, 1)                         # key order along the stator ring
        sig_r = np.where(d > 0, 1, np.where(d < 0, -1, sig_s))     # ... along the rotor ring (in space)
        for ss, sr in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            layers = np.flatnonzero((sig_s == ss) & (sig_r == sr))
            if not len(layers):
                continue
            for combo in combos:
                # key: stator ring nodes first, then rotor ring nodes
                key = {v: (1 if P[v][4] else 0, (sr if P[v][4] else ss) * P[v][5]) for v in combo}
                v0, v1, v2 = sorted(combo, key=lambda v: key[v])
                for verts, bits in (((v0, v1, v2, v2), (0, 0, 0, 1)), ((v0, v1, v1, v2), (0, 0, 1, 1)),
                                    ((v0, v0, v1, v2), (0, 1, 1, 1))):
                    nd = np.stack([P[v][0][layers + b] for v, b in zip(verts, bits)], axis=2)     # (nl, N, 4)
                    sg = np.stack([P[v][1][layers + b] for v, b in zip(verts, bits)], axis=2)
                    lv = np.stack([np.broadcast_to((layers + b)[:, None], (len(layers), N))
                                   for b in bits], axis=2)
                    xyz = np.stack([np.stack([np.broadcast_to(P[v][2] * np.cos(P[v][3]), (len(layers), N)),
                                              np.broadcast_to(P[v][2] * np.sin(P[v][3]), (len(layers), N)),
                                              np.broadcast_to(self.z[layers + b][:, None], (len(layers), N))], 2)
                                    for v, b in zip(verts, bits)], axis=2)                       # (nl, N, 4, 3)
                    mv = np.broadcast_to(np.array([P[v][4] for v in verts]), (len(layers), N, 4))
                    nodes.append(nd.reshape(-1, 4))
                    sgns.append(sg.reshape(-1, 4))
                    levs.append(lv.reshape(-1, 4))
                    Xs.append(xyz.reshape(-1, 4, 3))
                    mov.append(mv.reshape(-1, 4))
                    lay.append(np.repeat(layers, N))
        nodes, sgns, levs = np.concatenate(nodes), np.concatenate(sgns), np.concatenate(levs)
        X, mov, lay = np.concatenate(Xs), np.concatenate(mov).copy(), np.concatenate(lay)
        _, V = tet_geometry(X)
        neg = V < 0
        for arr in (nodes, sgns, levs, X, mov):
            arr[neg, 0], arr[neg, 1] = arr[neg, 1].copy(), arr[neg, 0].copy()
        el = Tets.from_coords(X, self.dof[nodes, levs], sgns * self.sign2[nodes])
        return el, X, mov, lay

    def summary(self) -> dict:
        return {"nodes": int(self.m2.n_nodes * self.nlev), "dofs": int(self.n_dof),
                "tetrahedra": int(len(self.static) + 6 * self.m2.N * self.nlay),
                "levels": int(self.nlev), "nodes_2d": int(self.m2.n_nodes),
                "z_levels_mm": np.round(self.z * 1e3, 4).tolist()}
