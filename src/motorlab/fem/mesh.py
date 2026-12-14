"""Body-fitted triangular meshes for radial-flux machines, without an external mesher.

Idea
----
A radial-flux machine cross-section is a stack of annular layers.  Each of the
two bodies (stator, rotor) is meshed as a *mapped polar grid*: a logically
rectangular grid in (radius, angle) whose angular grid lines are bent so that
they run exactly along the material interfaces:

* parallel-sided tooth flanks   theta = tau_s/2 - asin(w_t / 2r)   (a straight line)
* parallel-sided slot openings  theta = asin(b_o / 2r)             (a straight line)
* magnet edges                  theta = const                       (a radial line)

All interfaces are therefore represented exactly (circular arcs by chords,
the only geometric approximation, of relative size (h/R)^2 / 8).

The air gap is split into five or more layers::

    rotor surface | transition | uniform layer(s) | SLIDING BAND | uniform layer(s) | transition | stator bore

Both bodies have the same number of angular grid lines N.  In the transition
layers the grid lines move from the interface positions on the iron / magnet
surface to uniform spacing, so the whole mesh is logically structured (no
irregular vertices, which would degrade the local torque methods) and the
rings bounding the sliding band are uniform in angle.  The band is the only part of the mesh that
changes when the rotor turns: it is re-triangulated for every rotor angle
(``band_elements``).  For rotor steps that are whole multiples of the ring
pitch the band mesh is identical, which removes mesh noise from cogging
calculations; any other angle is also allowed (the band elements shear by at
most half a ring pitch).

The rotor mesh lives in the rotor frame and is never moved.  The element
matrices of first-order triangles are invariant under rotation, so only the
band elements need coordinates in a common frame.

(Anti)periodic sectors are handled by a node map ``node -> (dof, sign)``:
values on the far sector boundary equal ``sign`` times the values on the near
boundary, and band elements that reach beyond the sector pick up
``sign**wraps``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import pi, gcd, asin, ceil

import numpy as np

AIR, STATOR_IRON, ROTOR_IRON, MAGNET, COIL = 0, 1, 2, 3, 4
REGION_NAMES = {AIR: "air", STATOR_IRON: "stator_iron", ROTOR_IRON: "rotor_iron",
                MAGNET: "magnet", COIL: "coil"}
# finer classification of iron / air elements
P_NONE, P_TOOTH, P_TIP, P_SYOKE, P_RYOKE, P_GAP = 0, 1, 2, 3, 4, 5
PART_NAMES = {P_NONE: "", P_TOOTH: "tooth", P_TIP: "tooth_tip", P_SYOKE: "stator_yoke",
              P_RYOKE: "rotor_yoke", P_GAP: "gap"}


@dataclass
class MeshParams:
    """Mesh density controls.

    refine         overall refinement factor (2 = every length halved, roughly
                   4x the elements); the knob for convergence studies
    ring_aspect    tangential / radial size of the gap elements
    bulk_ratio     radial element size in slots and yokes relative to the
                   tangential size at the bore
    pad_outer      air beyond the outer back iron, as a fraction of the outer radius
    pad_inner      radius of the inner air boundary as a fraction of the
                   innermost iron radius
    """
    refine: float = 1.0
    ring_aspect: float = 2.0
    bulk_ratio: float = 3.0
    pad_outer: float = 0.2
    pad_inner: float = 0.5
    min_ring_per_cogging_period: int = 12

    @classmethod
    def fast(cls, **kw) -> "MeshParams":
        """Coarser mesh for interactive previews (about 2.4x fewer unknowns).

        Still the full nonlinear solution, on a coarser grid: flux linkage and
        mean torque stay within about 0.5 % of the default mesh, but cogging and
        ripple move by 4 to 16 % (docs/FEM.md, "Speed").  Use the default mesh
        for numbers you intend to rely on.
        """
        return cls(**{"ring_aspect": 3.0, "bulk_ratio": 4.0,
                      "min_ring_per_cogging_period": 6, **kw})


# ---------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------
def tri_geometry(xe: np.ndarray, ye: np.ndarray):
    """Shape-function coefficient vectors b, c and area of P1 triangles.

    N_i = (a_i + b_i x + c_i y) / (2 area);  grad N_i = (b_i, c_i) / (2 area)
    """
    b = np.stack([ye[:, 1] - ye[:, 2], ye[:, 2] - ye[:, 0], ye[:, 0] - ye[:, 1]], 1)
    c = np.stack([xe[:, 2] - xe[:, 1], xe[:, 0] - xe[:, 2], xe[:, 1] - xe[:, 0]], 1)
    area = 0.5 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    return b, c, area


def orient(tri: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return ``tri`` with every triangle counter-clockwise."""
    _, _, area = tri_geometry(x[tri], y[tri])
    tri = tri.copy()
    neg = area < 0
    tri[neg, 1], tri[neg, 2] = tri[neg, 2].copy(), tri[neg, 1].copy()
    return tri


def polar_patch(r: np.ndarray, T: np.ndarray, alternate=True):
    """Mapped polar grid.

    r : (nrow,) node radii, monotone in either direction
    T : (nrow, ncol) node angles, increasing along each row

    Returns x, y (flattened row-major), tri (m, 3), and for every triangle the
    index of the row and column cell it belongs to.
    """
    nrow, ncol = T.shape
    x = (r[:, None] * np.cos(T)).ravel()
    y = (r[:, None] * np.sin(T)).ravel()
    idx = np.arange(nrow * ncol).reshape(nrow, ncol)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    ci = np.repeat(np.arange(nrow - 1), ncol - 1)
    cj = np.tile(np.arange(ncol - 1), nrow - 1)
    dac = np.hypot(x[a] - x[c], y[a] - y[c])
    dbd = np.hypot(x[b] - x[d], y[b] - y[d])
    tie = np.abs(dac - dbd) <= 1e-9 * (dac + dbd)
    # alternate=False keeps one diagonal direction, which makes the pattern
    # invariant under a shift by one column (needed for the gap layers)
    alt = np.broadcast_to(np.asarray(alternate, bool), (nrow - 1,))[ci]
    use_ac = np.where(tie, np.where(alt, (ci + cj) % 2 == 0, True), dac < dbd)[:, None]
    t1 = np.where(use_ac, np.stack([a, b, c], 1), np.stack([a, b, d], 1))
    t2 = np.where(use_ac, np.stack([a, c, d], 1), np.stack([b, c, d], 1))
    tri = orient(np.concatenate([t1, t2]), x, y)
    return x, y, tri, np.concatenate([ci, ci]), np.concatenate([cj, cj])


def stitch(ids_p, ang_p, ids_q, ang_q) -> np.ndarray:
    """Triangulate the strip between two node rows with common end angles.

    Greedy advancing front: from the current cross edge (p_i, q_j) advance on
    the side that creates the shorter new cross edge (measured in angle).
    """
    npn, nqn = len(ids_p), len(ids_q)
    if abs(ang_p[0] - ang_q[0]) > 1e-9 or abs(ang_p[-1] - ang_q[-1]) > 1e-9:
        raise ValueError("stitch: rows must span the same angle")
    i = j = 0
    tris = []
    while i < npn - 1 or j < nqn - 1:
        adv_p = j == nqn - 1 or (i < npn - 1 and
                                 abs(ang_p[i + 1] - ang_q[j]) <= abs(ang_q[j + 1] - ang_p[i]))
        if adv_p:
            tris.append((ids_p[i], ids_p[i + 1], ids_q[j]))
            i += 1
        else:
            tris.append((ids_p[i], ids_q[j + 1], ids_q[j]))
            j += 1
    return np.array(tris, dtype=int)


def _block_rows(edges: np.ndarray, counts) -> np.ndarray:
    """Angles of one period: ``edges`` (nrow, nblk+1) subdivided uniformly per block."""
    cols = [edges[:, :1]]
    for k, n in enumerate(counts):
        f = np.arange(1, n + 1) / n
        cols.append(edges[:, k:k + 1] + (edges[:, k + 1:k + 2] - edges[:, k:k + 1]) * f[None, :])
    return np.concatenate(cols, axis=1)


def _radial(blocks):
    """blocks: [(r_from, r_to, n, tag)] -> node radii and per-row tag list."""
    r, tags = [blocks[0][0]], []
    for a, b, n, tag in blocks:
        r.extend(np.linspace(a, b, n + 1)[1:].tolist())
        tags.extend([tag] * n)
    return np.array(r), tags


# ---------------------------------------------------------------------------
# symmetry
# ---------------------------------------------------------------------------
def coil_side_weights(winding) -> np.ndarray:
    """W[ph, slot, half]: signed coil sides (1 turn per coil) per phase in each half slot.

    half 0 is the -theta half of the slot, half 1 the +theta half.  The go side
    of coil i lies in slot ``slot_in`` next to the tooth it is wound around
    (+theta half), the return side in the -theta half of ``slot_out``.  A slot
    holding a single coil side (single-layer winding) is filled uniformly.
    Positive = current along +z.  Summed over the halves this equals
    ``winding.conductor_matrix()``.
    """
    Qs = winding.Qs
    W = np.zeros((3, Qs, 2))
    n_sides = np.zeros(Qs, int)
    for c in winding.coils:
        W[c.phase, c.slot_in, 1] += c.sign
        W[c.phase, c.slot_out, 0] -= c.sign
        n_sides[c.slot_in] += 1
        n_sides[c.slot_out] += 1
    for s in np.flatnonzero(n_sides == 1):
        tot = W[:, s, :].sum(axis=1)
        W[:, s, 0] = W[:, s, 1] = 0.5 * tot
    return W


def find_symmetry(Qs: int, poles: int, W: np.ndarray | None, mode: str = "auto"):
    """Smallest sector that reproduces the machine: returns (n_sectors, sign).

    sign = -1: antiperiodic sector (odd number of poles), A(theta + sector) = -A(theta)
    sign = +1: periodic sector
    """
    def ok(n, s):
        if Qs % n or poles % n:
            return False
        if (poles // n) % 2 != (0 if s > 0 else 1):
            return False
        if W is None:
            return True
        return np.allclose(np.roll(W, -Qs // n, axis=1), s * W)

    if mode == "full":
        return 1, 1
    n_max = gcd(Qs, poles)
    for n in range(n_max, 0, -1):
        if n_max % n:
            continue
        s = -1 if (poles // n) % 2 else 1
        if mode == "antiperiodic" and s > 0 or mode == "periodic" and s < 0:
            continue
        if n == 1 and s > 0:
            break
        if ok(n, s):
            return n, s
    if mode == "antiperiodic":
        raise ValueError(f"no antiperiodic sector exists for {Qs} slots / {poles} poles")
    return 1, 1


# ---------------------------------------------------------------------------
# the machine mesh
# ---------------------------------------------------------------------------
@dataclass
class MotorMesh:
    """Mesh of one (anti)periodic sector of a surface-PM machine.  See module docstring."""
    x: np.ndarray                  # node coordinates in the body's own frame
    y: np.ndarray
    node_rotor: np.ndarray         # bool: node belongs to the rotor frame
    tri: np.ndarray                # static triangles (m, 3)
    region: np.ndarray             # AIR / STATOR_IRON / ...
    part: np.ndarray               # P_TOOTH / P_TIP / ...
    slot: np.ndarray               # slot index of coil elements (else -1)
    half: np.ndarray               # 0 / 1 for coil elements (else -1)
    tooth: np.ndarray              # tooth index for tooth/tip iron (else -1)
    pole: np.ndarray               # pole index of magnet elements (else -1)
    arkkio: np.ndarray             # bool: uniform gap layer element (torque integration)
    gap_layer: np.ndarray          # uniform gap layers: rotor side 0.., stator side 100.. (else -1)
    gap_col: np.ndarray            # angular cell index within a uniform gap layer
    elem_rotor: np.ndarray         # bool
    dof: np.ndarray                # node -> dof (-1 = Dirichlet A = 0)
    sign: np.ndarray               # node -> +-1
    n_dof: int
    n_sectors: int
    sector_sign: int
    ring_s: np.ndarray             # stator-side band ring nodes (N + 1)
    ring_r: np.ndarray             # rotor-side band ring nodes (N + 1)
    r_ring_s: float
    r_ring_r: float
    th_s0: float                   # angle of the first stator ring node
    th_r0: float                   # angle of the first rotor ring node (rotor frame)
    ring_pitch: float              # angular pitch of the band rings [rad]
    r_arkkio: tuple                # (r_inner, r_outer) of the torque integration annulus
    info: dict = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return len(self.x)

    @property
    def N(self) -> int:
        return len(self.ring_s) - 1

    @property
    def sector_angle(self) -> float:
        return 2 * pi / self.n_sectors

    def band_elements(self, alpha: float, with_rotation_derivative: bool = False):
        """Triangles of the sliding band for rotor angle ``alpha``.

        Returns (nodes (2N, 3), signs (2N, 3), xe, ye) with coordinates in the
        stator frame.  With ``with_rotation_derivative`` also returns
        (dxe, dye) = d(xe, ye)/d(alpha), which is nonzero for rotor vertices.
        """
        N, h, s = self.N, self.ring_pitch, self.sector_sign
        delta = (self.th_r0 + alpha - self.th_s0) / h
        m = int(np.round(delta))
        f = delta - m
        k = np.arange(N)
        j0 = k - m
        j1 = j0 + 1

        def rot(j):
            q, jj = np.divmod(j, N)
            sg = np.where(q % 2 == 0, 1.0, float(s)) if s < 0 else np.ones(N)
            return self.ring_r[jj], sg
        nr0, sr0 = rot(j0)
        nr1, sr1 = rot(j1)
        ns0, ns1 = self.ring_s[k], self.ring_s[k + 1]
        one = np.ones(N)
        ts0 = self.th_s0 + k * h
        ts1 = ts0 + h
        tr0 = self.th_s0 + (k + f) * h
        tr1 = tr0 + h
        rs, rr = self.r_ring_s, self.r_ring_r
        P = {"s0": (ns0, one, rs, ts0, 0.0), "s1": (ns1, one, rs, ts1, 0.0),
             "r0": (nr0, sr0, rr, tr0, 1.0), "r1": (nr1, sr1, rr, tr1, 1.0)}
        # diagonal: s1-r0 when f >= 0, s0-r1 otherwise (the shorter one)
        combos = [("s0", "s1", "r0"), ("s1", "r1", "r0")] if f >= 0 else \
                 [("s0", "s1", "r1"), ("s0", "r1", "r0")]
        nodes, sgn, xe, ye, mv = [], [], [], [], []
        for combo in combos:
            nodes.append(np.stack([P[v][0] for v in combo], 1))
            sgn.append(np.stack([P[v][1] for v in combo], 1))
            xe.append(np.stack([P[v][2] * np.cos(P[v][3]) for v in combo], 1))
            ye.append(np.stack([P[v][2] * np.sin(P[v][3]) for v in combo], 1))
            mv.append(np.stack([np.full(N, P[v][4]) for v in combo], 1))
        nodes, sgn = np.concatenate(nodes), np.concatenate(sgn)
        xe, ye, mv = np.concatenate(xe), np.concatenate(ye), np.concatenate(mv)
        _, _, area = tri_geometry(xe, ye)
        neg = area < 0
        for arr in (nodes, sgn, xe, ye, mv):
            arr[neg, 1], arr[neg, 2] = arr[neg, 2].copy(), arr[neg, 1].copy()
        if with_rotation_derivative:
            return nodes, sgn, xe, ye, -ye * mv, xe * mv
        return nodes, sgn, xe, ye

    def summary(self) -> dict:
        d = dict(self.info)
        d.update(nodes=int(self.n_nodes), dofs=int(self.n_dof),
                 elements=int(len(self.tri) + 2 * self.N), ring_nodes_sector=int(self.N),
                 n_sectors=int(self.n_sectors),
                 symmetry="antiperiodic" if self.sector_sign < 0 else
                 ("periodic" if self.n_sectors > 1 else "full"),
                 ring_pitch_deg=float(np.degrees(self.ring_pitch)))
        return d


class _Builder:
    """Accumulates patches into one node / element table."""

    def __init__(self):
        self.x, self.y, self.rot = [], [], []
        self.tri, self.attr = [], []
        self.master, self.sign, self.dirichlet = [], [], []
        self.n = 0

    def add_patch(self, r, T, rotor: bool, sector_sign: int, dirichlet_last_row: bool,
                  alternate=True):
        x, y, tri, ci, cj = polar_patch(r, T, alternate)
        nrow, ncol = T.shape
        off = self.n
        ids = off + np.arange(nrow * ncol).reshape(nrow, ncol)
        master = ids.copy()
        sign = np.ones((nrow, ncol))
        master[:, -1] = ids[:, 0]
        sign[:, -1] = sector_sign
        dirich = np.zeros((nrow, ncol), bool)
        if dirichlet_last_row:
            dirich[-1, :] = True
        self.x.append(x)
        self.y.append(y)
        self.rot.append(np.full(len(x), rotor))
        self.master.append(master.ravel())
        self.sign.append(sign.ravel())
        self.dirichlet.append(dirich.ravel())
        self.n += len(x)
        return ids, tri + off, ci, cj

    def add_tris(self, tri, **attr):
        self.tri.append(tri)
        self.attr.append((len(tri), attr))

    def finish(self, defaults: dict):
        x, y = np.concatenate(self.x), np.concatenate(self.y)
        tri = orient(np.concatenate(self.tri), x, y)
        out = {}
        for key, (dflt, dtype) in defaults.items():
            cols = []
            for n, attr in self.attr:
                v = attr.get(key, dflt)
                cols.append(np.broadcast_to(np.asarray(v).astype(dtype), (n,)).copy())
            out[key] = np.concatenate(cols)
        master, sign = np.concatenate(self.master), np.concatenate(self.sign)
        dirich = np.concatenate(self.dirichlet)
        free_master = (master == np.arange(self.n)) & ~dirich
        dof_m = -np.ones(self.n, int)
        dof_m[free_master] = np.arange(free_master.sum())
        dof = dof_m[master]
        dof[dirich | dirich[master]] = -1
        return x, y, np.concatenate(self.rot), tri, out, dof, sign, int(free_master.sum())


_DEFAULTS = {"region": (AIR, int), "part": (P_NONE, int), "slot": (-1, int), "half": (-1, int),
             "tooth": (-1, int), "pole": (-1, int), "arkkio": (False, bool), "elem_rotor": (False, bool),
             "gap_layer": (-1, int), "gap_col": (-1, int)}


def _gap_layout(R_rotor_surf: float, R_stator_surf: float, refine: float):
    """Radii of the gap layers from the rotor surface to the stator surface.

    n = 3 + 2u layers: transition, u uniform, band, u uniform, transition.
    """
    u = max(1, int(round((5 * refine - 3) / 2)))
    return np.linspace(R_rotor_surf, R_stator_surf, 3 + 2 * u + 1), u


def _alloc(widths, total: int, mins) -> list:
    """Split ``total`` cells over blocks proportionally to ``widths`` with minimum counts."""
    widths, mins = np.asarray(widths, float), np.asarray(mins, int)
    if mins.sum() > total:
        raise ValueError("mesh too coarse for the geometry; increase MeshParams.refine")
    n = np.maximum(mins, np.floor(widths / widths.sum() * total).astype(int))
    while n.sum() > total:
        k = np.argmax(np.where(n > mins, n / widths, -np.inf))
        n[k] -= 1
    while n.sum() < total:
        k = np.argmin(n / widths)
        n[k] += 1
    return n.tolist()


def build_spm_mesh(geom, winding=None, params: MeshParams | None = None, symmetry: str = "auto",
                   slotless_ideal: bool = False) -> MotorMesh:
    """Mesh a surface-PM machine described by :class:`motorlab.pmsm.geometry.SPMGeometry`.

    slotless_ideal : validation mode.  Only the magnet ring and the air gap are
        meshed; both iron surfaces become natural (H_tangential = 0) boundaries,
        i.e. infinitely permeable slotless iron - the configuration that has an
        exact analytic solution.
    """
    mp = params or MeshParams()
    g = geom
    Qs, poles = g.slots, g.poles
    W = coil_side_weights(winding) if winding is not None else None
    n_sec, ssign = find_symmetry(Qs, poles, None if slotless_ideal else W, symmetry)
    tau_s, tau_p = 2 * pi / Qs, 2 * pi / poles

    rr_gap, u = _gap_layout(g.R_m, g.R_s, mp.refine)
    t_layer = abs(rr_gap[1] - rr_gap[0])
    NL = Qs * poles // gcd(Qs, poles)
    target = 2 * pi * 0.5 * (g.R_m + g.R_s) / (mp.ring_aspect * t_layer)
    c = max(mp.min_ring_per_cogging_period, int(ceil(target / NL)),
            int(ceil(12 * Qs / NL)), int(ceil(10 * poles / NL)))
    c += c % 2
    N_full = NL * c
    N = N_full // n_sec
    h_ring = 2 * pi / N_full                           # angular pitch
    arc = h_ring * g.R_s                               # tangential element size at the bore
    h_bulk = mp.bulk_ratio * arc
    npad = max(2, int(round(3 * mp.refine)))
    bld = _Builder()
    th_s0, th_r0 = -tau_s / 2, -tau_p / 2
    k = np.arange(N + 1)
    info = {}

    def cnt(length, h, nmin):
        return max(int(round(nmin * mp.refine)), int(ceil(length / h - 1e-9)))

    # ---------------- rotor: band ring -> gap -> magnet -> yoke -> pad -------
    a_half = g.magnet_arc_ratio * tau_p / 2
    full_arc = g.magnet_arc_ratio > 0.9995
    n_pole = N_full // poles
    if full_arc:
        edges, counts, blk_region = np.array([-tau_p / 2, tau_p / 2]), [n_pole], [MAGNET]
    else:
        edges = np.array([-tau_p / 2, -a_half, a_half, tau_p / 2])
        n_a, n_hm = _alloc([tau_p / 2 - a_half, a_half], n_pole // 2, [1, 2])
        counts, blk_region = [n_a, 2 * n_hm, n_a], [AIR, MAGNET, AIR]
    blocks = [(rr_gap[1 + u], rr_gap[1], u, "gapu")] if u > 0 else []
    r_gap_rows = rr_gap[1 + u:0:-1]                   # ring ... first uniform radius
    blocks = [(r_gap_rows[i], r_gap_rows[i + 1], 1, "gapu") for i in range(u)]
    blocks += [(rr_gap[1], g.R_m, 1, "gapt"),
               (g.R_m, g.R_r, cnt(g.magnet_thickness, 2.0 * arc, 3), "magnet")]
    if not slotless_ideal:
        R_back = g.R_rotor_back
        R_pad = R_back * mp.pad_inner if g.sgn > 0 else R_back * (1 + mp.pad_outer)
        blocks += [(g.R_r, R_back, cnt(g.rotor_yoke, h_bulk, 3), "ryoke"),
                   (R_back, R_pad, npad, "pad")]
    r_rot, row_tag = _radial(blocks)
    n_poles_sec = poles // n_sec
    T1 = _block_rows(edges[None, :], counts)[0]
    Tsurf = np.concatenate([T1[:1]] + [T1[1:] + m * tau_p for m in range(n_poles_sec)])
    Tuni = th_r0 + k * h_ring
    Trot = np.stack([Tuni if j <= u else Tsurf for j in range(len(r_rot))])
    colblk = np.tile(np.repeat(np.arange(len(counts)), counts), n_poles_sec)
    colpole = np.repeat(np.arange(n_poles_sec), sum(counts))
    tags = np.array(row_tag)
    ids_rot, tri, ci, cj = bld.add_patch(r_rot, Trot, True, ssign, not slotless_ideal,
                                         alternate=tags != "gapu")
    tag = tags[ci]
    blk = np.array(blk_region)[colblk[cj]]
    region = np.where(tag == "magnet", blk, np.where(tag == "ryoke", ROTOR_IRON, AIR))
    gapu = tag == "gapu"
    part = np.where(tag == "ryoke", P_RYOKE, np.where(gapu | (tag == "gapt"), P_GAP, P_NONE))
    pole = np.where(region == MAGNET, colpole[cj], -1)
    bld.add_tris(tri, region=region, part=part, pole=pole, elem_rotor=True, arkkio=gapu,
                 gap_layer=np.where(gapu, u - 1 - ci, -1), gap_col=np.where(gapu, cj, -1))
    ring_r = ids_rot[0]

    # ---------------- stator: band ring -> gap -> tip -> slot -> yoke -> pad --
    r_gap_rows = rr_gap[2 + u:len(rr_gap) - 1]        # ring ... last uniform radius
    Tuni = th_s0 + k * h_ring
    surf_s = None
    if slotless_ideal:
        r_sta = rr_gap[2 + u:]
        ids_sta, tri, ci, cj = bld.add_patch(r_sta, np.tile(Tuni, (len(r_sta), 1)), False, ssign, False,
                                             alternate=False)
        bld.add_tris(tri, region=AIR, part=P_GAP, arkkio=True, gap_layer=100 + ci, gap_col=cj)
        surf_s = ids_sta[-1]
        r_ark_s = rr_gap[-1]
    else:
        wt, bo = g.tooth_width, g.slot_opening
        R_top, R_bot, R_back = g.R_slot_top, g.R_slot_bottom, g.R_stator_back

        def th_t(r):
            return tau_s / 2 - np.arcsin(wt / (2 * r))

        def th_o(r):
            return np.arcsin(np.minimum(bo / (2 * r), 1.0))
        open_slot = max(th_o(g.R_s) / th_t(g.R_s), th_o(R_top) / th_t(R_top)) > 0.97
        ratio = 0.5 if open_slot else float(th_o(R_top) / th_t(R_top))
        R_pad = R_back * (1 + mp.pad_outer) if g.sgn > 0 else R_back * mp.pad_inner
        blocks = [(r_gap_rows[i], r_gap_rows[i + 1], 1, "gapu") for i in range(u)]
        blocks += [(rr_gap[-2], g.R_s, 1, "gapt"),
                   (g.R_s, R_top, cnt(g.tooth_tip_height, 1.5 * arc, 2), "tip"),
                   (R_top, R_bot, cnt(g.slot_depth, h_bulk, 4), "slot"),
                   (R_bot, R_back, cnt(g.stator_yoke, h_bulk, 3), "syoke"),
                   (R_back, R_pad, npad, "pad")]
        r_sta, row_tag = _radial(blocks)
        tags = np.array(row_tag + [row_tag[-1]])       # tag of the block *below* each node row
        j_surf = u + 1                                 # node row on the bore
        j_top = j_surf + blocks[u + 1][2]
        j_bot = j_top + blocks[u + 2][2]
        nrow = len(r_sta)
        tt, to = np.empty(nrow), np.empty(nrow)
        for j, r in enumerate(r_sta):
            if j <= j_top:
                rj = max(r, g.R_s) if g.sgn > 0 else min(r, g.R_s)
                tt[j] = th_t(rj)
                to[j] = 0.5 * tt[j] if open_slot else th_o(rj)
            elif j <= j_bot:
                tt[j] = th_t(r)
                to[j] = ratio * tt[j]
            else:
                tt[j] = th_t(R_bot)
                to[j] = ratio * tt[j]
        if np.any(tt <= 0) or np.any(to >= tt):
            raise ValueError("stator geometry cannot be meshed (teeth overlap or opening wider than slot)")
        half = np.full(nrow, tau_s / 2)
        zero = np.zeros(nrow)
        edges = np.stack([-half, -tt, -to, zero, to, tt, half], axis=1)
        n_t, n_ov, n_o = _alloc([tau_s / 2 - tt[j_surf], tt[j_surf] - to[j_surf], to[j_surf]],
                                N_full // (2 * Qs), [2, 1, 1])
        counts = [n_t, n_ov, n_o, n_o, n_ov, n_t]
        n_slots_sec = Qs // n_sec
        T1 = _block_rows(edges, counts)
        Tsta = np.concatenate([T1[:, :1]] + [T1[:, 1:] + s * tau_s for s in range(n_slots_sec)], axis=1)
        Tsta[:u + 1] = Tuni                            # uniform rows of the gap
        colblk = np.tile(np.repeat(np.arange(6), counts), n_slots_sec)
        colslot = np.repeat(np.arange(n_slots_sec), sum(counts))
        rtag = np.array(row_tag)
        ids_sta, tri, ci, cj = bld.add_patch(r_sta, Tsta, False, ssign, True, alternate=rtag != "gapu")
        tag = rtag[ci]
        cb, cs = colblk[cj], colslot[cj]
        tooth_col = (cb == 0) | (cb == 5)
        over_col = (cb == 1) | (cb == 4)
        is_tip, is_slot, is_yoke = tag == "tip", tag == "slot", tag == "syoke"
        gapu = tag == "gapu"
        tip_iron = is_tip & (tooth_col | (over_col & (not open_slot)))
        region = np.where(tip_iron | (is_slot & tooth_col) | is_yoke, STATOR_IRON,
                          np.where(is_slot, COIL, AIR))
        part = np.where(tip_iron, P_TIP, np.where(is_slot & tooth_col, P_TOOTH,
                        np.where(is_yoke, P_SYOKE, np.where(gapu | (tag == "gapt"), P_GAP, P_NONE))))
        coil = region == COIL
        slot = np.where(coil, cs, -1)
        halfslot = np.where(coil, (cb >= 3).astype(int), -1)
        # tooth t sits between slot t and slot t+1: +theta side columns of slot t, -theta side of slot t+1
        tooth = np.where((part == P_TIP) | (part == P_TOOTH),
                         np.where(cb >= 3, cs, (cs - 1) % n_slots_sec), -1)
        bld.add_tris(tri, region=region, part=part, slot=slot, half=halfslot, tooth=tooth, arkkio=gapu,
                     gap_layer=np.where(gapu, 100 + ci, -1), gap_col=np.where(gapu, cj, -1))
        info.update(open_slot=bool(open_slot))
        r_ark_s = rr_gap[-2]
    ring_s = ids_sta[0]

    x, y, rot, tri, attr, dof, sign, n_dof = bld.finish(_DEFAULTS)
    if not np.any(dof < 0) and ssign > 0:
        # pure Neumann problem with a periodic sector: A is defined up to a constant
        pin = ring_s[0]
        d = dof[pin]
        dof = np.where(dof == d, -1, np.where(dof > d, dof - 1, dof))
        n_dof -= 1
        info["pinned_node"] = int(pin)
    info.update(slotless_ideal=bool(slotless_ideal), gap_layers=int(len(rr_gap) - 1))
    if surf_s is not None:
        info["surface_nodes_stator"] = np.asarray(surf_s).tolist()
    return MotorMesh(x=x, y=y, node_rotor=rot, tri=tri, dof=dof, sign=sign, n_dof=n_dof,
                     n_sectors=n_sec, sector_sign=ssign, ring_s=ring_s, ring_r=ring_r,
                     r_ring_s=float(rr_gap[2 + u]), r_ring_r=float(rr_gap[1 + u]),
                     th_s0=th_s0, th_r0=th_r0, ring_pitch=h_ring,
                     r_arkkio=(float(min(rr_gap[1], r_ark_s)), float(max(rr_gap[1], r_ark_s))),
                     info=info, **attr)
