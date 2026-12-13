"""2-D nonlinear magnetostatic finite-element solver on a polar grid.

Purpose: an independent numerical check of the analytical models (field,
back-EMF, torque, cogging, inductance, saturation) that needs no external
mesher.  It is slower than the analytical model (seconds per rotor position)
and is meant for validation and final checks, not for inner optimisation loops.

Formulation
-----------
Vector potential A_z on first-order triangles:

    curl( nu curl A ) = J + curl( nu Br )          B = curl A,  H = nu (B - Br)

weak form, test function w:

    int nu grad A . grad w dS = int J w dS + int nu (Br_x dw/dy - Br_y dw/dx) dS

Iron is nonlinear (nu = nu(|B|^2), Newton-Raphson with backtracking);
magnets are linear with remanence Br and recoil permeability mu_r.

Mesh
----
Structured grid in (r, theta), uniform in theta, each cell split into two
triangles.  Material is assigned per cell from its centroid.  Because the
grid is uniform in theta, rotating the rotor by a whole number of cells only
shifts the rotor material map - no remeshing and no sliding-interface
interpolation error.  The number of cells is a multiple of lcm(Qs, 2p) so
slot and pole pitches are whole numbers of cells.  A periodic sector
2 pi / gcd(Qs, p) is modelled.

Torque uses Arkkio's volume-integral form of the Maxwell stress over the
air-gap band; flux linkage is the slot-averaged vector potential.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import pi, gcd

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from ..core.materials import MU0
from ..pmsm.machine import SPMMachine

AIR, MAGNET, STATOR_IRON, ROTOR_IRON, COIL = 0, 1, 2, 3, 4


@dataclass
class FEMSolution:
    A: np.ndarray                 # nodal vector potential [Wb/m]
    torque: float                 # torque on the rotor [N m], positive = +theta
    flux_linkage: np.ndarray      # phase-winding flux linkages [Wb], shape (3,)
    alpha: float                  # rotor angle [rad mech]
    B_tooth: float                # peak mean flux density across a tooth body [T]
    B_stator_yoke: float
    B_rotor_yoke: float
    B_max_iron: float
    iterations: int
    converged: bool
    Bx: np.ndarray
    By: np.ndarray


class PolarFEM:
    def __init__(self, machine: SPMMachine, cells_per_cogging_period: int = 8,
                 min_cells_per_slot: int = 40, radial_scale: float = 1.0,
                 T_magnet: float = 20.0):
        self.m = machine
        g = machine.geom
        self.g = g
        self.T_magnet = T_magnet
        Qs, P = g.slots, g.poles
        NL = Qs * P // gcd(Qs, P)
        c = max(cells_per_cogging_period, int(np.ceil(min_cells_per_slot * Qs / NL)))
        c += c % 2                                   # even: slot centres and edges on grid lines
        self.N_full = NL * c
        self.t = gcd(Qs, g.p)
        self.N = self.N_full // self.t               # cells in the modelled sector
        self.dth = 2 * pi / self.N_full
        self.cells_per_cogging_period = c
        self._build_radial(radial_scale)
        self._build_mesh()
        self._classify_stator()
        self._lu_cache = None

    # ------------------------------------------------------------------
    def _build_radial(self, scale: float):
        g = self.g
        Rout, Rin = g.outer_radius, min(g.R_rotor_back, g.R_stator_back)
        pad_o = 0.25 * Rout
        R0 = max(0.35 * Rin, Rin - 0.5 * Rout)

        def n(x):
            return max(2, int(round(x * scale)))
        if g.rotor_type == "inner":
            bands = [(R0, g.R_rotor_back, n(3), "pad"),
                     (g.R_rotor_back, g.R_r, n(5), "ryoke"),
                     (g.R_r, g.R_m, n(6), "magnet"),
                     (g.R_m, g.R_s, n(4), "gap"),
                     (g.R_s, g.R_slot_top, n(3), "tip"),
                     (g.R_slot_top, g.R_slot_bottom, n(14), "slot"),
                     (g.R_slot_bottom, g.R_stator_back, n(6), "syoke"),
                     (g.R_stator_back, g.R_stator_back + pad_o, n(3), "pad")]
        else:
            bands = [(R0, g.R_stator_back, n(3), "pad"),
                     (g.R_stator_back, g.R_slot_bottom, n(6), "syoke"),
                     (g.R_slot_bottom, g.R_slot_top, n(14), "slot"),
                     (g.R_slot_top, g.R_s, n(3), "tip"),
                     (g.R_s, g.R_m, n(4), "gap"),
                     (g.R_m, g.R_r, n(6), "magnet"),
                     (g.R_r, g.R_rotor_back, n(5), "ryoke"),
                     (g.R_rotor_back, g.R_rotor_back + pad_o, n(3), "pad")]
        r, tags = [bands[0][0]], []
        for a, b, k, tag in bands:
            r.extend(np.linspace(a, b, k + 1)[1:].tolist())
            tags.extend([tag] * k)
        self.r = np.array(r)
        self.row_tag = np.array(tags)

    def _build_mesh(self):
        Nr, N = len(self.r), self.N
        self.Nr = Nr
        self.n_nodes = Nr * N
        i = np.repeat(np.arange(Nr - 1), N)
        j = np.tile(np.arange(N), Nr - 1)
        self.cell_i, self.cell_j = i, j
        a = i * N + j
        b = (i + 1) * N + j
        c = (i + 1) * N + (j + 1) % N
        d = i * N + (j + 1) % N
        r0, r1 = self.r[i], self.r[i + 1]
        t0, t1 = j * self.dth, (j + 1) * self.dth
        xa, ya = r0 * np.cos(t0), r0 * np.sin(t0)
        xb, yb = r1 * np.cos(t0), r1 * np.sin(t0)
        xc, yc = r1 * np.cos(t1), r1 * np.sin(t1)
        xd, yd = r0 * np.cos(t1), r0 * np.sin(t1)
        alt = ((i + j) % 2 == 0)
        # split 1: (a,b,c),(a,c,d) ; split 2: (a,b,d),(b,c,d)
        n1 = np.where(alt[:, None], np.stack([a, b, c], 1), np.stack([a, b, d], 1))
        n2 = np.where(alt[:, None], np.stack([a, c, d], 1), np.stack([b, c, d], 1))
        X1 = np.where(alt[:, None], np.stack([xa, xb, xc], 1), np.stack([xa, xb, xd], 1))
        Y1 = np.where(alt[:, None], np.stack([ya, yb, yc], 1), np.stack([ya, yb, yd], 1))
        X2 = np.where(alt[:, None], np.stack([xa, xc, xd], 1), np.stack([xb, xc, xd], 1))
        Y2 = np.where(alt[:, None], np.stack([ya, yc, yd], 1), np.stack([yb, yc, yd], 1))
        self.tri = np.concatenate([n1, n2])
        X, Y = np.concatenate([X1, X2]), np.concatenate([Y1, Y2])
        self.n_cells = len(a)
        self.tri_cell = np.concatenate([np.arange(self.n_cells)] * 2)
        bb = np.stack([Y[:, 1] - Y[:, 2], Y[:, 2] - Y[:, 0], Y[:, 0] - Y[:, 1]], 1)
        cc = np.stack([X[:, 2] - X[:, 1], X[:, 0] - X[:, 2], X[:, 1] - X[:, 0]], 1)
        area = 0.5 * ((X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0]))
        assert np.all(area > 0)
        self.b, self.c, self.area = bb, cc, area
        self.S = (bb[:, :, None] * bb[:, None, :] + cc[:, :, None] * cc[:, None, :]) / (4 * area[:, None, None])
        xc_, yc_ = X.mean(1), Y.mean(1)
        self.tri_r = np.hypot(xc_, yc_)
        self.tri_th = np.arctan2(yc_, xc_) % (2 * pi)
        # cell centroid (polar midpoint) used for material classification
        self.cell_r = 0.5 * (r0 + r1)
        self.cell_th = (j + 0.5) * self.dth
        self.cell_tag = self.row_tag[i]
        self.rows = self.tri[:, :, None].repeat(3, 2).ravel()
        self.cols = self.tri[:, None, :].repeat(3, 1).ravel()
        free = np.ones(self.n_nodes, bool)
        free[:N] = False
        free[-N:] = False
        self.free = np.flatnonzero(free)
        self._free_map = -np.ones(self.n_nodes, int)
        self._free_map[self.free] = np.arange(len(self.free))

    def _classify_stator(self):
        g = self.g
        tau = g.slot_pitch_angle
        th, r, tag = self.cell_th, self.cell_r, self.cell_tag
        mat = np.zeros(self.n_cells, int)
        mat[tag == "syoke"] = STATOR_IRON
        # tooth tips: iron except over the slot opening (slot centres at s*tau)
        d_slot = (th + tau / 2) % tau - tau / 2
        tip = tag == "tip"
        half_open = max(round(g.slot_opening / (2 * g.R_s) / self.dth), 1) * self.dth
        self.slot_opening_eff = 2 * half_open * g.R_s
        mat[tip & (np.abs(d_slot) > half_open)] = STATOR_IRON
        # tooth bodies: parallel sided, centred between slots
        d_tooth = th % tau - tau / 2
        slot = tag == "slot"
        in_tooth = np.abs(r * np.sin(d_tooth)) < g.tooth_width / 2
        mat[slot & in_tooth] = STATOR_IRON
        mat[slot & ~in_tooth] = COIL
        self.stator_mat = mat
        self.cell_slot = np.round(th / tau).astype(int) % g.slots
        self.cell_tooth = np.floor(th / tau).astype(int) % g.slots
        cell_area = self.area[:self.n_cells] + self.area[self.n_cells:]
        self.cell_area = cell_area
        ns = g.slots // self.t
        self.n_slots_sector = ns
        coil = mat == COIL
        self.slot_area_mesh = np.bincount(self.cell_slot[coil] % ns, weights=cell_area[coil], minlength=ns)
        # effective (meshed) tooth width at mid slot depth, for like-for-like comparisons
        mid_row = np.flatnonzero(self.row_tag == "slot")
        mid_row = mid_row[len(mid_row) // 2]
        sel = (self.cell_i == mid_row) & (mat == STATOR_IRON)
        self.tooth_width_eff = sel.sum() * self.dth * self.cell_r[sel][0] / ns if sel.any() else g.tooth_width

    def _rotor_materials(self, k_cells: int):
        """Material map and remanence vectors with the rotor advanced by k cells."""
        g = self.g
        alpha = k_cells * self.dth
        th = self.cell_th - alpha
        tag = self.cell_tag
        mat = self.stator_mat.copy()
        mat[tag == "ryoke"] = ROTOR_IRON
        tau_p = g.pole_pitch_angle
        m_idx = np.round(th / tau_p)
        dth = th - m_idx * tau_p
        Np = self.N_full // g.poles
        half = max(round(g.magnet_arc_ratio * Np / 2), 1) * self.dth
        self.magnet_arc_eff = 2 * half / tau_p
        mag = (tag == "magnet") & (np.abs(dth) < half)
        mat[mag] = MAGNET
        sign = np.where(m_idx % 2 == 0, 1.0, -1.0)
        Br = self.m.magnet.Br(self.T_magnet)
        if g.magnetization == "radial":
            ang = self.cell_th
        else:
            ang = m_idx * tau_p + alpha
        Brx = np.where(mag, Br * sign * np.cos(ang), 0.0)
        Bry = np.where(mag, Br * sign * np.sin(ang), 0.0)
        return mat, Brx, Bry

    # ------------------------------------------------------------------
    def effective_geometry(self) -> dict:
        """Geometry as actually meshed (edges snapped to the grid)."""
        self._rotor_materials(0)
        return {"magnet_arc_ratio": self.magnet_arc_eff, "slot_opening": self.slot_opening_eff,
                "tooth_width": self.tooth_width_eff,
                "slot_area": float(self.slot_area_mesh.mean())}

    def _assemble(self, w):
        K = sp.coo_matrix(((self.S * w[:, None, None]).ravel(), (self.rows, self.cols)),
                          shape=(self.n_nodes, self.n_nodes)).tocsr()
        return K

    def solve(self, k_cells: int = 0, currents=(0.0, 0.0, 0.0), magnets: bool = True,
              nonlinear: bool = True, A0: np.ndarray | None = None, tol: float = 1e-6,
              max_iter: int = 40, mu_r_iron: float | None = None) -> FEMSolution:
        """Solve one rotor position (rotor advanced by ``k_cells`` grid cells).

        currents : phase-winding currents (ia, ib, ic) [A]
        mu_r_iron: if given, iron is linear with this permeability
        """
        m, g = self.m, self.g
        mat, Brx, Bry = self._rotor_materials(k_cells)
        if not magnets:
            Brx, Bry = np.zeros_like(Brx), np.zeros_like(Bry)
        tm = mat[self.tri_cell]
        nu_lin = np.full(len(tm), 1.0 / MU0)
        nu_lin[tm == MAGNET] = 1.0 / (MU0 * m.magnet.mu_r)
        iron_s, iron_r = tm == STATOR_IRON, tm == ROTOR_IRON
        if mu_r_iron is not None or not nonlinear:
            mu = mu_r_iron if mu_r_iron is not None else 5000.0
            nu_lin[iron_s | iron_r] = 1.0 / (MU0 * mu)
            nonlinear = False
        # sources
        f = np.zeros(self.n_nodes)
        nu_m = 1.0 / (MU0 * m.magnet.mu_r)
        bx, by = Brx[self.tri_cell], Bry[self.tri_cell]
        fm = 0.5 * nu_m * (bx[:, None] * self.c - by[:, None] * self.b)
        np.add.at(f, self.tri.ravel(), fm.ravel())
        C = m.winding.conductor_matrix()
        I_slot = m.turns_eff * (C.T @ np.asarray(currents, float))        # (Qs,)
        ns = self.n_slots_sector
        J_cell = np.where(mat == COIL, I_slot[self.cell_slot] / self.slot_area_mesh[self.cell_slot % ns], 0.0)
        fj = (J_cell[self.tri_cell] * self.area / 3.0)[:, None].repeat(3, 1)
        np.add.at(f, self.tri.ravel(), fj.ravel())

        A = np.zeros(self.n_nodes) if A0 is None else A0.copy()
        fr = self.free
        it, conv = 0, True
        if not nonlinear:
            K = self._assemble(nu_lin)[fr][:, fr].tocsc()
            A[fr] = splu(K).solve(f[fr])
        else:
            conv = False
            fnorm = np.linalg.norm(f[fr]) + 1e-30

            def state(Av):
                Ae = Av[self.tri]
                SA = np.einsum("tij,tj->ti", self.S, Ae)
                B2 = np.einsum("ti,ti->t", Ae, SA) / self.area
                nu, dnu = nu_lin.copy(), np.zeros(len(tm))
                for mask, steel in ((iron_s, m.steel), (iron_r, m.rotor_steel)):
                    n_, d_ = steel.nu_of_B2(B2[mask])
                    nu[mask], dnu[mask] = n_, d_
                R = np.zeros(self.n_nodes)
                np.add.at(R, self.tri.ravel(), (nu[:, None] * SA).ravel())
                return SA, nu, dnu, R - f
            SA, nu, dnu, R = state(A)
            rn = np.linalg.norm(R[fr])
            for it in range(1, max_iter + 1):
                if rn / fnorm < tol:
                    conv = True
                    break
                Je = nu[:, None, None] * self.S + (2 * dnu / self.area)[:, None, None] * SA[:, :, None] * SA[:, None, :]
                J = sp.coo_matrix((Je.ravel(), (self.rows, self.cols)),
                                  shape=(self.n_nodes, self.n_nodes)).tocsr()[fr][:, fr].tocsc()
                dA = splu(J).solve(-R[fr])
                step = 1.0
                while True:
                    A_try = A.copy()
                    A_try[fr] += step * dA
                    SA2, nu2, dnu2, R2 = state(A_try)
                    rn2 = np.linalg.norm(R2[fr])
                    if rn2 < rn or step < 1e-3:
                        break
                    step *= 0.5
                A, SA, nu, dnu, R, rn = A_try, SA2, nu2, dnu2, R2, rn2
            else:
                conv = rn / fnorm < tol
        return self._post(A, mat, k_cells, it, conv)

    # ------------------------------------------------------------------
    def _post(self, A, mat, k_cells, it, conv) -> FEMSolution:
        m, g = self.m, self.g
        Ae = A[self.tri]
        Bx = np.einsum("ti,ti->t", Ae, self.c) / (2 * self.area)
        By = -np.einsum("ti,ti->t", Ae, self.b) / (2 * self.area)
        # Arkkio torque over the gap band
        gap = (self.cell_tag == "gap")[self.tri_cell]
        ct, st = np.cos(self.tri_th[gap]), np.sin(self.tri_th[gap])
        Br_ = Bx[gap] * ct + By[gap] * st
        Bt_ = -Bx[gap] * st + By[gap] * ct
        thick = abs(g.R_s - g.R_m)
        T_inner = g.stack_length / (MU0 * thick) * np.sum(self.tri_r[gap] * Br_ * Bt_ * self.area[gap]) * self.t
        torque = g.sgn * T_inner
        # flux linkage: slot-mean A
        coil = (mat == COIL)[self.tri_cell]
        ns = self.n_slots_sector
        slot_t = self.cell_slot[self.tri_cell][coil] % ns
        intA = np.bincount(slot_t, weights=Ae[coil].mean(1) * self.area[coil], minlength=ns)
        A_slot = intA / self.slot_area_mesh
        C = m.winding.conductor_matrix()[:, :ns]
        psi = self.t * g.stack_length * m.turns_eff * (C @ A_slot)
        # iron flux densities
        Bmag = np.hypot(Bx, By)
        tcell_tag = self.cell_tag[self.tri_cell]
        tm = mat[self.tri_cell]
        rows = self.cell_i[self.tri_cell]
        slot_rows = np.flatnonzero(self.row_tag == "slot")
        mid = slot_rows[len(slot_rows) // 3: 2 * len(slot_rows) // 3 + 1]
        sel = (tm == STATOR_IRON) & np.isin(rows, mid)
        tooth_id = self.cell_tooth[self.tri_cell][sel] % ns
        num = np.bincount(tooth_id, weights=Bmag[sel] * self.area[sel], minlength=ns)
        den = np.bincount(tooth_id, weights=self.area[sel], minlength=ns)
        B_tooth = float((num / np.maximum(den, 1e-30)).max())

        def yoke_B(tag):
            s = tcell_tag == tag
            # mean |B| across the yoke thickness per angular cell, max over angle
            jj = self.cell_j[self.tri_cell][s]
            num = np.bincount(jj, weights=Bmag[s] * self.area[s], minlength=self.N)
            den = np.bincount(jj, weights=self.area[s], minlength=self.N)
            return float((num / den).max())
        iron = (tm == STATOR_IRON) | (tm == ROTOR_IRON)
        return FEMSolution(A=A, torque=float(torque), flux_linkage=psi, alpha=k_cells * self.dth,
                           B_tooth=B_tooth, B_stator_yoke=yoke_B("syoke"), B_rotor_yoke=yoke_B("ryoke"),
                           B_max_iron=float(Bmag[iron].max()), iterations=it, converged=bool(conv),
                           Bx=Bx, By=By)

    # ------------------------------------------------------------------
    def gap_field(self, sol: FEMSolution, r: float | None = None):
        """(theta, B_r, B_theta) along the gap row nearest radius r (default mid-gap)."""
        g = self.g
        r = 0.5 * (g.R_m + g.R_s) if r is None else r
        gap_cells = np.flatnonzero(self.cell_tag == "gap")
        rows = np.unique(self.cell_i[gap_cells])
        row = rows[np.argmin(np.abs(0.5 * (self.r[rows] + self.r[rows + 1]) - r))]
        cells = np.flatnonzero(self.cell_i == row)
        Brs, Bts = [], []
        for off in (0, self.n_cells):
            t = cells + off
            ct, st = np.cos(self.tri_th[t]), np.sin(self.tri_th[t])
            Brs.append((sol.Bx[t] * ct + sol.By[t] * st) * self.area[t])
            Bts.append((-sol.Bx[t] * st + sol.By[t] * ct) * self.area[t])
        a = self.area[cells] + self.area[cells + self.n_cells]
        return self.cell_th[cells], (Brs[0] + Brs[1]) / a, (Bts[0] + Bts[1]) / a, \
            0.5 * (self.r[row] + self.r[row + 1])

    def sweep(self, k_list, current_fn=None, nonlinear: bool = True, magnets: bool = True,
              mu_r_iron: float | None = None) -> list[FEMSolution]:
        """Solve a list of rotor positions; ``current_fn(alpha) -> (ia, ib, ic)``."""
        out, A0 = [], None
        for k in k_list:
            cur = current_fn(k * self.dth) if current_fn else (0.0, 0.0, 0.0)
            s = self.solve(int(k), cur, magnets=magnets, nonlinear=nonlinear, A0=A0, mu_r_iron=mu_r_iron)
            A0 = s.A
            out.append(s)
        return out

    def cogging(self, n_points: int | None = None, nonlinear: bool = True,
                mu_r_iron: float | None = None) -> dict:
        """Cogging torque over one cogging period."""
        c = self.cells_per_cogging_period
        ks = np.arange(c + 1)
        sols = self.sweep(ks, nonlinear=nonlinear, mu_r_iron=mu_r_iron)
        T = np.array([s.torque for s in sols])
        return {"alpha": ks * self.dth, "torque": T, "peak": float(np.abs(T).max()),
                "peak_to_peak": float(np.ptp(T))}

    def inductance(self, i_test: float = 1.0, mu_r_iron: float = 5000.0) -> dict:
        """Self / mutual / synchronous phase inductance with magnets off (linear iron)."""
        s = self.solve(0, (i_test, 0.0, 0.0), magnets=False, mu_r_iron=mu_r_iron)
        Lself = s.flux_linkage[0] / i_test
        M = 0.5 * (s.flux_linkage[1] + s.flux_linkage[2]) / i_test
        return {"L_self": float(Lself), "M_mutual": float(M), "L_sync": float(Lself - M)}
