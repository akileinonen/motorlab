"""3-D finite-element model of a surface-PM machine: ``MotorFEM3D``.

    from motorlab.fem3d import MotorFEM3D
    fem = MotorFEM3D(machine, magnet_overhang=1.5e-3)
    sol = fem.solve(alpha=0.0, currents=(ia, ib, ic))
    fem.open_circuit(); fem.cogging(); fem.load(i_peak=10.0); fem.inductances()
    fem.end_effects()                      # what the third dimension changes

The cross-section, conventions, sweeps and result keys are those of the 2-D
solver (:class:`motorlab.fem.MotorFEM`); see docs/FEM3D.md for the mathematics.

Source field of the winding
---------------------------
The coils enter through a field T0 with curl T0 = J.  With a purely radial
T0 = t(r, theta, z) r^ ,

    J = curl T0 = (dt/dz) theta^  -  (1/r)(dt/dtheta) z^

so t is a stream function of current sheets on cylinders: no radial current,
and J is divergence free whatever t is.  For one coil with N turns and current i

    t = - N i  r w(r) / A  *  (u_go - u_return)  *  g(z)

where w(r) is the angular width of a coil side at radius r, A = int r w dr its
area, u rises linearly from 0 to 1 across the go (return) side, and g(z) is 1
along the stack, falls linearly to 0 across the end turn and is 0 beyond.
Inside the slots this is exactly the uniform current density of the 2-D model;
across the ends of the teeth it is the end turn, a band of uniform azimuthal
current density that closes every turn.

T0 is interpolated in the edge-element space: its degrees of freedom are the
line integrals of t dr along the mesh edges (4-point Gauss).  Interpolation
commutes with the curl, so the discrete current is divergence free and the
ampere-turns of every coil are exact.  In iron t depends on r only, the edge
integrals are path independent, and T0 is exactly a discrete gradient.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import pi

import os

import numpy as np
import scipy.sparse as sp

from ..fem.core import MU0, BHCurve, LinearMaterial, SolveInfo
from ..fem.mesh import (MeshParams, build_spm_mesh, coil_side_weights,
                        AIR, STATOR_IRON, ROTOR_IRON, MAGNET, COIL,
                        P_TOOTH, P_TIP, P_SYOKE, P_RYOKE)
from ..fem.motor import MotorFEM, _bh_source
from .core import (HCurve, Material, Tets, Assembler, Problem, solve_scalar_potential,
                   stiffness10, _EI, _EJ)
from .mesh import AxialMesh, ExtrudedMesh, graded_levels

_GX = np.array([0.06943184420297371, 0.33000947820757187, 0.6699905217924281, 0.9305681557970262])
_GW = np.array([0.17392742256872692, 0.32607257743127305, 0.32607257743127305, 0.17392742256872692])


@dataclass
class Solution3D:
    alpha: float
    currents: np.ndarray
    u: np.ndarray                  # scalar potential dofs [A]
    torque: float                  # Arkkio: Maxwell stress averaged over the gap volume [N m]
    torque_vw: float               # virtual work, = d(co-energy)/d(alpha) of the discrete model [N m]
    flux_linkage: np.ndarray       # (3,) [Wb]
    coenergy: float                # [J]
    H: np.ndarray                  # (m_static, 3) in the element's own frame [A/m]
    Bv: np.ndarray                 # (m_static, 3) [T]
    mu: tuple                      # converged secant permeabilities (in-plane, axial extra) per static element
    info: SolveInfo
    magnets_on: bool = True
    energy: float = 0.0            # i . psi - co-energy [J] (stored energy up to a constant)

    @property
    def B(self) -> np.ndarray:
        return np.sqrt(np.einsum("ij,ij->i", self.Bv, self.Bv))

    @property
    def converged(self) -> bool:
        return self.info.converged


class MotorFEM3D:
    """3-D nonlinear magnetostatic FE model of an SPM machine (scalar potential, tetrahedra).

    machine          SPMMachine
    mesh             cross-section MeshParams (default ``MeshParams.fast()``: the 3-D model
                     multiplies the unknowns by the number of levels)
    axial            AxialMesh (axial density)
    magnet_overhang  magnets longer than the stack by this much at each end [m] (negative: shorter)
    rotor_yoke_overhang  same for the rotor back iron (default: as the magnets, at least 0)
    end_clearance    straight part of the coil beyond the stack [m] (default: winding end_extension)
    end_height       axial thickness of the end turn [m] (default: mean width of a coil side)
    skew_deg         continuous rotor skew over the stack, mechanical degrees (default: the
                     geometry's skew_deg); rounded to a whole number of ring pitches and
                     modelled over the full length.  Flux linkage, mean torque and inductance
                     are reliable with skew, cogging and ripple are not (docs/FEM3D.md)
    end_effects      False: one layer without end regions - the 3-D solver on the 2-D problem
    rotor_laminated  treat the rotor back iron as a lamination stack too
    stacking         homogenise the lamination stack (in-plane curve and weak axial permeability)
    mu_r_iron        if given, all iron is linear and isotropic with this relative permeability
    slotless_ideal   validation mode: magnets and gap between ideal iron cylinders (phi = 0)
    symmetry, T_magnet, tol, warm_start, workers : as for MotorFEM
    """

    def __init__(self, machine, mesh: MeshParams | None = None, axial: AxialMesh | None = None,
                 symmetry: str = "auto", T_magnet: float = 20.0, stacking: bool = True,
                 mu_r_iron: float | None = None, slotless_ideal: bool = False,
                 magnet_overhang: float = 0.0, rotor_yoke_overhang: float | None = None,
                 end_clearance: float | None = None, end_height: float | None = None,
                 skew_deg: float | None = None, end_effects: bool = True, rotor_laminated: bool = False,
                 tol: float = 1e-8, warm_start: bool = True, workers=None, z_top: float | None = None,
                 method: str = "auto"):
        self._ctor_args = dict(machine=machine, mesh=mesh, axial=axial, symmetry=symmetry, T_magnet=T_magnet,
                               stacking=stacking, mu_r_iron=mu_r_iron, slotless_ideal=slotless_ideal,
                               magnet_overhang=magnet_overhang, rotor_yoke_overhang=rotor_yoke_overhang,
                               end_clearance=end_clearance, end_height=end_height, skew_deg=skew_deg,
                               end_effects=end_effects, rotor_laminated=rotor_laminated, tol=tol,
                               warm_start=warm_start, z_top=z_top, method=method)
        self.method = method
        self.workers = os.environ.get("MOTORLAB_FEM_WORKERS") if workers is None else workers
        if isinstance(self.workers, str) and self.workers.isdigit():
            self.workers = int(self.workers)
        self.machine = machine
        self.geom = g = machine.geom
        if skew_deg is None:
            skew_deg = (getattr(g, "skew_deg", 0.0) or 0.0) if end_effects else 0.0
        self.T_magnet, self.tol = T_magnet, tol
        self.L, self.p = g.stack_length, g.p
        self.slotless_ideal = slotless_ideal
        self.with_ends = end_effects
        mp = mesh or MeshParams.fast()
        ax = axial or AxialMesh()
        self.mesh2 = m2 = build_spm_mesh(g, machine.winding, mp, symmetry, slotless_ideal)
        self.n_sec = m2.n_sectors
        h = m2.ring_pitch
        # ---------------- axial layout ----------------
        zs = 0.5 * self.L
        zm = zs + magnet_overhang
        zy = zs + (max(magnet_overhang, 0.0) if rotor_yoke_overhang is None else rotor_yoke_overhang)
        if zm <= 0 or zy <= 0:
            raise ValueError("magnet or rotor yoke shorter than zero")
        A_side, depth = self._coil_side_area()
        self.end_clearance = machine.wspec.end_extension if end_clearance is None else end_clearance
        self.end_height = A_side / depth if end_height is None else end_height
        z1 = zs + max(self.end_clearance, 0.0)
        z2 = z1 + self.end_height
        self.z_stack, self.z_magnet, self.z_yoke, self.z_end = zs, zm, zy, (z1, z2)
        n_skew = int(round(abs(np.deg2rad(skew_deg)) / h)) if skew_deg else 0
        self.skew = n_skew * h * (1 if skew_deg >= 0 else -1)
        self.full_length = n_skew > 0
        if not end_effects:
            if n_skew or magnet_overhang:
                raise ValueError("end_effects=False is the 2-D problem: no skew, no overhang")
            z = np.array([0.0, zs])
            shift = None
            self.mult_z = 2.0
        else:
            g_len = g.airgap + g.magnet_thickness
            h0 = (ax.h_end or 0.4 * g_len) / ax.refine
            hmax = (ax.h_max or 0.25 * self.L) / ax.refine
            pad = ax.pad if ax.pad is not None else 0.6 * g.outer_radius
            top = (z_top if z_top is not None else max(zs, zm, zy, z2) + pad)
            if slotless_ideal:
                breaks, fine = [0.0, zm, top], [zm]
            else:
                breaks, fine = [0.0, zs, zm, zy, z1, z2, top], [zs, zm]
            if n_skew:
                up = graded_levels([b for b in breaks if b >= zs], fine, h0, ax.growth, hmax)
                st = np.linspace(-zs, zs, n_skew + 1)
                z = np.concatenate([-up[:0:-1], st, up[1:]])
                tw = np.arange(n_skew + 1) * (1 if skew_deg >= 0 else -1)
                shift = np.concatenate([np.full(len(up) - 1, tw[0]), tw, np.full(len(up) - 1, tw[-1])])
                shift = shift - tw[n_skew // 2]
                self.mult_z = 1.0
            else:
                z = graded_levels(breaks, fine, h0, ax.growth, hmax)
                shift = None
                self.mult_z = 2.0
        # skew: the stack-averaged twist is zero at alpha (odd layer counts need half a pitch)
        self._alpha_skew = 0.0
        if n_skew and n_skew % 2:
            self._alpha_skew = -0.5 * h * (1 if skew_deg >= 0 else -1)
        dn = None
        if slotless_ideal:
            r = np.hypot(m2.x, m2.y)
            dn = np.flatnonzero((np.abs(r - g.R_r) < 1e-9) | (np.abs(r - g.R_s) < 1e-9))
        self.mesh = M = ExtrudedMesh(m2, z, shift, dn)
        self.static = M.static
        self._static_asm = Assembler(self.static, M.n_dof)
        self._S10 = stiffness10(self.static)
        self.warm_start = warm_start
        self._u_warm, self._alpha_warm = None, 0.0
        self._setup_materials(mu_r_iron, stacking, rotor_laminated)
        self._setup_winding()
        S = machine.winding.harmonic_sum(self.p)
        self.phase_angle = np.angle(S) + pi / 2
        self.W = coil_side_weights(machine.winding)

    # sweeps, current conventions and post-processing shared with the 2-D model
    @property
    def ring_pitch(self) -> float:
        """Rotor step [rad] for which the sliding-band mesh repeats exactly."""
        return self.mesh2.ring_pitch

    steps_per_electrical_period = MotorFEM.steps_per_electrical_period
    steps_per_cogging_period = MotorFEM.steps_per_cogging_period
    d_axis_angle = MotorFEM.d_axis_angle
    electrical_angle = MotorFEM.electrical_angle
    phase_currents = MotorFEM.phase_currents
    dq_currents = MotorFEM.dq_currents
    to_dq = MotorFEM.to_dq
    _stride = MotorFEM._stride
    cogging = MotorFEM.cogging
    open_circuit = MotorFEM.open_circuit
    load = MotorFEM.load
    _period_sweep = MotorFEM._period_sweep
    torque_energy = MotorFEM.torque_energy
    dq_flux = MotorFEM.dq_flux

    # ------------------------------------------------------------------
    # set-up
    # ------------------------------------------------------------------
    def _slot_half_angle(self, r):
        g = self.geom
        return g.slot_pitch_angle / 2 - np.arcsin(g.tooth_width / (2 * r))

    def _coil_side_area(self):
        """Exact area of a half slot, A = int r tt(r) dr, and its radial depth."""
        g = self.geom
        a, b = sorted((g.R_slot_top, g.R_slot_bottom))
        x, w = np.polynomial.legendre.leggauss(24)
        r = 0.5 * (a + b) + 0.5 * (b - a) * x
        return float(0.5 * (b - a) * np.sum(w * r * self._slot_half_angle(r))), b - a

    def _setup_materials(self, mu_r_iron, stacking, rotor_laminated):
        M, m2, machine, g = self.mesh, self.mesh2, self.machine, self.geom
        zc = np.abs(M.t_centroid[:, 2])
        r2 = m2.region[M.t_tri]
        if not self.with_ends:
            zc = np.zeros(len(zc))
        reg = np.where((r2 == STATOR_IRON) & (zc < self.z_stack), STATOR_IRON,
                       np.where((r2 == ROTOR_IRON) & (zc < self.z_yoke), ROTOR_IRON,
                                np.where((r2 == MAGNET) & (zc < self.z_magnet), MAGNET,
                                         np.where((r2 == COIL) & (zc < self.z_stack), COIL, AIR))))
        self.region = reg
        self.part = np.where((reg == STATOR_IRON) | (reg == ROTOR_IRON), m2.part[M.t_tri], 0)
        self.Br = machine.magnet.Br(self.T_magnet)
        mu_mag = MU0 * machine.magnet.mu_r
        mag = reg == MAGNET
        self.mu_lin = np.where(mag, mu_mag, MU0)
        # magnetisation direction at the element centroid (rotor frame, twisted with the rotor)
        xc, yc = M.t_centroid[:, 0], M.t_centroid[:, 1]
        pole = m2.pole[M.t_tri]
        pol = np.where(pole % 2 == 0, 1.0, -1.0)
        if g.magnetization == "radial":
            d = np.arctan2(yc, xc)
        else:
            frac = M.t_bit.mean(axis=1)
            tw = (M.shift[M.t_lay] + frac * np.diff(M.shift)[M.t_lay]) * m2.ring_pitch
            d = pole * g.pole_pitch_angle + tw
        self.mdir = np.where(mag[:, None], np.stack([pol * np.cos(d), pol * np.sin(d), 0 * d], 1), 0.0)
        iso, lam = [], []
        self.stacking = 1.0
        if mu_r_iron is not None:
            cur_s = cur_r = HCurve(LinearMaterial(mu_r_iron))
            ks = kr = 1.0
            self.mu_lin = np.where((reg == STATOR_IRON) | (reg == ROTOR_IRON), MU0 * mu_r_iron, self.mu_lin)
        else:
            ks = getattr(machine.steel, "stacking", 1.0) if stacking else 1.0
            kr = getattr(machine.rotor_steel, "stacking", 1.0) if (stacking and rotor_laminated) else 1.0
            cur_s = HCurve(BHCurve.from_material(_bh_source(machine.steel), ks))
            cur_r = HCurve(BHCurve.from_material(_bh_source(machine.rotor_steel), kr))
            self.stacking = ks
        for code, cur, k, steel in ((STATOR_IRON, cur_s, ks, machine.steel), (ROTOR_IRON, cur_r, kr, machine.rotor_steel)):
            idx = np.flatnonzero(reg == code)
            if not len(idx) or cur.linear:
                continue
            if k < 1.0 and self.with_ends:
                # axial direction of a stack: steel and insulation in series
                mu_steel = HCurve(BHCurve.from_material(_bh_source(steel), 1.0)).mu_init
                mu_z = 1.0 / (k / mu_steel + (1.0 - k) / MU0)
                lam.append((idx, cur, mu_z))
            else:
                iso.append((idx, cur))
        self.curves = {STATOR_IRON: cur_s, ROTOR_IRON: cur_r}
        self.mat_static = Material(self.mu_lin, self.Br * self.mdir, iso, lam)
        self._iron = (reg == STATOR_IRON) | (reg == ROTOR_IRON)
        # cached assembly: nonlinear elements separately, linear elements once
        self._nl_idx = np.concatenate([i for i, *_ in iso + lam]) if (iso or lam) else np.zeros(0, int)
        if len(self._nl_idx):
            st = self.static
            sub = Tets(st.dof[self._nl_idx], st.sgn[self._nl_idx], st.G[self._nl_idx], st.vol[self._nl_idx])
            self._nl_asm = Assembler(sub, M.n_dof)
            a_lin = self.mu_lin.copy()
            a_lin[self._nl_idx] = 0.0
            self._base_static = self._static_asm.data(a_lin[:, None] * self._S10)

    def _stream(self, r, th):
        """t / (N i) of every phase at points (r, th) of the slot annulus: (3, ...) [1/m]."""
        g, wd = self.geom, self.machine.winding
        Qs, tau = g.slots, g.slot_pitch_angle
        n_sides = np.zeros(Qs, int)
        for c in wd.coils:
            n_sides[c.slot_in] += 1
            n_sides[c.slot_out] += 1
        tt = self._slot_half_angle(r)
        out = np.zeros((3,) + np.shape(r))
        for c in wd.coils:
            span = (c.slot_out - c.slot_in) % Qs
            th_in = c.slot_in * tau
            th_out = th_in + span * tau
            thc = 0.5 * (th_in + th_out)
            t = thc + np.mod(th - thc + pi, 2 * pi) - pi
            if n_sides[c.slot_in] == 1:
                a_g, w_g = th_in - tt, 2 * tt
            else:
                a_g, w_g = th_in, tt
            if n_sides[c.slot_out] == 1:
                a_r, w_r = th_out - tt, 2 * tt
            else:
                a_r, w_r = th_out - tt, tt
            u = np.clip((t - a_g) / w_g, 0.0, 1.0) - np.clip((t - a_r) / w_r, 0.0, 1.0)
            # r w / A is the same for both sides (a full slot has twice the width and twice the area)
            out[c.phase] -= c.sign * r * tt / self._A_side * u
        return out

    def _setup_winding(self):
        """Source field of each phase for 1 A: element-centroid values and the in-element variation."""
        M, m2, g = self.mesh, self.mesh2, self.geom
        self._A_side, _ = self._coil_side_area()
        self.T0_idx = np.zeros(0, int)
        self.T0_c = np.zeros((3, 0, 3))
        self.L_corr = np.zeros((3, 3))
        if self.slotless_ideal:
            return
        N_eff = self.machine.turns_eff
        z1, z2 = self.z_end
        if not self.with_ends:
            gz = np.ones(M.nlev)
        else:
            gz = np.clip((z2 - np.abs(M.z)) / (z2 - z1), 0.0, 1.0)
        r_lo, r_hi = sorted((g.R_slot_top, g.R_slot_bottom))
        rn = np.hypot(m2.x, m2.y)
        tol = 1e-9
        inband = (rn > r_lo - tol) & (rn < r_hi + tol) & ~m2.node_rotor
        on_lo, on_hi = inband & (rn < r_lo + tol), inband & (rn > r_hi - tol)
        tri = m2.tri
        tsel = np.flatnonzero(inband[tri].sum(axis=1) >= 2)
        # edge integrals  m0 = int t dr,  m1 = int s t dr  along i -> j  (s = 0 at i, 1 at j)
        M0 = np.zeros((3, len(tsel), 3, 3))
        M1 = np.zeros((3, len(tsel), 3, 3))
        for i, j in ((0, 1), (0, 2), (1, 2)):
            a, b = tri[tsel, i], tri[tsel, j]
            act = inband[a] & inband[b] & ~(on_lo[a] & on_lo[b]) & ~(on_hi[a] & on_hi[b])
            px = m2.x[a][:, None] + (m2.x[b] - m2.x[a])[:, None] * _GX[None, :]
            py = m2.y[a][:, None] + (m2.y[b] - m2.y[a])[:, None] * _GX[None, :]
            r = np.hypot(px, py)
            drds = (px * (m2.x[b] - m2.x[a])[:, None] + py * (m2.y[b] - m2.y[a])[:, None]) / r
            t = self._stream(np.clip(r, r_lo, r_hi), np.arctan2(py, px)) * N_eff
            m0 = np.sum(t * drds * _GW, axis=-1) * act
            m1 = np.sum(t * drds * _GW * _GX, axis=-1) * act
            M0[:, :, i, j], M1[:, :, i, j] = m0, m1
            M0[:, :, j, i], M1[:, :, j, i] = -m0, -(m0 - m1)
        # tets of those triangles in layers that reach below the top of the end turn
        pos = -np.ones(len(tri), int)
        pos[tsel] = np.arange(len(tsel))
        zmin = np.minimum(np.abs(M.z[:-1]), np.abs(M.z[1:]))
        tets = np.flatnonzero((pos[M.t_tri] >= 0) & ((zmin < z2 - 1e-12) | (not self.with_ends))[M.t_lay])
        e = pos[M.t_tri[tets]]
        loc, lev = M.t_loc[tets], M.t_lev[tets]
        G, V = self.static.G[tets], self.static.vol[tets]
        gv = gz[lev]                                              # (n, 4)
        Tc = np.zeros((3, len(tets), 3))
        Tv = np.zeros((3, len(tets), 4, 3))
        for mi, ni in zip(_EI, _EJ):
            pm, pn = loc[:, mi], loc[:, ni]
            tau = gv[:, mi] * M0[:, e, pm, pn] + (gv[:, ni] - gv[:, mi]) * M1[:, e, pm, pn]   # (3, n)
            Tc += tau[:, :, None] * (G[:, ni] - G[:, mi])[None] * 0.25
            Tv[:, :, mi] += tau[:, :, None] * G[None, :, ni]
            Tv[:, :, ni] -= tau[:, :, None] * G[None, :, mi]
        dev = Tv - Tc[:, :, None, :]
        # ---- make T0 vanish in the stator iron: subtract grad(tau), tau a nodal potential.
        # In a tooth t depends on r only, t = C r tt(r), so T0 = grad F with
        # F(r) = C int r tt dr (closed form); the tips sit at the potential of their tooth
        # end and the yoke at zero.  H is unchanged (phi shifts by tau); the unknown no
        # longer contains the large current-dependent part, which keeps H = T0 - grad(phi)
        # free of cancellation in iron and makes warm starts work when the currents change.
        a_t, tau_s = 0.5 * g.tooth_width, g.slot_pitch_angle

        def Fint(r):
            return tau_s * r * r / 4 - 0.5 * r * r * np.arcsin(a_t / r) - 0.5 * a_t * np.sqrt(r * r - a_t * a_t)
        tt_sel = np.flatnonzero((m2.part == P_TOOTH) | (m2.part == P_TIP))
        thc = np.arctan2(m2.y[tri[tt_sel]].mean(axis=1), m2.x[tri[tt_sel]].mean(axis=1))
        th_tooth = (np.round(thc / tau_s - 0.5) + 0.5) * tau_s
        r_mid = g.R_slot_mid
        C = self._stream(np.full(len(tt_sel), r_mid), th_tooth) * N_eff / (r_mid * self._slot_half_angle(r_mid))
        tau2 = np.zeros((3, m2.n_nodes))
        dF = Fint(np.clip(rn, r_lo, r_hi)) - Fint(g.R_slot_bottom)
        for v in range(3):
            nd = tri[tt_sel, v]
            tau2[:, nd] = C * dF[nd]
        has = np.any(tau2 != 0, axis=0)
        zmin_all = zmin[M.t_lay]
        tets2 = np.flatnonzero(has[M.t_node].any(axis=1) & ((zmin_all < z2 - 1e-12) | (not self.with_ends)))
        allidx = np.union1d(tets, tets2)
        Tc_all = np.zeros((3, len(allidx), 3))
        Tc_all[:, np.searchsorted(allidx, tets)] = Tc
        tv = tau2[:, M.t_node[tets2]] * gz[M.t_lev[tets2]][None]                     # (3, n2, 4)
        Tc_all[:, np.searchsorted(allidx, tets2)] -= np.einsum("ktv,tvd->ktd", tv, self.static.G[tets2])
        iron = self._iron[allidx]
        resid = np.abs(Tc_all[:, iron]).max() if iron.any() else 0.0
        scale_T = np.abs(Tc).max() + 1e-300
        dev_iron = np.abs(dev[:, self._iron[tets]]).max() if self._iron[tets].any() else 0.0
        if resid > 1e-7 * scale_T or dev_iron > 1e-7 * scale_T:
            raise RuntimeError("source field is not a discrete gradient in the stator iron")
        Tc_all[:, iron] = 0.0
        keep = np.flatnonzero(np.abs(Tc_all).sum(axis=(0, 2)) > 0)
        self.T0_idx = allidx[keep]
        self.T0_c = Tc_all[:, keep]
        self.T0_curl_residual_iron = float(max(resid, dev_iron) / scale_T)
        # exact integration of |H|^2 where T0 varies inside an element (always air):
        # int |T0 - T0_c|^2 = V/20 sum_vertices |T0_v - T0_c|^2, independent of phi
        dev[:, self._iron[tets]] = 0.0
        self.L_corr = MU0 * np.einsum("ktvd,ltvd,t->kl", dev, dev, V / 20.0)
        self._tau2, self._gz = tau2, gz

    # ------------------------------------------------------------------
    # solve
    # ------------------------------------------------------------------
    def _alpha_eff(self, alpha):
        return alpha + self._alpha_skew

    def solve(self, alpha: float = 0.0, currents=(0.0, 0.0, 0.0), magnets: bool = True,
              nonlinear: bool = True, u0: np.ndarray | None = None, frozen: tuple | None = None,
              max_iter: int = 60) -> Solution3D:
        """Solve the field for one rotor angle and one set of phase currents.

        frozen     ``Solution3D.mu`` of a previous solution: linear problem with those
                   permeabilities and the magnets off (for inductances)
        nonlinear  False: iron uses its initial (unsaturated) permeability
        """
        M = self.mesh
        cur = np.asarray(currents, float)
        band, Xb, mov, _ = M.band(self._alpha_eff(alpha))
        el = Tets.concat([self.static, band])
        ns, nb = len(self.static), len(band)
        ms = self.mat_static
        if frozen is not None:
            mat_s = Material.frozen(frozen[0], frozen[1])
        elif not nonlinear:
            a = self.mu_lin.copy()
            c = np.zeros(ns)
            for idx, curve in ms.iso:
                a[idx] = curve.mu_init
            for idx, curve, mu_z in ms.lam:
                a[idx] = curve.mu_init
                c[idx] = mu_z - curve.mu_init
            mat_s = Material(a, ms.Br if magnets else 0 * ms.Br, [], [], c)
        else:
            mat_s = ms if magnets else Material(ms.mu_lin, 0 * ms.Br, ms.iso, ms.lam)
        mat = Material.concat([mat_s, Material(np.full(nb, MU0), np.zeros((nb, 3)), [], [])])
        T0 = np.zeros((ns + nb, 3))
        if len(self.T0_idx):
            T0[self.T0_idx] = np.einsum("k,ktd->td", cur, self.T0_c)
        sa = self._static_asm
        ba = Assembler(band, M.n_dof)
        union = sa.pattern + ba.pattern
        union.sort_indices()
        ukeys = np.repeat(np.arange(M.n_dof, dtype=np.int64), np.diff(union.indptr)) * M.n_dof + union.indices
        pos_s, pos_b = np.searchsorted(ukeys, sa.keys), np.searchsorted(ukeys, ba.keys)

        def assemble(K):
            data = np.zeros(union.nnz)
            data[pos_s] = sa.data(K[:ns])
            data[pos_b] += ba.data(K[ns:])
            return data
        S10 = np.concatenate([self._S10, stiffness10(band)])
        standard = frozen is None and nonlinear
        base = asm_nl = None
        if standard and len(self._nl_idx):
            # the linear elements (air, magnets) give a matrix that does not depend on the
            # solution: static part cached, band part added per rotor angle
            base = np.zeros(union.nnz)
            base[pos_s] = self._base_static
            base[pos_b] += ba.data(MU0 * S10[ns:])
            pos_n = np.searchsorted(ukeys, self._nl_asm.keys)

            def asm_nl(K):
                data = np.zeros(union.nnz)
                data[pos_n] = self._nl_asm.data(K)
                return data
        prob = Problem(el, M.n_dof, mat, T0, (union.indices, union.indptr), assemble, S10, asm_nl, base)
        plain = u0 is None and magnets and standard
        if plain and self.warm_start and self._u_warm is not None and \
                abs(alpha - self._alpha_warm) <= 4.5 * self.ring_pitch:
            u0 = self._u_warm
        u, H, B, coef, info = solve_scalar_potential(prob, u0=u0, tol=self.tol, max_iter=max_iter,
                                                     method=self.method)
        if magnets and nonlinear and frozen is None and info.converged:
            self._u_warm, self._alpha_warm = u, float(alpha)
        scale = self.n_sec * self.mult_z
        Wc = scale * (prob.coenergy(H, B) + 0.5 * cur @ self.L_corr @ cur)
        psi = scale * (np.einsum("ktd,td,t->k", self.T0_c, B[self.T0_idx], el.vol[self.T0_idx])
                       + self.L_corr @ cur) if len(self.T0_idx) else np.zeros(3)
        # virtual work on the band: d/dalpha of mu0/2 V |grad phi|^2 with the rotor nodes moving
        gb = -H[ns:]
        vel = np.zeros_like(Xb)
        vel[..., 0], vel[..., 1] = -Xb[..., 1] * mov, Xb[..., 0] * mov
        Mv = np.einsum("tia,tib->tab", vel, band.G)               # dv_a / dx_b
        g2 = np.einsum("td,td->t", gb, gb)
        T_vw = scale * 0.5 * MU0 * np.sum(band.vol * (g2 * np.trace(Mv, axis1=1, axis2=2)
                                                      - 2 * np.einsum("ta,tab,tb->t", gb, Mv, gb)))
        T_ark = self._arkkio(B, Xb, el.vol, ns)
        sol = Solution3D(alpha=float(alpha), currents=cur, u=u, torque=T_ark, torque_vw=float(T_vw),
                         flux_linkage=psi, coenergy=float(Wc), H=H[:ns], Bv=B[:ns],
                         mu=(coef[0][:ns].copy(), coef[3][:ns].copy()), info=info, magnets_on=magnets)
        sol.energy = float(cur @ psi - Wc)
        return sol

    def _arkkio(self, B, Xb, vol, ns) -> float:
        M, m2 = self.mesh, self.mesh2
        if not hasattr(self, "_ark_idx"):
            self._ark_idx = np.flatnonzero(m2.arkkio[M.t_tri])
        idx = self._ark_idx
        c = M.t_centroid[idx]
        b = B[idx]
        r = np.hypot(c[:, 0], c[:, 1])
        s = np.sum((b[:, 0] * c[:, 0] + b[:, 1] * c[:, 1]) * (-b[:, 0] * c[:, 1] + b[:, 1] * c[:, 0]) / r * vol[idx])
        cb = Xb.mean(axis=1)
        bb = B[ns:]
        rb = np.hypot(cb[:, 0], cb[:, 1])
        s += np.sum((bb[:, 0] * cb[:, 0] + bb[:, 1] * cb[:, 1]) * (-bb[:, 0] * cb[:, 1] + bb[:, 1] * cb[:, 0])
                    / rb * vol[ns:])
        r_i, r_o = m2.r_arkkio
        return float(self.geom.sgn * self.n_sec * self.mult_z / (MU0 * (r_o - r_i)) * s)

    def _sweep_serial(self, alphas, currents, **kw):
        # each solve starts from the previous solution (extrapolating the potential across
        # rotor steps makes a worse starting point than the last solution itself)
        out = []
        for a, cur in zip(alphas, currents):
            out.append(self.solve(a, cur, u0=out[-1].u if out else None, **kw))
        return out

    def sweep(self, alphas, current_fn=None, workers=None, **kw):
        """Solve a sequence of rotor angles; ``current_fn(alpha) -> (ia, ib, ic)``."""
        alphas = [float(a) for a in np.atleast_1d(alphas)]
        currents = [np.asarray(current_fn(a), float) if current_fn is not None else np.zeros(3)
                    for a in alphas]
        from ..fem.parallel import resolve_workers
        n = resolve_workers(self.workers if workers is None else workers)
        if n > 1 and len(alphas) >= 2 * n:
            from .parallel import sweep as psweep
            return psweep(self, alphas, currents, n, kw)
        return self._sweep_serial(alphas, currents, **kw)

    # ------------------------------------------------------------------
    # lumped parameters and field quantities
    # ------------------------------------------------------------------
    def inductances(self, alpha: float | None = None, i_d: float = 0.0, i_q: float = 0.0,
                    i_test: float = 1.0) -> dict:
        """Phase and dq inductances by the frozen-permeability method, end windings included."""
        alpha = self.d_axis_angle() if alpha is None else alpha
        base = self.solve(alpha, self.dq_currents(alpha, i_d, i_q))
        psi = np.zeros((3, 3))
        for k in range(3):
            cur = np.zeros(3)
            cur[k] = i_test
            psi[:, k] = self.solve(alpha, cur, magnets=False, frozen=base.mu).flux_linkage / i_test
        out = {"L_matrix": psi.tolist(), "L_self": float(np.mean(np.diag(psi))),
               "M_mutual": float((psi.sum() - np.trace(psi)) / 6)}
        out["L_sync"] = out["L_self"] - out["M_mutual"]
        for name, (d, q) in (("L_d", (i_test, 0.0)), ("L_q", (0.0, i_test))):
            s = self.solve(alpha, self.dq_currents(alpha, d, q), magnets=False, frozen=base.mu)
            fd, fq = self.to_dq(alpha, s.flux_linkage)
            out[name] = float((fd if name == "L_d" else fq) / i_test)
        out["alpha"] = float(alpha)
        return out

    def iron_flux_densities(self, sol: Solution3D) -> dict:
        """Volume-averaged |B| in the tooth bodies and peak values in the iron parts [T]."""
        M, m2 = self.mesh, self.mesh2
        B, V = sol.B, self.static.vol
        out = {}
        body = self.part == P_TOOTH
        if body.any():
            t = m2.tooth[M.t_tri[body]]
            num = np.bincount(t, weights=(B * V)[body])
            den = np.bincount(t, weights=V[body])
            out["B_tooth"] = float((num[den > 0] / den[den > 0]).max())
        for name, code in (("B_tooth_tip_max", P_TIP), ("B_stator_yoke_max", P_SYOKE),
                           ("B_rotor_yoke_max", P_RYOKE)):
            s = self.part == code
            if s.any():
                out[name] = float(B[s].max())
                if code != P_TIP:
                    out[name.replace("_max", "_mean")] = float(np.sum(B[s] * V[s]) / V[s].sum())
        out["B_max_iron"] = float(B[self._iron].max()) if self._iron.any() else 0.0
        return out

    def demagnetization(self, sol: Solution3D, T_magnet: float | None = None) -> dict:
        """Lowest flux density along the magnetisation direction inside the magnets."""
        mag = self.region == MAGNET
        Bm = np.einsum("ij,ij->i", sol.Bv[mag], self.mdir[mag])
        T = self.T_magnet if T_magnet is None else T_magnet
        knee = float(self.machine.magnet.B_knee(T)) if hasattr(self.machine.magnet, "B_knee") else float("nan")
        V = self.static.vol[mag]
        below = Bm < knee
        return {"B_min": float(Bm.min()), "B_mean": float(np.sum(Bm * V) / V.sum()), "B_knee": knee,
                "safe": bool(Bm.min() > knee),
                "fraction_below_knee": float(V[below].sum() / V.sum()) if np.isfinite(knee) else 0.0}

    def axial_profile(self, sol: Solution3D, part: int = P_TOOTH) -> dict:
        """Volume-averaged |B| of an iron part (P_TOOTH, P_SYOKE, P_RYOKE, P_TIP) per layer."""
        M = self.mesh
        s = self.part == part
        lay = M.t_lay[s]
        V = self.static.vol[s]
        num = np.bincount(lay, weights=sol.B[s] * V, minlength=M.nlay)
        den = np.bincount(lay, weights=V, minlength=M.nlay)
        ok = den > 0
        return {"z": (0.5 * (M.z[:-1] + M.z[1:]))[ok], "B_mean": num[ok] / den[ok],
                "B_axial_rms": np.sqrt(np.bincount(lay, weights=sol.Bv[s, 2] ** 2 * V, minlength=M.nlay)[ok] / den[ok])}

    def field_surface(self, sol: Solution3D, cut: tuple[float, float] | None = None) -> dict:
        """Surface mesh of the solid parts with |B| per vertex, for 3-D display.

        The periodic sector is repeated around the whole machine and, if ``cut`` =
        (a0, a1) [rad, stator frame] is given, the mesh columns whose air-gap angle
        lies in that wedge are removed, so the field on the cut faces is visible.
        Half models (``mirror`` true) cover z >= 0 only; the faces in the mirror
        plane z = 0 are returned separately (``tri_mid``) so a viewer can either
        mirror the part or show the mid-stack cross-section.

        Returns {"mirror": bool, "parts": {name: {"pos" (n,3) float32 [m], "b" (n,)
        float32 [T], "tri" (m,3) uint32, "tri_mid" (k,3) uint32}}} (triangles wound
        counter-clockwise seen from outside) for the parts
        "stator", "rotor" (yoke) and "magnet".  ``b`` is the volume-weighted mean
        of |B| over the elements of the same part that share the vertex.
        ``sol`` may also be a ``post.FieldFrame``; then ``h`` (|H| [A/m]) and
        ``mu_r`` are returned per vertex as well.
        """
        M, m2 = self.mesh, self.mesh2
        n2, nlev, nsec = m2.n_nodes, M.nlev, self.n_sec
        nloc = n2 * nlev
        n_rot = int(m2.node_rotor.sum())
        ids = np.arange(n2)
        far_node = np.where(m2.node_rotor, ids, ids - n_rot) % (m2.N + 1) == m2.N
        master = np.where(far_node, ids - m2.N, ids)
        sa = 2 * pi / nsec
        B, V = sol.B, self.static.vol
        rot_angle = self._alpha_eff(sol.alpha)
        mirror = self.mult_z == 2.0
        parts = {}
        for name, code, rotor in (("stator", STATOR_IRON, False), ("rotor", ROTOR_IRON, True),
                                  ("magnet", MAGNET, True)):
            sel = np.flatnonzero(self.region == code)
            if not len(sel):
                continue
            node, lev = M.t_node[sel], M.t_lev[sel]
            loc = master[node] * nlev + lev                                 # (m, 4)
            far = far_node[node]
            den = np.bincount(loc.ravel(), weights=np.repeat(V[sel], 4), minlength=nloc)

            def vertex_mean(q):
                return np.bincount(loc.ravel(), weights=np.repeat(q[sel] * V[sel], 4), minlength=nloc)
            num = vertex_mean(B)
            extra = {k: vertex_mean(np.asarray(getattr(sol, src), float))
                     for k, src in (("h", "Hmag"), ("mu_r", "mu_r")) if hasattr(sol, src)}
            turn = rot_angle if rotor else 0.0
            # angle of the element's grid column at the air-gap ring: cutting along grid
            # columns gives smooth cut faces (they follow the tooth flanks)
            col = (np.where(m2.node_rotor, ids, ids - n_rot) % (m2.N + 1))[m2.tri].min(axis=1)
            th_c = (m2.th_r0 if rotor else m2.th_s0) + (col[M.t_tri[sel]] + 0.5) * m2.ring_pitch + turn
            tets = []
            for k in range(nsec):
                g = loc + ((k + far) % nsec) * nloc
                if cut is not None:
                    width = (cut[1] - cut[0]) % (2 * pi)
                    g = g[(th_c + k * sa - cut[0]) % (2 * pi) >= width]
                tets.append(g)
            T = np.concatenate(tets)
            if not len(T):
                continue
            F = T[:, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]].reshape(-1, 3)
            opp = T.reshape(-1)                                              # vertex opposite each face
            _, first, count = np.unique(np.sort(F, axis=1), axis=0, return_index=True, return_counts=True)
            keep = first[count == 1]                                         # faces of one element only
            F, opp = F[keep], opp[keep]
            mid = (((F % nloc) % nlev) == 0).all(axis=1) if mirror else np.zeros(len(F), bool)

            def coords(gid):
                ksec, l = np.divmod(gid, nloc)
                X = M.X[l // nlev, l % nlev]
                ang = ksec * sa + turn
                c, s_ = np.cos(ang), np.sin(ang)
                return np.stack([X[:, 0] * c - X[:, 1] * s_, X[:, 0] * s_ + X[:, 1] * c, X[:, 2]], axis=1), l

            # outward orientation: the normal points away from the element's fourth vertex
            P0, P1, P2, P3 = (coords(F[:, 0])[0], coords(F[:, 1])[0], coords(F[:, 2])[0], coords(opp)[0])
            inward = np.einsum("ij,ij->i", np.cross(P1 - P0, P2 - P0), P3 - P0) > 0
            F[inward] = F[inward][:, [0, 2, 1]]
            used, inv = np.unique(F, return_inverse=True)
            inv = inv.reshape(F.shape)
            pos, l = coords(used)
            parts[name] = {"pos": pos.astype(np.float32),
                           "b": (num[l] / np.maximum(den[l], 1e-300)).astype(np.float32),
                           **{k: (v[l] / np.maximum(den[l], 1e-300)).astype(np.float32) for k, v in extra.items()},
                           "tri": inv[~mid].astype(np.uint32), "tri_mid": inv[mid].astype(np.uint32)}
        return {"mirror": bool(mirror), "parts": parts}

    def end_effects(self, i_q: float = 0.0) -> dict:
        """What the third dimension changes, against the same solver without end regions.

        The reference is this model with ``end_effects=False`` (same cross-section mesh,
        same formulation, stack length only), so discretisation errors cancel in the
        ratios.  Returns the PM flux linkage of both and their ratio, the synchronous
        inductances and their difference (end-winding and end-leakage inductance), and
        with ``i_q`` the torque ratio at that q-axis current.
        """
        args = dict(self._ctor_args, end_effects=False, magnet_overhang=0.0, rotor_yoke_overhang=None,
                    skew_deg=0.0)
        ref = MotorFEM3D(**args)
        a = self.d_axis_angle()
        out = {}
        s3, s2 = self.solve(a), ref.solve(a)
        d3, d2 = self.to_dq(a, s3.flux_linkage)[0], ref.to_dq(a, s2.flux_linkage)[0]
        out.update(psi_pm_3d=float(d3), psi_pm_no_ends=float(d2), flux_factor=float(d3 / d2))
        L3, L2 = self.inductances(a, i_q=i_q), ref.inductances(a, i_q=i_q)
        out.update(L_sync_3d=L3["L_sync"], L_sync_no_ends=L2["L_sync"], L_end=L3["L_sync"] - L2["L_sync"],
                   L_d_3d=L3["L_d"], L_q_3d=L3["L_q"], L_d_no_ends=L2["L_d"], L_q_no_ends=L2["L_q"])
        if i_q:
            cur = self.dq_currents(a, 0.0, i_q)
            t3, t2 = self.torque_energy(a, cur), ref.torque_energy(a, cur)
            out.update(torque_3d=float(t3), torque_no_ends=float(t2), torque_factor=float(t3 / t2), i_q=float(i_q))
        prof = self.axial_profile(s3, P_TOOTH)
        if len(prof["z"]):
            k_mid, k_end = int(np.argmin(np.abs(prof["z"]))), int(np.argmax(np.abs(prof["z"])))
            out.update(B_tooth_mid_stack=float(prof["B_mean"][k_mid]), B_tooth_stack_end=float(prof["B_mean"][k_end]),
                       B_tooth_axial_rms_stack_end=float(prof["B_axial_rms"][k_end]))
        return out

    def report(self, i_peak: float = 0.0, gamma_deg: float = 0.0, n_points: int = 24,
               waveforms: bool = False, end_effects: bool = True) -> dict:
        """One-call, JSON-serialisable 3-D evaluation (same layout as ``MotorFEM.report``).

        Open-circuit and cogging sweeps; with ``i_peak`` the load sweep, inductances and
        demagnetisation check; ``end_effects`` adds the comparison against the model
        without end regions.  ``n_points`` per electrical period (a multiple of 6 is used).
        """
        def js(v):
            if isinstance(v, dict):
                return {k: js(x) for k, x in v.items()}
            if isinstance(v, np.ndarray):
                return v.tolist()
            if isinstance(v, (np.floating, np.integer, np.bool_)):
                return v.item()
            return v
        wave = ("alpha", "theta_e", "psi", "dpsi_dalpha", "torque", "torque_arkkio", "torque_vw", "energy")

        def trim(d):
            return js(d if waveforms else {k: v for k, v in d.items() if k not in wave})
        oc = self.open_circuit(n_points)
        a_d = self.d_axis_angle()
        s0 = self.solve(a_d)
        out = {"mesh": js(self.summary()), "open_circuit": trim(oc),
               "iron_flux_density_no_load": js(self.iron_flux_densities(s0)),
               "kt_no_load_Nm_per_A_peak": 1.5 * self.p * oc["psi_1"]}
        ok = oc["converged"]
        if not self.full_length:
            cg = self.cogging(max(12, n_points // 6))
            out["cogging"] = trim(cg)
            ok = ok and cg["converged"]
        else:
            out["cogging"] = {"note": "not computed for skewed models (mesh handedness, see docs/FEM3D.md)"}
        if i_peak:
            ld = self.load(i_peak, gamma_deg, n_points)
            sl = self.solve(a_d, self.dq_currents(a_d, ld["i_d"], ld["i_q"]))
            sd = self.solve(a_d, self.dq_currents(a_d, -abs(i_peak), 0.0))
            if self.full_length:
                for k in ("torque_ripple_pp", "torque_ripple_pct"):
                    ld[k] = None
            out.update(load=trim(ld), inductances=js(self.inductances(i_d=ld["i_d"], i_q=ld["i_q"])),
                       iron_flux_density_load=js(self.iron_flux_densities(sl)),
                       demagnetization=js(self.demagnetization(sl)),
                       demagnetization_full_negative_id=js(self.demagnetization(sd)))
            ok = ok and ld["converged"]
        if end_effects and self.with_ends and not self.slotless_ideal:
            out["end_effects"] = js(self.end_effects(i_q=i_peak * np.cos(np.deg2rad(gamma_deg)) if i_peak else 0.0))
        out["converged"] = bool(ok)
        return out

    def summary(self) -> dict:
        d = self.mesh.summary()
        m2 = self.mesh2
        d.update(n_sectors=int(m2.n_sectors), symmetry="antiperiodic" if m2.sector_sign < 0 else
                 ("periodic" if m2.n_sectors > 1 else "full"),
                 axial_model="full length" if self.mult_z == 1.0 else "half (mirror plane at mid-stack)",
                 ring_pitch_deg=float(np.degrees(m2.ring_pitch)), stacking_factor=float(self.stacking),
                 Br=float(self.Br), stack_length=float(self.L), magnet_length=float(2 * self.z_magnet),
                 rotor_yoke_length=float(2 * self.z_yoke), end_clearance=float(self.end_clearance),
                 end_turn_height=float(self.end_height), skew_deg=float(np.degrees(self.skew)))
        return d
