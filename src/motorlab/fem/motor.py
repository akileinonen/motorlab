"""Finite-element model of a surface-PM machine: the user-facing FEM API.

    from motorlab.fem import MotorFEM
    fem = MotorFEM(machine)                  # machine: motorlab.pmsm.machine.SPMMachine
    sol = fem.solve(alpha=0.0, currents=(ia, ib, ic))
    sol.torque, sol.flux_linkage, fem.iron_flux_densities(sol)
    fem.cogging(); fem.open_circuit(); fem.load(i_peak=10.0); fem.iron_loss(...)

Conventions (shared with the analytic model)
--------------------------------------------
* slot s is centred at 2 pi s / Qs; rotor angle alpha = position of a north
  pole centre; angles are mechanical radians, counter-clockwise positive
* a positive conductor carries current along +z; flux linkage of a coil is
  L (A_go - A_return), i.e. right-handed about +z
* torque is the electromagnetic torque on the rotor, positive along +theta
* phase currents are phase-winding currents; sine drive is
  i_k = -I sin(theta_e,k + gamma) with theta_e,k the electrical angle of the
  rotor d-axis relative to the axis of phase k, so gamma = 0 is pure q-axis
  current (maximum torque per ampere for a surface-PM machine) and gamma > 0
  is field weakening

Post-processing formulas
------------------------
Flux linkage.  The current of phase k enters the load vector as i_k g_k where
g_k is the integral of the shape functions weighted with the turn density
(N_c / a) w_k / S_region.  The flux linkage is the dual quantity

    psi_k = n_sec L g_k . u            (= turns times region-averaged A, summed over coil sides)

which makes  psi . i  exactly the electrical work term of the discrete energy
balance.

Torque (Arkkio).  Averaging the Maxwell-stress torque over all radii of an
air annulus r_i < r < r_o:

    T = L / (mu0 (r_o - r_i)) * int_annulus r B_r B_theta dS

Torque (Coulomb virtual work).  T = - dW/dalpha at constant A, where only the
sliding-band elements deform:  W_e = nu0 / (8 D) [(b.a)^2 + (c.a)^2] and the
derivative is taken analytically through b, c and the area D with the rotor
vertices moving as d(x, y)/dalpha = (-y, x).

Torque (energy balance).  For the lossless system dW = sum_k i_k dpsi_k - T dalpha, so
along any sweep of rotor angles (with whatever currents)

    T = sum_k i_k dpsi_k/dalpha - dW/dalpha,     W = L int (int_0^B H . dB) dS

Energy and flux linkage are integral quantities and converge with the square
of the element size, whereas the two local methods above converge only
linearly and carry mesh noise of the order of a fraction of a percent of rated
torque.  Sweeps (cogging, open_circuit, load) therefore report the
energy-balance torque, differentiated spectrally over rotor steps for which
the band mesh is identical, and give the local methods as a cross-check.
``Solution.torque`` of a single solve is Arkkio's value; ``torque_energy``
gives the energy-balance value at one position from two extra solves.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import pi, gcd

import os

import numpy as np
import scipy.sparse as sp

from .core import (MU0, NU0, BHCurve, LinearMaterial, Elements, Assembler, solve_magnetostatic,
                   SolveInfo)
from .mesh import (MeshParams, MotorMesh, build_spm_mesh, coil_side_weights, tri_geometry,
                   AIR, STATOR_IRON, ROTOR_IRON, MAGNET, COIL,
                   P_TOOTH, P_TIP, P_SYOKE, P_RYOKE, REGION_NAMES)


@dataclass
class Solution:
    alpha: float
    currents: np.ndarray           # (3,) phase-winding currents [A]
    u: np.ndarray                  # dof vector
    torque: float                  # Arkkio [N m]
    torque_vw: float               # Coulomb virtual work on the sliding band [N m]
    flux_linkage: np.ndarray       # (3,) [Wb]
    Bx: np.ndarray                 # per static element, in the element's own frame [T]
    By: np.ndarray
    nu: np.ndarray                 # converged reluctivity per static element
    info: SolveInfo
    magnets_on: bool = True
    energy: float = 0.0            # stored magnetic energy W = L int int H.dB dS [J]

    @property
    def B(self) -> np.ndarray:
        return np.hypot(self.Bx, self.By)

    @property
    def converged(self) -> bool:
        return self.info.converged


class MotorFEM:
    """2-D nonlinear magnetostatic FE model of an SPM machine with a sliding band.

    machine     SPMMachine (geometry, winding, materials)
    mesh        MeshParams (``MeshParams(refine=2)`` for a finer mesh)
    symmetry    "auto" | "full" | "periodic" | "antiperiodic"
    T_magnet    magnet temperature [C] (sets Br)
    stacking    apply the lamination stacking factor to the stator B-H curve
    mu_r_iron   if given, all iron is linear with this relative permeability
    slotless_ideal  validation mode: magnet ring + gap only, ideal iron boundaries
    tol         Newton tolerance on the relative residual
    warm_start  start each solve from the previous solution when the rotor moved
                by at most a few ring pitches (same converged result, fewer
                Newton iterations)
    workers     processes for rotor-position sweeps: None/1 serial, an integer,
                or "auto" (default from the MOTORLAB_FEM_WORKERS environment
                variable).  Scripts using workers need an
                ``if __name__ == "__main__":`` guard.

    The linear solver is MKL Pardiso when the optional ``pypardiso`` package is
    installed, otherwise SciPy SuperLU (set MOTORLAB_FEM_SOLVER=superlu to force
    it); both are direct solvers and give the same solution to round-off.
    """

    def __init__(self, machine, mesh: MeshParams | None = None, symmetry: str = "auto",
                 T_magnet: float = 20.0, stacking: bool = True, mu_r_iron: float | None = None,
                 slotless_ideal: bool = False, tol: float = 1e-8, warm_start: bool = True,
                 workers=None):
        self._ctor_args = dict(machine=machine, mesh=mesh, symmetry=symmetry, T_magnet=T_magnet,
                               stacking=stacking, mu_r_iron=mu_r_iron, slotless_ideal=slotless_ideal,
                               tol=tol, warm_start=warm_start)
        self.workers = os.environ.get("MOTORLAB_FEM_WORKERS") if workers is None else workers
        if isinstance(self.workers, str) and self.workers.isdigit():
            self.workers = int(self.workers)
        self.machine = machine
        self.geom = g = machine.geom
        self.T_magnet = T_magnet
        self.tol = tol
        self.L = g.stack_length
        self.p = g.p
        self.slotless_ideal = slotless_ideal
        self.mesh: MotorMesh = build_spm_mesh(g, machine.winding, mesh, symmetry, slotless_ideal)
        m = self.mesh
        self.n_sec = m.n_sectors
        self.static = Elements.from_coords(m.x[m.tri], m.y[m.tri], m.dof[m.tri], m.sign[m.tri])
        self._static_asm = Assembler(self.static, m.n_dof)
        self.warm_start = warm_start
        self._u_warm, self._alpha_warm = None, 0.0
        self.xc = m.x[m.tri].mean(1)
        self.yc = m.y[m.tri].mean(1)
        # ---- materials
        self.Br = machine.magnet.Br(T_magnet)
        self.nu_mag = NU0 / machine.magnet.mu_r
        if mu_r_iron is not None:
            self.materials = [LinearMaterial(mu_r_iron), LinearMaterial(mu_r_iron)]
        else:
            ks = getattr(machine.steel, "stacking", 1.0) if stacking else 1.0
            self.materials = [BHCurve.from_material(_bh_source(machine.steel), ks),
                              BHCurve.from_material(_bh_source(machine.rotor_steel), 1.0)]
        self.stacking = ks if mu_r_iron is None else 1.0
        self.mat_index = np.where(m.region == STATOR_IRON, 0, np.where(m.region == ROTOR_IRON, 1, -1))
        self.nu_lin = np.where(m.region == MAGNET, self.nu_mag, NU0)
        # ---- magnet load (unit remanence) : f_i = nu/2 (m_x c_i - m_y b_i)
        mag = m.region == MAGNET
        ang = np.arctan2(self.yc, self.xc)
        pol = np.where(m.pole % 2 == 0, 1.0, -1.0)
        if g.magnetization == "radial":
            d = ang
        else:
            d = m.pole * g.pole_pitch_angle
        self.mx = np.where(mag, pol * np.cos(d), 0.0)
        self.my = np.where(mag, pol * np.sin(d), 0.0)
        el = self.static
        fm = 0.5 * self.nu_mag * (self.mx[:, None] * el.c - self.my[:, None] * el.b)
        self.f_mag_unit = el.scatter(fm, m.n_dof)
        # ---- winding load vectors g_k (per ampere of phase current)
        self.W = coil_side_weights(machine.winding)
        ns = g.slots // self.n_sec
        coil = m.region == COIL
        key = np.where(coil, m.slot * 2 + m.half, 0)
        self.area_half = np.bincount(key[coil], weights=el.area[coil], minlength=2 * ns).reshape(ns, 2) \
            if coil.any() else np.zeros((ns, 2))
        self.G = np.zeros((3, m.n_dof))
        if coil.any():
            dens = np.zeros((3, len(el)))
            sl, hf = m.slot[coil], m.half[coil]
            dens[:, coil] = machine.turns_eff * self.W[:, sl, hf] / self.area_half[sl, hf]
            for k in range(3):
                self.G[k] = el.scatter((dens[k] * el.area / 3.0)[:, None].repeat(3, 1), m.n_dof)
        self._turn_density = dens if coil.any() else None
        # ---- electrical angle of each phase axis
        S = machine.winding.harmonic_sum(self.p)
        self.phase_angle = np.angle(S) + pi / 2          # theta_e,k = p alpha + phase_angle[k]

    # ------------------------------------------------------------------
    # geometry of rotor stepping
    # ------------------------------------------------------------------
    @property
    def ring_pitch(self) -> float:
        """Rotor step [rad] for which the sliding-band mesh repeats exactly."""
        return self.mesh.ring_pitch

    @property
    def steps_per_electrical_period(self) -> int:
        return int(round(2 * pi / self.p / self.ring_pitch))

    @property
    def steps_per_cogging_period(self) -> int:
        g = self.geom
        NL = g.slots * g.poles // gcd(g.slots, g.poles)
        return int(round(2 * pi / NL / self.ring_pitch))

    def d_axis_angle(self) -> float:
        """Rotor angle at which the PM flux linkage of phase A is at its positive maximum."""
        return float(-self.phase_angle[0] / self.p)

    def electrical_angle(self, alpha):
        return self.p * np.asarray(alpha, float) + self.phase_angle[0]

    def phase_currents(self, alpha, i_peak: float, gamma_deg: float = 0.0) -> np.ndarray:
        """Sinusoidal phase currents (3,) or (3, n) at rotor angle(s) alpha."""
        a = np.asarray(alpha, float)
        th = self.p * a[..., None] + self.phase_angle + np.deg2rad(gamma_deg)
        return np.moveaxis(-i_peak * np.sin(th), -1, 0)

    def dq_currents(self, alpha, i_d: float, i_q: float) -> np.ndarray:
        a = np.asarray(alpha, float)
        th = self.p * a[..., None] + self.phase_angle
        return np.moveaxis(i_d * np.cos(th) - i_q * np.sin(th), -1, 0)

    def to_dq(self, alpha, abc):
        """Amplitude-invariant Park transform of phase quantities (3, ...) -> (d, q)."""
        th = self.p * np.asarray(alpha, float)[..., None] + self.phase_angle
        abc = np.moveaxis(np.asarray(abc, float), 0, -1)
        return (2 / 3) * np.sum(abc * np.cos(th), -1), -(2 / 3) * np.sum(abc * np.sin(th), -1)

    # ------------------------------------------------------------------
    # solve
    # ------------------------------------------------------------------
    def _elements(self, alpha: float, derivative: bool = False):
        m = self.mesh
        out = m.band_elements(alpha, with_rotation_derivative=derivative)
        nodes, sgn, xe, ye = out[:4]
        band = Elements.from_coords(xe, ye, m.dof[nodes], sgn * m.sign[nodes])
        return band, out

    def solve(self, alpha: float = 0.0, currents=(0.0, 0.0, 0.0), magnets: bool = True,
              nonlinear: bool = True, u0: np.ndarray | None = None,
              frozen_nu: np.ndarray | None = None, extra_load: np.ndarray | None = None,
              max_iter: int = 60) -> Solution:
        """Solve the field for one rotor angle and one set of phase currents.

        frozen_nu  per-element reluctivities from a previous Solution: solves the
                   linear problem with frozen permeabilities (for inductances)
        nonlinear  False: iron uses its initial (unsaturated) permeability
        extra_load additional dof load vector [A] (validation use)
        """
        m = self.mesh
        cur = np.asarray(currents, float)
        band, bout = self._elements(alpha, derivative=True)
        el = Elements.concat([self.static, band])
        nb = len(band)
        f = np.add.reduce(cur[:, None] * self.G, axis=0)
        if magnets:
            f = f + self.Br * self.f_mag_unit
        if extra_load is not None:
            f = f + extra_load
        nu_lin = np.concatenate([self.nu_lin, np.full(nb, NU0)])
        mat_index = np.concatenate([self.mat_index, np.full(nb, -1)])
        if frozen_nu is not None:
            nu_lin = np.concatenate([frozen_nu, np.full(nb, NU0)])
            mats, mat_index = (), None
        elif not nonlinear:
            for k, mat in enumerate(self.materials):
                nu_lin[:len(self.static)][self.mat_index == k] = mat.nu_of_B2(np.zeros(1))[0][0]
            mats, mat_index = (), None
        else:
            mats = self.materials
        ns = len(self.static)
        # fixed sparsity pattern for this rotor angle: static part (cached) + band
        sa = self._static_asm
        ba = Assembler(band, m.n_dof)
        union = sa.pattern + ba.pattern
        union.sort_indices()
        ukeys = np.repeat(np.arange(m.n_dof, dtype=np.int64), np.diff(union.indptr)) * m.n_dof + union.indices
        pos_s = np.searchsorted(ukeys, sa.keys)
        pos_b = np.searchsorted(ukeys, ba.keys)
        S6 = np.concatenate([sa.S6, ba.S6])

        def assemble(v6):
            data = np.zeros(union.nnz)
            data[pos_s] = sa.data(v6[:ns])
            data[pos_b] += ba.data(v6[ns:])
            return sp.csr_matrix((data, union.indices, union.indptr), shape=union.shape)
        warm = u0 is None and magnets and nonlinear and frozen_nu is None and extra_load is None
        if warm and self.warm_start and self._u_warm is not None and \
                abs(alpha - self._alpha_warm) <= 4.5 * self.ring_pitch:
            # previous solution as the starting point when the rotor has moved little
            # (further away the old field does not fit across the band and zero is better)
            u0 = self._u_warm
        u, nu, info = solve_magnetostatic(el, m.n_dof, nu_lin, f, mats, mat_index, u0=u0,
                                          tol=self.tol, max_iter=max_iter, assemble=assemble, S6=S6)
        if magnets and nonlinear and frozen_nu is None and extra_load is None and info.converged:
            self._u_warm, self._alpha_warm = u, float(alpha)
        Bx, By = self.static.flux_density(u)
        # ---- torque
        T_ark = self._arkkio(u, band, bout, Bx, By)
        T_vw = self._virtual_work(u, band, bout)
        psi = self.n_sec * self.L * np.add.reduce(self.G * u, axis=1)
        sol = Solution(alpha=float(alpha), currents=cur, u=u, torque=T_ark, torque_vw=T_vw,
                       flux_linkage=psi, Bx=Bx, By=By, nu=nu[:ns], info=info, magnets_on=magnets)
        if frozen_nu is None and nonlinear:
            sol.energy = self._energy(sol, band)
        return sol

    def _arkkio(self, u, band, bout, Bx, By) -> float:
        m = self.mesh
        sel = m.arkkio
        xc, yc, a = self.xc[sel], self.yc[sel], self.static.area[sel]
        bx, by = Bx[sel], By[sel]
        r = np.hypot(xc, yc)
        s = np.sum((bx * xc + by * yc) * (-bx * yc + by * xc) / r * a)
        bxb, byb = band.flux_density(u)
        xb, yb = bout[2].mean(1), bout[3].mean(1)
        rb = np.hypot(xb, yb)
        s += np.sum((bxb * xb + byb * yb) * (-bxb * yb + byb * xb) / rb * band.area)
        r_i, r_o = m.r_arkkio
        return float(self.geom.sgn * self.n_sec * self.L * NU0 / (r_o - r_i) * s)

    def _virtual_work(self, u, band, bout) -> float:
        dxe, dye = bout[4], bout[5]
        a = band.local(u)
        ba = np.einsum("ti,ti->t", band.b, a)
        ca = np.einsum("ti,ti->t", band.c, a)
        db = np.stack([dye[:, 1] - dye[:, 2], dye[:, 2] - dye[:, 0], dye[:, 0] - dye[:, 1]], 1)
        dc = np.stack([dxe[:, 2] - dxe[:, 1], dxe[:, 0] - dxe[:, 2], dxe[:, 1] - dxe[:, 0]], 1)
        dD = 0.5 * np.sum(band.b * dxe + band.c * dye, axis=1)
        D = band.area
        dW = NU0 / (4 * D) * (ba * np.einsum("ti,ti->t", db, a) + ca * np.einsum("ti,ti->t", dc, a)) \
            - NU0 / (8 * D * D) * (ba * ba + ca * ca) * dD
        return float(-self.n_sec * self.L * dW.sum())

    def _energy(self, sol: Solution, band: Elements) -> float:
        """Stored magnetic energy  W = L int (int_0^B H . dB) dS  [J] of the whole machine.

        Magnets: 1/2 nu |B - Br|^2 (zero at B = Br).  The energy balance of the
        lossless system,  dW = sum_k i_k dpsi_k - T dalpha,  gives the torque.
        """
        m = self.mesh
        el = self.static
        B = sol.B
        w = 0.5 * NU0 * B * B
        mag = m.region == MAGNET
        Brm = self.Br if sol.magnets_on else 0.0
        w[mag] = 0.5 * self.nu_mag * ((sol.Bx[mag] - Brm * self.mx[mag]) ** 2 +
                                      (sol.By[mag] - Brm * self.my[mag]) ** 2)
        for k, mat in enumerate(self.materials):
            idx = self.mat_index == k
            w[idx] = mat.energy_density(B[idx])
        W = np.sum(w * el.area)
        bx, by = band.flux_density(sol.u)
        W += np.sum(0.5 * NU0 * (bx * bx + by * by) * band.area)
        return float(self.n_sec * self.L * W)

    # ------------------------------------------------------------------
    # sweeps
    # ------------------------------------------------------------------
    def sweep(self, alphas, current_fn=None, workers=None, **kw) -> list[Solution]:
        """Solve a sequence of rotor angles; ``current_fn(alpha) -> (ia, ib, ic)``.

        Each solve starts Newton from the previous solution (linearly extrapolated
        once two are available).  With ``workers`` > 1 (default: the model's
        ``workers`` setting) the positions are split into contiguous chunks that
        are solved in parallel processes; see :mod:`motorlab.fem.parallel`.
        """
        alphas = [float(a) for a in np.atleast_1d(alphas)]
        currents = [np.asarray(current_fn(a), float) if current_fn is not None else np.zeros(3)
                    for a in alphas]
        from .parallel import resolve_workers, sweep as psweep
        n = resolve_workers(self.workers if workers is None else workers)
        if n > 1 and len(alphas) >= 2 * n:
            return psweep(self, alphas, currents, n, kw)
        return self._sweep_serial(alphas, currents, **kw)

    def _sweep_serial(self, alphas, currents, **kw) -> list[Solution]:
        out = []
        for a, cur in zip(alphas, currents):
            u0 = None
            if len(out) >= 2 and abs((a - out[-1].alpha) - (out[-1].alpha - out[-2].alpha)) < 1e-12:
                u0 = 2.0 * out[-1].u - out[-2].u            # linear predictor
            elif out:
                u0 = out[-1].u
            out.append(self.solve(a, cur, u0=u0, **kw))
        return out

    def _stride(self, n_available: int, n_wanted: int | None, multiple: int = 1) -> int:
        """Largest ring-step stride giving at least n_wanted points over n_available steps."""
        if n_wanted is None:
            return 1
        best = 1
        for st in range(1, n_available + 1):
            if n_available % st == 0 and (n_available // st) % multiple == 0 and n_available // st >= n_wanted:
                best = st
        return best

    def cogging(self, n_points: int | None = None, **kw) -> dict:
        """Cogging torque over one cogging period (2 pi / lcm(Qs, 2p)), no current.

        ``torque`` is -dW/dalpha (spectral derivative of the stored energy over
        the period).  Rotor steps are whole ring pitches, so every position uses
        the same band mesh.  ``torque_arkkio`` / ``torque_vw`` are the local
        estimates at the same positions.
        """
        n_per = self.steps_per_cogging_period
        st = self._stride(n_per, n_points)
        n = n_per // st
        alpha = np.arange(n) * st * self.ring_pitch
        sols = self.sweep(alpha, **kw)
        W = np.array([s.energy for s in sols])
        period = n_per * self.ring_pitch
        T = -_spectral_derivative(W, period)
        Ta = np.array([s.torque for s in sols])
        Tv = np.array([s.torque_vw for s in sols])
        F = np.fft.rfft(T) / n
        amp = 2 * np.abs(F)
        fine = np.fft.irfft(np.fft.rfft(T), n=16 * n) * 16 if n > 2 else T
        return {"alpha": alpha, "torque": T, "torque_arkkio": Ta, "torque_vw": Tv,
                "energy": W, "period": period,
                "peak": float(np.abs(fine).max()), "peak_to_peak": float(np.ptp(fine)),
                "harmonics": amp[1:min(len(amp), 7)].tolist(),
                "peak_arkkio": float(np.abs(Ta - Ta.mean()).max()),
                "converged": bool(all(s.converged for s in sols))}

    def torque_energy(self, alpha: float, currents=(0.0, 0.0, 0.0), steps: int = 1) -> float:
        """Energy-balance torque at one position: central difference of the co-energy
        W_co = i . psi - W at constant current over +-``steps`` ring pitches."""
        h = steps * self.ring_pitch
        cur = np.asarray(currents, float)
        s1 = self.solve(alpha - h, cur)
        s2 = self.solve(alpha + h, cur, u0=s1.u)
        return float(((cur @ s2.flux_linkage - s2.energy) - (cur @ s1.flux_linkage - s1.energy)) / (2 * h))

    def open_circuit(self, n_points: int = 72, **kw) -> dict:
        """No-load flux linkage and back-EMF over one electrical period.

        One sixth of the period is solved; the rest follows exactly from the
        phase symmetry psi_b(theta) = psi_a(theta - 120 deg) and the half-wave
        symmetry psi(theta + 180 deg) = -psi(theta).

        Returns alpha, psi (3, n) [Wb], dpsi_dalpha (3, n) [V s per mechanical rad]
        (times the mechanical speed = phase back-EMF), harmonic amplitudes of
        psi and of the EMF by electrical order, psi_1 (fundamental PM flux
        linkage), ke_phase_peak = p psi_1 and the cogging torque samples.
        """
        return self._period_sweep(0.0, 0.0, n_points, **kw)

    def load(self, i_peak: float, gamma_deg: float = 0.0, n_points: int = 72, **kw) -> dict:
        """Sinusoidal current drive: torque waveform and flux linkages over one electrical period.

        i_peak is the phase-winding current amplitude; gamma_deg the current
        advance angle from the q-axis (positive = field weakening).
        """
        return self._period_sweep(i_peak, gamma_deg, n_points, **kw)

    def _period_sweep(self, i_peak, gamma_deg, n_points, **kw) -> dict:
        n_e = self.steps_per_electrical_period
        st = self._stride(n_e, n_points, multiple=6)
        n = n_e // st                                   # points per electrical period (multiple of 6)
        n6 = n // 6
        a0 = self.d_axis_angle()
        alpha = a0 + np.arange(n) * st * self.ring_pitch
        sols = self.sweep(alpha[:n6], (lambda a: self.phase_currents(a, i_peak, gamma_deg)) if i_peak else None, **kw)
        psi6 = np.array([s.flux_linkage for s in sols]).T          # (3, n6)
        Ta6 = np.array([s.torque for s in sols])
        Tv6 = np.array([s.torque_vw for s in sols])
        W6 = np.array([s.energy for s in sols])
        cur6 = np.array([s.currents for s in sols]).T               # (3, n6)
        # psi_a over the period from the six 60-degree pieces
        # theta in [0,60): a ; [60,120): -b(theta-60)... derive: psi_b(t) = psi_a(t-120), psi_c(t) = psi_a(t+120)
        # psi_a(t+60)  = -psi_a(t-120) = -psi_b(t)
        # psi_a(t+120) =  psi_c(t)
        # psi_a(t+180) = -psi_a(t)
        # psi_a(t+240) =  psi_b(t)
        # psi_a(t+300) = -psi_c(t)
        a_, b_, c_ = psi6
        psi_a = np.concatenate([a_, -b_, c_, -a_, b_, -c_])
        psi = np.stack([psi_a, np.roll(psi_a, n // 3), np.roll(psi_a, -n // 3)])
        Ta = np.tile(Ta6, 6)
        Tv = np.tile(Tv6, 6)
        # spectral derivative with respect to the electrical angle
        F = np.fft.rfft(psi, axis=1) / n
        order = np.arange(F.shape[1])
        dpsi = np.fft.irfft(F * (1j * order) * n, n=n, axis=1) * self.p      # per mechanical radian
        amp = 2 * np.abs(F[0])
        amp[0] *= 0.5
        # energy-balance torque: T = i . dpsi/dalpha - dW/dalpha  (period: 60 deg electrical)
        dW6 = _spectral_derivative(W6, 2 * pi / (6 * self.p))
        T = np.tile(np.sum(cur6 * dpsi[:, :n6], axis=0) - dW6, 6)
        odd = order[1:min(len(order), 26):2]            # even orders vanish by half-wave symmetry
        psi_d, psi_q = self.to_dq(alpha, psi)
        i_d, i_q = -i_peak * np.sin(np.deg2rad(gamma_deg)), i_peak * np.cos(np.deg2rad(gamma_deg))
        mean = float(T.mean())
        fine = np.fft.irfft(np.fft.rfft(T[:n6]), n=16 * n6) * 16 if n6 > 2 else T
        res = {
            "alpha": alpha, "theta_e": self.p * (alpha - a0),
            "psi": psi, "dpsi_dalpha": dpsi,
            "torque": T, "torque_arkkio": Ta, "torque_vw": Tv, "energy": np.tile(W6, 6),
            "torque_mean": mean, "torque_mean_arkkio": float(Ta.mean()),
            "torque_mean_vw": float(Tv.mean()),
            "torque_ripple_pp": float(np.ptp(fine)),
            "torque_ripple_pct": float(100 * np.ptp(fine) / abs(mean)) if abs(mean) > 1e-9 else None,
            "psi_harmonics": {"order": odd.tolist(), "amplitude": amp[odd].tolist()},
            "emf_harmonics_per_rad_s": {"order": odd.tolist(),
                                        "amplitude": (amp[odd] * odd * self.p).tolist()},
            "psi_1": float(amp[1]),
            "ke_phase_peak": float(amp[1] * self.p),      # V s / rad(mech), fundamental
            "psi_d": float(psi_d.mean()), "psi_q": float(psi_q.mean()),
            "i_d": float(i_d), "i_q": float(i_q),
            "torque_dq": float(1.5 * self.p * (psi_d.mean() * i_q - psi_q.mean() * i_d)),
            "points_solved": int(n6), "points_per_period": int(n),
            "converged": bool(all(s.converged for s in sols)),
            "B_iron_max": float(max(self.iron_flux_densities(s)["B_max_iron"] for s in sols))
            if not self.slotless_ideal else None,
        }
        e = np.asarray(res["emf_harmonics_per_rad_s"]["amplitude"])
        if e[0] > 0:
            res["emf_thd"] = float(np.sqrt(np.sum(e[1:] ** 2)) / e[0])
        return res

    # ------------------------------------------------------------------
    # lumped parameters
    # ------------------------------------------------------------------
    def inductances(self, alpha: float | None = None, i_d: float = 0.0, i_q: float = 0.0,
                    i_test: float = 1.0) -> dict:
        """Phase and dq inductances by the frozen-permeability method.

        The nonlinear field is solved at the operating point (magnets plus
        i_d, i_q), the reluctivity of every element is frozen, and the linear
        problem is then solved with magnets off for unit test currents.  These
        are apparent inductances of the saturated machine at that operating point.
        """
        alpha = self.d_axis_angle() if alpha is None else alpha
        base = self.solve(alpha, self.dq_currents(alpha, i_d, i_q))
        psi = np.zeros((3, 3))
        for k in range(3):
            cur = np.zeros(3)
            cur[k] = i_test
            psi[:, k] = self.solve(alpha, cur, magnets=False, frozen_nu=base.nu).flux_linkage / i_test
        out = {"L_matrix": psi.tolist(),
               "L_self": float(np.mean(np.diag(psi))),
               "M_mutual": float((psi.sum() - np.trace(psi)) / 6)}
        out["L_sync"] = out["L_self"] - out["M_mutual"]
        for name, (d, q) in (("L_d", (i_test, 0.0)), ("L_q", (0.0, i_test))):
            s = self.solve(alpha, self.dq_currents(alpha, d, q), magnets=False, frozen_nu=base.nu)
            fd, fq = self.to_dq(alpha, s.flux_linkage)
            out[name] = float((fd if name == "L_d" else fq) / i_test)
        out["alpha"] = float(alpha)
        return out

    def dq_flux(self, i_d: float, i_q: float, n_avg: int = 1) -> dict:
        """Nonlinear dq flux linkages and torque at a current operating point.

        Averaged over ``n_avg`` rotor positions spread over one sixth of an
        electrical period (n_avg = 1 uses the d-axis-aligned position only).
        """
        n6 = self.steps_per_electrical_period // 6
        st = max(1, n6 // max(n_avg, 1))
        alphas = self.d_axis_angle() + np.arange(0, n6, st)[:max(n_avg, 1)] * self.ring_pitch
        sols = self.sweep(alphas, lambda a: self.dq_currents(a, i_d, i_q))
        dq = np.array([self.to_dq(s.alpha, s.flux_linkage) for s in sols])
        T = np.mean([s.torque for s in sols])
        return {"psi_d": float(dq[:, 0].mean()), "psi_q": float(dq[:, 1].mean()),
                "torque": float(T), "i_d": i_d, "i_q": i_q,
                "torque_dq": float(1.5 * self.p * (dq[:, 0].mean() * i_q - dq[:, 1].mean() * i_d)),
                "converged": bool(all(s.converged for s in sols))}

    # ------------------------------------------------------------------
    # field quantities
    # ------------------------------------------------------------------
    def iron_flux_densities(self, sol: Solution) -> dict:
        """Area-averaged |B| in tooth bodies and peak values in the iron parts [T]."""
        m, el = self.mesh, self.static
        B = sol.B
        out = {}
        body = m.part == P_TOOTH
        if body.any():
            nt = m.tooth[body].max() + 1
            num = np.bincount(m.tooth[body], weights=(B * el.area)[body], minlength=nt)
            den = np.bincount(m.tooth[body], weights=el.area[body], minlength=nt)
            out["B_tooth"] = float((num / den).max())
        for name, code in (("B_tooth_tip_max", P_TIP), ("B_stator_yoke_max", P_SYOKE),
                           ("B_rotor_yoke_max", P_RYOKE)):
            s = m.part == code
            if s.any():
                out[name] = float(B[s].max())
                if code != P_TIP:
                    out[name.replace("_max", "_mean")] = float(np.sum(B[s] * el.area[s]) / el.area[s].sum())
        iron = self.mat_index >= 0
        out["B_max_iron"] = float(B[iron].max()) if iron.any() else 0.0
        return out

    def demagnetization(self, sol: Solution, T_magnet: float | None = None) -> dict:
        """Lowest flux density along the magnetisation direction inside the magnets.

        Compared with the knee of the magnet's normal B-H curve at the given
        temperature: operating below the knee demagnetises irreversibly.
        """
        m = self.mesh
        mag = m.region == MAGNET
        Bm = sol.Bx[mag] * self.mx[mag] + sol.By[mag] * self.my[mag]
        T = self.T_magnet if T_magnet is None else T_magnet
        knee = float(self.machine.magnet.B_knee(T)) if hasattr(self.machine.magnet, "B_knee") else float("nan")
        a = self.static.area[mag]
        below = Bm < knee
        return {"B_min": float(Bm.min()), "B_mean": float(np.sum(Bm * a) / a.sum()),
                "B_knee": knee, "safe": bool(Bm.min() > knee),
                "fraction_below_knee": float(a[below].sum() / a.sum()) if np.isfinite(knee) else 0.0}

    def nodal_A(self, sol: Solution) -> np.ndarray:
        """Vector potential at every mesh node [Wb/m]."""
        m = self.mesh
        return np.where(m.dof >= 0, sol.u[np.maximum(m.dof, 0)], 0.0) * m.sign

    def ring_potential(self, sol: Solution):
        """A_z on the stator-side band ring unfolded over the full circle: (theta, A, radius)."""
        m = self.mesh
        A = self.nodal_A(sol)[m.ring_s[:-1]]
        N = m.N
        parts = [A * (m.sector_sign ** k) for k in range(m.n_sectors)]
        theta = m.th_s0 + np.arange(N * m.n_sectors) * m.ring_pitch
        return theta, np.concatenate(parts), m.r_ring_s

    def gap_flux_density_harmonics(self, sol: Solution, n_max: int = 200) -> dict:
        """Space harmonics of B_r at the stator-side band ring from the nodal potential.

        B_r = (1/r) dA/dtheta, so harmonic k of A gives B_r,k = j k A_k / r.  This uses
        nodal values of A (second-order accurate) rather than element-wise B.
        Returns mechanical orders, complex coefficients c_k with
        B_r(theta) = Re sum_k c_k exp(j k theta).
        """
        theta, A, r = self.ring_potential(sol)
        n = len(A)
        F = np.fft.rfft(A) / n
        k = np.arange(len(F))
        coef = 2 * F * np.exp(-1j * k * theta[0]) * (1j * k) / r
        # the piecewise-linear interpolant attenuates harmonic k by sinc^2(k h / 2); undo it
        coef = coef / np.sinc(k * self.ring_pitch / (2 * pi)) ** 2
        return {"order": k[:n_max], "coef": coef[:n_max], "radius": r}

    def gap_field(self, sol: Solution, side: str = "stator", layer: int = 0):
        """Element-averaged (theta, B_r, B_theta, r) along a uniform gap layer, stator frame."""
        m = self.mesh
        code = (100 if side == "stator" else 0) + layer
        sel = np.flatnonzero(m.gap_layer == code)
        if not len(sel):
            raise ValueError("no such gap layer")
        col = m.gap_col[sel]
        a = self.static.area[sel]
        xc, yc = self.xc[sel], self.yc[sel]
        r = np.hypot(xc, yc)
        br = (sol.Bx[sel] * xc + sol.By[sel] * yc) / r * a
        bt = (-sol.Bx[sel] * yc + sol.By[sel] * xc) / r * a
        den = np.bincount(col, weights=a)
        Br, Bt = np.bincount(col, weights=br) / den, np.bincount(col, weights=bt) / den
        th0 = (m.th_s0 if side == "stator" else m.th_r0 + sol.alpha)
        theta = th0 + (np.arange(m.N) + 0.5) * m.ring_pitch
        rm = float(np.sum(r * a) / a.sum())
        if m.n_sectors > 1:
            Br = np.concatenate([Br * m.sector_sign ** k for k in range(m.n_sectors)])
            Bt = np.concatenate([Bt * m.sector_sign ** k for k in range(m.n_sectors)])
            theta = th0 + (np.arange(m.N * m.n_sectors) + 0.5) * m.ring_pitch
        return theta, Br, Bt, rm

    def _locator(self, rotor: bool):
        """Search structure for point location in one body.

        Centroids are indexed in mapped coordinates (row index of the polar grid,
        angle), in which every element is roughly a unit cell however stretched
        it is in space, so the element containing a point is among the few
        nearest centroids.
        """
        from scipy.spatial import cKDTree
        m = self.mesh
        idx = np.flatnonzero(m.elem_rotor == rotor)
        rows = np.unique(np.round(np.hypot(m.x[m.node_rotor == rotor], m.y[m.node_rotor == rotor]), 10))
        th0 = m.th_r0 if rotor else m.th_s0
        scale = 1.0 / m.ring_pitch

        def mapped(x, y):
            r = np.hypot(x, y)
            th = np.mod(np.arctan2(y, x) - th0, 2 * pi)
            return np.column_stack([np.interp(r, rows, np.arange(len(rows))), th * scale])
        return cKDTree(mapped(self.xc[idx], self.yc[idx])), idx, mapped

    def _locate(self, loc, x, y, k: int = 10) -> np.ndarray:
        """Static element containing each point (x, y) of one body (nearest if none does)."""
        if not len(x):
            return np.zeros(0, int)
        tree, idx, mapped = loc
        el = self.static
        q = mapped(x, y)

        def inside(t, xx, yy):
            dx, dy = xx - self.xc[t], yy - self.yc[t]
            lam = 1.0 / 3.0 + (el.b[t] * dx[:, None] + el.c[t] * dy[:, None]) / (2.0 * el.area[t, None])
            return lam.min(axis=1) >= -1e-9
        best = idx[tree.query(q)[1]]
        miss = np.flatnonzero(~inside(best, x, y))
        if len(miss):
            xm, ym = x[miss], y[miss]
            cand = idx[tree.query(q[miss], k=k)[1]]
            todo = np.ones(len(miss), bool)
            for jj in range(1, k):
                hit = todo & inside(cand[:, jj], xm, ym)
                best[miss[hit]] = cand[hit, jj]
                todo &= ~hit
                if not todo.any():
                    break
            self._locate_misses = int(todo.sum())
        return best

    def field_image(self, sol: Solution, n: int = 320, extent: float | None = None) -> dict:
        """The field resampled on an n x n pixel grid for display (stator frame).

        The grid covers [-extent, +extent] in x and y; row 0 is the top (y = +extent).
        Returns float32 ``bmag`` [T] and ``a`` [Wb/m] and uint8 ``region`` (255 outside
        the mesh).  Every pixel is located in its element (exact point location
        among the elements with the nearest centroids) and takes that element's
        |B| and region and its linear interpolation of A.  The stator pixel map is
        cached per grid; the rotor map is recomputed for each rotor angle.
        """
        m = self.mesh
        cache = self.__dict__.setdefault("_img_cache", {})
        r_out = float(np.hypot(m.x, m.y).max())
        extent = 1.03 * r_out if extent is None else float(extent)
        r_split = 0.5 * (m.r_ring_s + m.r_ring_r)
        if "loc" not in cache:
            cache["loc"] = (self._locator(False), self._locator(True))
        loc_s, loc_r = cache["loc"]
        key = (int(n), round(extent, 12))
        if key not in cache:
            xs = np.linspace(-extent, extent, n)
            X, Y = np.meshgrid(xs, xs[::-1])
            r, th = np.hypot(X, Y).ravel(), np.arctan2(Y, X).ravel()
            inside = r <= r_out
            stator_px = inside & ((r > r_split) == (self.geom.sgn > 0))
            rotor_px = inside & ~stator_px
            sec = m.sector_angle

            def reduce(theta, th0):
                k = np.floor((theta - th0) / sec)
                return theta - k * sec, k
            ths, ks = reduce(th[stator_px], m.th_s0)
            xs_, ys_ = r[stator_px] * np.cos(ths), r[stator_px] * np.sin(ths)
            tri_s = self._locate(loc_s, xs_, ys_)
            cache[key] = dict(stator_px=np.flatnonzero(stator_px), rotor_px=np.flatnonzero(rotor_px),
                              tri_s=tri_s, xs=xs_, ys=ys_, sg_s=float(m.sector_sign) ** (ks % 2),
                              r_rot=r[rotor_px], th_rot=th[rotor_px], reduce=reduce)
        c = cache[key]
        thr, kr = c["reduce"](c["th_rot"] - sol.alpha, m.th_r0)
        xr, yr = c["r_rot"] * np.cos(thr), c["r_rot"] * np.sin(thr)
        tri_r = self._locate(loc_r, xr, yr)
        sg_r = float(m.sector_sign) ** (kr % 2)
        # element-wise linear potential: A(x, y) = A_c - By (x - xc) + Bx (y - yc)
        A_c = self.nodal_A(sol)[m.tri].mean(axis=1)
        Bm = sol.B
        bmag = np.zeros(n * n, np.float32)
        a = np.zeros(n * n, np.float32)
        reg = np.full(n * n, 255, np.uint8)
        for px, t, x, y, sg in ((c["stator_px"], c["tri_s"], c["xs"], c["ys"], c["sg_s"]),
                                (c["rotor_px"], tri_r, xr, yr, sg_r)):
            bmag[px] = Bm[t]
            reg[px] = m.region[t]
            a[px] = sg * (A_c[t] - sol.By[t] * (x - self.xc[t]) + sol.Bx[t] * (y - self.yc[t]))
        return {"n": int(n), "extent": extent, "outer_radius": r_out,
                "bmag": bmag.reshape(n, n), "a": a.reshape(n, n), "region": reg.reshape(n, n),
                "region_names": {str(k): v for k, v in REGION_NAMES.items()},
                "b_max": float(Bm.max()), "a_min": float(a.min()), "a_max": float(a.max()),
                "n_sectors": int(m.n_sectors)}

    def field_map(self, sol: Solution, full_circle: bool = False, decimals: int = 6) -> dict:
        """JSON-serialisable field map for plotting (stator frame, SI units).

        nodes [[x, y]], triangles [[i, j, k]], per-node A (contours of A are flux
        lines), per-triangle Bx, By, |B| and region name.  With ``full_circle``
        the sector is replicated around the machine.
        """
        m = self.mesh
        ca, sa = np.cos(sol.alpha), np.sin(sol.alpha)
        x = np.where(m.node_rotor, m.x * ca - m.y * sa, m.x)
        y = np.where(m.node_rotor, m.x * sa + m.y * ca, m.y)
        A = self.nodal_A(sol)
        Bx = np.where(m.elem_rotor, sol.Bx * ca - sol.By * sa, sol.Bx)
        By = np.where(m.elem_rotor, sol.Bx * sa + sol.By * ca, sol.By)
        tri = m.tri
        band_nodes, band_sgn, bxe, bye = m.band_elements(sol.alpha)
        # band triangles are drawn with their own vertices (they may wrap around the sector)
        nb = len(band_nodes)
        xb, yb = bxe.ravel(), bye.ravel()
        Ab = (A[band_nodes] * band_sgn).ravel()
        band = Elements.from_coords(bxe, bye, m.dof[band_nodes], band_sgn * m.sign[band_nodes])
        bbx, bby = band.flux_density(sol.u)
        X = np.concatenate([x, xb])
        Y = np.concatenate([y, yb])
        AA = np.concatenate([A, Ab])
        TRI = np.concatenate([tri, m.n_nodes + np.arange(3 * nb).reshape(nb, 3)])
        BX, BY = np.concatenate([Bx, bbx]), np.concatenate([By, bby])
        REG = np.concatenate([m.region, np.full(nb, AIR)])
        if full_circle and m.n_sectors > 1:
            n0 = len(X)
            Xs, Ys, As, Ts, Bxs, Bys, Rs = [], [], [], [], [], [], []
            for k in range(m.n_sectors):
                c, s = np.cos(k * m.sector_angle), np.sin(k * m.sector_angle)
                sg = float(m.sector_sign ** k)
                Xs.append(X * c - Y * s)
                Ys.append(X * s + Y * c)
                As.append(sg * AA)
                Ts.append(TRI + k * n0)
                Bxs.append(sg * (BX * c - BY * s))
                Bys.append(sg * (BX * s + BY * c))
                Rs.append(REG)
            X, Y, AA, TRI, BX, BY, REG = map(np.concatenate, (Xs, Ys, As, Ts, Bxs, Bys, Rs))
        rnd = lambda v: np.round(v, decimals).tolist()
        return {
            "units": {"length": "m", "A": "Wb/m", "B": "T"},
            "alpha": sol.alpha, "currents": sol.currents.tolist(),
            "torque": sol.torque, "flux_linkage": sol.flux_linkage.tolist(),
            "nodes": np.round(np.stack([X, Y], 1), 7).tolist(),
            "triangles": TRI.tolist(),
            "A": np.round(AA, 9).tolist(),
            "Bx": rnd(BX), "By": rnd(BY), "Bmag": rnd(np.hypot(BX, BY)),
            "region": REG.tolist(),
            "region_names": {str(k): v for k, v in REGION_NAMES.items()},
            "A_range": [float(AA.min()), float(AA.max())],
            "B_max": float(np.hypot(BX, BY).max()),
            "full_circle": bool(full_circle or m.n_sectors == 1),
            "n_sectors": int(m.n_sectors), "sector_sign": int(m.sector_sign),
        }

    # ------------------------------------------------------------------
    # iron loss
    # ------------------------------------------------------------------
    def iron_loss(self, speed_rpm: float, i_peak: float = 0.0, gamma_deg: float = 0.0,
                  n_points: int = 48, sols: list | None = None) -> dict:
        """Stator iron loss from the time history of B in every iron element.

        The machine is stepped through half an electrical period (the second
        half is the negative of the first in the stator frame), and for every
        stator iron element the radial and tangential flux-density waveforms
        B_r(t), B_theta(t) are post-processed with the steel's loss coefficients
        (the same k_h, alpha, k_e as ``Steel.loss_density``):

            eddy        p_e = k_e / (2 pi^2) * mean( |dB/dt|^2 )            [W/kg]
                        (= k_e sum_n (n f)^2 B_n^2, exact for any waveform,
                        includes rotational flux and all harmonics)
            hysteresis  p_h = k_h f ( Bhat_r^alpha + Bhat_theta^alpha )
                        with Bhat the half peak-to-peak value of each component
                        (major loop of each axis; minor loops are neglected)

        Mass per element = density * stacking * area * L.  The flux density in
        the steel itself is B / stacking when the stacking factor is applied.
        Rotor back-iron loss (solid steel, driven by slot and MMF harmonics) is
        not covered by lamination loss coefficients and is not included.
        """
        m, el = self.mesh, self.static
        steel = self.machine.steel
        f = self.p * speed_rpm / 60.0
        n_e = self.steps_per_electrical_period
        if sols is None:
            st = self._stride(n_e, n_points, multiple=2)
            n = n_e // st
            alpha = self.d_axis_angle() + np.arange(n // 2) * st * self.ring_pitch
            sols = self.sweep(alpha, (lambda a: self.phase_currents(a, i_peak, gamma_deg)) if i_peak else None)
        else:
            n = 2 * len(sols)
        sel = np.flatnonzero(m.region == STATOR_IRON)
        xc, yc = self.xc[sel], self.yc[sel]
        r = np.hypot(xc, yc)
        Bx = np.array([s.Bx[sel] for s in sols])
        By = np.array([s.By[sel] for s in sols])
        Br = (Bx * xc + By * yc) / r / self.stacking
        Bt = (-Bx * yc + By * xc) / r / self.stacking
        Br = np.concatenate([Br, -Br])                    # full period (n, n_el)
        Bt = np.concatenate([Bt, -Bt])
        w = 2 * pi * f
        k = np.fft.rfftfreq(n, d=1.0 / n)

        def ddt2(B):
            F = np.fft.rfft(B, axis=0) / n
            amp2 = (2 * np.abs(F)) ** 2
            return np.sum(0.5 * amp2 * (k[:, None] * w) ** 2, axis=0)      # mean (dB/dt)^2
        p_e = steel.k_e / (2 * pi ** 2) * (ddt2(Br) + ddt2(Bt))
        hat_r, hat_t = 0.5 * np.ptp(Br, axis=0), 0.5 * np.ptp(Bt, axis=0)
        p_h = steel.k_h * f * (hat_r ** steel.alpha + hat_t ** steel.alpha)
        mass = steel.density * self.stacking * el.area[sel] * self.L * self.n_sec
        part = m.part[sel]
        out = {"frequency_hz": f, "speed_rpm": speed_rpm, "points_per_period": int(n)}
        tot_h = tot_e = 0.0
        for name, codes in (("teeth", (P_TOOTH, P_TIP)), ("stator_yoke", (P_SYOKE,))):
            s = np.isin(part, codes)
            ph, pe = float(np.sum(p_h[s] * mass[s])), float(np.sum(p_e[s] * mass[s]))
            out[name] = {"hysteresis_W": ph, "eddy_W": pe, "total_W": ph + pe,
                         "mass_kg": float(mass[s].sum()),
                         "B_peak_max": float(np.maximum(hat_r[s], hat_t[s]).max()) if s.any() else 0.0}
            tot_h += ph
            tot_e += pe
        out.update(hysteresis_W=tot_h, eddy_W=tot_e, total_W=tot_h + tot_e,
                   torque_mean=float(np.mean([s.torque for s in sols])),
                   converged=bool(all(s.converged for s in sols)))
        return out

    def report(self, i_peak: float = 0.0, gamma_deg: float = 0.0, speed_rpm: float | None = None,
               n_points: int = 72, waveforms: bool = False) -> dict:
        """One-call, JSON-serialisable FEM evaluation of the machine for agents and scripts.

        Runs the open-circuit sweep and the cogging sweep, and with ``i_peak`` > 0
        also the load sweep, inductances at the operating point and the
        demagnetisation check; with ``speed_rpm`` the iron loss.
        """
        def js(v):
            if isinstance(v, dict):
                return {k: js(x) for k, x in v.items()}
            if isinstance(v, np.ndarray):
                return v.tolist()
            if isinstance(v, (np.floating, np.integer, np.bool_)):
                return v.item()
            return v
        wave_keys = ("alpha", "theta_e", "psi", "dpsi_dalpha", "torque", "torque_arkkio",
                     "torque_vw", "energy")

        def trim(d):
            return js(d if waveforms else {k: v for k, v in d.items() if k not in wave_keys})
        oc = self.open_circuit(n_points)
        cg = self.cogging(max(12, n_points // 6))
        a_d = self.d_axis_angle()
        s0 = self.solve(a_d)
        out = {"mesh": js(self.summary()),
               "open_circuit": trim(oc),
               "cogging": trim(cg),
               "iron_flux_density_no_load": js(self.iron_flux_densities(s0)),
               "kt_no_load_Nm_per_A_peak": 1.5 * self.p * oc["psi_1"]}
        if i_peak:
            ld = self.load(i_peak, gamma_deg, n_points)
            i_d, i_q = ld["i_d"], ld["i_q"]
            sl = self.solve(a_d, self.dq_currents(a_d, i_d, i_q))
            # worst case for the magnets: the same current amplitude on the negative d-axis
            sd = self.solve(a_d, self.dq_currents(a_d, -abs(i_peak), 0.0))
            out.update(load=trim(ld), inductances=js(self.inductances(i_d=i_d, i_q=i_q)),
                       iron_flux_density_load=js(self.iron_flux_densities(sl)),
                       demagnetization=js(self.demagnetization(sl)),
                       demagnetization_full_negative_id=js(self.demagnetization(sd)))
        if speed_rpm:
            out["iron_loss"] = js(self.iron_loss(speed_rpm, i_peak, gamma_deg, n_points=min(n_points, 48)))
        out["converged"] = bool(oc["converged"] and cg["converged"] and
                                out.get("load", {}).get("converged", True))
        return out

    def summary(self) -> dict:
        d = self.mesh.summary()
        d.update(stacking_factor=float(self.stacking), Br=float(self.Br),
                 slot_area_mesh=float(self.area_half.sum(axis=1).mean()) if self.area_half.size else None)
        return d


def _spectral_derivative(y: np.ndarray, period: float) -> np.ndarray:
    """d/dx of a periodic sequence sampled uniformly over one period (Fourier interpolant).

    The Nyquist term of an even-length sequence is dropped (its derivative is
    not determined by the samples).
    """
    n = len(y)
    F = np.fft.rfft(y)
    k = np.arange(len(F))
    if n % 2 == 0:
        F[-1] = 0.0
    return np.fft.irfft(F * (2j * pi * k / period), n=n)


def _bh_source(steel):
    """Accept core Steel (has nu_of_B2), materials-library steels (``.bh`` curve object) or a BHCurve."""
    bh = getattr(steel, "bh", None)
    if bh is not None and hasattr(bh, "nu_of_B2"):
        return bh
    return steel
