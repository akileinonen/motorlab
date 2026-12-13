"""Hybrid time-domain simulation of machine + inverter + controller + load.

Electrical model (phase variables)
----------------------------------
State: the three winding currents ``j``.  With ``lambda = L(theta) j + psi(theta)``

    d(lambda)/dt = w - R j,        w = winding voltages

The inverter fixes the terminal potentials ``u`` of the conducting legs;
legs that do not conduct are open.  Star (isolated neutral): ``w = u - v_n 1``
with unknown neutral potential, constraint ``sum j = 0`` and ``j_k = 0`` for
open legs.  Delta: ``w = D' u`` and ``(D j)_k = 0`` for open terminals.  In
both cases the admissible currents form a subspace ``j = N z`` (``N``
orthonormal) and every unknown potential is orthogonal to it, so

    N' L N  dz/dt = N' ( G u - R j - omega_e (L' j + psi') )

(``G = I`` for star, ``D'`` for delta; primes on L, psi are d/dtheta).  No
unknown voltage has to be solved for and no large "off" resistance is
introduced; changes of the conduction pattern only change ``N``.

Conduction states are tracked per leg (path P: i > 0, path N: i < 0, open)
and switched by located events: a current reaching zero opens the path, and
an open terminal whose floating potential leaves the band between the two
path voltages starts conducting.  The floating potential follows from
``w = R j + L dj/dt + omega_e (L' j + psi')`` of the windings.

Mechanics:  J domega/dt = T_em + T_cog - T_friction - T_load,  dtheta_m/dt = omega.

The controller is a sampled system: every ``Ts`` it receives the measurements
and returns the leg commands for one period (exact switching instants for a
switched inverter, or duties for the averaged model).  The integrator is
restarted at every switching instant and every located event, so it only
ever sees smooth right-hand sides.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import pi, sqrt

import numpy as np
from scipy.linalg import null_space

from .integrate import integrate_segment, _RadauState
from .inverter import Inverter, H, L, Z, A
from .machine import DriveMachine, D_LINE

# cumulative integrals carried as extra ODE states, so that averages over a window are
# exact differences rather than quadratures of the sampled waveforms
N_ACC = 14
(E_SRC, E_DC, E_TERM, E_CU, E_EM, E_LOAD, E_FRIC, E_SW, E_BRAKE,
 Q_TORQUE, Q_I2, Q_ID, Q_IQ, Q_VDC) = range(N_ACC)
IX_W, IX_TH, IX_V, IX_ACC = 3, 4, 5, 6
ACC_NAMES = ("source", "dc_link", "terminal", "copper", "electromagnetic", "load",
             "friction", "switching", "brake")


@dataclass
class Load:
    """Mechanical load: T = torque + viscous*w + fan*w|w| (+ func(t, w, theta_m))."""
    torque: float = 0.0
    viscous: float = 0.0
    fan: float = 0.0
    J: float = 0.0
    func: object = None

    def __call__(self, t, w, th):
        T = self.torque + self.viscous * w + self.fan * w * abs(w)
        if self.func is not None:
            T += self.func(t, w, th)
        return T


@dataclass
class Measurement:
    t: float
    i: np.ndarray           # line currents [A]
    theta: float            # electrical angle of the equivalent star machine [rad]
    omega_m: float          # mechanical speed [rad/s]
    v_dc: float
    u: np.ndarray           # terminal potentials w.r.t. the negative rail [V]


class _Mode:
    __slots__ = ("cmds", "cond", "a", "b", "r", "closed", "kappa", "up", "un", "N", "Pm",
                 "open_idx", "pn_idx", "avg")


class DriveSimulation:
    def __init__(self, machine: DriveMachine, controller, inverter: Inverter | None = None,
                 load: Load | None = None, *, omega0: float = 0.0, theta0: float = 0.0,
                 fixed_speed: bool = False, method: str = "dopri5", rtol: float = 1e-6,
                 i_scale: float | None = None, record: bool = True):
        """
        omega0 : initial mechanical speed [rad/s];  theta0 : initial electrical angle [rad]
        fixed_speed : hold the speed at omega0 (dynamometer / infinite inertia)
        method : "dopri5" (explicit, default) or "radau5" (implicit, stiff-safe)
        """
        self.m = machine
        self.ctrl = controller
        self.inv = inverter or Inverter()
        self.load = load or Load()
        self.fixed_speed = fixed_speed
        self.method = method
        self.rtol = rtol
        self.record = record
        self.inv.f_sw = getattr(controller, "f_sw", 1.0 / controller.Ts)
        self.J = machine.J + self.load.J
        self._delta = machine.is_delta
        self._G = D_LINE.T.copy()
        bus = self.inv.bus
        st = machine.star
        self._angle_offset = st["angle_offset"]
        if i_scale is None:
            i_scale = max(1e-3, 0.02 * bus.v_source / st["R"])
        self.i_scale = i_scale
        Ts = controller.Ts
        atol = np.empty(IX_ACC + N_ACC)
        atol[0:3] = rtol * i_scale
        atol[IX_W] = rtol * 1.0
        atol[IX_TH] = rtol * 1e-2
        atol[IX_V] = rtol * 1e-2 * bus.v_source
        atol[IX_ACC:] = rtol * bus.v_source * i_scale * Ts
        kt = max(machine.kt, 1e-9)
        atol[IX_ACC + Q_TORQUE] = rtol * kt * i_scale * Ts
        atol[IX_ACC + Q_I2] = rtol * i_scale ** 2 * Ts
        atol[IX_ACC + Q_ID] = atol[IX_ACC + Q_IQ] = rtol * i_scale * Ts
        atol[IX_ACC + Q_VDC] = rtol * bus.v_source * Ts
        self.atol = atol
        self._i_tol = 1e-9 * i_scale
        self._v_tol = 1e-9 * max(bus.v_source, 1.0)
        self._Ncache: dict = {}
        self._radau = _RadauState()
        X = np.zeros(IX_ACC + N_ACC)
        X[IX_W] = omega0
        X[IX_TH] = theta0 / machine.p
        X[IX_V] = bus.v_source
        self.X = X
        self.t = 0.0
        self._k = 0
        self._queue: deque = deque()
        self._h = None
        self.mode = self._resolve([(Z, 0.0)] * 3)
        self.stats = {"steps": 0, "rejected": 0, "rhs": 0, "state_events": 0, "time_events": 0}
        self._rec_t, self._rec_X, self._rec_T, self._rec_u = [], [], [], []
        self._push_record()

    # ------------------------------------------------------------------
    # conduction subspace
    # ------------------------------------------------------------------
    def _basis(self, open_mask: tuple):
        if open_mask not in self._Ncache:
            rows = []
            if self._delta:
                rows += [D_LINE[k] for k in range(3) if open_mask[k]]
            else:
                rows.append(np.ones(3))
                rows += [np.eye(3)[k] for k in range(3) if open_mask[k]]
            N = null_space(np.array(rows)) if rows else np.eye(3)
            N[np.abs(N) < 1e-12] = 0.0          # exact zeros for the open legs
            if N.shape[1] and not self.m.salient:
                Pm = N @ np.linalg.solve(N.T @ self.m.L_abc(0.0) @ N, N.T)
            else:
                Pm = np.zeros((3, 3))
            self._Ncache[open_mask] = (N, Pm, N @ N.T)
        return self._Ncache[open_mask]

    def _build_mode(self, cmds, cond) -> _Mode:
        md = _Mode()
        md.cmds = list(cmds)
        md.cond = list(cond)
        md.a, md.b, md.r = np.zeros(3), np.zeros(3), np.zeros(3)
        md.closed, md.kappa = np.zeros(3), np.zeros(3)
        md.up, md.un = np.zeros((3, 2)), np.zeros((3, 2))
        md.avg = np.array([1.0 if (c[0] == A and 0.0 < c[1] < 1.0) else 0.0 for c in cmds])
        for k, (kind, d) in enumerate(cmds):
            P, Nn, kP, kN = self.inv.leg_paths(kind, d)
            md.up[k] = P[:2]
            md.un[k] = Nn[:2]
            c = cond[k]
            if c in (1, 2):
                md.a[k], md.b[k], md.r[k] = P
                md.kappa[k] = kP
                md.closed[k] = 1.0
            elif c == -1:
                md.a[k], md.b[k], md.r[k] = Nn
                md.kappa[k] = kN
                md.closed[k] = 1.0
        md.open_idx = [k for k in range(3) if cond[k] == 0]
        md.pn_idx = [k for k in range(3) if cond[k] in (1, -1)]
        md.N, md.Pm, _ = self._basis(tuple(c == 0 for c in cond))
        return md

    def _linear(self, cmd) -> bool:
        P, Nn, kP, kN = self.inv.leg_paths(*cmd)
        return P == Nn and kP == kN

    # ------------------------------------------------------------------
    # electrical equations
    # ------------------------------------------------------------------
    def _elec(self, j, th, we, vdc, md):
        m = self.m
        il = D_LINE @ j if self._delta else j
        u = md.closed * (md.a * vdc + md.b - md.r * il)
        dps = m.dpsi_abc(th)
        e = we * dps
        v = (self._G @ u if self._delta else u) - m.R * j - e
        if m.salient:
            dLj = m.dL_abc(th) @ j
            v = v - we * dLj
            e = e + we * dLj
            N = md.N
            if N.shape[1]:
                dj = N @ np.linalg.solve(N.T @ m.L_abc(th) @ N, N.T @ v)
            else:
                dj = np.zeros(3)
            Tw = m.p * float(j @ dps + 0.5 * (j @ dLj))
        else:
            dj = md.Pm @ v
            Tw = m.p * float(j @ dps)
        return il, u, e, dj, Tw

    def _potentials(self, X, md):
        """Terminal potentials of all three legs (floating ones included)."""
        m = self.m
        j, th, we, vdc = X[0:3], m.p * X[IX_TH], m.p * X[IX_W], X[IX_V]
        il, u, e, dj, _ = self._elec(j, th, we, vdc, md)
        if not md.open_idx:
            return u, None, None
        w = m.R * j + m.L_abc(th) @ dj + e
        q = np.array([0.0, -w[0], -w[0] - w[1]]) if self._delta else w
        up0 = md.up[:, 0] * vdc + md.up[:, 1]
        un0 = md.un[:, 0] * vdc + md.un[:, 1]
        if md.closed.any():
            c = md.closed > 0
            ref = float(np.mean(u[c] - q[c]))
            phi = np.where(c, u, ref + q)
            return phi, up0, un0
        lo, hi = float(np.max(up0 - q)), float(np.min(un0 - q))
        # no leg conducts: only potential differences are defined; (lo, hi) is the
        # admissible interval of the reference and conduction starts when lo > hi
        return 0.5 * (lo + hi) + q, up0, un0, lo, hi

    def _rhs(self, md):
        m, inv, bus, load = self.m, self.inv, self.inv.bus, self.load
        p, R, J = m.p, m.R, self.J
        fixed = self.fixed_speed
        stiff_bus = bus.stiff
        has_avg = md.avg.any() and inv.device.e_total > 0
        offs, c23 = self._angle_offset, 2.0 / 3.0
        PH = np.array([0.0, 2 * pi / 3, 4 * pi / 3])

        def f(t, X):
            self.stats["rhs"] += 1
            dX = np.empty_like(X)
            j = X[0:3]
            w, thm, vdc = X[IX_W], X[IX_TH], X[IX_V]
            il, u, e, dj, Tw = self._elec(j, p * thm, p * w, vdc, md)
            dX[0:3] = dj
            Tl = load(t, w, thm)
            Tf = m.friction(w)
            Tc = m.cogging(thm)
            dX[IX_W] = 0.0 if fixed else (Tw + Tc - Tf - Tl) / J
            dX[IX_TH] = w
            i_inv = float(md.kappa @ il)
            if stiff_bus:
                dX[IX_V] = 0.0
                i_src = i_inv
                p_brake = 0.0
            else:
                i_src = bus.source_current(vdc)
                i_br = bus.brake_current(vdc)
                dX[IX_V] = (i_src - i_inv - i_br) / bus.capacitance
                p_brake = vdc * i_br
            acc = dX[IX_ACC:]
            acc[E_SRC] = bus.v_source * i_src
            acc[E_DC] = vdc * i_inv
            acc[E_TERM] = float(u @ il)
            acc[E_CU] = R * float(j @ j)
            acc[E_EM] = Tw * w
            acc[E_LOAD] = Tl * w
            acc[E_FRIC] = Tf * w
            acc[E_SW] = (sum(inv.averaged_switching_power(il[k], vdc) for k in range(3) if md.avg[k])
                         if has_avg else 0.0)
            acc[E_BRAKE] = p_brake
            acc[Q_TORQUE] = Tw + Tc
            acc[Q_I2] = float(il @ il)
            thc = p * thm + offs
            acc[Q_ID] = c23 * float(il @ np.cos(thc - PH))
            acc[Q_IQ] = -c23 * float(il @ np.sin(thc - PH))
            acc[Q_VDC] = vdc
            return dX
        return f

    def _events(self, md):
        """Event function for the conduction state of the present mode (or None)."""
        if not md.pn_idx and not md.open_idx:
            return None, []
        m = self.m
        tags = []
        for k in md.pn_idx:
            tags.append(("zero", k))
        if md.open_idx:
            if md.closed.any():
                for k in md.open_idx:
                    tags.append(("on", k, 1))
                    tags.append(("on", k, -1))
            else:
                tags.append(("pair",))
        sgn = np.array([float(md.cond[k]) for k in md.pn_idx])
        pn = md.pn_idx
        oi = md.open_idx
        n = len(tags)

        def g(t, X):
            out = np.empty(n)
            if pn:
                il = D_LINE @ X[0:3] if self._delta else X[0:3]
                out[:len(pn)] = sgn * il[pn]
            if oi:
                pot = self._potentials(X, md)
                if len(pot) == 3:
                    phi, up0, un0 = pot
                    i = len(pn)
                    for k in oi:
                        out[i] = phi[k] - up0[k]
                        out[i + 1] = un0[k] - phi[k]
                        i += 2
                else:
                    out[-1] = pot[4] - pot[3]
            return out
        return g, tags

    # ------------------------------------------------------------------
    # conduction-state resolution
    # ------------------------------------------------------------------
    def _resolve(self, cmds, force_zero=(), force_on=None) -> _Mode:
        X = self.X
        j = X[0:3]
        il = D_LINE @ j if self._delta else j
        cond = [0, 0, 0]
        for k in range(3):
            if self._linear(cmds[k]):
                cond[k] = 2
            elif k in force_zero or abs(il[k]) <= self._i_tol:
                cond[k] = 0
            else:
                cond[k] = 1 if il[k] > 0 else -1
        # currents of the legs taken as open are set to exactly zero
        _, _, NNt = self._basis(tuple(c == 0 for c in cond))
        X[0:3] = NNt @ j
        if force_on:
            for k, s in force_on.items():
                if cond[k] == 0:
                    cond[k] = s
        for _ in range(6):
            md = self._build_mode(cmds, cond)
            if not md.open_idx:
                break
            pot = self._potentials(X, md)
            if len(pot) == 3:
                phi, up0, un0 = pot
                best, bk, bs = self._v_tol, None, 0
                for k in md.open_idx:
                    if up0[k] - phi[k] > best:
                        best, bk, bs = up0[k] - phi[k], k, 1
                    if phi[k] - un0[k] > best:
                        best, bk, bs = phi[k] - un0[k], k, -1
                if bk is None:
                    break
                cond[bk] = bs
            else:
                _, up0, un0, lo, hi = pot
                if lo <= hi + self._v_tol:
                    break
                q = pot[0] - 0.5 * (lo + hi)
                cond[int(np.argmax(up0 - q))] = 1
                cond[int(np.argmin(un0 - q))] = -1
        return md

    def _pair_force(self, md):
        pot = self._potentials(self.X, md)
        _, up0, un0, lo, hi = pot
        q = pot[0] - 0.5 * (lo + hi)
        return {int(np.argmax(up0 - q)): 1, int(np.argmin(un0 - q)): -1}

    # ------------------------------------------------------------------
    # stepping
    # ------------------------------------------------------------------
    def _push_record(self):
        if not self.record:
            return
        X, md = self.X, self.mode
        m = self.m
        self._rec_t.append(self.t)
        self._rec_X.append(X.copy())
        j = X[0:3]
        self._rec_T.append(m.torque(j, m.p * X[IX_TH]))
        self._rec_u.append(np.array(self._potentials(X, md)[0]))

    def _advance(self, t1):
        """Integrate with the present commands up to t1, handling state events."""
        n_same, last_ev = 0, None
        while self.t < t1:
            md = self.mode
            ev, tags = self._events(md)
            seg = integrate_segment(self._rhs(md), self.t, self.X, t1, method=self.method,
                                    rtol=self.rtol, atol=self.atol, h0=self._h, events=ev,
                                    radau_state=self._radau)
            self.stats["steps"] += seg.nsteps
            self.stats["rejected"] += seg.nrej
            for tt, yy in zip(seg.t, seg.y):
                self.t, self.X = tt, yy
                self._push_record()
            if seg.h_next is not None:
                self._h = seg.h_next
            if seg.event is None:
                self.t = t1
                break
            self.stats["state_events"] += 1
            tag = tags[seg.event]
            if tag[0] == "zero":
                self.mode = self._resolve(md.cmds, force_zero=(tag[1],))
            elif tag[0] == "on":
                self.mode = self._resolve(md.cmds, force_on={tag[1]: tag[2]})
            else:
                self.mode = self._resolve(md.cmds, force_on=self._pair_force(md))
            self._h = None
            n_same = n_same + 1 if last_ev == self.t else 0
            last_ev = self.t
            if n_same > 60:
                raise RuntimeError(f"conduction-state chattering at t={self.t}")
            self._push_record()

    def _set_commands(self, changes: dict):
        cmds = list(self.mode.cmds)
        X = self.X
        il = self.m.line_currents(X[0:3])
        for k, c in changes.items():
            e = self.inv.commutation_energy(cmds[k][0], c[0], float(il[k]), X[IX_V])
            if abs(il[k]) <= self._i_tol:
                e = 0.0
            X[IX_ACC + E_SW] += e
            cmds[k] = c
        self.mode = self._resolve(cmds)
        self.stats["time_events"] += 1
        self._h = None if self.method == "dopri5" else self._h
        self._push_record()

    def _expand(self, sched, t0):
        """Schedule [(dt, [cmd]*3), ...] -> sorted [(t, {leg: cmd})] with dead time."""
        td = self.inv.dead_time
        cur = [c for c in self.mode.cmds]
        ev = []
        for dt, cmds in sched:
            for k in range(3):
                c = (cmds[k][0], float(cmds[k][1]))
                if c == cur[k]:
                    continue
                if td > 0 and {c[0], cur[k][0]} == {H, L}:
                    ev.append((t0 + dt, k, (Z, 0.0)))
                    ev.append((t0 + dt + td, k, c))
                else:
                    ev.append((t0 + dt, k, c))
                cur[k] = c
        ev.sort(key=lambda e: e[0])
        out = []
        for t, k, c in ev:
            if out and abs(out[-1][0] - t) <= 1e-15:
                out[-1][1][k] = c
            else:
                out.append((t, {k: c}))
        return out

    def measure(self) -> Measurement:
        X, m = self.X, self.m
        return Measurement(t=self.t, i=m.line_currents(X[0:3]).copy(),
                           theta=m.p * X[IX_TH] + self._angle_offset, omega_m=X[IX_W],
                           v_dc=X[IX_V], u=np.array(self._potentials(X, self.mode)[0]))

    def run(self, t_end: float) -> "SimResult":
        Ts = self.ctrl.Ts
        delay = int(getattr(self.ctrl, "delay_samples", 0))
        carry = getattr(self, "_carry", [])
        while self.t < t_end - 1e-12 * Ts:
            t0 = self._k * Ts
            self.t = t0
            sched = self.ctrl.step(self.measure())
            self._queue.append(sched)
            active = self._queue.popleft() if len(self._queue) > delay else None
            t1 = (self._k + 1) * Ts
            events = carry + (self._expand(active, t0) if active is not None else [])
            events.sort(key=lambda e: e[0])
            carry = [e for e in events if e[0] >= t1 - 1e-15]
            events = [e for e in events if e[0] < t1 - 1e-15]
            for t_ev, changes in events:
                if t_ev > self.t:
                    self._advance(t_ev)
                self._set_commands(changes)
            self._advance(t1)
            self._k += 1
        self._carry = carry
        return self.result()

    def result(self) -> "SimResult":
        return SimResult(self)


class SimResult:
    """Recorded waveforms and derived metrics of a simulation run.

    Arrays (one row per accepted integrator step, both sides of every
    switching instant): ``t``, ``j`` (winding currents), ``i`` (line
    currents), ``u`` (terminal potentials), ``omega_m``, ``theta_e``,
    ``v_dc``, ``torque`` (electromagnetic incl. cogging), ``energy`` (the
    cumulative integrals: energies per ACC_NAMES, then the integrals of torque,
    sum of squared line currents, i_d, i_q and v_dc).

    Means in :meth:`summary` are exact differences of these integrals (they are
    integrated with the same error control as the states); peak and ripple
    values are taken from the recorded samples.
    """

    def __init__(self, sim: DriveSimulation):
        m = sim.m
        self.machine = m
        X = np.array(sim._rec_X)
        self.t = np.array(sim._rec_t)
        self.j = X[:, 0:3]
        self.i = self.j @ D_LINE.T if m.is_delta else self.j
        self.omega_m = X[:, IX_W]
        self.theta_m = X[:, IX_TH]
        self.theta_e = m.p * X[:, IX_TH]
        self.v_dc = X[:, IX_V]
        self.energy = X[:, IX_ACC:]
        self.torque = np.array(sim._rec_T)
        self.u = np.array(sim._rec_u)
        self.stats = dict(sim.stats)
        self.J = sim.J
        self.controller_log = getattr(sim.ctrl, "log_arrays", lambda: {})()

    # ------------------------------------------------------------------
    def window(self, t_from: float = 0.0, t_to: float | None = None):
        t_to = self.t[-1] if t_to is None else t_to
        i0 = int(np.searchsorted(self.t, t_from, side="left"))
        i1 = int(np.searchsorted(self.t, t_to, side="right"))
        return slice(i0, max(i1, i0 + 2))

    @staticmethod
    def _mean(t, y):
        T = t[-1] - t[0]
        return np.trapezoid(y, t, axis=0) / T if T > 0 else y[0]

    def dq_currents(self):
        """Line currents in the rotor frame of the equivalent star machine (i_d, i_q)."""
        th = self.theta_e + self.machine.star["angle_offset"]
        ia, ib, ic = self.i.T
        c = 2 / 3
        i_d = c * (ia * np.cos(th) + ib * np.cos(th - 2 * pi / 3) + ic * np.cos(th + 2 * pi / 3))
        i_q = -c * (ia * np.sin(th) + ib * np.sin(th - 2 * pi / 3) + ic * np.sin(th + 2 * pi / 3))
        return i_d, i_q

    def magnetic_energy(self):
        m = self.machine
        return np.array([0.5 * j @ m.L_abc(th) @ j for j, th in zip(self.j, self.theta_e)])

    def summary(self, t_from: float = 0.0, t_to: float | None = None) -> dict:
        """Averages over [t_from, t_to] (choose a whole number of periods in steady state)."""
        s = self.window(t_from, t_to)
        t = self.t[s]
        T = t[-1] - t[0]
        dE = (self.energy[s][-1] - self.energy[s][0]) / T
        P = dict(zip(ACC_NAMES, dE[:len(ACC_NAMES)].tolist()))
        tq = self.torque[s]
        Tm = float(dE[Q_TORQUE])
        w = float((self.theta_m[s][-1] - self.theta_m[s][0]) / T)
        v_dc = float(dE[Q_VDC])
        p_cond = P["dc_link"] - P["terminal"]
        p_in = P["source"] + P["switching"]
        p_out = P["load"]
        R = self.machine.R
        out = {
            "t_from": float(t[0]), "t_to": float(t[-1]),
            "speed_rpm": w * 30 / pi,
            "speed_ripple_rpm_pp": float(np.ptp(self.omega_m[s]) * 30 / pi),
            "torque_mean_Nm": Tm,
            "torque_ripple_pp_Nm": float(np.ptp(tq)),
            "torque_ripple_pct": float(100 * np.ptp(tq) / abs(Tm)) if abs(Tm) > 1e-12 else None,
            "i_line_rms_A": float(sqrt(max(dE[Q_I2], 0.0) / 3)),
            "i_line_peak_A": float(np.abs(self.i[s]).max()),
            "i_winding_rms_A": float(sqrt(max(P["copper"], 0.0) / (3 * R))),
            "i_d_mean_A": float(dE[Q_ID]),
            "i_q_mean_A": float(dE[Q_IQ]),
            "v_dc_mean_V": v_dc,
            "v_dc_max_V": float(self.v_dc[s].max()),
            "i_dc_mean_A": P["dc_link"] / v_dc,
            "P_source_W": P["source"], "P_dc_link_W": P["dc_link"],
            "P_terminal_W": P["terminal"], "P_copper_W": P["copper"],
            "P_inverter_conduction_W": p_cond, "P_inverter_switching_W": P["switching"],
            "P_electromagnetic_W": P["electromagnetic"], "P_friction_W": P["friction"],
            "P_load_W": P["load"], "P_brake_W": P["brake"],
            "efficiency_inverter": (P["terminal"] / p_in) if p_in > 1e-12 else None,
            "efficiency_motor": (p_out / P["terminal"]) if P["terminal"] > 1e-12 else None,
            "efficiency_system": (p_out / p_in) if p_in > 1e-12 else None,
        }
        return out

    def to_dict(self, max_points: int = 2000, t_from: float = 0.0) -> dict:
        """JSON-friendly waveforms, decimated to at most ``max_points``."""
        s = self.window(t_from)
        idx = np.arange(s.start, s.stop)
        if idx.size > max_points:
            idx = idx[np.linspace(0, idx.size - 1, max_points).astype(int)]
        i_d, i_q = self.dq_currents()
        return {
            "t": self.t[idx].tolist(),
            "i_a": self.i[idx, 0].tolist(), "i_b": self.i[idx, 1].tolist(), "i_c": self.i[idx, 2].tolist(),
            "u_a": self.u[idx, 0].tolist(), "u_b": self.u[idx, 1].tolist(), "u_c": self.u[idx, 2].tolist(),
            "i_d": i_d[idx].tolist(), "i_q": i_q[idx].tolist(),
            "torque": self.torque[idx].tolist(),
            "speed_rpm": (self.omega_m[idx] * 30 / pi).tolist(),
            "theta_e": self.theta_e[idx].tolist(), "v_dc": self.v_dc[idx].tolist(),
        }
