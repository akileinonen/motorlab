"""Sampled-data controllers: PWM modulators, FOC and six-step commutation.

A controller has a sample period ``Ts`` and a method ``step(meas)`` that
returns the leg commands for the coming period as a schedule

    [(dt, [(kind, duty), (kind, duty), (kind, duty)]), ...]      dt in [0, Ts)

``delay_samples`` periods of computation delay are applied by the simulation
(1 for FOC: duties computed in period k are loaded at the start of k+1, as
in a real microcontroller with double-buffered PWM registers).

All controllers work with the *equivalent star machine* seen from the
terminals (see :attr:`DriveMachine.star`), so they are independent of the
star/delta connection: currents are line currents, the angle is
``meas.theta``.

Angles: ``theta`` is the electrical angle with psi_a = psi_m cos(theta); the
phase-a back-EMF is e_a = -omega psi_m sin(theta) = omega psi_m cos(x) with
x = theta + 90 deg.
"""
from __future__ import annotations

from math import pi, sqrt, sin, cos, atan2, floor

import numpy as np

from .inverter import H, L, Z, A
from .machine import DriveMachine

TWO_PI_3 = 2 * pi / 3
SQRT3 = sqrt(3.0)


# --------------------------------------------------------------------------
# transforms and modulators
# --------------------------------------------------------------------------
def abc_to_dq(x, theta):
    """Amplitude-invariant Park transform of three line quantities -> (d, q)."""
    a, b, c = x
    d = 2 / 3 * (a * cos(theta) + b * cos(theta - TWO_PI_3) + c * cos(theta + TWO_PI_3))
    q = -2 / 3 * (a * sin(theta) + b * sin(theta - TWO_PI_3) + c * sin(theta + TWO_PI_3))
    return d, q


def dq_to_abc(d, q, theta):
    return np.array([d * cos(theta) - q * sin(theta),
                     d * cos(theta - TWO_PI_3) - q * sin(theta - TWO_PI_3),
                     d * cos(theta + TWO_PI_3) - q * sin(theta + TWO_PI_3)])


def duties(v_abc, v_dc, modulation: str = "svpwm"):
    """Leg duties for line-to-neutral references [V].

    "spwm":  d = 1/2 + v/v_dc                      linear up to |v| = v_dc/2
    "svpwm": adds the zero sequence v0 = -(max+min)/2 (centred active
             vectors, identical to space-vector PWM); linear up to v_dc/sqrt(3).
    Returns (duties clipped to [0, 1], saturated flag).
    """
    v = np.asarray(v_abc, float)
    if modulation == "svpwm":
        v = v - 0.5 * (v.max() + v.min())
    elif modulation != "spwm":
        raise ValueError("modulation must be 'svpwm' or 'spwm'")
    d = 0.5 + v / v_dc
    sat = bool((d < 0).any() or (d > 1).any())
    return np.clip(d, 0.0, 1.0), sat


def center_aligned(d, Ts: float):
    """Symmetric (centre-aligned) PWM: leg k is H for |t - Ts/2| < d_k Ts/2.

    The period starts and ends in the zero vector 000, so currents sampled at
    the period boundary equal the ripple-free average (regular sampling).
    """
    ev = []
    cur = []
    for k in range(3):
        if d[k] >= 1.0:
            cur.append((H, 0.0))
        else:
            cur.append((L, 0.0))
            if d[k] > 0.0:
                ev.append((0.5 * Ts * (1 - d[k]), k, (H, 0.0)))
                ev.append((0.5 * Ts * (1 + d[k]), k, (L, 0.0)))
    sched = [(0.0, list(cur))]
    for t, k, c in sorted(ev, key=lambda e: e[0]):
        cur = list(cur)
        cur[k] = c
        sched.append((t, cur))
    return sched


def averaged(d):
    return [(0.0, [(A, float(x)) for x in d])]


class PI:
    """Discrete PI with back-calculation anti-windup.

    u = Kp e + x;  x += Ki Ts e + (Ki Ts / Kp)(u_applied - u)
    """

    def __init__(self, kp: float, ki: float, Ts: float):
        self.kp, self.ki, self.Ts = kp, ki, Ts
        self.x = 0.0

    def out(self, e: float) -> float:
        return self.kp * e + self.x

    def update(self, e: float, u: float, u_applied: float):
        self.x += self.ki * self.Ts * e
        if self.kp:
            # tracking gain Ki Ts / Kp, limited to 1 (dead-beat) so that the anti-windup
            # stays stable when the plant time constant is shorter than the sample time
            self.x += min(self.ki * self.Ts / self.kp, 1.0) * (u_applied - u)


class _Logger:
    def _log(self, **kw):
        if not hasattr(self, "_lg"):
            self._lg = {k: [] for k in kw}
        for k, v in kw.items():
            self._lg[k].append(v)

    def log_arrays(self) -> dict:
        return {k: np.array(v) for k, v in getattr(self, "_lg", {}).items()}


def _ref(r, t):
    return r(t) if callable(r) else r


# --------------------------------------------------------------------------
# simple open-loop sources (used by validation tests and for identification)
# --------------------------------------------------------------------------
class FixedLegs(_Logger):
    """Hold a fixed set of leg commands (e.g. a DC step across two phases)."""

    def __init__(self, cmds, Ts: float = 1e-4):
        self.cmds = [tuple(c) for c in cmds]
        self.Ts = Ts
        self.delay_samples = 0

    def step(self, meas):
        return [(0.0, self.cmds)]


class VoltageDQ(_Logger):
    """Apply a given (v_d, v_q) in the rotor frame, open loop.

    Reference frame angle is the measured rotor angle advanced by half a
    period (ZOH compensation).  ``pwm`` = "average" or "switched".
    """

    def __init__(self, v_d, v_q, Ts: float = 5e-5, pwm: str = "average", modulation: str = "svpwm"):
        self.v_d, self.v_q, self.Ts, self.pwm, self.modulation = v_d, v_q, Ts, pwm, modulation
        self.delay_samples = 0

    def step(self, meas):
        th = meas.theta + 0.5 * self.Ts * self._we(meas)
        v = dq_to_abc(_ref(self.v_d, meas.t), _ref(self.v_q, meas.t), th)
        d, _ = duties(v, meas.v_dc, self.modulation)
        return averaged(d) if self.pwm == "average" else center_aligned(d, self.Ts)

    p = 1

    def _we(self, meas):
        return self.p * meas.omega_m


class VoltageVF(_Logger):
    """Open-loop rotating voltage vector: amplitude v_peak, electrical frequency f_e."""

    def __init__(self, v_peak: float, f_e: float, Ts: float = 5e-5, pwm: str = "average",
                 modulation: str = "svpwm", phase0: float = 0.0):
        self.v_peak, self.f_e, self.Ts, self.pwm, self.modulation = v_peak, f_e, Ts, pwm, modulation
        self.phase0 = phase0
        self.delay_samples = 0

    def step(self, meas):
        ph = self.phase0 + 2 * pi * self.f_e * (meas.t + 0.5 * self.Ts)
        v = self.v_peak * np.cos(ph - np.array([0.0, TWO_PI_3, -TWO_PI_3]))
        d, _ = duties(v, meas.v_dc, self.modulation)
        return averaged(d) if self.pwm == "average" else center_aligned(d, self.Ts)


# --------------------------------------------------------------------------
# field-oriented control
# --------------------------------------------------------------------------
class FOCController(_Logger):
    """Rotor-flux-oriented current control with SVPWM, MTPA, field weakening and speed loop.

    Current loop (per axis, plant  L di/dt + R i = v - decoupling):
    PI with pole-zero cancellation  Kp = w_c L,  Ki = w_c R  ->  closed loop
    1/(1 + s/w_c) ahead of the computation/PWM delay of 1.5 Ts, with
    feed-forward decoupling  v_d += -w L_q i_q,  v_q += w (L_d i_d + psi).

    Voltage limit: the reference vector is clipped to the inscribed circle
    |v| <= m_max v_dc / sqrt(3) (SVPWM) or v_dc/2 (SPWM); the integrators use
    back-calculation.

    Field weakening: an integrator drives i_d negative whenever the commanded
    |v| exceeds ``fw_margin`` times the limit,  d(i_d,fw)/dt = K (V_fw - |v|),
    K = w_fw / (|w_e| L_d), clamped to [-i_max, 0]; i_q is limited to
    sqrt(i_max^2 - i_d^2).

    MTPA (salient machines):  i_d = psi/(2(Lq-Ld)) - sqrt(psi^2/(4(Lq-Ld)^2) + i_q^2).

    Speed loop: PI on the mechanical speed producing the torque reference,
    Kp = J w_s / 1, Ki = Kp w_s / 4 (torque units), clamped to the torque
    available at i_max.
    """

    def __init__(self, machine: DriveMachine, f_pwm: float = 20e3, *, mode: str = "speed",
                 speed_ref=0.0, torque_ref=0.0, id_ref=0.0, iq_ref=0.0, i_max: float = 10.0,
                 bandwidth_hz: float | None = None, speed_bandwidth_hz: float | None = None,
                 J: float | None = None, modulation: str = "svpwm", pwm: str = "switched",
                 field_weakening: bool = True, fw_margin: float = 0.95, mtpa: bool = True,
                 max_modulation: float = 1.0, decoupling: bool = True, delay_samples: int = 1,
                 accel_limit: float | None = None):
        if mode not in ("speed", "torque", "current"):
            raise ValueError("mode must be 'speed', 'torque' or 'current'")
        st = machine.star
        self.R, self.Ld, self.Lq, self.psi, self.p = st["R"], st["Ld"], st["Lq"], st["psi_m"], st["p"]
        self.Ts = 1.0 / f_pwm
        self.f_sw = f_pwm
        self.mode = mode
        self.speed_ref, self.torque_ref, self.id_ref, self.iq_ref = speed_ref, torque_ref, id_ref, iq_ref
        self.i_max = i_max
        self.modulation, self.pwm = modulation, pwm
        self.field_weakening, self.fw_margin, self.mtpa = field_weakening, fw_margin, mtpa
        self.max_modulation = max_modulation
        self.decoupling = decoupling
        self.delay_samples = delay_samples
        self.accel_limit = accel_limit
        bw = bandwidth_hz if bandwidth_hz is not None else f_pwm / 20.0
        self.wc = 2 * pi * bw
        self.pi_d = PI(self.wc * self.Ld, self.wc * self.R, self.Ts)
        self.pi_q = PI(self.wc * self.Lq, self.wc * self.R, self.Ts)
        sbw = speed_bandwidth_hz if speed_bandwidth_hz is not None else bw / 10.0
        self.ws = 2 * pi * sbw
        Jt = machine.J if J is None else J
        self.pi_w = PI(Jt * self.ws, Jt * self.ws ** 2 / 4.0, self.Ts)
        self.w_fw = self.wc / 10.0
        self.id_fw = 0.0
        self._w_ref = None
        self._vmag = 0.0

    # ---- torque <-> current maps -----------------------------------------
    def torque_of(self, i_d, i_q):
        return 1.5 * self.p * (self.psi * i_q + (self.Ld - self.Lq) * i_d * i_q)

    def _id_mtpa(self, i_q):
        dL = self.Lq - self.Ld
        if not self.mtpa or abs(dL) < 1e-12 * self.Lq:
            return 0.0
        a = self.psi / (2 * dL)
        return a - sqrt(a * a + i_q * i_q) if dL > 0 else a + sqrt(a * a + i_q * i_q)

    def currents_for_torque(self, T, id_extra=0.0):
        """(i_d, i_q) on the MTPA curve (plus the field-weakening offset) for torque T."""
        k = 1.5 * self.p
        i_q = T / (k * self.psi) if self.psi > 0 else 0.0
        for _ in range(30):
            i_d = self._id_mtpa(i_q) + id_extra
            den = k * (self.psi + (self.Ld - self.Lq) * i_d)
            if den <= 0:
                break
            i_new = T / den
            if abs(i_new - i_q) < 1e-12 * (1 + abs(i_q)):
                i_q = i_new
                break
            i_q = i_new
        return self._id_mtpa(i_q) + id_extra, i_q

    @property
    def v_limit_factor(self):
        return (1 / SQRT3 if self.modulation == "svpwm" else 0.5) * self.max_modulation

    def step(self, meas):
        Ts, t = self.Ts, meas.t
        th = meas.theta
        we = self.p * meas.omega_m
        i_d, i_q = abc_to_dq(meas.i, th)
        v_lim = self.v_limit_factor * meas.v_dc
        T_ref = 0.0
        w_ref = 0.0
        # ---- outer loops -> current references
        if self.mode == "current":
            id_r, iq_r = _ref(self.id_ref, t), _ref(self.iq_ref, t)
        else:
            if self.mode == "speed":
                w_target = _ref(self.speed_ref, t)
                if self._w_ref is None:
                    self._w_ref = meas.omega_m if self.accel_limit else w_target
                if self.accel_limit:
                    dw = np.clip(w_target - self._w_ref, -self.accel_limit * Ts, self.accel_limit * Ts)
                    self._w_ref += float(dw)
                else:
                    self._w_ref = w_target
                w_ref = self._w_ref
                e_w = w_ref - meas.omega_m
                T_ref = self.pi_w.out(e_w)
            else:
                T_ref = _ref(self.torque_ref, t)
            # field weakening integrator (uses the voltage commanded last sample)
            if self.field_weakening:
                K = self.w_fw / (max(abs(we), 0.05 * v_lim / max(self.psi, 1e-12) if self.psi else 1.0) * self.Ld)
                self.id_fw = float(np.clip(self.id_fw + K * Ts * (self.fw_margin * v_lim - self._vmag),
                                           -self.i_max, 0.0))
            id_r, iq_r = self.currents_for_torque(T_ref, self.id_fw)
            id_r = max(id_r, -self.i_max)
            iq_lim = sqrt(max(self.i_max ** 2 - id_r ** 2, 0.0))
            iq_r = float(np.clip(iq_r, -iq_lim, iq_lim))
            if self.mode == "speed":
                T_app = self.torque_of(id_r, iq_r)
                self.pi_w.update(e_w, T_ref, T_app)
                T_ref = T_app
        # ---- current loops
        e_d, e_q = id_r - i_d, iq_r - i_q
        v_d, v_q = self.pi_d.out(e_d), self.pi_q.out(e_q)
        if self.decoupling:
            v_d += -we * self.Lq * i_q
            v_q += we * (self.Ld * i_d + self.psi)
        vm = sqrt(v_d * v_d + v_q * v_q)
        self._vmag = vm
        s = v_lim / vm if vm > v_lim else 1.0
        vd_a, vq_a = s * v_d, s * v_q
        self.pi_d.update(e_d, v_d, vd_a)
        self.pi_q.update(e_q, v_q, vq_a)
        # ---- modulation, compensating the rotation during delay + half period
        th_v = th + (self.delay_samples + 0.5) * Ts * we
        d, sat = duties(dq_to_abc(vd_a, vq_a, th_v), meas.v_dc, self.modulation)
        self._log(t=t, i_d=i_d, i_q=i_q, id_ref=id_r, iq_ref=iq_r, v_d=vd_a, v_q=vq_a,
                  v_mag=min(vm, v_lim), v_limit=v_lim, omega_m=meas.omega_m, omega_ref=w_ref,
                  torque_ref=T_ref, id_fw=self.id_fw)
        return averaged(d) if self.pwm == "average" else center_aligned(d, Ts)


# --------------------------------------------------------------------------
# six-step (trapezoidal) commutation
# --------------------------------------------------------------------------
_HI = [0, 0, 1, 1, 2, 2]
_LO = [1, 2, 2, 0, 0, 1]
_FLOAT = [2, 1, 0, 2, 1, 0]


def sector_of(theta: float) -> int:
    """Six-step sector 0..5 for electrical angle theta (60-degree sectors from x = -60 deg)."""
    x = theta + pi / 2
    return int(floor((x + pi / 3) / (pi / 3))) % 6


def hall_state(theta: float, err=(0.0, 0.0, 0.0)) -> tuple:
    """Three Hall signals; ideal sensors toggle exactly at the sector boundaries."""
    x = theta + pi / 2
    return tuple(int(sin(x + pi / 3 - k * TWO_PI_3 + err[k]) > 0) for k in range(3))


_HALL_DECODE = {hall_state((s + 0.5) * pi / 3 - pi / 3 - pi / 2): s for s in range(6)}


class SixStepController(_Logger):
    """120-degree block commutation with PWM on the high-side leg.

    Sector table (x = theta + 90 deg, the phase-a EMF angle):

        sector   x range [deg]    high  low  floating   EMF of floating phase
        0        -60 ..   0       a     b    c          falling
        1          0 ..  60       a     c    b          rising
        2         60 .. 120       b     c    a          falling
        3        120 .. 180       b     a    c          rising
        4        180 .. 240       c     a    b          falling
        5        240 .. 300       c     b    a          rising

    Each phase conducts for the 120 degrees centred on its back-EMF peak.

    commutation
        "hall":  three Hall sensors (optional placement errors), sampled at
                 the PWM rate; speed from the time of the last six sectors.
        "ideal": true rotor angle.
        "sensorless": back-EMF zero crossings of the floating phase.  With
                 the two active phases conducting, the floating terminal
                 measured against the mean of the two driven terminals is
                 u_f - (u_h + u_l)/2 = 3/2 e_f (for e_a + e_b + e_c = 0),
                 independent of the PWM state.  The zero crossing lies in the
                 middle of a sector; the next commutation follows 30 degrees
                 (minus the advance) later, i.e. after the same time that
                 passed between the last commutation and the crossing.  Samples taken while the freewheel diode of the
                 floating leg still conducts (terminal clamped to a rail)
                 are ignored; if the first valid sample is already past the
                 crossing, the commutation is issued at once.  Start-up is
                 align -> forced ramp (``ramp_accel`` electrical rad/s^2 up
                 to ``handover_speed`` mechanical rad/s) -> closed loop.
    mode
        "duty":    duty (voltage) command, -1..1, overridden by a current
                   limiter that holds the block current at ``i_max``
        "current": PI on the block current (i_high - i_low)/2
        "speed":   speed PI -> current reference -> current PI
    """

    def __init__(self, machine: DriveMachine, f_pwm: float = 20e3, *, mode: str = "duty",
                 duty=0.5, current_ref=0.0, speed_ref=0.0, i_max: float = 10.0,
                 commutation: str = "hall", hall_error_deg=(0.0, 0.0, 0.0), advance_deg: float = 0.0,
                 pwm: str = "switched", complementary: bool = True,
                 bandwidth_hz: float | None = None, speed_bandwidth_hz: float | None = None,
                 J: float | None = None, emf_feedforward: bool = True,
                 align_time: float = 0.05, align_duty: float | None = None,
                 ramp_accel: float | None = None, handover_speed: float | None = None):
        if mode not in ("duty", "current", "speed"):
            raise ValueError("mode must be 'duty', 'current' or 'speed'")
        if commutation not in ("hall", "ideal", "sensorless"):
            raise ValueError("commutation must be 'hall', 'ideal' or 'sensorless'")
        st = machine.star
        self.R, self.Ls, self.psi, self.p = st["R"], 0.5 * (st["Ld"] + st["Lq"]), st["psi_m"], st["p"]
        self.Ts = 1.0 / f_pwm
        self.f_sw = f_pwm
        self.delay_samples = 0
        self.mode, self.duty, self.current_ref, self.speed_ref = mode, duty, current_ref, speed_ref
        self.i_max = i_max
        self.commutation = commutation
        self.hall_err = tuple(np.deg2rad(hall_error_deg))
        self.advance = np.deg2rad(advance_deg)
        self.pwm, self.complementary = pwm, complementary
        self.emf_ff = emf_feedforward
        bw = bandwidth_hz if bandwidth_hz is not None else f_pwm / 20.0
        wc = 2 * pi * bw
        self.pi_i = PI(wc * 2 * self.Ls, wc * 2 * self.R, self.Ts)
        # Hall / zero-crossing speed feedback is only updated once per 60 degrees and
        # averaged over a revolution, so the default speed bandwidth is kept low
        sbw = speed_bandwidth_hz if speed_bandwidth_hz is not None else min(bw / 20.0, 10.0)
        ws = 2 * pi * sbw
        Jt = machine.J if J is None else J
        # block-commutation torque constant: T = 2 k_block i, mean line-line EMF = 3/pi * peak
        self.ke_block = SQRT3 * self.p * self.psi * 3 / pi        # mean line-line EMF per rad/s mech
        self.kt_block = self.ke_block                             # T = ke_block * i_block
        self.pi_w = PI(Jt * ws / self.kt_block, Jt * ws ** 2 / 4.0 / self.kt_block, self.Ts)
        # hall / estimator state
        self._sector = None
        self._t_edge = None
        self._sec_times: list = []
        self.w_est = 0.0                       # mechanical speed estimate [rad/s]
        # sensorless state
        R2 = 2 * self.R
        self.align_time = align_time
        self.align_duty = align_duty
        self.ramp_accel = ramp_accel           # electrical rad/s^2
        self.handover_speed = handover_speed   # mechanical rad/s
        self._n_run = 0
        self._phase = "align" if commutation == "sensorless" else "run"
        self._xf = 0.0
        self._wf = 0.0
        self._zc_seen_pre = False
        self._zc_prev = None                   # (t, z) previous sample
        self._T_sec = None
        self._t_comm_next = None
        self._t_comm_last = 0.0
        self._zc_done = False
        self._R2 = R2

    # ---- helpers ---------------------------------------------------------
    def _cmds(self, sector: int, d: float, on: bool):
        """Leg commands for a sector; d >= 0 drives forward, d < 0 swaps high/low."""
        hi, lo = _HI[sector], _LO[sector]
        if d < 0:
            hi, lo = lo, hi
        c = [(Z, 0.0)] * 3
        c[lo] = (L, 0.0)
        if self.pwm == "average":
            c[hi] = (A, min(abs(d), 1.0))
        elif on:
            c[hi] = (H, 0.0)
        else:
            c[hi] = (L, 0.0) if self.complementary else (Z, 0.0)
        return c

    def _schedule(self, sector: int, d: float, t_split=None, sector2=None):
        """PWM pattern with the on-time centred on the sample instants.

        Optionally the sector changes to ``sector2`` at time ``t_split`` of the period.
        """
        Ts = self.Ts
        ad = min(abs(d), 1.0)
        if self.pwm == "average" or ad >= 1.0:
            marks = [(0.0, True)]
        elif ad <= 0.0:
            marks = [(0.0, False)]
        else:
            marks = [(0.0, True), (0.5 * ad * Ts, False), (Ts - 0.5 * ad * Ts, True)]
        if t_split is None or t_split <= 0.0:
            s0 = sector if t_split is None else sector2
            return [(tm, self._cmds(s0, d, on)) for tm, on in marks]
        out = []
        times = sorted({tm for tm, _ in marks} | {t_split})
        for tm in times:
            on = [o for tt, o in marks if tt <= tm][-1]
            out.append((tm, self._cmds(sector if tm < t_split else sector2, d, on)))
        return out

    def _update_hall(self, meas):
        if self.commutation == "ideal":
            s = sector_of(meas.theta + self.advance)
        else:
            s = _HALL_DECODE.get(hall_state(meas.theta, self.hall_err), self._sector or 0)
        if self._sector is None:
            self._sector, self._t_edge = s, meas.t
            self._hall_s = s
        if s != self._hall_s:
            step = (s - self._hall_s + 3) % 6 - 3          # +1 forward, -1 reverse
            dt = meas.t - self._t_edge
            self._sec_times.append(dt * (1 if step > 0 else -1))
            self._sec_times = self._sec_times[-6:]
            tot = sum(abs(x) for x in self._sec_times)
            sgn = 1.0 if sum(self._sec_times) >= 0 else -1.0
            self.w_est = sgn * len(self._sec_times) * (pi / 3) / tot / self.p if tot > 0 else 0.0
            self._t_edge, self._hall_s = meas.t, s
        elif self._t_edge is not None and self._sec_times:
            # decay the estimate when edges stop arriving
            dt = meas.t - self._t_edge
            w_max = (pi / 3) / dt / self.p if dt > 0 else abs(self.w_est)
            if abs(self.w_est) > w_max:
                self.w_est = np.sign(self.w_est) * w_max
        if self.commutation == "hall" and self.advance != 0.0 and self.w_est != 0.0:
            # interpolated angle since the last edge -> advanced sector
            frac = min(abs(self.w_est) * self.p * (meas.t - self._t_edge) / (pi / 3), 1.0)
            return (self._hall_s + (1 if frac + self.advance / (pi / 3) >= 1.0 else 0)) % 6
        return s

    def _duty_cmd(self, meas, sector, w_fb):
        t = meas.t
        i_blk = 0.5 * (meas.i[_HI[sector]] - meas.i[_LO[sector]])
        if self.mode == "duty":
            # voltage command with a current limiter: the duty is the smaller of the
            # command and the output of a PI holding the block current at i_max
            d_cmd = float(np.clip(_ref(self.duty, t), -1.0, 1.0))
            sg = 1.0 if d_cmd >= 0 else -1.0
            e = self.i_max - sg * i_blk
            v = self.pi_i.out(e)
            v_ff = self.ke_block * abs(w_fb) if self.emf_ff else 0.0
            d_lim = max((v + v_ff) / meas.v_dc, 0.0)
            d = min(abs(d_cmd), d_lim)
            self.pi_i.update(e, v, d * meas.v_dc - v_ff)
            return sg * d, sg * self.i_max, i_blk
        if self.mode == "speed":
            e_w = _ref(self.speed_ref, t) - w_fb
            i_ref_u = self.pi_w.out(e_w)
            i_ref = float(np.clip(i_ref_u, -self.i_max, self.i_max))
            self.pi_w.update(e_w, i_ref_u, i_ref)
        else:
            i_ref = float(np.clip(_ref(self.current_ref, t), -self.i_max, self.i_max))
        e = i_ref - i_blk
        v = self.pi_i.out(e)
        v_ff = self.ke_block * w_fb if self.emf_ff else 0.0
        d_u = (v + v_ff) / meas.v_dc
        d = float(np.clip(d_u, -1.0, 1.0))
        self.pi_i.update(e, v, d * meas.v_dc - v_ff)
        return d, i_ref, i_blk

    # ---- sensorless ------------------------------------------------------
    def _sensorless(self, meas, d_run):
        """Returns (sector, duty, t_split, sector2)."""
        t, Ts = meas.t, self.Ts
        if self._sector is None:
            self._sector = 0
        s = self._sector
        if self._phase == "align":
            d = self.align_duty if self.align_duty is not None else min(0.5, 0.5 * self.i_max * self._R2 / meas.v_dc)
            if t >= self.align_time:
                # the rotor now sits at the equilibrium of sector s: 90 degrees
                # behind the sector centre -> start the forced angle two sectors on
                self._phase = "ramp"
                self._xf = 0.0
                self._wf = 0.0
                self._sector = (s + 2) % 6
                self._t_comm_last = t
            return self._sector, d, None, None
        f = _FLOAT[s]
        z = meas.u[f] - 0.5 * (meas.u[_HI[s]] + meas.u[_LO[s]])
        pre_sign = 1.0 if s % 2 == 0 else -1.0             # polarity before the crossing
        zc_now, late = None, False
        clamped = not (0.03 * meas.v_dc < meas.u[f] < 0.97 * meas.v_dc)   # freewheel diode conducting
        if not self._zc_done and not clamped:
            if z * pre_sign > 0:
                self._zc_seen_pre = True
            elif self._zc_seen_pre and self._zc_prev is not None:
                t0, z0 = self._zc_prev
                zc_now = t0 + (t - t0) * z0 / (z0 - z) if z0 != z else t
                self._zc_done = True
            else:
                # first valid sample is already past the crossing: we are late
                zc_now, late = t, True
                self._zc_done = True
            self._zc_prev = (t, z)
        if zc_now is not None and self._phase == "run":
            # commutation-to-crossing time = half a sector, measured in this very
            # sector, so the timing follows acceleration without lag
            half = zc_now - self._t_comm_last
            if self._T_sec is not None:
                half = min(half, 0.5 * self._T_sec)
            self._t_comm_next = t if late else zc_now + half * (1 - self.advance / (pi / 6))
        if self._phase == "ramp":
            if self.handover_speed is None:
                self.handover_speed = 0.1 * meas.v_dc / self.ke_block     # EMF ~ 10 % of the bus
            if self.ramp_accel is None:
                self.ramp_accel = self.p * self.handover_speed / 0.3      # reach it in 0.3 s
            self._wf += self.ramp_accel * Ts
            self._xf += self._wf * Ts
            w_m = self._wf / self.p
            d = min((self.ke_block * w_m + 0.5 * self.i_max * self._R2) / meas.v_dc, 1.0)
            if self._xf >= pi / 3:
                self._xf -= pi / 3
                self._commutate(t)
                if w_m >= self.handover_speed:
                    # hand over: from here on the sector only advances on a detected
                    # zero crossing.  In the forced ramp the rotor trails the applied
                    # sector by up to 90 degrees, so the first crossing can take
                    # up to two sector times; the rotor synchronises itself there.
                    self._phase = "run"
                    self._t_comm_next = None
                    self._T_sec = (pi / 3) / self._wf
                    self._n_run = 0
            return self._sector, d, None, None
        # closed loop
        tc = self._t_comm_next
        patience = 6.0 if self._n_run < 12 else 2.0
        if tc is None and t - self._t_comm_last > patience * self._T_sec:
            tc = t                                       # timeout: keep rotating
        if tc is not None and tc < t + Ts:
            s_old = self._sector
            T = max(tc, t) - self._t_comm_last
            self._T_sec = T if self._n_run < 2 else 0.5 * (self._T_sec + T)
            self.w_est = (pi / 3) / self._T_sec / self.p
            self._commutate(max(tc, t))
            self._n_run += 1
            self._t_comm_next = None
            return s_old, d_run, max(tc - t, 0.0), self._sector
        return self._sector, d_run, None, None

    def _commutate(self, t):
        self._sector = (self._sector + 1) % 6
        self._t_comm_last = t
        self._zc_seen_pre = False
        self._zc_done = False
        self._zc_prev = None

    def step(self, meas):
        if self.commutation == "sensorless":
            w_fb = self.w_est
            s_now = self._sector if self._sector is not None else 0
            d_run, i_ref, i_blk = self._duty_cmd(meas, s_now, w_fb) if self._phase == "run" else (0.0, 0.0, 0.0)
            sector, d, t_split, s2 = self._sensorless(meas, d_run)
            sched = self._schedule(sector, d, t_split, s2)
            self._log(t=meas.t, sector=self._sector, duty=d, i_ref=i_ref, i_block=i_blk,
                      omega_est=self.w_est, phase={"align": 0, "ramp": 1, "run": 2}[self._phase])
            return sched
        sector = self._update_hall(meas)
        w_fb = meas.omega_m if self.commutation == "ideal" else self.w_est
        d, i_ref, i_blk = self._duty_cmd(meas, sector, w_fb)
        self._sector = sector
        self._log(t=meas.t, sector=sector, duty=d, i_ref=i_ref, i_block=i_blk, omega_est=w_fb, phase=2)
        return self._schedule(sector, d)
