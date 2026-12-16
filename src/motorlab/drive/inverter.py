"""Three-phase two-level inverter, semiconductor loss model and DC link.

Each inverter leg is commanded to one of four states

    H        top switch on
    L        bottom switch on
    Z        both off (dead time, floating phase of six-step): only the
             freewheel diodes can conduct
    A(d)     averaged PWM with duty d (no switching ripple; for fast runs)

For a given command a leg offers two conduction paths, one per current
direction (``i`` > 0 flows out of the leg into the motor):

    path P (i > 0):  u = a_P v_dc + b_P - r_P i
    path N (i < 0):  u = a_N v_dc + b_N - r_N i

with ``u`` the terminal potential relative to the negative rail.  The device
forward characteristics are piecewise linear (threshold + resistance):

    command   path P (device)                 path N (device)
    H         v_dc - v_sw - r_sw i  (switch)  v_dc + v_d - r_d i   (diode)   [*]
    L         -v_d - r_d i          (diode)   v_sw - r_sw i        (switch)  [*]
    Z         -v_d - r_d i          (diode)   v_dc + v_d - r_d i   (diode)

    [*] a reverse-conducting switch (MOSFET channel, synchronous
        rectification) replaces the diode path by  -r_sw i  around its rail.

Between the two paths (U_P0 < u < U_N0 at zero current) the leg is open; the
simulation tracks that as a third conduction state, so diode turn-off, the
floating phase of six-step and discontinuous conduction are represented
exactly rather than by large off resistances (which would make the system
stiff).

Switching energies follow the usual datasheet scaling

    E = E_ref (v_dc / v_ref) (|i| / i_ref)

and are charged whenever the load current is forced to commutate between the
top and the bottom of a leg: switch -> opposite diode costs E_off, diode ->
opposite switch costs E_on + E_rr.  Commutations that the current direction
makes soft (e.g. turning on a switch whose own diode already conducts) cost
nothing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

H, L, Z, A = 0, 1, 2, 3            # leg command kinds
KIND_NAMES = {H: "H", L: "L", Z: "Z", A: "A"}


@dataclass
class Device:
    """One switch position: controlled switch with antiparallel diode."""
    v_sw: float = 0.0        # switch forward threshold [V] (IGBT V_CE0; 0 for a MOSFET)
    r_sw: float = 0.0        # switch on-resistance [ohm]
    v_d: float = 0.0         # diode threshold [V]
    r_d: float = 0.0         # diode slope resistance [ohm]
    reverse_conducting: bool = False   # channel carries reverse current when on (MOSFET)
    e_on: float = 0.0        # turn-on energy at (v_ref, i_ref) [J]
    e_off: float = 0.0
    e_rr: float = 0.0        # diode reverse-recovery energy [J]
    v_ref: float = 1.0
    i_ref: float = 1.0

    @classmethod
    def ideal(cls) -> "Device":
        return cls()

    @classmethod
    def mosfet(cls, rds_on: float, v_sd: float = 0.8, r_sd: float | None = None,
               t_rise: float = 0.0, t_fall: float = 0.0, q_rr: float = 0.0,
               v_ref: float = 1.0, i_ref: float = 1.0) -> "Device":
        """MOSFET with synchronous rectification.

        Hard-switching energies from linear voltage/current transitions:
        E_on = 1/2 V I t_rise, E_off = 1/2 V I t_fall, E_rr = Q_rr V
        (Q_rr given at i_ref and scaled with current like the others).
        """
        return cls(v_sw=0.0, r_sw=rds_on, v_d=v_sd, r_d=rds_on if r_sd is None else r_sd,
                   reverse_conducting=True,
                   e_on=0.5 * v_ref * i_ref * t_rise, e_off=0.5 * v_ref * i_ref * t_fall,
                   e_rr=q_rr * v_ref, v_ref=v_ref, i_ref=i_ref)

    @classmethod
    def igbt(cls, v_ce0: float, r_ce: float, v_f0: float, r_f: float, e_on: float = 0.0,
             e_off: float = 0.0, e_rr: float = 0.0, v_ref: float = 1.0, i_ref: float = 1.0) -> "Device":
        return cls(v_sw=v_ce0, r_sw=r_ce, v_d=v_f0, r_d=r_f, reverse_conducting=False,
                   e_on=e_on, e_off=e_off, e_rr=e_rr, v_ref=v_ref, i_ref=i_ref)

    # reverse path through an *on* switch position
    @property
    def _rev(self):
        return (0.0, self.r_sw) if self.reverse_conducting else (self.v_d, self.r_d)

    def sw_energy(self, kind: str, v_dc: float, i: float) -> float:
        e = self.e_on + self.e_rr if kind == "on" else self.e_off
        return e * (v_dc / self.v_ref) * (abs(i) / self.i_ref)

    @property
    def e_total(self) -> float:
        return self.e_on + self.e_off + self.e_rr


@dataclass
class DCBus:
    """DC link: stiff source, or source resistance + link capacitor (+ brake chopper).

    C dv/dt = i_src - i_inv - i_brake,   i_src = (v_source - v_dc) / r_source
    With ``regen=False`` the source cannot absorb current (diode-fed supply);
    the link voltage then pumps up during braking unless the brake resistor
    (active above ``v_brake``, i_brake = (v_dc - v_brake)/r_brake) limits it.
    """
    v_source: float = 24.0
    r_source: float = 0.0
    capacitance: float = 0.0
    regen: bool = True
    v_brake: float | None = None
    r_brake: float = 1.0

    def __post_init__(self):
        if self.r_source > 0 and self.capacitance <= 0:
            raise ValueError("a source resistance needs a link capacitance (otherwise algebraic loop)")
        if (not self.regen or self.v_brake is not None) and self.capacitance <= 0:
            raise ValueError("regen=False / brake chopper need a link capacitance")

    @property
    def stiff(self) -> bool:
        return self.capacitance <= 0

    def source_current(self, v_dc: float) -> float:
        i = (self.v_source - v_dc) / self.r_source if self.r_source > 0 else 0.0
        if not self.regen and i < 0:
            i = 0.0
        return i

    def brake_current(self, v_dc: float) -> float:
        if self.v_brake is None or v_dc <= self.v_brake:
            return 0.0
        return (v_dc - self.v_brake) / self.r_brake


@dataclass
class Inverter:
    device: Device = field(default_factory=Device.ideal)
    bus: DCBus = field(default_factory=DCBus)
    dead_time: float = 0.0          # [s] blanking between complementary switches
    f_sw: float = 0.0               # set by the simulation from the controller (averaged losses)

    def leg_paths(self, kind: int, d: float = 0.0):
        """((a_P, b_P, r_P), (a_N, b_N, r_N), kappa_P, kappa_N).

        kappa is the fraction of the leg current drawn from the positive rail.
        """
        dv = self.device
        vr, rr = dv._rev
        if kind == H:
            return (1.0, -dv.v_sw, dv.r_sw), (1.0, vr, rr), 1.0, 1.0
        if kind == L:
            return (0.0, -vr, rr), (0.0, dv.v_sw, dv.r_sw), 0.0, 0.0
        if kind == Z:
            return (0.0, -dv.v_d, dv.r_d), (1.0, dv.v_d, dv.r_d), 0.0, 1.0
        if kind == A:
            # time-weighted average of the H and L paths; dead time shifts the
            # average voltage by -sign(i) t_d f_sw (v_dc + diode drop) which we
            # apply to the duty (the small diode-drop part is neglected)
            e = self.dead_time * self.f_sw
            dP = min(max(d - e, 0.0), 1.0) if 0.0 < d < 1.0 else d
            dN = min(max(d + e, 0.0), 1.0) if 0.0 < d < 1.0 else d
            P = (dP, -(dP * dv.v_sw + (1 - dP) * vr), dP * dv.r_sw + (1 - dP) * rr)
            N = (dN, dN * vr + (1 - dN) * dv.v_sw, dN * rr + (1 - dN) * dv.r_sw)
            return P, N, dP, dN
        raise ValueError("bad leg command")

    def commutation_energy(self, kind0: int, kind1: int, i: float, v_dc: float) -> float:
        """Switching energy when a leg changes command with line current i."""
        if i == 0.0 or kind0 == kind1 or A in (kind0, kind1):
            return 0.0
        pos = i > 0

        def side(kind):          # which rail the current flows to/from
            if kind == H:
                return "top"
            if kind == L:
                return "bot"
            return "bot" if pos else "top"          # Z: diode
        s0, s1 = side(kind0), side(kind1)
        if s0 == s1:
            return 0.0
        # i > 0: the top device is the switch; i < 0: the bottom device is the switch
        switch_side = "top" if pos else "bot"
        kind = "on" if s1 == switch_side else "off"
        return self.device.sw_energy(kind, v_dc, i)

    def averaged_switching_power(self, i: float, v_dc: float) -> float:
        """Mean switching loss of one PWM-ing leg carrying current i."""
        dv = self.device
        return self.f_sw * dv.e_total * (v_dc / dv.v_ref) * (abs(i) / dv.i_ref)
