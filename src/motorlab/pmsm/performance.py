"""Losses, thermal network, dq operating-point solver and efficiency maps.

All currents and voltages here refer to the *equivalent star machine*:
``i`` is the peak line current, ``v`` the peak line-to-neutral voltage.
Amplitude-invariant dq frame, d-axis on the magnet flux:

    v_d = R i_d - w_e L i_q
    v_q = R i_q + w_e (L i_d + psi_m)
    T_em = 3/2 p psi_m i_q                (surface PM: L_d = L_q, no reluctance torque)
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, fields
from math import pi, sqrt

import numpy as np

from ..core.materials import MU0, rho_cu, CP_CU, CP_FE
from .machine import SPMMachine


# ---------------------------------------------------------------------------
# configuration records
# ---------------------------------------------------------------------------
@dataclass
class Drive:
    v_dc: float = 24.0             # DC bus voltage [V]
    i_max: float = 20.0            # peak line current limit [A]
    control: str = "sine"          # "sine" (FOC) | "six_step" (trapezoidal BLDC)
    modulation: float = 0.95       # usable fraction of the ideal voltage limit
    field_weakening: bool = True

    @property
    def v_max(self) -> float:
        """Peak phase (line-neutral) fundamental voltage available [V]."""
        if self.control == "sine":
            return self.modulation * self.v_dc / sqrt(3)       # space-vector PWM
        return self.modulation * self.v_dc * 2 / pi             # six-step fundamental

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in {f.name for f in fields(cls)}})


@dataclass
class Thermal:
    ambient: float = 25.0              # [C]
    h_conv: float = 15.0               # surface heat transfer coefficient [W/m^2/K]
    cooling_area: float | None = None  # stator-to-ambient area [m^2]; None = estimate
    k_winding: float = 0.35            # equivalent conductivity of the coil cross-section [W/m/K]
    k_liner: float = 0.15              # slot liner conductivity [W/m/K]
    h_contact: float = 600.0           # liner-to-iron contact coefficient [W/m^2/K]
    h_end_winding: float | None = None  # end-winding to air; None = same as h_conv
    T_winding_max: float = 120.0       # allowed mean winding temperature [C]
    magnet_coupling: float = 0.6       # magnet rise as a fraction of stator-iron rise
    iron_loss_factor: float = 1.6      # build factor on datasheet iron loss
    bearing_friction: float | None = None  # friction torque [N m]; None = estimate
    windage_cf: float = 0.006          # skin-friction coefficient of the rotor surface

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in {f.name for f in fields(cls)}})


@dataclass
class RotorConstruction:
    """How the rotor is built, as far as eddy-current losses are concerned."""
    back_iron: str = "solid"                 # "solid" steel ring / bell, or "laminated" stack
    magnet_segments_circumferential: int = 1  # pieces per pole side by side around the rotor
    magnet_segments_axial: int = 1            # pieces per pole along the stack
    mu_r_incremental: float | None = None     # solid back iron under DC bias; None = from its B-H curve
    back_iron_resistivity: float | None = None  # [ohm m]; None = from the rotor steel

    def __post_init__(self):
        if self.back_iron not in ("solid", "laminated"):
            raise ValueError("back_iron must be 'solid' or 'laminated'")
        if self.magnet_segments_circumferential < 1 or self.magnet_segments_axial < 1:
            raise ValueError("magnet segment counts must be >= 1")

    @classmethod
    def from_dict(cls, d):
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown rotor fields: {sorted(unknown)}")
        return cls(**d)


def slab_skin_factor(xi):
    """Loss of a conducting slab of width w in a field parallel to its faces, relative
    to the low-frequency formula w^2 omega^2 B^2 / (24 rho), for a given *mean* flux
    density:  F = (3/xi) (sinh xi - sin xi) / (cosh xi - cos xi),  xi = w / skin depth.
    F -> 1 for thin slabs and falls as 3/xi when eddy currents shield the interior.
    """
    xi = np.maximum(np.asarray(xi, float), 1e-6)
    small = xi < 0.05
    x = np.where(small, 1.0, np.minimum(xi, 300.0))
    F = (3.0 / x) * (np.sinh(x) - np.sin(x)) / (np.cosh(x) - np.cos(x))
    return np.where(small, 1.0, F)


def half_space_wave_loss(B_n, omega, beta, mu, sigma):
    """Eddy loss per unit area [W/m^2] in a conducting half-space under a travelling
    wave of normal flux density amplitude B_n, angular frequency omega (in the
    material frame) and wave number beta [rad/m].

    A = A0 exp(-gamma y) exp(j(omega t - beta x)),  gamma = sqrt(beta^2 + j omega mu sigma),
    B_n = j beta A0, H_x = -gamma A / mu, E_z = -j omega A.  Poynting flux into the surface:

        P'' = omega B_n^2 Im(gamma) / (2 mu beta^2)

    Limits: resistance-limited (beta^2 >> omega mu sigma): sigma omega^2 B_n^2 / (4 beta^3);
    skin-limited: omega B_n^2 / (2 mu beta^2 delta), delta = sqrt(2 / (omega mu sigma)).
    """
    gamma = np.sqrt(np.asarray(beta, float) ** 2 + 1j * omega * mu * sigma)
    return omega * np.asarray(B_n) ** 2 * gamma.imag / (2 * mu * np.asarray(beta, float) ** 2)


# ---------------------------------------------------------------------------
# losses
# ---------------------------------------------------------------------------
class LossModel:
    def __init__(self, machine: SPMMachine, thermal: Thermal | None = None,
                 rotor: RotorConstruction | None = None):
        self.m = machine
        self.th = thermal or Thermal()
        self.rotor = rotor or RotorConstruction()
        m = machine
        self._masses = m.masses()
        self._Ls = m.inductance_star()
        ind = m.inductances()
        self._Lgap1 = ind["L_gap_fundamental"] / (3.0 if m._delta else 1.0)
        # slot ampere-turn amplitude per unit phase-winding current, per slot
        C = m.winding.conductor_matrix()
        ph = np.exp(-2j * pi * np.arange(3) / 3)[:, None]
        self._slot_at = m.turns_eff * np.abs((C * ph).sum(axis=0))
        self._iron_B: dict = {}
        self._harm = self._magnet_harmonics()

    # -- copper ---------------------------------------------------------------
    def copper_dc(self, i_rms_line: float, T_w: float) -> float:
        return 3.0 * i_rms_line ** 2 * self.m.resistance_star(T_w)

    def copper_ac(self, i_peak_line: float, f_e: float, T_w: float) -> float:
        """Proximity loss of round strands in the slot leakage field [W].

        Per unit length a round wire of diameter d in a transverse field of
        amplitude B dissipates  pi d^4 w^2 B^2 / (128 rho).  The slot leakage
        field rises linearly from the slot bottom to mu0 * (slot ampere-turns)
        / slot width at the top, so its mean square over the depth is 1/3 of
        the peak squared.  Valid while d is below roughly two skin depths.
        """
        m, g = self.m, self.m.geom
        i_ph = i_peak_line / (sqrt(3) if m._delta else 1.0)
        B_top = MU0 * self._slot_at * i_ph / g.slot_width_mean
        w = 2 * pi * f_e
        d = m.wspec.wire_diameter
        per_len = pi * d ** 4 * w ** 2 / (128 * rho_cu(T_w)) * (B_top ** 2 / 3.0)
        n_strands = m.conductors_per_slot * m.wspec.strands
        return float(np.sum(per_len) * n_strands * g.stack_length)

    # -- iron -----------------------------------------------------------------
    def iron(self, speed_rpm: float, i_d: float = 0.0, i_q: float = 0.0, T_m: float = 20.0) -> float:
        m = self.m
        key = round(T_m, 2)
        if key not in self._iron_B:
            self._iron_B[key] = m.iron_flux_densities(T_m)
        B = self._iron_B[key]
        psi = m.psi_m_star(T_m)
        scale = sqrt((psi + self._Lgap1 * i_d) ** 2 + (self._Lgap1 * i_q) ** 2) / psi
        f = m.p * abs(speed_rpm) / 60.0
        st = m.steel
        p_fe = (self._masses["teeth"] * st.loss_density(f, scale * B["B_tooth"])
                + self._masses["stator_yoke"] * st.loss_density(f, scale * B["B_stator_yoke"]))
        return self.th.iron_loss_factor * p_fe

    # -- rotor: magnets and back iron ---------------------------------------------
    def _decay(self, nu, r):
        """B_r of an armature harmonic at radius r relative to the bore value."""
        g = self.m.geom
        lx, lxs = abs(np.log(r / g.R_r)), abs(np.log(g.R_s / g.R_r))
        return (g.R_s / r) * np.exp(nu * (lx - lxs)) * (1 + np.exp(-2 * nu * lx)) / (1 + np.exp(-2 * nu * lxs))

    def _magnet_harmonics(self):
        """Asynchronous armature waves seen by the rotor.

        Returns arrays (nu, rotor frequency / f_e, bore B_r amplitude per amp of
        phase-winding current).  With balanced currents the three-phase sums
        N = S_a + S_b a + S_c a* and P = S_a + S_b a* + S_c a give the forward and
        backward waves of order nu; the sheet amplitude is N_t |.| / (2 pi R_s).
        """
        m, g = self.m, self.m.geom
        nu = np.arange(1, 6 * g.slots + 1)
        S = m.winding.harmonic_sum(nu)
        a = np.exp(2j * pi / 3)
        fwd = np.abs(S[0] + S[1] * a + S[2] * np.conj(a))
        bwd = np.abs(S[0] + S[1] * np.conj(a) + S[2] * a)
        G = m._gap_function(nu.astype(float)) * m._slot_opening_factor(nu)
        out = []
        for amp, d in ((fwd, +1), (bwd, -1)):
            B = MU0 * m.turns_eff * amp / (2 * pi * g.R_s) * G
            fr = np.abs(1 - d * nu / m.p)
            sel = (B > 1e-9) & (fr > 1e-9)
            out.append((nu[sel].astype(float), fr[sel], B[sel]))
        return [np.concatenate([o[i] for o in out]) for i in range(3)]

    def _slot_ripple(self, T_m: float = 20.0):
        """Slot-passing ripple of the magnet field in the rotor frame.

        The exact slotted field (subdomain model) is sampled on rotor-fixed
        points of the magnet surface while the rotor moves one slot pitch.
        Returns (h, B_h): temporal harmonic numbers of the slot-passing
        frequency Qs * n and the rms-over-the-magnet amplitude of each.
        """
        key = round(T_m, 1)
        cache = self.__dict__.setdefault("_ripple_cache", {})
        if key not in cache:
            m, g = self.m, self.m.geom
            sd = m.subdomain(20.0)
            n_t, n_x = 24, 25
            half = 0.5 * g.magnet_arc_ratio * g.pole_pitch_angle
            x = np.linspace(-0.92 * half, 0.92 * half, n_x)          # rotor-fixed points on one magnet
            alphas = g.slot_pitch_angle * np.arange(n_t) / n_t
            B = np.array([sd.gap_field(a, g.R_m, x + a)[0] for a in alphas])     # (n_t, n_x)
            H = np.fft.rfft(B, axis=0) / n_t
            h = np.arange(1, 7)
            amp = 2 * np.abs(H[h])                                    # (6, n_x)
            scale = m.magnet.Br(T_m) / m.magnet.Br(20.0)
            if m.saturation:
                scale *= m.saturation_factor(T_m)
            cache[key] = (h.astype(float), scale * np.sqrt(np.mean(amp ** 2, axis=1)))
        return cache[key]

    def _rotor_sources(self, speed_rpm: float, i_peak_line: float, T_m: float):
        """All asynchronous field waves: (space order nu, omega in rotor frame, bore-side B).

        The second element of the returned tuple tells where the amplitude is
        defined: armature waves on the stator bore, slot ripple on the magnet surface.
        """
        m, g = self.m, self.m.geom
        i_ph = i_peak_line / (sqrt(3) if m._delta else 1.0)
        w_e = 2 * pi * m.p * abs(speed_rpm) / 60.0
        nu, fr, Bper = self._harm
        arm = (nu, w_e * fr, Bper * i_ph)
        h, Bh = self._slot_ripple(T_m)
        w_slot = 2 * pi * g.slots * abs(speed_rpm) / 60.0
        slot = (h * g.slots, h * w_slot, Bh)
        return arm, slot

    def _magnet_loss_density(self, omega, B, wavelength):
        """Mean eddy loss density [W/m^3] in a magnet segment for field amplitude B.

        Resistance-limited loss of a block of width w in a uniform alternating
        field, w^2 omega^2 B^2 / (24 rho); w is the segment width, capped at
        half the wavelength of the field wave; finite axial length is included
        by w^2 -> w^2 l^2 / (w^2 + l^2); shielding by the eddy currents through
        :func:`slab_skin_factor`.
        """
        m, g, rc = self.m, self.m.geom, self.rotor
        w_seg = g.magnet_width / rc.magnet_segments_circumferential
        l_seg = g.stack_length / rc.magnet_segments_axial
        w = np.minimum(w_seg, 0.5 * wavelength)
        w2 = w ** 2 * l_seg ** 2 / (w ** 2 + l_seg ** 2)
        rho = m.magnet.resistivity
        with np.errstate(divide="ignore"):
            delta = np.sqrt(2 * rho / (np.maximum(omega, 1e-12) * MU0 * m.magnet.mu_r))
        return omega ** 2 * B ** 2 * w2 / (24 * rho) * slab_skin_factor(np.sqrt(w2) / delta)

    def magnet_breakdown(self, speed_rpm: float, i_peak_line: float, T_m: float = 20.0) -> dict:
        m, g = self.m, self.m.geom
        (nu, w, B), (nus, ws, Bs) = self._rotor_sources(speed_rpm, i_peak_line, T_m)
        r_mid = 0.5 * (g.R_m + g.R_r)
        vol = g.volumes()["magnets"]
        p_arm = vol * float(np.sum(self._magnet_loss_density(w, B * self._decay(nu, r_mid), 2 * pi * r_mid / nu)))
        # slot ripple decays from the magnet surface into the magnet: mean square over the thickness
        lam = abs(np.log(g.R_m / g.R_r))
        rr = np.linspace(g.R_r, g.R_m, 9)[:, None]
        prof = np.cosh(nus[None, :] * np.abs(np.log(rr / g.R_r))) / np.cosh(nus[None, :] * lam)
        Bs_eff = Bs * np.sqrt(np.mean(prof ** 2, axis=0))
        p_slot = vol * float(np.sum(self._magnet_loss_density(ws, Bs_eff, 2 * pi * g.R_m / nus)))
        return {"armature_harmonics": p_arm, "slot_ripple": p_slot, "total": p_arm + p_slot}

    def magnet(self, speed_rpm: float, i_peak_line: float, T_m: float = 20.0) -> float:
        """Eddy loss in the magnets [W]: armature space harmonics + slot-passing ripple."""
        return self.magnet_breakdown(speed_rpm, i_peak_line, T_m)["total"]

    def rotor_iron_breakdown(self, speed_rpm: float, i_peak_line: float, T_m: float = 20.0) -> dict:
        """Eddy loss in the rotor back iron under the magnets [W].

        The asynchronous waves reach the rotor iron surface attenuated by the
        magnet layer.  Solid iron: travelling-wave loss of a conducting
        half-space (:func:`half_space_wave_loss`) with the incremental
        permeability of the DC-biased steel.  Laminated iron: the lamination
        loss model of the rotor steel applied to the ripple flux density in the
        yoke, B_n / (beta h) over the layer the wave penetrates.
        """
        m, g, rc = self.m, self.m.geom, self.rotor
        (nu, w, B), (nus, ws, Bs) = self._rotor_sources(speed_rpm, i_peak_line, T_m)
        lam = abs(np.log(g.R_m / g.R_r))
        Bn_arm = B * self._decay(nu, g.R_r)
        Bn_slot = Bs * (g.R_m / g.R_r) / np.cosh(nus * lam)
        area = 2 * pi * g.R_r * g.stack_length
        out = {}
        mu = MU0 * self.back_iron_mu_r(T_m)
        rho = rc.back_iron_resistivity or m.rotor_steel.resistivity
        if rc.back_iron == "solid":
            # reaction of the eddy currents on an armature wave: with a current sheet on
            # the bore, a gap of "electrical thickness" nu ln(R_s/R_r) and a conducting
            # rotor, B_n(rotor) = B_n(ideal iron) / (1 + mu0 gamma / (mu beta) coth(nu ln(R_s/R_r)))
            beta = nu / g.R_r
            gam = np.sqrt(beta ** 2 + 1j * w * mu / rho)
            arg = np.minimum(nu * abs(np.log(g.R_s / g.R_r)), 300.0)
            Bn_arm = Bn_arm / np.abs(1 + MU0 * gam / (mu * beta) / np.tanh(arg))
        out["mu_r_incremental"] = mu / MU0
        for name, n_, w_, b_ in (("armature_harmonics", nu, w, Bn_arm), ("slot_ripple", nus, ws, Bn_slot)):
            beta = n_ / g.R_r
            if rc.back_iron == "solid":
                pa = half_space_wave_loss(b_, w_, beta, mu, 1.0 / rho)
                out[name] = area * float(np.sum(pa))
            else:
                share = np.minimum(1.0, 1.0 / (beta * g.rotor_yoke))
                B_y = b_ * share
                st = m.rotor_steel
                mass = self._masses["rotor_yoke"] * st.stacking
                # ripple on a DC bias: eddy (classical) part of the lamination loss only
                out[name] = float(np.sum(st.k_e * (w_ / (2 * pi)) ** 2 * B_y ** 2 * mass * share))
        out["total"] = out["armature_harmonics"] + out["slot_ripple"]
        return out

    def back_iron_mu_r(self, T_m: float = 20.0) -> float:
        """Incremental (differential) relative permeability of the rotor back iron.

        The ripple field rides on the DC magnet flux; what it sees is the slope
        dB/dH of the steel at the DC working point, taken at 2/3 of the peak
        rotor-yoke flux density (the yoke flux varies along the pole).
        """
        if self.rotor.mu_r_incremental is not None:
            return float(self.rotor.mu_r_incremental)
        key = round(T_m, 1)
        cache = self.__dict__.setdefault("_mu_cache", {})
        if key not in cache:
            st = self.m.rotor_steel
            B = 2 / 3 * self.m.iron_flux_densities(T_m)["B_rotor_yoke"]
            dB = 0.02
            dH = float(st.H_of_B(B + dB)) - float(st.H_of_B(max(B - dB, 0.0)))
            cache[key] = max((B + dB - max(B - dB, 0.0)) / (MU0 * dH), 1.0)
        return cache[key]

    def rotor_iron(self, speed_rpm: float, i_peak_line: float, T_m: float = 20.0) -> float:
        return self.rotor_iron_breakdown(speed_rpm, i_peak_line, T_m)["total"]

    # -- mechanical ---------------------------------------------------------------
    def mechanical(self, speed_rpm: float) -> float:
        m, g = self.m, self.m.geom
        w = abs(speed_rpm) * 2 * pi / 60
        Tb = self.th.bearing_friction
        if Tb is None:
            m_rot = self._masses["rotor_yoke"] + self._masses["magnets"]
            Tb = 0.0015 * (3 * m_rot * 9.81) * (0.2 * g.outer_radius)
        R = max(g.R_m, g.R_rotor_back)
        windage = self.th.windage_cf * pi * 1.2 * w ** 3 * R ** 4 * g.stack_length
        return Tb * w + windage

    def all(self, speed_rpm: float, i_d: float, i_q: float, T_w: float, T_m: float,
            control: str = "sine") -> dict:
        i_pk = sqrt(i_d ** 2 + i_q ** 2)
        f_e = self.m.p * abs(speed_rpm) / 60.0
        # six-step: 120-degree blocks of height I have rms = I sqrt(2/3); the block
        # height that gives fundamental amplitude i_pk is i_pk * pi / (2 sqrt 3)
        i_rms = i_pk / sqrt(2) if control == "sine" else i_pk * pi / (2 * sqrt(3)) * sqrt(2 / 3)
        out = {
            "copper_dc": self.copper_dc(i_rms, T_w),
            "copper_ac": self.copper_ac(i_pk, f_e, T_w),
            "iron": self.iron(speed_rpm, i_d, i_q, T_m),
            "magnet": self.magnet(speed_rpm, i_pk, T_m),
            "rotor_iron": self.rotor_iron(speed_rpm, i_pk, T_m),
            "mechanical": self.mechanical(speed_rpm),
        }
        out["total"] = sum(out.values())
        return out


# ---------------------------------------------------------------------------
# thermal network
# ---------------------------------------------------------------------------
class ThermalModel:
    """Two-node steady-state network: winding - stator iron - ambient.

    * winding -> iron: conduction through the coil cross-section (uniform heat
      generation in a slab of half-width b cooled on both sides has a mean
      rise q b^2 / (3 k)), the slot liner and a contact film.
    * winding -> ambient: convection from the end windings.
    * iron -> ambient: convection from the cooling surface.
    """

    def __init__(self, machine: SPMMachine, cfg: Thermal | None = None):
        self.m, self.cfg = machine, cfg or Thermal()
        g, w, c = machine.geom, machine.wspec, self.cfg
        L = g.stack_length
        A_wall = g.slots * (2 * g.slot_depth + g.slot_width_bottom) * L
        b = g.slot_width_mean / 2
        R_int = b / (3 * c.k_winding * g.slots * 2 * g.slot_depth * L)
        R_liner = w.slot_liner / (c.k_liner * A_wall)
        R_contact = 1.0 / (c.h_contact * A_wall)
        self.R_ws = R_int + R_liner + R_contact
        # end windings: bundle perimeter x length, both ends, all coils
        side_area = g.slot_area / w.layers
        perim = 2 * pi * sqrt(side_area / pi)
        A_ew = len(machine.winding.coils) * 2 * machine.end_turn_length * perim
        h_ew = c.h_end_winding if c.h_end_winding is not None else c.h_conv
        self.A_end_winding = A_ew
        self.R_wa = 1.0 / (h_ew * A_ew)
        A = c.cooling_area
        if A is None:
            Rb = g.R_stator_back
            if g.rotor_type == "inner":       # housing: cylinder + two end faces
                A = 2 * pi * Rb * L * 1.3 + 2 * pi * Rb ** 2
            else:                              # outrunner: stator end faces + hub bore
                A = 2 * pi * (g.R_s ** 2 - Rb ** 2) + 2 * pi * Rb * L
        self.A_cool = A
        self.R_sa = 1.0 / (c.h_conv * A)
        # rotor losses leave through the rotor's own surface
        R_out = max(g.R_m, g.R_rotor_back)
        if g.rotor_type == "outer":
            A_rot = 2 * pi * R_out * L + 2 * pi * R_out ** 2
        else:
            A_rot = 2 * pi * g.R_m * L + 2 * pi * g.R_m ** 2
        self.R_rotor = 1.0 / (max(c.h_conv, 25.0) * A_rot)      # a spinning surface is never in still air
        ms = machine.masses()
        self.C_w = ms["copper"] * CP_CU
        self.C_s = (ms["teeth"] + ms["stator_yoke"]) * CP_FE

    def solve(self, P_cu: float, P_fe: float, P_rotor: float = 0.0) -> dict:
        """Steady-state temperatures for given winding, stator-iron and rotor losses."""
        Ta = self.cfg.ambient
        # node equations: (Tw-Ts)/Rws + (Tw-Ta)/Rwa = Pcu ; (Ts-Tw)/Rws + (Ts-Ta)/Rsa = Pfe
        A = np.array([[1 / self.R_ws + 1 / self.R_wa, -1 / self.R_ws],
                      [-1 / self.R_ws, 1 / self.R_ws + 1 / self.R_sa]])
        b = np.array([P_cu + Ta / self.R_wa, P_fe + Ta / self.R_sa])
        Tw, Ts = np.linalg.solve(A, b)
        return {"T_winding": float(Tw), "T_stator": float(Ts),
                "T_magnet": float(Ta + self.cfg.magnet_coupling * (Ts - Ta) + P_rotor * self.R_rotor)}

    def time_constant(self) -> float:
        """Dominant thermal time constant [s] (lumped winding + iron to ambient)."""
        R_par = 1.0 / (1.0 / (self.R_ws + self.R_sa) + 1.0 / self.R_wa)
        return (self.C_w + self.C_s) * R_par

    def adiabatic_rise_rate(self, P_cu: float) -> float:
        """Initial winding heating rate [K/s] when all copper loss stays in the copper."""
        return P_cu / self.C_w

    def to_dict(self) -> dict:
        return {"R_winding_to_iron_K_per_W": self.R_ws, "R_winding_to_ambient_K_per_W": self.R_wa,
                "R_iron_to_ambient_K_per_W": self.R_sa, "cooling_area_m2": self.A_cool,
                "time_constant_s": self.time_constant()}


# ---------------------------------------------------------------------------
# operating points
# ---------------------------------------------------------------------------
class Performance:
    """Operating-point and map calculations for an :class:`SPMMachine`."""

    def __init__(self, machine: SPMMachine, drive: Drive | None = None, thermal: Thermal | None = None,
                 rotor: RotorConstruction | None = None):
        self.m = machine
        self.drive = drive or Drive()
        self.thermal_cfg = thermal or Thermal()
        self.rotor = rotor or RotorConstruction()
        self.losses = LossModel(machine, self.thermal_cfg, self.rotor)
        self.thermal = ThermalModel(machine, self.thermal_cfg)
        self.L = machine.inductance_star()

    # -- electrical ------------------------------------------------------------
    def _params(self, T_w, T_m):
        return self.m.resistance_star(T_w), self.L, self.m.psi_m_star(T_m)

    def voltage(self, speed_rpm, i_d, i_q, T_w=20.0, T_m=20.0):
        R, L, psi = self._params(T_w, T_m)
        we = self.m.p * speed_rpm * 2 * pi / 60
        vd = R * i_d - we * L * i_q
        vq = R * i_q + we * (L * i_d + psi)
        return vd, vq

    def _id_for_voltage(self, speed_rpm, i_q, T_w, T_m):
        """Smallest |i_d| (<= 0) that satisfies the voltage limit, or None."""
        R, L, psi = self._params(T_w, T_m)
        we = self.m.p * speed_rpm * 2 * pi / 60
        V = self.drive.v_max
        vd, vq = R * 0 - we * L * i_q, R * i_q + we * psi
        if vd * vd + vq * vq <= V * V:
            return 0.0
        if not self.drive.field_weakening:
            return None
        # |v|^2 = (R id - a)^2 + (b + we L id)^2 with a = we L iq, b = R iq + we psi
        a, b = we * L * i_q, R * i_q + we * psi
        A = R * R + (we * L) ** 2
        B = 2 * (-R * a + we * L * b)
        C = a * a + b * b - V * V
        disc = B * B - 4 * A * C
        if disc < 0:
            return None
        roots = [(-B + sqrt(disc)) / (2 * A), (-B - sqrt(disc)) / (2 * A)]
        neg = [r for r in roots if r <= 0]
        return max(neg) if neg else None

    def solve(self, speed_rpm: float, torque: float | None = None, i_q: float | None = None,
              i_d: float | None = None, T_w: float | None = None, T_m: float | None = None,
              thermal: bool = False) -> dict:
        """Solve one operating point.

        Give either the shaft ``torque`` [N m] (current is found, with field
        weakening if the voltage limit requires it) or ``i_q`` (and optional
        ``i_d``).  With ``thermal=True`` the winding and magnet temperatures
        are iterated to steady state; otherwise ``T_w``/``T_m`` are used
        (default: ambient).
        """
        amb = self.thermal_cfg.ambient
        T_w = amb if T_w is None else T_w
        T_m = amb if T_m is None else T_m
        res = None
        for _ in range(40 if thermal else 1):
            res = self._solve_fixed_T(speed_rpm, torque, i_q, i_d, T_w, T_m)
            if not thermal:
                break
            ls = res["losses_W"]
            t = self.thermal.solve(ls["copper_dc"] + ls["copper_ac"], ls["iron"],
                                   ls["magnet"] + ls["rotor_iron"])
            Tw_new = min(t["T_winding"], 600.0)
            Tm_new = min(t["T_magnet"], 400.0)
            done = abs(Tw_new - T_w) < 0.05 and abs(Tm_new - T_m) < 0.05
            T_w, T_m = 0.5 * (T_w + Tw_new), 0.5 * (T_m + Tm_new)
            if done:
                break
        res["T_winding_C"], res["T_magnet_C"] = T_w, T_m
        if thermal:
            res["T_stator_C"] = t["T_stator"]
            res["thermal_ok"] = bool(T_w <= self.thermal_cfg.T_winding_max
                                     and T_m <= self.m.magnet.T_max)
        return res

    def _solve_fixed_T(self, speed_rpm, torque, i_q, i_d, T_w, T_m) -> dict:
        m, d = self.m, self.drive
        kt = m.kt_per_amp_peak(T_m)
        w = speed_rpm * 2 * pi / 60
        feasible, limit = True, None
        if torque is not None:
            # drag torque from iron + magnet + mechanical loss; iterate (losses depend on current)
            iq, idd = torque / kt, 0.0
            for _ in range(12):
                iq_abs = abs(iq)
                ipk_ = sqrt(iq * iq + idd * idd)
                p_drag = (self.losses.iron(speed_rpm, idd, iq, T_m)
                          + self.losses.magnet(speed_rpm, ipk_, T_m)
                          + self.losses.rotor_iron(speed_rpm, ipk_, T_m)
                          + self.losses.mechanical(speed_rpm))
                t_drag = p_drag / w if w > 1e-9 else 0.0
                iq_new = (torque + t_drag) / kt
                id_new = self._id_for_voltage(speed_rpm, iq_new, T_w, T_m)
                if id_new is None:
                    feasible, limit, id_new = False, "voltage", idd
                conv = abs(iq_new - iq) < 1e-9 * max(1.0, iq_abs) and abs(id_new - idd) < 1e-9
                iq, idd = iq_new, id_new
                if conv or not feasible:
                    break
            i_q, i_d = iq, idd
        else:
            i_q = 0.0 if i_q is None else i_q
            if i_d is None:
                i_d = self._id_for_voltage(speed_rpm, i_q, T_w, T_m)
                if i_d is None:
                    feasible, limit, i_d = False, "voltage", 0.0
        i_pk = sqrt(i_d ** 2 + i_q ** 2)
        if i_pk > d.i_max * (1 + 1e-9):
            feasible, limit = False, limit or "current"
        vd, vq = self.voltage(speed_rpm, i_d, i_q, T_w, T_m)
        v_pk = sqrt(vd * vd + vq * vq)
        if v_pk > d.v_max * (1 + 1e-6):
            feasible, limit = False, limit or "voltage"
        ls = self.losses.all(speed_rpm, i_d, i_q, T_w, T_m, d.control)
        T_em = kt * i_q
        drag = (ls["iron"] + ls["magnet"] + ls["rotor_iron"] + ls["mechanical"])
        T_shaft = T_em - (drag / w if w > 1e-9 else 0.0)
        P_out = T_shaft * w
        P_in = P_out + ls["total"]
        if P_out >= 0:
            eff = P_out / P_in if P_in > 0 else 0.0
        else:
            eff = P_in / P_out if P_in < 0 else 0.0      # generating
        pf = (1.5 * (vd * i_d + vq * i_q)) / (1.5 * v_pk * i_pk) if v_pk * i_pk > 1e-12 else 1.0
        j = (i_pk / sqrt(2)) / (sqrt(3) if m._delta else 1.0) / m.wspec.parallel_paths / m.wspec.wire_area
        return {
            "speed_rpm": speed_rpm, "torque_Nm": T_shaft, "torque_em_Nm": T_em,
            "power_out_W": P_out, "power_in_W": P_in, "efficiency": eff,
            "i_d_A": i_d, "i_q_A": i_q, "i_peak_A": i_pk, "i_rms_A": i_pk / sqrt(2),
            "v_peak_phase_V": v_pk, "v_limit_V": d.v_max, "power_factor": pf,
            "frequency_Hz": m.p * abs(speed_rpm) / 60, "current_density_A_per_mm2": j * 1e-6,
            "losses_W": ls, "feasible": feasible, "limit": limit,
        }

    # -- limits ----------------------------------------------------------------
    def no_load_speed(self, T_m: float | None = None) -> float:
        """Speed [rpm] at which the back-EMF equals the voltage limit (no field weakening)."""
        T_m = self.thermal_cfg.ambient if T_m is None else T_m
        return self.drive.v_max / (self.m.p * self.m.psi_m_star(T_m)) * 60 / (2 * pi)

    def max_torque(self, speed_rpm: float, T_w: float | None = None, T_m: float | None = None) -> dict:
        """Maximum shaft torque at a speed within current and voltage limits."""
        amb = self.thermal_cfg.ambient
        T_w = amb if T_w is None else T_w
        T_m = amb if T_m is None else T_m
        R, L, psi = self._params(T_w, T_m)
        we = self.m.p * speed_rpm * 2 * pi / 60
        I, V = self.drive.i_max, self.drive.v_max
        gam = np.linspace(0, pi / 2, 721) if self.drive.field_weakening else np.array([0.0])
        mag = np.linspace(0.02, 1.0, 50)[:, None] * I
        idv, iqv = -mag * np.sin(gam)[None, :], mag * np.cos(gam)[None, :]
        vd = R * idv - we * L * iqv
        vq = R * iqv + we * (L * idv + psi)
        ok = vd ** 2 + vq ** 2 <= V * V
        if not ok.any():
            return {"speed_rpm": speed_rpm, "torque_Nm": 0.0, "feasible": False}
        iq_best = np.where(ok, iqv, -1.0)
        idx = np.unravel_index(np.argmax(iq_best), iq_best.shape)
        iq = float(iqv[idx])
        # refine id to the exact voltage-limit value for this iq
        idd = self._id_for_voltage(speed_rpm, iq, T_w, T_m)
        idd = float(idv[idx]) if idd is None else idd
        r = self._solve_fixed_T(speed_rpm, None, iq, idd, T_w, T_m)
        r["T_winding_C"], r["T_magnet_C"] = T_w, T_m
        return r

    def continuous_torque(self, speed_rpm: float) -> dict:
        """Largest shaft torque whose steady-state temperatures stay within limits."""
        from scipy.optimize import brentq
        Tmax = self.thermal_cfg.T_winding_max

        def margin(iq):
            r = self.solve(speed_rpm, i_q=iq, i_d=None, thermal=True)
            return min(Tmax - r["T_winding_C"], self.m.magnet.T_max - r["T_magnet_C"])
        hi = self.drive.i_max
        if margin(1e-6) <= 0:
            r = self.solve(speed_rpm, i_q=0.0, thermal=True)
            r["thermally_limited"] = True
            return r
        if margin(hi) >= 0:
            iq = hi
            limited = False
        else:
            iq = brentq(margin, 1e-6, hi, xtol=1e-3 * hi)
            limited = True
        r = self.solve(speed_rpm, i_q=iq, thermal=True)
        r["thermally_limited"] = limited
        return r

    # -- maps ------------------------------------------------------------------
    def torque_speed_envelope(self, speeds_rpm) -> list[dict]:
        return [self.max_torque(float(n)) for n in speeds_rpm]

    def efficiency_map(self, n_speed: int = 25, n_torque: int = 25, max_speed_rpm: float | None = None,
                       T_w: float | None = None, T_m: float | None = None) -> dict:
        """Efficiency over the torque-speed plane (NaN where infeasible)."""
        amb = self.thermal_cfg.ambient
        T_w = self.thermal_cfg.T_winding_max * 0.7 + amb * 0.3 if T_w is None else T_w
        T_m = amb + 20 if T_m is None else T_m
        n0 = self.no_load_speed(T_m)
        if max_speed_rpm is None:
            max_speed_rpm = n0 * (1.5 if self.drive.field_weakening else 1.0)
        speeds = np.linspace(max_speed_rpm / n_speed, max_speed_rpm, n_speed)
        env = np.array([self.max_torque(float(n), T_w, T_m)["torque_Nm"] for n in speeds])
        Tmax = float(np.nanmax(env)) if len(env) else 0.0
        torques = np.linspace(Tmax / n_torque, Tmax, n_torque)
        eff = np.full((n_torque, n_speed), np.nan)
        loss = np.full((n_torque, n_speed), np.nan)
        for j, n in enumerate(speeds):
            for i, T in enumerate(torques):
                if T > env[j] * (1 + 1e-9):
                    break
                r = self._solve_fixed_T(float(n), float(T), None, None, T_w, T_m)
                if r["feasible"]:
                    eff[i, j] = r["efficiency"]
                    loss[i, j] = r["losses_W"]["total"]
        k = np.unravel_index(np.nanargmax(eff), eff.shape) if np.isfinite(eff).any() else (0, 0)
        return {
            "speed_rpm": speeds.tolist(), "torque_Nm": torques.tolist(),
            "efficiency": [[None if np.isnan(x) else float(x) for x in row] for row in eff],
            "loss_W": [[None if np.isnan(x) else float(x) for x in row] for row in loss],
            "envelope_torque_Nm": env.tolist(),
            "peak_efficiency": float(np.nanmax(eff)) if np.isfinite(eff).any() else None,
            "peak_efficiency_at": {"speed_rpm": float(speeds[k[1]]), "torque_Nm": float(torques[k[0]])},
            "T_winding_C": T_w, "T_magnet_C": T_m,
        }
