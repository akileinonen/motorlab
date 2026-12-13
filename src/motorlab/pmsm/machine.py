"""Electromagnetic model of a surface-PM brushless machine (BLDC / PMSM).

Everything here is derived from two ingredients:

* the conductor distribution ``C[ph, s]`` of the winding (signed coil sides
  per phase and slot) with its spatial Fourier sums
  ``S[ph, nu] = sum_s C[ph, s] exp(-j nu theta_s)``, and
* the harmonic air-gap field of the magnets (see :mod:`motorlab.pmsm.field`).

Flux linkage
------------
A coil with its go side at theta_1 and return side at theta_2 links
``L R int_{theta_1}^{theta_2} B_r dtheta`` (teeth collect all the flux of a
slot pitch, so coil sides act at slot centres).  With
``B_r = Re sum_k B_k exp(j k (theta - alpha))`` this gives, per phase,

    psi_ph(alpha) = -(N_c / a) L R  Re sum_k  (j B_k / k) conj(S[ph, k]) exp(-j k alpha)

(minus sign: right-handed linkage, psi = L (A_go - A_return))

and the speed-normalised back-EMF  e/omega_m = d psi / d alpha.

Armature field / inductance
---------------------------
A current sheet ``K_nu cos(nu theta)`` on the stator bore of an annular gap
with iron on both sides produces ``B_r(R_s) = mu0 K_nu G_nu`` with
``G_nu = (1 + x^(2 nu)) / (1 - x^(2 nu))``, ``x = R_inner/R_outer``, which
tends to the textbook ``R/(nu g)`` for thin gaps.  The air-gap inductance is

    L_ab = (mu0 L / pi) (N_c/a)^2 sum_nu Re(S_a conj S_b) G_nu k_so(nu)^2 / nu

including every space harmonic (i.e. magnetising plus harmonic leakage).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, fields
from functools import lru_cache
from math import pi, sqrt, log

import numpy as np

from ..core.materials import (MU0, get_magnet, get_steel, rho_cu, DENSITY_CU,
                              insulated_diameter_mm)
from ..winding.layout import Winding
from .geometry import SPMGeometry
from .field import slotless_field, carter_coefficient, relative_permeance, GapField, _sinc


@dataclass
class WindingSpec:
    turns_per_coil: int
    wire_diameter: float            # bare copper diameter [m]
    strands: int = 1                # strands in hand (parallel wires per turn)
    parallel_paths: int = 1
    connection: str = "star"        # "star" | "delta"
    layers: int = 2
    coil_span: int | None = None
    slot_liner: float = 0.2e-3      # slot insulation thickness [m]
    end_extension: float = 2.0e-3   # straight overhang beyond the stack per end [m]
    insulation_grade: int = 2

    def __post_init__(self):
        if self.connection not in ("star", "delta"):
            raise ValueError("connection must be 'star' or 'delta'")
        if self.turns_per_coil < 1 or self.strands < 1 or self.parallel_paths < 1:
            raise ValueError("turns, strands and parallel paths must be >= 1")

    @property
    def wire_area(self) -> float:
        return self.strands * pi * self.wire_diameter ** 2 / 4

    @property
    def insulated_diameter(self) -> float:
        return 1e-3 * insulated_diameter_mm(self.wire_diameter * 1e3, self.insulation_grade)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "WindingSpec":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown winding fields: {sorted(unknown)}")
        return cls(**d)


class SPMMachine:
    """Surface-PM machine: geometry + winding + materials -> circuit parameters."""

    machine_type = "spm"
    # share of the excess tip flux that behaves as if the tip were air; calibrated
    # against nonlinear FEM over 11 geometries (see docs/VALIDATION.md)
    TIP_TRANSPARENCY = 0.6

    def __init__(self, geometry: SPMGeometry, winding: WindingSpec, magnet="N42",
                 steel="M270-35A", rotor_steel="MildSteel", n_harm: int = 40,
                 saturation: bool = True):
        self.geom = geometry
        self.wspec = winding
        self.magnet = get_magnet(magnet)
        self.steel = get_steel(steel)
        self.rotor_steel = get_steel(rotor_steel)
        self.n_harm = n_harm
        self.saturation = saturation
        self._sat_cache: dict = {}
        self._tip_cache: dict = {}
        self.winding = Winding(geometry.slots, geometry.poles, layers=winding.layers,
                               coil_span=winding.coil_span)
        if winding.parallel_paths not in self.winding.valid_parallel_paths():
            raise ValueError(
                f"parallel_paths={winding.parallel_paths} is not valid for this winding; "
                f"choose from {self.winding.valid_parallel_paths()}")
        self._field_cache: dict = {}

    # ------------------------------------------------------------------
    # basic numbers
    # ------------------------------------------------------------------
    @property
    def p(self) -> int:
        return self.geom.p

    @property
    def turns_eff(self) -> float:
        """Effective turns per coil seen from the terminals, N_c / a."""
        return self.wspec.turns_per_coil / self.wspec.parallel_paths

    @property
    def series_turns_per_phase(self) -> float:
        return self.winding.coils_per_phase * self.turns_eff

    @property
    def g_eff(self) -> float:
        """Magnetic gap including the magnet: g + h_m / mu_r."""
        return self.geom.airgap + self.geom.magnet_thickness / self.magnet.mu_r

    @property
    def carter(self) -> float:
        g = self.geom
        return carter_coefficient(g.slot_pitch_gap, g.slot_opening, self.g_eff)

    @property
    def R_s_eff(self) -> float:
        """Stator surface radius of the equivalent slotless machine."""
        g = self.geom
        g_e = g.airgap + (self.carter - 1.0) * self.g_eff
        return g.R_m + g.sgn * g_e

    # ------------------------------------------------------------------
    # open-circuit field and flux linkage
    # ------------------------------------------------------------------
    def tip_saturation(self, T_magnet: float = 20.0) -> dict:
        """Effective slot opening when thin tooth tips saturate.

        Each tip overhang must carry the gap flux arriving over its own length
        plus half the slot opening (fringing): phi_need = B_gap (overhang + b_o/2).
        It can carry at most phi_cap = B_sat * tip height.  The excess flux
        finds the tip magnetically transparent, i.e. the slot opening looks
        wider by (phi_need - phi_cap) / B_gap on each side.  The widened
        opening enters Carter's coefficient.  B_sat is taken where the steel
        needs H = 30 kA/m (about 2.0 T for silicon steel).
        """
        key = round(T_magnet, 3)
        if key in self._tip_cache:
            return self._tip_cache[key]
        g = self.geom
        res = {"slot_opening_eff": g.slot_opening, "tip_flux_ratio": 0.0, "carter": self.carter}
        if self.saturation:
            f0 = slotless_field(self.R_s_eff, g.R_m, g.R_r, g.p, self.magnet.Br(T_magnet),
                                self.magnet.mu_r, g.magnet_arc_ratio, g.magnetization, 15)
            th = np.linspace(0, 0.5 * g.magnet_arc_ratio * pi / g.poles, 21)
            Bg = float(np.mean(np.cos(np.outer(th, f0.k)) @ f0.Br(self.R_s_eff)))
            span = g.slot_pitch_gap - g.slot_opening
            overhang = max(0.5 * (span - g.tooth_width), 0.0)
            Bt_, Ht_ = self.steel._bh_arrays()
            B_sat = float(np.interp(3.0e4, Ht_, Bt_))
            need = Bg * (overhang + 0.5 * g.slot_opening)
            cap = B_sat * g.tooth_tip_height
            res["tip_flux_ratio"] = need / cap
            if overhang > 0 and need > cap:
                w_ex = min(self.TIP_TRANSPARENCY * (need - cap) / Bg, overhang)
                b_eff = g.slot_opening + 2 * w_ex
                res["slot_opening_eff"] = b_eff
                res["carter"] = carter_coefficient(g.slot_pitch_gap, b_eff, self.g_eff)
        self._tip_cache[key] = res
        return res

    def field(self, T_magnet: float = 20.0) -> GapField:
        """Open-circuit field of the equivalent slotless machine (Carter-corrected bore)."""
        key = round(T_magnet, 3)
        if key not in self._field_cache:
            g = self.geom
            kc = self.tip_saturation(T_magnet)["carter"]
            R_eff = g.R_m + g.sgn * (g.airgap + (kc - 1.0) * self.g_eff)
            self._field_cache[key] = slotless_field(
                R_eff, g.R_m, g.R_r, g.p, self.magnet.Br(T_magnet),
                self.magnet.mu_r, g.magnet_arc_ratio, g.magnetization, self.n_harm)
        return self._field_cache[key]

    def _skew_factor(self, k: np.ndarray) -> np.ndarray:
        return _sinc(k * np.deg2rad(self.geom.skew_deg) / 2.0)

    def _RB(self, T_magnet: float, saturated: bool = True):
        """(k, R*B_k) on the effective stator surface, skew and saturation included."""
        f = self.field(T_magnet)
        s = self.saturation_factor(T_magnet) if (saturated and self.saturation) else 1.0
        return f.k, s * f.R_s * f.Br(f.R_s) * self._skew_factor(f.k)

    def _yoke_flux_per_length(self, T_magnet: float):
        """Peak flux per metre of stack carried by (stator yoke, rotor yoke), linear iron.

        The stator yoke carries half the flux that crosses the bore per pole;
        the rotor yoke carries half the flux leaving the rotor iron surface,
        which additionally contains the magnet-to-magnet leakage.
        """
        g = self.geom
        f = self.field(T_magnet)
        th = np.linspace(0, pi / g.p, 181)
        Fs = np.sin(np.outer(th, f.k)) @ (f.R_s * f.Br(f.R_s) / f.k)
        Fr = np.sin(np.outer(th, f.k)) @ (g.R_r * f.Br_magnet(g.R_r) / f.k)
        return float(np.abs(Fs).max()), float(np.abs(Fr).max())

    def _linear_iron_B(self, T_magnet: float):
        """Peak tooth / stator-yoke / rotor-yoke B [T] with infinitely permeable iron."""
        g = self.geom
        f = self.field(T_magnet)
        k, RB = f.k, f.R_s * f.Br(f.R_s)
        alpha = np.linspace(0, 2 * pi / g.p, 360, endpoint=False)
        F0 = np.sin(np.outer(-alpha, k)) @ (RB / k)
        F1 = np.sin(np.outer(g.slot_pitch_angle - alpha, k)) @ (RB / k)
        ys, yr = self._yoke_flux_per_length(T_magnet)
        return (np.abs(F1 - F0).max() / (g.tooth_width * self.steel.stacking),
                ys / (g.stator_yoke * self.steel.stacking),
                yr / (g.rotor_yoke * self.rotor_steel.stacking))

    def saturation_factor(self, T_magnet: float = 20.0) -> float:
        """Flux reduction factor s <= 1 from the MMF drop in teeth and yokes.

        One-loop magnetic circuit per pole: the magnet MMF that drives the
        flux through gap + magnet with ideal iron (F_gap) must also cover the
        iron MMF drop when the iron is real:

            s + F_iron(s B_lin) / F_gap = 1
            F_iron = H_tooth l_tooth + 2/3 (H_sy l_sy + H_ry l_ry)

        with yoke path lengths of half a pole pitch (2/3: the yoke flux varies
        along the path).  Tooth-tip saturation is handled separately in
        :meth:`tip_saturation`.
        """
        key = round(T_magnet, 3)
        if key in self._sat_cache:
            return self._sat_cache[key]
        from scipy.optimize import brentq
        g = self.geom
        Bt, Bsy, Bry = self._linear_iron_B(T_magnet)
        f = self.field(T_magnet)
        th = np.linspace(0, 0.5 * g.magnet_arc_ratio * pi / g.poles, 31)
        Bg = float(np.mean(np.cos(np.outer(th, f.k)) @ f.Br(f.R_s)))
        kc = self.tip_saturation(T_magnet)["carter"]
        F_gap = Bg * (kc * g.airgap + g.magnet_thickness / self.magnet.mu_r) / MU0
        l_t = g.slot_depth + g.tooth_tip_height
        l_sy = pi * abs(g.R_slot_bottom + g.sgn * g.stator_yoke / 2) / g.poles
        l_ry = pi * abs(g.R_r - g.sgn * g.rotor_yoke / 2) / g.poles

        def resid(s):
            Fi = (float(self.steel.H_of_B(s * Bt)) * l_t
                  + 2 / 3 * float(self.steel.H_of_B(s * Bsy)) * l_sy
                  + 2 / 3 * float(self.rotor_steel.H_of_B(s * Bry)) * l_ry)
            return s + Fi / F_gap - 1.0
        s = brentq(resid, 1e-3, 1.0) if resid(1.0) > 0 else 1.0
        self._sat_cache[key] = s
        return s

    def _slotted_psi_reference(self):
        """Exact slotted open-circuit flux linkage at 20 C (ideal iron), as harmonics.

        The subdomain model gives psi_ph(alpha) over one electrical period; an
        FFT turns it into coefficients for the odd harmonics k = n p.
        """
        if "_psi_ref" not in self.__dict__:
            N = 256
            alpha = 2 * pi * np.arange(N) / (N * self.p)
            psi = self.subdomain(20.0).flux_linkage(alpha)                 # (3, N)
            H = np.fft.fft(psi, axis=1)
            n = 2 * np.arange(min(self.n_harm, N // 4)) + 1
            self.__dict__["_psi_ref"] = (n * self.p, 2.0 * np.conj(H[:, n]) / N)
        return self.__dict__["_psi_ref"]

    def _tip_flux_ratio(self, T_magnet: float) -> float:
        """Flux ratio caused by the widened effective slot opening (tip saturation)."""
        kc = self.tip_saturation(T_magnet)["carter"]
        if kc == self.carter:
            return 1.0
        g = self.geom
        B = []
        for c in (self.carter, kc):
            R = g.R_m + g.sgn * (g.airgap + (c - 1.0) * self.g_eff)
            f = slotless_field(R, g.R_m, g.R_r, g.p, 1.0, self.magnet.mu_r,
                               g.magnet_arc_ratio, g.magnetization, 1)
            B.append(abs(R * f.Br(R)[0]))
        return B[1] / B[0]

    def psi_coefficients(self, T_magnet: float = 20.0):
        """Complex coefficients Psi[ph, i]: psi_ph(alpha) = Re sum_i Psi exp(-j k_i alpha).

        Slotting is exact (subdomain model, ideal iron, solved once at 20 C).
        The field is linear in the remanence, so other temperatures scale with
        Br(T)/Br(20); tip saturation and the iron MMF drop enter as scalar flux
        factors, skew as the usual per-harmonic factor.
        """
        key = round(T_magnet, 3)
        cache = self.__dict__.setdefault("_psi_cache", {})
        if key not in cache:
            k, Psi = self._slotted_psi_reference()
            scale = self.magnet.Br(T_magnet) / self.magnet.Br(20.0)
            if self.saturation:
                scale *= self.saturation_factor(T_magnet) * self._tip_flux_ratio(T_magnet)
            cache[key] = (k, Psi * scale * self._skew_factor(k))
        return cache[key]

    def psi_coefficients_carter(self, T_magnet: float = 20.0):
        """Same as :meth:`psi_coefficients` but from the Carter-corrected slotless field.

            psi_ph = -(N_c/a) L R Re sum_k (j B_k / k) conj(S[ph, k]) exp(-j k alpha)

        Kept as a cross-check; it is 0-4 % low depending on the slot/pole combination.
        """
        k, RB = self._RB(T_magnet)
        S = self.winding.harmonic_sum(k)                     # (3, n)
        Psi = -self.turns_eff * self.geom.stack_length * (1j * RB / k) * np.conj(S)
        return k, Psi

    def flux_linkage(self, alpha, T_magnet: float = 20.0) -> np.ndarray:
        """Phase flux linkages [Wb], shape (3, len(alpha)), rotor angle alpha [rad mech]."""
        k, Psi = self.psi_coefficients(T_magnet)
        E = np.exp(-1j * np.outer(k, np.atleast_1d(alpha)))
        return (Psi @ E).real

    def dpsi_dalpha(self, alpha, T_magnet: float = 20.0) -> np.ndarray:
        """Speed-normalised phase back-EMF e/omega_m [V s/rad], shape (3, n)."""
        k, Psi = self.psi_coefficients(T_magnet)
        E = np.exp(-1j * np.outer(k, np.atleast_1d(alpha)))
        return ((Psi * (-1j * k)) @ E).real

    def psi_m(self, T_magnet: float = 20.0) -> float:
        """Peak fundamental PM flux linkage per phase winding [Wb]."""
        _, Psi = self.psi_coefficients(T_magnet)
        return float(abs(Psi[0, 0]))

    def d_axis_angle(self, T_magnet: float = 20.0) -> float:
        """Rotor angle alpha_0 [rad mech] at which the d-axis aligns with phase A.

        Electrical angle: theta_e = p (alpha - alpha_0); psi_a1 = psi_m cos(theta_e).
        """
        _, Psi = self.psi_coefficients(T_magnet)
        return float(np.angle(Psi[0, 0]) / self.p)

    def emf_harmonics(self, T_magnet: float = 20.0) -> dict:
        """Phase and line-line back-EMF harmonics relative to the fundamental."""
        k, Psi = self.psi_coefficients(T_magnet)
        e = np.abs(Psi[0]) * k
        n = (k // self.p).astype(int)
        ll = np.where(n % 3 == 0, 0.0, e * sqrt(3))
        return {
            "order": n.tolist(),
            "phase_rel": (e / e[0]).tolist(),
            "line_rel": (ll / ll[0]).tolist(),
            "thd_phase": float(sqrt(np.sum(e[1:] ** 2)) / e[0]),
            "thd_line": float(sqrt(np.sum(ll[1:] ** 2)) / ll[0]),
        }

    # ------------------------------------------------------------------
    # terminal constants (equivalent star)
    # ------------------------------------------------------------------
    @property
    def _delta(self) -> bool:
        return self.wspec.connection == "delta"

    def psi_m_star(self, T_magnet: float = 20.0) -> float:
        """PM flux linkage of the equivalent star-connected machine [Wb]."""
        return self.psi_m(T_magnet) / (sqrt(3) if self._delta else 1.0)

    def ke_line_peak(self, T_magnet: float = 20.0) -> float:
        """Peak line-line back-EMF constant (fundamental) [V s/rad mech]."""
        return sqrt(3) * self.p * self.psi_m_star(T_magnet)

    def kv_rpm_per_volt(self, T_magnet: float = 20.0) -> float:
        """Hobby-style Kv: rpm per volt of peak line-line back-EMF."""
        return 60.0 / (2 * pi * self.ke_line_peak(T_magnet))

    def kt_per_amp_peak(self, T_magnet: float = 20.0) -> float:
        """Torque constant for sinusoidal drive [N m per A peak line current]."""
        return 1.5 * self.p * self.psi_m_star(T_magnet)

    # ------------------------------------------------------------------
    # winding geometry, resistance, fill
    # ------------------------------------------------------------------
    @property
    def coil_width(self) -> float:
        """Mean width of a coil (distance between its two sides) [m]."""
        g = self.geom
        if self.winding.is_concentrated:
            share = 0.5 if self.wspec.layers == 2 else 1.0
            return g.tooth_width + share * g.slot_width_mean
        return self.winding.coil_span * 2 * pi * g.R_slot_mid / g.slots

    @property
    def end_turn_length(self) -> float:
        """Length of one end turn [m]: semicircle over the coil width + overhang."""
        return 0.5 * pi * self.coil_width + 2 * self.wspec.end_extension

    @property
    def mean_turn_length(self) -> float:
        return 2 * self.geom.stack_length + 2 * self.end_turn_length

    def phase_resistance(self, T: float = 20.0) -> float:
        """DC resistance of one phase winding [ohm] at copper temperature T [C]."""
        w = self.wspec
        n_series = self.winding.coils_per_phase / w.parallel_paths * w.turns_per_coil
        r_path = rho_cu(T) * n_series * self.mean_turn_length / w.wire_area
        return r_path / w.parallel_paths

    def resistance_star(self, T: float = 20.0) -> float:
        """Per-phase resistance of the equivalent star machine [ohm]."""
        return self.phase_resistance(T) / (3.0 if self._delta else 1.0)

    @property
    def conductors_per_slot(self) -> int:
        return self.wspec.layers * self.wspec.turns_per_coil

    @property
    def slot_liner_area(self) -> float:
        g = self.geom
        perim = 2 * g.slot_depth + g.slot_width_top + g.slot_width_bottom
        extra = g.slot_width_mean * self.wspec.slot_liner if self.wspec.layers == 2 else 0.0
        return perim * self.wspec.slot_liner + extra

    @property
    def copper_fill(self) -> float:
        """Bare copper area / gross slot area."""
        return self.conductors_per_slot * self.wspec.wire_area / self.geom.slot_area

    @property
    def insulated_fill(self) -> float:
        """Insulated wire area / slot area left after the liner.  ~0.6 is a hand-winding limit."""
        d = self.wspec.insulated_diameter
        a = self.conductors_per_slot * self.wspec.strands * pi * d * d / 4
        return a / max(self.geom.slot_area - self.slot_liner_area, 1e-12)

    @property
    def copper_mass(self) -> float:
        w = self.wspec
        length = len(self.winding.coils) * w.turns_per_coil * self.mean_turn_length
        return DENSITY_CU * length * w.wire_area

    def masses(self) -> dict:
        v = self.geom.volumes()
        st = self.steel
        m = {
            "teeth": v["teeth"] * st.density * st.stacking,
            "stator_yoke": v["stator_yoke"] * st.density * st.stacking,
            "rotor_yoke": v["rotor_yoke"] * self.rotor_steel.density,
            "magnets": v["magnets"] * self.magnet.density,
            "copper": self.copper_mass,
        }
        m["active_total"] = sum(m.values())
        return m

    def rotor_inertia(self) -> float:
        """Rotor moment of inertia (magnets + yoke) [kg m^2]."""
        g = self.geom
        L = g.stack_length

        def ring(r1, r2, rho):
            r1, r2 = sorted((r1, r2))
            return 0.5 * pi * rho * L * (r2 ** 4 - r1 ** 4)
        J = ring(g.R_r, g.R_rotor_back, self.rotor_steel.density)
        J += g.magnet_arc_ratio * ring(g.R_m, g.R_r, self.magnet.density)
        return J

    # ------------------------------------------------------------------
    # inductance
    # ------------------------------------------------------------------
    def _gap_function(self, nu: np.ndarray) -> np.ndarray:
        """G_nu for the armature field (magnet treated as mu_r thick air)."""
        Rs = self.geom.R_s
        gap = self.carter * self.geom.airgap + self.geom.magnet_thickness / self.magnet.mu_r
        Rr = Rs - self.geom.sgn * gap
        x = min(Rs, Rr) / max(Rs, Rr)
        x2 = x ** (2.0 * nu)
        return (1 + x2) / (1 - x2)

    def _slot_opening_factor(self, nu: np.ndarray) -> np.ndarray:
        return _sinc(nu * self.geom.slot_opening / (2 * self.geom.R_s))

    def inductances(self) -> dict:
        """Phase inductance components [H] (per phase winding, as wound)."""
        g = self.geom
        L = g.stack_length
        Nt = self.turns_eff
        C = self.winding.conductor_matrix()
        nu = np.arange(1, 40 * g.slots + 1)
        S = self.winding.harmonic_sum(nu)
        w = self._gap_function(nu) * self._slot_opening_factor(nu) ** 2 / nu
        k = MU0 * L / pi * Nt ** 2
        L_gap_self = k * float(np.sum(np.abs(S[0]) ** 2 * w))
        L_gap_mut = k * float(np.sum((S[0] * np.conj(S[1])).real * w))
        ip = self.p - 1
        L_gap_fund = 1.5 * k * float(np.abs(S[0, ip]) ** 2 * w[ip])
        # slot leakage: classic permeance of a rectangular slot + tooth-tip region
        lam = self.slot_permeance()
        ks = MU0 * L * lam * Nt ** 2
        L_slot_self = ks * float(np.sum(C[0] * C[0]))
        L_slot_mut = ks * float(np.sum(C[0] * C[1]))
        # end winding: each coil's two end turns ~ one circular loop of diameter coil_width
        D = self.coil_width
        a_side = g.slot_area / self.wspec.layers
        r_b = sqrt(a_side / pi)
        loop = MU0 * (D / 2) * max(log(8 * (D / 2) / r_b) - 2.0, 0.25)
        L_end = 0.5 * loop * self.wspec.turns_per_coil ** 2 * self.winding.coils_per_phase \
            / self.wspec.parallel_paths ** 2
        L_self = L_gap_self + L_slot_self + L_end
        M = L_gap_mut + L_slot_mut
        Ls = L_self - M
        return {
            "L_self": L_self, "M_mutual": M, "L_sync": Ls,
            "L_gap_fundamental": L_gap_fund,
            "L_gap_total_sync": L_gap_self - L_gap_mut,
            "L_slot_sync": L_slot_self - L_slot_mut,
            "L_end": L_end,
        }

    def slot_permeance(self) -> float:
        """Specific slot-leakage permeance lambda (L_slot = mu0 L lambda n^2).

        Trapezoidal slot uniformly filled with current: the cross-slot field at
        height y (from the slot bottom) is mu0 I(y)/w(y) with I(y) the current
        below y, so  lambda = int_0^d (A(y)/A)^2 / w(y) dy, which reduces to
        the textbook d/(3 w) for a rectangular slot.  The tooth-tip region
        adds h_tip / b_o.
        """
        g = self.geom
        y = np.linspace(0.0, g.slot_depth, 401)
        w = g.slot_width_bottom + (g.slot_width_top - g.slot_width_bottom) * y / g.slot_depth
        dy = y[1] - y[0]
        A = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * dy)])
        f = (A / A[-1]) ** 2 / w
        lam_body = float(np.sum(0.5 * (f[1:] + f[:-1])) * dy)
        return lam_body + g.tooth_tip_height / g.slot_opening

    def inductance_star(self) -> float:
        """Synchronous inductance Ld = Lq of the equivalent star machine [H]."""
        return self.inductances()["L_sync"] / (3.0 if self._delta else 1.0)

    # ------------------------------------------------------------------
    # flux densities in the iron (open circuit)
    # ------------------------------------------------------------------
    def iron_flux_densities(self, T_magnet: float = 20.0, n_pos: int = 720) -> dict:
        """Peak tooth / yoke flux densities from the open-circuit field."""
        g = self.geom
        k, RB = self._RB(T_magnet)
        alpha = np.linspace(0, 2 * pi / g.p, n_pos, endpoint=False)
        # F(theta - alpha) = R int B dtheta = sum (R B_k / k) sin(k (theta - alpha))  [Wb/m]
        th0, th1 = 0.0, g.slot_pitch_angle
        F0 = np.sin(np.outer(th0 - alpha, k)) @ (RB / k)
        F1 = np.sin(np.outer(th1 - alpha, k)) @ (RB / k)
        tooth_flux = F1 - F0                                    # per metre of stack
        yoke_flux = np.abs(F0).max()
        sat0 = self.saturation_factor(T_magnet) if self.saturation else 1.0
        B_tooth = np.abs(tooth_flux).max() / (g.tooth_width * self.steel.stacking)
        B_sy = yoke_flux / (g.stator_yoke * self.steel.stacking)
        B_ry = sat0 * self._yoke_flux_per_length(T_magnet)[1] / (g.rotor_yoke * self.rotor_steel.stacking)
        f = self.field(T_magnet)
        sat = self.saturation_factor(T_magnet) if self.saturation else 1.0
        th = np.linspace(-pi / g.poles, pi / g.poles, 181)
        B_gap = sat * f.waveform(f.R_s, th)
        half_arc = g.magnet_arc_ratio * pi / g.poles
        return {
            "saturation_factor": float(sat),
            "B_tooth": float(B_tooth), "B_stator_yoke": float(B_sy), "B_rotor_yoke": float(B_ry),
            "B_gap_fund": float(sat * abs(f.Br(f.R_s)[0])),
            "slot_opening_effective": float(self.tip_saturation(T_magnet)["slot_opening_eff"]),
            "B_gap_mean_over_magnet": float(np.mean(B_gap[np.abs(th) <= half_arc])),
            "flux_per_pole": float(2 * yoke_flux * g.stack_length),
        }

    def armature_gap_flux_density(self, i_peak: float) -> float:
        """Peak fundamental air-gap flux density produced by the stator current [T]."""
        S = self.winding.harmonic_sum(self.p)
        K = 1.5 * abs(S[0]) * self.turns_eff * i_peak / (pi * self.geom.R_s)
        if self._delta:
            K /= sqrt(3)
        return float(MU0 * K * self._gap_function(np.array([float(self.p)]))[0])

    # ------------------------------------------------------------------
    # demagnetisation
    # ------------------------------------------------------------------
    def armature_field_peak(self, i_peak: float, r: float | None = None) -> float:
        """Peak radial flux density of the armature field at radius r [T], all space harmonics.

        Tooth-coil windings have strong sub- and super-harmonics, so the peak
        is well above the working-harmonic amplitude.  The field of harmonic
        nu at radius r follows from the bore value by
        (R_s/r) [(r/R_r)^nu + (r/R_r)^-nu] / [(R_s/R_r)^nu + (R_s/R_r)^-nu].
        The maximum is taken over position and over the current phase angle.
        """
        g = self.geom
        r = 0.5 * (g.R_m + g.R_r) if r is None else r
        nu = np.arange(1, 12 * g.slots + 1)
        S = self.winding.harmonic_sum(nu)
        Gn = self._gap_function(nu.astype(float)) * self._slot_opening_factor(nu)
        Rr_eff = g.R_s - g.sgn * (self.carter * g.airgap + g.magnet_thickness / self.magnet.mu_r)
        x, xs = r / Rr_eff, g.R_s / Rr_eff
        lx, lxs = np.log(x), np.log(xs)
        # ratio of cosh(nu ln x) / cosh(nu ln xs), overflow-safe
        decay = (g.R_s / r) * np.exp(nu * (abs(lx) - abs(lxs))) * (1 + np.exp(-2 * nu * abs(lx))) \
            / (1 + np.exp(-2 * nu * abs(lxs)))
        i_ph = i_peak / (sqrt(3) if self._delta else 1.0)
        amp = MU0 * self.turns_eff / (pi * g.R_s) * Gn * decay
        theta = np.linspace(0, 2 * pi, 2048, endpoint=False)
        E = np.exp(1j * np.outer(theta, nu))
        peak = 0.0
        for wt in np.linspace(0, pi, 24, endpoint=False):
            cur = i_ph * np.cos(wt - 2 * pi * np.arange(3) / 3)
            # A_nu is in phase with the current sheet and B_r = (1/r) dA/dtheta, hence the factor j
            B = (E @ (1j * amp * (cur @ S))).real
            peak = max(peak, float(np.abs(B).max()))
        return peak

    def demag_check(self, i_peak: float, T_magnet: float) -> dict:
        """Worst-case magnet flux density with the armature field opposing.

        Minimum open-circuit flux density at mid magnet thickness (central
        85 % of the pole arc; magnet corners see lower values and are usually
        allowed to demagnetise slightly) minus the peak armature field at the
        same radius including all space harmonics, assuming the worst
        alignment (as in a fault).  Compare with the knee of the B-H curve at
        temperature.
        """
        g = self.geom
        f = self.field(T_magnet)
        th = np.linspace(0, 0.85 * g.magnet_arc_ratio * pi / g.poles, 61)
        r_mid = 0.5 * (g.R_m + g.R_r)
        Bm = np.cos(np.outer(th, f.k)) @ f.Br_magnet(r_mid)
        B_oc_min = float(Bm.min())
        B_arm = self.armature_field_peak(i_peak, r_mid)
        B_min = B_oc_min - B_arm
        knee = self.magnet.B_knee(T_magnet)
        return {"B_magnet_min": B_min, "B_magnet_open_circuit_min": B_oc_min,
                "B_armature": B_arm, "B_armature_fundamental": self.armature_gap_flux_density(i_peak),
                "B_knee": knee, "margin_T": B_min - knee, "safe": bool(B_min > knee)}

    # ------------------------------------------------------------------
    # torque waveforms
    # ------------------------------------------------------------------
    def phase_currents(self, alpha, i_peak: float, mode: str = "sine",
                       gamma_deg: float = 0.0, T_magnet: float = 20.0) -> np.ndarray:
        """Phase-winding currents [A] versus rotor angle.

        mode "sine":  i = I cos(theta_e + 90deg + gamma)  (gamma > 0 = field weakening)
        mode "six_step": ideal 120-degree square currents centred on the back-EMF.
        ``i_peak`` is the phase-winding current amplitude.
        """
        th_e = self.p * (np.atleast_1d(alpha) - self.d_axis_angle(T_magnet))
        ph = np.array([0.0, -2 * pi / 3, 2 * pi / 3])[:, None]
        x = th_e[None, :] + ph + np.deg2rad(gamma_deg)
        if mode == "sine":
            return -i_peak * np.sin(x)
        if mode == "six_step":
            # 60-degree sectors starting at x_a = 30 deg; phase A is negative in
            # sectors 0-1 and positive in 3-4 (it follows -sin(x_a)); B and C
            # use the same table shifted by two sectors.
            j = np.floor(((th_e + np.deg2rad(gamma_deg) - pi / 6) % (2 * pi)) / (pi / 3)).astype(int) % 6
            table = np.array([-1, -1, 0, 1, 1, 0])
            return i_peak * np.stack([table[j], table[(j - 2) % 6], table[(j + 2) % 6]])
        raise ValueError("mode must be 'sine' or 'six_step'")

    def torque_waveform(self, i_peak: float, mode: str = "sine", gamma_deg: float = 0.0,
                        T_magnet: float = 20.0, n_pos: int = 720, with_cogging: bool = True) -> dict:
        """Electromagnetic torque over one electrical period.

        ``i_peak`` is the peak *line* current for the equivalent star machine.
        """
        alpha = np.linspace(0, 2 * pi / self.p, n_pos, endpoint=False)
        i_ph = i_peak / (sqrt(3) if self._delta else 1.0)
        i = self.phase_currents(alpha, i_ph, mode, gamma_deg, T_magnet)
        dpsi = self.dpsi_dalpha(alpha, T_magnet)
        T = np.sum(i * dpsi, axis=0)
        cog = self.cogging_torque(alpha, T_magnet) if with_cogging else np.zeros_like(alpha)
        Tt = T + cog
        mean = float(Tt.mean())
        return {
            "alpha": alpha, "torque": Tt, "cogging": cog,
            "mean": mean,
            "ripple_pp": float(np.ptp(Tt)),
            "ripple_pct": float(100 * np.ptp(Tt) / abs(mean)) if abs(mean) > 1e-12 else float("nan"),
        }

    # ------------------------------------------------------------------
    # cogging (analytical estimate)
    # ------------------------------------------------------------------
    def subdomain(self, T_magnet: float = 20.0):
        """Exact slotted-field model (ideal iron), cached per magnet temperature."""
        from .subdomain import SubdomainModel
        key = round(T_magnet, 3)
        cache = self.__dict__.setdefault("_sd_cache", {})
        if key not in cache:
            cache[key] = SubdomainModel(self, T_magnet)
        return cache[key]

    def cogging_torque(self, alpha, T_magnet: float = 20.0, method: str = "subdomain") -> np.ndarray:
        """Cogging torque [N m] at rotor angle(s) alpha.

        method "subdomain" (default): exact 2-D solution for infinitely
        permeable iron (see :mod:`motorlab.pmsm.subdomain`); within a few
        percent of linear FEM.  Saturation is *not* included and can change
        cogging by a factor of 2-4 in either direction in heavily loaded
        designs - confirm those with nonlinear FEM.

        method "energy": fast co-energy estimate with a conformal-map
        permeance, order of magnitude only (kept for reference).
        """
        a = np.atleast_1d(np.asarray(alpha, float))
        if method == "subdomain":
            NL = self.winding.cogging_periods_per_rev
            cg = self._cogging_period(T_magnet)
            # periodic interpolation by Fourier series over one cogging period
            h = np.fft.rfft(cg) / len(cg)
            n = np.arange(len(h))
            w = np.where(n == 0, 1.0, 2.0)
            w[-1] = 1.0 if len(cg) % 2 == 0 else 2.0
            return (w * h * np.exp(1j * np.outer(a, n * NL))).real.sum(axis=1)
        if method == "energy":
            return self._cogging_energy(a, T_magnet)
        raise ValueError("method must be 'subdomain' or 'energy'")

    def _cogging_period(self, T_magnet: float) -> np.ndarray:
        key = round(T_magnet, 3)
        cache = self.__dict__.setdefault("_cogp_cache", {})
        if key not in cache:
            cache[key] = self.subdomain(T_magnet).cogging(48)["torque"]
        return cache[key]

    def _cogging_energy(self, alpha, T_magnet: float = 20.0, n_theta: int = 0,
                        n_layers: int = 6) -> np.ndarray:
        """Co-energy cogging estimate:

            W'(alpha) = L / (2 mu0) * int int B_sl^2(r, theta - alpha) lambda(r, theta) r dr dtheta
            T_cog = + dW'/dalpha

        B_sl is the slotless radial field, lambda the conformal-map relative
        permeance (first power: B_sl^2 lambda = mu0^2 F^2 / (g0 g(theta)) for a
        fixed MMF F).  Right period and sign, amplitude 1.4-4x too high.
        """
        key = (round(T_magnet, 3), n_theta, n_layers)
        cache = getattr(self, "_cog_cache", {})
        if key not in cache:
            cache[key] = self._cogging_coefficients(T_magnet, n_theta, n_layers)
            self._cog_cache = cache
        m, coef = cache[key]
        a = np.atleast_1d(alpha)
        # W' = Re sum coef_m exp(j m alpha)  ->  T = Re sum j m coef_m exp(j m alpha)
        return ((1j * m * coef)[None, :] * np.exp(1j * np.outer(a, m))).real.sum(axis=1)

    def _cogging_coefficients(self, T_magnet, n_theta, n_layers):
        g = self.geom
        NL = self.winding.cogging_periods_per_rev
        n_theta = n_theta or int(max(4096, 32 * NL))
        n_theta = 1 << int(np.ceil(np.log2(n_theta)))
        theta = 2 * pi * np.arange(n_theta) / n_theta
        f = slotless_field(g.R_s, g.R_m, g.R_r, g.p, self.magnet.Br(T_magnet), self.magnet.mu_r,
                           g.magnet_arc_ratio, g.magnetization, self.n_harm)
        sat = 1.0
        m = np.arange(NL, min(n_theta // 2, 8 * NL + 1), NL)
        coef = np.zeros(len(m), complex)
        # midpoint rule over radial shells between rotor iron and bore
        edges = np.linspace(min(g.R_r, g.R_s), max(g.R_r, g.R_s), n_layers + 1)
        for r0, r1 in zip(edges[:-1], edges[1:]):
            r = 0.5 * (r0 + r1)
            in_gap = (r - g.R_m) * g.sgn > 0
            if in_gap:
                B = f.waveform(r, theta)
            else:
                B = np.cos(np.outer(theta, f.k)) @ f.Br_magnet(r)
            # distance from the smooth surface in the equivalent gap g' = g + h_m/mu_r
            if in_gap:
                y = g.magnet_thickness / self.magnet.mu_r + abs(r - g.R_m)
            else:
                y = abs(r - g.R_r) / self.magnet.mu_r
            lam = relative_permeance(theta, g.slots, g.R_s, g.slot_opening, self.g_eff, y)
            Bh = np.fft.rfft((sat * B) ** 2) / n_theta
            Lh = np.fft.rfft(lam) / n_theta
            # int B2(theta-alpha) lam(theta) dtheta = 2 pi [.. + 2 Re sum_m conj(Bh_m) Lh_m e^{j m alpha}]
            coef += 4 * pi * np.conj(Bh[m]) * Lh[m] * r * (r1 - r0)
        coef *= g.stack_length / (2 * MU0)
        coef *= _sinc(m * np.deg2rad(g.skew_deg) / 2.0)
        return m, coef

    def cogging_peak(self, T_magnet: float = 20.0, method: str = "subdomain") -> float:
        NL = self.winding.cogging_periods_per_rev
        a = np.linspace(0, 2 * pi / NL, 96, endpoint=False)
        return float(np.abs(self.cogging_torque(a, T_magnet, method)).max())

    # ------------------------------------------------------------------
    def parameters(self, T_winding: float = 20.0, T_magnet: float = 20.0) -> dict:
        """Lumped parameters of the equivalent star machine + key constants."""
        ind = self.inductances()
        Ls = self.inductance_star()
        R = self.resistance_star(T_winding)
        psi = self.psi_m_star(T_magnet)
        return {
            "pole_pairs": self.p,
            "psi_m_Wb": psi,
            "R_phase_ohm": R,
            "R_line_line_ohm": 2 * R,
            "L_sync_H": Ls,
            "L_line_line_H": 2 * Ls,
            "electrical_time_constant_ms": 1e3 * Ls / R,
            "ke_line_peak_Vs_per_rad": self.ke_line_peak(T_magnet),
            "kv_rpm_per_V": self.kv_rpm_per_volt(T_magnet),
            "kt_Nm_per_Apeak": self.kt_per_amp_peak(T_magnet),
            "kt_Nm_per_Arms": self.kt_per_amp_peak(T_magnet) * sqrt(2),
            "motor_constant_Nm_per_sqrtW": self.kt_per_amp_peak(T_magnet) / sqrt(1.5 * R),
            "characteristic_current_A": psi / Ls,
            "inductance_breakdown_phase_H": ind,
            "carter_coefficient": self.carter,
            "series_turns_per_phase": self.series_turns_per_phase,
            "winding_factor": self.winding.winding_factor(),
        }
