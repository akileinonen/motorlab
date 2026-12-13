"""Shared geometry cases: one description -> reference solver and motorlab model."""
from math import pi
from .polar_fv import SlottedSPM


def magnet_dict(Br, mu_r):
    return dict(name=f"ref_{Br}_{mu_r}", Br_20=Br, mu_r=mu_r, Hcj_20=1.5e6, alpha_Br=0.0,
                beta_Hcj=0.0, density=7500.0, resistivity=1.4e-6, T_max=150.0)


class Case:
    """A slotted SPM machine both codes can describe exactly.

    Slots are plain notches of width b_o (no tooth tips); in motorlab that is
    a slot whose mean width equals the opening and a vanishing tooth-tip height.
    """

    def __init__(self, Qs, poles, R_s, airgap, h_m, alpha_p, open_frac, slot_depth, Br=1.2,
                 mu_r=1.05, rotor="inner", kind="radial", L=0.05, turns=10, layers=2):
        self.__dict__.update(locals())
        del self.__dict__["self"]
        self.b_o = open_frac * 2 * pi * R_s / Qs

    def reference(self, n_slot_pitch=120, **kw):
        return SlottedSPM(self.Qs, self.poles, self.R_s, self.airgap, self.h_m, self.alpha_p,
                          self.b_o, self.slot_depth, self.Br, self.mu_r, self.rotor, self.kind,
                          n_slot_pitch=n_slot_pitch, **kw)

    def motorlab(self, **kw):
        from motorlab.pmsm.geometry import SPMGeometry
        from motorlab.pmsm.machine import SPMMachine, WindingSpec
        s = 1 if self.rotor == "inner" else -1
        tip = 1e-6
        R_mid = self.R_s + s * (tip + self.slot_depth / 2)
        # motorlab slot width (mean) = 2 pi R_mid / Qs - tooth_width; the notch has
        # angular width b_o / R_s, i.e. width b_o * R_mid / R_s at mid depth.
        tooth = 2 * pi * R_mid / self.Qs - self.b_o * R_mid / self.R_s
        # parallel-sided teeth need room at the narrow end of the slot; if the notch
        # is too narrow for that, fall back to a half-pitch tooth (only the slot
        # leakage term depends on it, and comparisons subtract that term).
        R_narrow = min(self.R_s + s * tip, self.R_s + s * (tip + self.slot_depth))
        if 2 * pi * R_narrow / self.Qs - tooth < 0.2e-3:
            tooth = 0.5 * 2 * pi * R_narrow / self.Qs
        g = SPMGeometry(slots=self.Qs, poles=self.poles, stator_gap_radius=self.R_s, airgap=self.airgap,
                        magnet_thickness=self.h_m, stack_length=self.L, tooth_width=tooth,
                        slot_depth=self.slot_depth, stator_yoke=0.01 if s > 0 else min(0.01, 0.3 * self.R_s),
                        rotor_yoke=0.005 if s < 0 else min(0.005, 0.3 * self.R_r_),
                        slot_opening=self.b_o, tooth_tip_height=tip, magnet_arc_ratio=self.alpha_p,
                        rotor_type=self.rotor, magnetization=self.kind)
        w = WindingSpec(turns_per_coil=self.turns, wire_diameter=0.3e-3, layers=self.layers)
        return SPMMachine(g, w, magnet=magnet_dict(self.Br, self.mu_r), saturation=False, **kw)

    @property
    def R_r_(self):
        s = 1 if self.rotor == "inner" else -1
        return self.R_s - s * (self.airgap + self.h_m)


CASES = {
    # name: Case                                    grid note: n_slot_pitch must align poles & magnets
    "12s8p_inner": Case(12, 8, 0.030, 0.001, 0.003, 0.80, 0.20, 0.008),
    "12s10p_inner": Case(12, 10, 0.030, 0.0008, 0.003, 0.80, 0.20, 0.008),
    "12s14p_outer": Case(12, 14, 0.030, 0.0007, 0.0025, 0.80, 0.25, 0.008, Br=1.3, rotor="outer"),
    "9s6p_inner_parallel": Case(9, 6, 0.020, 0.0008, 0.003, 0.75, 0.25, 0.006, kind="parallel"),
    "6s4p_inner_wide": Case(6, 4, 0.015, 0.0006, 0.0025, 0.90, 0.30, 0.005),
}
# cells per slot pitch that align every edge for each case
GRID = {"12s8p_inner": 120, "12s10p_inner": 200, "12s14p_outer": 280, "9s6p_inner_parallel": 240,
        "6s4p_inner_wide": 240}
