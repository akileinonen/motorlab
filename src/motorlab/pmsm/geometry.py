"""Geometry of a radial-flux surface-mounted PM machine (inner or outer rotor).

All lengths in metres, angles in radians unless the name says otherwise.

Cross-section naming (inner rotor; mirror radially for outer rotor)::

    shaft | rotor yoke | magnet | air gap | tooth tip | slot+tooth | stator yoke
          R_ri         R_r      R_m       R_s         R_st         R_sb          R_so
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, fields
from math import pi


class GeometryError(ValueError):
    pass


@dataclass
class SPMGeometry:
    slots: int
    poles: int
    stator_gap_radius: float       # R_s: stator surface facing the air gap
    airgap: float                  # mechanical air gap g
    magnet_thickness: float        # radial thickness h_m
    stack_length: float            # active axial length L
    tooth_width: float             # parallel-sided tooth body width w_t
    slot_depth: float              # tooth body length (below the tip) d_s
    stator_yoke: float             # stator back-iron thickness
    rotor_yoke: float              # rotor back-iron thickness
    slot_opening: float            # b_o
    tooth_tip_height: float = 1.0e-3
    magnet_arc_ratio: float = 0.85  # pole arc / pole pitch
    rotor_type: str = "inner"      # "inner" | "outer"
    magnetization: str = "radial"  # "radial" | "parallel"
    skew_deg: float = 0.0          # stator or rotor skew, mechanical degrees

    def __post_init__(self):
        if self.rotor_type not in ("inner", "outer"):
            raise GeometryError("rotor_type must be 'inner' or 'outer'")
        if self.magnetization not in ("radial", "parallel"):
            raise GeometryError("magnetization must be 'radial' or 'parallel'")
        self.validate()

    # ---- radii -----------------------------------------------------------
    @property
    def sgn(self) -> int:
        """+1 if the stator is outside the rotor (inner rotor), else -1."""
        return 1 if self.rotor_type == "inner" else -1

    @property
    def p(self) -> int:
        return self.poles // 2

    @property
    def R_s(self) -> float:
        return self.stator_gap_radius

    @property
    def R_m(self) -> float:
        """Magnet surface facing the air gap."""
        return self.R_s - self.sgn * self.airgap

    @property
    def R_r(self) -> float:
        """Rotor back-iron surface under the magnets."""
        return self.R_m - self.sgn * self.magnet_thickness

    @property
    def R_rotor_back(self) -> float:
        """Far side of the rotor yoke (shaft side for inner, outside for outer rotor)."""
        return self.R_r - self.sgn * self.rotor_yoke

    @property
    def R_slot_top(self) -> float:
        return self.R_s + self.sgn * self.tooth_tip_height

    @property
    def R_slot_bottom(self) -> float:
        return self.R_slot_top + self.sgn * self.slot_depth

    @property
    def R_stator_back(self) -> float:
        return self.R_slot_bottom + self.sgn * self.stator_yoke

    @property
    def outer_radius(self) -> float:
        return max(self.R_stator_back, self.R_rotor_back)

    @property
    def outer_diameter(self) -> float:
        return 2 * self.outer_radius

    # ---- slots -------------------------------------------------------------
    @property
    def slot_pitch_angle(self) -> float:
        return 2 * pi / self.slots

    @property
    def slot_pitch_gap(self) -> float:
        return 2 * pi * self.R_s / self.slots

    @property
    def slot_width_top(self) -> float:
        return 2 * pi * self.R_slot_top / self.slots - self.tooth_width

    @property
    def slot_width_bottom(self) -> float:
        return 2 * pi * self.R_slot_bottom / self.slots - self.tooth_width

    @property
    def slot_width_mean(self) -> float:
        return 0.5 * (self.slot_width_top + self.slot_width_bottom)

    @property
    def slot_area(self) -> float:
        """Gross area of one slot between tooth-tip underside and slot bottom [m^2]."""
        ring = pi * abs(self.R_slot_bottom ** 2 - self.R_slot_top ** 2) / self.slots
        return ring - self.tooth_width * self.slot_depth

    @property
    def R_slot_mid(self) -> float:
        return 0.5 * (self.R_slot_top + self.R_slot_bottom)

    # ---- magnets -----------------------------------------------------------
    @property
    def pole_pitch_angle(self) -> float:
        return 2 * pi / self.poles

    @property
    def magnet_width(self) -> float:
        """Arc width of one magnet at mid thickness."""
        return self.magnet_arc_ratio * self.pole_pitch_angle * 0.5 * (self.R_m + self.R_r)

    # ---- volumes -------------------------------------------------------------
    def volumes(self) -> dict:
        L = self.stack_length
        v_teeth = self.slots * L * (self.tooth_width * self.slot_depth)
        tip_ring = pi * abs(self.R_slot_top ** 2 - self.R_s ** 2) * L
        v_tips = max(tip_ring - self.slots * self.slot_opening * self.tooth_tip_height * L, 0.0)
        v_syoke = pi * abs(self.R_stator_back ** 2 - self.R_slot_bottom ** 2) * L
        v_ryoke = pi * abs(self.R_r ** 2 - self.R_rotor_back ** 2) * L
        v_mag = self.magnet_arc_ratio * pi * abs(self.R_m ** 2 - self.R_r ** 2) * L
        return {"teeth": v_teeth + v_tips, "stator_yoke": v_syoke,
                "rotor_yoke": v_ryoke, "magnets": v_mag}

    # ---- checks --------------------------------------------------------------
    def validate(self) -> None:
        for f in ("stator_gap_radius", "airgap", "magnet_thickness", "stack_length",
                  "tooth_width", "slot_depth", "stator_yoke", "rotor_yoke", "slot_opening"):
            if getattr(self, f) <= 0:
                raise GeometryError(f"{f} must be positive")
        if not 0.05 < self.magnet_arc_ratio <= 1.0:
            raise GeometryError("magnet_arc_ratio must be in (0.05, 1]")
        radii = [self.R_rotor_back, self.R_r, self.R_m, self.R_s,
                 self.R_slot_top, self.R_slot_bottom, self.R_stator_back]
        if min(radii) <= 0:
            raise GeometryError("geometry does not fit: a radius became non-positive")
        if self.slot_width_top <= 0 or self.slot_width_bottom <= 0:
            raise GeometryError("teeth are wider than the slot pitch (no slot left)")
        if self.slot_opening >= self.slot_pitch_gap:
            raise GeometryError("slot opening exceeds the slot pitch")
        if self.slot_area <= 0:
            raise GeometryError("slot area is not positive")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SPMGeometry":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise GeometryError(f"unknown geometry fields: {sorted(unknown)}")
        return cls(**d)

    def derived(self) -> dict:
        return {
            "outer_diameter_mm": 2e3 * self.outer_radius,
            "stator_gap_diameter_mm": 2e3 * self.R_s,
            "slot_area_mm2": 1e6 * self.slot_area,
            "slot_width_top_mm": 1e3 * self.slot_width_top,
            "slot_width_bottom_mm": 1e3 * self.slot_width_bottom,
            "magnet_width_mm": 1e3 * self.magnet_width,
            "slot_pitch_mm": 1e3 * self.slot_pitch_gap,
        }
