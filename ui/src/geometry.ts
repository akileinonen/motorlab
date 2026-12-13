// Radii of the cross-section, mirrored from motorlab.pmsm.geometry.SPMGeometry
// so the 3D view can follow a slider instantly, before the server answers.
// The server's `radii` is the source of truth; src/geometry.test.ts checks
// that this mirror agrees with it.
import type { Geometry, Radii } from "./types";

export function radiiOf(g: Geometry): Radii {
  const sgn = g.rotor_type === "inner" ? 1 : -1;
  const R_s = g.stator_gap_radius;
  const R_m = R_s - sgn * g.airgap;
  const R_r = R_m - sgn * g.magnet_thickness;
  const R_rotor_back = R_r - sgn * g.rotor_yoke;
  const R_slot_top = R_s + sgn * g.tooth_tip_height;
  const R_slot_bottom = R_slot_top + sgn * g.slot_depth;
  const R_stator_back = R_slot_bottom + sgn * g.stator_yoke;
  return {
    R_rotor_back, R_r, R_m, R_s, R_slot_top, R_slot_bottom, R_stator_back,
    outer_radius: Math.max(R_stator_back, R_rotor_back),
  };
}

/** Mechanical angle [rad] of the centre of slot s. */
export const slotAngle = (g: Pick<Geometry, "slots">, s: number) => (2 * Math.PI * s) / g.slots;
/** Mechanical angle [rad] of the centre of tooth s (between slot s and s+1). */
export const toothAngle = (g: Pick<Geometry, "slots">, s: number) => (2 * Math.PI * (s + 0.5)) / g.slots;
/** Half the angle [rad] subtended by the slot opening at the bore. */
export const slotOpeningHalfAngle = (g: Geometry) => g.slot_opening / (2 * g.stator_gap_radius);
/** Magnet k is centred at k * pole pitch (+ rotor angle); even k = north (flux toward the gap). */
export const polePitch = (g: Pick<Geometry, "poles">) => (2 * Math.PI) / g.poles;

/** True when every radius is positive and ordered, i.e. the section can be drawn. */
export function drawable(g: Geometry): boolean {
  const r = radiiOf(g);
  const vals = Object.values(r);
  if (vals.some((v) => !(v > 0) || !Number.isFinite(v))) return false;
  if (!(g.slots >= 3 && g.poles >= 2 && g.stack_length > 0)) return false;
  const wTop = (2 * Math.PI * r.R_slot_top) / g.slots - g.tooth_width;
  const wBot = (2 * Math.PI * r.R_slot_bottom) / g.slots - g.tooth_width;
  return wTop > 0 && wBot > 0 && g.tooth_width > 0;
}
