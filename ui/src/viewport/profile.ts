// Pure 2D cross-section maths for the 3D view (no three.js here, so it can be
// unit-tested). Everything is in MILLIMETERS; angles in radians, measured
// counter-clockwise from +X when the motor is viewed from +Z.
//
// Conventions (same as the core): slot s is centerd at 2*pi*s/Qs, tooth s sits
// between slot s and slot s+1, magnet k is centerd at k * pole pitch and even
// k is a north pole.
import { radiiOf } from "../geometry";
import type { Geometry } from "../types";

export type Pt = [number, number];

export interface SectionDims {
  Q: number;
  poles: number;
  pitch: number; // slot pitch angle
  w: number; // tooth width
  L: number; // stack length
  Rs: number; // bore (stator surface at the gap)
  Rt: number; // slot top (underside of the tooth tips)
  Rb: number; // slot bottom
  Ry: number; // stator back
  Rm: number; // magnet surface at the gap
  Rr: number; // rotor iron surface under the magnets
  Rrb: number; // far side of the rotor yoke
  Rout: number;
  inner: boolean; // inner rotor (stator outside)
  aB: number; // half angle of the tooth body at the slot bottom
  aT: number; // half angle of the tooth body at the slot top
  aTip: number; // half angle of the tooth tip at the bore
}

const clampAsin = (x: number) => Math.asin(Math.min(1, Math.max(-1, x)));

export function sectionDims(g: Geometry): SectionDims {
  const r = radiiOf(g);
  const k = 1e3;
  const pitch = (2 * Math.PI) / g.slots;
  const w = g.tooth_width * k;
  const Rs = r.R_s * k, Rt = r.R_slot_top * k, Rb = r.R_slot_bottom * k;
  const aB = Math.min(clampAsin(w / 2 / Rb), pitch / 2);
  const aT = Math.min(clampAsin(w / 2 / Rt), pitch / 2);
  const ho = (g.slot_opening * k) / (2 * Rs);
  const aTip = Math.min(Math.max(pitch / 2 - ho, aT), pitch / 2);
  return {
    Q: g.slots, poles: g.poles, pitch, w, L: g.stack_length * k, Rs, Rt, Rb, Ry: r.R_stator_back * k,
    Rm: r.R_m * k, Rr: r.R_r * k, Rrb: r.R_rotor_back * k, Rout: r.outer_radius * k,
    inner: g.rotor_type === "inner", aB, aT, aTip,
  };
}

export const polar = (r: number, a: number): Pt => [r * Math.cos(a), r * Math.sin(a)];

/** Points on an arc from a0 to a1 (inclusive unless told otherwise). */
export function arc(r: number, a0: number, a1: number, maxStep = 0.06, includeStart = true, includeEnd = true): Pt[] {
  const n = Math.max(1, Math.ceil(Math.abs(a1 - a0) / maxStep));
  const out: Pt[] = [];
  for (let i = includeStart ? 0 : 1; i <= (includeEnd ? n : n - 1); i++) out.push(polar(r, a0 + ((a1 - a0) * i) / n));
  return out;
}

export function circle(r: number, n = 96): Pt[] {
  const out: Pt[] = [];
  for (let i = 0; i < n; i++) out.push(polar(r, (2 * Math.PI * i) / n));
  return out;
}

/** Outline of one tooth (body + tip), counter-clockwise in angle, starting at the slot-bottom corner. */
export function toothPolygon(d: SectionDims, s: number): Pt[] {
  const c = (s + 0.5) * d.pitch;
  return [
    polar(d.Rb, c - d.aB),
    polar(d.Rt, c - d.aT),
    ...(d.aTip > d.aT + 1e-9 ? arc(d.Rt, c - d.aT, c - d.aTip, 0.06, false, true) : []),
    ...arc(d.Rs, c - d.aTip, c + d.aTip),
    ...(d.aTip > d.aT + 1e-9 ? arc(d.Rt, c + d.aTip, c + d.aT, 0.06, true, false) : []),
    polar(d.Rt, c + d.aT),
    polar(d.Rb, c + d.aB),
  ];
}

/** Closed contour of the toothed side of the stator (teeth, tips, slot bottoms). */
export function toothedContour(d: SectionDims): Pt[] {
  const out: Pt[] = [];
  for (let s = 0; s < d.Q; s++) {
    out.push(...toothPolygon(d, s));
    const c = (s + 0.5) * d.pitch;
    // slot bottom to the next tooth (interior points only)
    out.push(...arc(d.Rb, c + d.aB, c + d.pitch - d.aB, 0.06, false, false));
  }
  return out;
}

/** Stator lamination: outer contour and holes. */
export function statorProfile(g: Geometry): { outer: Pt[]; holes: Pt[][] } {
  const d = sectionDims(g);
  const n = Math.max(96, 4 * d.Q);
  return d.inner ? { outer: circle(d.Ry, n), holes: [toothedContour(d)] } : { outer: toothedContour(d), holes: [circle(d.Ry, n)] };
}

/** Winding area of slot s: between the flanks of tooth s-1 and tooth s, slot top to slot bottom. */
export function slotPolygon(d: SectionDims, s: number): Pt[] {
  const c = s * d.pitch;
  const h = d.pitch / 2;
  return [...arc(d.Rt, c - h + d.aT, c + h - d.aT), ...arc(d.Rb, c + h - d.aB, c - h + d.aB)];
}

/** Arc magnet k (even k = north). */
export function magnetPolygon(g: Geometry, k: number): Pt[] {
  const d = sectionDims(g);
  const pp = (2 * Math.PI) / g.poles;
  const half = (g.magnet_arc_ratio * pp) / 2;
  const c = k * pp;
  return [...arc(d.Rr, c - half, c + half, 0.05), ...arc(d.Rm, c + half, c - half, 0.05)];
}

/** Signed area (positive = counter-clockwise). */
export function polygonArea(p: Pt[]): number {
  let a = 0;
  for (let i = 0; i < p.length; i++) {
    const [x0, y0] = p[i], [x1, y1] = p[(i + 1) % p.length];
    a += x0 * y1 - x1 * y0;
  }
  return a / 2;
}

/** Width of the slot (flank to flank, perpendicular to the slot center line) at radius r. */
export const slotWidthAt = (d: SectionDims, r: number) => 2 * (r * Math.sin(d.pitch / 2) - (d.w / 2) * Math.cos(d.pitch / 2));

/** Which tooth (if any) contains the point (x, y) of the stator cross-section. */
export function toothAt(d: SectionDims, x: number, y: number): number | null {
  const r = Math.hypot(x, y);
  const lo = Math.min(d.Rs, d.Rb), hi = Math.max(d.Rs, d.Rb);
  // arcs are drawn as chords, so allow for their sagitta
  if (r < lo * 0.99 || r > hi * 1.01) return null;
  let a = Math.atan2(y, x);
  if (a < 0) a += 2 * Math.PI;
  const s = Math.min(d.Q - 1, Math.floor(a / d.pitch));
  return s;
}
