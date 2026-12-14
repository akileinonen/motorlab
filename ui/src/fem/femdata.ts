// Pure helpers for the FEM tab: decoding the rasters sent by the bridge
// (ui/server/api.py fem_field), choosing flux-line levels, tracing outlines
// and building cache keys. No DOM, no React: unit-tested in femdata.test.ts.
import { contours as d3contours } from "d3-contour";
import type { FemField } from "../types";

export type FemMode = "open" | "load" | "armature";

export const REGION = { air: 0, statorIron: 1, rotorIron: 2, magnet: 3, coil: 4, outside: 255 } as const;
export const REGION_LABEL: Record<number, string> = {
  0: "air", 1: "stator iron", 2: "rotor iron", 3: "magnet", 4: "coil", 255: "outside the machine",
};

/** base64 -> bytes (atob in the browser, Buffer in tests). */
export function b64ToBytes(s: string): Uint8Array {
  if (typeof atob === "function") {
    const bin = atob(s);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const B = (globalThis as any).Buffer;
  return new Uint8Array(B.from(s, "base64"));
}

/** Little-endian uint16 bytes -> physical values lo..hi (0 -> lo, 65535 -> hi). */
export function u16ToFloat(bytes: Uint8Array, lo: number, hi: number): Float32Array {
  const n = bytes.length >> 1;
  const out = new Float32Array(n);
  const k = (hi - lo) / 65535;
  for (let i = 0; i < n; i++) out[i] = lo + (bytes[2 * i] | (bytes[2 * i + 1] << 8)) * k;
  return out;
}

export interface Decoded {
  n: number;
  /** Grid points span [-extent, +extent] mm in x and y; row 0 is y = +extent. */
  extentMm: number;
  /** Spacing between grid points [mm]. */
  h: number;
  bScale: number; // tesla at byte 255
  bmag: Uint8Array; // [n*n]
  a: Float32Array; // [n*n] Wb/m
  region: Uint8Array; // [n*n]
  aAbsMax: number;
}

export function decodeField(f: FemField): Decoded {
  const n = f.n;
  const bmag = b64ToBytes(f.bmag);
  const region = b64ToBytes(f.region);
  const a = u16ToFloat(b64ToBytes(f.a), f.a_min, f.a_max);
  if (bmag.length !== n * n || region.length !== n * n || a.length !== n * n) {
    throw new Error(`FEM raster has the wrong size (expected ${n}x${n})`);
  }
  const extentMm = f.extent_m * 1e3;
  return {
    n, extentMm, h: (2 * extentMm) / (n - 1), bScale: f.b_scale_T, bmag, a, region,
    aAbsMax: Math.max(Math.abs(f.a_min), Math.abs(f.a_max)),
  };
}

/** World (mm, y up) -> fractional grid column / row. */
export const worldToGrid = (d: Pick<Decoded, "extentMm" | "h">, x: number, y: number): [number, number] =>
  [(x + d.extentMm) / d.h, (d.extentMm - y) / d.h];
/** d3-contour coordinates (value (i, j) sits at (i + 0.5, j + 0.5)) -> world mm. */
export const contourToWorld = (d: Pick<Decoded, "extentMm" | "h">, cx: number, cy: number): [number, number] =>
  [-d.extentMm + (cx - 0.5) * d.h, d.extentMm - (cy - 0.5) * d.h];

/** What is under a world point: |B| [T], A [Wb/m], region id; null outside the grid. */
export function sample(d: Decoded, x: number, y: number): { b: number; a: number; region: number } | null {
  const [fi, fj] = worldToGrid(d, x, y);
  const i = Math.round(fi), j = Math.round(fj);
  if (i < 0 || j < 0 || i >= d.n || j >= d.n) return null;
  const k = j * d.n + i;
  return { b: (d.bmag[k] / 255) * d.bScale, a: d.a[k], region: d.region[k] };
}

/** `count` evenly spaced flux-line levels across [-aAbs, +aAbs]. The levels sit at
 *  half steps, so none is exactly zero (A = 0 outside the machine would otherwise
 *  draw a line along the outer boundary). Equal steps of A = equal flux between
 *  neighbouring lines, so dense lines mean high flux density. */
export function fluxLevels(aAbs: number, count: number): number[] {
  const n = Math.max(2, Math.round(count));
  const step = (2 * aAbs) / n;
  return Array.from({ length: n }, (_, i) => -aAbs + (i + 0.5) * step);
}

export type Ring = [number, number][]; // contour coordinates

/** Iso-lines of a scalar grid at the given levels (rings in d3-contour coordinates). */
export function isoRings(values: ArrayLike<number>, n: number, levels: number[]): Ring[] {
  const gen = d3contours().size([n, n]).thresholds(levels);
  const out: Ring[] = [];
  for (const c of gen(values as number[])) for (const poly of c.coordinates) for (const ring of poly) out.push(ring as Ring);
  return out;
}

/** Outline of every patch of material `id` in the region raster (marching squares at half coverage
 *  of a lightly blurred mask). */
export function regionOutline(region: Uint8Array, n: number, id: number): Ring[] {
  const ind = new Float32Array(n * n);
  let any = false;
  for (let k = 0; k < ind.length; k++) if (region[k] === id) { ind[k] = 1; any = true; }
  if (!any) return [];
  // two passes of a 3 x 3 box blur turn the pixel staircase into a smooth edge (the half-coverage line stays put)
  let src = ind, dst = new Float32Array(n * n);
  for (let pass = 0; pass < 2; pass++) {
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      let sum = 0;
      for (let dj = -1; dj <= 1; dj++) {
        const jj = Math.min(n - 1, Math.max(0, j + dj)) * n;
        sum += src[jj + Math.max(0, i - 1)] + src[jj + i] + src[jj + Math.min(n - 1, i + 1)];
      }
      dst[j * n + i] = sum / 9;
    }
    [src, dst] = [dst, src];
  }
  return isoRings(src, n, [0.5]);
}

/** True for ring points that lie on the border of the grid (closure added by
 *  d3-contour, not a real iso-line). */
export const onGridBorder = (p: [number, number], n: number, eps = 0.75) =>
  p[0] < eps || p[1] < eps || p[0] > n - eps || p[1] > n - eps;

export interface FrameInputs {
  epoch: number;
  design: unknown;
  mode: FemMode;
  iPeak: number | null; // null = drive.i_max
  gammaDeg: number;
  n: number;
}

/** Everything that defines a sequence (all inputs except the rotor angle). */
export function baseKey(i: FrameInputs): string {
  const cur = i.mode === "open" ? [null, 0] : [i.iPeak, i.gammaDeg];
  return JSON.stringify([i.epoch, i.mode, cur, i.n, i.design]);
}
export const frameKey = (i: FrameInputs, angleDeg: number) => `${angleDeg.toFixed(4)}|${baseKey(i)}`;

/** Rotor angles [mech deg] of `count` frames spread over one electrical period. */
export function sequenceAngles(polePairs: number, count: number): number[] {
  const period = 360 / polePairs;
  return Array.from({ length: count }, (_, k) => (k * period) / count);
}

export function torqueStats(t: number[]): { mean: number; pp: number; ripplePct: number | null } {
  if (!t.length) return { mean: NaN, pp: NaN, ripplePct: null };
  const mean = t.reduce((a, b) => a + b, 0) / t.length;
  const pp = Math.max(...t) - Math.min(...t);
  return { mean, pp, ripplePct: Math.abs(mean) > 1e-9 ? (100 * pp) / Math.abs(mean) : null };
}

/** 256-entry RGBA lookup for |B| from a list of hex stops (low -> high). */
export function colorLut(stops: string[]): Uint8ClampedArray {
  const rgb = stops.map((h) => [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)]);
  const lut = new Uint8ClampedArray(256 * 4);
  for (let v = 0; v < 256; v++) {
    const t = (v / 255) * (rgb.length - 1);
    const i = Math.min(rgb.length - 2, Math.floor(t)), f = t - i;
    for (let c = 0; c < 3; c++) lut[4 * v + c] = rgb[i][c] + (rgb[i + 1][c] - rgb[i][c]) * f;
    lut[4 * v + 3] = 255;
  }
  return lut;
}

/** RGBA pixels of the |B| image; pixels outside the machine are transparent. */
export function paintBmag(d: Decoded, lut: Uint8ClampedArray, out: Uint8ClampedArray): void {
  for (let k = 0; k < d.bmag.length; k++) {
    if (d.region[k] === REGION.outside) { out[4 * k + 3] = 0; continue; }
    const v = 4 * d.bmag[k];
    out[4 * k] = lut[v]; out[4 * k + 1] = lut[v + 1]; out[4 * k + 2] = lut[v + 2]; out[4 * k + 3] = 255;
  }
}

// ---- rotor motion overlay ----

/** What the rotor overlay needs, in mm. Radii come from the evaluation (source of truth). */
export interface RotorGeom {
  poles: number;
  inner: boolean; // inner rotor (the stator is outside)
  arcRatio: number; // magnet arc / pole pitch
  rMagGap: number; // magnet face toward the air gap (R_m)
  rMagIron: number; // magnet face on the rotor iron (R_r)
  rYoke: number; // other side of the rotor iron (R_rotor_back)
}

export interface RotorPole { center: number; half: number; north: boolean } // radians, stator frame, counter-clockwise

/** The magnets at mechanical rotor angle `angleDeg`, in the solver's convention
 *  (motorlab.fem: magnet k is centred at alpha + k * pole pitch and even k is
 *  magnetised radially outward). `north` is the face toward the air gap, as in
 *  the 3D view: an outward-magnetised magnet shows a north face to the gap of
 *  an inner rotor and a south face to the gap of an outer rotor. The bridge test
 *  test_fem_rotor_overlay_matches_solution checks this against the field. */
export function rotorPoles(g: Pick<RotorGeom, "poles" | "inner" | "arcRatio">, angleDeg: number): RotorPole[] {
  const pitch = (2 * Math.PI) / g.poles;
  const a = (angleDeg * Math.PI) / 180;
  return Array.from({ length: g.poles }, (_, k) => ({
    center: a + k * pitch, half: (Math.min(1, g.arcRatio) * pitch) / 2, north: (k % 2 === 0) === g.inner,
  }));
}

/** Rotor angle [deg mech] after `lap` full electrical periods plus `frameAngle`, wrapped to [0, 360).
 *  The field of a periodic machine repeats exactly every electrical period (the rotor is then two
 *  poles further on and the currents are back where they started), so one period of frames serves
 *  every lap; only the rotor's own position keeps advancing. */
export function lapAngle(polePairs: number, lap: number, frameAngle: number): number {
  const v = (lap * 360) / polePairs + frameAngle;
  return ((v % 360) + 360) % 360;
}
