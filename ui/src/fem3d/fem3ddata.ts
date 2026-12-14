// Decoding and geometry assembly for the 3D field view (no three.js here, so it is unit-testable).
import type { Fem3dPart } from "../types";
import { b64ToBytes } from "../fem/femdata";

export interface PartData {
  pos: Float32Array; // xyz per vertex [m]
  b: Uint8Array; // |B| per vertex, 255 = bScale
  tri: Uint32Array; // outer faces
  triMid: Uint32Array; // faces in the mirror plane z = 0 (half models only)
}

function view<T>(bytes: Uint8Array, make: (buf: ArrayBuffer) => T): T {
  return make(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer);
}

export function decodePart(p: Fem3dPart): PartData {
  const d: PartData = {
    pos: view(b64ToBytes(p.pos), (b) => new Float32Array(b)),
    b: b64ToBytes(p.b),
    tri: view(b64ToBytes(p.tri), (b) => new Uint32Array(b)),
    triMid: view(b64ToBytes(p.tri_mid), (b) => new Uint32Array(b)),
  };
  if (d.pos.length !== 3 * p.n_vertices || d.b.length !== p.n_vertices || d.tri.length !== 3 * p.n_triangles || d.triMid.length !== 3 * p.n_triangles_mid)
    throw new Error("3D field data has an unexpected size");
  return d;
}

export interface Assembled { pos: Float32Array; b: Uint8Array; index: Uint32Array }

/**
 * Geometry to draw for one part, in millimetres.
 *
 * whole   the solver already covers the full length (skewed rotor): draw as is.
 * full    half model mirrored in z = 0; vertices in the plane are shared, so the
 *         surface is closed and has no seam there.
 * half    the lower half only (z <= 0) with the mid-stack cross-section as its lid.
 */
export function assemble(d: PartData, mode: "whole" | "full" | "half"): Assembled {
  const n = d.b.length, k = 1e3;
  if (mode === "whole") {
    const pos = new Float32Array(3 * n);
    for (let i = 0; i < 3 * n; i++) pos[i] = d.pos[i] * k;
    const index = new Uint32Array(d.tri.length + d.triMid.length);
    index.set(d.tri); index.set(d.triMid, d.tri.length);
    return { pos, b: d.b, index };
  }
  if (mode === "half") {
    const pos = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) { pos[3 * i] = d.pos[3 * i] * k; pos[3 * i + 1] = d.pos[3 * i + 1] * k; pos[3 * i + 2] = -d.pos[3 * i + 2] * k; }
    const all = new Uint32Array(d.tri.length + d.triMid.length);
    all.set(d.tri); all.set(d.triMid, d.tri.length);
    for (let t = 0; t < all.length; t += 3) { const v = all[t + 1]; all[t + 1] = all[t + 2]; all[t + 2] = v; } // the mirror flips the winding
    return { pos, b: d.b, index: all };
  }
  // full: append mirrored copies of the vertices that are not in the plane
  const map = new Uint32Array(n);
  let extra = 0;
  for (let i = 0; i < n; i++) map[i] = d.pos[3 * i + 2] === 0 ? i : n + extra++;
  const pos = new Float32Array(3 * (n + extra)), b = new Uint8Array(n + extra);
  for (let i = 0; i < n; i++) {
    const x = d.pos[3 * i] * k, y = d.pos[3 * i + 1] * k, z = d.pos[3 * i + 2] * k;
    pos[3 * i] = x; pos[3 * i + 1] = y; pos[3 * i + 2] = z; b[i] = d.b[i];
    const j = map[i];
    if (j !== i) { pos[3 * j] = x; pos[3 * j + 1] = y; pos[3 * j + 2] = -z; b[j] = d.b[i]; }
  }
  const m = d.tri.length, index = new Uint32Array(2 * m);
  index.set(d.tri);
  for (let t = 0; t < m; t += 3) { index[m + t] = map[d.tri[t]]; index[m + t + 1] = map[d.tri[t + 2]]; index[m + t + 2] = map[d.tri[t + 1]]; }
  return { pos, b, index };
}

/** Number of edges that do not belong to exactly two triangles (0 for a closed surface). */
export function openEdges(index: Uint32Array): number {
  const count = new Map<string, number>();
  for (let t = 0; t < index.length; t += 3)
    for (let e = 0; e < 3; e++) {
      const a = index[t + e], c = index[t + ((e + 1) % 3)];
      const key = a < c ? `${a}_${c}` : `${c}_${a}`;
      count.set(key, (count.get(key) ?? 0) + 1);
    }
  let open = 0;
  for (const v of count.values()) if (v !== 2) open++;
  return open;
}

export const signedPct = (factor: number, digits = 1) => `${factor >= 1 ? "+" : "−"}${Math.abs((factor - 1) * 100).toFixed(digits)} %`;
