// Decoding and geometry assembly for the 3D field view (no three.js here, so it is unit-testable).
import type { Fem3dLines, Fem3dMeta, Fem3dPart } from "../types";
import { b64ToBytes } from "../fem/femdata";

export type Quantity = "b" | "h" | "mu";

export interface PartData {
  pos: Float32Array; // xyz per vertex [m]
  b: Uint8Array; // |B| per vertex, 255 = bScale
  h: Uint8Array; // |H|, logarithmic
  mu: Uint8Array; // mu_r, logarithmic
  tri: Uint32Array; // outer faces
  triMid: Uint32Array; // faces in the mirror plane z = 0 (half models only)
}

function view<T>(bytes: Uint8Array, make: (buf: ArrayBuffer) => T): T {
  return make(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer);
}
const f32 = (s: string) => view(b64ToBytes(s), (b) => new Float32Array(b));
const u32 = (s: string) => view(b64ToBytes(s), (b) => new Uint32Array(b));

export function decodePart(p: Fem3dPart): PartData {
  const d: PartData = { pos: f32(p.pos), b: b64ToBytes(p.b), h: b64ToBytes(p.h), mu: b64ToBytes(p.mu), tri: u32(p.tri), triMid: u32(p.tri_mid) };
  if (d.pos.length !== 3 * p.n_vertices || d.b.length !== p.n_vertices || d.h.length !== p.n_vertices || d.mu.length !== p.n_vertices
    || d.tri.length !== 3 * p.n_triangles || d.triMid.length !== 3 * p.n_triangles_mid)
    throw new Error("3D field data has an unexpected size");
  return d;
}

export interface Assembled { pos: Float32Array; index: Uint32Array; src: Uint32Array } // src: input vertex of each output vertex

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
  const ident = () => { const s = new Uint32Array(n); for (let i = 0; i < n; i++) s[i] = i; return s; };
  if (mode === "whole") {
    const pos = new Float32Array(3 * n);
    for (let i = 0; i < 3 * n; i++) pos[i] = d.pos[i] * k;
    const index = new Uint32Array(d.tri.length + d.triMid.length);
    index.set(d.tri); index.set(d.triMid, d.tri.length);
    return { pos, index, src: ident() };
  }
  if (mode === "half") {
    const pos = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) { pos[3 * i] = d.pos[3 * i] * k; pos[3 * i + 1] = d.pos[3 * i + 1] * k; pos[3 * i + 2] = -d.pos[3 * i + 2] * k; }
    const all = new Uint32Array(d.tri.length + d.triMid.length);
    all.set(d.tri); all.set(d.triMid, d.tri.length);
    for (let t = 0; t < all.length; t += 3) { const v = all[t + 1]; all[t + 1] = all[t + 2]; all[t + 2] = v; } // the mirror flips the winding
    return { pos, index: all, src: ident() };
  }
  // full: append mirrored copies of the vertices that are not in the plane
  const map = new Uint32Array(n);
  let extra = 0;
  for (let i = 0; i < n; i++) map[i] = d.pos[3 * i + 2] === 0 ? i : n + extra++;
  const pos = new Float32Array(3 * (n + extra)), src = new Uint32Array(n + extra);
  for (let i = 0; i < n; i++) {
    const x = d.pos[3 * i] * k, y = d.pos[3 * i + 1] * k, z = d.pos[3 * i + 2] * k;
    pos[3 * i] = x; pos[3 * i + 1] = y; pos[3 * i + 2] = z; src[i] = i;
    const j = map[i];
    if (j !== i) { pos[3 * j] = x; pos[3 * j + 1] = y; pos[3 * j + 2] = -z; src[j] = i; }
  }
  const m = d.tri.length, index = new Uint32Array(2 * m);
  index.set(d.tri);
  for (let t = 0; t < m; t += 3) { index[m + t] = map[d.tri[t]]; index[m + t + 1] = map[d.tri[t + 2]]; index[m + t + 2] = map[d.tri[t + 1]]; }
  return { pos, index, src };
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

// ---- flux lines ----
export interface LineData { pos: Float32Array; b: Uint8Array; start: Uint32Array } // pos in mm

export function decodeLines(l: Fem3dLines): LineData {
  if (!l.n_points) return { pos: new Float32Array(0), b: new Uint8Array(0), start: new Uint32Array(1) };
  const q = view(b64ToBytes(l.pos), (b) => new Int16Array(b));
  const b = b64ToBytes(l.b), start = u32(l.start);
  if (q.length !== 3 * l.n_points || b.length !== l.n_points || start.length !== l.n_lines + 1 || start[l.n_lines] !== l.n_points)
    throw new Error("flux line data has an unexpected size");
  const pos = new Float32Array(q.length), k = (l.bound_m * 1e3) / 32767;
  for (let i = 0; i < q.length; i++) pos[i] = q[i] * k;
  return { pos, b, start };
}

/** Line-segment vertex pairs for all lines; with ``mirror`` the copies reflected in z = 0 are appended. */
export function lineSegments(l: LineData, mirror: boolean): { pos: Float32Array; b: Uint8Array } {
  let nSeg = 0;
  for (let i = 0; i + 1 < l.start.length; i++) nSeg += Math.max(0, l.start[i + 1] - l.start[i] - 1);
  const copies = mirror ? 2 : 1;
  const pos = new Float32Array(nSeg * 6 * copies), b = new Uint8Array(nSeg * 2 * copies);
  let o = 0;
  for (let c = 0; c < copies; c++) {
    const sz = c ? -1 : 1;
    for (let i = 0; i + 1 < l.start.length; i++)
      for (let j = l.start[i]; j + 1 < l.start[i + 1]; j++)
        for (const v of [j, j + 1]) {
          pos[3 * o] = l.pos[3 * v]; pos[3 * o + 1] = l.pos[3 * v + 1]; pos[3 * o + 2] = sz * l.pos[3 * v + 2];
          b[o++] = l.b[v];
        }
  }
  return { pos, b };
}

// ---- axial slices ----
export interface SliceGeo { x: Float32Array; y: Float32Array; tri: Uint32Array; nodeRotor: Uint8Array; region: Uint8Array | null; zMm: number[]; nSectors: number; nTri: number; nLayers: number }

export function decodeSliceGeo(m: Fem3dMeta["slice"]): SliceGeo {
  const g: SliceGeo = {
    x: f32(m.x), y: f32(m.y), tri: u32(m.tri), nodeRotor: b64ToBytes(m.node_rotor), region: m.region ? b64ToBytes(m.region) : null,
    zMm: m.z_m.map((z) => z * 1e3), nSectors: m.n_sectors, nTri: m.n_triangles, nLayers: m.z_m.length - 1,
  };
  if (g.x.length !== m.n_nodes || g.tri.length !== 3 * m.n_triangles) throw new Error("slice mesh has an unexpected size");
  return g;
}

/**
 * Triangles of the cross-section at one mesh layer, all sectors, rotor turned to ``alphaDeg``.
 * Returns flat positions (9 numbers per triangle, mm) and the source triangle of each.
 * ``zMm`` places the slice (default: the middle of the layer).
 */
export function sliceMesh(g: SliceGeo, layer: number, alphaDeg: number, zMm?: number): { pos: Float32Array; tri: Uint32Array } {
  const z = zMm ?? 0.5 * (g.zMm[layer] + g.zMm[layer + 1]);
  const nt = g.nTri, pos = new Float32Array(9 * nt * g.nSectors), tri = new Uint32Array(nt * g.nSectors);
  const a = (alphaDeg * Math.PI) / 180;
  let o = 0;
  for (let k = 0; k < g.nSectors; k++) {
    const as = (2 * Math.PI * k) / g.nSectors, cs = Math.cos(as), ss = Math.sin(as), cr = Math.cos(as + a), sr = Math.sin(as + a);
    for (let t = 0; t < nt; t++) {
      tri[k * nt + t] = t;
      for (let v = 0; v < 3; v++) {
        const n = g.tri[3 * t + v], x = g.x[n] * 1e3, y = g.y[n] * 1e3, rot = g.nodeRotor[n] === 1;
        const c = rot ? cr : cs, s = rot ? sr : ss;
        pos[o++] = x * c - y * s; pos[o++] = x * s + y * c; pos[o++] = z;
      }
    }
  }
  return { pos, tri };
}

// ---- scales ----
export interface Scales { bScale: number; hLog: [number, number]; muLog: [number, number] }

/** Physical value of a colour byte. */
export function byteValue(q: Quantity, byte: number, s: Scales): number {
  const t = byte / 255;
  if (q === "b") return t * s.bScale;
  const [lo, hi] = q === "h" ? s.hLog : s.muLog;
  return 10 ** (lo + t * (hi - lo));
}

export function formatValue(q: Quantity, v: number): string {
  if (q === "b") return `${v.toFixed(2)} T`;
  if (q === "h") return v >= 1e4 ? `${(v / 1e3).toFixed(0)} kA/m` : v >= 1e3 ? `${(v / 1e3).toFixed(1)} kA/m` : `${v.toFixed(0)} A/m`;
  return `μr ${v >= 100 ? v.toFixed(0) : v.toFixed(1)}`;
}

/** Ticks of the colour bar: [fraction 0..1, label]. */
export function scaleTicks(q: Quantity, s: Scales): [number, string][] {
  if (q === "b") {
    const out: [number, string][] = [];
    for (let v = 0.5; v < s.bScale - 0.05; v += 0.5) out.push([v / s.bScale, String(v)]);
    return out;
  }
  const [lo, hi] = q === "h" ? s.hLog : s.muLog;
  const out: [number, string][] = [];
  for (let e = Math.ceil(lo); e <= hi; e++) {
    const v = 10 ** e;
    out.push([(e - lo) / (hi - lo), q === "h" ? (v >= 1e6 ? "1M" : v >= 1e3 ? `${v / 1e3}k` : String(v)) : String(v)]);
  }
  return out;
}

export const QUANTITY_LABEL: Record<Quantity, string> = { b: "|B| (T)", h: "|H| (A/m)", mu: "μr" };

export const signedPct = (factor: number, digits = 1) => `${factor >= 1 ? "+" : "−"}${Math.abs((factor - 1) * 100).toFixed(digits)} %`;
