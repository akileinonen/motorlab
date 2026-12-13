// Pure helpers shared by the charts: ticks, lookup, colour ramps, contour
// assembly, CSV. No DOM access here, so everything is unit-tested.
import { ticks as d3ticks, nice as d3nice } from "d3-array";
import { contours as d3contours } from "d3-contour";
import { DIVERGING, SEQ_BLUE } from "../colors";

export type Theme = "dark" | "light";

/** Colours the canvas renderers need (canvas cannot read CSS variables cheaply). Mirrors theme.css. */
export const TOKENS: Record<Theme, { surface: string; text: string; textSecondary: string; grid: string; border: string }> = {
  dark: { surface: "#191919", text: "#efefef", textSecondary: "#9c9c9c", grid: "#2c3037", border: "#32363e" },
  light: { surface: "#ffffff", text: "#191919", textSecondary: "#666666", grid: "#e4e6ea", border: "#d5d8de" },
};

/** Finite min / max over any number of arrays, skipping null / NaN. */
export function extentOf(...arrays: ArrayLike<number | null | undefined>[]): [number, number] | null {
  let lo = Infinity, hi = -Infinity;
  for (const a of arrays) {
    for (let i = 0; i < a.length; i++) {
      const v = a[i];
      if (v === null || v === undefined || !Number.isFinite(v)) continue;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  return lo <= hi ? [lo, hi] : null;
}

/** Round a data extent out to clean numbers and return the ticks inside it.
 *  A degenerate extent (all values equal) is widened so the line is not on the frame. */
export function niceScale(lo: number, hi: number, count = 5, includeZero = false): { domain: [number, number]; ticks: number[] } {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) { lo = 0; hi = 1; }
  if (includeZero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
  if (hi - lo < 1e-12 * Math.max(1, Math.abs(lo), Math.abs(hi))) {
    const pad = Math.abs(lo) > 0 ? Math.abs(lo) * 0.1 : 1;
    lo -= pad; hi += pad;
  }
  const [a, b] = d3nice(lo, hi, count);
  return { domain: [a, b], ticks: d3ticks(a, b, count) };
}

/** Ticks inside a fixed domain (no rounding of the domain). */
export const ticksIn = (lo: number, hi: number, count = 5) => d3ticks(lo, hi, count);

/** Index of the element of ascending `xs` nearest to `x`; -1 for an empty array. */
export function nearestIndex(xs: ArrayLike<number>, x: number): number {
  const n = xs.length;
  if (n === 0) return -1;
  let lo = 0, hi = n - 1;
  if (x <= xs[0]) return 0;
  if (x >= xs[hi]) return hi;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= x) lo = mid; else hi = mid;
  }
  return x - xs[lo] <= xs[hi] - x ? lo : hi;
}

/** Tick label: as few digits as the tick step needs, compact above 10,000. */
export function formatTick(v: number, step = 0): string {
  if (!Number.isFinite(v)) return "";
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e4) {
    const k = v / 1000;
    return a >= 1e6 ? `${Number((v / 1e6).toPrecision(3))}M` : `${Number(k.toPrecision(3))}K`;
  }
  const s = step > 0 ? step : a;
  const decimals = Math.max(0, Math.min(6, Math.ceil(-Math.log10(s) + 1e-9)));
  if (a < 1e-4) return v.toExponential(1);
  return v.toFixed(decimals).replace(/(\.\d*?)0+$/, "$1").replace(/\.$/, "");
}

/** Readout value: `digits` significant figures, no exponent in the usual range. */
export function formatValue(v: number | null | undefined, digits = 4): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e6 || a < 1e-4) return v.toExponential(Math.max(digits - 2, 1));
  if (a >= 10 ** digits) return Math.round(v).toLocaleString("en-US");
  return Number(v.toPrecision(digits)).toString();
}

export function hexToRgb(hex: string): [number, number, number] {
  const h = hex.replace("#", "");
  const n = parseInt(h.length === 3 ? h.split("").map((c) => c + c).join("") : h, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
const toHex = (c: number[]) => "#" + c.map((v) => Math.round(Math.max(0, Math.min(255, v))).toString(16).padStart(2, "0")).join("");

/** Piecewise-linear colour through equally spaced stops; t is clamped to [0, 1]. */
export function rampRgb(stops: string[], t: number): [number, number, number] {
  const u = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(u));
  const f = u - i;
  const a = hexToRgb(stops[i]), b = hexToRgb(stops[i + 1]);
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

/** Sequential stops for a theme: the "near zero" end recedes toward the surface
 *  (lightest step on a light surface, darkest step on a dark one). */
export const sequentialStops = (theme: Theme) => (theme === "light" ? SEQ_BLUE : [...SEQ_BLUE].reverse());
/** Diverging stops: negative pole, neutral grey midpoint, positive pole. */
export const divergingStops = (theme: Theme) => [DIVERGING.neg, DIVERGING.mid[theme], DIVERGING.pos];

export interface ColorScale {
  kind: "sequential" | "diverging";
  domain: [number, number];
  /** RGB for a value; null for a missing value (draw nothing). */
  rgb(v: number | null | undefined): [number, number, number] | null;
  css(v: number | null | undefined): string | null;
  stops: string[];
}

/** Sequential: domain [lo, hi] maps to the ramp, values outside are clamped.
 *  Diverging: symmetric about zero, domain = [-m, +m] with m = max(|lo|, |hi|). */
export function colorScale(kind: "sequential" | "diverging", lo: number, hi: number, theme: Theme): ColorScale {
  let domain: [number, number];
  if (kind === "diverging") {
    const m = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
    domain = [-m, m];
  } else {
    domain = hi > lo ? [lo, hi] : [lo, lo + 1];
  }
  const stops = kind === "diverging" ? divergingStops(theme) : sequentialStops(theme);
  const rgb = (v: number | null | undefined) =>
    v === null || v === undefined || !Number.isFinite(v) ? null : rampRgb(stops, (v - domain[0]) / (domain[1] - domain[0]));
  return { kind, domain, stops, rgb, css: (v) => { const c = rgb(v); return c ? toHex(c) : null; } };
}

/** Bilinear sample of a [rows][cols] grid at fractional index (fi, fj); null if any corner is missing. */
export function bilinear(grid: (number | null)[][], fi: number, fj: number): number | null {
  const rows = grid.length, cols = grid[0]?.length ?? 0;
  if (!rows || !cols) return null;
  const i0 = Math.max(0, Math.min(rows - 1, Math.floor(fi))), i1 = Math.min(rows - 1, i0 + 1);
  const j0 = Math.max(0, Math.min(cols - 1, Math.floor(fj))), j1 = Math.min(cols - 1, j0 + 1);
  const a = grid[i0][j0], b = grid[i0][j1], c = grid[i1][j0], d = grid[i1][j1];
  if (a === null || b === null || c === null || d === null) return null;
  const u = Math.max(0, Math.min(1, fi - i0)), v = Math.max(0, Math.min(1, fj - j0));
  return (a * (1 - v) + b * v) * (1 - u) + (c * (1 - v) + d * v) * u;
}

/** Flatten a [rows][cols] grid row-major for d3-contour; missing cells take `fill`
 *  (choose it below every threshold so they fall outside all contours). */
export function contourInput(grid: (number | null)[][], fill: number): { values: number[]; cols: number; rows: number } {
  const rows = grid.length, cols = grid[0]?.length ?? 0;
  const values = new Array<number>(rows * cols);
  for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
    const v = grid[i][j];
    values[i * cols + j] = v === null || v === undefined || !Number.isFinite(v) ? fill : v;
  }
  return { values, cols, rows };
}

export interface ContourLine { level: number; lines: [number, number][][] }

/** Iso-lines of a grid in grid-index coordinates (sample (i, j) sits at x = j + 0.5, y = i + 0.5).
 *  Pieces that run along the grid border or along the edge of the missing region are
 *  dropped: those are artefacts of closing the polygons, not iso-lines of the data. */
export function contourLines(grid: (number | null)[][], levels: number[]): ContourLine[] {
  const rows = grid.length, cols = grid[0]?.length ?? 0;
  if (rows < 2 || cols < 2 || !levels.length) return [];
  const ext = extentOf(...(grid as (number | null)[][]));
  if (!ext) return [];
  const fill = Math.min(ext[0], ...levels) - 10 * (Math.abs(ext[1] - ext[0]) + 1);
  const { values } = contourInput(grid, fill);
  const missing = (i: number, j: number) => i < 0 || j < 0 || i >= rows || j >= cols || grid[i][j] === null || grid[i][j] === undefined;
  const eps = 1e-6;
  const keep = (a: [number, number], b: [number, number]) => {
    const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
    if (mx < 0.5 + eps || my < 0.5 + eps || mx > cols - 0.5 - eps || my > rows - 0.5 - eps) return false;
    const j0 = Math.floor(mx - 0.5), i0 = Math.floor(my - 0.5);
    return !(missing(i0, j0) || missing(i0, j0 + 1) || missing(i0 + 1, j0) || missing(i0 + 1, j0 + 1));
  };
  const gen = d3contours().size([cols, rows]).thresholds(levels);
  return gen(values).map((mp) => {
    const lines: [number, number][][] = [];
    for (const poly of mp.coordinates) for (const ring of poly) {
      let cur: [number, number][] = [];
      for (let k = 0; k + 1 < ring.length; k++) {
        const a = ring[k] as [number, number], b = ring[k + 1] as [number, number];
        if (keep(a, b)) {
          if (!cur.length) cur.push(a);
          cur.push(b);
        } else if (cur.length) { lines.push(cur); cur = []; }
      }
      if (cur.length) lines.push(cur);
    }
    return { level: mp.value, lines };
  }).filter((c) => c.lines.length > 0);
}

/** CSV text for the table view / download. */
export function toCsv(columns: string[], rows: (string | number | null | undefined)[][]): string {
  const cell = (v: string | number | null | undefined) => {
    if (v === null || v === undefined) return "";
    const s = String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [columns.map(cell).join(","), ...rows.map((r) => r.map(cell).join(","))].join("\n") + "\n";
}

/** Keep at most `max` evenly spaced row indices (table view of long waveforms). */
export function thinIndices(n: number, max: number): number[] {
  if (n <= max) return Array.from({ length: n }, (_, i) => i);
  const step = Math.ceil(n / max);
  const out: number[] = [];
  for (let i = 0; i < n; i += step) out.push(i);
  return out;
}
