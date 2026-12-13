import { useEffect, useMemo, useRef, useState } from "react";
import { ChartCard, Tip, TipRow, useWidth, type TableData } from "./common";
import { ColorBar } from "./ColorBar";
import { colorScale, extentOf, formatValue, thinIndices, type Theme } from "./scales";
import type { FieldResult } from "../types";

export type FieldQuantity = "Bmag" | "Br" | "Bt";
const Q_LABEL: Record<FieldQuantity, string> = { Bmag: "|B| (T)", Br: "Radial B (T)", Bt: "Tangential B (T)" };

/** Something that reports an angle (degrees) and notifies on change, e.g. the playhead clock. */
export interface OffsetSource {
  get(): number;
  subscribe(fn: (a: number) => void): () => void;
}

const mod = (a: number, m: number) => ((a % m) + m) % m;

/** FieldResult.map drawn to true proportion as an annular sector (or full ring).
 *
 *  The field is a rigid pattern attached to the rotor. `angleOffsetDeg` (static)
 *  plus `offsetSource` (animated, drawn every frame without re-rendering React)
 *  turn the pattern counter-clockwise by that many mechanical degrees while the
 *  view stays fixed on the stator. The data must cover a whole number of
 *  periods of the pattern (one pole pair, or the full turn), end point repeated.
 *  Angles are counter-clockwise; the full ring is drawn with 0 deg on the +x
 *  axis, a sector is turned so that its middle points up. */
export function PolarFieldMap(p: {
  title: string;
  subtitle?: React.ReactNode;
  testId?: string;
  theme: Theme;
  map: FieldResult["map"];
  thetaDeg: number[];
  quantity: FieldQuantity;
  ticks?: boolean; // short strokes along the local field direction
  note?: React.ReactNode;
  angleOffsetDeg?: number;
  offsetSource?: OffsetSource;
  /** Fixed stator references: slot openings and slot numbers on the bore. */
  stator?: { slots: number; slotOpening: number; boreRadius: number };
  /** Number of rotor poles; with it N / S labels ride on the magnets. */
  poles?: number;
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<{ px: number; py: number; i: number; fj: number } | null>(null);
  const { map, thetaDeg } = p;
  const nR = map.r_m.length, nT = thetaDeg.length;
  const r0 = map.r_m[0], r1 = map.r_m[nR - 1];
  const th0 = thetaDeg[0], span = thetaDeg[nT - 1] - thetaDeg[0];
  const thC = th0 + span / 2; // rotor (north pole centre) position of the data
  const full = span >= 359.5;
  const thMid = full ? 90 : thC; // the mid angle of a sector points up
  const half = ((full ? 180 : span / 2) * Math.PI) / 180;
  const grid = p.quantity === "Bmag" ? map.Bmag_T : p.quantity === "Br" ? map.Br_T : map.Bt_T;
  const baseOffset = p.angleOffsetDeg ?? 0;
  const offsetNow = () => baseOffset + (p.offsetSource?.get() ?? 0);

  const scale = useMemo(() => {
    const e = extentOf(...grid) ?? [0, 1];
    return p.quantity === "Bmag" ? colorScale("sequential", 0, e[1], p.theme) : colorScale("diverging", e[0], e[1], p.theme);
  }, [grid, p.quantity, p.theme]);

  const rotorInside = Math.abs(map.R_r - r0) < Math.abs(map.R_r - r1);
  const marks = !!p.stator && p.stator.slots >= 3;

  // bounding box of the sector in metres, origin at the machine axis, y up
  const wide = full || half >= Math.PI / 2;
  const bx = wide ? r1 : r1 * Math.sin(half);
  const yTop = r1, yBot = wide ? -r1 : r0 * Math.cos(half);
  const outerPad = marks && rotorInside ? 24 : 0; // room for slot numbers outside the ring
  const padT = 22 + outerPad, padB = 22 + (wide ? outerPad : marks && !rotorInside ? 14 : 0), padL = 8 + outerPad, padR = 70 + outerPad;
  const availW = Math.max(10, width - padL - padR);
  const idealH = (availW * (yTop - yBot)) / (2 * bx);
  const plotH = Math.max(90, Math.min(full ? 420 : 340, idealH));
  const s = Math.min(availW / (2 * bx), plotH / (yTop - yBot));
  const height = Math.round(plotH + padT + padB);
  const cx = padL + availW / 2, cy = padT + (plotH - s * (yTop - yBot)) / 2 + s * yTop;
  const toRad = Math.PI / 180;
  const phi = (thDeg: number) => (thDeg - thMid + 90) * toRad;
  const P = (r: number, thDeg: number): [number, number] => [cx + s * r * Math.cos(phi(thDeg)), cy - s * r * Math.sin(phi(thDeg))];
  /** angle (deg) -> position inside the drawn window [0, span], or null if outside it */
  const inWindow = (thDeg: number): number | null => {
    const t = mod(thDeg - th0, 360);
    return t <= span + 1e-9 ? t : null;
  };

  /** screen point -> fractional grid index in the stator window, or null outside the mapped region */
  const inverse = (px: number, py: number) => {
    const dxm = (px - cx) / s, dym = (cy - py) / s;
    const r = Math.hypot(dxm, dym);
    if (r < r0 || r > r1) return null;
    let t = Math.atan2(dym, dxm) / toRad - 90 + thMid - th0;
    t = ((t % 360) + 360) % 360;
    if (t > span) { if (full) t = span; else return null; }
    return { fi: ((r - r0) / (r1 - r0)) * (nR - 1), fj: (t / span) * (nT - 1) };
  };
  /** samples the pattern has moved forward for an offset in degrees */
  const shiftOf = (offsetDeg: number) => (offsetDeg / span) * (nT - 1);

  // ---- raster: geometry of every pixel is computed once, each frame only looks up colours
  const raster = useMemo(() => {
    if (width <= 0) return null;
    const dpr = Math.min(2, (typeof window !== "undefined" && window.devicePixelRatio) || 1);
    const W = Math.round(width * dpr), H = Math.round(height * dpr);
    const x0 = Math.max(0, Math.floor((cx - s * (wide ? r1 : bx)) * dpr) - 1), x1 = Math.min(W, Math.ceil((cx + s * (wide ? r1 : bx)) * dpr) + 1);
    const y0 = Math.max(0, Math.floor((cy - s * yTop) * dpr) - 1), y1 = Math.min(H, Math.ceil((cy - s * yBot) * dpr) + 1);
    const idx: number[] = [], fi: number[] = [], fj: number[] = [];
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      const g = inverse((x + 0.5) / dpr, (y + 0.5) / dpr);
      if (!g) continue;
      idx.push(y * W + x); fi.push(g.fi); fj.push(g.fj);
    }
    return { dpr, W, H, idx: Int32Array.from(idx), fi: Float32Array.from(fi), fj: Float32Array.from(fj) };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [width, height, s, cx, cy, nR, nT, r0, r1, th0, span]);

  const field = useMemo(() => {
    const flat = new Float32Array(nR * nT), br = new Float32Array(nR * nT), bt = new Float32Array(nR * nT);
    for (let i = 0; i < nR; i++) for (let j = 0; j < nT; j++) {
      flat[i * nT + j] = grid[i][j]; br[i * nT + j] = map.Br_T[i][j]; bt[i * nT + j] = map.Bt_T[i][j];
    }
    const [lo, hi] = scale.domain;
    const lut = new Uint8ClampedArray(256 * 3);
    for (let k = 0; k < 256; k++) {
      const c = scale.rgb(lo + ((hi - lo) * k) / 255) ?? [0, 0, 0];
      lut[3 * k] = c[0]; lut[3 * k + 1] = c[1]; lut[3 * k + 2] = c[2];
    }
    return { flat, br, bt, lut, lo, k: 255 / (hi - lo || 1), bmax: extentOf(...map.Bmag_T)?.[1] ?? 1 };
  }, [grid, map, scale, nR, nT]);

  const draw = useRef<(offsetDeg: number) => void>(() => {});
  useEffect(() => {
    const c = canvas.current;
    if (!c || !raster) return;
    const { dpr, W, H, idx, fi, fj } = raster;
    c.width = W; c.height = H;
    c.style.width = `${width}px`; c.style.height = `${height}px`;
    const ctx = c.getContext("2d")!;
    const img = ctx.createImageData(W, H);
    const data = img.data;
    const M = nT - 1;
    const { flat, br, bt, lut, lo, k, bmax } = field;
    const dark = p.theme === "dark";

    // stroke anchors fixed on the stator; their direction follows the passing field
    const anchors: { x: number; y: number; i: number; j: number; f: number; L: number }[] = [];
    if (p.ticks) {
      const arcLenPx = s * ((r0 + r1) / 2) * (span * toRad);
      const nAng = Math.max(4, Math.min(nT - 1, Math.floor(arcLenPx / 20)));
      const radialPx = s * (r1 - r0);
      const nRad = Math.max(1, Math.min(4, Math.floor(radialPx / 16)));
      const L = Math.min(6, radialPx / (2 * nRad) - 1);
      if (L >= 2) {
        for (let a = 0; a < nAng; a++) for (let b = 0; b < nRad; b++) {
          const j = Math.round(((a + 0.5) / nAng) * (nT - 1)), i = Math.round(((b + 0.5) / nRad) * (nR - 1));
          const [x, y] = P(map.r_m[i], thetaDeg[j]);
          anchors.push({ x, y, i, j, f: phi(thetaDeg[j]), L });
        }
      }
    }
    const polePitch = p.poles ? 360 / p.poles : 0;
    const rMag = (map.R_r + map.R_m) / 2;
    const poleLabels = !!p.poles && s * rMag * polePitch * toRad > 16 && s * Math.abs(map.R_m - map.R_r) > 9;

    draw.current = (offsetDeg: number) => {
      const shift = shiftOf(offsetDeg);
      for (let n = 0; n < idx.length; n++) {
        let g = (fj[n] - shift) % M;
        if (g < 0) g += M;
        const j0 = g >= M ? M - 1 : g | 0, v = g - j0;
        const f = fi[n];
        const i0 = f >= nR - 1 ? nR - 2 : f | 0, u = f - i0;
        const a = i0 * nT + j0, b = a + nT;
        const val = (flat[a] * (1 - v) + flat[a + 1] * v) * (1 - u) + (flat[b] * (1 - v) + flat[b + 1] * v) * u;
        let q = ((val - lo) * k) | 0;
        if (q < 0) q = 0; else if (q > 255) q = 255;
        const o = idx[n] * 4;
        data[o] = lut[3 * q]; data[o + 1] = lut[3 * q + 1]; data[o + 2] = lut[3 * q + 2]; data[o + 3] = 255;
      }
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.putImageData(img, 0, 0);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (anchors.length) {
        ctx.strokeStyle = dark ? "rgba(239,239,239,0.62)" : "rgba(25,25,25,0.6)";
        ctx.lineWidth = 1; ctx.lineCap = "round";
        ctx.beginPath();
        for (const t of anchors) {
          const jj = Math.round(mod(t.j - shift, M));
          const r = br[t.i * nT + jj], tg = bt[t.i * nT + jj], m = Math.hypot(r, tg);
          if (m < 0.05 * bmax) continue;
          const ux = (r * Math.cos(t.f) - tg * Math.sin(t.f)) / m, uy = (-r * Math.sin(t.f) - tg * Math.cos(t.f)) / m;
          ctx.moveTo(t.x - ux * t.L, t.y - uy * t.L);
          ctx.lineTo(t.x + ux * t.L, t.y + uy * t.L);
        }
        ctx.stroke();
      }
      if (poleLabels) {
        ctx.font = "700 11px Inter, system-ui, sans-serif";
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.lineWidth = 3; ctx.lineJoin = "round";
        ctx.strokeStyle = "rgba(0,0,0,0.55)"; ctx.fillStyle = "#ffffff";
        for (let m = 0; m < (p.poles as number); m++) {
          const t = inWindow(thC + offsetDeg + m * polePitch);
          if (t === null) continue;
          const [x, y] = P(rMag, th0 + t);
          const txt = m % 2 === 0 ? "N" : "S";
          ctx.strokeText(txt, x, y); ctx.fillText(txt, x, y);
        }
      }
    };
    draw.current(offsetNow());
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [raster, field, p.ticks, p.theme, p.poles, baseOffset]);

  // follow the animated source without re-rendering React
  useEffect(() => {
    if (!p.offsetSource) return;
    return p.offsetSource.subscribe((a) => draw.current(baseOffset + a));
  }, [p.offsetSource, baseOffset]);

  const arc = (r: number) => {
    if (full) return `M${cx + s * r},${cy}A${s * r},${s * r} 0 1 0 ${cx - s * r},${cy}A${s * r},${s * r} 0 1 0 ${cx + s * r},${cy}`;
    const a = P(r, th0), b = P(r, th0 + span);
    return `M${a[0]},${a[1]}A${s * r},${s * r} 0 ${span > 180 ? 1 : 0} 0 ${b[0]},${b[1]}`;
  };
  const innerName = rotorInside ? "Rotor iron" : "Stator", outerName = rotorInside ? "Stator" : "Rotor iron";

  // fixed stator references: slot openings and slot numbers (1-based)
  const slotMarks = useMemo(() => {
    if (!marks || !p.stator) return [];
    const { slots, slotOpening, boreRadius } = p.stator;
    const rs = rotorInside ? r1 : r0, out = rotorInside ? 1 : -1; // away from the gap
    const pitchPx = s * rs * (360 / slots) * toRad;
    const every = Math.max(1, Math.ceil(15 / Math.max(pitchPx, 1e-6)));
    const halfOpen = Math.max(0.6, ((slotOpening / (2 * boreRadius)) / toRad));
    const res: { d: string; lx: number; ly: number; label: string | null }[] = [];
    for (let k = 0; k < slots; k++) {
      const th = (360 * k) / slots;
      const t = inWindow(th);
      if (t === null) continue;
      const a = Math.max(0, t - halfOpen), b = Math.min(span, t + halfOpen);
      const rr = rs + (out * 3.5) / s;
      const A = P(rr, th0 + a), B = P(rr, th0 + b);
      const [lx, ly] = P(rs + (out * 14) / s, th0 + t);
      res.push({ d: `M${A[0]},${A[1]}A${s * rr},${s * rr} 0 0 0 ${B[0]},${B[1]}`, lx, ly, label: k % every === 0 ? String(k + 1) : null });
    }
    return res;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [marks, p.stator?.slots, p.stator?.slotOpening, p.stator?.boreRadius, s, cx, cy, th0, span, r0, r1, rotorInside]);

  const table = (): TableData => {
    const js = thinIndices(nT, 13), is = thinIndices(nR, 24);
    return {
      columns: ["r (mm) \\ θ (deg)", ...js.map((j) => formatValue(thetaDeg[j], 4))],
      rows: is.map((i) => [formatValue(map.r_m[i] * 1e3, 4), ...js.map((j) => formatValue(grid[i][j], 3))]),
    };
  };
  const onMove = (e: React.PointerEvent) => {
    const r = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - r.left, py = e.clientY - r.top;
    const g = inverse(px, py);
    setHover(g ? { px, py, i: Math.round(g.fi), fj: g.fj } : null);
  };
  const topLabel = P(r1, thMid), botLabel = P(r0, thMid);
  // value under the pointer for the rotor position at the time of this render
  const hj = hover ? Math.round(mod(hover.fj - shiftOf(offsetNow()), nT - 1)) : 0;
  const hTheta = hover ? th0 + (hover.fj / (nT - 1)) * span : 0;

  return (
    <ChartCard title={p.title} subtitle={p.subtitle} testId={p.testId} table={table} note={p.note}>
      <div className="chart-body" ref={ref} style={{ height }}>
        <canvas ref={canvas} style={{ left: 0, top: 0 }} />
        {width > 0 && (
          <svg width={width} height={height} style={{ position: "relative" }} role="img" aria-label={p.title}
            onPointerMove={onMove} onPointerLeave={() => setHover(null)}>
            <path d={arc(r0)} fill="none" stroke="var(--text-secondary)" strokeWidth={1} />
            <path d={arc(r1)} fill="none" stroke="var(--text-secondary)" strokeWidth={1} />
            <path d={arc(map.R_m)} fill="none" className="chart-ref" />
            {slotMarks.map((m, k) => (
              <g key={k}>
                <path d={m.d} fill="none" stroke="var(--text-primary)" strokeWidth={4} strokeLinecap="butt" />
                {m.label && <text className="chart-tick" x={m.lx} y={m.ly} dy="0.32em" textAnchor="middle">{m.label}</text>}
              </g>
            ))}
            {!(marks && rotorInside) && <text className="chart-tick" x={topLabel[0]} y={topLabel[1] - 7} textAnchor="middle">{outerName}</text>}
            {full
              ? <text className="chart-tick" x={cx} y={cy} dy="0.32em" textAnchor="middle">{marks && !rotorInside && s * r0 < 60 ? "" : innerName}</text>
              : !(marks && !rotorInside) && <text className="chart-tick" x={botLabel[0]} y={botLabel[1] + 15} textAnchor="middle">{innerName}</text>}
            <ColorBar scale={scale} x={width - 70 + 14} y={padT + 4} height={Math.max(60, Math.min(plotH - 8, 200))} label={Q_LABEL[p.quantity]} />
            {hover && <circle cx={hover.px} cy={hover.py} r={4} fill="none" stroke="var(--text-primary)" strokeWidth={1.5} />}
          </svg>
        )}
        {hover && (
          <Tip x={hover.px} y={hover.py} boundsW={width} boundsH={height}>
            <div className="tip-head">r {formatValue(map.r_m[hover.i] * 1e3, 4)} mm · θ {formatValue(hTheta, 4)}°</div>
            <TipRow value={`${formatValue(map.Bmag_T[hover.i][hj], 3)} T`} name="|B|" />
            <TipRow value={`${formatValue(map.Br_T[hover.i][hj], 3)} T`} name="radial" />
            <TipRow value={`${formatValue(map.Bt_T[hover.i][hj], 3)} T`} name="tangential" />
          </Tip>
        )}
      </div>
    </ChartCard>
  );
}
