import { useEffect, useMemo, useRef, useState } from "react";
import { ChartCard, Tip, TipRow, useWidth, type TableData } from "./common";
import { ColorBar } from "./ColorBar";
import { colorScale, extentOf, formatValue, thinIndices, type Theme } from "./scales";
import type { FieldResult } from "../types";

export type FieldQuantity = "Bmag" | "Br" | "Bt";
const Q_LABEL: Record<FieldQuantity, string> = { Bmag: "|B| (T)", Br: "Radial B (T)", Bt: "Tangential B (T)" };

/** FieldResult.map drawn to true proportion as an annular sector (or full ring). */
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
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<{ px: number; py: number; i: number; j: number } | null>(null);
  const { map, thetaDeg } = p;
  const nR = map.r_m.length, nT = thetaDeg.length;
  const r0 = map.r_m[0], r1 = map.r_m[nR - 1];
  const th0 = thetaDeg[0], span = thetaDeg[nT - 1] - thetaDeg[0];
  const full = span >= 359.5;
  const thMid = full ? 90 : th0 + span / 2; // the mid angle of a sector points up
  const half = ((full ? 180 : span / 2) * Math.PI) / 180;
  const grid = p.quantity === "Bmag" ? map.Bmag_T : p.quantity === "Br" ? map.Br_T : map.Bt_T;

  const scale = useMemo(() => {
    const e = extentOf(...grid) ?? [0, 1];
    return p.quantity === "Bmag" ? colorScale("sequential", 0, e[1], p.theme) : colorScale("diverging", e[0], e[1], p.theme);
  }, [grid, p.quantity, p.theme]);

  // bounding box of the sector in metres, origin at the machine axis, y up
  const wide = full || half >= Math.PI / 2;
  const bx = wide ? r1 : r1 * Math.sin(half);
  const yTop = r1, yBot = wide ? -r1 : r0 * Math.cos(half);
  const padT = 22, padB = 22, padL = 8, padR = 70;
  const availW = Math.max(10, width - padL - padR);
  const idealH = (availW * (yTop - yBot)) / (2 * bx);
  const plotH = Math.max(90, Math.min(full ? 420 : 340, idealH));
  const s = Math.min(availW / (2 * bx), plotH / (yTop - yBot));
  const height = Math.round(plotH + padT + padB);
  const cx = padL + availW / 2, cy = padT + (plotH - s * (yTop - yBot)) / 2 + s * yTop;
  const toRad = Math.PI / 180;
  const phi = (thDeg: number) => (thDeg - thMid + 90) * toRad;
  const P = (r: number, thDeg: number): [number, number] => [cx + s * r * Math.cos(phi(thDeg)), cy - s * r * Math.sin(phi(thDeg))];

  /** screen point -> fractional grid index, or null outside the mapped region */
  const inverse = (px: number, py: number) => {
    const dxm = (px - cx) / s, dym = (cy - py) / s;
    const r = Math.hypot(dxm, dym);
    if (r < r0 || r > r1) return null;
    let t = Math.atan2(dym, dxm) / toRad - 90 + thMid - th0;
    t = ((t % 360) + 360) % 360;
    if (t > span) { if (full) t = span; else return null; }
    return { fi: ((r - r0) / (r1 - r0)) * (nR - 1), fj: (t / span) * (nT - 1) };
  };

  useEffect(() => {
    const c = canvas.current;
    if (!c || width <= 0) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const W = Math.round(width * dpr), H = Math.round(height * dpr);
    c.width = W; c.height = H;
    c.style.width = `${width}px`; c.style.height = `${height}px`;
    const ctx = c.getContext("2d")!;
    const img = ctx.createImageData(W, H);
    const flat = new Float64Array(nR * nT);
    for (let i = 0; i < nR; i++) for (let j = 0; j < nT; j++) flat[i * nT + j] = grid[i][j];
    const x0 = Math.max(0, Math.floor((cx - s * (wide ? r1 : bx)) * dpr) - 1), x1 = Math.min(W, Math.ceil((cx + s * (wide ? r1 : bx)) * dpr) + 1);
    const y0 = Math.max(0, Math.floor((cy - s * yTop) * dpr) - 1), y1 = Math.min(H, Math.ceil((cy - s * yBot) * dpr) + 1);
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      const g = inverse((x + 0.5) / dpr, (y + 0.5) / dpr);
      if (!g) continue;
      const i0 = Math.min(nR - 2, Math.floor(g.fi)), j0 = Math.min(nT - 2, Math.floor(g.fj));
      const u = g.fi - i0, v = g.fj - j0;
      const a = flat[i0 * nT + j0], b = flat[i0 * nT + j0 + 1], cc = flat[(i0 + 1) * nT + j0], d = flat[(i0 + 1) * nT + j0 + 1];
      const rgb = scale.rgb((a * (1 - v) + b * v) * (1 - u) + (cc * (1 - v) + d * v) * u);
      if (!rgb) continue;
      const o = (y * W + x) * 4;
      img.data[o] = rgb[0]; img.data[o + 1] = rgb[1]; img.data[o + 2] = rgb[2]; img.data[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [grid, scale, width, height, s, cx, cy]);

  const arc = (r: number) => {
    if (full) return `M${cx + s * r},${cy}A${s * r},${s * r} 0 1 0 ${cx - s * r},${cy}A${s * r},${s * r} 0 1 0 ${cx + s * r},${cy}`;
    const a = P(r, th0), b = P(r, th0 + span);
    return `M${a[0]},${a[1]}A${s * r},${s * r} 0 ${span > 180 ? 1 : 0} 0 ${b[0]},${b[1]}`;
  };
  const rotorInside = Math.abs(map.R_r - r0) < Math.abs(map.R_r - r1);
  const innerName = rotorInside ? "Rotor iron" : "Stator", outerName = rotorInside ? "Stator" : "Rotor iron";

  const dirTicks = useMemo(() => {
    if (!p.ticks) return [];
    const bmax = extentOf(...map.Bmag_T)?.[1] ?? 1;
    const out: { x1: number; y1: number; x2: number; y2: number }[] = [];
    const arcLenPx = s * ((r0 + r1) / 2) * (span * toRad);
    const nAng = Math.max(4, Math.min(nT - 1, Math.floor(arcLenPx / 20)));
    const radialPx = s * (r1 - r0);
    const nRad = Math.max(1, Math.min(4, Math.floor(radialPx / 16)));
    for (let a = 0; a < nAng; a++) for (let b = 0; b < nRad; b++) {
      const j = Math.round(((a + 0.5) / nAng) * (nT - 1)), i = Math.round(((b + 0.5) / nRad) * (nR - 1));
      const br = map.Br_T[i][j], bt = map.Bt_T[i][j], m = Math.hypot(br, bt);
      if (m < 0.05 * bmax) continue;
      const f = phi(thetaDeg[j]);
      const ux = (br * Math.cos(f) - bt * Math.sin(f)) / m, uy = (-br * Math.sin(f) - bt * Math.cos(f)) / m;
      const [x, y] = P(map.r_m[i], thetaDeg[j]);
      const L = Math.min(6, radialPx / (2 * nRad) - 1);
      if (L < 2) continue;
      out.push({ x1: x - ux * L, y1: y - uy * L, x2: x + ux * L, y2: y + uy * L });
    }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.ticks, map, thetaDeg, s, cx, cy]);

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
    setHover(g ? { px, py, i: Math.round(g.fi), j: Math.round(g.fj) } : null);
  };
  const topLabel = P(r1, thMid), botLabel = P(r0, thMid);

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
            {dirTicks.map((t, k) => (
              <line key={k} x1={t.x1} y1={t.y1} x2={t.x2} y2={t.y2} stroke="var(--text-primary)" strokeOpacity={0.6} strokeWidth={1} strokeLinecap="round" />
            ))}
            <text className="chart-tick" x={topLabel[0]} y={topLabel[1] - 7} textAnchor="middle">{outerName}</text>
            {full
              ? <text className="chart-tick" x={cx} y={cy} dy="0.32em" textAnchor="middle">{innerName}</text>
              : <text className="chart-tick" x={botLabel[0]} y={botLabel[1] + 15} textAnchor="middle">{innerName}</text>}
            <ColorBar scale={scale} x={width - padR + 14} y={padT + 4} height={Math.max(60, Math.min(plotH - 8, 200))} label={Q_LABEL[p.quantity]} />
            {hover && <circle cx={hover.px} cy={hover.py} r={4} fill="none" stroke="var(--text-primary)" strokeWidth={1.5} />}
          </svg>
        )}
        {hover && (
          <Tip x={hover.px} y={hover.py} boundsW={width} boundsH={height}>
            <div className="tip-head">r {formatValue(map.r_m[hover.i] * 1e3, 4)} mm · θ {formatValue(thetaDeg[hover.j], 4)}°</div>
            <TipRow value={`${formatValue(map.Bmag_T[hover.i][hover.j], 3)} T`} name="|B|" />
            <TipRow value={`${formatValue(map.Br_T[hover.i][hover.j], 3)} T`} name="radial" />
            <TipRow value={`${formatValue(map.Bt_T[hover.i][hover.j], 3)} T`} name="tangential" />
          </Tip>
        )}
      </div>
    </ChartCard>
  );
}
