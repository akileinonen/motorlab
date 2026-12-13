import { useEffect, useMemo, useRef, useState } from "react";
import { ChartCard, Tip, TipRow, useWidth, type TableData } from "./common";
import { ColorBar } from "./ColorBar";
import { colorScale, contourLines, extentOf, formatTick, formatValue, nearestIndex, ticksIn, type Theme } from "./scales";

export interface HeatmapProps {
  title: string;
  subtitle?: React.ReactNode;
  testId?: string;
  theme: Theme;
  x: number[]; // [cols], ascending, evenly spaced
  y: number[]; // [rows], ascending, evenly spaced
  values: (number | null)[][]; // [rows][cols]; null = no data (infeasible)
  kind?: "sequential" | "diverging";
  domain?: [number, number]; // colour domain; values outside are clamped
  xLabel: string;
  yLabel: string;
  xUnit?: string;
  yUnit?: string;
  valueLabel: string; // colour bar title, with unit
  valueName?: string; // name in the tooltip
  format?: (v: number) => string;
  contours?: number[];
  contourFormat?: (v: number) => string;
  overlays?: { name: string; x: number[]; y: number[] }[];
  markers?: { x: number; y: number; label: string }[];
  selected?: { x: number; y: number; label?: string } | null;
  extra?: (i: number, j: number) => { name: string; value: string }[];
  onPick?: (x: number, y: number, i: number, j: number) => void;
  height?: number;
  smooth?: boolean;
  note?: React.ReactNode;
}

const M = { top: 20, right: 64, bottom: 38, left: 50 };

export function Heatmap(p: HeatmapProps) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<{ i: number; j: number } | null>(null);
  const height = p.height ?? 300;
  const rows = p.y.length, cols = p.x.length;
  const dx = cols > 1 ? p.x[1] - p.x[0] : 1, dy = rows > 1 ? p.y[1] - p.y[0] : 1;
  const xd: [number, number] = [p.x[0] - dx / 2, p.x[cols - 1] + dx / 2];
  const yd: [number, number] = [p.y[0] - dy / 2, p.y[rows - 1] + dy / 2];
  const iw = Math.max(10, width - M.left - M.right), ih = height - M.top - M.bottom;
  const X = (v: number) => M.left + ((v - xd[0]) / (xd[1] - xd[0])) * iw;
  const Y = (v: number) => M.top + ih - ((v - yd[0]) / (yd[1] - yd[0])) * ih;
  const fmt = p.format ?? ((v: number) => formatValue(v, 3));

  const scale = useMemo(() => {
    const e = p.domain ?? extentOf(...p.values) ?? [0, 1];
    return colorScale(p.kind ?? "sequential", e[0], e[1], p.theme);
  }, [p.values, p.domain, p.kind, p.theme]);
  const dataMin = useMemo(() => extentOf(...p.values)?.[0] ?? 0, [p.values]);

  useEffect(() => {
    const c = canvas.current;
    if (!c || width <= 0 || !rows || !cols) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = Math.round(iw * dpr); c.height = Math.round(ih * dpr);
    c.style.width = `${iw}px`; c.style.height = `${ih}px`;
    const ctx = c.getContext("2d")!;
    // colours per cell; row 0 (lowest y) goes to the bottom of the image
    const rgbs: ([number, number, number] | null)[] = new Array(rows * cols);
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) rgbs[(rows - 1 - i) * cols + j] = scale.rgb(p.values[i]?.[j]);
    const paint = (cells: ([number, number, number] | null)[]) => {
      const cv = document.createElement("canvas");
      cv.width = cols; cv.height = rows;
      const cx = cv.getContext("2d")!;
      const img = cx.createImageData(cols, rows);
      cells.forEach((c, k) => { if (c) { img.data[4 * k] = c[0]; img.data[4 * k + 1] = c[1]; img.data[4 * k + 2] = c[2]; img.data[4 * k + 3] = 255; } });
      cx.putImageData(img, 0, 0);
      return cv;
    };
    ctx.clearRect(0, 0, c.width, c.height);
    if (p.smooth) {
      // Interpolate between samples, but never paint outside the cells that hold data:
      // spread edge colours one cell outward first, then cut back with a crisp mask.
      const spread = rgbs.slice();
      for (let k = 0; k < rows * cols; k++) {
        if (rgbs[k]) continue;
        const y = Math.floor(k / cols), x = k % cols;
        for (const [dy, dx] of [[0, -1], [0, 1], [-1, 0], [1, 0], [-1, -1], [-1, 1], [1, -1], [1, 1]]) {
          const yy = y + dy, xx = x + dx;
          if (yy >= 0 && yy < rows && xx >= 0 && xx < cols && rgbs[yy * cols + xx]) { spread[k] = rgbs[yy * cols + xx]; break; }
        }
      }
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(paint(spread), 0, 0, c.width, c.height);
      ctx.globalCompositeOperation = "destination-in";
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(paint(rgbs), 0, 0, c.width, c.height);
      ctx.globalCompositeOperation = "source-over";
    } else {
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(paint(rgbs), 0, 0, c.width, c.height);
    }
  }, [p.values, scale, width, iw, ih, rows, cols, p.smooth]);

  const contours = useMemo(() => (p.contours?.length ? contourLines(p.values, p.contours) : []), [p.values, p.contours]);
  const GX = (gx: number) => X(p.x[0] + (gx - 0.5) * dx), GY = (gy: number) => Y(p.y[0] + (gy - 0.5) * dy);

  const xt = ticksIn(xd[0], xd[1], Math.max(2, Math.floor(iw / 70))), yt = ticksIn(yd[0], yd[1], 5);
  const xStep = xt.length > 1 ? xt[1] - xt[0] : 0, yStep = yt.length > 1 ? yt[1] - yt[0] : 0;

  const locate = (e: React.PointerEvent | React.MouseEvent) => {
    const r = (e.currentTarget as Element).getBoundingClientRect();
    const xv = xd[0] + ((e.clientX - r.left) / iw) * (xd[1] - xd[0]);
    const yv = yd[1] - ((e.clientY - r.top) / ih) * (yd[1] - yd[0]);
    return { i: nearestIndex(p.y, yv), j: nearestIndex(p.x, xv) };
  };
  const table = (): TableData => ({
    columns: [`${p.yLabel} \\ ${p.xLabel}`, ...p.x.map((v) => formatValue(v, 4))],
    rows: [...p.y.keys()].reverse().map((i) => [formatValue(p.y[i], 4), ...p.values[i].map((v) => (v === null ? null : fmt(v)))]),
  });
  const hv = hover ? p.values[hover.i]?.[hover.j] ?? null : null;
  const cw = iw / cols, ch = ih / rows;

  return (
    <ChartCard title={p.title} subtitle={p.subtitle} testId={p.testId} table={table} note={p.note}
      legend={(p.overlays ?? []).length + (contours.length ? 1 : 0) > 1 || (p.overlays ?? []).length ? [
        ...(p.overlays ?? []).map((o) => ({ name: o.name, color: "var(--text-primary)" })),
        ...(contours.length ? [{ name: "Iso-lines", color: "var(--text-secondary)" }] : []),
        { name: "No colour: outside the limits", color: "var(--border)", shape: "rect" as const },
      ] : undefined}>
      <div className="chart-body" ref={ref} style={{ height }}>
        <canvas ref={canvas} style={{ left: M.left, top: M.top }} />
        {width > 0 && (
          <svg width={width} height={height} style={{ position: "relative" }} role="img" aria-label={p.title}>
            <g className="chart-axis">
              {yt.map((t) => (
                <g key={t}>
                  <line className="chart-axis-line" x1={M.left - 4} x2={M.left} y1={Y(t)} y2={Y(t)} />
                  <text x={M.left - 6} y={Y(t)} dy="0.32em" textAnchor="end">{formatTick(t, yStep)}</text>
                </g>
              ))}
              {xt.map((t) => (
                <g key={t}>
                  <line className="chart-axis-line" x1={X(t)} x2={X(t)} y1={M.top + ih} y2={M.top + ih + 4} />
                  <text x={X(t)} y={M.top + ih + 16} textAnchor="middle">{formatTick(t, xStep)}</text>
                </g>
              ))}
              <rect x={M.left} y={M.top} width={iw} height={ih} fill="none" className="chart-axis-line" />
            </g>
            <text className="chart-axis-title" x={M.left + iw / 2} y={height - 4} textAnchor="middle">{p.xLabel}</text>
            <text className="chart-axis-title" transform={`translate(11 ${M.top + ih / 2}) rotate(-90)`} textAnchor="middle">{p.yLabel}</text>
            {contours.map((c) => {
              const longest = c.lines.reduce((a, b) => (b.length > a.length ? b : a));
              const mid = longest[Math.floor(longest.length / 2)];
              return (
                <g key={c.level}>
                  {c.lines.map((l, k) => (
                    <polyline key={k} points={l.map(([gx, gy]) => `${GX(gx).toFixed(1)},${GY(gy).toFixed(1)}`).join(" ")}
                      fill="none" stroke="var(--text-primary)" strokeOpacity={0.55} strokeWidth={1} />
                  ))}
                  <text className="chart-halo" x={GX(mid[0])} y={GY(mid[1])} dy="0.32em" textAnchor="middle">
                    {p.contourFormat ? p.contourFormat(c.level) : fmt(c.level)}
                  </text>
                </g>
              );
            })}
            {(p.overlays ?? []).map((o) => (
              <polyline key={o.name} points={o.x.map((xv, k) => `${X(xv).toFixed(1)},${Y(Math.min(yd[1], Math.max(yd[0], o.y[k]))).toFixed(1)}`).join(" ")}
                fill="none" stroke="var(--text-primary)" strokeWidth={2} strokeLinejoin="round" />
            ))}
            {(p.markers ?? []).map((m) => {
              const right = X(m.x) > M.left + iw * 0.6;
              return (
                <g key={m.label}>
                  <circle cx={X(m.x)} cy={Y(m.y)} r={5} fill="var(--text-primary)" stroke="var(--surface-1)" strokeWidth={2} />
                  <text className="chart-halo" x={X(m.x) + (right ? -9 : 9)} y={Y(m.y)} dy="0.32em" textAnchor={right ? "end" : "start"}>{m.label}</text>
                </g>
              );
            })}
            {p.selected && p.selected.x >= xd[0] && p.selected.x <= xd[1] && p.selected.y >= yd[0] && p.selected.y <= yd[1] && (
              <g pointerEvents="none">
                <path d={`M${X(p.selected.x) - 8},${Y(p.selected.y)}h16M${X(p.selected.x)},${Y(p.selected.y) - 8}v16`} stroke="var(--surface-1)" strokeWidth={5} strokeLinecap="round" />
                <path d={`M${X(p.selected.x) - 8},${Y(p.selected.y)}h16M${X(p.selected.x)},${Y(p.selected.y) - 8}v16`} stroke="var(--text-primary)" strokeWidth={2} strokeLinecap="round" />
              </g>
            )}
            {hover && (
              <rect x={M.left + hover.j * cw} y={M.top + (rows - 1 - hover.i) * ch} width={cw} height={ch}
                fill="none" stroke="var(--text-primary)" strokeWidth={1.5} pointerEvents="none" />
            )}
            <rect x={M.left} y={M.top} width={iw} height={ih} fill="transparent" style={{ cursor: p.onPick ? "crosshair" : "default" }}
              onPointerMove={(e) => setHover(locate(e))} onPointerLeave={() => setHover(null)}
              onClick={(e) => { const h = locate(e); p.onPick?.(p.x[h.j], p.y[h.i], h.i, h.j); }} />
            <ColorBar scale={scale} x={M.left + iw + 12} y={M.top} height={ih} label={p.valueLabel} format={p.format}
              clampLow={!!p.domain && dataMin < p.domain[0] - 1e-12} />
          </svg>
        )}
        {hover && (
          <Tip x={M.left + (hover.j + 0.5) * cw} y={M.top + (rows - 1 - hover.i) * ch} boundsW={width} boundsH={height}>
            <div className="tip-head">
              {formatValue(p.x[hover.j], 4)}{p.xUnit ? ` ${p.xUnit}` : ""} · {formatValue(p.y[hover.i], 3)}{p.yUnit ? ` ${p.yUnit}` : ""}
            </div>
            {hv === null
              ? <TipRow value="Outside the limits" name="" />
              : <>
                <TipRow value={fmt(hv)} name={p.valueName ?? p.valueLabel} />
                {p.extra?.(hover.i, hover.j).map((r) => <TipRow key={r.name} value={r.value} name={r.name} />)}
              </>}
          </Tip>
        )}
      </div>
    </ChartCard>
  );
}
