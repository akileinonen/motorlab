import { useState } from "react";
import { ChartCard, Tip, TipRow, useWidth, type TableData } from "./common";
import { extentOf, formatTick, formatValue, niceScale } from "./scales";

export interface BarSeries { name: string; color: string; values: (number | null)[] }

/** Vertical bars over discrete categories (e.g. harmonic orders); one or a few grouped series. */
export function BarChart(p: {
  title: string;
  subtitle?: React.ReactNode;
  testId?: string;
  categories: (string | number)[];
  series: BarSeries[];
  xLabel: string;
  yLabel: string;
  yUnit?: string;
  height?: number;
  digits?: number;
  note?: React.ReactNode;
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const height = p.height ?? 200;
  const M = { top: 10, right: 12, bottom: 38, left: 50 };
  const iw = Math.max(10, width - M.left - M.right), ih = height - M.top - M.bottom;
  const ext = extentOf(...p.series.map((s) => s.values)) ?? [0, 1];
  const ys = niceScale(Math.min(0, ext[0]), ext[1], 4, true);
  const Y = (v: number) => M.top + ih - ((v - ys.domain[0]) / (ys.domain[1] - ys.domain[0] || 1)) * ih;
  const n = p.categories.length, k = p.series.length;
  const band = iw / Math.max(1, n);
  const gap = 2;
  const bw = Math.max(2, Math.min(24, (band * 0.72 - gap * (k - 1)) / k));
  const groupW = bw * k + gap * (k - 1);
  const every = Math.max(1, Math.ceil((n * 26) / iw));
  const yStep = ys.ticks.length > 1 ? ys.ticks[1] - ys.ticks[0] : 0;
  const table = (): TableData => ({
    columns: [p.xLabel, ...p.series.map((s) => (p.yUnit ? `${s.name} (${p.yUnit})` : s.name))],
    rows: p.categories.map((c, i) => [c, ...p.series.map((s) => (s.values[i] === null ? null : Number((s.values[i] as number).toPrecision(5))))]),
  });
  const bar = (x: number, v: number) => {
    const y0 = Y(0), y1 = Y(v);
    const h = Math.abs(y1 - y0), r = Math.min(4, bw / 2, h);
    const top = Math.min(y0, y1);
    return v >= 0
      ? `M${x},${y0}V${top + r}Q${x},${top} ${x + r},${top}H${x + bw - r}Q${x + bw},${top} ${x + bw},${top + r}V${y0}Z`
      : `M${x},${y0}V${y1 - r}Q${x},${y1} ${x + r},${y1}H${x + bw - r}Q${x + bw},${y1} ${x + bw},${y1 - r}V${y0}Z`;
  };
  return (
    <ChartCard title={p.title} subtitle={p.subtitle} testId={p.testId} table={table} note={p.note}
      legend={p.series.map((s) => ({ name: s.name, color: s.color, shape: "rect" as const }))}>
      <div className="chart-body" ref={ref} style={{ height }}>
        {width > 0 && (
          <svg width={width} height={height} role="img" aria-label={p.title} onPointerLeave={() => setHover(null)}>
            <g className="chart-axis">
              {ys.ticks.map((t) => (
                <g key={t}>
                  <line className="chart-grid" x1={M.left} x2={M.left + iw} y1={Y(t)} y2={Y(t)} />
                  <text x={M.left - 6} y={Y(t)} dy="0.32em" textAnchor="end">{formatTick(t, yStep)}</text>
                </g>
              ))}
              {p.categories.map((c, i) => i % every === 0 && (
                <text key={i} x={M.left + band * (i + 0.5)} y={M.top + ih + 16} textAnchor="middle">{c}</text>
              ))}
            </g>
            <text className="chart-axis-title" x={M.left + iw / 2} y={height - 4} textAnchor="middle">{p.xLabel}</text>
            <text className="chart-axis-title" transform={`translate(11 ${M.top + ih / 2}) rotate(-90)`} textAnchor="middle">{p.yLabel}</text>
            {p.categories.map((_, i) => {
              const gx = M.left + band * (i + 0.5) - groupW / 2;
              return (
                <g key={i} opacity={hover === null || hover === i ? 1 : 0.55}>
                  {p.series.map((s, j) => s.values[i] !== null && (
                    <path key={s.name} d={bar(gx + j * (bw + gap), s.values[i] as number)} fill={s.color} />
                  ))}
                  <rect x={M.left + band * i} y={M.top} width={band} height={ih} fill="transparent" tabIndex={0}
                    aria-label={`${p.xLabel} ${p.categories[i]}: ${p.series.map((s) => `${s.name} ${formatValue(s.values[i], p.digits ?? 3)}${p.yUnit ?? ""}`).join(", ")}`}
                    onPointerMove={() => setHover(i)} onFocus={() => setHover(i)} onBlur={() => setHover(null)} style={{ outline: "none" }} />
                </g>
              );
            })}
            <line className="chart-axis-line" x1={M.left} x2={M.left + iw} y1={Y(0)} y2={Y(0)} />
          </svg>
        )}
        {hover !== null && (
          <Tip x={M.left + band * (hover + 0.5)} boundsW={width} boundsH={height}
            y={Math.min(...p.series.map((s) => Y(Math.max(0, s.values[hover] ?? 0))))}>
            <div className="tip-head">{p.xLabel} {p.categories[hover]}</div>
            {p.series.map((s) => (
              <TipRow key={s.name} color={s.color} name={p.series.length > 1 ? s.name : ""}
                value={`${formatValue(s.values[hover], p.digits ?? 3)}${p.yUnit ? ` ${p.yUnit}` : ""}`} />
            ))}
          </Tip>
        )}
      </div>
    </ChartCard>
  );
}
