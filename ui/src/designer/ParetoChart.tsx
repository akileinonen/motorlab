// Trade-off scatter of the proposed designs: first goal on x, second on y.
// One series (the candidates), so no legend; the letters tie points to table rows.
import { useState } from "react";
import { scaleLinear } from "d3-scale";
import { useWidth } from "../charts/common";
import { niceScale, formatTick } from "../charts/scales";
import type { OptResults } from "../types";
import { fmtMetric, metricDisplay, metricHeader, metricInfo } from "./format";

const M = { top: 14, right: 20, bottom: 40, left: 58 };
const H = 260;

export function ParetoChart(p: { results: OptResults; selected: number | null; onSelect: (index: number) => void }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const [ox, oy] = p.results.objectives;
  const pts = p.results.candidates
    .map((c, i) => ({ c, i, x: metricDisplay(ox.key, c.objectives[ox.key]), y: metricDisplay(oy.key, c.objectives[oy.key]) }))
    .filter((d): d is typeof d & { x: number; y: number } => d.x !== null && d.y !== null);
  if (pts.length < 2) return null;
  const pad = (lo: number, hi: number): [number, number] => {
    const span = hi - lo || Math.abs(hi) * 0.1 || 1;
    return [lo - span * 0.08, hi + span * 0.08];
  };
  const xs = niceScale(...pad(Math.min(...pts.map((d) => d.x)), Math.max(...pts.map((d) => d.x))), 6);
  const ys = niceScale(...pad(Math.min(...pts.map((d) => d.y)), Math.max(...pts.map((d) => d.y))), 5);
  const w = Math.max(width, 240);
  const x = scaleLinear().domain(xs.domain).range([M.left, w - M.right]);
  const y = scaleLinear().domain(ys.domain).range([H - M.bottom, M.top]);
  const xStep = xs.ticks.length > 1 ? xs.ticks[1] - xs.ticks[0] : 0;
  const yStep = ys.ticks.length > 1 ? ys.ticks[1] - ys.ticks[0] : 0;
  const better = (o: typeof ox) => `${o.sense === "max" ? "higher" : "lower"} is better`;
  const hp = hover !== null ? pts.find((d) => d.c.index === hover) : undefined;
  return (
    <div className="ds-chart" ref={ref} data-testid="chart-designer-pareto">
      <svg width={w} height={H} role="img" aria-label={`${metricInfo(oy.key).label} against ${metricInfo(ox.key).label} for the proposed designs`}>
        <g className="grid">
          {xs.ticks.map((t) => <line key={`x${t}`} x1={x(t)} x2={x(t)} y1={M.top} y2={H - M.bottom} />)}
          {ys.ticks.map((t) => <line key={`y${t}`} x1={M.left} x2={w - M.right} y1={y(t)} y2={y(t)} />)}
        </g>
        <g className="axis">
          {xs.ticks.map((t) => <text key={`x${t}`} x={x(t)} y={H - M.bottom + 15} textAnchor="middle">{formatTick(t, xStep)}</text>)}
          {ys.ticks.map((t) => <text key={`y${t}`} x={M.left - 7} y={y(t) + 4} textAnchor="end">{formatTick(t, yStep)}</text>)}
        </g>
        <text className="axis-title" x={(M.left + w - M.right) / 2} y={H - 6} textAnchor="middle">{metricHeader(ox.key)} ({better(ox)})</text>
        <text className="axis-title" transform={`translate(13 ${(M.top + H - M.bottom) / 2}) rotate(-90)`} textAnchor="middle">{metricHeader(oy.key)} ({better(oy)})</text>
        {pts.map((d) => {
          const sel = d.c.index === p.selected;
          const cx = x(d.x), cy = y(d.y);
          return (
            <g key={d.c.index} style={{ cursor: "pointer" }} data-testid={`pareto-point-${d.i}`}
              onMouseEnter={() => setHover(d.c.index)} onMouseLeave={() => setHover(null)} onClick={() => p.onSelect(d.c.index)}>
              <circle cx={cx} cy={cy} r={14} fill="transparent" />
              {sel && <circle cx={cx} cy={cy} r={10} fill="none" stroke="var(--text-primary)" strokeWidth={2} />}
              <circle cx={cx} cy={cy} r={6} fill="var(--accent)" stroke="var(--surface-1)" strokeWidth={2} opacity={d.c.feasible ? 1 : 0.45} />
              <text className="pt-label" x={cx} y={cy - 11} textAnchor="middle">{String.fromCharCode(65 + (d.i % 26))}</text>
              {d.c.knee && <text className="pt-label" x={cx} y={cy + 22} textAnchor="middle">best compromise</text>}
            </g>
          );
        })}
      </svg>
      {hp && (
        <div className="ds-tip" style={{ left: Math.min(x(hp.x) + 14, w - 190), top: y(hp.y) + 12 }}>
          <b>Design {String.fromCharCode(65 + (hp.i % 26))}</b>{hp.c.feasible ? "" : " (breaks a limit)"}
          {p.results.objectives.map((o) => <div key={o.key}>{metricInfo(o.key).label}: {fmtMetric(o.key, hp.c.objectives[o.key])}</div>)}
        </div>
      )}
    </div>
  );
}
