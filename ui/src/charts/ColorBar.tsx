import { useId } from "react";
import type { ColorScale } from "./scales";
import { formatTick, ticksIn } from "./scales";

/** Vertical colour bar with ticks; drawn inside an SVG at (x, y). */
export function ColorBar(p: { scale: ColorScale; x: number; y: number; height: number; label: string; clampLow?: boolean; format?: (v: number) => string }) {
  const id = useId().replace(/:/g, "");
  const [lo, hi] = p.scale.domain;
  const ticks = ticksIn(lo, hi, Math.max(2, Math.floor(p.height / 34)));
  const step = ticks.length > 1 ? ticks[1] - ticks[0] : 0;
  const Y = (v: number) => p.y + p.height - ((v - lo) / (hi - lo || 1)) * p.height;
  const n = p.scale.stops.length;
  return (
    <g>
      <defs>
        <linearGradient id={id} x1="0" x2="0" y1="1" y2="0">
          {p.scale.stops.map((c, i) => <stop key={i} offset={`${(100 * i) / (n - 1)}%`} stopColor={c} />)}
        </linearGradient>
      </defs>
      <rect x={p.x} y={p.y} width={10} height={p.height} fill={`url(#${id})`} rx={2} />
      {ticks.map((t, i) => (
        <g key={t}>
          <line className="chart-axis-line" x1={p.x + 10} x2={p.x + 13} y1={Y(t)} y2={Y(t)} />
          <text className="chart-tick" x={p.x + 16} y={Y(t)} dy="0.32em">
            {p.clampLow && i === 0 && Math.abs(t - lo) < 1e-9 ? "≤" : ""}{p.format ? p.format(t) : formatTick(t, step)}
          </text>
        </g>
      ))}
      <text className="colorbar-label" x={p.x} y={p.y - 6}>{p.label}</text>
    </g>
  );
}
