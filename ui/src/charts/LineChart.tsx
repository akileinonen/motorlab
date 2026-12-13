import { useMemo, useState } from "react";
import { line as d3line } from "d3-shape";
import { ChartCard, Tip, TipRow, useWidth, type TableData } from "./common";
import { extentOf, formatTick, formatValue, nearestIndex, niceScale, thinIndices, ticksIn } from "./scales";

export interface LineSeries {
  name: string;
  color: string;
  y: (number | null)[];
  dashed?: boolean;
}

export interface LineChartProps {
  title: string;
  subtitle?: React.ReactNode;
  testId?: string;
  x: number[];
  series: LineSeries[];
  xLabel: string; // include the unit, e.g. "Electrical angle (deg)"
  yLabel: string;
  xUnit?: string; // appended in the tooltip header
  yUnit?: string; // appended to tooltip values
  height?: number;
  xTicks?: number[];
  xDomain?: [number, number];
  yDomain?: [number, number];
  includeZero?: boolean;
  zeroLine?: boolean;
  refLines?: { y: number; label: string }[];
  band?: { y0: number; y1: number };
  markers?: { x: number; y: number; label: string }[];
  digits?: number;
  note?: React.ReactNode;
  /** Playhead: a vertical cursor at this x with a dot on every visible series. */
  cursorX?: number;
}

const M0 = { top: 10, right: 14, bottom: 38, left: 50 };

export function LineChart(p: LineChartProps) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [off, setOff] = useState<Record<string, boolean>>({});
  const [hover, setHover] = useState<number | null>(null);
  const M = { ...M0, top: p.refLines?.length ? 26 : M0.top };
  const height = (p.height ?? 220) + (M.top - M0.top);
  const digits = p.digits ?? 4;
  const visible = p.series.filter((s) => !off[s.name]);

  const sc = useMemo(() => {
    const xe = p.xDomain ?? extentOf(p.x) ?? [0, 1];
    const ye = extentOf(...(visible.length ? visible : p.series).map((s) => s.y), (p.refLines ?? []).map((r) => r.y),
      p.band ? [p.band.y0, p.band.y1] : [], (p.markers ?? []).map((m) => m.y)) ?? [0, 1];
    const pad = (ye[1] - ye[0]) * 0.04;
    const ys = p.yDomain ? { domain: p.yDomain, ticks: ticksIn(p.yDomain[0], p.yDomain[1], 5) }
      : niceScale(p.includeZero && ye[0] >= 0 ? 0 : ye[0] - pad, p.includeZero && ye[1] <= 0 ? 0 : ye[1] + pad, height < 180 ? 4 : 5, p.includeZero);
    return { xd: xe as [number, number], yd: ys.domain, yt: ys.ticks };
  }, [p.x, p.series, off, p.xDomain, p.yDomain, p.refLines, p.band, p.markers, p.includeZero, height]);

  const iw = Math.max(10, width - M.left - M.right), ih = height - M.top - M.bottom;
  const X = (v: number) => M.left + ((v - sc.xd[0]) / (sc.xd[1] - sc.xd[0] || 1)) * iw;
  const Y = (v: number) => M.top + ih - ((v - sc.yd[0]) / (sc.yd[1] - sc.yd[0] || 1)) * ih;
  const xt = (p.xTicks ?? ticksIn(sc.xd[0], sc.xd[1], Math.max(2, Math.floor(iw / 70)))).filter((t) => t >= sc.xd[0] - 1e-9 && t <= sc.xd[1] + 1e-9);
  const xStep = xt.length > 1 ? xt[1] - xt[0] : 0, yStep = sc.yt.length > 1 ? sc.yt[1] - sc.yt[0] : 0;
  // thin x tick labels when they would collide
  const every = Math.max(1, Math.ceil((xt.length * 38) / iw));

  const paths = useMemo(() => visible.map((s) => {
    const gen = d3line<number>().defined((i) => s.y[i] !== null && Number.isFinite(s.y[i] as number))
      .x((i) => X(p.x[i])).y((i) => Y(s.y[i] as number));
    return { s, d: gen(p.x.map((_, i) => i)) ?? "" };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }), [visible.map((s) => s.name).join("|"), p.x, p.series, width, sc]);

  const table = (): TableData => {
    const idx = thinIndices(p.x.length, 400);
    return {
      columns: [p.xLabel, ...p.series.map((s) => (p.yUnit ? `${s.name} (${p.yUnit})` : s.name))],
      rows: idx.map((i) => [Number(p.x[i].toPrecision(6)), ...p.series.map((s) => (s.y[i] === null ? null : Number((s.y[i] as number).toPrecision(6))))]),
    };
  };

  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const xv = sc.xd[0] + ((e.clientX - r.left - M.left) / iw) * (sc.xd[1] - sc.xd[0]);
    setHover(nearestIndex(p.x, xv));
  };
  const onKey = (e: React.KeyboardEvent) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const stepN = Math.max(1, Math.round(p.x.length / 72));
    const cur = hover ?? 0;
    setHover(Math.max(0, Math.min(p.x.length - 1, cur + (e.key === "ArrowRight" ? stepN : -stepN))));
  };
  const hx = hover !== null && hover >= 0 && hover < p.x.length ? X(p.x[hover]) : null;
  const hyTop = hover !== null ? Math.min(...visible.map((s) => (s.y[hover] === null ? Infinity : Y(s.y[hover] as number))), M.top + ih) : 0;

  return (
    <ChartCard title={p.title} subtitle={p.subtitle} testId={p.testId} table={table} note={p.note}
      legend={p.series.map((s) => ({ name: s.name, color: s.color, off: !!off[s.name], shape: s.dashed ? "dash" : "line" }))}
      onToggle={(n) => setOff((o) => ({ ...o, [n]: !o[n] }))}>
      <div className="chart-body" ref={ref} style={{ height }}>
        {width > 0 && (
          <svg width={width} height={height} role="img" tabIndex={0} aria-label={`${p.title}. Use the arrow keys to read values.`}
            onPointerMove={onMove} onPointerLeave={() => setHover(null)} onKeyDown={onKey} onBlur={() => setHover(null)}>
            <g className="chart-axis">
              {sc.yt.map((t) => (
                <g key={t}>
                  <line className="chart-grid" x1={M.left} x2={M.left + iw} y1={Y(t)} y2={Y(t)} />
                  <text x={M.left - 6} y={Y(t)} dy="0.32em" textAnchor="end">{formatTick(t, yStep)}</text>
                </g>
              ))}
              {xt.map((t, i) => (
                <g key={t}>
                  <line className="chart-axis-line" x1={X(t)} x2={X(t)} y1={M.top + ih} y2={M.top + ih + 4} />
                  {i % every === 0 && <text x={X(t)} y={M.top + ih + 16} textAnchor="middle">{formatTick(t, xStep)}</text>}
                </g>
              ))}
              <line className="chart-axis-line" x1={M.left} x2={M.left + iw} y1={M.top + ih} y2={M.top + ih} />
            </g>
            <text className="chart-axis-title" x={M.left + iw / 2} y={height - 4} textAnchor="middle">{p.xLabel}</text>
            <text className="chart-axis-title" transform={`translate(11 ${M.top + ih / 2}) rotate(-90)`} textAnchor="middle">{p.yLabel}</text>
            {p.band && <rect x={M.left} width={iw} y={Y(Math.max(p.band.y0, p.band.y1))} height={Math.abs(Y(p.band.y0) - Y(p.band.y1))} fill="var(--text-secondary)" opacity={0.1} />}
            {p.zeroLine && sc.yd[0] < 0 && sc.yd[1] > 0 && <line className="chart-axis-line" x1={M.left} x2={M.left + iw} y1={Y(0)} y2={Y(0)} />}
            {(p.refLines ?? []).map((r) => (
              <line key={r.label} className="chart-ref" x1={M.left} x2={M.left + iw} y1={Y(r.y)} y2={Y(r.y)} />
            ))}
            {paths.map(({ s, d }) => (
              <path key={s.name} d={d} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round"
                strokeDasharray={s.dashed ? "5 4" : undefined} />
            ))}
            {(p.refLines ?? []).length > 0 && (
              <g>
                <line className="chart-ref" x1={M.left + iw - 22} x2={M.left + iw} y1={11} y2={11} />
                <text className="chart-tick" x={M.left + iw - 28} y={11} dy="0.32em" textAnchor="end">
                  {(p.refLines ?? []).map((r) => `${r.label} ${formatValue(r.y, digits)}${p.yUnit ? ` ${p.yUnit}` : ""}`).join("  ·  ")}
                </text>
              </g>
            )}
            {(p.markers ?? []).map((m) => (
              <g key={m.label}>
                <circle cx={X(m.x)} cy={Y(m.y)} r={5} fill="var(--text-primary)" stroke="var(--surface-1)" strokeWidth={2} />
                <text className="chart-halo" x={X(m.x) + (X(m.x) > M.left + iw * 0.7 ? -9 : 9)} y={Y(m.y) - 8}
                  textAnchor={X(m.x) > M.left + iw * 0.7 ? "end" : "start"}>{m.label}</text>
              </g>
            ))}
            {p.cursorX !== undefined && p.cursorX >= sc.xd[0] && p.cursorX <= sc.xd[1] && (() => {
              const cxp = X(p.cursorX);
              // linear interpolation between the neighbouring samples
              let i1 = p.x.findIndex((v) => v >= (p.cursorX as number));
              if (i1 < 0) i1 = p.x.length - 1;
              const i0 = Math.max(0, i1 - 1);
              const w = i1 === i0 ? 0 : ((p.cursorX as number) - p.x[i0]) / (p.x[i1] - p.x[i0] || 1);
              return (
                <g data-testid="chart-cursor" pointerEvents="none">
                  <line x1={cxp} x2={cxp} y1={M.top} y2={M.top + ih} stroke="var(--text-primary)" strokeWidth={1.5} />
                  {visible.map((s) => {
                    const a = s.y[i0], b = s.y[i1];
                    if (a === null || b === null) return null;
                    return <circle key={s.name} cx={cxp} cy={Y(a * (1 - w) + b * w)} r={4.5} fill={s.color} stroke="var(--surface-1)" strokeWidth={2} />;
                  })}
                </g>
              );
            })()}
            {hx !== null && hover !== null && (
              <g>
                <line className="chart-crosshair" x1={hx} x2={hx} y1={M.top} y2={M.top + ih} />
                {visible.map((s) => s.y[hover] !== null && (
                  <circle key={s.name} cx={hx} cy={Y(s.y[hover] as number)} r={4} fill={s.color} stroke="var(--surface-1)" strokeWidth={2} />
                ))}
              </g>
            )}
          </svg>
        )}
        {hx !== null && hover !== null && visible.length > 0 && (
          <Tip x={hx} y={Math.max(hyTop, 30)} boundsW={width} boundsH={height}>
            <div className="tip-head">{formatValue(p.x[hover], 4)}{p.xUnit ? ` ${p.xUnit}` : ""}</div>
            {visible.map((s) => (
              <TipRow key={s.name} color={s.color} name={visible.length > 1 || p.series.length > 1 ? s.name : (p.yUnit ?? "")}
                value={`${formatValue(s.y[hover], digits)}${(visible.length > 1 || p.series.length > 1) && p.yUnit ? ` ${p.yUnit}` : ""}`} />
            ))}
          </Tip>
        )}
      </div>
    </ChartCard>
  );
}
