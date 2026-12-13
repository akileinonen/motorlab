import { useEffect, useRef, useState, type ReactNode } from "react";
import "./charts.css";
import { toCsv } from "./scales";

/** Width of an element, tracked with a ResizeObserver. */
export function useWidth<T extends HTMLElement>(): [React.RefObject<T>, number] {
  const ref = useRef<T>(null);
  const [w, setW] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    setW(el.clientWidth);
    const ro = new ResizeObserver((es) => { for (const e of es) setW(Math.round(e.contentRect.width)); });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

export interface TableData {
  columns: string[];
  rows: (string | number | null)[][];
}

export interface LegendItem {
  name: string;
  color: string;
  shape?: "line" | "rect" | "dash";
  off?: boolean;
}

/** Card around every chart: title, legend, table-view toggle and CSV download. */
export function ChartCard(props: {
  title: string;
  subtitle?: ReactNode;
  testId?: string;
  legend?: LegendItem[];
  onToggle?: (name: string) => void;
  table?: () => TableData;
  csvName?: string;
  note?: ReactNode;
  children: ReactNode;
}) {
  const [showTable, setShowTable] = useState(false);
  const table = showTable && props.table ? props.table() : null;
  const download = () => {
    if (!props.table) return;
    const t = props.table();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([toCsv(t.columns, t.rows)], { type: "text/csv" }));
    a.download = `${props.csvName ?? props.title.toLowerCase().replace(/[^a-z0-9]+/g, "-")}.csv`;
    a.click();
    URL.revokeObjectURL(a.href);
  };
  return (
    <figure className="chart-card" data-testid={props.testId} style={{ margin: 0 }}>
      <div className="chart-head">
        <figcaption className="titles">
          <div className="chart-title">{props.title}</div>
          {props.subtitle && <div className="chart-sub">{props.subtitle}</div>}
        </figcaption>
        {props.table && (
          <div className="chart-actions no-print">
            <button aria-pressed={showTable} onClick={() => setShowTable((v) => !v)} title="Show the numbers as a table">Table</button>
            <button onClick={download} title="Download the numbers as CSV">CSV</button>
          </div>
        )}
      </div>
      {props.legend && props.legend.length > 1 && (
        <div className="chart-legend">
          {props.legend.map((l) => (
            <button key={l.name} className={l.off ? "off" : ""} disabled={!props.onToggle}
              aria-pressed={props.onToggle ? !l.off : undefined}
              title={props.onToggle ? "Click to show or hide" : undefined}
              style={props.onToggle ? undefined : { cursor: "default" }}
              onClick={() => props.onToggle?.(l.name)}>
              <span className={`key ${l.shape === "rect" ? "rect" : l.shape === "dash" ? "dash" : ""}`}
                style={l.shape === "rect" ? { background: l.color } : { borderTopColor: l.color }} />
              {l.name}
            </button>
          ))}
        </div>
      )}
      {table ? (
        <div className="chart-table-wrap">
          <table className="data">
            <thead><tr>{table.columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
            <tbody>{table.rows.map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j}>{c ?? "–"}</td>)}</tr>)}</tbody>
          </table>
        </div>
      ) : props.children}
      {props.note && <div className="chart-note">{props.note}</div>}
    </figure>
  );
}

/** Tooltip positioned inside its (relative) parent and kept within its bounds. */
export function Tip(props: { x: number; y: number; boundsW: number; boundsH?: number; children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ w: 120, h: 40 });
  useEffect(() => {
    const el = ref.current;
    if (el && (Math.abs(el.offsetWidth - size.w) > 1 || Math.abs(el.offsetHeight - size.h) > 1)) setSize({ w: el.offsetWidth, h: el.offsetHeight });
  });
  let left = props.x + 12;
  if (left + size.w > props.boundsW) left = props.x - 12 - size.w;
  left = Math.max(0, Math.min(props.boundsW - size.w, left));
  let top = props.y - size.h - 8;
  if (top < 0) top = props.y + 14;
  if (props.boundsH !== undefined) top = Math.min(top, Math.max(0, props.boundsH - size.h));
  return <div ref={ref} className="chart-tip" role="status" style={{ left, top }}>{props.children}</div>;
}

export function TipRow(props: { color?: string; value: string; name: string }) {
  return (
    <div className="tip-row">
      {props.color && <span className="key" style={{ borderTopColor: props.color }} />}
      <span className="v">{props.value}</span>
      <span className="n">{props.name}</span>
    </div>
  );
}

/** Horizontal bar list: a small part-of-total or value-vs-limit figure. */
export function BarList(props: {
  testId?: string;
  rows: { name: string; value: number; text: string; sub?: string; color?: string; limit?: number; status?: ReactNode }[];
  max?: number;
  color?: string;
}) {
  const max = props.max ?? Math.max(1e-30, ...props.rows.map((r) => Math.max(Math.abs(r.value), r.limit ?? 0)));
  return (
    <div className="barlist" data-testid={props.testId}>
      {props.rows.map((r) => (
        <div className="barlist-row" key={r.name} title={`${r.name}: ${r.text}${r.sub ? ` (${r.sub})` : ""}`}>
          <span className="name">{r.name}</span>
          <span className="track">
            <span className="fill" style={{ width: `${Math.min(100, (100 * Math.abs(r.value)) / max)}%`, background: r.color ?? props.color ?? "var(--accent)" }} />
            {r.limit !== undefined && <span className="limit" style={{ left: `calc(${Math.min(100, (100 * r.limit) / max)}% - 1px)` }} />}
          </span>
          <span className="val">{r.text}{r.sub && <span className="sub">{r.sub}</span>}{r.status && <span className="sub">{r.status}</span>}</span>
        </div>
      ))}
    </div>
  );
}
