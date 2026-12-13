// Slot/pole combination helper: feasible balanced windings near the current size.
import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { useStore } from "../store";
import type { ComboRow } from "../types";
import { fmt } from "../units";

type SortKey = "kw1" | "slots" | "poles" | "cogging_periods_per_rev";
const cache = new Map<number, ComboRow[]>();

export function ComboTable() {
  const design = useStore((s) => s.design)!;
  const setDesign = useStore((s) => s.setDesign);
  const layers = design.winding.layers;
  const { slots, poles } = design.geometry;
  const [rows, setRows] = useState<ComboRow[] | null>(cache.get(layers) ?? null);
  const [error, setError] = useState<string | null>(null);
  const [sort, setSort] = useState<{ key: SortKey; dir: 1 | -1 }>({ key: "kw1", dir: -1 });
  const [toothOnly, setToothOnly] = useState(false);
  const [near, setNear] = useState(true);

  useEffect(() => {
    const hit = cache.get(layers);
    if (hit) { setRows(hit); return; }
    const ctl = new AbortController();
    setRows(null);
    api.combos({ max_slots: 72, max_poles: 80, layers }, ctl.signal).then(
      (r) => { cache.set(layers, r.rows); setRows(r.rows); setError(null); },
      (e: Error) => { if (e.name !== "AbortError") setError(e.message); },
    );
    return () => ctl.abort();
  }, [layers]);

  const shown = useMemo(() => {
    if (!rows) return [];
    const lo = (v: number) => Math.floor(v / 2), hi = (v: number) => Math.ceil(v * 2);
    return rows
      .filter((r) => !near || (r.slots >= Math.max(3, lo(slots)) && r.slots <= hi(slots) && r.poles >= Math.max(2, lo(poles)) && r.poles <= hi(poles)))
      .filter((r) => !toothOnly || r.coil_span === 1)
      .sort((a, b) => sort.dir * (a[sort.key] - b[sort.key]) || a.slots - b.slots || a.poles - b.poles);
  }, [rows, near, toothOnly, slots, poles, sort]);

  const th = (key: SortKey, label: string, title: string) => (
    <th className="sortable" title={`${title} Click to sort.`} aria-sort={sort.key === key ? (sort.dir > 0 ? "ascending" : "descending") : "none"}
      onClick={() => setSort({ key, dir: sort.key === key ? (sort.dir > 0 ? -1 : 1) : key === "kw1" ? -1 : 1 })}>
      {label}{sort.key === key ? (sort.dir > 0 ? " ▲" : " ▼") : ""}
    </th>
  );

  if (error) return <div className="hint" style={{ color: "var(--critical-text)" }}>✕ {error}</div>;
  if (!rows) return <div className="hint"><span className="spinner" /> Loading combinations…</div>;
  return (
    <div style={{ display: "grid", gap: 6 }} data-testid="combo-table">
      <div className="row" style={{ gap: 12 }}>
        <label className="row" style={{ gap: 4 }}><input type="checkbox" checked={near} onChange={(e) => setNear(e.target.checked)} />near current size</label>
        <label className="row" style={{ gap: 4 }}><input type="checkbox" checked={toothOnly} onChange={(e) => setToothOnly(e.target.checked)} />tooth-wound only</label>
      </div>
      <div className="combo-wrap">
        <table className="data">
          <thead>
            <tr>
              {th("slots", "Slots", "Stator slots.")}
              {th("poles", "Poles", "Rotor magnet poles.")}
              <th title="Slots per pole per phase.">q</th>
              {th("kw1", "kw", "Fundamental winding factor: closer to 1 gives more torque per amp.")}
              {th("cogging_periods_per_rev", "Cog/rev", "Cogging periods per revolution (lcm of slots and poles): higher usually means smoother.")}
              <th title="Unbalanced magnetic pull: the rotor is pulled sideways when gcd(slots, poles) = 1.">UMP</th>
            </tr>
          </thead>
          <tbody>
            {shown.map((r) => (
              <tr key={`${r.slots}-${r.poles}`} className={r.slots === slots && r.poles === poles ? "current" : ""}
                data-testid={`combo-${r.slots}-${r.poles}`}
                title={`Use ${r.slots} slots / ${r.poles} poles (coil span ${r.coil_span}${r.coil_span === 1 ? ", tooth-wound" : ""})`}
                onClick={() => setDesign({
                  ...design,
                  geometry: { ...design.geometry, slots: r.slots, poles: r.poles },
                  winding: { ...design.winding, coil_span: null, parallel_paths: 1 },
                })}>
                <td>{r.slots}</td><td>{r.poles}</td><td>{fmt(r.q, 3)}</td>
                <td>{r.kw1.toFixed(3)}</td><td>{r.cogging_periods_per_rev}</td>
                <td>{r.unbalanced_magnetic_pull ? <span title="Unbalanced magnetic pull"><b style={{ color: "var(--warning-text)" }}>!</b> yes</span> : "no"}</td>
              </tr>
            ))}
            {shown.length === 0 && <tr><td colSpan={6} className="muted">No feasible combination in this range.</td></tr>}
          </tbody>
        </table>
      </div>
      <div className="hint">{shown.length} feasible combinations for a {layers}-layer winding. Click a row to apply it (coil span and parallel paths reset to auto / 1).</div>
    </div>
  );
}
