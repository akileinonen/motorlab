// Bench guide for hand winding: facts, diagrams, and a step-by-step table.
import { useEffect, useMemo, useState } from "react";
import { useStore } from "../store";
import { Notice, Segmented } from "../ui";
import { fmt } from "../units";
import type { PhaseName } from "../types";
import { buildGuide, checklistKey, SENSE_GLYPH } from "./steps";
import { StripDiagram, WindingDiagram } from "./WindingDiagram";
import "./winding.css";

function Fact(props: { k: string; v: React.ReactNode; title?: string }) {
  return (
    <div className="wg-fact" title={props.title}>
      <div className="k">{props.k}</div>
      <div className="v">{props.v}</div>
    </div>
  );
}

function useChecklist(key: string) {
  const [done, setDone] = useState<Set<number>>(new Set());
  useEffect(() => {
    try {
      const s = localStorage.getItem(key);
      setDone(new Set(s ? (JSON.parse(s) as number[]) : []));
    } catch { setDone(new Set()); }
  }, [key]);
  const save = (next: Set<number>) => {
    setDone(next);
    try { localStorage.setItem(key, JSON.stringify([...next])); } catch { /* private mode */ }
  };
  return {
    done,
    toggle: (i: number) => { const n = new Set(done); if (n.has(i)) n.delete(i); else n.add(i); save(n); },
    reset: () => save(new Set()),
  };
}

export function WindingGuide() {
  const ev = useStore((s) => s.evaluation);
  const stale = useStore((s) => s.stale);
  const evalError = useStore((s) => s.evalError);
  const selection = useStore((s) => s.selection);
  const hover = useStore((s) => s.hover);
  const setSelection = useStore((s) => s.setSelection);
  const setHover = useStore((s) => s.setHover);

  const guide = useMemo(
    () => (ev ? buildGuide(ev.plan, ev.winding, ev.design.geometry.rotor_type) : null),
    [ev],
  );
  const key = ev ? checklistKey(ev.winding, ev.plan) : "motorlab.windcheck.none";
  const check = useChecklist(key);

  if (!ev || !guide) {
    return evalError
      ? <div className="pad"><Notice level="error">No winding guide yet: the inputs on the left are not a valid motor ({evalError}). Fix them or load a preset.</Notice></div>
      : <div className="pad muted"><span className="spinner" /> Computing…</div>;
  }
  const { winding: w, plan, design } = ev;
  const g = design.geometry;
  const phaseFilter: "all" | PhaseName = selection?.kind === "phase" ? selection.phase : "all";
  const focus = hover ?? selection;
  const nDone = [...check.done].filter((i) => i < w.coils.length).length;

  return (
    <div className="winding-guide" data-testid="winding-guide" style={{ opacity: stale && evalError ? 0.6 : 1 }}>
      <div className="row no-print" style={{ justifyContent: "space-between" }}>
        <h3 style={{ margin: 0 }}>Hand-winding guide · {w.slots} slots / {w.poles} poles</h3>
        <button className="btn" onClick={() => window.print()} data-testid="winding-print">Print</button>
      </div>

      <section>
        <div className="wg-facts">
          <Fact k="Slots / poles" v={`${w.slots} / ${w.poles}`} />
          <Fact k="Type" v={w.concentrated ? "Tooth-wound (concentrated)" : "Distributed"} />
          <Fact k="Layers" v={w.layers === 2 ? "2 (every tooth / two sides per slot)" : "1 (one side per slot)"} />
          <Fact k="Coil span" v={`${w.coil_span_slots} slot${w.coil_span_slots > 1 ? "s" : ""}`} title="Number of slot pitches between the two sides of a coil." />
          <Fact k="Coils" v={`${w.coils.length} (${w.coils_per_phase} per phase)`} />
          <Fact k="Turns per coil" v={plan.turns_per_coil} />
          <Fact k="Wire" v={`${fmt(plan.wire_diameter_mm, 3)} mm bare`} title="Bare copper diameter of one strand." />
          <Fact k="Wire over enamel" v={`${fmt(plan.insulated_diameter_mm, 3)} mm`} title="Outside diameter including the enamel insulation." />
          <Fact k="Strands in hand" v={plan.strands_in_hand} title="Number of wires wound together as one conductor." />
          <Fact k="Parallel paths" v={plan.parallel_paths} />
          <Fact k="Connection" v={plan.connection === "star" ? "Star (Y)" : "Delta (Δ)"} />
          <Fact k="Winding factor" v={w.winding_factor_fundamental.toFixed(3)} title="Share of the magnet flux that the winding actually links (fundamental)." />
          <Fact k="Mean turn length" v={`${fmt(plan.mean_turn_length_mm, 3)} mm`} />
          <Fact k="Wire per coil" v={`${fmt(plan.wire_length_per_coil_m, 3)} m${plan.strands_in_hand > 1 ? " per strand" : ""}`} />
          <Fact k="Wire per phase" v={`${fmt(plan.wire_length_per_phase_m, 3)} m`} title="All strands of all coils of one phase." />
          <Fact k="Wire total" v={`${fmt(plan.wire_length_total_m, 3)} m`} title="All strands, all three phases." />
        </div>
        <div className="hint" style={{ marginTop: 4 }}>
          Wire lengths cover the coils only. Add the lead lengths and the jumpers between coils, plus a margin for the first turns.
        </div>
      </section>

      <section>
        <h3>Layout</h3>
        <div className="wg-layout" data-testid="winding-slot-layout" title="One group per slot. Upper case: current out of the page, toward you (dot); lower case: into the page (cross).">
          slots: {w.slot_layout}
        </div>
        {w.tooth_layout && (
          <div className="wg-layout" style={{ marginTop: 4 }} data-testid="winding-tooth-layout"
            title="One letter per tooth. Upper and lower case are opposite winding senses; '-' is an unwound tooth.">
            teeth: {w.tooth_layout}
          </div>
        )}
      </section>

      <section>
        <div className="row" style={{ justifyContent: "space-between", marginBottom: 6 }}>
          <h3 style={{ margin: 0 }}>Diagram (seen from the lead end)</h3>
          <span className="no-print">
            <Segmented value={phaseFilter}
              options={[{ value: "all", label: "All" }, { value: "A", label: "A" }, { value: "B", label: "B" }, { value: "C", label: "C" }]}
              onChange={(v) => setSelection(v === "all" ? null : { kind: "phase", phase: v })} />
          </span>
        </div>
        {/* many slots need more pixels than the pane has: the diagram keeps a readable size and scrolls */}
        <div className="wg-diagram-wrap" tabIndex={g.slots > 24 ? 0 : undefined} data-testid="winding-diagram-wrap"
          style={{ ["--wd-min" as string]: g.slots > 24 ? `${Math.min(1100, g.slots * 22)}px` : "0px" }}>
          <WindingDiagram geometry={g} winding={w} />
        </div>
        {g.slots > 24 && <div className="hint no-print" style={{ textAlign: "center" }}>With {g.slots} slots the diagram is drawn large: scroll it, or maximize the results with ⤢ at the top right.</div>}
        <div className="wg-legend">
          <span><span className="phase-dot phase-A" />Phase A</span>
          <span><span className="phase-dot phase-B" />Phase B</span>
          <span><span className="phase-dot phase-C" />Phase C</span>
          <span>⊗ into the page · ⊙ out of the page (positive phase current)</span>
          {w.concentrated && <span>↺ CCW · ↻ CW seen from the air gap</span>}
          {!w.concentrated && <span>Arcs: end turns joining the two sides of a coil</span>}
          <span>Dashed circle: rotor magnet surface</span>
        </div>
      </section>

      <section>
        <h3>Unrolled slots</h3>
        <StripDiagram geometry={g} winding={w} />
      </section>

      <section>
        <div className="row" style={{ justifyContent: "space-between", marginBottom: 6 }}>
          <h3 style={{ margin: 0 }}>Step by step</h3>
          <span className="row">
            <span className="muted" data-testid="winding-progress">{nDone} of {guide.totalCoils} coils wound</span>
            <span className="wg-progress" aria-hidden><div style={{ width: `${(100 * nDone) / Math.max(guide.totalCoils, 1)}%` }} /></span>
            <button className="btn no-print" onClick={check.reset} disabled={nDone === 0} data-testid="winding-reset">Reset ticks</button>
          </span>
        </div>
        <div style={{ display: "grid", gap: 10 }}>
          {guide.phases.map((ph) => (
            <div className="wg-phase" key={ph.phase} style={{ opacity: phaseFilter === "all" || phaseFilter === ph.phase ? 1 : 0.35 }}>
              <header>
                <span><span className={`phase-dot phase-${ph.phase}`} />Phase {ph.phase}</span>
                <span className="muted">{ph.paths.length > 1 ? `${ph.paths.length} parallel paths` : "one series chain"} · {plan.turns_per_coil} turns per coil{plan.strands_in_hand > 1 ? ` · ${plan.strands_in_hand} strands in hand` : ""}</span>
              </header>
              <table className="data">
                <thead>
                  <tr>
                    <th style={{ width: 28 }}>Done</th><th>#</th><th>{w.concentrated ? "Tooth" : "Coil"}</th><th>Sense</th>
                    <th title="Starting at the lead end the wire goes down the first slot and comes back through the second.">Down → back</th>
                    <th>Turns</th><th>Connection</th>
                  </tr>
                </thead>
                <tbody onMouseLeave={() => setHover(null)}>
                  {ph.paths.map((p) => [
                    ph.paths.length > 1 && (
                      <tr className="path-head" key={`h${p.path}`}><td colSpan={7}>Path {p.path}: {p.startLead} → {p.finishLead}</td></tr>
                    ),
                    ...p.rows.map((r) => {
                      const isDone = check.done.has(r.coil);
                      const hl = focus?.kind === "coil" && focus.index === r.coil;
                      return (
                        <tr key={r.coil} data-testid={`winding-step-${r.coil}`}
                          className={`${isDone ? "done" : ""} ${hl ? "hl" : ""}`}
                          onMouseEnter={() => setHover({ kind: "coil", index: r.coil })}
                          onClick={(e) => { if ((e.target as HTMLElement).tagName !== "INPUT") setSelection(selection?.kind === "coil" && selection.index === r.coil ? null : { kind: "coil", index: r.coil }); }}>
                          <td><input type="checkbox" checked={isDone} onChange={() => check.toggle(r.coil)} aria-label={`${r.where} wound`} /></td>
                          <td>{r.order}</td>
                          <td className="where">{r.where}</td>
                          <td className="sense"><span className="glyph" aria-hidden>{SENSE_GLYPH[r.sense]}</span>{r.sense}</td>
                          <td>slot {r.down} → slot {r.back}</td>
                          <td>{r.turns}</td>
                          <td className="note">{r.note}</td>
                        </tr>
                      );
                    }),
                  ])}
                </tbody>
              </table>
              {ph.parallelNote && <div className="wg-note">{ph.parallelNote}</div>}
            </div>
          ))}
        </div>
      </section>

      <section>
        <h3>Joining the phases</h3>
        <ul className="wg-list" data-testid="winding-join">{guide.phaseJoin.map((t) => <li key={t}>{t}</li>)}</ul>
      </section>

      <section>
        <h3>How to read this guide</h3>
        <ul className="wg-list muted">{guide.convention.map((t) => <li key={t}>{t}</li>)}</ul>
      </section>
    </div>
  );
}
