// "Build files" tab: everything motorlab.buildkit produces for the bench, the
// laser cutter and the 3D printer. The plan (JSON + two SVG diagrams) follows
// the design live; the file package is only written when asked for.
import { useEffect, useMemo, useState, type ReactNode } from "react";
import "./build.css";
import { api } from "../api";
import { useStore } from "../store";
import { useSim } from "../useSim";
import { isPreview } from "../preview";
import { Notice, Segmented } from "../ui";
import { SimFrame, Status } from "../results/common";
import type { BuildFiles, BuildPlan, BuildPlanResult } from "../types";
import {
  checklistKey, fileTestId, fillStatus, fmtBytes, fmtNumber, fmtOhm, fmtScalar, groupFiles, toCsv, toRows, type Row,
} from "./format";

type Naming = "ABC" | "UVW" | "RST";
const LS_NAMING = "motorlab.build.naming";

// ---- small typed views of the loosely typed plan -----------------------------
type Dict = Record<string, unknown>;
const dict = (v: unknown): Dict => (v !== null && typeof v === "object" && !Array.isArray(v) ? (v as Dict) : {});
const list = (v: unknown): unknown[] => (Array.isArray(v) ? v : []);
const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const str = (v: unknown): string => (v === null || v === undefined ? "" : String(v));

function Card(p: { title: string; sub?: ReactNode; actions?: ReactNode; children: ReactNode; testId?: string }) {
  return (
    <section className="bk-card" data-testid={p.testId}>
      <header>
        <div>
          <h3>{p.title}</h3>
          {p.sub && <div className="hint">{p.sub}</div>}
        </div>
        {p.actions && <div className="row no-print">{p.actions}</div>}
      </header>
      <div className="bk-card-body">{p.children}</div>
    </section>
  );
}

function KV(p: { rows: Row[]; wide?: boolean }) {
  return (
    <dl className={p.wide ? "bk-kv wide" : "bk-kv"}>
      {p.rows.map((r) => (
        <div key={r.key}>
          <dt>{r.label}</dt>
          <dd>{r.value}</dd>
        </div>
      ))}
    </dl>
  );
}

function downloadBlob(text: string, name: string, type: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

function openBlob(text: string, type: string) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  window.open(url, "_blank", "noopener");
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

// ---- downloads ---------------------------------------------------------------
function Downloads(p: { designKey: string; naming: Naming }) {
  const design = useStore((s) => s.evaluation?.design ?? null);
  const [state, setState] = useState<{ data: BuildFiles | null; key: string; loading: boolean; error: string | null }>(
    { data: null, key: "", loading: false, error: null });
  const preview = isPreview();
  const stale = !!state.data && state.key !== p.designKey;

  const generate = () => {
    if (!design) return;
    const key = p.designKey;
    setState((s) => ({ ...s, loading: true, error: null }));
    api.buildFiles(design, { naming: p.naming }).then(
      (data) => setState({ data, key, loading: false, error: null }),
      (e: Error) => setState((s) => ({ ...s, loading: false, error: e.message })),
    );
  };

  if (preview) {
    return (
      <Card title="Downloads" testId="build-downloads">
        <Notice level="info">
          The files (printable guide, bill of materials, DXF for cutting, STEP and STL solids) are written by the local server.
          Run <span className="mono">python ui/server/serve.py --open</span> on your computer to generate and download them.
        </Notice>
      </Card>
    );
  }

  const groups = state.data ? groupFiles(state.data.files) : [];
  const guide = state.data?.files.find((f) => f.path === "winding_guide.html");
  const total = state.data?.files.reduce((a, f) => a + f.bytes, 0) ?? 0;
  return (
    <Card title="Downloads" testId="build-downloads"
      sub="Printable guide, bill of materials, lamination and fixture drawings (DXF), solids (STEP) and printable meshes (STL)."
      actions={<>
        <button type="button" className={`btn ${state.data && !stale ? "" : "primary"}`} data-testid="build-generate" onClick={generate} disabled={state.loading || !design}>
          {state.loading ? <><span className="spinner" /> Writing files…</> : state.data ? (stale ? "Regenerate for the current design" : "Regenerate") : "Generate files"}
        </button>
        {state.data && !stale && <>
          <a className="btn primary" data-testid="build-zip" href={state.data.zip_url} download={state.data.zip_name}>Download everything (.zip)</a>
          {guide && <a className="btn" data-testid="build-open-guide" href={guide.url} target="_blank" rel="noopener">Open printable guide</a>}
        </>}
      </>}>
      {state.error && <Notice level="error">{state.error}</Notice>}
      {!state.data && !state.error && <div className="muted">Nothing written yet. “Generate files” takes about a second.</div>}
      {stale && <Notice level="warning">The design or the lead naming changed since these files were written. Regenerate before downloading.</Notice>}
      {state.data && (
        <div className={stale ? "bk-stale" : ""} data-testid="build-file-list" data-stale={stale ? "1" : "0"}>
          {groups.map((g) => (
            <div key={g.group} className="bk-filegroup">
              <h4>{g.group}</h4>
              <table className="data bk-files">
                <tbody>
                  {g.files.map((f) => (
                    <tr key={f.path}>
                      <td className="mono name">
                        {stale
                          ? <span>{f.path}</span>
                          : <a href={f.url} download={f.path.split("/").pop()} data-testid={fileTestId(f.path)}>{f.path}</a>}
                      </td>
                      <td className="desc">{f.description}</td>
                      <td className="size">{fmtBytes(f.bytes)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ))}
          <div className="hint">{state.data.files.length} files, {fmtBytes(total)} in total. Drawings are in millimetres.</div>
        </div>
      )}
    </Card>
  );
}

// ---- diagrams ----------------------------------------------------------------
function Diagram(p: { title: string; svg: string; testId: string; fileName: string; note?: string }) {
  return (
    <Card title={p.title} sub={p.note} actions={<>
      <button type="button" className="btn" onClick={() => openBlob(p.svg, "image/svg+xml")}>Open full size</button>
      {!isPreview() && <button type="button" className="btn" onClick={() => downloadBlob(p.svg, p.fileName, "image/svg+xml")}>Download SVG</button>}
    </>}>
      {/* The build kit draws for a white page, so the diagram sits on white in both themes. */}
      <div className="bk-svg" data-testid={p.testId} dangerouslySetInnerHTML={{ __html: p.svg }} />
    </Card>
  );
}

// ---- steps with a tick-off checklist --------------------------------------------
function Steps(p: { plan: BuildPlan; storageKey: string }) {
  const [done, setDone] = useState<Record<string, boolean>>({});
  useEffect(() => {
    try {
      setDone(JSON.parse(localStorage.getItem(p.storageKey) ?? "{}") as Record<string, boolean>);
    } catch {
      setDone({});
    }
  }, [p.storageKey]);
  const save = (next: Record<string, boolean>) => {
    setDone(next);
    try { localStorage.setItem(p.storageKey, JSON.stringify(next)); } catch { /* private mode */ }
  };
  const ids: string[] = [];
  for (const s of p.plan.steps) {
    const items = list(s.items);
    if (items.length) items.forEach((_, i) => ids.push(`s${s.n}.i${i}`));
    else ids.push(`s${s.n}`);
  }
  const nDone = ids.filter((id) => done[id]).length;
  const toggle = (id: string) => save({ ...done, [id]: !done[id] });
  return (
    <Card title="Step by step" testId="build-steps"
      sub="Tick things off as you go. The ticks are remembered on this computer for this winding."
      actions={<>
        <span className="muted" data-testid="build-steps-progress">{nDone} of {ids.length} done</span>
        <span className="bk-progress" aria-hidden><span style={{ width: `${ids.length ? (100 * nDone) / ids.length : 0}%` }} /></span>
        <button type="button" className="btn" onClick={() => save({})} disabled={nDone === 0}>Reset</button>
      </>}>
      <ol className="bk-steps">
        {p.plan.steps.map((s) => {
          const items = list(s.items);
          const stepId = `s${s.n}`;
          const allItems = items.length > 0 && items.every((_, i) => done[`${stepId}.i${i}`]);
          const stepDone = items.length ? allItems : !!done[stepId];
          return (
            <li key={s.n} className={`${stepDone ? "done" : ""} kind-${s.kind}`}>
              <div className="head">
                {items.length === 0
                  ? <input type="checkbox" checked={!!done[stepId]} onChange={() => toggle(stepId)} aria-label={`Step ${s.n} done`} />
                  : <span className="tick" aria-hidden>{stepDone ? "✓" : ""}</span>}
                <span className="n">{s.n}</span>
                <span className="title">{s.title}</span>
              </div>
              <p>{s.text}</p>
              {items.length > 0 && (
                <ul>
                  {items.map((it, i) => {
                    const id = `${stepId}.i${i}`;
                    return (
                      <li key={i} className={done[id] ? "done" : ""}>
                        <label>
                          <input type="checkbox" checked={!!done[id]} onChange={() => toggle(id)} />
                          <span>{typeof it === "string" ? it : fmtScalar(it)}</span>
                        </label>
                      </li>
                    );
                  })}
                </ul>
              )}
            </li>
          );
        })}
      </ol>
    </Card>
  );
}

// ---- coil table ----------------------------------------------------------------
function Coils(p: { plan: BuildPlan }) {
  const phases = p.plan.phases.map(dict);
  const concentrated = !!p.plan.summary.concentrated;
  return (
    <Card title="Coils" sub="Slot and tooth numbers count from 1, counter-clockwise seen from the lead end. S = start lead, F = finish lead.">
      <div className="bk-scroll">
        <table className="data">
          <thead>
            <tr>
              <th>Coil</th><th>{concentrated ? "Tooth" : "Slots"}</th><th>Start slot</th><th>Finish slot</th>
              <th title="Winding sense seen from the air gap, looking at the tooth face">Direction</th><th>Turns</th><th>Wire</th><th>Resistance</th>
            </tr>
          </thead>
          <tbody>
            {phases.map((ph) => list(ph.paths).map(dict).map((path) => {
              const coils = list(path.coils).map(dict);
              const jumpers = list(path.jumpers).map(dict);
              return [
                <tr key={`${str(ph.phase)}-${str(path.path)}-h`} className="bk-pathhead">
                  <td colSpan={8}>
                    Phase {str(ph.phase)}{list(ph.paths).length > 1 ? `, path ${str(path.path)}` : ""}: start lead <b>{str(path.start_lead)}</b>, finish lead <b>{str(path.end_lead)}</b>
                    {num(path.cut_length_m) !== null && <span className="muted"> · cut {fmtNumber(num(path.cut_length_m)!, 3)} m · {fmtOhm(num(path.resistance_ohm))}</span>}
                  </td>
                </tr>,
                ...coils.map((c, i) => {
                  const j = jumpers[i];
                  const dir = str(c.direction);
                  return (
                    <tr key={str(c.id)}>
                      <td><b>{str(c.id)}</b></td>
                      <td className="nowrap">{concentrated ? str(c.tooth) : list(c.slots).join(" → ")}</td>
                      <td>{str(c.start_slot)}</td>
                      <td>{str(c.finish_slot)}</td>
                      <td className="bk-dir"><span className="glyph" aria-hidden>{dir === "CW" ? "↻" : "↺"}</span>{dir}</td>
                      <td>{str(c.turns)}</td>
                      <td className="nowrap">{num(c.wire_length_m) !== null ? `${fmtNumber(num(c.wire_length_m)!, 3)} m` : "–"}</td>
                      <td>
                        {fmtOhm(num(c.resistance_ohm))}
                        {j && <div className="hint">then jumper to slot {str(j.to_slot)}{num(j.length_m) !== null ? `, ${fmtNumber(num(j.length_m)! * 1e3, 2)} mm` : ""}{j.sleeve ? ", in sleeving" : ""}</div>}
                      </td>
                    </tr>
                  );
                }),
              ];
            }))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

// ---- slot fill meter -------------------------------------------------------------
function FillMeter(p: { fill: Dict }) {
  const ins = num(p.fill.insulated_fill) ?? 0;
  const cu = num(p.fill.copper_fill) ?? 0;
  const st = fillStatus(num(p.fill.level) ?? 0);
  const MAX = 0.8;
  const pos = (v: number) => `${Math.min(100, (100 * v) / MAX)}%`;
  return (
    <div className="bk-fill">
      <div className="bk-fill-head">
        <span className="big" data-testid="build-fill">{(100 * ins).toFixed(0)} %</span>
        <Status level={st.level}>{st.word}</Status>
      </div>
      <div className="bk-meter" role="img" aria-label={`Insulated wire fills ${(100 * ins).toFixed(0)} percent of the lined slot: ${st.word}`}>
        <span className="bar" style={{ width: pos(ins) }} />
        {[0.4, 0.5, 0.6, 0.68].map((m) => <span key={m} className="mark" style={{ left: pos(m) }}><i>{Math.round(m * 100)}</i></span>)}
      </div>
      <div className="hint">{str(p.fill.verdict)}. Bare copper fills {(100 * cu).toFixed(0)} % of the gross slot.</div>
      <div className="hint">{str(p.fill.limits)}</div>
    </div>
  );
}

// ---- resistance --------------------------------------------------------------------
function Resistance(p: { r: Dict }) {
  const ll = dict(p.r.line_to_line_ohm);
  const act = dict(p.r.line_to_line_active_ohm);
  const temps = dict(p.r.at_other_temperatures);
  const pairs = Object.keys(ll);
  const four = dict(p.r.four_wire_test);
  const mv = dict(four.expected_mV);
  const star = p.r.terminal_to_star_point_ohm ? dict(p.r.terminal_to_star_point_ohm) : null;
  const faults = list(p.r.faults).map(dict);
  return (
    <Card title="Resistance check" sub={`What the meter should read between two motor leads at ${fmtScalar(p.r.temperature_C)} °C, leads and jumpers included.`} testId="build-resistance">
      <div className="bk-scroll">
        <table className="data">
          <thead><tr><th>Between</th><th>Expected</th><th>Coils only</th>{four.current_A !== undefined && <th>4-wire at {fmtScalar(four.current_A)} A</th>}</tr></thead>
          <tbody>
            {pairs.map((k) => (
              <tr key={k}>
                <td><b>{k}</b></td>
                <td data-testid={`build-r-${k}`}>{fmtOhm(num(ll[k]))}</td>
                <td>{fmtOhm(num(act[k]))}</td>
                {four.current_A !== undefined && <td>{num(mv[k]) !== null ? `${fmtNumber(num(mv[k])!, 3)} mV` : "–"}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="hint">Tolerance: {str(p.r.tolerance).replace("+-", "±")}</div>
      {str(four.how) && <div className="hint">Four-wire test: {str(four.how)}</div>}
      <KV rows={[
        { key: "coil", label: "One coil", value: fmtOhm(num(p.r.coil_ohm)), unit: "Ω" },
        { key: "path", label: "One path", value: fmtOhm(num(p.r.path_ohm)), unit: "Ω" },
        ...Object.entries(dict(p.r.phase_ohm)).map(([k, v]) => ({ key: `ph${k}`, label: `Phase ${k}`, value: fmtOhm(num(v)), unit: "Ω" })),
        ...(star ? Object.entries(star).map(([k, v]) => ({ key: `sp${k}`, label: `${k} to star point`, value: fmtOhm(num(v)), unit: "Ω" })) : []),
      ]} />
      {Object.keys(temps).length > 0 && (
        <div className="bk-scroll">
          <table className="data">
            <thead><tr><th>Copper temperature</th>{pairs.map((k) => <th key={k}>{k}</th>)}</tr></thead>
            <tbody>
              {Object.entries(temps).map(([t, row]) => (
                <tr key={t}><td>{t} °C</td>{pairs.map((k) => <td key={k}>{fmtOhm(num(dict(row)[k]))}</td>)}</tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {faults.length > 0 && (
        <div className="bk-scroll">
          <table className="data bk-faults">
            <thead><tr><th>If the meter shows</th><th>The likely cause is</th></tr></thead>
            <tbody>{faults.map((f, i) => <tr key={i}><td>{str(f.reading)}</td><td>{str(f.cause)}</td></tr>)}</tbody>
          </table>
        </div>
      )}
    </Card>
  );
}

// ---- the tab -------------------------------------------------------------------------
function PlanView(p: { res: BuildPlanResult; naming: Naming; designKey: string }) {
  const { plan } = p.res;
  const s = plan.summary;
  const wire = plan.wire;
  const sim = dict(plan.checks.simulator);
  const conn = plan.connection;
  const stepsKey = checklistKey(s.scheme, s.turns_per_coil, p.naming, s.parallel_paths, s.connection);
  const [copied, setCopied] = useState(false);
  const bomCsv = useMemo(
    () => toCsv(["item", "quantity", "unit", "spec", "note"], plan.bom.map((b) => [b.item, b.quantity, b.unit, b.spec, b.note])),
    [plan.bom]);
  const copyBom = () => {
    navigator.clipboard.writeText(bomCsv).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1800); }, () => setCopied(false));
  };
  const warnings = list(plan.warnings);
  return (
    <>
      <div className="bk-identity" data-testid="build-identity">
        {str(s.scheme) && <span className="mono scheme" title={str(plan.conventions.scheme)}>{str(s.scheme)}</span>}
        <span>
          <b>{str(s.slots)} slots / {str(s.poles)} poles</b>, {str(s.rotor_type)} rotor, {str(s.turns_per_coil)} turns per coil
          {Number(s.strands_in_hand) > 1 ? `, ${str(s.strands_in_hand)} wires in hand` : ""}, {str(s.connection)}
          {Number(s.parallel_paths) > 1 ? `, ${str(s.parallel_paths)} parallel paths` : ""}
        </span>
        <span className="muted">{str(s.family)}</span>
      </div>
      {warnings.map((w, i) => <Notice key={i} level="warning">{typeof w === "string" ? w : str(dict(w).message) || fmtScalar(w)}</Notice>)}

      <Downloads designKey={p.designKey} naming={p.naming} />

      <div className="bk-two">
        <Diagram title="Winding diagram" svg={p.res.winding_svg} testId="build-winding-svg" fileName="winding_diagram.svg"
          note={`${str(plan.conventions.view)}; ${str(plan.conventions.polarity_marks)}`} />
        <Diagram title="Connection diagram" svg={p.res.connection_svg} testId="build-connection-svg" fileName="connection_diagram.svg"
          note="Coil order per phase and path, and how the leads join." />
      </div>

      <Steps plan={plan} storageKey={stepsKey} />
      <Coils plan={plan} />

      <div className="bk-two">
        <Card title="Wire" testId="build-wire">
          <KV rows={[
            { key: "d", label: "Bare diameter", value: `${fmtScalar(wire.bare_diameter_mm)} mm (about AWG ${fmtScalar(wire.awg_equivalent)})`, unit: "" },
            { key: "di", label: "Over the enamel", value: `${fmtScalar(wire.insulated_diameter_mm)} mm, grade ${fmtScalar(wire.insulation_grade)}`, unit: "" },
            { key: "st", label: "Wires in hand", value: fmtScalar(wire.strands_in_hand), unit: "" },
            { key: "a", label: "Copper area per turn", value: fmtScalar(wire.copper_area_mm2, "mm²"), unit: "" },
            { key: "mtl", label: "Mean turn length", value: `${fmtScalar(wire.mean_turn_length_mm, "mm")} (end turn ${fmtScalar(wire.end_turn_length_mm, "mm")})`, unit: "" },
            { key: "lc", label: "Length per coil", value: fmtScalar(wire.length_per_coil_m, "m"), unit: "" },
            { key: "lp", label: "Length per path", value: fmtScalar(wire.length_per_path_m, "m"), unit: "" },
            { key: "cut", label: "Cut per path", value: `${fmtScalar(wire.cut_length_per_path_m, "m")} × ${fmtScalar(wire.pieces_to_cut)} pieces`, unit: "" },
            { key: "buy", label: "Wire to buy", value: `${fmtScalar(wire.length_to_buy_m, "m")}, ${fmtScalar(wire.mass_to_buy_g, "g")}`, unit: "" },
            { key: "in", label: "In the motor", value: `${fmtScalar(wire.total_length_m, "m")}, ${fmtScalar(wire.copper_mass_g, "g")} of copper`, unit: "" },
            { key: "rm", label: "Resistance per metre", value: fmtOhm(num(wire.resistance_per_m_ohm)), unit: "" },
          ]} />
        </Card>
        <Card title="Slot fill" testId="build-slot-fill">
          <FillMeter fill={plan.slot_fill} />
          <KV rows={toRows(plan.slot_fill, { skip: ["copper_fill", "insulated_fill", "verdict", "level", "limits", "layer_plan.note"] })} />
          {str(dict(plan.slot_fill.layer_plan).note) && <div className="hint">Layer plan: {str(dict(plan.slot_fill.layer_plan).note)}.</div>}
        </Card>
      </div>

      <Resistance r={plan.resistance} />

      <div className="bk-two">
        <Card title="Check against the simulator" testId="build-sim-checks" sub={str(sim.note)}>
          <KV rows={toRows(sim, { skip: ["note"], digits: 4 })} />
        </Card>
        <Card title="Connection" testId="build-connection">
          <table className="data">
            <tbody>
              {conn.terminals.map((t) => (
                <tr key={t.terminal}><td><b>Motor lead {t.terminal}</b></td><td>{t.join.length > 1 ? `join ${t.join.join(" + ")}` : t.join.join("")}</td></tr>
              ))}
              {conn.joints.map((j) => (
                <tr key={j.name}><td><b>{j.name.charAt(0).toUpperCase() + j.name.slice(1)}</b></td><td>join {j.join.join(" + ")}{j.insulate ? ", then insulate" : ""}</td></tr>
              ))}
            </tbody>
          </table>
          <KV wide rows={[
            { key: "type", label: "Type", value: `${conn.type}${conn.parallel_paths > 1 ? `, ${conn.parallel_paths} parallel paths` : ""}`, unit: "" },
            { key: "rot", label: "Rotation", value: `${conn.rotation.direction_from_lead_end} seen from the lead end, with phase order ${conn.rotation.phase_order}`, unit: "" },
          ]} />
          <div className="hint">{conn.rotation.note}</div>
        </Card>
      </div>

      <Card title="Bill of materials" testId="build-bom"
        actions={<button type="button" className="btn" onClick={copyBom} data-testid="build-bom-copy">{copied ? "Copied" : "Copy as CSV"}</button>}>
        <div className="bk-scroll">
          <table className="data">
            <thead><tr><th>Item</th><th>Quantity</th><th>Specification</th><th>Note</th></tr></thead>
            <tbody>
              {plan.bom.map((b, i) => (
                <tr key={i}>
                  <td><b>{b.item}</b></td>
                  <td className="nowrap">{fmtScalar(b.quantity)} {b.unit}</td>
                  <td>{b.spec}</td>
                  <td className="muted">{b.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <Card title="Conventions used in this guide">
        <KV wide rows={toRows(plan.conventions as Dict, { skip: ["indices"] })} />
      </Card>
    </>
  );
}

export function BuildTab() {
  const design = useStore((s) => s.evaluation?.design ?? null);
  const [naming, setNamingState] = useState<Naming>(() => {
    try {
      const v = localStorage.getItem(LS_NAMING);
      return v === "UVW" || v === "RST" ? v : "ABC";
    } catch {
      return "ABC";
    }
  });
  const setNaming = (n: Naming) => {
    setNamingState(n);
    try { localStorage.setItem(LS_NAMING, n); } catch { /* ignore */ }
  };
  const state = useSim<BuildPlanResult, { naming: Naming }>("build_plan", (d, o, sig) => api.buildPlan(d, o, sig), { naming });
  const designKey = useMemo(() => `${naming}|${JSON.stringify(design)}`, [design, naming]);
  return (
    <div className="results bk" data-testid="build-tab">
      <div className="ctl-row">
        <h2 className="bk-title">Build files</h2>
        <span className="ctl" role="group" aria-label="Lead naming">
          <span>Lead names</span>
          <Segmented<Naming> value={naming} onChange={setNaming}
            options={[{ value: "ABC", label: "A B C" }, { value: "UVW", label: "U V W" }, { value: "RST", label: "R S T" }]} />
        </span>
        <span style={{ flex: 1 }} />
        {!isPreview() && <button type="button" className="btn no-print" onClick={() => window.print()} data-testid="build-print">Print</button>}
      </div>
      <SimFrame state={state}>{(res) => <PlanView res={res} naming={naming} designKey={designKey} />}</SimFrame>
    </div>
  );
}
