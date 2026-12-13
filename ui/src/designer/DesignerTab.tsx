// "Design for me" tab: say what the motor must do, the optimizer
// (motorlab.opt, the same tools an AI assistant gets over MCP) proposes
// designs, and any of them opens in the viewer with one click.
import { useEffect, useMemo, useState, type ReactNode } from "react";
import "./designer.css";
import { useStore, completeDesign } from "../store";
import { isPreview } from "../preview";
import { Notice } from "../ui";
import { Status } from "../results/common";
import type { OptCandidate, OptResults, OptSchemaProp } from "../types";
import { useOpt } from "./optStore";
import { ParetoChart } from "./ParetoChart";
import {
  assistantPrompt, enumLabel, fieldGroups, fieldInfo, fmtDuration, fmtMetric, fmtNum, isNumeric, metricHeader, metricInfo,
  rationaleText, remaining, tightest, toRequirements,
} from "./format";

const BUDGETS = [
  { value: 200, label: "Quick look (200 designs, about a minute)" },
  { value: 600, label: "Normal (600 designs, a few minutes)" },
  { value: 2000, label: "Thorough (2000 designs)" },
];

function Card(p: { title: string; sub?: ReactNode; actions?: ReactNode; children: ReactNode; testId?: string }) {
  return (
    <section className="bk-card" data-testid={p.testId}>
      <header>
        <div>
          <h3>{p.title}</h3>
          {p.sub && <div className="hint">{p.sub}</div>}
        </div>
        {p.actions && <div className="row">{p.actions}</div>}
      </header>
      <div className="bk-card-body">{p.children}</div>
    </section>
  );
}

function ReqField(p: { name: string; prop: OptSchemaProp; value: string; error?: string; onChange: (v: string) => void }) {
  const info = fieldInfo(p.name);
  const id = `req-${p.name}`;
  const dflt = p.prop.default !== undefined ? String(p.prop.default) : "";
  return (
    <label className="ds-field" htmlFor={id} title={p.prop.description}>
      <span className="ds-label">{info.label}</span>
      <span className="ds-input">
        {p.prop.enum ? (
          <select id={id} data-testid={id} value={p.value || dflt} onChange={(e) => p.onChange(e.target.value)}>
            {p.prop.enum.map((o) => <option key={o} value={o}>{enumLabel(o)}</option>)}
          </select>
        ) : (
          <input id={id} data-testid={id} type="text" inputMode={isNumeric(p.prop) ? "decimal" : "text"} value={p.value}
            placeholder={dflt || "auto"} className={p.error ? "invalid" : ""} aria-invalid={!!p.error}
            onChange={(e) => p.onChange(e.target.value)} />
        )}
        {info.unit && <span className="u">{info.unit}</span>}
      </span>
      {p.error && <span className="ds-err">{p.error}</span>}
    </label>
  );
}

function RequirementsForm() {
  const { schema, values, objectives, budget, touched, starting, status } = useOpt();
  const { setValue, toggleObjective, setBudget, start, resetForm } = useOpt.getState();
  const [more, setMore] = useState(false);
  if (!schema) return null;
  const groups = fieldGroups(schema.schema);
  const { errors } = toRequirements(schema.schema, values, objectives);
  const shown = touched ? errors : {};
  const running = status?.state === "running";
  const field = (k: string) => (
    <ReqField key={k} name={k} prop={schema.schema.properties[k]} value={values[k] ?? ""} error={shown[k]} onChange={(v) => setValue(k, v)} />
  );
  return (
    <Card title="What should the motor do?" testId="designer-form"
      sub="Fill in what you know. Empty fields are chosen for you, and the choices are listed after you start."
      actions={<button type="button" className="btn" onClick={resetForm} title="Back to the example values">Reset</button>}>
      <div className="ds-grid">{groups.main.map(field)}</div>
      <fieldset className="ds-goals">
        <legend>Goals (one to three)</legend>
        {Object.entries(schema.objective_names).map(([name, o]) => {
          const m = metricInfo(o.metric);
          return (
            <label key={name} className="ds-goal" title={`${o.sense === "max" ? "Highest" : "Lowest"} ${m.label.toLowerCase()}`}>
              <input type="checkbox" data-testid={`goal-${name}`} checked={objectives.includes(name)}
                disabled={!objectives.includes(name) && objectives.length >= 3} onChange={() => toggleObjective(name)} />
              {o.sense === "max" ? "High" : "Low"} {m.label.toLowerCase()}
            </label>
          );
        })}
        {shown.objectives && <span className="ds-err">{shown.objectives}</span>}
      </fieldset>
      <div>
        <button type="button" className="btn" aria-expanded={more} data-testid="designer-more" onClick={() => setMore(!more)}>
          {more ? "Hide" : "Show"} more options ({groups.more.length})
        </button>
      </div>
      {more && <div className="ds-grid">{groups.more.map(field)}</div>}
      <div className="row">
        <select value={budget} data-testid="designer-budget" aria-label="How hard to search" onChange={(e) => setBudget(Number(e.target.value))}>
          {BUDGETS.map((b) => <option key={b.value} value={b.value}>{b.label}</option>)}
        </select>
        <button type="button" className="btn primary" data-testid="designer-start" disabled={starting || running} onClick={() => void start()}>
          {starting ? "Starting…" : running ? "Searching…" : "Find designs"}
        </button>
        {touched && Object.keys(errors).length > 0 && <span className="ds-err" data-testid="designer-form-error">Some fields need attention.</span>}
      </div>
    </Card>
  );
}

function fmtAssumption(key: string, v: unknown): string {
  if (typeof v !== "number") return String(v);
  if (key === "max_fill") return `${fmtNum(v * 100, 0)} %`;
  const info = fieldInfo(key);
  return `${fmtNum(v, Number.isInteger(v) ? 0 : undefined)}${info.unit ? ` ${info.unit}` : ""}`;
}

function RunCard() {
  const { study, info, status, starting, studies } = useOpt();
  const { more } = useOpt.getState();
  if (!study || !status) return null;
  const p = status.progress;
  const n = p?.n_evals ?? 0;
  const budget = p?.budget ?? status.budget ?? 0;
  const frac = budget > 0 ? Math.min(1, n / budget) : 0;
  const left = status.state === "running" ? remaining(n, budget, p?.elapsed_s) : null;
  const description = info?.description || studies?.studies.find((s) => s.name === study)?.description || "";
  const assumptions = Object.entries(info?.assumptions ?? {});
  return (
    <Card title={`Search: ${study}`} sub={description} testId="designer-run"
      actions={status.state !== "running" && (
        <button type="button" className="btn" data-testid="designer-continue" disabled={starting} onClick={() => void more()}
          title="Run again, starting from the best designs found so far">Search more</button>
      )}>
      <div className="row" data-testid="designer-state" data-state={status.state}>
        {status.state === "running" && <Status level="warning">Searching</Status>}
        {status.state === "done" && <Status level="good">Finished</Status>}
        {status.state === "failed" && <Status level="critical">Failed</Status>}
        {status.state === "interrupted" && <Status level="serious">Interrupted</Status>}
        <span className="ds-bar" role="progressbar" aria-valuemin={0} aria-valuemax={budget} aria-valuenow={n}><span style={{ width: `${frac * 100}%` }} /></span>
        <span data-testid="designer-progress">{n} of {budget} designs tried, {p?.n_feasible ?? 0} meet every limit</span>
        <span className="hint">
          {fmtDuration(p?.elapsed_s)}{left !== null ? `, about ${fmtDuration(left)} left` : ""}
        </span>
      </div>
      {status.state === "failed" && <Notice level="error">{status.error || "The run stopped with an error."}</Notice>}
      {status.state === "interrupted" && <Notice level="warning">The run was interrupted. The designs tried so far are kept, and "Search more" continues from them.</Notice>}
      {status.state === "done" && n > 0 && (p?.n_feasible ?? 0) === 0 && (
        <Notice level="warning">No design met every limit. The table shows the closest ones and what they break. Try a larger diameter or stack, lower torque, or better cooling.</Notice>
      )}
      {info?.notes.map((t) => <Notice key={t} level="info">{t}</Notice>)}
      {assumptions.length > 0 && (
        <details className="ds-details">
          <summary>Choices made for you ({assumptions.length})</summary>
          <dl className="bk-kv">
            {assumptions.map(([k, v]) => <div key={k}><dt>{fieldInfo(k).label}</dt><dd>{fmtAssumption(k, v)}</dd></div>)}
          </dl>
        </details>
      )}
    </Card>
  );
}

const KEY_COLUMNS = ["turns_per_coil", "wire_diameter_mm", "strands", "insulated_fill", "kv_rpm_per_V", "op_T_winding_C"];

function useOpenDesign() {
  const [opened, setOpened] = useState<number | null>(null);
  const open = (c: OptCandidate) => {
    const s = useStore.getState();
    if (!s.catalog) return;
    s.setDesign(completeDesign(c.design, s.catalog.default_design));
    setOpened(c.index);
  };
  return { opened, open };
}

function Candidates(p: { results: OptResults }) {
  const { results } = p;
  const selected = useOpt((s) => s.selected);
  const { select } = useOpt.getState();
  const { opened, open } = useOpenDesign();
  const objKeys = results.objectives.map((o) => o.key);
  const extra = KEY_COLUMNS.filter((k) => !objKeys.includes(k) && results.candidates.some((c) => c.key_metrics[k] !== undefined));
  const cand = results.candidates.find((c) => c.index === selected) ?? null;
  const pareto = results.kind === "pareto_front";
  return (
    <>
      <Card title={pareto ? "Proposed designs" : "Best designs"} testId="designer-results"
        sub={pareto
          ? "No design is best at every goal, so these are the best trade-offs. Click one to see why, then open it in the viewer."
          : "Ranked by the goal. Click one to see why, then open it in the viewer."}>
        {results.note && <Notice level="info">{results.note}</Notice>}
        {pareto && results.objectives.length >= 2 && (
          <ParetoChart results={results} selected={selected} onSelect={select} />
        )}
        <div className="bk-scroll">
          <table className="data ds-table" data-testid="designer-table" data-evals={results.n_evals}>
            <thead>
              <tr>
                <th />
                {objKeys.map((k) => <th key={k} className="num">{metricHeader(k)}</th>)}
                {extra.map((k) => <th key={k} className="num">{metricHeader(k)}</th>)}
                <th>Meets limits</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {results.candidates.map((c, i) => (
                <tr key={c.index} className={c.index === selected ? "hl" : ""} data-testid={`designer-row-${i}`} onClick={() => select(c.index)}>
                  <td className="nowrap">
                    <button type="button" className="ds-pick" aria-pressed={c.index === selected} onClick={() => select(c.index)}>
                      {String.fromCharCode(65 + (i % 26))}
                    </button>
                    {c.knee && <span className="ds-knee" title="Gives up the least on every goal">Best compromise</span>}
                  </td>
                  {objKeys.map((k) => <td key={k} className="num"><b>{fmtMetric(k, c.objectives[k], false)}</b></td>)}
                  {extra.map((k) => <td key={k} className="num">{fmtMetric(k, c.key_metrics[k], false)}</td>)}
                  <td>{c.feasible ? <Status level="good">Yes</Status> : <Status level="critical">{c.violated.length} broken</Status>}</td>
                  <td className="nowrap">
                    <button type="button" className="btn" data-testid={`designer-open-${i}`} onClick={(e) => { e.stopPropagation(); select(c.index); open(c); }}>
                      {opened === c.index ? "Opened ✓" : "Open"}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
      {cand && (
        <Card title={`Design ${String.fromCharCode(65 + (results.candidates.indexOf(cand) % 26))}${cand.knee ? " (best compromise)" : ""}`} testId="designer-detail"
          sub={rationaleText(cand.rationale)}
          actions={<button type="button" className="btn primary" data-testid="designer-open" onClick={() => open(cand)}>
            {opened === cand.index ? "Opened in the viewer ✓" : "Open in the viewer"}
          </button>}>
          {opened === cand.index && (
            <Notice level="info">This design is now the one in the 3D view and in every other tab. Undo (Ctrl+Z) brings back the previous one.</Notice>
          )}
          {cand.warnings.map((w) => <Notice key={w} level="warning">{w}</Notice>)}
          <dl className="bk-kv">
            {Object.entries(cand.key_metrics).map(([k, v]) => (
              <div key={k}><dt>{metricInfo(k).label}</dt><dd>{fmtMetric(k, v)}</dd></div>
            ))}
          </dl>
          <div className="bk-scroll">
            <table className="data ds-table" data-testid="designer-constraints">
              <thead><tr><th>Limit</th><th className="num">Value</th><th /><th className="num">Allowed</th><th>Status</th><th className="num">Margin</th></tr></thead>
              <tbody>
                {tightest(cand, cand.constraints.length).map((k) => (
                  <tr key={`${k.name}-${k.op}`}>
                    <td>{k.name.charAt(0).toUpperCase() + k.name.slice(1)}</td>
                    <td className="num">{fmtNum(k.value)}</td>
                    <td className="ds-op">{k.op === "<=" ? "≤" : k.op === ">=" ? "≥" : k.op}</td>
                    <td className="num">{fmtNum(Object.is(k.limit, -0) ? 0 : k.limit)}</td>
                    <td>{!k.satisfied ? <Status level="critical">Broken</Status>
                      : (k.normalised_margin ?? 1) < 0.05 ? <Status level="warning">At the limit</Status> : <Status level="good">OK</Status>}</td>
                    <td className="num">{k.normalised_margin === null ? "–" : `${fmtNum(k.normalised_margin * 100, 0)} %`}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </>
  );
}

function CopyBox(p: { text: string; testId: string; multiline?: boolean }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(p.text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch { /* clipboard blocked: the text stays selectable */ }
  };
  return (
    <div className="ds-copy">
      <pre data-testid={p.testId} className={p.multiline ? "multi" : ""}>{p.text}</pre>
      <button type="button" className="btn" onClick={() => void copy()}>{copied ? "Copied ✓" : "Copy"}</button>
    </div>
  );
}

function AssistantCard() {
  const { schema, values, objectives, budget } = useOpt();
  const prompt = useMemo(() => {
    if (!schema) return "";
    return assistantPrompt(toRequirements(schema.schema, values, objectives).requirements, budget);
  }, [schema, values, objectives, budget]);
  if (!schema) return null;
  return (
    <Card title="Let an AI assistant do it" testId="designer-assistant"
      sub="The same search is available to an assistant such as Claude Code as a set of tools. It can read the notes, try variations and explain its choice.">
      <div>1. Connect the tools once, from the motorlab folder:</div>
      <CopyBox text={schema.mcp_command} testId="designer-mcp" />
      <div>2. Ask for a motor. This prompt carries the requirements from the form above:</div>
      <CopyBox text={prompt} testId="designer-prompt" multiline />
      <div className="hint">Searches the assistant runs from the same folder appear under "Earlier searches" below, so you can open its designs here.</div>
    </Card>
  );
}

function StudiesCard() {
  const { studies, study } = useOpt();
  const [error, setError] = useState<string | null>(null);
  const list = (studies?.studies ?? []).filter((s) => s.runs.length > 0);
  if (!list.length) return null;
  const openStudy = (name: string) => {
    setError(null);
    useOpt.getState().open(name).catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)));
  };
  return (
    <Card title="Earlier searches" testId="designer-studies"
      actions={<button type="button" className="btn" onClick={() => void useOpt.getState().refreshStudies()}>Refresh</button>}>
      {error && <Notice level="error">{error}</Notice>}
      <div className="bk-scroll">
        <table className="data ds-table">
          <tbody>
            {list.map((s) => (
              <tr key={s.name} className={s.name === study ? "hl" : ""}>
                <td className="nowrap"><b>{s.name}</b></td>
                <td>{s.description}</td>
                <td className="nowrap">{s.runs.length} {s.runs.length === 1 ? "run" : "runs"}</td>
                <td className="nowrap"><button type="button" className="btn" disabled={s.name === study} onClick={() => openStudy(s.name)}>{s.name === study ? "Shown" : "Show"}</button></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

export function DesignerTab() {
  const { schema, schemaError, error, results, status } = useOpt();
  useEffect(() => { if (!isPreview()) void useOpt.getState().init(); }, []);
  if (isPreview()) {
    return <Notice level="info">The design search runs many simulations in parallel, so it is only available in the local app: python ui/server/serve.py --open</Notice>;
  }
  if (schemaError) return <Notice level="error">{schemaError}</Notice>;
  if (!schema) return <div className="hint">Loading…</div>;
  return (
    <div className="bk ds" data-testid="designer">
      <RequirementsForm />
      {error && <Notice level="error"><span data-testid="designer-error">{error}</span></Notice>}
      <RunCard />
      {results && results.candidates.length > 0 && <Candidates results={results} />}
      {!results && status?.state === "running" && <div className="hint">The first proposals appear here after a few seconds.</div>}
      <AssistantCard />
      <StudiesCard />
    </div>
  );
}
