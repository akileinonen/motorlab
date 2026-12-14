import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useStore, completeDesign, type ResultsTab } from "./store";
import { Notice } from "./ui";
import { ParamPanel } from "./panels/ParamPanel";
import { Viewport3D } from "./viewport/Viewport3D";
import { WindingGuide } from "./winding/WindingGuide";
import { SummaryTab } from "./results/SummaryTab";
import { EmfTab } from "./results/EmfTab";
import { TorqueTab } from "./results/TorqueTab";
import { FieldTab } from "./results/FieldTab";
import { EfficiencyTab } from "./results/EfficiencyTab";
import { OperatingPointTab } from "./results/OperatingPointTab";
import { FemTab } from "./fem/FemTab";
import { Fem3dTab } from "./fem3d/Fem3dTab";
import { BuildTab } from "./build/BuildTab";
import { DesignerTab } from "./designer/DesignerTab";
import type { Design } from "./types";
import { isPreview, previewDetail } from "./preview";

function PreviewBanner() {
  const mode = useStore((s) => s.previewMode);
  if (mode === "off") return null;
  return (
    <div className="preview-banner" data-testid="preview-banner" data-mode={mode}>
      {mode === "loading" && <><span className="spinner" /> Web preview: showing precomputed results for the presets while the simulator loads in your browser (about 40 MB, can take a minute). Edits are not recomputed until then.</>}
      {mode === "live" && <>● Web preview, live: the motorlab Python simulator is running in your browser. Every edit is recomputed.</>}
      {mode === "precomputed" && <>
        <b>Web preview, not live:</b> the numbers are precomputed for the five presets and do not follow your edits (the 3D model does).
        The in-browser simulator could not start{previewDetail() ? <> (<span className="mono" data-testid="preview-detail">{previewDetail().slice(0, 300)}</span>)</> : null}.
        For live simulation run <span className="mono">python ui/server/serve.py --open</span> on your computer.
      </>}
    </div>
  );
}

const TABS: { id: ResultsTab; label: string; title: string }[] = [
  { id: "summary", label: "Summary", title: "Key numbers, losses and warnings for this design" },
  { id: "winding", label: "Winding guide", title: "Coil-by-coil instructions and the winding diagram" },
  { id: "emf", label: "Back-EMF", title: "Voltage the spinning motor generates" },
  { id: "torque", label: "Torque", title: "Torque over one electrical period, ripple and cogging" },
  { id: "field", label: "Field", title: "Air-gap field and tooth flux (analytic model)" },
  { id: "fem", label: "Flux lines (FEM)", title: "Finite-element field solution of the cross-section" },
  { id: "fem3d", label: "3D field", title: "3D finite-element field: stack ends, end turns, magnet overhang" },
  { id: "efficiency", label: "Efficiency map", title: "Efficiency over speed and torque" },
  { id: "operating", label: "Operating point", title: "Everything at one speed and torque" },
  { id: "build", label: "Build files", title: "Drawings, winding sheet and files for making the motor" },
  { id: "designer", label: "Design for me", title: "Say what the motor must do and let the optimizer propose designs" },
];

const LS_HINT = "motorlab.hint.v1";
const LS_PARAMS = "motorlab.params.hidden";
const lsGet = (k: string) => { try { return localStorage.getItem(k); } catch { return null; } };
const lsSet = (k: string, v: string) => { try { localStorage.setItem(k, v); } catch { /* private mode */ } };

/** What a number or a symbol on screen means. Opened from the top bar. */
function About(props: { onClose: () => void }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    ref.current?.focus();
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") props.onClose(); };
    const click = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) props.onClose(); };
    window.addEventListener("keydown", key);
    window.addEventListener("mousedown", click);
    return () => { window.removeEventListener("keydown", key); window.removeEventListener("mousedown", click); };
  }, [props]);
  return (
    <div className="about" role="dialog" aria-label="About motorlab and its conventions" tabIndex={-1} ref={ref} data-testid="about">
      <div className="about-head">
        <h3>motorlab: conventions</h3>
        <button className="btn icon" onClick={props.onClose} aria-label="Close">✕</button>
      </div>
      <p>A design tool for three-phase permanent-magnet (brushless) motors that you wind yourself. Change a number on the left; the 3D model and every result follow.</p>
      <dl>
        <dt>Units</dt>
        <dd>Lengths in mm, angles in degrees, speed in rpm, torque in N·m, current in A, voltage in V, flux density in T. Sine-drive currents and voltages are peak values unless marked RMS. Saved files store SI units (meters).</dd>
        <dt>Numbering</dt>
        <dd>Slots, teeth, coils and magnets are numbered from 1, counter-clockwise, looking at the lead end of the motor (the end where the wires come out, facing you in the 3D view). Tooth <i>n</i> sits between slot <i>n</i> and slot <i>n</i>+1.</dd>
        <dt>Winding direction</dt>
        <dd>CW and CCW are what you see when you look at the tooth from the air gap, toward the tooth face. Wind every coil with the listed direction and the phases come out right.</dd>
        <dt>Dot and cross</dt>
        <dd>In the winding diagram a dot (•) is a coil side whose current flows toward you for positive phase current, a cross (×) flows away from you.</dd>
        <dt>North and south</dt>
        <dd>A magnet is named by the pole on the face that looks at the air gap. Colors always come with a letter or a label.</dd>
        <dt>How results are computed</dt>
        <dd>Summary, Back-EMF, Torque, Field, Efficiency map and Operating point are fast analytic estimates (magnetic circuit with saturation and slotting corrections). Expect roughly ±10 % on a well-proportioned motor. The Flux lines (FEM) tab solves the 2D field with finite elements, which is slower and is the reference to trust when the two disagree. The 3D field tab solves the whole motor in 3D and adds what happens at the stack ends: flux lost there, end-turn inductance and magnet overhang. Manufacturing tolerances are in none of them.</dd>
        <dt>Keys</dt>
        <dd>Ctrl+Z undo, Ctrl+Shift+Z redo. In the 3D view: drag to orbit, wheel to zoom, right-drag to pan, click a part to select it.</dd>
      </dl>
    </div>
  );
}

function TopBar(props: { paramsHidden: boolean; toggleParams: () => void }) {
  const s = useStore();
  const fileRef = useRef<HTMLInputElement>(null);
  const [importError, setImportError] = useState<string | null>(null);
  const [about, setAbout] = useState(false);
  const save = () => {
    if (!s.design) return;
    const g = s.design.geometry;
    const blob = new Blob([JSON.stringify(s.design, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `motor-${g.slots}s${g.poles}p.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  };
  const open = async (f: File) => {
    try {
      let d: unknown;
      try { d = JSON.parse(await f.text()); } catch { throw new Error("the file is not valid JSON."); }
      if (!s.catalog) throw new Error("the server is not ready yet.");
      const { design, notes } = importDesign(d, s.catalog.default_design);
      s.setDesign(design);
      setImportError(notes.length ? `Opened ${f.name}. ${notes.join(" ")}` : null);
    } catch (e) {
      setImportError(`Could not open ${f.name}: ${(e as Error).message}`);
    }
  };
  const down = s.serverError !== null;
  const invalid = s.evalStatus === "error" && !down;
  return (
    <div className="topbar no-print">
      <span className="brand" title="motorlab: design and simulate hand-wound brushless motors">motorlab</span>
      <button className={`btn icon ${props.paramsHidden ? "" : "active"}`} onClick={props.toggleParams} aria-pressed={!props.paramsHidden}
        data-testid="toggle-params" title={props.paramsHidden ? "Show the parameters" : "Hide the parameters to give the views more room"} aria-label="Show or hide the parameters">☰</button>
      <select aria-label="Load a preset design" data-testid="preset" title="Start from a ready-made motor" value="" onChange={(e) => {
        const p = s.catalog?.presets.find((p) => p.name === e.target.value);
        if (p) { s.setDesign(p.design); setImportError(null); }
      }}>
        <option value="" disabled>Load preset…</option>
        {s.catalog?.presets.map((p) => <option key={p.name} value={p.name} title={p.description}>{p.name}</option>)}
      </select>
      <button className="btn" onClick={() => fileRef.current?.click()} title="Open a design saved as JSON">Open…</button>
      {!isPreview() && <button className="btn" onClick={save} disabled={!s.design} data-testid="save-json" title="Save this design as a JSON file">Save JSON</button>}
      <input ref={fileRef} type="file" accept="application/json,.json" hidden data-testid="open-file"
        onChange={(e) => { const f = e.target.files?.[0]; if (f) void open(f); e.target.value = ""; }} />
      <button className="btn icon" onClick={s.undo} disabled={!s.past.length} title="Undo (Ctrl+Z)" aria-label="Undo" data-testid="undo">↶</button>
      <button className="btn icon" onClick={s.redo} disabled={!s.future.length} title="Redo (Ctrl+Shift+Z)" aria-label="Redo" data-testid="redo">↷</button>
      {importError && (
        <span className="import-msg" role="alert" data-testid="import-message" title={importError}>
          {importError.startsWith("Could not") ? "✕ " : "! "}{importError}
          <button className="linkish" onClick={() => setImportError(null)} aria-label="Dismiss this message">✕</button>
        </span>
      )}
      <span className="spacer" />
      <span className="muted status-text" data-testid="eval-status" role="status">
        {down ? <span className="st-bad">✕ server offline</span>
          : s.evalStatus === "loading" || (s.stale && !invalid) ? <><span className="spinner" /> computing…</>
          : invalid ? <span className="st-bad">✕ invalid design</span>
          : s.evalStatus === "ok" ? "✓ up to date" : ""}
      </span>
      <span className="about-wrap">
        <button className={`btn ${about ? "active" : ""}`} onClick={() => setAbout(!about)} aria-expanded={about} data-testid="about-button"
          title="Units, numbering, winding direction and how the results are computed">About</button>
        {about && <About onClose={() => setAbout(false)} />}
      </span>
      <button className="btn icon" onClick={() => s.setTheme(s.theme === "dark" ? "light" : "dark")} data-testid="theme-toggle"
        title={s.theme === "dark" ? "Switch to the light theme" : "Switch to the dark theme"} aria-label="Switch theme">{s.theme === "dark" ? "☀" : "☾"}</button>
    </div>
  );
}

const isObj = (x: unknown): x is Record<string, unknown> => typeof x === "object" && x !== null && !Array.isArray(x);

/** Turn the content of an opened file into a complete design. Missing fields take
 *  the defaults, unknown fields are dropped; both are reported, wrong types refuse the file. */
export function importDesign(raw: unknown, base: Design): { design: Design; notes: string[] } {
  if (!isObj(raw) || !isObj(raw.geometry) || !isObj(raw.winding)) {
    throw new Error("it is not a motorlab design (a design file has a \"geometry\" and a \"winding\" section).");
  }
  const missing: string[] = [], unknown: string[] = [];
  const section = <K extends "geometry" | "winding" | "drive" | "thermal">(k: K): Design[K] => {
    const src = raw[k], ref = base[k] as unknown as Record<string, unknown>;
    if (src === undefined) { missing.push(k); return base[k]; }
    if (!isObj(src)) throw new Error(`"${k}" must be a section with named values.`);
    const out: Record<string, unknown> = { ...ref };
    for (const key of Object.keys(ref)) {
      if (!(key in src)) { missing.push(`${k}.${key}`); continue; }
      const v = src[key], r = ref[key];
      const okType = typeof r === "number" || r === null ? v === null || (typeof v === "number" && Number.isFinite(v)) : typeof v === typeof r;
      if (!okType) throw new Error(`"${k}.${key}" should be a ${typeof r === "number" ? "number" : typeof r}, but the file has ${JSON.stringify(v)}.`);
      out[key] = v;
    }
    for (const key of Object.keys(src)) if (!(key in ref)) unknown.push(`${k}.${key}`);
    return out as unknown as Design[K];
  };
  const name = (k: "magnet" | "steel" | "rotor_steel"): string => {
    const v = raw[k];
    if (v === undefined) { missing.push(k); return base[k]; }
    if (typeof v !== "string") throw new Error(`"${k}" should be a material name.`);
    return v;
  };
  const design = completeDesign({
    geometry: section("geometry"), winding: section("winding"), drive: section("drive"), thermal: section("thermal"),
    magnet: name("magnet"), steel: name("steel"), rotor_steel: name("rotor_steel"),
  }, base);
  for (const key of Object.keys(raw)) if (!(key in base) && key !== "machine_type") unknown.push(key);
  const list = (xs: string[]) => xs.slice(0, 4).join(", ") + (xs.length > 4 ? ` and ${xs.length - 4} more` : "");
  const notes: string[] = [];
  if (missing.length) notes.push(`Missing values were filled with defaults: ${list(missing)}.`);
  if (unknown.length) notes.push(`Unknown values were ignored: ${list(unknown)}.`);
  return { design, notes };
}

function useSplit(initial: number, sign: 1 | -1) {
  const [w, setW] = useState(initial);
  const cur = useRef(initial);
  /** `shown` is the width on screen now, which can be less than the stored wish on a small window. */
  const onDown = (e: React.PointerEvent, shown: number) => {
    e.preventDefault();
    const x0 = e.clientX;
    const el = e.currentTarget as HTMLElement;
    el.classList.add("drag");
    document.body.classList.add("dragging");
    const move = (ev: PointerEvent) => { if (sign === -1) dragged.right = true; cur.current = Math.max(120, shown + sign * (ev.clientX - x0)); setW(cur.current); };
    const up = () => {
      el.classList.remove("drag");
      document.body.classList.remove("dragging");
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  };
  const nudge = (d: number, shown: number) => { if (sign === -1) dragged.right = true; setW(Math.max(120, shown + d)); };
  return [w, onDown, nudge] as const;
}

function useWindowWidth() {
  const [w, setW] = useState(window.innerWidth);
  useEffect(() => {
    const on = () => setW(window.innerWidth);
    window.addEventListener("resize", on);
    return () => window.removeEventListener("resize", on);
  }, []);
  return w;
}

const MIN_LEFT = 270, MAX_LEFT = 520, MIN_VIEW = 300, MIN_RIGHT = 340;

/** Pane widths that fit the window: the 3D view keeps at least MIN_VIEW, then results and parameters give way. */
export function fitPanes(win: number, wantLeft: number, wantRight: number, leftHidden: boolean) {
  const avail = win - (leftHidden ? 5 : 10);
  const view = Math.max(MIN_VIEW, Math.round(0.3 * win)); // what the 3D view should keep when the others can give way
  let left = leftHidden ? 0 : Math.min(MAX_LEFT, Math.max(MIN_LEFT, wantLeft));
  let right = Math.max(MIN_RIGHT, Math.min(wantRight, avail - left - view));
  if (!leftHidden) left = Math.max(MIN_LEFT, Math.min(left, avail - right - view));
  // a splitter dragged on purpose may squeeze the view down to its minimum, never below
  const wish = Math.max(MIN_RIGHT, Math.min(wantRight, avail - left - MIN_VIEW));
  if (wish > right && wantRight > right && dragged.right) right = wish;
  return { left, right };
}
/** Set once the user has moved a splitter: from then on their widths win over the automatic share. */
const dragged = { right: false };

function Hint() {
  const [show, setShow] = useState(() => lsGet(LS_HINT) !== "1");
  const preview = useStore((s) => s.previewMode !== "off");
  if (!show || preview) return null;
  return (
    <div className="hint-bar no-print" data-testid="first-run-hint" role="note">
      <span><b>New here?</b> Pick a motor from <b>Load preset…</b> or change any number on the left: the 3D model and the results follow. Press <b>▶ Run</b> under the 3D view to watch it turn, and open <b>Winding guide</b> to see how to wind it.</span>
      <button className="btn" onClick={() => { lsSet(LS_HINT, "1"); setShow(false); }} data-testid="hint-dismiss">Got it</button>
    </div>
  );
}

export function App() {
  const init = useStore((s) => s.init);
  const theme = useStore((s) => s.theme);
  const serverError = useStore((s) => s.serverError);
  const retry = useStore((s) => s.retry);
  const design = useStore((s) => s.design);
  const evaluation = useStore((s) => s.evaluation);
  const invalid = useStore((s) => s.evalStatus === "error" && !!s.evalError && !s.serverError);
  const tab = useStore((s) => s.tab);
  const setTab = useStore((s) => s.setTab);
  const maximized = useStore((s) => s.maximized);
  const setMaximized = useStore((s) => s.setMaximized);
  const win = useWindowWidth();
  const [paramsHidden, setParamsHidden] = useState(() => lsGet(LS_PARAMS) === "1");
  const [wantLeft, leftDown, leftNudge] = useSplit(Math.round(Math.min(340, Math.max(MIN_LEFT, window.innerWidth * 0.25))), 1);
  const [wantRight, rightDown, rightNudge] = useSplit(Math.round(Math.min(760, Math.max(MIN_RIGHT, window.innerWidth * 0.4))), -1);
  const { left, right } = fitPanes(win, wantLeft, wantRight, paramsHidden);
  const tabsRef = useRef<HTMLDivElement>(null);

  useEffect(() => { void init(); }, [init]);
  useEffect(() => { document.documentElement.dataset.theme = theme; }, [theme]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (e.key === "Escape" && useStore.getState().maximized && !document.querySelector(".about")) { useStore.getState().setMaximized(null); return; }
      if (t.tagName === "SELECT" || t.tagName === "TEXTAREA") return;
      if ((e.ctrlKey || e.metaKey) && (e.key.toLowerCase() === "z" || e.key.toLowerCase() === "y")) {
        e.preventDefault();
        if (e.shiftKey || e.key.toLowerCase() === "y") useStore.getState().redo(); else useStore.getState().undo();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  // keep the active tab in view when the tab row scrolls or wraps
  useLayoutEffect(() => {
    tabsRef.current?.querySelector<HTMLElement>(".tab.active")?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
  }, [tab, right, maximized]);

  const toggleParams = () => setParamsHidden((h) => { lsSet(LS_PARAMS, h ? "0" : "1"); return !h; });
  const showLeft = !paramsHidden && !maximized;
  // hidden panes are display:none and take no grid track
  const cols = maximized ? "minmax(0, 1fr)" : `${showLeft ? `${left}px 5px ` : ""}minmax(0, 1fr) 5px ${right}px`;
  const hide = (h: boolean) => (h ? { display: "none" } : undefined);
  const splitKey = (nudge: (d: number, shown: number) => void, shown: number, sign: number) => (e: React.KeyboardEvent) => {
    if (e.key === "ArrowLeft") { e.preventDefault(); nudge(-24 * sign, shown); }
    if (e.key === "ArrowRight") { e.preventDefault(); nudge(24 * sign, shown); }
  };

  return (
    <div className="app">
      <TopBar paramsHidden={paramsHidden} toggleParams={toggleParams} />
      <PreviewBanner />
      {serverError && design && (
        <div className="offline-bar no-print" role="alert" data-testid="server-banner">
          <span><b>✕ The motorlab server is not answering.</b> {evaluation ? "Results on screen are the last ones computed and do not follow your edits. " : ""}Start it again with <span className="mono">python ui/server/serve.py</span>; this page reconnects by itself.</span>
          <button className="btn" onClick={retry} data-testid="server-retry">Retry now</button>
        </div>
      )}
      {design && <Hint />}
      {!design ? (
        <div className="pad">
          {serverError
            ? <div data-testid="server-banner"><Notice level="error">{serverError} This page keeps trying and loads by itself once the server answers. <button className="btn" onClick={retry} data-testid="server-retry">Retry now</button></Notice></div>
            : <span className="muted"><span className="spinner" /> Loading…</span>}
        </div>
      ) : (
        <div className="main" style={{ gridTemplateColumns: cols }} data-maximized={maximized ?? ""}>
          <div className="pane print-hide" data-testid="param-pane" style={hide(!showLeft)}><ParamPanel /></div>
          <div className="splitter" role="separator" aria-orientation="vertical" aria-label="Resize the parameters pane" tabIndex={0} style={hide(!showLeft)}
            onPointerDown={(e) => leftDown(e, left)} onKeyDown={splitKey(leftNudge, left, 1)} data-testid="split-left" />
          <div className="pane print-hide" data-testid="viewport-pane" style={hide(maximized === "results")}>
            <Viewport3D />
          </div>
          <div className="splitter" role="separator" aria-orientation="vertical" aria-label="Resize the results pane" tabIndex={0} style={hide(!!maximized)}
            onPointerDown={(e) => rightDown(e, right)} onKeyDown={splitKey(rightNudge, right, -1)} data-testid="split-right" />
          <div className="pane" data-testid="results-pane" style={hide(maximized === "view")}>
            <div className="tabs-row no-print">
              <div className="tabs" role="tablist" aria-label="Results" ref={tabsRef}>
                {TABS.map((t) => (
                  <button key={t.id} role="tab" aria-selected={tab === t.id} data-testid={`tab-${t.id}`} title={t.title}
                    className={`tab ${tab === t.id ? "active" : ""}`} onClick={() => setTab(t.id)}>{t.label}</button>
                ))}
              </div>
              <button className="btn icon max-btn" data-testid="max-results" aria-pressed={maximized === "results"}
                title={maximized === "results" ? "Restore the three panes (Esc)" : "Maximize the results"}
                aria-label={maximized === "results" ? "Restore the three panes" : "Maximize the results"}
                onClick={() => setMaximized(maximized === "results" ? null : "results")}>{maximized === "results" ? "⤡" : "⤢"}</button>
            </div>
            {invalid && evaluation && tab !== "build" && tab !== "designer" && (
              <div className="stale-bar" data-testid="stale-banner" role="status">
                <b>! Last valid design shown.</b> The inputs on the left are not a valid motor right now, so everything here still describes the design before that change.
              </div>
            )}
            <div className={`pane-scroll ${invalid && evaluation ? "is-stale" : ""}`} role="tabpanel" aria-label={TABS.find((t) => t.id === tab)?.label}>
              {tab === "summary" && <SummaryTab />}
              {tab === "winding" && <WindingGuide />}
              {tab === "emf" && <EmfTab />}
              {tab === "torque" && <TorqueTab />}
              {tab === "field" && <FieldTab />}
              {tab === "efficiency" && <EfficiencyTab />}
              {tab === "operating" && <OperatingPointTab />}
              {tab === "fem" && <FemTab />}
              {tab === "fem3d" && <Fem3dTab />}
              {tab === "build" && <BuildTab />}
              {tab === "designer" && <DesignerTab />}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
