import { useEffect, useRef, useState } from "react";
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
import { BuildTab } from "./build/BuildTab";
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

const TABS: { id: ResultsTab; label: string }[] = [
  { id: "summary", label: "Summary" },
  { id: "winding", label: "Winding guide" },
  { id: "emf", label: "Back-EMF" },
  { id: "torque", label: "Torque" },
  { id: "field", label: "Field" },
  { id: "fem", label: "Flux lines (FEM)" },
  { id: "efficiency", label: "Efficiency map" },
  { id: "operating", label: "Operating point" },
  { id: "build", label: "Build files" },
];

function TopBar() {
  const s = useStore();
  const fileRef = useRef<HTMLInputElement>(null);
  const [importError, setImportError] = useState<string | null>(null);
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
      const d = JSON.parse(await f.text()) as Partial<Design>;
      if (!d.geometry || !d.winding || !s.catalog) throw new Error("not a motorlab design file");
      s.setDesign(completeDesign(d, s.catalog.default_design));
      setImportError(null);
    } catch (e) {
      setImportError(`Could not open ${f.name}: ${(e as Error).message}`);
    }
  };
  return (
    <div className="topbar no-print">
      <span className="brand">motorlab</span>
      <select aria-label="Preset" value="" onChange={(e) => {
        const p = s.catalog?.presets.find((p) => p.name === e.target.value);
        if (p) s.setDesign(p.design);
      }}>
        <option value="" disabled>Load preset…</option>
        {s.catalog?.presets.map((p) => <option key={p.name} value={p.name} title={p.description}>{p.name}</option>)}
      </select>
      <button className="btn" onClick={() => fileRef.current?.click()}>Open…</button>
      {!isPreview() && <button className="btn" onClick={save} disabled={!s.design}>Save JSON</button>}
      <input ref={fileRef} type="file" accept="application/json,.json" hidden
        onChange={(e) => { const f = e.target.files?.[0]; if (f) void open(f); e.target.value = ""; }} />
      <button className="btn icon" onClick={s.undo} disabled={!s.past.length} title="Undo (Ctrl+Z)" aria-label="Undo">↶</button>
      <button className="btn icon" onClick={s.redo} disabled={!s.future.length} title="Redo (Ctrl+Shift+Z)" aria-label="Redo">↷</button>
      {importError && <span style={{ color: "var(--critical)" }}>{importError}</span>}
      <span className="spacer" />
      <span className="muted" data-testid="eval-status">
        {s.evalStatus === "loading" && <><span className="spinner" /> computing…</>}
        {s.evalStatus === "ok" && !s.stale && "up to date"}
        {s.evalStatus === "error" && !s.serverError && <span style={{ color: "var(--critical)" }}>✕ invalid design</span>}
      </span>
      <button className="btn icon" onClick={() => s.setTheme(s.theme === "dark" ? "light" : "dark")}
        title="Switch light / dark" aria-label="Switch theme">{s.theme === "dark" ? "☀" : "☾"}</button>
    </div>
  );
}

function useSplit(initial: number, min: number, max: number, sign: 1 | -1) {
  const [w, setW] = useState(initial);
  const onDown = (e: React.PointerEvent) => {
    const x0 = e.clientX, w0 = w;
    const el = e.currentTarget as HTMLElement;
    el.classList.add("drag");
    const move = (ev: PointerEvent) => setW(Math.min(max, Math.max(min, w0 + sign * (ev.clientX - x0))));
    const up = () => { el.classList.remove("drag"); window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  };
  return [w, onDown] as const;
}

export function App() {
  const init = useStore((s) => s.init);
  const theme = useStore((s) => s.theme);
  const serverError = useStore((s) => s.serverError);
  const design = useStore((s) => s.design);
  const tab = useStore((s) => s.tab);
  const setTab = useStore((s) => s.setTab);
  const [leftW, leftDown] = useSplit(330, 260, 520, 1);
  const [rightW, rightDown] = useSplit(Math.round(Math.min(760, window.innerWidth * 0.4)), 360, 1400, -1);

  useEffect(() => { void init(); }, [init]);
  useEffect(() => { document.documentElement.dataset.theme = theme; }, [theme]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t.tagName === "INPUT" || t.tagName === "SELECT" || t.tagName === "TEXTAREA") return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) useStore.getState().redo(); else useStore.getState().undo();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <div className="app">
      <TopBar />
      <PreviewBanner />
      {!design ? (
        <div className="pad">
          {serverError
            ? <Notice level="error">{serverError} <button className="btn" onClick={() => void init()}>Retry</button></Notice>
            : <span className="muted"><span className="spinner" /> Loading…</span>}
        </div>
      ) : (
        <div className="main" style={{ gridTemplateColumns: `${leftW}px 5px minmax(240px, 1fr) 5px ${rightW}px` }}>
          <div className="pane print-hide" data-testid="param-pane"><ParamPanel /></div>
          <div className="splitter" onPointerDown={leftDown} />
          <div className="pane print-hide" data-testid="viewport-pane">
            {serverError && <div className="pad"><Notice level="error">{serverError}</Notice></div>}
            <Viewport3D />
          </div>
          <div className="splitter" onPointerDown={rightDown} />
          <div className="pane" data-testid="results-pane">
            <div className="tabs" role="tablist">
              {TABS.map((t) => (
                <button key={t.id} role="tab" aria-selected={tab === t.id} data-testid={`tab-${t.id}`}
                  className={`tab ${tab === t.id ? "active" : ""}`} onClick={() => setTab(t.id)}>{t.label}</button>
              ))}
            </div>
            <div className="pane-scroll" role="tabpanel">
              {tab === "summary" && <SummaryTab />}
              {tab === "winding" && <WindingGuide />}
              {tab === "emf" && <EmfTab />}
              {tab === "torque" && <TorqueTab />}
              {tab === "field" && <FieldTab />}
              {tab === "efficiency" && <EfficiencyTab />}
              {tab === "operating" && <OperatingPointTab />}
              {tab === "fem" && <FemTab />}
              {tab === "build" && <BuildTab />}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
