// 3D view of the motor: stator stack, slots and teeth, rotor iron, magnets and
// the winding, coil by coil. The cross-section follows the design instantly;
// coils appear as soon as the server has returned the winding layout.
import { useEffect, useMemo, useRef, useState } from "react";
import { MATERIAL, PHASE_COLOR } from "../colors";
import { drawable } from "../geometry";
import { useStore, type Selection } from "../store";
import type { Evaluation, PhaseName } from "../types";
import { Notice, Segmented } from "../ui";
import { MotorScene, type CutMode } from "./scene";
import "./viewport.css";

declare global {
  interface Window {
    __motorlabViewport?: { coilCount: number; slotCount: number; magnetCount: number };
  }
}

const PHASES: PhaseName[] = ["A", "B", "C"];

function describe(sel: Selection, ev: Evaluation | null, slots: number): string | null {
  if (!sel) return null;
  if (sel.kind === "slot") {
    const here = ev?.winding.coils.map((c, i) => ({ c, i })).filter(({ c }) => c.slot_in === sel.index || c.slot_out === sel.index) ?? [];
    const what = here.map(({ c, i }) => `coil ${i + 1} (${c.phase})`).join(", ");
    return `Slot ${sel.index + 1}${what ? ` · holds ${what}` : ""}`;
  }
  if (sel.kind === "tooth") {
    const c = ev?.winding.concentrated ? ev.winding.coils.findIndex((c) => c.slot_in === sel.index) : -1;
    return `Tooth ${sel.index + 1} · between slots ${sel.index + 1} and ${((sel.index + 1) % slots) + 1}${c >= 0 ? ` · carries coil ${c + 1}` : ""}`;
  }
  if (sel.kind === "magnet") return `Magnet ${sel.index + 1} · ${sel.index % 2 === 0 ? "north" : "south"} pole facing the gap`;
  if (sel.kind === "phase") return `Phase ${sel.phase}`;
  const c = ev?.winding.coils[sel.index];
  if (!c) return `Coil ${sel.index + 1}`;
  let step: { direction: string; turns: number } | undefined;
  for (const ph of ev?.plan.phases ?? []) for (const p of ph.paths) for (const s of p.coils) if (s.coil === sel.index) step = s;
  const where = ev?.winding.concentrated ? `tooth ${c.slot_in + 1} (slots ${c.slot_in + 1}→${c.slot_out + 1})` : `slots ${c.slot_in + 1}→${c.slot_out + 1}`;
  return `Coil ${sel.index + 1} · phase ${c.phase} · ${where}${step ? ` · wind ${step.direction} seen from the air gap · ${step.turns} turns` : ""}`;
}

const same = (a: Selection, b: Selection) => JSON.stringify(a) === JSON.stringify(b);

export function Viewport3D() {
  const design = useStore((s) => s.design);
  const evaluation = useStore((s) => s.evaluation);
  const view = useStore((s) => s.view);
  const setView = useStore((s) => s.setView);
  const theme = useStore((s) => s.theme);
  const selection = useStore((s) => s.selection);
  const hover = useStore((s) => s.hover);
  const hostRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<MotorScene | null>(null);
  const [glError, setGlError] = useState<string | null>(null);
  const [cut, setCut] = useState<CutMode>("half");
  const [tip, setTip] = useState<{ x: number; y: number; text: string; flip: boolean } | null>(null);
  const [ready, setReady] = useState(0);

  // create / destroy the renderer
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    let scene: MotorScene;
    try {
      scene = new MotorScene(host);
    } catch (e) {
      setGlError("3D view unavailable: this browser could not create a WebGL context.");
      return;
    }
    sceneRef.current = scene;
    scene.onStats = (s) => { window.__motorlabViewport = { ...s }; };
    const ro = new ResizeObserver(() => scene.resize());
    ro.observe(host);
    setReady((n) => n + 1);
    return () => {
      ro.disconnect();
      scene.dispose();
      sceneRef.current = null;
    };
  }, []);

  // coils are valid only while the evaluation describes the same winding layout as the design
  const g = design?.geometry ?? null;
  const w = design?.winding ?? null;
  const coils = useMemo(() => {
    if (!g || !w || !evaluation) return null;
    const ew = evaluation.winding, ed = evaluation.design.winding;
    const ok = ew.slots === g.slots && ew.poles === g.poles && ew.layers === w.layers && ed.coil_span === w.coil_span;
    return ok ? ew.coils : null;
  }, [g?.slots, g?.poles, w?.layers, w?.coil_span, evaluation]); // eslint-disable-line react-hooks/exhaustive-deps
  const canDraw = !!g && drawable(g);

  useEffect(() => {
    if (g && w) sceneRef.current?.build({ geometry: g, winding: w, coils });
  }, [g, w?.layers, w?.end_extension, coils, ready]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { sceneRef.current?.setTheme(theme); }, [theme, ready]);
  useEffect(() => { sceneRef.current?.setView(view, cut); }, [view, cut, ready]);
  useEffect(() => { sceneRef.current?.setHighlight(selection, hover); }, [selection, hover, ready]);
  useEffect(() => { sceneRef.current?.setCamera(view.camera); }, [view.camera, view.cameraNonce, ready]); // eslint-disable-line react-hooks/exhaustive-deps

  // pointer: hover highlight + tooltip, click to select (a drag orbits and does not select)
  const down = useRef<{ x: number; y: number } | null>(null);
  const pending = useRef(0);
  const onMove = (e: React.PointerEvent) => {
    if (e.buttons) { if (tip) setTip(null); return; }
    const { clientX, clientY } = e;
    const host = hostRef.current;
    if (!host || pending.current) return;
    pending.current = requestAnimationFrame(() => {
      pending.current = 0;
      const sc = sceneRef.current;
      if (!sc) return;
      const hit = sc.pick(clientX, clientY);
      const st = useStore.getState();
      if (!same(hit, st.hover)) st.setHover(hit);
      const text = describe(hit, st.evaluation, st.design?.geometry.slots ?? 0);
      const r = host.getBoundingClientRect();
      setTip(text ? { x: clientX - r.left, y: clientY - r.top, text, flip: clientX - r.left > r.width - 330 } : null);
    });
  };
  const onLeave = () => {
    setTip(null);
    if (useStore.getState().hover) useStore.getState().setHover(null);
  };
  const onUp = (e: React.PointerEvent) => {
    const d0 = down.current;
    down.current = null;
    if (!d0 || Math.hypot(e.clientX - d0.x, e.clientY - d0.y) > 4) return;
    const hit = sceneRef.current?.pick(e.clientX, e.clientY) ?? null;
    const st = useStore.getState();
    st.setSelection(same(hit, st.selection) ? null : hit);
  };

  const snapshot = () => {
    const sc = sceneRef.current;
    if (!sc || !g) return;
    sc.renderer.render(sc.scene, sc.camera);
    sc.renderer.domElement.toBlob((b) => {
      if (!b) return;
      const a = document.createElement("a");
      a.href = URL.createObjectURL(b);
      a.download = `motor-${g.slots}s${g.poles}p.png`;
      a.click();
      URL.revokeObjectURL(a.href);
    });
  };

  const pc = PHASE_COLOR[theme];
  const chip = (on: boolean, label: string, toggle: () => void, sw?: string) => (
    <button type="button" className={`vp-chip ${on ? "on" : ""}`} aria-pressed={on} onClick={toggle} data-testid={`vp-toggle-${label.toLowerCase().replace(/\s+/g, "-")}`}>
      {sw && <span className="sw" style={{ background: sw }} />}{label}
    </button>
  );
  const selText = describe(selection, evaluation, g?.slots ?? 0);

  return (
    <div className="vp">
      <div className="vp-canvas" ref={hostRef} data-testid="viewport-canvas"
        onPointerDown={(e) => { down.current = { x: e.clientX, y: e.clientY }; }}
        onPointerUp={onUp} onPointerMove={onMove} onPointerLeave={onLeave} />
      {glError && <div className="vp-msg"><Notice level="warning">{glError} The other panels still work.</Notice></div>}
      {!glError && (
        <>
          <div className="vp-bar top no-print">
            <div className="vp-group" role="group" aria-label="Parts">
              {chip(view.showStator, "Stator", () => setView({ showStator: !view.showStator }))}
              {chip(view.showRotor, "Rotor iron", () => setView({ showRotor: !view.showRotor }))}
              {chip(view.showMagnets, "Magnets", () => setView({ showMagnets: !view.showMagnets }))}
              {chip(view.showCoils, "Coils", () => setView({ showCoils: !view.showCoils }))}
              {chip(view.showLabels, "Labels", () => setView({ showLabels: !view.showLabels }))}
            </div>
            <div className="vp-group" role="group" aria-label="Phases">
              {PHASES.map((p) => (
                <span key={p}>{chip(view.phaseVisible[p], `Phase ${p}`, () => setView({ phaseVisible: { ...view.phaseVisible, [p]: !view.phaseVisible[p] } }), pc[p])}</span>
              ))}
            </div>
            <div className="vp-group">
              <span className="lbl">Colour</span>
              <Segmented value={view.colorBy} onChange={(v) => setView({ colorBy: v })}
                options={[{ value: "phase", label: "Phase" }, { value: "direction", label: "Direction" }]} />
            </div>
            <div className="vp-group">
              <span className="lbl">View</span>
              <Segmented value={view.camera} onChange={(v) => setView({ camera: v, cameraNonce: view.cameraNonce + 1 })}
                options={[{ value: "iso", label: "3D" }, { value: "front", label: "Axial" }, { value: "side", label: "Side" }]} />
              <button type="button" className="vp-chip on" title="Fit the motor in the view" onClick={() => setView({ cameraNonce: view.cameraNonce + 1 })}>Fit</button>
              <button type="button" className="vp-chip on" title="Save the current view as a PNG image" onClick={snapshot}>PNG</button>
            </div>
          </div>
          <div className="vp-bar bottom no-print">
            <div className="vp-group">
              {chip(view.sectionCut, "Section cut", () => setView({ sectionCut: !view.sectionCut }))}
              {view.sectionCut && (
                <Segmented value={cut} onChange={setCut} options={[{ value: "half", label: "Along axis" }, { value: "mid", label: "Mid-stack" }]} />
              )}
            </div>
            <div className="vp-group">
              <label className="lbl" htmlFor="vp-explode">Explode</label>
              <input id="vp-explode" type="range" min={0} max={1} step={0.01} value={view.explode} onChange={(e) => setView({ explode: Number(e.target.value) })} />
            </div>
            <div className="vp-group">
              <label className="lbl" htmlFor="vp-rotor">Rotor</label>
              <input id="vp-rotor" type="range" min={0} max={360} step={0.5} value={view.rotorAngleDeg} onChange={(e) => setView({ rotorAngleDeg: Number(e.target.value) })} />
              <span className="val">{view.rotorAngleDeg.toFixed(0)}°</span>
              {chip(view.spin, "Spin", () => setView({ spin: !view.spin }))}
            </div>
          </div>
          <div className="vp-legend" aria-hidden>
            {view.showCoils && view.colorBy === "phase" && PHASES.map((p) => (
              <div className="item" key={p}><span className="sw" style={{ background: pc[p] }} />Phase {p}</div>
            ))}
            {view.showCoils && view.colorBy === "direction" && (
              <>
                <div className="item"><span className="sw" style={{ background: "#d28e05" }} />Coil sign +</div>
                <div className="item"><span className="sw" style={{ background: "#9887ef" }} />Coil sign −</div>
              </>
            )}
            {view.showCoils && <div className="item">▲ current for + phase current</div>}
            {view.showMagnets && (
              <>
                <div className="item"><span className="sw" style={{ background: MATERIAL.magnetN }} />North pole</div>
                <div className="item"><span className="sw" style={{ background: MATERIAL.magnetS }} />South pole</div>
              </>
            )}
          </div>
          <div className="vp-note">
            {!canDraw && <Notice level="warning">This geometry cannot be drawn; showing the last valid one.</Notice>}
            {canDraw && !coils && view.showCoils && <span className="muted">Coils appear once the winding layout is valid.</span>}
            {canDraw && coils && selText && <span className="vp-group" style={{ padding: "3px 8px" }} data-testid="vp-selection">{selText}</span>}
          </div>
          {tip && <div className="vp-tip" style={{ left: tip.x, top: tip.y, transform: tip.flip ? "translate(calc(-100% - 12px), 14px)" : undefined }} role="tooltip">{tip.text}</div>}
        </>
      )}
    </div>
  );
}
