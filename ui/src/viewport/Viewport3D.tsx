// 3D view of the motor: stator stack, slots and teeth, rotor iron, magnets and
// the winding, coil by coil. The cross-section follows the design instantly;
// coils appear as soon as the server has returned the winding layout.
import { useEffect, useMemo, useRef, useState } from "react";
import { MATERIAL, PHASE_COLOR } from "../colors";
import { drawable } from "../geometry";
import { useStore, type Selection } from "../store";
import type { Evaluation, PhaseName } from "../types";
import { Notice, Segmented } from "../ui";
import { api } from "../api";
import { useSim } from "../useSim";
import type { Waveforms } from "../types";
import { AnimPanel, type AnimPanelHandle } from "./AnimPanel";
import { MotorScene, type AnimState, type CutMode, type DriveData } from "./scene";
import "./viewport.css";

declare global {
  interface Window {
    __motorlabViewport?: {
      coilCount: number; slotCount: number; magnetCount: number;
      anim?: { running: boolean; energized: boolean; rotorAngleDeg: number; currents: number[]; toothMmf: number[] };
    };
  }
}

const PHASES: PhaseName[] = ["A", "B", "C"];

function describe(sel: Selection, ev: Evaluation | null, slots: number, outer = false): string | null {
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
  if (sel.kind === "magnet") return `Magnet ${sel.index + 1} · ${(sel.index % 2 === 0) !== outer ? "north" : "south"} pole facing the gap`;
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
  const panelRef = useRef<AnimPanelHandle>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const [[stageW, stageH], setStage] = useState<[number, number]>([800, 600]);
  const [legendOpen, setLegendOpen] = useState<boolean | null>(null); // null: decide from the room there is
  const [panelOpen, setPanelOpen] = useState<boolean | null>(null);
  const invalid = useStore((s) => s.evalStatus === "error" && !!s.evalError && !s.serverError);
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => { if (el.clientWidth > 0) setStage([el.clientWidth, el.clientHeight]); });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const compact = stageW < 560;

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
    scene.onStats = (s) => { window.__motorlabViewport = { ...window.__motorlabViewport, ...s }; };
    scene.onAnim = (a: AnimState) => {
      panelRef.current?.update(a);
      if (window.__motorlabViewport) {
        window.__motorlabViewport.anim = { running: a.running, energized: a.energized, rotorAngleDeg: a.rotorAngleDeg, currents: a.currents, toothMmf: a.toothMmf };
      }
    };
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
  // phase currents against rotor angle from the core, for the running-motor animation
  const wave = useSim<Waveforms, { n: number }>("viewport-waveforms", (d, o, sig) => api.waveforms(d, o, sig), { n: 360 }, view.energize);
  const drive = useMemo<DriveData | null>(() => {
    const wf = wave.data;
    if (!view.energize || !wf || !coils || !g || !evaluation) return null;
    const ed = evaluation.design;
    // the table must belong to the layout on screen
    if (ed.geometry.poles !== g.poles || ed.geometry.slots !== g.slots || wf.phase_current_A.length !== 3) return null;
    const n = wf.rotor_angle_deg.length;
    const periodDeg = 360 / (g.poles / 2);
    if (n < 12 || Math.abs((wf.rotor_angle_deg[1] - wf.rotor_angle_deg[0]) * n - periodDeg) > 1e-6 * periodDeg) return null;
    let iMax = 0;
    for (const arr of wf.phase_current_A) for (const x of arr) iMax = Math.max(iMax, Math.abs(x));
    if (!(iMax > 0)) return null;
    return { periodDeg, currents: wf.phase_current_A as [number[], number[], number[]], torque: wf.torque_Nm, iMax };
  }, [wave.data, view.energize, coils, g?.poles, g?.slots, evaluation]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { sceneRef.current?.setDrive(drive); }, [drive, ready]);
  // the panel mounts after the first drive data: push the present state into it
  useEffect(() => { const a = sceneRef.current?.anim; if (a && drive) panelRef.current?.update(a); }, [drive, theme, ready]);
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
      const text = describe(hit, st.evaluation, st.design?.geometry.slots ?? 0, st.design?.geometry.rotor_type === "outer");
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
  const chip = (on: boolean, label: string, toggle: () => void, sw?: string, title?: string, id?: string) => (
    <button type="button" className={`vp-chip ${on ? "on" : ""}`} aria-pressed={on} onClick={toggle} title={title ?? `Show or hide: ${label.toLowerCase()}`}
      data-testid={`vp-toggle-${id ?? label.toLowerCase().replace(/\s+/g, "-")}`}>
      {sw && <span className="sw" style={{ background: sw }} />}{label}
    </button>
  );
  const selText = describe(selection, evaluation, g?.slots ?? 0, g?.rotor_type === "outer");

  // overlays fold away by themselves when the stage is too small to show them beside the motor
  const roomy = stageW >= 620 && stageH >= 420;
  const legendShown = legendOpen ?? roomy;
  const panelShown = panelOpen ?? (roomy || (view.spin && stageW >= 520 && stageH >= 380));
  const maximized = useStore((s) => s.maximized);
  const setMaximized = useStore((s) => s.setMaximized);

  return (
    <div className={`vp ${compact ? "compact" : ""}`}>
      {!glError && (
        <div className="vp-bar top no-print" data-testid="vp-toolbar">
          <div className="vp-group" role="group" aria-label="Parts shown">
            {chip(view.showStator, "Stator", () => setView({ showStator: !view.showStator }))}
            {chip(view.showRotor, "Rotor iron", () => setView({ showRotor: !view.showRotor }))}
            {chip(view.showMagnets, "Magnets", () => setView({ showMagnets: !view.showMagnets }))}
            {chip(view.showCoils, "Coils", () => setView({ showCoils: !view.showCoils }))}
            {chip(view.showLabels, "Labels", () => setView({ showLabels: !view.showLabels }), undefined, "Slot, tooth and pole labels")}
          </div>
          <div className="vp-group" role="group" aria-label="Phases shown">
            {PHASES.map((p) => (
              <span key={p}>{chip(view.phaseVisible[p], compact ? p : `Phase ${p}`, () => setView({ phaseVisible: { ...view.phaseVisible, [p]: !view.phaseVisible[p] } }), pc[p], `Show or hide the coils of phase ${p}`, `phase-${p.toLowerCase()}`)}</span>
            ))}
          </div>
          <div className="vp-group" role="group" aria-label="Coil color" title="Color the coils by phase, or by the direction they are wound in">
            <span className="lbl opt">Color</span>
            <Segmented value={view.colorBy} onChange={(v) => setView({ colorBy: v })}
              options={[{ value: "phase", label: "Phase" }, { value: "direction", label: "Direction" }]} />
          </div>
          <div className="vp-group" role="group" aria-label="Camera">
            <span className="lbl opt">View</span>
            <Segmented value={view.camera} onChange={(v) => setView({ camera: v, cameraNonce: view.cameraNonce + 1 })}
              options={[{ value: "iso", label: "3D" }, { value: "front", label: "Axial" }, { value: "side", label: "Side" }]} />
            <button type="button" className="vp-chip on" title="Fit the motor in the view" data-testid="vp-fit" onClick={() => setView({ cameraNonce: view.cameraNonce + 1 })}>Fit</button>
            <button type="button" className="vp-chip on" title="Save the current view as a PNG image" data-testid="vp-png" onClick={snapshot}>PNG</button>
          </div>
          <button type="button" className="btn icon push" data-testid="max-view" aria-pressed={maximized === "view"}
            title={maximized === "view" ? "Restore the three panes (Esc)" : "Maximize the 3D view"}
            aria-label={maximized === "view" ? "Restore the three panes" : "Maximize the 3D view"}
            onClick={() => setMaximized(maximized === "view" ? null : "view")}>{maximized === "view" ? "⤡" : "⤢"}</button>
        </div>
      )}
      <div className="vp-stage" ref={stageRef} data-testid="vp-stage">
        <div className="vp-canvas" ref={hostRef} data-testid="viewport-canvas" role="img"
          aria-label={g ? `3D model of the motor: ${g.slots} slots, ${g.poles} poles, ${g.rotor_type} rotor. Drag to orbit, wheel to zoom, right-drag to pan, click a part to select it.` : "3D model of the motor"}
          onPointerDown={(e) => { down.current = { x: e.clientX, y: e.clientY }; }}
          onPointerUp={onUp} onPointerMove={onMove} onPointerLeave={onLeave} />
        {glError && <div className="vp-msg"><Notice level="warning">{glError} The other panels still work.</Notice></div>}
        {!glError && (
          <>
            {invalid && <div className="vp-stale" data-testid="vp-stale" role="status">! Inputs are not a valid motor: {coils ? "coils and currents are from the last valid design" : "coils are hidden until they are"}</div>}
            <div className="vp-corner tr no-print">
              {drive && wave.data && (
                <>
                  <button type="button" className="vp-fold" data-testid="vp-anim-toggle" aria-expanded={panelShown} aria-controls="vp-anim-panel"
                    title="Phase currents and torque at the present rotor position" onClick={() => { setPanelOpen(!panelShown); if (!panelShown && !roomy) setLegendOpen(false); }}>
                    {panelShown ? "Currents ▾" : "Currents ▸"}
                  </button>
                  <AnimPanel ref={panelRef} drive={drive} theme={theme} torqueMean={wave.data.torque_mean_Nm} mode={wave.data.mode} folded={!panelShown} />
                </>
              )}
            </div>
            <div className="vp-corner br no-print">
              {legendShown && (
                <div className="vp-legend" id="vp-legend" data-testid="vp-legend">
                  {view.showCoils && view.colorBy === "phase" && PHASES.map((p) => (
                    <div className="item" key={p}><span className="sw" style={{ background: pc[p] }} />Phase {p}</div>
                  ))}
                  {view.showCoils && view.colorBy === "direction" && (
                    <>
                      <div className="item"><span className="sw" style={{ background: "#d28e05" }} />Wound one way (+)</div>
                      <div className="item"><span className="sw" style={{ background: "#9887ef" }} />Wound the other way (−)</div>
                    </>
                  )}
                  {view.showCoils && <div className="item">▲ {drive ? "current now · brighter coil = more current" : "current for + phase current"}</div>}
                  {(view.showMagnets || (drive && view.showStator)) && (
                    <>
                      <div className="item"><span className="sw" style={{ background: MATERIAL.magnetN }} />N: north face{drive && view.showStator ? " (magnets, tooth tips)" : ""}</div>
                      <div className="item"><span className="sw" style={{ background: MATERIAL.magnetS }} />S: south face{drive && view.showStator ? " (magnets, tooth tips)" : ""}</div>
                    </>
                  )}
                </div>
              )}
              <button type="button" className="vp-fold" data-testid="vp-legend-toggle" aria-expanded={legendShown} aria-controls="vp-legend"
                onClick={() => { setLegendOpen(!legendShown); if (!legendShown && !roomy) setPanelOpen(false); }}>{legendShown ? "Legend ▾" : "Legend ▸"}</button>
            </div>
            <div className="vp-note">
              {!canDraw && <Notice level="warning">This geometry cannot be drawn; showing the last valid one.</Notice>}
              {canDraw && !coils && view.showCoils && !invalid && <span className="muted">Coils appear once the winding layout is computed.</span>}
              {canDraw && coils && selText && <span className="vp-group" style={{ padding: "3px 8px" }} data-testid="vp-selection">{selText}</span>}
            </div>
            {tip && <div className="vp-tip" style={{ left: tip.x, top: tip.y, transform: tip.flip ? "translate(calc(-100% - 12px), 14px)" : undefined }} role="tooltip">{tip.text}</div>}
          </>
        )}
      </div>
      {!glError && (
        <div className="vp-bar bottom no-print" data-testid="vp-bottombar">
          <div className="vp-group">
            {chip(view.sectionCut, "Section cut", () => setView({ sectionCut: !view.sectionCut }), undefined, "Cut the model open to see inside")}
            {view.sectionCut && (
              <Segmented value={cut} onChange={setCut} options={[{ value: "half", label: "Along axis" }, { value: "mid", label: "Mid-stack" }]} />
            )}
          </div>
          <div className="vp-group" title="Pull the rotor and the stator apart along the shaft">
            <label className="lbl" htmlFor="vp-explode">Explode</label>
            <input id="vp-explode" type="range" min={0} max={1} step={0.01} value={view.explode} onChange={(e) => setView({ explode: Number(e.target.value) })} />
          </div>
          <div className="vp-group" title="Turn the rotor by hand (mechanical angle)">
            <label className="lbl" htmlFor="vp-rotor">Rotor</label>
            <input id="vp-rotor" type="range" min={0} max={360} step={0.5} value={view.rotorAngleDeg} onChange={(e) => setView({ rotorAngleDeg: Number(e.target.value) })} />
            <span className="val">{view.rotorAngleDeg.toFixed(0)}°</span>
          </div>
          <div className="vp-group" role="group" aria-label="Animation">
            <button type="button" className={`vp-chip run ${view.spin ? "on" : ""}`} aria-pressed={view.spin} data-testid="vp-run"
              title="Turn the rotor. With Currents on, the coils and tooth tips follow the phase currents." onClick={() => setView({ spin: !view.spin })}>
              {view.spin ? "❚❚ Pause" : "▶ Run"}
            </button>
            {chip(view.energize, "Currents", () => setView({ energize: !view.energize }), undefined, "Drive the coils with the phase currents and show the stator field on the tooth tips")}
            <select aria-label="Animation speed" title="Animation speed" data-testid="vp-speed" value={String(view.animSpeed)} onChange={(e) => setView({ animSpeed: Number(e.target.value) })}>
              {[0.25, 0.5, 1, 2].map((v) => <option key={v} value={String(v)}>{v}×</option>)}
            </select>
          </div>
        </div>
      )}
    </div>
  );
}
