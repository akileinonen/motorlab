// "3D field": the 3D finite-element solution (motorlab.fem3d). One rotor position or an
// animation over one electrical period, each frame a real solve done as a background job.
// Flux lines traced through the solution, the field on the cut-open motor, slices at any
// height, a point probe, per-region statistics and a ParaView export.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import "../fem/fem.css";
import "./fem3d.css";
import { api } from "../api";
import { isPreview } from "../preview";
import { useStore } from "../store";
import { SERIES } from "../colors";
import { fmt, si } from "../units";
import { Notice, Segmented, Toggle } from "../ui";
import { LineChart } from "../charts/LineChart";
import { Ctl, NumCtl, Status, Tile } from "../results/common";
import { B_RAMP } from "../fem/FemMap";
import { b64ToBytes } from "../fem/femdata";
import type { Design, Evaluation, Fem3dFrame, Fem3dMeta, Fem3dProbe, Fem3dStatus } from "../types";
import { decodeLines, decodePart, decodeSliceGeo, QUANTITY_LABEL, scaleTicks, signedPct, type PartData, type Quantity, type Scales, type SliceGeo } from "./fem3ddata";
import { Fem3dView, LINE_RAMP, PART_LABEL, type Bodies, type FrameView, type PartName, type ViewOptions } from "./Fem3dView";

type Mode = "open" | "load";
type Cut = "0" | "90" | "180";
interface Frame { info: Fem3dFrame; view: FrameView }
interface Result { key: string; job: string; cut: Cut; meta: Fem3dMeta; geo: SliceGeo; frames: (Frame | undefined)[]; done: boolean }

let LAST: Result | null = null; // survives tab switches

const MODES: { value: Mode; label: string }[] = [{ value: "load", label: "Running" }, { value: "open", label: "Magnets only" }];
const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const secs = (s: number) => (s < 90 ? `${Math.max(1, Math.round(s))} s` : `${(s / 60).toFixed(1)} min`);
const reducedMotion = () => typeof window !== "undefined" && !!window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

function decodeFrame(job: string, cut: Cut, f: Fem3dFrame): Frame {
  const parts: Partial<Record<PartName, PartData>> = {};
  for (const n of ["stator", "rotor", "magnet"] as PartName[]) { const p = f.parts[n]; if (p) parts[n] = decodePart(p); }
  const view: FrameView = {
    key: `${job}:${f.index}:${cut}`, parts, lines: decodeLines(f.lines), alphaDeg: f.rotor_angle_deg,
    slice: { b: b64ToBytes(f.slice.b), h: b64ToBytes(f.slice.h), mu: b64ToBytes(f.slice.mu) },
  };
  // keep the numbers, drop the big strings
  const info = { ...f, parts: {}, lines: { ...f.lines, pos: "", b: "", start: "" }, slice: { b: "", h: "", mu: "" } };
  return { info, view };
}

export function Fem3dTab() {
  const ev = useStore((s) => s.evaluation);
  if (isPreview()) return <div className="pad"><Notice level="info">The 3D solver runs in the local app only. Start it with <span className="mono">python ui/server/serve.py --open</span>.</Notice></div>;
  if (!ev) return <div className="pad muted"><span className="spinner" /> Waiting for a valid design…</div>;
  return <Inner ev={ev} />;
}

function Inner({ ev }: { ev: Evaluation }) {
  const theme = useStore((s) => s.theme);
  const epoch = useStore((s) => s.backendEpoch);
  const design = ev.design;

  // ---- what to solve ----
  const [mode, setMode] = useState<Mode>("load");
  const [iPeak, setIPeak] = useState<number | null>(null);
  const [gamma, setGamma] = useState(0);
  const [angle, setAngle] = useState(0);
  const [overhang, setOverhang] = useState(0);
  const [quality, setQuality] = useState<"fast" | "fine">("fast");
  const [compare, setCompare] = useState(true);
  const [nFrames, setNFrames] = useState<"12" | "24" | "36">("12");
  // ---- what to show ----
  const [cut, setCut] = useState<Cut>("90");
  const [quantity, setQuantity] = useState<Quantity>("b");
  const [bodies, setBodies] = useState<Bodies>("field");
  const [showLines, setShowLines] = useState(true);
  const [slice, setSlice] = useState(false);
  const [layer, setLayer] = useState(0);
  const [half, setHalf] = useState(false);
  const [edges, setEdges] = useState(true);
  const [visible, setVisible] = useState<Record<PartName, boolean>>({ stator: true, rotor: true, magnet: true });
  // ---- playback ----
  const [idx, setIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<"0.5" | "1" | "2">("1");

  const [res, setRes] = useState<Result | null>(LAST);
  const [status, setStatus] = useState<Fem3dStatus | null>(null);
  const [busy, setBusy] = useState<null | "solve" | "cut">(null);
  const [error, setError] = useState<string | null>(null);
  const [probe, setProbe] = useState<{ frame: number; p: Fem3dProbe } | null>(null);
  const [probeErr, setProbeErr] = useState<string | null>(null);
  const [exportMsg, setExportMsg] = useState<string | null>(null);
  const runId = useRef(0);
  useEffect(() => () => { runId.current++; }, []);

  const baseKey = useMemo(() => JSON.stringify([epoch, design, mode, mode === "load" ? iPeak : null, mode === "load" ? gamma : 0, angle, overhang, quality, compare]),
    [epoch, design, mode, iPeak, gamma, angle, overhang, quality, compare]);

  const run = useCallback(async (frames: number, c: Cut, recut?: Result) => {
    const id = ++runId.current;
    const key = recut ? recut.key : `${baseKey}|${frames}`;
    setBusy(recut ? "cut" : "solve"); setError(null); setStatus(null); setPlaying(false); setProbe(null); setProbeErr(null); setExportMsg(null);
    try {
      const job = recut ? recut.job : (await api.fem3dStart(design as Design, {
        mode, gamma_deg: mode === "load" ? gamma : 0, rotor_angle_deg: angle, overhang_mm: overhang, quality, compare, frames, lines: true,
        ...(mode === "load" && iPeak !== null ? { i_peak: iPeak } : {}),
      })).job;
      let cur: Result | null = null;
      let fetched = 0;
      if (!recut) setIdx(0);
      for (;;) {
        const st = await api.fem3dStatus(job);
        if (id !== runId.current) return;
        if (st.state === "error") throw new Error(st.error ?? "the 3D solve failed");
        setStatus(st);
        while (st.meta && fetched < st.frames_ready) {
          const f = await api.fem3dFrame(job, fetched, { cut_start_deg: 0, cut_deg: Number(c) });
          if (id !== runId.current) return;
          const base: Result = cur ?? { key, job, cut: c, meta: st.meta, geo: decodeSliceGeo(st.meta.slice), frames: new Array(st.n_frames).fill(undefined), done: false };
          const framesArr = base.frames.slice();
          framesArr[fetched] = decodeFrame(job, c, f);
          fetched++;
          cur = { ...base, meta: st.meta, frames: framesArr, done: st.state === "done" && fetched === st.n_frames };
          LAST = cur;
          setRes(cur);
        }
        if (st.state === "done" && fetched >= st.n_frames) {
          if (cur) { cur = { ...cur, meta: st.meta ?? cur.meta, done: true }; LAST = cur; setRes(cur); }
          break;
        }
        await sleep(300);
      }
    } catch (e) {
      if (id === runId.current) setError(errText(e));
    } finally {
      if (id === runId.current) { setBusy(null); setStatus(null); }
    }
  }, [baseKey, design, mode, iPeak, gamma, angle, overhang, quality, compare]);

  const matches = !!res && res.key.startsWith(`${baseKey}|`);
  const stale = !!res && !matches;
  // same solution, different cut: the server still has the fields, so only the surfaces are rebuilt
  useEffect(() => {
    if (res && res.done && matches && res.cut !== cut && !busy) void run(res.frames.length, cut, res);
  }, [res, matches, cut, busy, run]);

  const ready = res ? res.frames.filter(Boolean).length : 0;
  const nTot = res?.frames.length ?? 0;
  const anim = nTot > 1;
  const shownIdx = res ? Math.min(idx, Math.max(0, ready - 1)) : 0;
  const frame = res?.frames[shownIdx] ?? null;
  const meta = res?.meta ?? null;
  const f = frame?.info ?? null;
  const ee = meta?.end_effects ?? null;

  // playback
  useEffect(() => {
    if (!playing || !anim || ready < 2) return;
    const ms = 1000 / (6 * Number(speed));
    const t = setInterval(() => setIdx((i) => (i + 1) % ready), ms);
    return () => clearInterval(t);
  }, [playing, anim, ready, speed]);
  const wasBusy = useRef(false);
  useEffect(() => {
    if (wasBusy.current && !busy && res?.done && res.frames.length > 1 && !reducedMotion()) setPlaying(true);
    wasBusy.current = busy === "solve";
  }, [busy, res]);

  const scales: Scales | null = meta ? { bScale: meta.b_scale_T, hLog: meta.h_log_range, muLog: meta.mu_log_range } : null;
  const nLayers = res?.geo.nLayers ?? 0;
  const layerC = Math.min(layer, Math.max(0, nLayers - 1));
  const opts: ViewOptions = useMemo(() => ({ quantity, bodies, lines: showLines, slice, layer: layerC, half, visible, edges }),
    [quantity, bodies, showLines, slice, layerC, half, visible, edges]);

  const onProbe = useCallback((p: [number, number, number]) => {
    if (!res) return;
    const fi = shownIdx;
    setProbeErr(null);
    api.fem3dProbe(res.job, fi, { x_mm: p[0], y_mm: p[1], z_mm: p[2] })
      .then((r) => setProbe({ frame: fi, p: r }))
      .catch((e) => { setProbe(null); setProbeErr(errText(e)); });
  }, [res, shownIdx]);
  // the probe follows the frames
  useEffect(() => {
    if (!probe || !res || probe.frame === shownIdx || playing) return;
    const fi = shownIdx;
    api.fem3dProbe(res.job, fi, { x_mm: probe.p.x_mm, y_mm: probe.p.y_mm, z_mm: probe.p.z_mm })
      .then((r) => setProbe({ frame: fi, p: r })).catch(() => undefined);
  }, [probe, res, shownIdx, playing]);

  const doExport = useCallback(async () => {
    if (!res) return;
    setExportMsg("Writing the file…");
    try {
      const r = await api.fem3dExport(res.job, shownIdx);
      const a = document.createElement("a");
      a.href = r.url; a.download = r.name;
      document.body.appendChild(a); a.click(); a.remove();
      setExportMsg(`Saved ${r.name} (${fmt(r.bytes / 1e6, 3)} MB, ${r.cells.toLocaleString("en-US")} cells: ${r.sector_fraction < 1 ? `1/${Math.round(1 / r.sector_fraction)} of the circumference` : "the whole circumference"}${r.half_length ? ", upper half of the length" : ""}).`);
    } catch (e) {
      setExportMsg(`Export failed: ${errText(e)}`);
    }
  }, [res, shownIdx]);

  // progress
  const total = status ? status.n_frames + (status.compare ? 1 : 0) + 1 : 1;
  const doneUnits = status ? (status.step >= 2 ? 1 : 0) + status.frames_ready + (status.step >= 4 ? (status.compare ? 1 : 0) : 0) : 0;
  const perFrame = status && status.frames_ready > 0 && status.step === 2 ? (status.elapsed_s - 2) / status.frames_ready : null;
  const eta = perFrame && status ? secs(perFrame * (status.n_frames - status.frames_ready) + (status.compare ? 15 : 0)) : null;
  const estOne = quality === "fine" ? "a minute or more and about 4 GB of memory" : compare ? "about 20 to 40 seconds" : "about 10 seconds";
  const estAnim = quality === "fine" ? "several minutes" : `about ${secs(Number(nFrames) * 5.5 + (compare ? 15 : 0))}`;

  const frames = res ? (res.frames.filter(Boolean) as Frame[]) : [];
  const xs = frames.map((x) => x.info.rotor_angle_deg);
  const regionNames = f ? f.regions.map((r) => r.region) : [];
  const prof = f?.tooth_profile;
  const profMax = prof ? Math.max(...prof.B_T, 1e-9) : 1;
  const zLayer = res && nLayers ? 0.5 * (res.geo.zMm[layerC] + res.geo.zMm[layerC + 1]) : 0;
  const stackHalf = meta ? (meta.stack_length_m * 1e3) / 2 : 0;

  return (
    <div className="results">
      <div className="ctl-row">
        <div data-testid="fem3d-mode"><Segmented value={mode} options={MODES} onChange={setMode} /></div>
        {mode === "load" && (
          <>
            <NumCtl label="Current" unit="A peak" value={iPeak ?? meta?.i_peak_A ?? null} min={0} step={1} title="Peak line current; empty uses the drive's current limit" placeholder="limit" onChange={(v) => setIPeak(v)} />
            <NumCtl label="Advance" unit="°" value={gamma} min={-90} max={90} step={5} title="Current advance angle in electrical degrees; 0 gives the most torque" onChange={setGamma} />
          </>
        )}
        <NumCtl label="Rotor angle" unit="° mech" value={angle} min={-360} max={360} step={1} title="Rotor position, counter-clockwise. An animation starts here." onChange={setAngle} />
        <NumCtl label="Magnet overhang" unit="mm per end" value={overhang} min={-10} max={10} step={0.5}
          title="How much longer the magnets (and the rotor iron behind them) are than the lamination stack, at each end. Negative makes them shorter. Only a 3D model can show what this does." onChange={setOverhang} />
        <Ctl label="Mesh" title="Fast uses the preview cross-section mesh (about 100,000 unknowns). Fine extrudes the validated 2D mesh: about 2.5 times more unknowns, several times slower.">
          <Segmented value={quality} onChange={setQuality} options={[{ value: "fast", label: "Fast" }, { value: "fine", label: "Fine" }]} />
        </Ctl>
        <Toggle checked={compare} onChange={setCompare} label="Compare with no ends" />
      </div>
      <div className="ctl-row transport" role="group" aria-label="Solve and animation">
        <button type="button" className={`btn ${matches ? "" : "primary"}`} data-testid="fem3d-solve" disabled={!!busy} onClick={() => void run(1, cut)}
          title="Solve the 3D field at this one rotor angle">{busy === "solve" ? "Solving…" : "Solve one position"}</button>
        <Ctl label="Frames" title="Rotor positions solved across one electrical period">
          <Segmented value={nFrames} onChange={setNFrames} options={[{ value: "12", label: "12" }, { value: "24", label: "24" }, { value: "36", label: "36" }]} />
        </Ctl>
        <button type="button" className={`btn ${matches && anim ? "" : "primary"}`} data-testid="fem3d-animate" disabled={!!busy} onClick={() => void run(Number(nFrames), cut)}
          title="Solve the 3D field at every rotor position of one electrical period, then play it as a loop">Compute animation</button>
        <span className="hint">one position {estOne}; {nFrames} frames {estAnim}</span>
        {anim && ready > 0 && (
          <>
            <button type="button" className={`btn ${playing ? "" : "primary"}`} data-testid="fem3d-play" disabled={ready < 2} aria-pressed={playing}
              onClick={() => setPlaying(!playing)}>{playing ? "❚❚ Pause" : "▶ Play"}</button>
            <Ctl label="Speed">
              <Segmented value={speed} onChange={setSpeed} options={[{ value: "0.5", label: "½×" }, { value: "1", label: "1×" }, { value: "2", label: "2×" }]} />
            </Ctl>
            <label className="ctl scrub">
              <span>Rotor angle</span>
              <input type="range" data-testid="fem3d-scrub" min={0} max={Math.max(0, ready - 1)} step={1} value={shownIdx} disabled={ready < 2}
                aria-label="Rotor angle of the frame shown" onChange={(e) => { setPlaying(false); setIdx(Number(e.target.value)); }} />
            </label>
            <span className="ctl"><b className="num" data-testid="fem3d-angle">{f ? fmt(f.rotor_angle_deg, 4) : "–"}°</b> mech · frame {shownIdx + 1} / {nTot}</span>
          </>
        )}
      </div>
      <div className="fem-explain">
        The whole motor in 3D, including the ends of the stack and the end turns, which the Flux lines (FEM) tab leaves out. Every frame is a full nonlinear solve, so it runs only when you press a button.
      </div>

      {busy && (
        <div className="card" data-testid="fem3d-progress">
          <div className="f3-progress">
            <span className="spinner" />
            <b>{busy === "cut" ? "Cutting the picture again" : status?.stage ?? "Starting…"}</b>
            {busy === "solve" && status && status.n_frames > 1 && status.step === 2 && <span>frame {Math.min(status.frames_ready + 1, status.n_frames)} of {status.n_frames}</span>}
            <div className="fem-progress" role="progressbar" aria-label="3D solve progress" aria-valuemin={0} aria-valuemax={total} aria-valuenow={doneUnits}>
              <div style={{ width: `${busy === "cut" ? (100 * ready) / Math.max(1, nTot) : (100 * (doneUnits + 0.3)) / total}%` }} />
            </div>
            <span className="ctl"><b className="num">{fmt(status?.elapsed_s ?? 0, 2)} s</b>{busy === "solve" && eta ? ` · about ${eta} left` : ""}</span>
          </div>
        </div>
      )}
      {error && <Notice level="error">The 3D solve stopped: {error}</Notice>}
      {stale && !busy && <Notice level="info">The inputs changed since this was solved. The picture and numbers below are for the earlier inputs; solve again to update them.</Notice>}
      {!res && !busy && !error && (
        <div className="card muted">
          Press “Solve one position” for a single picture, or “Compute animation” to watch the field while the rotor turns through one electrical period.
          You get flux lines traced through the 3D solution, the flux density on the motor cut open, slices at any height, the flux and torque lost at the
          stack ends and the extra inductance of the end turns. Try a magnet overhang of 1 to 3 mm to see what longer magnets buy.
        </div>
      )}

      {res && meta && f && frame && scales && (
        <>
          <div className="stat-grid">
            <Tile id="fem3d-flux" label="Magnet flux, 3D against 2D" value={ee ? signedPct(ee.flux_factor) : "–"}
              sub={ee ? `${fmt(ee.flux_factor, 4)} × the flux of a model without ends` : compareSub(meta, res.done)}
              title="Flux linked by a phase from the magnets, with stack ends and overhang, relative to the same model with no ends (the 2D result). Back-EMF and Kt scale by the same factor." />
            <Tile id="fem3d-torque-factor" label="Torque, 3D against 2D" value={ee?.torque_factor !== undefined ? signedPct(ee.torque_factor) : "–"}
              sub={ee?.torque_3d !== undefined ? `${si(ee.torque_3d, "N·m")} against ${si(ee.torque_no_ends ?? 0, "N·m")} at ${fmt(ee.i_q ?? 0)} A on the q axis` : meta.mode === "open" && ee ? "needs a current: use Running" : compareSub(meta, res.done)} />
            <Tile id="fem3d-lend" label="End inductance" value={ee ? fmt(ee.L_end * 1e6, 3) : "–"} unit={ee ? "µH" : undefined}
              sub={ee ? `${fmt(ee.L_sync_3d * 1e6, 4)} µH in 3D, ${fmt(ee.L_sync_no_ends * 1e6, 4)} µH without ends` : compareSub(meta, res.done)}
              title="Synchronous inductance added by the end turns and by flux fringing at the stack ends. An upper estimate: it falls about 10 % with a finer mesh and depends on how tightly the end turns are wound." />
            <Tile id="fem3d-torque" label={meta.mode === "open" ? "Cogging torque at this angle" : "Torque at this angle"} value={si(f.torque_Nm, "N·m")}
              sub={`single-angle value, good to a few %${meta.mode === "open" ? "" : `; ${fmt(meta.i_peak_A)} A peak`}`}
              title="Maxwell-stress torque of this one solution. It carries mesh noise of a few percent of rated torque; the comparison tile uses the more accurate energy method." />
            <Tile id="fem3d-b-tooth" label="Tooth flux density" value={fmt(f.iron.B_tooth, 3)} unit="T"
              sub={prof && prof.B_T.length > 1 ? `${fmt(prof.B_T[0], 3)} T mid-stack, ${fmt(prof.B_T[prof.B_T.length - 1], 3)} T at the stack end` : undefined}
              title="Mean flux density in the most loaded tooth body, and the average over all teeth at mid-stack and in the last layer at the stack end" />
            <Tile id="fem3d-b-yoke" label="Yokes, peak" value={fmt(f.iron.B_stator_yoke_max, 3)} unit="T" sub={`stator; rotor ${fmt(f.iron.B_rotor_yoke_max, 3)} T`} />
            <Tile id="fem3d-solve" label="Solve time" value={fmt(f.solve_time_s, 2)} unit="s"
              sub={`${meta.mesh.dofs.toLocaleString("en-US")} unknowns, ${meta.mesh.tetrahedra.toLocaleString("en-US")} tetrahedra`} />
            <Tile id="fem3d-converged" label="Solver"
              value={frames.every((x) => x.info.converged) ? <Status level="good">Converged</Status> : <Status level="warning">Not converged</Status>}
              sub={frames.every((x) => x.info.converged) ? `${f.iterations} iterations, saturation included` : "treat these numbers with caution"} />
          </div>
          {meta.end_effects_note && <Notice level="warning">The comparison without ends could not be computed ({meta.end_effects_note}).</Notice>}

          <div className="card">
            <div className="fem-card-title">
              {meta.mode === "open" ? "Field of the magnets" : "Field of the running motor"}
              {busy && <span className="hint"> <span className="spinner" /> {busy === "cut" ? "updating…" : `${ready} of ${nTot} frames`}</span>}
            </div>
            <div className="fem-card-sub">
              Rotor at {fmt(f.rotor_angle_deg, 4)}° mechanical{meta.mode !== "open" && <> · phase currents A {fmt(f.currents_A[0], 3)}, B {fmt(f.currents_A[1], 3)}, C {fmt(f.currents_A[2], 3)} A</>}
              {meta.overhang_mm !== 0 && <> · magnets {fmt(Math.abs(meta.overhang_mm), 3)} mm {meta.overhang_mm > 0 ? "longer" : "shorter"} than the stack at each end</>}
            </div>
            <div className="fem-toggles" style={{ marginBottom: 8 }}>
              {meta.lines && <span data-testid="fem3d-lines"><Toggle checked={showLines} onChange={setShowLines} label="Flux lines" /></span>}
              <Ctl label="Parts" title="Coloured by the field, see-through so the lines inside show, or hidden">
                <div data-testid="fem3d-bodies"><Segmented value={bodies} onChange={setBodies} options={[{ value: "field", label: "Coloured" }, { value: "ghost", label: "See-through" }, { value: "hidden", label: "Hidden" }]} /></div>
              </Ctl>
              <Ctl label="Show" title="Flux density B, field strength H, or relative permeability (low values mark saturated iron)">
                <div data-testid="fem3d-quantity"><Segmented value={quantity} onChange={setQuantity} options={[{ value: "b", label: "B" }, { value: "h", label: "H" }, { value: "mu", label: "μr" }]} /></div>
              </Ctl>
              <Ctl label="Cut away" title="Removes a wedge so the field inside the iron shows on the cut faces">
                <div data-testid="fem3d-cut"><Segmented value={cut} onChange={setCut} options={[{ value: "0", label: "Nothing" }, { value: "90", label: "Quarter" }, { value: "180", label: "Half" }]} /></div>
              </Ctl>
              {meta.mirror && <Toggle checked={half} onChange={setHalf} label="Lower half only" />}
              {(Object.keys(PART_LABEL) as PartName[]).map((n) => frame.view.parts[n] && (
                <Toggle key={n} checked={visible[n]} onChange={(v) => setVisible({ ...visible, [n]: v })} label={PART_LABEL[n]} />
              ))}
              <Toggle checked={edges} onChange={setEdges} label="Edges" />
            </div>
            <div className="fem-toggles" style={{ marginBottom: 8 }}>
              <span data-testid="fem3d-slice"><Toggle checked={slice} onChange={(v) => { setSlice(v); if (v && bodies === "field") setBodies("ghost"); }} label="Slice across the shaft" /></span>
              {slice && nLayers > 0 && (
                <>
                  <label className="ctl scrub">
                    <span>Height</span>
                    <input type="range" data-testid="fem3d-layer" min={0} max={nLayers - 1} step={1} value={layerC} aria-label="Height of the slice" onChange={(e) => setLayer(Number(e.target.value))} />
                  </label>
                  <span className="ctl"><b className="num">{fmt(zLayer, 3)} mm</b> from mid-stack{zLayer > stackHalf ? ` (${fmt(zLayer - stackHalf, 3)} mm above the stack end)` : ""}</span>
                </>
              )}
            </div>
            <div className="f3-row">
              <Fem3dView testId="fem3d-view" frame={frame.view} sliceGeo={res.geo} mirror={meta.mirror} scales={scales} opts={opts} theme={theme}
                lookFromDeg={Number(res.cut) / 2 || 45} radiusMm={meta.outer_radius_m * 1e3}
                probe={probe ? [probe.p.x_mm, probe.p.y_mm, probe.p.z_mm] : null} onProbe={onProbe} dimmed={stale} />
              <ColorBar label={QUANTITY_LABEL[quantity]} stops={B_RAMP[theme]} ticks={scaleTicks(quantity, scales)}
                top={quantity === "b" ? `≥${scales.bScale}` : undefined} faded={bodies !== "field" && !slice} />
              {meta.lines && showLines && <ColorBar label="lines (T)" stops={LINE_RAMP[theme]} ticks={scaleTicks("b", scales)} top={`≥${scales.bScale}`} />}
            </div>
            <div className="f3-probe" data-testid="fem3d-probe">
              {probe
                ? <>
                  <b>Probe</b> at x {fmt(probe.p.x_mm, 3)}, y {fmt(probe.p.y_mm, 3)}, z {fmt(probe.p.z_mm, 3)} mm:
                  {" "}|B| <b className="num">{fmt(probe.p.B_abs_T, 3)} T</b> · radial <b className="num">{fmt(probe.p.B_radial_T, 3)}</b> · tangential <b className="num">{fmt(probe.p.B_tangential_T, 3)}</b> · axial <b className="num">{fmt(probe.p.B_axial_T, 3)}</b> T
                  {" "}<button type="button" className="btn" onClick={() => setProbe(null)}>Clear</button>
                </>
                : <span className="muted">Click a surface or the slice to read the field vector there. The reading follows the frames.</span>}
              {probeErr && <span className="muted"> ({probeErr})</span>}
            </div>
            <div className="hint" style={{ marginTop: 6 }}>
              Drag to turn, scroll to zoom, right-drag to move; point at a surface for its value.
              {meta.lines && <> Flux lines start in the air gap under every pole at mid-stack, further up and just beyond the stack end{meta.mode !== "open" ? " and inside the end-turn loops above the teeth" : ""}, and follow the solved field in both directions; their colour is the local flux density. A line ends where the field falls below {((meta.line_cutoff ?? 0.002) * 100).toFixed(1)} % of the strongest field at the starting points: beyond that the field is too weak for its direction to be trusted. Unlike the 2D tab, their spacing does not measure the flux.</>}
              {" "}Windings and air are not drawn as parts; the slice shows the field in them. The cut follows mesh lines. Model: {meta.model}.
            </div>
          </div>

          <div className="card">
            <div className="fem-card-title">Flux density by region{anim ? `, frame ${shownIdx + 1}` : ""}</div>
            <div className="fem-card-sub">From the element values of this solution. “99 %” is the level that only 1 % of the region’s volume exceeds: a steadier measure than the single highest element.</div>
            <table className="f3-table" data-testid="fem3d-regions">
              <thead><tr><th>Region</th><th>Mean</th><th>99 %</th><th>Highest element</th><th>Lowest μr</th></tr></thead>
              <tbody>
                {f.regions.map((r) => (
                  <tr key={r.region}><td>{r.region}</td><td>{fmt(r.B_mean, 3)} T</td><td>{fmt(r.B_p99, 3)} T</td><td>{fmt(r.B_max, 3)} T</td><td>{fmt(r.mu_r_min, 3)}</td></tr>
                ))}
              </tbody>
            </table>
            <div className="fem-toggles" style={{ marginTop: 8 }}>
              <button type="button" className="btn" data-testid="fem3d-export" onClick={() => void doExport()}
                title="Saves this frame as a VTK unstructured grid: every tetrahedron with B, H, permeability and material, for ParaView or other tools">Export this frame for ParaView (.vtu)</button>
              {exportMsg && <span className="hint">{exportMsg}</span>}
            </div>
          </div>

          {anim && frames.length >= 2 && (
            <>
              <LineChart testId="chart-fem3d-regions" title="Flux density by region while the rotor turns" height={220}
                subtitle="99 % level of each region in every solved frame"
                cursorX={f.rotor_angle_deg} x={xs} xLabel="Rotor angle (deg mechanical)" xUnit="° mech" yLabel="Flux density (T)" yUnit="T"
                series={regionNames.map((n, i) => ({ name: n, color: SERIES[theme][i % SERIES[theme].length], y: frames.map((x) => x.info.regions.find((r) => r.region === n)?.B_p99 ?? NaN) }))} />
              <LineChart testId="chart-fem3d-torque" title={meta.mode === "open" ? "Cogging torque from the 3D solutions" : "Torque from the 3D solutions"} height={200}
                cursorX={f.rotor_angle_deg} x={xs} xLabel="Rotor angle (deg mechanical)" xUnit="° mech" yLabel="Torque (N·m)" yUnit="N·m" zeroLine={meta.mode === "open"}
                series={[{ name: "Torque (3D, single-angle)", color: SERIES[theme][0], y: frames.map((x) => x.info.torque_Nm) }]}
                note="Each point is the Maxwell-stress torque of one 3D solution and carries mesh noise of a few percent of rated torque, so use it for the shape, not for ripple or cogging figures. The 2D Flux lines tab is the better tool for those." />
            </>
          )}

          {prof && prof.B_T.length > 1 && (
            <div className="card">
              <div className="fem-card-title">Tooth flux density along the stack</div>
              <div className="fem-card-sub">Average over all tooth bodies in each mesh layer, from the middle of the stack to its end. A rise towards the end is flux entering from overhanging magnets or fringing.</div>
              <div className="f3-profile" data-testid="fem3d-profile">
                {prof.z_mm.map((z, i) => <Row key={z} label={`${fmt(z, 3)} mm from mid-stack`} value={prof.B_T[i]} max={profMax} />)}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}

const compareSub = (m: Fem3dMeta, done: boolean) => (m.end_effects_note ? "comparison failed" : done ? "turn on “Compare with no ends”" : "comes after the last frame");

function ColorBar(p: { label: string; stops: string[]; ticks: [number, string][]; top?: string; faded?: boolean }) {
  return (
    <div className="fem-colorbar" aria-label={`Colour scale: ${p.label}`}>
      <div className="lbl">{p.label}</div>
      <div className="bar-wrap">
        <div className="bar" style={{ background: `linear-gradient(to top, ${p.stops.join(", ")})`, opacity: p.faded ? 0.25 : 1 }} />
        {p.ticks.map(([t, s]) => <span key={s} className="tick" style={{ bottom: `${100 * t}%` }}>{s}</span>)}
        {p.top && <span className="tick" style={{ bottom: "100%" }}>{p.top}</span>}
      </div>
    </div>
  );
}

function Row(p: { label: string; value: number; max: number }) {
  return (
    <>
      <span>{p.label}</span>
      <span><span className="bar" style={{ display: "block", width: `${(100 * p.value) / p.max}%` }} /></span>
      <b>{fmt(p.value, 3)} T</b>
    </>
  );
}
