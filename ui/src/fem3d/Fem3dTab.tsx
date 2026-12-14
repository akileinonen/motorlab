// "3D field": the 3D finite-element solution (motorlab.fem3d) shown as flux density on
// the motor cut open, with what the third dimension changes: flux lost at the stack
// ends, end inductance, magnet overhang. One solve takes tens of seconds, so it runs
// as a background job on the server and only when asked.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import "../fem/fem.css";
import "./fem3d.css";
import { api } from "../api";
import { isPreview } from "../preview";
import { useStore } from "../store";
import { fmt, si } from "../units";
import { Notice, Segmented, Toggle } from "../ui";
import { Ctl, NumCtl, Status, Tile } from "../results/common";
import { B_RAMP } from "../fem/FemMap";
import type { Design, Evaluation, Fem3dResult, Fem3dStatus } from "../types";
import { decodePart, signedPct, type PartData } from "./fem3ddata";
import { Fem3dView, PART_LABEL, type PartName } from "./Fem3dView";

type Mode = "open" | "load";
type Cut = "0" | "90" | "180";
interface Shown { key: string; cut: Cut; res: Fem3dResult; parts: Partial<Record<PartName, PartData>> }

let LAST: Shown | null = null; // survives tab switches

const MODES: { value: Mode; label: string }[] = [{ value: "load", label: "Running" }, { value: "open", label: "Magnets only" }];
const STAGES = ["Building the 3D mesh", "Solving the 3D field", "Solving the same motor without ends", "Preparing the picture"];
const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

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

  const [mode, setMode] = useState<Mode>("load");
  const [iPeak, setIPeak] = useState<number | null>(null);
  const [gamma, setGamma] = useState(0);
  const [angle, setAngle] = useState(0);
  const [overhang, setOverhang] = useState(0);
  const [quality, setQuality] = useState<"fast" | "fine">("fast");
  const [compare, setCompare] = useState(true);
  const [cut, setCut] = useState<Cut>("90");
  const [half, setHalf] = useState(false);
  const [edges, setEdges] = useState(true);
  const [visible, setVisible] = useState<Record<PartName, boolean>>({ stator: true, rotor: true, magnet: true });

  const [shown, setShown] = useState<Shown | null>(LAST);
  const [status, setStatus] = useState<Fem3dStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const runId = useRef(0);
  useEffect(() => () => { runId.current++; }, []);

  const key = useMemo(() => JSON.stringify([epoch, design, mode, mode === "load" ? iPeak : null, mode === "load" ? gamma : 0, angle, overhang, quality, compare]),
    [epoch, design, mode, iPeak, gamma, angle, overhang, quality, compare]);

  const run = useCallback(async (k: string, c: Cut) => {
    const id = ++runId.current;
    setBusy(true); setError(null); setStatus(null);
    try {
      const { job } = await api.fem3dStart(design as Design, {
        mode, gamma_deg: mode === "load" ? gamma : 0, rotor_angle_deg: angle, overhang_mm: overhang, quality, compare,
        cut_start_deg: 0, cut_deg: Number(c), ...(mode === "load" && iPeak !== null ? { i_peak: iPeak } : {}),
      });
      for (;;) {
        const st = await api.fem3dStatus(job);
        if (id !== runId.current) return;
        if (st.state === "error") throw new Error(st.error ?? "the 3D solve failed");
        if (st.state === "done" && st.result) {
          const parts: Partial<Record<PartName, PartData>> = {};
          for (const n of ["stator", "rotor", "magnet"] as PartName[]) { const p = st.result.parts[n]; if (p) parts[n] = decodePart(p); }
          LAST = { key: k, cut: c, res: st.result, parts };
          setShown(LAST);
          break;
        }
        setStatus(st);
        await sleep(350);
      }
    } catch (e) {
      if (id === runId.current) setError(errText(e));
    } finally {
      if (id === runId.current) { setBusy(false); setStatus(null); }
    }
  }, [design, mode, iPeak, gamma, angle, overhang, quality, compare]);

  const current = shown && shown.key === key ? shown : null;
  // same solution, different cut: the server has it cached, so just ask again
  useEffect(() => {
    if (current && current.cut !== cut && !busy) void run(key, cut);
  }, [current, cut, busy, key, run]);

  const r = shown?.res ?? null;
  const stale = !!shown && !current;
  const ee = r?.end_effects ?? null;
  const steps = compare ? STAGES : STAGES.filter((_, i) => i !== 2);
  const stepIdx = status ? steps.indexOf(status.stage) : -1;
  const est = quality === "fine" ? (compare ? "2 to 5 minutes and about 4 GB of memory" : "about a minute and 4 GB of memory") : compare ? "about 20 to 40 seconds" : "about 10 seconds";
  const prof = r?.tooth_profile;
  const profMax = prof ? Math.max(...prof.B_T, 1e-9) : 1;
  const ticks = r ? Array.from({ length: Math.floor(r.b_scale_T / 0.5) }, (_, i) => (i + 1) * 0.5).filter((t) => t < r.b_scale_T - 0.05) : [];

  return (
    <div className="results">
      <div className="ctl-row">
        <div data-testid="fem3d-mode"><Segmented value={mode} options={MODES} onChange={setMode} /></div>
        {mode === "load" && (
          <>
            <NumCtl label="Current" unit="A peak" value={iPeak ?? r?.i_peak_A ?? null} min={0} step={1} title="Peak line current; empty uses the drive's current limit" placeholder="limit" onChange={(v) => setIPeak(v)} />
            <NumCtl label="Advance" unit="°" value={gamma} min={-90} max={90} step={5} title="Current advance angle in electrical degrees; 0 gives the most torque" onChange={setGamma} />
          </>
        )}
        <NumCtl label="Rotor angle" unit="° mech" value={angle} min={-360} max={360} step={1} title="Rotor position, counter-clockwise" onChange={setAngle} />
        <NumCtl label="Magnet overhang" unit="mm per end" value={overhang} min={-10} max={10} step={0.5}
          title="How much longer the magnets (and the rotor iron behind them) are than the lamination stack, at each end. Negative makes them shorter. Only a 3D model can show what this does." onChange={setOverhang} />
        <Ctl label="Mesh" title="Fast uses the preview cross-section mesh (about 100,000 unknowns). Fine extrudes the validated 2D mesh: about 2.5 times more unknowns, several times slower.">
          <Segmented value={quality} onChange={setQuality} options={[{ value: "fast", label: "Fast" }, { value: "fine", label: "Fine" }]} />
        </Ctl>
        <Toggle checked={compare} onChange={setCompare} label="Compare with no ends" />
        <button type="button" className={`btn ${current ? "" : "primary"}`} data-testid="fem3d-solve" disabled={busy} onClick={() => void run(key, cut)}
          title="Solve the 3D field for these inputs">{busy ? "Solving…" : current ? "Solve again" : "Solve 3D field"}</button>
      </div>
      <div className="fem-explain">
        The whole motor in 3D, including the ends of the stack and the end turns, which the Flux lines (FEM) tab leaves out. It takes {est} per solve, so it runs only when you press the button.
      </div>

      {busy && (
        <div className="card" data-testid="fem3d-progress">
          <div className="f3-progress">
            <span className="spinner" />
            <b>{status?.stage ?? "Starting…"}</b>
            <div className="fem-progress" role="progressbar" aria-label="3D solve progress" aria-valuemin={0} aria-valuemax={steps.length} aria-valuenow={Math.max(0, stepIdx)}>
              <div style={{ width: `${(100 * (Math.max(0, stepIdx) + 0.5)) / steps.length}%` }} />
            </div>
            <span className="ctl"><b className="num">{fmt(status?.elapsed_s ?? 0, 2)} s</b></span>
          </div>
          <div className="f3-steps">
            {steps.map((s, i) => <span key={s} className={i < stepIdx ? "done" : i === stepIdx ? "on" : ""}>{i + 1}. {s}</span>)}
          </div>
        </div>
      )}
      {error && <Notice level="error">The 3D solve stopped: {error}</Notice>}
      {stale && !busy && <Notice level="info">The inputs changed since this was solved. The picture and numbers below are for the earlier inputs; press “Solve 3D field” to update them.</Notice>}
      {!r && !busy && !error && (
        <div className="card muted">
          Press “Solve 3D field”. You get the flux density on the motor cut open, the flux and torque lost at the stack ends, the extra inductance of the end turns,
          and how the tooth flux changes along the stack. Try a magnet overhang of 1 to 3 mm to see what longer magnets buy.
        </div>
      )}

      {r && shown && (
        <>
          <div className="stat-grid">
            <Tile id="fem3d-flux" label="Magnet flux, 3D against 2D" value={ee ? signedPct(ee.flux_factor) : "–"}
              sub={ee ? `${fmt(ee.flux_factor, 4)} × the flux of a model without ends` : compareSub(r)}
              title="Flux linked by a phase from the magnets, with stack ends and overhang, relative to the same model with no ends (the 2D result). Back-EMF and Kt scale by the same factor." />
            <Tile id="fem3d-torque-factor" label="Torque, 3D against 2D" value={ee?.torque_factor !== undefined ? signedPct(ee.torque_factor) : "–"}
              sub={ee?.torque_3d !== undefined ? `${si(ee.torque_3d, "N·m")} against ${si(ee.torque_no_ends ?? 0, "N·m")} at ${fmt(ee.i_q ?? 0)} A on the q axis` : mode === "open" && ee ? "needs a current: use Running" : compareSub(r)} />
            <Tile id="fem3d-lend" label="End inductance" value={ee ? fmt(ee.L_end * 1e6, 3) : "–"} unit={ee ? "µH" : undefined}
              sub={ee ? `${fmt(ee.L_sync_3d * 1e6, 4)} µH in 3D, ${fmt(ee.L_sync_no_ends * 1e6, 4)} µH without ends` : compareSub(r)}
              title="Synchronous inductance added by the end turns and by flux fringing at the stack ends. An upper estimate: it falls about 10 % with a finer mesh and depends on how tightly the end turns are wound." />
            <Tile id="fem3d-torque" label={r.mode === "open" ? "Cogging torque at this angle" : "Torque at this angle"} value={si(r.torque_Nm, "N·m")}
              sub={`single-angle value, good to a few %${r.mode === "open" ? "" : `; ${fmt(r.i_peak_A)} A peak`}`}
              title="Maxwell-stress torque of this one solution. It carries mesh noise of a few percent of rated torque; the comparison tile uses the more accurate energy method." />
            <Tile id="fem3d-b-tooth" label="Tooth flux density" value={fmt(r.iron.B_tooth, 3)} unit="T"
              sub={prof && prof.B_T.length > 1 ? `${fmt(prof.B_T[0], 3)} T mid-stack, ${fmt(prof.B_T[prof.B_T.length - 1], 3)} T at the stack end` : undefined}
              title="Mean flux density in the most loaded tooth body, and the average over all teeth at mid-stack and in the last layer at the stack end" />
            <Tile id="fem3d-b-yoke" label="Yokes, peak" value={fmt(r.iron.B_stator_yoke_max, 3)} unit="T" sub={`stator; rotor ${fmt(r.iron.B_rotor_yoke_max, 3)} T`} />
            <Tile id="fem3d-solve" label="Solve time" value={fmt(r.solve_time_s, 2)} unit="s"
              sub={`${r.mesh.dofs.toLocaleString("en-US")} unknowns, ${r.mesh.tetrahedra.toLocaleString("en-US")} tetrahedra`} />
            <Tile id="fem3d-converged" label="Solver"
              value={r.converged ? <Status level="good">Converged</Status> : <Status level="warning">Not converged</Status>}
              sub={r.converged ? `${r.iterations} iterations, saturation included` : "treat these numbers with caution"} />
          </div>
          {r.end_effects_note && <Notice level="warning">The comparison without ends could not be computed ({r.end_effects_note}).</Notice>}

          <div className="card">
            <div className="fem-card-title">
              Flux density on the motor{shown.cut !== "0" ? ", cut open" : ""}
              {busy && <span className="hint"> <span className="spinner" /> updating…</span>}
            </div>
            <div className="fem-card-sub">
              Rotor at {fmt(r.rotor_angle_deg, 3)}° mechanical{r.mode !== "open" && <> · phase currents A {fmt(r.currents_A[0], 3)}, B {fmt(r.currents_A[1], 3)}, C {fmt(r.currents_A[2], 3)} A</>}
              {r.overhang_mm !== 0 && <> · magnets {fmt(Math.abs(r.overhang_mm), 3)} mm {r.overhang_mm > 0 ? "longer" : "shorter"} than the stack at each end</>}
            </div>
            <div className="fem-toggles" style={{ marginBottom: 8 }}>
              <Ctl label="Cut away" title="Removes a wedge so the field inside the iron shows on the cut faces">
                <div data-testid="fem3d-cut"><Segmented value={cut} onChange={setCut} options={[{ value: "0", label: "Nothing" }, { value: "90", label: "Quarter" }, { value: "180", label: "Half" }]} /></div>
              </Ctl>
              {r.mirror && <Toggle checked={half} onChange={setHalf} label="Slice at mid-stack" />}
              {(Object.keys(PART_LABEL) as PartName[]).map((n) => shown.parts[n] && (
                <Toggle key={n} checked={visible[n]} onChange={(v) => setVisible({ ...visible, [n]: v })} label={PART_LABEL[n]} />
              ))}
              <Toggle checked={edges} onChange={setEdges} label="Edges" />
            </div>
            <div className="f3-row">
              <Fem3dView testId="fem3d-view" parts={shown.parts} mirror={r.mirror} half={half} visible={visible} edges={edges} bScale={r.b_scale_T} theme={theme}
                lookFromDeg={Number(shown.cut) / 2 || 45} radiusMm={r.outer_radius_m * 1e3} dimmed={stale} />
              <div className="fem-colorbar" aria-label={`Colour scale for flux density, 0 to ${r.b_scale_T} tesla`}>
                <div className="lbl">|B| (T)</div>
                <div className="bar-wrap">
                  <div className="bar" style={{ background: `linear-gradient(to top, ${B_RAMP[theme].join(", ")})` }} />
                  {ticks.map((t) => <span key={t} className="tick" style={{ bottom: `${(100 * t) / r.b_scale_T}%` }}>{t}</span>)}
                  <span className="tick" style={{ bottom: "100%" }}>≥{r.b_scale_T}</span>
                </div>
              </div>
            </div>
            <div className="hint" style={{ marginTop: 6 }}>
              Drag to turn, scroll to zoom, right-drag to move; point at a surface to read its flux density. Shown are the iron and the magnets; windings and air are left out.
              The cut follows mesh lines, so in the slots it runs along a tooth flank. Same colour scale as the Flux lines tab. Model: {r.model}.
            </div>
          </div>

          {prof && prof.B_T.length > 1 && (
            <div className="card">
              <div className="fem-card-title">Tooth flux density along the stack</div>
              <div className="fem-card-sub">Average over all tooth bodies in each mesh layer, from the middle of the stack to its end. A rise towards the end is flux entering from overhanging magnets or fringing.</div>
              <div className="f3-profile" data-testid="fem3d-profile">
                {prof.z_mm.map((z, i) => (
                  <Row key={z} label={`${fmt(z, 3)} mm from mid-stack`} value={prof.B_T[i]} max={profMax} />
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}

const compareSub = (r: Fem3dResult) => (r.end_effects_note ? "comparison failed" : "turn on “Compare with no ends”");

function Row(p: { label: string; value: number; max: number }) {
  return (
    <>
      <span>{p.label}</span>
      <span><span className="bar" style={{ display: "block", width: `${(100 * p.value) / p.max}%` }} /></span>
      <b>{fmt(p.value, 3)} T</b>
    </>
  );
}
