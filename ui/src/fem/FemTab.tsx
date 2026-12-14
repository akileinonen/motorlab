// "Flux lines (FEM)": the finite-element field of the cross-section, for the
// magnets alone, the running motor and the stator currents alone, as a single
// frame or as an animation over one electrical period. Frames are fetched one
// at a time and kept in memory; playback never talks to the server.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import "./fem.css";
import { api } from "../api";
import { useStore } from "../store";
import { PHASE_COLOR, SERIES } from "../colors";
import { fmt, si } from "../units";
import { Notice, Segmented, Toggle } from "../ui";
import { LineChart } from "../charts/LineChart";
import { Ctl, NumCtl, Status, Tile } from "../results/common";
import type { Design, Evaluation, FemField } from "../types";
import {
  baseKey, decodeField, fluxLevels, frameKey, lapAngle, sequenceAngles, torqueStats,
  type Decoded, type FemMode, type FrameInputs, type RotorGeom,
} from "./femdata";
import { FemMap, type RotorOverlay, type View } from "./FemMap";

interface Frame { angle: number; f: FemField; dec: Decoded }

// ---- frame cache (module level: survives tab switches) ----
const CACHE = new Map<string, Frame>();
const ANCHOR = new Map<string, number>(); // sequence key -> |A| range that fixes the flux-line levels

async function getFrame(inp: FrameInputs, angle: number, signal: AbortSignal): Promise<Frame> {
  const key = frameKey(inp, angle);
  const hit = CACHE.get(key);
  if (hit) { CACHE.delete(key); CACHE.set(key, hit); return hit; }
  const o: Parameters<typeof api.femField>[1] = { rotor_angle_deg: angle, mode: inp.mode, n: inp.n };
  if (inp.mode !== "open") {
    o.gamma_deg = inp.gammaDeg;
    if (inp.iPeak !== null) o.i_peak = inp.iPeak;
  }
  const raw = await api.femField(inp.design as Design, o, signal);
  const dec = decodeField(raw);
  const fr: Frame = { angle, f: { ...raw, bmag: "", a: "", region: "" }, dec };
  CACHE.set(key, fr);
  const cap = inp.n > 400 ? 40 : 90;
  while (CACHE.size > cap) CACHE.delete(CACHE.keys().next().value as string);
  const bk = baseKey(inp);
  if (!ANCHOR.has(bk)) {
    if (ANCHOR.size > 40) ANCHOR.clear();
    ANCHOR.set(bk, dec.aAbsMax);
  }
  return fr;
}

interface Seq { id: number; bk: string; angles: number[]; frames: Frame[]; running: boolean; error: string | null; t0: number }

const MODES: { value: FemMode; label: string }[] = [
  { value: "open", label: "Magnets only" },
  { value: "load", label: "Running (magnets + currents)" },
  { value: "armature", label: "Stator currents only" },
];
const EXPLAIN: Record<FemMode, string> = {
  open: "No current in the winding. This is the field the magnets drive on their own, and the small torque you see is cogging: the rotor snapping from tooth to tooth.",
  load: "Magnets plus the currents the drive applies at each rotor angle. This is the motor running under load, and the torque is what it delivers.",
  armature: "Magnets switched off, currents only. This is the winding's own field: its pole pattern, and the flux behind the inductance. It produces almost no torque by itself.",
};
const PH = ["A", "B", "C"] as const;
const reducedMotion = () => typeof window !== "undefined" && !!window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));
const secs = (s: number) => (s < 90 ? `${Math.max(1, Math.round(s))} s` : `${(s / 60).toFixed(1)} min`);

export function FemTab() {
  const ev = useStore((s) => s.evaluation);
  if (!ev) return <div className="pad muted"><span className="spinner" /> Waiting for a valid design…</div>;
  return <FemInner ev={ev} />;
}

function FemInner({ ev }: { ev: Evaluation }) {
  const theme = useStore((s) => s.theme);
  const epoch = useStore((s) => s.backendEpoch);
  const design = ev.design;
  const p = ev.parameters.pole_pairs;
  const period = 360 / p;

  const [mode, setMode] = useState<FemMode>("load");
  const [iPeak, setIPeak] = useState<number | null>(null);
  const [gamma, setGamma] = useState(0);
  const [res, setRes] = useState<"320" | "480">("320");
  const [angle, setAngle] = useState(0);
  const [nFrames, setNFrames] = useState<"12" | "24" | "36">("24");
  const [lineCount, setLineCount] = useState<"24" | "32" | "40">("32");
  const [show, setShow] = useState({ color: true, lines: true, outlines: true, rotor: true });
  const [speed, setSpeed] = useState<"0.5" | "1" | "2">("1");
  const [playing, setPlaying] = useState(false);
  const [idx, setIdx] = useState(0);
  // completed electrical periods of the running loop (0 .. p-1): the field repeats every period,
  // so the frames are reused, but the rotor marker keeps going round the whole revolution
  const [lap, setLap] = useState(0);
  const lapRef = useRef(0);
  lapRef.current = lap;
  const [hint, setHint] = useState(false);

  const inputs: FrameInputs = useMemo(
    () => ({ epoch, design, mode, iPeak, gammaDeg: gamma, n: Number(res) }),
    [epoch, design, mode, iPeak, gamma, res]);
  const bk = useMemo(() => baseKey(inputs), [inputs]);

  // ---- sequence ----
  const [seq, setSeq] = useState<Seq | null>(null);
  const seqAbort = useRef<AbortController | null>(null);
  const seqId = useRef(0);
  const live = seq && seq.bk === bk ? seq : null;
  const hasSeq = !!live && (live.frames.length > 0 || live.running);

  // any input change: stop and drop the sequence, fall back to the single frame
  const hadSeq = useRef(false);
  hadSeq.current = !!seq;
  useEffect(() => {
    return () => {
      seqAbort.current?.abort();
      if (hadSeq.current) setHint(true);
      setSeq(null);
      setPlaying(false);
      setIdx(0);
      setLap(0);
    };
  }, [bk]);
  useEffect(() => () => seqAbort.current?.abort(), []);

  const compute = useCallback(() => {
    seqAbort.current?.abort();
    const ac = new AbortController();
    seqAbort.current = ac;
    const id = ++seqId.current;
    const angles = sequenceAngles(p, Number(nFrames));
    const inp = inputs;
    setHint(false);
    setPlaying(false);
    setIdx(0);
    setLap(0);
    setSeq({ id, bk, angles, frames: [], running: true, error: null, t0: performance.now() });
    void (async () => {
      try {
        for (let k = 0; k < angles.length; k++) {
          const fr = await getFrame(inp, angles[k], ac.signal);
          if (ac.signal.aborted) return;
          setSeq((s) => (s && s.id === id ? { ...s, frames: [...s.frames, fr] } : s));
          setIdx(k);
        }
        setSeq((s) => (s && s.id === id ? { ...s, running: false } : s));
        setIdx(0);
        if (!reducedMotion()) setPlaying(true);
      } catch (e) {
        if (ac.signal.aborted) return;
        setSeq((s) => (s && s.id === id ? { ...s, running: false, error: errText(e) } : s));
      }
    })();
  }, [bk, inputs, nFrames, p]);

  const cancel = () => {
    seqAbort.current?.abort();
    setSeq((s) => (s ? (s.frames.length ? { ...s, running: false } : null) : s));
  };
  const discard = () => { seqAbort.current?.abort(); setSeq(null); setPlaying(false); setIdx(0); setLap(0); };

  // ---- single frame (only while no sequence is on screen) ----
  const [single, setSingle] = useState<{ key: string; fr: Frame } | null>(null);
  const [singleErr, setSingleErr] = useState<string | null>(null);
  const [singleBusy, setSingleBusy] = useState(false);
  const wantKey = frameKey(inputs, angle);
  useEffect(() => {
    if (hasSeq) return;
    const ac = new AbortController();
    setSingleBusy(true);
    const t = setTimeout(() => {
      getFrame(inputs, angle, ac.signal).then(
        (fr) => { if (!ac.signal.aborted) { setSingle({ key: wantKey, fr }); setSingleErr(null); setSingleBusy(false); } },
        (e) => { if (!ac.signal.aborted) { setSingleErr(errText(e)); setSingleBusy(false); } });
    }, 150);
    return () => { clearTimeout(t); ac.abort(); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [wantKey, hasSeq]);

  // ---- playback: frames already in memory, one period every 3 s at 1x ----
  const nReady = live?.frames.length ?? 0;
  const canPlay = !!live && !live.running && nReady >= 2;
  const idxRef = useRef(0);
  idxRef.current = idx;
  useEffect(() => {
    if (!playing || !canPlay) return;
    const T = 3000 / Number(speed);
    const start = performance.now() - (idxRef.current / nReady) * T;
    const lap0 = lapRef.current;
    let raf = 0;
    const tick = (t: number) => {
      const u = Math.max(0, (t - start) / T);
      const i = Math.floor((u % 1) * nReady);
      const l = (lap0 + Math.floor(u)) % p;
      if (l !== lapRef.current) { lapRef.current = l; setLap(l); }
      if (i !== idxRef.current && i >= 0 && i < nReady) { idxRef.current = i; setIdx(i); }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, canPlay, nReady, speed, p]);

  // ---- what is on screen ----
  const seqFrame = live && nReady ? live.frames[Math.min(idx, nReady - 1)] : null;
  const frame = seqFrame ?? single?.fr ?? null;
  const stale = !seqFrame && (singleBusy || single?.key !== wantKey);
  const aAbs = ANCHOR.get(bk) ?? frame?.dec.aAbsMax ?? 0;
  const levels = useMemo(() => fluxLevels(aAbs, Number(lineCount)), [aAbs, lineCount]);

  const Q = design.geometry.slots;
  const gapView: View = useMemo(() => {
    const r = ev.radii.R_s * 1e3, a = Math.PI / Q;
    return { cx: r * Math.cos(a), cy: r * Math.sin(a), span: Math.max(1.5 * ((2 * Math.PI * r) / Q), 0.12 * r) };
  }, [ev.radii.R_s, Q]);

  const f = frame?.f;
  // where the rotor really is: lap-aware during an animation, the requested angle for a single frame
  const rotorDeg = seqFrame ? lapAngle(p, lap, seqFrame.angle) : f ? lapAngle(p, 0, f.rotor_angle_deg) : 0;
  const rotorGeom: RotorGeom = useMemo(() => ({
    poles: design.geometry.poles, inner: design.geometry.rotor_type === "inner", arcRatio: design.geometry.magnet_arc_ratio,
    rMagGap: ev.radii.R_m * 1e3, rMagIron: ev.radii.R_r * 1e3, rYoke: ev.radii.R_rotor_back * 1e3,
  }), [design.geometry.poles, design.geometry.rotor_type, design.geometry.magnet_arc_ratio, ev.radii]);
  const rotor: RotorOverlay = useMemo(() => ({ geom: rotorGeom, angleDeg: rotorDeg }), [rotorGeom, rotorDeg]);
  const ringName = design.geometry.rotor_type === "outer" ? "outer magnet ring" : "rotor";
  const iShown = mode === "open" ? 0 : iPeak ?? design.drive.i_max;
  const complete = !!live && !live.running && nReady === live.angles.length;
  const tq = live ? live.frames.map((x) => x.f.torque_Nm) : [];
  const stats = torqueStats(tq);
  const milli = tq.length > 0 && Math.max(...tq.map(Math.abs)) < 0.1;
  const k = milli ? 1e3 : 1, tUnit = milli ? "mN·m" : "N·m";
  const xs = live ? live.frames.map((x) => x.angle) : [];
  const wrap = <T,>(a: T[]) => (complete && a.length ? [...a, a[0]] : a);
  const xw = complete ? [...xs, period] : xs;
  const ktI = mode === "load" ? ev.parameters.kt_Nm_per_Apeak * iShown * Math.cos((gamma * Math.PI) / 180) : null;
  const allConverged = live && nReady ? live.frames.every((x) => x.f.converged) : f?.converged ?? true;
  const pc = PHASE_COLOR[theme];
  // cogging repeats every 360 / lcm(slots, poles) degrees; say so when the frames are too far apart to resolve it
  const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a);
  const cogPeriod = (360 * gcd(Q, 2 * p)) / (Q * 2 * p);
  const stepDeg = live ? period / live.angles.length : period / Number(nFrames);
  const perCog = cogPeriod / stepDeg;
  const coarse = perCog < 5.5;
  const cogNote = `Cogging repeats every ${fmt(cogPeriod, 3)}° and the frames are ${fmt(stepDeg, 3)}° apart`;

  // ETA
  const est = single ? single.fr.f.solve_time_s * 1.25 + 0.15 : null;
  let eta: string | null = null;
  if (live?.running && nReady > 0) eta = secs(((performance.now() - live.t0) / nReady) * (live.angles.length - nReady) / 1000);

  return (
    <div className="results">
      <div className="ctl-row">
        <div data-testid="fem-mode"><Segmented value={mode} options={MODES} onChange={setMode} /></div>
        {mode !== "open" && (
          <>
            <NumCtl label="Current" unit="A peak" value={iShown} min={0} step={1} title="Peak line current" onChange={(v) => setIPeak(v)} />
            <NumCtl label="Advance" unit="°" value={gamma} min={-90} max={90} step={5}
              title="Current advance angle gamma in electrical degrees; 0 puts the current where it makes the most torque" onChange={setGamma} />
          </>
        )}
        <Ctl label="Detail" title="Resolution of the picture. Fine is sharper when zoomed in and a little slower.">
          <Segmented value={res} onChange={setRes} options={[{ value: "320", label: "Normal" }, { value: "480", label: "Fine" }]} />
        </Ctl>
      </div>
      <div className="fem-explain">{EXPLAIN[mode]}</div>

      <div className="ctl-row transport" role="group" aria-label="Animation">
        {!hasSeq && (
          <NumCtl label="Rotor angle" unit="° mech" value={angle} min={-360} max={360} step={1}
            title={`Rotor position, counter-clockwise. One electrical period is ${fmt(period, 4)}° here.`} onChange={setAngle} />
        )}
        <Ctl label="Frames" title="Rotor positions computed across one electrical period">
          <Segmented value={nFrames} onChange={(v) => { setNFrames(v); if (hasSeq) { discard(); setHint(true); } }}
            options={[{ value: "12", label: "12" }, { value: "24", label: "24" }, { value: "36", label: "36" }]} />
        </Ctl>
        {live?.running
          ? <button type="button" className="btn" data-testid="fem-compute" onClick={cancel}>✕ Cancel</button>
          : <button type="button" className={`btn ${complete ? "" : "primary"}`} data-testid="fem-compute" onClick={compute}
            title="Solve the field at every rotor position of one electrical period, then play it as a loop">
            {complete ? "Recompute" : "Compute animation"}
          </button>}
        {!hasSeq && est !== null && <span className="hint">about {secs(est * Number(nFrames))} for {nFrames} frames</span>}
        {live && hasSeq && (
          <>
            <div className="fem-progress" data-testid="fem-progress" role="progressbar" aria-label="Frames computed"
              aria-valuemin={0} aria-valuemax={live.angles.length} aria-valuenow={nReady}>
              <div style={{ width: `${(100 * nReady) / live.angles.length}%` }} />
            </div>
            <span className="ctl"><b className="num">{nReady} / {live.angles.length}</b>{live.running ? (eta ? ` · about ${eta} left` : " · starting…") : complete ? " frames" : " frames (stopped)"}</span>
          </>
        )}
        {hasSeq && (
          <>
            <button type="button" className={`btn ${playing ? "" : "primary"}`} data-testid="fem-play" disabled={!canPlay} aria-pressed={playing}
              onClick={() => setPlaying(!playing)}>{playing ? "❚❚ Pause" : "▶ Play"}</button>
            <Ctl label="Speed">
              <Segmented value={speed} onChange={setSpeed} options={[{ value: "0.5", label: "½×" }, { value: "1", label: "1×" }, { value: "2", label: "2×" }]} />
            </Ctl>
            <label className="ctl scrub">
              <span>Rotor angle</span>
              <input type="range" data-testid="fem-scrub" min={0} max={Math.max(0, nReady - 1)} step={1} value={Math.min(idx, Math.max(0, nReady - 1))}
                disabled={nReady < 2} aria-label="Rotor angle of the frame shown"
                onChange={(e) => { setPlaying(false); setIdx(Number(e.target.value)); }} />
            </label>
            <span className="ctl" title="Where the rotor is in its revolution"><b className="num" data-testid="fem-rotor-angle">{fmt(rotorDeg, 3)}°</b> mech</span>
            {!live?.running && <button type="button" className="btn" onClick={discard} title="Go back to a single frame at any rotor angle">Single frame</button>}
          </>
        )}
      </div>
      {hint && !hasSeq && <Notice level="info">The inputs changed, so the animation was dropped. This is a single frame for the new inputs; press “Compute animation” to animate it again.</Notice>}
      {live?.error && <Notice level="error">The animation stopped: {live.error}</Notice>}
      {!seqFrame && singleErr && <Notice level="error">{singleErr}</Notice>}

      {!f || !frame
        ? !singleErr && <div className="muted"><span className="spinner" /> Solving the field…</div>
        : (
          <>
            <div className="stat-grid">
              <Tile id="fem-torque" label={mode === "open" ? "Cogging torque at this angle" : "Torque at this angle"} value={si(f.torque_Nm, "N·m")}
                sub={`FEM, rotor at ${fmt(f.rotor_angle_deg, 3)}° mech${mode === "open" ? "" : `, ${fmt(f.i_peak_A)} A peak`}`} />
              <Tile id="fem-torque-mean" label="Mean torque (FEM)" value={complete ? si(stats.mean, "N·m") : "–"}
                sub={complete ? (ktI !== null ? `analytic Kt × I: ${si(ktI, "N·m")}` : mode === "open" ? (coarse ? "would be zero with finer angle steps" : "cogging averages to about zero") : `over ${nReady} rotor angles`) : "compute the animation to get it"} />
              <Tile id="fem-ripple" label={mode === "open" ? "Cogging, peak to peak" : "Torque ripple (FEM)"}
                value={complete ? (mode === "load" && stats.ripplePct !== null ? fmt(stats.ripplePct, 3) : si(stats.pp, "N·m")) : "–"}
                unit={complete && mode === "load" && stats.ripplePct !== null ? "%" : undefined}
                sub={complete ? (mode === "load" ? `${si(stats.pp, "N·m")} peak to peak` : `over ${nReady} rotor angles`) : "compute the animation to get it"} />
              <Tile id="fem-b-tooth" label="Tooth flux density" value={fmt(f.iron.B_tooth, 3)} unit="T"
                sub={`tooth tip peak ${fmt(f.iron.B_tooth_tip_max, 3)} T`} title="Mean flux density in the most loaded tooth body, and the highest value at a tooth tip" />
              <Tile id="fem-b-syoke" label="Stator yoke, peak" value={fmt(f.iron.B_stator_yoke_max, 3)} unit="T" sub={`mean ${fmt(f.iron.B_stator_yoke_mean, 3)} T`} />
              <Tile id="fem-b-ryoke" label="Rotor yoke, peak" value={fmt(f.iron.B_rotor_yoke_max, 3)} unit="T" sub={`mean ${fmt(f.iron.B_rotor_yoke_mean, 3)} T`} />
              <Tile id="fem-solve" label="Solve time" value={fmt(f.solve_time_s, 2)} unit="s"
                sub={`${f.mesh.nodes.toLocaleString("en-US")} nodes, ${f.mesh.triangles.toLocaleString("en-US")} triangles`} />
              <Tile id="fem-converged" label="Solver"
                value={allConverged ? <Status level="good">Converged</Status> : <Status level="warning">Not converged</Status>}
                sub={allConverged ? "nonlinear iron, saturation included" : "treat these numbers with caution"} />
            </div>

            <div className="card">
              <div className="fem-card-title">
                {mode === "open" ? "Field of the magnets" : mode === "load" ? "Field of the running motor" : "Field of the stator currents"}
                {stale && <span className="hint"> <span className="spinner" /> solving…</span>}
              </div>
              <div className="fem-card-sub">
                Rotor at {fmt(rotorDeg, 3)}° mechanical{mode !== "open" && <> · phase currents A {fmt(f.currents_A[0], 3)}, B {fmt(f.currents_A[1], 3)}, C {fmt(f.currents_A[2], 3)} A</>}
                {" "}· highest flux density {fmt(f.b_max_T, 3)} T{f.b_max_T > f.b_scale_T ? ` (colours stop at ${f.b_scale_T} T)` : ""}
              </div>
              <div className="fem-toggles" style={{ marginBottom: 8 }}>
                <Toggle checked={show.lines} onChange={(v) => setShow({ ...show, lines: v })} label="Flux lines" />
                <Toggle checked={show.color} onChange={(v) => setShow({ ...show, color: v })} label="Flux density colour" />
                <Toggle checked={show.outlines} onChange={(v) => setShow({ ...show, outlines: v })} label="Part outlines" />
                <Toggle checked={show.rotor} onChange={(v) => setShow({ ...show, rotor: v })} label="Rotor motion" />
                <Ctl label="Lines">
                  <Segmented value={lineCount} onChange={setLineCount} options={[{ value: "24", label: "Fewer" }, { value: "32", label: "Normal" }, { value: "40", label: "More" }]} />
                </Ctl>
              </div>
              <FemMap testId="chart-fem-map" frame={frame.dec} outerRadiusMm={f.outer_radius_m * 1e3} levels={levels} theme={theme}
                show={show} gapView={gapView} rotor={rotor} dimmed={stale} />
              <div className="fem-legend">
                <span><i className="sw" />flux line: the same amount of flux passes between any two neighbours, so crowded lines mean a strong field</span>
                <span><i className="sw thin" />outline of iron, magnets and coils</span>
                {show.rotor && (
                  <>
                    <span><i className="dot mark" />marker fixed to the {ringName} at magnet 1; the trail shows how far it has turned since 0° (dashed tick)</span>
                    <span><i className="sq n" /><i className="sq s" />magnet poles facing the air gap, north / south</span>
                  </>
                )}
              </div>
              <div className="hint" style={{ marginTop: 6 }}>
                The line spacing is held fixed while the rotor turns, so frames compare directly.
                {hasSeq && <> The field repeats exactly every electrical period ({fmt(period, 4)}° here, two magnets on), so the same {live?.angles.length} frames are replayed on every lap and the marker carries on: one full turn takes {p} loops.</>} Values above {f.b_scale_T} T show as the top colour. Positive rotation is counter-clockwise. Model: {f.model}.
              </div>
            </div>

            {live && nReady >= 2 ? (
              <>
                <LineChart testId="chart-fem-torque"
                  title={mode === "open" ? "Cogging torque from FEM" : "Torque from FEM"}
                  subtitle={`${nReady} solved rotor angles across one electrical period (${fmt(period, 4)}° mechanical)`}
                  cursorX={seqFrame?.angle} x={xw} xDomain={[0, period]} xLabel="Rotor angle (deg mechanical)" xUnit="° mech" yLabel={`Torque (${tUnit})`} yUnit={tUnit}
                  zeroLine={mode !== "load"} includeZero={mode !== "load" ? true : undefined}
                  series={[{ name: mode === "open" ? "Cogging torque (FEM)" : "Torque (FEM)", color: SERIES[theme][0], y: wrap(tq.map((v) => v * k)) }]}
                  refLines={mode === "load" && complete ? [{ y: stats.mean * k, label: "FEM mean" }, ...(ktI !== null ? [{ y: ktI * k, label: "Analytic Kt × I" }] : [])] : undefined}
                  note={mode === "open"
                    ? <>This is cogging torque: no current flows. The Torque tab shows a quick analytic estimate of it; this curve is the finite-element value at the computed angles only.
                      {coarse ? ` ${cogNote}, so the curve and its peak-to-peak value catch only ${fmt(perCog, 2)} points per cogging cycle and can miss the true peak.` : ""}</>
                    : mode === "load"
                      ? <>The other tabs estimate torque from formulas (Kt × current). This is the finite-element value at the computed angles, including saturation and slotting.
                        {coarse ? ` ${cogNote}, so the ripple figure is approximate.` : ""}</>
                      : "With the magnets off a surface-magnet motor makes almost no torque; what is left is numerical noise and a small reluctance effect."} />
                {mode !== "open" && (
                  <LineChart testId="chart-fem-currents" title="Phase currents applied" height={190}
                    cursorX={seqFrame?.angle} x={xw} xDomain={[0, period]} xLabel="Rotor angle (deg mechanical)" xUnit="° mech" yLabel="Current (A)" yUnit="A" zeroLine
                    series={PH.map((n, i) => ({ name: `Phase ${n}`, color: pc[n], y: wrap(live.frames.map((x) => x.f.currents_A[i])) }))} />
                )}
                <LineChart testId="chart-fem-flux" title="Flux linked by each phase (FEM)" height={190}
                  subtitle="The back-EMF is the rate of change of these curves"
                  cursorX={seqFrame?.angle} x={xw} xDomain={[0, period]} xLabel="Rotor angle (deg mechanical)" xUnit="° mech" yLabel="Flux linkage (mWb)" yUnit="mWb" zeroLine
                  series={PH.map((n, i) => ({ name: `Phase ${n}`, color: pc[n], y: wrap(live.frames.map((x) => x.f.flux_linkage_Wb[i] * 1e3)) }))} />
              </>
            ) : (
              <div className="card muted">
                Press “Compute animation” to solve the field at {nFrames} rotor positions across one electrical period. You then get the field as a moving
                picture, and the torque, phase currents and flux linkages plotted against rotor angle.
              </div>
            )}
          </>
        )}
    </div>
  );
}
