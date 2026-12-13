import { api } from "../api";
import { useStore } from "../store";
import { useSim } from "../useSim";
import { SERIES } from "../colors";
import { fmt, si } from "../units";
import { Segmented, Toggle } from "../ui";
import { LineChart } from "../charts/LineChart";
import { BarChart } from "../charts/BarChart";
import { PolarFieldMap, type FieldQuantity } from "../charts/PolarFieldMap";
import { Ctl, NumCtl, SimFrame, Tile } from "./common";
import { useResults } from "./resultsStore";
import type { FieldResult, Geometry } from "../types";
import { useMemo } from "react";
import { shiftPeriodic, toothSeries } from "../charts/periodic";
import { extentOf, niceScale } from "../charts/scales";
import { usePlayhead, type AngleClock } from "./playhead";

const SPEEDS = [0.25, 0.5, 1, 2];
const SECONDS_PER_ELECTRICAL_PERIOD = 3;

export function FieldTab() {
  const theme = useStore((s) => s.theme);
  const geom = useStore((s) => s.evaluation?.design.geometry ?? null);
  const c = useResults((s) => s.field);
  const set = useResults((s) => s.set);
  const state = useSim<FieldResult, { rotor_angle_deg: number; span: "pole_pair" | "full"; T_magnet: number; n_theta: number; n_r: number }>(
    "field", (d, o, sig) => api.field(d, o, sig),
    { rotor_angle_deg: c.angle, span: c.span, T_magnet: c.Tm, n_theta: c.span === "full" ? 721 : 361, n_r: 24 });
  const pp = Math.max(1, (geom?.poles ?? 2) / 2);
  const elPeriod = 360 / pp; // mechanical degrees per electrical period
  const scrubPeriod = c.span === "full" ? 360 : elPeriod;
  const play = usePlayhead(scrubPeriod, elPeriod / SECONDS_PER_ELECTRICAL_PERIOD);
  const delta = play.angle; // rotor travel since the computed position, mechanical degrees
  const rotorNow = c.angle + delta;

  return (
    <div className="results">
      <div className="ctl-row">
        <NumCtl label="Start angle" unit="° mech" value={c.angle} step={1} min={-360} max={360} onChange={(v) => set("field", { angle: v })}
          title="Rotor position the field is computed for; the animation turns the rotor on from here." />
        <Ctl label="Show">
          <Segmented value={c.span} onChange={(v) => set("field", { span: v })}
            options={[{ value: "pole_pair", label: "One pole pair" }, { value: "full", label: "Full turn" }]} />
        </Ctl>
        <NumCtl label="Magnet temperature" unit="°C" value={c.Tm} min={-40} max={250} step={10} onChange={(v) => set("field", { Tm: v })} />
        <Ctl label="Map">
          <Segmented<FieldQuantity> value={c.quantity} onChange={(v) => set("field", { quantity: v })}
            options={[{ value: "Bmag", label: "|B|" }, { value: "Br", label: "Radial" }, { value: "Bt", label: "Tangential" }]} />
        </Ctl>
        <Toggle checked={c.ticks} onChange={(v) => set("field", { ticks: v })} label="Direction strokes" />
      </div>
      <div className="ctl-row transport" role="group" aria-label="Rotor animation">
        <button type="button" className={`btn ${play.playing ? "" : "primary"}`} data-testid="field-play" aria-pressed={play.playing}
          onClick={() => play.setPlaying(!play.playing)} title="Turn the rotor (counter-clockwise, the direction of positive torque)">
          {play.playing ? "❚❚ Pause" : "▶ Play"}
        </button>
        <Ctl label="Speed">
          <Segmented value={String(play.speed)} onChange={(v) => play.setSpeed(Number(v))}
            options={SPEEDS.map((v) => ({ value: String(v), label: `${v}×` }))} />
        </Ctl>
        <label className="ctl scrub">
          <span>Rotor</span>
          <input type="range" data-testid="field-scrub" min={0} max={scrubPeriod} step="any" value={delta}
            aria-label="Rotor travel" onChange={(e) => { play.setPlaying(false); play.scrub(Number(e.target.value)); }} />
        </label>
        <span className="ctl" data-testid="field-angle" title="Rotor position: mechanical angle, and the same in electrical degrees (mechanical × pole pairs)">
          <b className="num">{rotorNow.toFixed(1)}°</b> mech · <b className="num">{(((delta * pp) % 360 + 360) % 360).toFixed(0)}°</b> elec
        </span>
      </div>
      <SimFrame state={state}>{(f) => <FieldCharts f={f} theme={theme} geom={geom} delta={delta} clock={play.clock} elPeriod={elPeriod} />}</SimFrame>
    </div>
  );
}

function FieldCharts(p: { f: FieldResult; theme: "dark" | "light"; geom: Geometry | null; delta: number; clock: AngleClock; elPeriod: number }) {
  const { f, theme, geom, delta, elPeriod } = p;
  const c = useResults((s) => s.field);
  const n = f.theta_deg.length;
  const th0 = f.theta_deg[0], span = f.theta_deg[n - 1] - th0;
  const hi = f.harmonics.order_electrical.map((_, i) => i).filter((i) => f.harmonics.order_electrical[i] <= 25);
  const shift = (delta / span) * (n - 1);
  const brNow = useMemo(() => shiftPeriodic(f.gap.Br_T, shift), [f, shift]);
  const btNow = useMemo(() => shiftPeriodic(f.gap.Bt_T, shift), [f, shift]);
  // fixed axis so the travelling wave does not make the chart jump
  const yDomain = useMemo((): [number, number] => {
    const e = extentOf(f.gap.Br_T, f.gap.Bt_T) ?? [-1, 1];
    const m = niceScale(-Math.max(Math.abs(e[0]), Math.abs(e[1])) * 1.05, Math.max(Math.abs(e[0]), Math.abs(e[1])) * 1.05, 5).domain;
    return m;
  }, [f]);
  // what tooth 1 (between slot 1 at 0 deg and slot 2) sees over one electrical period
  const tooth = useMemo(() => {
    if (!geom) return null;
    const pitch = 360 / geom.slots;
    const N = 180;
    const alphas = Array.from({ length: N + 1 }, (_, k) => f.rotor_angle_deg + (k * elPeriod) / N);
    const ring = { y: f.gap.Br_T, x0: th0, period: span };
    const t = toothSeries(ring, f.rotor_angle_deg, alphas, 0, pitch, f.gap.radius_m, geom.stack_length);
    const peak = Math.max(...t.flux.map(Math.abs));
    const unit = peak >= 1e-3 ? { k: 1e3, u: "mWb" } : { k: 1e6, u: "µWb" };
    return { alphas, B: t.B, flux: t.flux.map((v) => v * unit.k), unit: unit.u, pitch };
  }, [f, geom, elPeriod, th0, span]);
  const cursor = f.rotor_angle_deg + (((delta % elPeriod) + elPeriod) % elPeriod);

  return (
    <>
      <div className="stat-grid">
        <Tile id="b-gap-fund" label="Air-gap B, fundamental" value={fmt(f.gap.Br_fundamental_T, 3)} unit="T" />
        <Tile id="b-gap-peak" label="Air-gap B, peak" value={fmt(f.gap.Br_peak_T, 3)} unit="T" />
        <Tile id="saturation" label="Saturation factor" value={fmt(f.saturation_factor, 3)} sub="1 = iron carries the flux freely" />
        <Tile id="b-tooth" label="Tooth B" value={fmt(f.iron.B_tooth, 3)} unit="T" />
        <Tile id="b-yoke" label="Yoke B, stator / rotor" value={`${fmt(f.iron.B_stator_yoke, 3)} / ${fmt(f.iron.B_rotor_yoke, 3)}`} unit="T" />
        <Tile id="flux-pole" label="Flux per pole" value={si(f.iron.flux_per_pole, "Wb")} />
      </div>
      <PolarFieldMap testId="chart-field-map" theme={theme} title="Field in the magnets and the air gap"
        subtitle="To scale between the rotor iron and the stator bore. The view is fixed on the stator; the magnets' field turns with the rotor."
        map={f.map} thetaDeg={f.theta_deg} quantity={c.quantity} ticks={c.ticks} offsetSource={p.clock}
        stator={geom ? { slots: geom.slots, slotOpening: geom.slot_opening, boreRadius: geom.stator_gap_radius } : undefined}
        poles={geom?.poles}
        note="Dashed line: magnet surface. Thick marks and numbers on the stator side: slot openings and slot numbers (they do not move). N / S ride on the magnets. Short strokes follow the local field direction." />
      <LineChart testId="chart-gap-field" title="Flux density in the middle of the air gap"
        subtitle={`At radius ${fmt(f.gap.radius_m * 1e3, 4)} mm, rotor at ${fmt(f.rotor_angle_deg + delta, 4)}°. The wave travels with the rotor.`}
        x={f.theta_deg} xLabel="Angle around the stator (deg mechanical)" xUnit="° mechanical" yLabel="Flux density (T)" yUnit="T" zeroLine digits={3}
        yDomain={yDomain}
        series={[
          { name: "Radial", color: SERIES[theme][0], y: brNow },
          { name: "Tangential", color: SERIES[theme][1], y: btNow },
        ]} />
      {tooth && (
        <div className="two-col">
          <LineChart testId="chart-tooth-b" title="What tooth 1 sees: flux density" height={170}
            subtitle={`Radial B at the center of tooth 1 (${fmt(tooth.pitch / 2, 3)}° on the stator) while the rotor turns one electrical period`}
            x={tooth.alphas} xLabel="Rotor angle (deg mechanical)" xUnit="° mechanical" yLabel="Flux density (T)" yUnit="T" zeroLine digits={3}
            cursorX={cursor} series={[{ name: "Radial B at tooth 1", color: SERIES[theme][0], y: tooth.B }]} />
          <LineChart testId="chart-tooth-flux" title="What tooth 1 sees: flux through the tooth" height={170}
            subtitle="Radial B summed over one slot pitch × stack length. Its rate of change is what induces the back-EMF in a coil on this tooth."
            x={tooth.alphas} xLabel="Rotor angle (deg mechanical)" xUnit="° mechanical" yLabel={`Flux (${tooth.unit})`} yUnit={tooth.unit} zeroLine digits={3}
            cursorX={cursor} series={[{ name: "Flux through tooth 1", color: SERIES[theme][2], y: tooth.flux }]} />
        </div>
      )}
      <BarChart testId="chart-field-harmonics" title="Air-gap field harmonics" subtitle="Amplitude of the radial flux density"
        categories={hi.map((i) => f.harmonics.order_electrical[i])} xLabel="Harmonic order (electrical)" yLabel="Flux density (T)" yUnit="T"
        series={[{ name: "Radial B", color: SERIES[theme][0], values: hi.map((i) => f.harmonics.Br_T[i]) }]} />
      <div className="chart-note" data-testid="field-model">
        This is the field of the magnets alone (open circuit, no current in the winding). Model: {f.model}. The stator is treated as a smooth bore,
        so slot openings do not disturb the pattern here; maps with slots and saturation will come from the FEM solver.
        The stator's own field, made by the phase currents, is shown in the 3D view's Run mode.
      </div>
    </>
  );
}
