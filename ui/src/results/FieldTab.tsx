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
import type { FieldResult } from "../types";

export function FieldTab() {
  const theme = useStore((s) => s.theme);
  const c = useResults((s) => s.field);
  const set = useResults((s) => s.set);
  const state = useSim<FieldResult, { rotor_angle_deg: number; span: "pole_pair" | "full"; T_magnet: number; n_theta: number; n_r: number }>(
    "field", (d, o, sig) => api.field(d, o, sig),
    { rotor_angle_deg: c.angle, span: c.span, T_magnet: c.Tm, n_theta: c.span === "full" ? 721 : 361, n_r: 24 });
  return (
    <div className="results">
      <div className="ctl-row">
        <NumCtl label="Rotor angle" unit="° mech" value={c.angle} step={1} min={-360} max={360} onChange={(v) => set("field", { angle: v })} />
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
      <SimFrame state={state}>{(f) => {
        const hi = f.harmonics.order_electrical.map((_, i) => i).filter((i) => f.harmonics.order_electrical[i] <= 25);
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
            <LineChart testId="chart-gap-field" title="Flux density in the middle of the air gap"
              subtitle={`At radius ${fmt(f.gap.radius_m * 1e3, 4)} mm, rotor at ${fmt(f.rotor_angle_deg)}°`}
              x={f.theta_deg} xLabel="Angle around the stator (deg mechanical)" xUnit="° mechanical" yLabel="Flux density (T)" yUnit="T" zeroLine digits={3}
              series={[
                { name: "Radial", color: SERIES[theme][0], y: f.gap.Br_T },
                { name: "Tangential", color: SERIES[theme][1], y: f.gap.Bt_T },
              ]} />
            <PolarFieldMap testId="chart-field-map" theme={theme} title="Field in the magnets and the air gap"
              subtitle="Drawn to scale between the rotor iron and the stator bore"
              map={f.map} thetaDeg={f.theta_deg} quantity={c.quantity} ticks={c.ticks}
              note="Dashed line: magnet surface. Short strokes follow the local field direction." />
            <BarChart testId="chart-field-harmonics" title="Air-gap field harmonics" subtitle="Amplitude of the radial flux density"
              categories={hi.map((i) => f.harmonics.order_electrical[i])} xLabel="Harmonic order (electrical)" yLabel="Flux density (T)" yUnit="T"
              series={[{ name: "Radial B", color: SERIES[theme][0], values: hi.map((i) => f.harmonics.Br_T[i]) }]} />
            <div className="chart-note" data-testid="field-model">
              Model: {f.model}. The stator is treated as a smooth bore, so slot openings do not show here; maps with slots and saturation will come from the FEM solver.
            </div>
          </>
        );
      }}</SimFrame>
    </div>
  );
}
