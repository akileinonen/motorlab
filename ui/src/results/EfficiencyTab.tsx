import { useMemo } from "react";
import { api } from "../api";
import { useStore } from "../store";
import { useSim } from "../useSim";
import { SERIES } from "../colors";
import { fmt, pct, si } from "../units";
import { Segmented } from "../ui";
import { Heatmap } from "../charts/Heatmap";
import { LineChart } from "../charts/LineChart";
import { extentOf } from "../charts/scales";
import { Ctl, NumCtl, SimFrame, Tile } from "./common";
import { useResults } from "./resultsStore";
import type { EfficiencyMap } from "../types";

const LEVELS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97];

function MapView({ m }: { m: EfficiencyMap }) {
  const theme = useStore((s) => s.theme);
  const setTab = useStore((s) => s.setTab);
  const c = useResults((s) => s.eff);
  const op = useResults((s) => s.op);
  const set = useResults((s) => s.set);
  const peak = m.peak_efficiency;
  const dom = useMemo<[number, number] | undefined>(() => {
    const e = extentOf(...m.efficiency);
    if (!e) return undefined;
    const lo = Math.max(e[0], Math.floor((e[1] - 0.35) * 20) / 20);
    return [Math.min(lo, e[1] - 0.01), e[1]];
  }, [m.efficiency]);
  const levels = useMemo(() => (dom ? LEVELS.filter((l) => l > dom[0] + 0.005 && l < dom[1] - 0.002) : []), [dom]);
  const tMax = Math.max(...m.envelope_torque_Nm), pMax = Math.max(...m.envelope_power_W);
  const iP = m.envelope_power_W.indexOf(pMax);
  const pick = (x: number, y: number) => set("op", { speed: Number(x.toPrecision(4)), torque: Number(y.toPrecision(3)), by: "torque" });
  const selected = op.speed !== null && op.torque !== null && op.by === "torque" ? { x: op.speed, y: op.torque } : null;
  const second = c.second === "loss" ? m.loss_W : m.power_W;
  const extra = (i: number, j: number) => [
    { name: "efficiency", value: pct(m.efficiency[i][j], 1) },
    { name: "total loss", value: si(m.loss_W[i][j], "W") },
    { name: "output power", value: si(m.power_W[i][j], "W") },
  ];
  const overlays = [{ name: "Maximum torque", x: m.speed_rpm, y: m.envelope_torque_Nm }];
  return (
    <>
      <div className="stat-grid">
        <Tile id="peak-efficiency" label="Peak efficiency" value={pct(peak, 1)}
          sub={peak === null ? "no feasible point" : `at ${fmt(m.peak_efficiency_at.speed_rpm, 3)} rpm, ${fmt(m.peak_efficiency_at.torque_Nm, 3)} N·m`} />
        <Tile id="eff-no-load" label="No-load speed" value={fmt(m.no_load_speed_rpm, 3)} unit="rpm" sub="back-EMF reaches the voltage limit" />
        <Tile id="max-torque" label="Maximum torque" value={fmt(tMax, 3)} unit="N·m" sub="at the current limit" />
        <Tile id="max-power" label="Maximum power" value={si(pMax, "W")} sub={`at ${fmt(m.speed_rpm[iP], 3)} rpm`} />
      </div>
      <Heatmap testId="chart-efficiency" theme={theme} title="Efficiency over speed and torque" smooth
        subtitle="Click a point to study it in the Operating point tab"
        x={m.speed_rpm} y={m.torque_Nm} values={m.efficiency} domain={dom} height={340}
        xLabel="Speed (rpm)" yLabel="Torque (N·m)" xUnit="rpm" yUnit="N·m" valueLabel="Efficiency" valueName="efficiency"
        format={(v) => pct(v, v >= 0.9 ? 1 : 0)} contours={levels} contourFormat={(v) => `${Math.round(v * 100)} %`}
        overlays={overlays} selected={selected} onPick={pick}
        markers={peak !== null ? [{ x: m.peak_efficiency_at.speed_rpm, y: m.peak_efficiency_at.torque_Nm, label: `Peak ${pct(peak, 1)}` }] : []}
        extra={(i, j) => extra(i, j).slice(1)} />
      {selected && (
        <div className="row" data-testid="eff-selected">
          <span>Selected: <b>{fmt(selected.x, 4)} rpm</b>, <b>{fmt(selected.y, 3)} N·m</b></span>
          <button className="btn" onClick={() => setTab("operating")}>Open in Operating point</button>
        </div>
      )}
      <Heatmap testId="chart-eff-second" theme={theme} smooth height={280}
        title={c.second === "loss" ? "Total loss over speed and torque" : "Output power over speed and torque"}
        x={m.speed_rpm} y={m.torque_Nm} values={second} xLabel="Speed (rpm)" yLabel="Torque (N·m)" xUnit="rpm" yUnit="N·m"
        valueLabel={c.second === "loss" ? "Loss (W)" : "Power (W)"} valueName={c.second === "loss" ? "total loss" : "output power"}
        format={(v) => fmt(v, 3)} overlays={overlays} selected={selected} onPick={pick}
        extra={(i, j) => extra(i, j).filter((r) => r.name !== (c.second === "loss" ? "total loss" : "output power"))} />
      <div className="two-col">
        <LineChart testId="chart-envelope" title="Maximum torque against speed" height={210} includeZero
          x={m.speed_rpm} xLabel="Speed (rpm)" xUnit="rpm" yLabel="Torque (N·m)" yUnit="N·m"
          series={[{ name: "Maximum torque", color: SERIES[theme][0], y: m.envelope_torque_Nm }]} />
        <LineChart testId="chart-envelope-power" title="Maximum output power against speed" height={210} includeZero
          x={m.speed_rpm} xLabel="Speed (rpm)" xUnit="rpm" yLabel="Power (W)" yUnit="W"
          series={[{ name: "Maximum power", color: SERIES[theme][0], y: m.envelope_power_W }]} />
      </div>
      <div className="chart-note">
        Computed with the winding at {fmt(m.T_winding_C, 3)} °C and the magnets at {fmt(m.T_magnet_C, 3)} °C. The limits are the drive's
        current and voltage; whether a point can be held continuously depends on cooling, see the Operating point tab.
      </div>
    </>
  );
}

export function EfficiencyTab() {
  const c = useResults((s) => s.eff);
  const set = useResults((s) => s.set);
  const opts = useMemo(() => ({ n_speed: c.res, n_torque: c.res, ...(c.maxSpeed ? { max_speed_rpm: c.maxSpeed } : {}) }), [c.res, c.maxSpeed]);
  const state = useSim<EfficiencyMap, typeof opts>("efficiency_map", (d, o, sig) => api.efficiencyMap(d, o, sig), opts);
  return (
    <div className="results">
      <div className="ctl-row">
        <Ctl label="Resolution">
          <Segmented value={String(c.res) as "15" | "25" | "40"} onChange={(v) => set("eff", { res: Number(v) as 15 | 25 | 40 })}
            options={[{ value: "15", label: "Coarse" }, { value: "25", label: "Normal" }, { value: "40", label: "Fine" }]} />
        </Ctl>
        <NumCtl label="Max speed" unit="rpm" value={c.maxSpeed} min={1} step={100} placeholder="auto" title="Leave empty for 1.5 × no-load speed (with field weakening)"
          onChange={(v) => set("eff", { maxSpeed: v })} />
        {c.maxSpeed !== null && <button className="btn" onClick={() => set("eff", { maxSpeed: null })}>Auto</button>}
        <Ctl label="Second map">
          <Segmented value={c.second} onChange={(v) => set("eff", { second: v })}
            options={[{ value: "loss", label: "Total loss" }, { value: "power", label: "Output power" }]} />
        </Ctl>
      </div>
      <SimFrame state={state}>{(m) => <MapView m={m} />}</SimFrame>
    </div>
  );
}
