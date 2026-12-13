import { useMemo } from "react";
import { api } from "../api";
import { useStore } from "../store";
import { useSim } from "../useSim";
import { SERIES } from "../colors";
import { fmt, pct, si } from "../units";
import { Segmented, Toggle } from "../ui";
import { BarList } from "../charts/common";
import { Ctl, NumCtl, SimFrame, Status, Tile } from "./common";
import { defaultOperatingPoint, useResults } from "./resultsStore";
import type { OperatingPoint } from "../types";

const LOSS_NAMES: [keyof OperatingPoint["losses_W"], string][] = [
  ["copper_dc", "Copper, DC resistance"], ["copper_ac", "Copper, AC (proximity)"], ["iron", "Iron"], ["magnet", "Magnet eddy currents"], ["rotor_iron", "Rotor back iron"], ["mechanical", "Bearings and windage"],
];
const LIMIT_WORDS: Record<string, string> = { voltage: "the supply voltage is too low for this speed and torque", current: "it needs more current than the drive allows" };

function View({ r, thermal }: { r: OperatingPoint; thermal: boolean }) {
  const theme = useStore((s) => s.theme);
  const color = SERIES[theme][0];
  const L = r.losses_W, lim = r.limits;
  const runaway = r.T_winding_C >= 590;
  const tw = runaway ? "over 600" : fmt(r.T_winding_C, 3);
  const hotW = r.T_winding_C > lim.T_winding_max_C, hotM = r.T_magnet_C > lim.T_magnet_max_C;
  const j = r.current_density_A_per_mm2;
  return (
    <>
      <div className="card" data-testid="op-status" style={{ display: "grid", gap: 6 }}>
        {r.feasible
          ? <Status level="good">Reachable within the drive's voltage and current limits</Status>
          : <Status level="critical">Not reachable: {LIMIT_WORDS[r.limit ?? ""] ?? `the ${r.limit ?? "drive"} limit binds`}</Status>}
        {thermal && (hotW || hotM
          ? <Status level={runaway ? "critical" : "warning"}>
            {runaway ? "Thermal runaway in steady state: short bursts only" : `Too hot to hold continuously: ${hotW ? "winding" : "magnets"} above the limit`}
          </Status>
          : <Status level="good">Can be held continuously: temperatures settle below the limits</Status>)}
        {r.demag.safe
          ? <Status level="good">Magnets safe from demagnetization (margin {fmt(r.demag.margin_T, 2)} T)</Status>
          : <Status level="critical">Demagnetization risk: magnet flux density falls {fmt(-r.demag.margin_T, 2)} T below the knee at {fmt(r.T_magnet_C, 3)} °C</Status>}
      </div>
      <div className="stat-grid">
        <Tile id="op-power" label="Output power" value={si(r.power_out_W, "W")} sub={`${si(r.power_in_W, "W")} electrical in`} />
        <Tile id="op-efficiency" label="Efficiency" value={pct(r.efficiency, 1)} />
        <Tile id="op-torque" label="Shaft torque" value={fmt(r.torque_Nm, 3)} unit="N·m" sub={`${fmt(r.torque_em_Nm, 3)} N·m electromagnetic`} />
        <Tile id="op-current" label="Line current" value={fmt(r.i_peak_A, 3)} unit="A peak" sub={`${fmt(r.i_rms_A, 3)} A RMS, limit ${fmt(lim.i_max_A, 3)} A peak`} />
        <Tile id="op-idq" label="Current, d / q axis" value={`${fmt(r.i_d_A, 3)} / ${fmt(r.i_q_A, 3)}`} unit="A"
          sub={r.i_d_A < -1e-6 ? "field weakening active" : "no field weakening"} />
        <Tile id="op-voltage" label="Phase voltage, peak" value={fmt(r.v_peak_phase_V, 3)} unit="V" sub={`limit ${fmt(r.v_limit_V, 3)} V (${pct(r.v_peak_phase_V / r.v_limit_V, 0)} used)`} />
        <Tile id="op-pf" label="Power factor" value={fmt(r.power_factor, 3)} />
        <Tile id="op-freq" label="Electrical frequency" value={fmt(r.frequency_Hz, 3)} unit="Hz" />
        <Tile id="op-j" label="Current density" value={fmt(j, 3)} unit="A/mm²"
          sub={j > 10 ? "above 8 to 10: needs strong cooling or short duty" : j > 8 ? "8 to 10: needs good cooling if continuous" : "fine for continuous duty"} />
        <Tile id="op-tw" label="Winding temperature" value={tw} unit="°C" sub={`limit ${fmt(lim.T_winding_max_C, 3)} °C${thermal ? ", steady state" : ", as assumed"}`} />
        <Tile id="op-tm" label="Magnet temperature" value={fmt(r.T_magnet_C, 3)} unit="°C" sub={`limit ${fmt(lim.T_magnet_max_C, 3)} °C`} />
        {r.T_stator_C !== undefined && <Tile id="op-ts" label="Stator iron temperature" value={r.T_stator_C >= 590 ? "over 600" : fmt(r.T_stator_C, 3)} unit="°C" />}
      </div>
      <div className="two-col">
        <div className="card">
          <h3>Losses, {si(L.total, "W")} in total</h3>
          <BarList testId="chart-losses" color={color} rows={LOSS_NAMES.map(([k, n]) => ({
            name: n, value: L[k], text: si(L[k], "W"), sub: L.total > 0 ? pct(L[k] / L.total, L[k] / L.total < 0.1 ? 1 : 0) : undefined,
          }))} />
        </div>
        <div className="card">
          <h3>Magnet working point</h3>
          <BarList testId="chart-demag" color={color} max={Math.max(r.demag.B_magnet_open_circuit_min, r.demag.B_knee, 0.1) * 1.1} rows={[
            { name: "Open circuit, minimum", value: Math.max(0, r.demag.B_magnet_open_circuit_min), text: `${fmt(r.demag.B_magnet_open_circuit_min, 3)} T`, limit: r.demag.B_knee },
            { name: "With opposing current", value: Math.max(0, r.demag.B_magnet_min), text: `${fmt(r.demag.B_magnet_min, 3)} T`, limit: r.demag.B_knee },
          ]} />
          <div className="chart-note">
            Marker: knee of the magnet's B-H curve at {fmt(r.T_magnet_C, 3)} °C ({fmt(r.demag.B_knee, 3)} T). Below it the magnet loses strength for good.
            Stator current field: {fmt(r.demag.B_armature, 3)} T.
          </div>
        </div>
      </div>
    </>
  );
}

export function OperatingPointTab() {
  const ev = useStore((s) => s.evaluation);
  const c = useResults((s) => s.op);
  const set = useResults((s) => s.set);
  const def = useMemo(() => (ev
    ? defaultOperatingPoint(ev.drive.no_load_speed_rpm, ev.parameters.kt_Nm_per_Apeak, ev.design.drive.i_max)
    : { speed: 1000, torque: 0.1 }), [ev]);
  const speed = c.speed ?? def.speed, torque = c.torque ?? def.torque;
  const iq = c.iq ?? Number((0.3 * (ev?.design.drive.i_max ?? 10)).toPrecision(2));
  const opts = useMemo(() => (c.by === "torque"
    ? { speed_rpm: speed, torque_Nm: torque, thermal: c.thermal }
    : { speed_rpm: speed, i_q: iq, thermal: c.thermal }), [c.by, speed, torque, iq, c.thermal]);
  const state = useSim<OperatingPoint, typeof opts>("operating_point", (d, o, sig) => api.operatingPoint(d, o, sig), opts);
  const custom = c.speed !== null || c.torque !== null || c.iq !== null;
  return (
    <div className="results">
      <div className="ctl-row">
        <NumCtl label="Speed" unit="rpm" value={speed} min={0} step={100} onChange={(v) => set("op", { speed: v })} />
        <Ctl label="Set">
          <Segmented value={c.by} onChange={(v) => set("op", { by: v })} options={[{ value: "torque", label: "Torque" }, { value: "current", label: "Current" }]} />
        </Ctl>
        {c.by === "torque"
          ? <NumCtl label="Torque" unit="N·m" value={torque} min={0} step={0.1} title="Shaft torque" onChange={(v) => set("op", { torque: v })} />
          : <NumCtl label="Current iq" unit="A peak" value={iq} min={0} step={1} title="Torque-producing current, peak line amps" onChange={(v) => set("op", { iq: v })} />}
        <Toggle checked={c.thermal} onChange={(v) => set("op", { thermal: v })} label="Thermal steady state" />
        {custom && <button className="btn" onClick={() => set("op", { speed: null, torque: null, iq: null })}>Reset</button>}
      </div>
      <SimFrame state={state}>{(r) => <View r={r} thermal={c.thermal} />}</SimFrame>
    </div>
  );
}
