import { useStore } from "../store";
import { Notice } from "../ui";
import { fmt, pct, si } from "../units";
import { BarList } from "../charts/common";
import { SERIES } from "../colors";
import { Status, Tile } from "./common";

const MASS_NAMES: Record<string, string> = { copper: "Copper", teeth: "Stator teeth", stator_yoke: "Stator yoke", rotor_yoke: "Rotor yoke", magnets: "Magnets" };
const L_PARTS: [string, string][] = [["L_gap_total_sync", "Air gap (incl. harmonics)"], ["L_slot_sync", "Slot leakage"], ["L_end", "End winding"]];

export function SummaryTab() {
  const ev = useStore((s) => s.evaluation);
  const stale = useStore((s) => s.stale);
  const evalError = useStore((s) => s.evalError);
  const theme = useStore((s) => s.theme);
  if (!ev) return <div className="results">{evalError ? <Notice level="error">{evalError}</Notice> : <span className="muted"><span className="spinner" /> Computing…</span>}</div>;
  const g = ev.design.geometry, w = ev.winding, p = ev.parameters, ws = ev.design.winding;
  const color = SERIES[theme][0];
  const masses = Object.entries(ev.masses_kg).filter(([k]) => k !== "active_total");
  const mTot = ev.masses_kg.active_total ?? masses.reduce((a, [, v]) => a + v, 0);
  const ind = p.inductance_breakdown_phase_H;
  const haveParts = L_PARTS.every(([k]) => typeof ind[k] === "number");
  const lParts = haveParts ? L_PARTS.map(([k, n]) => ({ k, n, v: ind[k] })) : [];
  const lSum = lParts.reduce((a, x) => a + x.v, 0);
  const iron: [string, number, number][] = [
    ["Tooth", ev.iron.B_tooth, 1.8], ["Stator yoke", ev.iron.B_stator_yoke, 1.6], ["Rotor yoke", ev.iron.B_rotor_yoke, 1.8],
  ];
  const fill = ev.fill.insulated_fill;
  return (
    <div className="results" style={stale ? { opacity: 0.6 } : undefined}>
      {evalError && <Notice level="error">The current inputs are not a valid design, so these numbers are from the last valid one. {evalError}</Notice>}
      <div className="identity" data-testid="summary-identity">
        <b>{g.slots} slots, {g.poles} poles</b>, {g.rotor_type === "outer" ? "outer rotor (outrunner)" : "inner rotor"},{" "}
        {w.concentrated ? "tooth-wound" : `distributed winding, coil span ${w.coil_span_slots} slots`}, {w.layers === 2 ? "double layer" : "single layer"},{" "}
        {ws.turns_per_coil} turns of {ws.strands > 1 ? `${ws.strands} × ` : ""}{fmt(ws.wire_diameter * 1e3)} mm wire, {ws.connection},{" "}
        {ev.design.magnet} magnets, {ev.design.steel} laminations.
      </div>
      <div className="stat-grid">
        <Tile id="kv" label="Kv" value={fmt(p.kv_rpm_per_V, 3)} unit="rpm/V" title="Speed per volt of peak line-to-line back-EMF" />
        <Tile id="kt" label="Kt" value={fmt(p.kt_Nm_per_Apeak, 3)} unit="N·m/A" sub="per amp peak, sine drive" />
        <Tile id="r-phase" label="Phase resistance" value={si(p.R_phase_ohm, "Ω")} sub={`${si(p.R_line_line_ohm, "Ω")} line to line, 20 °C`} />
        <Tile id="l-sync" label="Synchronous inductance" value={si(p.L_sync_H, "H")} sub={`${si(p.L_line_line_H, "H")} line to line`} />
        <Tile id="tau-e" label="Electrical time constant" value={fmt(p.electrical_time_constant_ms, 3)} unit="ms" />
        <Tile id="km" label="Motor constant Km" value={fmt(p.motor_constant_Nm_per_sqrtW, 3)} unit="N·m/√W" />
        <Tile id="kw" label="Winding factor" value={fmt(w.winding_factor_fundamental, 4)} sub={`q = ${fmt(w.slots_per_pole_per_phase, 3)} slots per pole per phase`} />
        <Tile id="no-load-speed" label="No-load speed" value={fmt(ev.drive.no_load_speed_rpm, 3)} unit="rpm" sub={`at ${fmt(ev.design.drive.v_dc)} V bus, no field weakening`} />
        <Tile id="cogging" label="Cogging torque (estimate)" value={si(ev.cogging_peak_Nm, "N·m")} sub={`peak, ${w.cogging_periods_per_rev} periods per turn`}
          title="Analytical estimate: the period is exact, the amplitude is good to about a factor of two" />
        <Tile id="fill" label="Slot fill" value={pct(fill, 0)} sub={`${ev.fill.conductors_per_slot} conductors per slot, copper ${pct(ev.fill.copper_fill, 0)}`}
          title="Insulated wire area over the slot area left after the liner. About 60 % is the practical limit by hand." />
        <Tile id="od" label="Outer diameter" value={fmt(ev.geometry_derived.outer_diameter_mm, 3)} unit="mm" sub={`stack ${fmt(g.stack_length * 1e3)} mm`} />
        <Tile id="mass" label="Active mass" value={si(mTot * 1e3, "g")} sub="iron, copper and magnets" />
        <Tile id="inertia" label="Rotor inertia" value={fmt(ev.rotor_inertia_kgm2 * 1e6, 3)} unit="kg·mm²" />
      </div>
      {ev.warnings.length > 0 && (
        <div style={{ display: "grid", gap: 6 }} data-testid="summary-warnings">
          {ev.warnings.map((x, i) => <Notice key={i} level={x.level === "error" ? "error" : x.level === "info" ? "info" : "warning"}>{x.message}</Notice>)}
        </div>
      )}
      <div className="two-col">
        <div className="card">
          <h3>Flux density in the iron, open circuit</h3>
          <BarList testId="chart-iron" max={2.2} color={color} rows={iron.map(([name, v, lim]) => ({
            name, value: v, limit: lim, text: `${fmt(v, 3)} T`,
            status: v > lim ? <Status level="warning">high</Status> : <Status level="good">ok</Status>,
          }))} />
          <div className="chart-note">Marker: where the steel starts to saturate (1.8 T teeth and rotor yoke, 1.6 T stator yoke). Air gap: {fmt(ev.iron.B_gap_fund, 3)} T fundamental, saturation factor {fmt(ev.iron.saturation_factor, 3)}.</div>
        </div>
        <div className="card">
          <h3>Slot fill</h3>
          <BarList testId="chart-fill" max={1} color={color} rows={[
            { name: "Insulated wire", value: fill, limit: 0.6, text: pct(fill, 0), status: fill > 0.75 ? <Status level="critical">will not fit</Status> : fill > 0.6 ? <Status level="warning">tight</Status> : <Status level="good">ok</Status> },
            { name: "Bare copper", value: ev.fill.copper_fill, text: pct(ev.fill.copper_fill, 0) },
          ]} />
          <div className="chart-note">Marker: about 60 %, the practical limit when winding by hand. Slot area {fmt(ev.fill.slot_area_mm2, 3)} mm², liner {fmt(ev.fill.slot_liner_area_mm2, 3)} mm².</div>
        </div>
        <div className="card">
          <h3>Mass breakdown, {si(mTot * 1e3, "g")} in total</h3>
          <BarList testId="chart-mass" color={color} rows={masses.sort((a, b) => b[1] - a[1]).map(([k, v]) => ({
            name: MASS_NAMES[k] ?? k, value: v, text: si(v * 1e3, "g"), sub: pct(v / mTot, 0),
          }))} />
        </div>
        <div className="card">
          <h3>Inductance breakdown{haveParts ? <>, {si(lSum, "H")} per phase winding</> : null}</h3>
          {haveParts
            ? <BarList testId="chart-inductance" color={color} rows={lParts.map((x) => ({ name: x.n, value: x.v, text: si(x.v, "H"), sub: pct(x.v / lSum, 0) }))} />
            : <table className="data"><tbody>{Object.entries(ind).map(([k, v]) => <tr key={k}><td>{k}</td><td>{si(v, "H")}</td></tr>)}</tbody></table>}
          {haveParts && <div className="chart-note">
            {ws.connection === "delta" ? "As wound; the headline value is the equivalent star machine, one third of this." : "Sums to the synchronous inductance."}
            {typeof ind.L_gap_fundamental === "number" && <> Working-harmonic part of the air-gap inductance: {si(ind.L_gap_fundamental, "H")}.</>}
          </div>}
        </div>
      </div>
    </div>
  );
}
