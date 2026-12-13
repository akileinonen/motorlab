// Left pane: every input of the design, grouped the way a motor is built.
// Lengths are stored in meters and edited in millimeters.
import { useState } from "react";
import { useStore } from "../store";
import { Notice, Section, Segmented } from "../ui";
import { fmt, pct, si } from "../units";
import { AutoNum, Derived, Num, NumInput, Row, Sel } from "./controls";
import { ComboTable } from "./ComboTable";
import "./panels.css";

const MM = 1000;
/** Messages from the core come without capital or full stop. */
const sentence = (t: string) => { const x = t.trim(); return x ? x[0].toUpperCase() + x.slice(1) + (/[.!?]$/.test(x) ? "" : ".") : ""; };
const awgOf = (dmm: number) => Math.round(36 - (39 * Math.log(dmm / 0.127)) / Math.log(92));
const bStatus = (b: number, warn: number, crit: number) => (b > crit ? "critical" : b > warn ? "warning" : "good") as "good" | "warning" | "critical";
const bWord = { good: "", warning: " (high)", critical: " (saturated)" };

function WireRow() {
  const design = useStore((s) => s.design)!;
  const catalog = useStore((s) => s.catalog);
  const patchWinding = useStore((s) => s.patchWinding);
  const dmm = design.winding.wire_diameter * MM;
  const sizes = catalog?.wire_sizes_mm ?? { metric: [], awg: [] };
  const inList = (xs: number[]) => xs.some((x) => Math.abs(x - dmm) < 5e-4);
  const [system, setSystem] = useState<"metric" | "awg">(!inList(sizes.metric) && inList(sizes.awg) ? "awg" : "metric");
  const list = sizes[system];
  const match = list.find((x) => Math.abs(x - dmm) < 5e-4);
  const [custom, setCustom] = useState(match === undefined);
  const isCustom = custom || match === undefined;
  return (
    <>
      <Row label="Wire gauge system" title="Pick wire from the metric (IEC) series or from AWG sizes.">
        <Segmented value={system} options={[{ value: "metric", label: "Metric" }, { value: "awg", label: "AWG" }]}
          onChange={(v) => { setSystem(v); setCustom(false); }} />
      </Row>
      <Row label="Wire diameter" unit="mm" htmlFor="p-wire_diameter" title="Bare copper diameter of one strand, without the enamel.">
        <select id="p-wire_diameter" data-testid="param-wire_diameter" value={isCustom ? "custom" : String(match)}
          onChange={(e) => {
            if (e.target.value === "custom") { setCustom(true); return; }
            setCustom(false);
            patchWinding({ wire_diameter: Number(e.target.value) / MM });
          }}>
          {list.map((x) => (
            <option key={x} value={String(x)}>{system === "awg" ? `AWG ${awgOf(x)} · ${fmt(x, 3)}` : fmt(x, 3)}</option>
          ))}
          <option value="custom">Custom…</option>
        </select>
      </Row>
      {isCustom && (
        <Num name="wire_diameter_custom" label="Custom diameter" unit="mm" scale={MM} min={0.02} max={10} step={0.01}
          title="Bare copper diameter of one strand, typed freely." value={design.winding.wire_diameter}
          onChange={(v) => patchWinding({ wire_diameter: v })} />
      )}
    </>
  );
}

function FillMeter(props: { fill: number }) {
  const f = props.fill;
  const st = f > 0.75 ? "critical" : f > 0.6 ? "warning" : "good";
  const word = st === "critical" ? "✕ will not fit" : st === "warning" ? "! very tight by hand" : "✓ windable by hand";
  return (
    <div className="fill-meter" data-testid="fill-meter"
      title="Insulated wire area divided by the slot area left after the liner. About 60 % is the practical limit for hand winding.">
      <div className="cap"><span>Slot fill <b>{pct(f, 0)}</b></span><span>{word}</span></div>
      <div className="bar" role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(100 * f)} aria-label="Slot fill">
        <div className={`val ${st === "good" ? "" : st}`} style={{ width: `${Math.min(100, 100 * f)}%` }} />
        <div className="limit" style={{ left: "60%" }} />
      </div>
      <div className="cap"><span>0</span><span style={{ marginLeft: "20%" }}>60 % hand limit</span><span>100 %</span></div>
    </div>
  );
}

export function ParamPanel() {
  const design = useStore((s) => s.design);
  const ev = useStore((s) => s.evaluation);
  const evalError = useStore((s) => s.evalError);
  const evalStatus = useStore((s) => s.evalStatus);
  const stale = useStore((s) => s.stale);
  const catalog = useStore((s) => s.catalog);
  const pg = useStore((s) => s.patchGeometry);
  const pw = useStore((s) => s.patchWinding);
  const pd = useStore((s) => s.patchDrive);
  const pt = useStore((s) => s.patchThermal);
  const pm = useStore((s) => s.patchDesign);
  if (!design) return null;
  const g = design.geometry, w = design.winding, dr = design.drive, th = design.thermal;
  const invalid = evalStatus === "error" && !!evalError;
  const dim = invalid || stale ? "derived-box dimmed" : "derived-box";
  const gd = ev?.geometry_derived;
  const validPaths = ev?.winding.valid_parallel_paths ?? [1];
  const pathOptions = [...new Set([...validPaths, w.parallel_paths])].sort((a, b) => a - b);
  const magnets = Object.values(catalog?.magnets ?? {});
  const steels = Object.values(catalog?.steels ?? {});
  const steelOpts = (cur: string) => {
    const names = steels.map((s) => s.name);
    return (names.includes(cur) ? names : [cur, ...names]).map((n) => {
      const s = catalog?.steels[n];
      return { value: n, label: s ? `${n}${s.thickness > 0 ? ` · ${fmt(s.thickness * MM, 2)} mm` : " · solid"}` : n };
    });
  };

  return (
    <div className="param-panel">
      <div className="pane-scroll">
        <div className="param-status" data-testid="param-status">
          <div className="param-identity" data-testid="param-identity" style={{ opacity: invalid ? 0.5 : 1 }}>
            {ev
              ? `${ev.winding.slots} slots / ${ev.winding.poles} poles · ${ev.design.geometry.rotor_type} rotor · ${ev.winding.concentrated ? "tooth-wound" : `distributed, span ${ev.winding.coil_span_slots}`} · kw ${ev.winding.winding_factor_fundamental.toFixed(3)}`
              : `${g.slots} slots / ${g.poles} poles · ${g.rotor_type} rotor`}
          </div>
          {invalid && (
            <div data-testid="param-error">
              <Notice level="error"><b>Invalid design.</b> {sentence(evalError ?? "")}{ev ? " Results still show the last valid design." : ""}</Notice>
            </div>
          )}
          {!invalid && ev?.warnings.map((x, i) => (
            <Notice key={i} level={x.level === "error" ? "error" : x.level === "info" ? "info" : "warning"}>{x.message}</Notice>
          ))}
        </div>

        <Section title="Topology">
          <Num name="slots" label="Slots" value={g.slots} integer min={3} max={144} step={3}
            title="Number of stator slots (and teeth). Must be a multiple of 3 for a three-phase winding."
            onChange={(v) => pg({ slots: v })} />
          <Num name="poles" label="Poles" value={g.poles} integer min={2} max={200} step={2}
            title="Number of rotor magnet poles. Always even: north and south alternate."
            onChange={(v) => pg({ poles: v })} />
          <Sel name="rotor_type" label="Rotor" value={g.rotor_type}
            title="Inner rotor (inrunner): magnets spin inside the stator. Outer rotor (outrunner): the magnet bell spins around it."
            options={[{ value: "inner", label: "Inner (inrunner)" }, { value: "outer", label: "Outer (outrunner)" }]}
            onChange={(v) => pg({ rotor_type: v })} />
          <Sel name="layers" label="Layers" value={w.layers}
            title="2: every tooth carries a coil (two coil sides per slot). 1: every other tooth is wound (one coil side per slot)."
            options={[{ value: 2, label: "2 · all teeth wound" }, { value: 1, label: "1 · alternate teeth" }]}
            onChange={(v) => pw({ layers: v as 1 | 2 })} />
          <AutoNum name="coil_span" label="Coil span" unit="slots" value={w.coil_span} integer min={1} step={1}
            fallback={ev?.winding.coil_span_slots ?? 1}
            title="Slots between the two sides of a coil. Auto picks the span nearest to one pole pitch (1 = coil around a single tooth)."
            onChange={(v) => pw({ coil_span: v })} />
          <details className="subdetails" data-testid="combo-details">
            <summary title="Table of slot/pole combinations that can be wound as a balanced three-phase winding.">Slot/pole combinations</summary>
            <ComboTable />
          </details>
        </Section>

        <Section title="Stator">
          <Num name="stator_gap_radius" label="Gap diameter" unit="mm" scale={2 * MM} min={2} step={0.5} value={g.stator_gap_radius}
            title={g.rotor_type === "inner" ? "Stator bore diameter: the stator surface that faces the air gap." : "Stator outside diameter: the tooth-tip surface that faces the air gap."}
            onChange={(v) => pg({ stator_gap_radius: v })} />
          <Num name="stack_length" label="Stack length" unit="mm" scale={MM} min={0.5} step={1} value={g.stack_length}
            title="Axial length of the lamination stack (the active length of the motor)."
            onChange={(v) => pg({ stack_length: v })} />
          <Num name="tooth_width" label="Tooth width" unit="mm" scale={MM} min={0.1} step={0.1} value={g.tooth_width}
            title="Width of the parallel-sided tooth body. Wider teeth carry more flux but leave less room for copper."
            onChange={(v) => pg({ tooth_width: v })} />
          <Num name="slot_depth" label="Slot depth" unit="mm" scale={MM} min={0.1} step={0.5} value={g.slot_depth}
            title="Radial length of the tooth body below the tooth tip, i.e. the depth available for wire."
            onChange={(v) => pg({ slot_depth: v })} />
          <Num name="stator_yoke" label="Stator yoke" unit="mm" scale={MM} min={0.1} step={0.5} value={g.stator_yoke}
            title="Radial thickness of the stator back iron that closes the flux path behind the slots."
            onChange={(v) => pg({ stator_yoke: v })} />
          <Num name="slot_opening" label="Slot opening" unit="mm" scale={MM} min={0.05} step={0.1} value={g.slot_opening}
            title="Gap between neighboring tooth tips. The wire must pass through it; smaller openings reduce cogging."
            onChange={(v) => pg({ slot_opening: v })} />
          <Num name="tooth_tip_height" label="Tooth tip height" unit="mm" scale={MM} min={0} step={0.1} value={g.tooth_tip_height}
            title="Radial height of the tooth tip (shoe) between the air gap and the slot."
            onChange={(v) => pg({ tooth_tip_height: v })} />
          <Num name="skew_deg" label="Skew" unit="°" min={0} max={60} step={0.5} value={g.skew_deg}
            title="Skew of stator or magnets over the stack, in mechanical degrees. One slot pitch of skew removes most cogging."
            onChange={(v) => pg({ skew_deg: v })} />
          {ev && gd && (
            <div className={dim} data-testid="derived-stator">
              <Derived label="Outer diameter" value={`${fmt(gd.outer_diameter_mm, 4)} mm`} title="Largest diameter of the active parts." />
              <Derived label="Slot area" value={`${fmt(gd.slot_area_mm2, 3)} mm²`} title="Gross area of one slot below the tooth tip." />
              <Derived label="Slot width top / bottom" value={`${fmt(gd.slot_width_top_mm, 3)} / ${fmt(gd.slot_width_bottom_mm, 3)} mm`} title="Slot width next to the tooth tip and at the yoke." />
              <Derived label="Slot pitch at gap" value={`${fmt(gd.slot_pitch_mm, 3)} mm`} title="Arc length of one slot pitch at the air-gap surface." />
              {(["B_tooth", "B_stator_yoke", "B_rotor_yoke"] as const).map((k) => {
                const b = ev.iron[k];
                const [warn, crit] = k === "B_stator_yoke" ? [1.5, 1.6] : [1.6, 1.8];
                const st = bStatus(b, warn, crit);
                const name = k === "B_tooth" ? "B tooth" : k === "B_stator_yoke" ? "B stator yoke" : "B rotor yoke";
                return <Derived key={k} label={name} status={st} value={`${b.toFixed(2)} T${bWord[st]}`}
                  title={`Peak open-circuit flux density. Above about ${crit} T the iron saturates and the linear estimate is optimistic.`} />;
              })}
            </div>
          )}
        </Section>

        <Section title="Rotor & magnets">
          <Num name="airgap" label="Air gap" unit="mm" scale={MM} min={0.05} step={0.05} value={g.airgap}
            title="Mechanical clearance between magnet surface and stator. Smaller gives more flux but needs tighter tolerances."
            onChange={(v) => pg({ airgap: v })} />
          <Num name="magnet_thickness" label="Magnet thickness" unit="mm" scale={MM} min={0.1} step={0.5} value={g.magnet_thickness}
            title="Radial thickness of the magnets."
            onChange={(v) => pg({ magnet_thickness: v })} />
          <Num name="magnet_arc_ratio" label="Magnet arc ratio" min={0.06} max={1} step={0.01} value={g.magnet_arc_ratio}
            title="Fraction of a pole pitch covered by magnet (1 = magnets touch). Between 0.05 and 1."
            onChange={(v) => pg({ magnet_arc_ratio: v })} />
          <Sel name="magnetization" label="Magnetization" value={g.magnetization}
            title="Radial: field lines point along the radius everywhere. Parallel: straight through the block, as in ordinary bar or arc magnets."
            options={[{ value: "radial", label: "Radial" }, { value: "parallel", label: "Parallel" }]}
            onChange={(v) => pg({ magnetization: v })} />
          <Num name="rotor_yoke" label="Rotor yoke" unit="mm" scale={MM} min={0.1} step={0.5} value={g.rotor_yoke}
            title="Radial thickness of the rotor back iron behind the magnets."
            onChange={(v) => pg({ rotor_yoke: v })} />
          <Sel name="magnet" label="Magnet grade" value={design.magnet}
            title="Magnet material. Br is the remanence at 20 °C; T max is the highest recommended working temperature."
            options={(magnets.some((m) => m.name === design.magnet) ? magnets.map((m) => m.name) : [design.magnet, ...magnets.map((m) => m.name)]).map((n) => {
              const m = catalog?.magnets[n];
              return { value: n, label: m ? `${n} · ${m.Br_20.toFixed(2)} T · ${m.T_max} °C` : n };
            })}
            onChange={(v) => pm({ magnet: v })} />
          <Sel name="rotor_steel" label="Rotor steel" value={design.rotor_steel}
            title="Material of the rotor back iron. Solid mild steel is usual because the rotor sees almost constant flux."
            options={steelOpts(design.rotor_steel)} onChange={(v) => pm({ rotor_steel: v })} />
          <Sel name="steel" label="Stator steel" value={design.steel}
            title="Lamination grade of the stator. Thinner, lower-loss grades reduce iron loss at high speed."
            options={steelOpts(design.steel)} onChange={(v) => pm({ steel: v })} />
          {ev && (
            <div className={dim}>
              <Derived label="Magnet width" value={`${fmt(ev.geometry_derived.magnet_width_mm, 3)} mm`} title="Arc width of one magnet at mid thickness." />
              <Derived label="Gap flux density (fund.)" value={`${ev.iron.B_gap_fund.toFixed(2)} T`} title="Peak of the fundamental air-gap flux density." />
              <Derived label="Magnet mass" value={`${fmt(ev.masses_kg.magnets * 1000, 3)} g`} title="Total mass of all magnets." />
            </div>
          )}
        </Section>

        <Section title="Winding">
          <Num name="turns_per_coil" label="Turns per coil" value={w.turns_per_coil} integer min={1} max={2000} step={1}
            title="Number of turns in every coil. More turns lower the Kv and raise the torque per amp."
            onChange={(v) => pw({ turns_per_coil: v })} />
          <WireRow />
          <Num name="strands" label="Strands in hand" value={w.strands} integer min={1} max={100} step={1}
            title="Number of wires wound together as one conductor. Several thin strands are easier to wind than one thick wire."
            onChange={(v) => pw({ strands: v })} />
          <Sel name="parallel_paths" label="Parallel paths" value={w.parallel_paths}
            title="Number of identical coil groups per phase connected in parallel. Only values that give no circulating current are offered."
            options={pathOptions.map((a) => ({ value: a, label: validPaths.includes(a) ? String(a) : `${a} (not valid)` }))}
            onChange={(v) => pw({ parallel_paths: v })} />
          <Sel name="connection" label="Connection" value={w.connection}
            title="Star (Y): three phase ends joined at a neutral point. Delta (Δ): phases joined end to start in a ring; Kv is 1.73 times higher."
            options={[{ value: "star", label: "Star (Y)" }, { value: "delta", label: "Delta (Δ)" }]}
            onChange={(v) => pw({ connection: v })} />
          <Num name="slot_liner" label="Slot liner" unit="mm" scale={MM} min={0} step={0.05} value={w.slot_liner}
            title="Thickness of the slot insulation paper or coating between wire and iron."
            onChange={(v) => pw({ slot_liner: v })} />
          <Num name="end_extension" label="End extension" unit="mm" scale={MM} min={0} step={0.5} value={w.end_extension}
            title="Straight length the coil overhangs beyond the stack at each end before it turns."
            onChange={(v) => pw({ end_extension: v })} />
          <Sel name="insulation_grade" label="Enamel grade" value={w.insulation_grade}
            title="Enamel build of the magnet wire: grade 1 is thin, grade 2 is the common heavy build, grade 3 is extra thick."
            options={[{ value: 1, label: "Grade 1 (thin)" }, { value: 2, label: "Grade 2 (standard)" }, { value: 3, label: "Grade 3 (thick)" }]}
            onChange={(v) => pw({ insulation_grade: v })} />
          {ev && (
            <div className={dim} data-testid="derived-winding">
              <FillMeter fill={ev.fill.insulated_fill} />
              <Derived label="Copper fill (bare / gross slot)" value={pct(ev.fill.copper_fill, 0)} title="Bare copper area divided by the gross slot area." />
              <Derived label="Conductors per slot" value={`${ev.fill.conductors_per_slot}${w.strands > 1 ? ` × ${w.strands} strands` : ""}`} title="Turns passing through one slot (both layers)." />
              <Derived label="Kv" value={`${fmt(ev.parameters.kv_rpm_per_V, 3)} rpm/V`} title="Speed constant: no-load rpm per volt of peak line-to-line back-EMF." />
              <Derived label="Kt" value={`${fmt(ev.parameters.kt_Nm_per_Apeak, 3)} N·m/A`} title="Torque per amp of peak line current with sinusoidal drive." />
              <Derived label="Phase resistance (20 °C)" value={si(ev.parameters.R_phase_ohm, "Ω")} title="Resistance of one phase of the equivalent star machine at 20 °C." />
              <Derived label="Phase inductance" value={si(ev.parameters.L_sync_H, "H")} title="Synchronous inductance per phase of the equivalent star machine." />
              <Derived label="Copper mass" value={`${fmt(ev.masses_kg.copper * 1000, 3)} g`} title="Mass of all copper in the winding." />
            </div>
          )}
        </Section>

        <Section title="Drive">
          <Num name="v_dc" label="Supply voltage" unit="V" min={0.5} step={1} value={dr.v_dc}
            title="DC bus (battery or power supply) voltage of the controller." onChange={(v) => pd({ v_dc: v })} />
          <Num name="i_max" label="Current limit" unit="A" min={0.01} step={1} value={dr.i_max}
            title="Peak line current the controller may deliver." onChange={(v) => pd({ i_max: v })} />
          <Sel name="control" label="Control" value={dr.control}
            title="Sine (FOC): smooth sinusoidal currents. Six-step: classic trapezoidal BLDC drive with 120° current blocks."
            options={[{ value: "sine", label: "Sine (FOC)" }, { value: "six_step", label: "Six-step (BLDC)" }]}
            onChange={(v) => pd({ control: v })} />
          <Num name="modulation" label="Modulation" min={0.1} max={1} step={0.01} value={dr.modulation}
            title="Usable fraction of the ideal inverter voltage (dead time and margin), typically 0.9 to 0.97."
            onChange={(v) => pd({ modulation: v })} />
          <Row label="Field weakening" title="Let the controller use negative d-axis current to run above the base speed.">
            <input type="checkbox" data-testid="param-field_weakening" checked={dr.field_weakening} aria-label="Field weakening"
              style={{ width: "auto" }} onChange={(e) => pd({ field_weakening: e.target.checked })} />
          </Row>
          {ev && (
            <div className={dim}>
              <Derived label="No-load speed" value={`${fmt(ev.drive.no_load_speed_rpm, 4)} rpm`} title="Speed at which the back-EMF reaches the voltage limit, without field weakening." />
              <Derived label="Phase voltage limit (peak)" value={`${fmt(ev.drive.v_max_phase_peak_V, 3)} V`} title="Largest fundamental phase voltage the drive can apply." />
            </div>
          )}
        </Section>

        <Section title="Thermal" defaultOpen={false}>
          <Num name="ambient" label="Ambient" unit="°C" min={-60} max={150} step={1} value={th.ambient}
            title="Temperature of the surrounding air." onChange={(v) => pt({ ambient: v })} />
          <Num name="h_conv" label="Surface cooling" unit="W/m²K" min={0.1} step={1} value={th.h_conv}
            title="Heat transfer coefficient from the motor surface to air: about 10 to 20 in still air, 50 to 150 with forced air."
            onChange={(v) => pt({ h_conv: v })} />
          <Num name="T_winding_max" label="Max winding temp." unit="°C" min={40} max={250} step={5} value={th.T_winding_max}
            title="Highest mean winding temperature you allow (depends on the enamel class, e.g. 120 to 180 °C)."
            onChange={(v) => pt({ T_winding_max: v })} />
          <AutoNum name="cooling_area" label="Cooling area" unit="cm²" scale={1e4} min={0.01} step={1} value={th.cooling_area} fallback={0.005}
            title="Surface area that sheds heat to the air. Auto estimates it from the motor size."
            onChange={(v) => pt({ cooling_area: v })} />
          <AutoNum name="h_end_winding" label="End-turn cooling" unit="W/m²K" min={0.1} step={1} value={th.h_end_winding} fallback={th.h_conv}
            title="Heat transfer coefficient from the end windings to air. Auto uses the surface cooling value."
            onChange={(v) => pt({ h_end_winding: v })} />
          <AutoNum name="bearing_friction" label="Bearing friction" unit="mN·m" scale={1e3} min={0} step={0.1} value={th.bearing_friction} fallback={0.001}
            title="Constant friction torque of the bearings. Auto estimates it from the rotor mass."
            onChange={(v) => pt({ bearing_friction: v })} />
          <Num name="k_winding" label="Coil conductivity" unit="W/mK" min={0.01} step={0.05} value={th.k_winding}
            title="Equivalent thermal conductivity across the wire bundle: about 0.2 loose, 0.4 or more when varnished or potted."
            onChange={(v) => pt({ k_winding: v })} />
          <Num name="k_liner" label="Liner conductivity" unit="W/mK" min={0.01} step={0.01} value={th.k_liner}
            title="Thermal conductivity of the slot liner material." onChange={(v) => pt({ k_liner: v })} />
          <Num name="h_contact" label="Liner contact" unit="W/m²K" min={1} step={50} value={th.h_contact}
            title="Contact heat transfer coefficient between slot liner and iron." onChange={(v) => pt({ h_contact: v })} />
          <Num name="magnet_coupling" label="Magnet heating" min={0} max={1} step={0.05} value={th.magnet_coupling}
            title="Magnet temperature rise as a fraction of the stator iron rise (0 = magnets stay at ambient)."
            onChange={(v) => pt({ magnet_coupling: v })} />
          <Num name="iron_loss_factor" label="Iron loss factor" min={1} max={5} step={0.1} value={th.iron_loss_factor}
            title="Multiplier on datasheet iron loss to cover punching and assembly damage, typically 1.5 to 2."
            onChange={(v) => pt({ iron_loss_factor: v })} />
          <Num name="windage_cf" label="Windage coeff." min={0} step={0.001} value={th.windage_cf}
            title="Skin friction coefficient of the spinning rotor surface, used for air drag loss."
            onChange={(v) => pt({ windage_cf: v })} />
        </Section>
      </div>
    </div>
  );
}
