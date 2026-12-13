import { api } from "../api";
import { useStore } from "../store";
import { useSim } from "../useSim";
import { PHASE_COLOR, SERIES } from "../colors";
import { fmt, pct } from "../units";
import { LineChart } from "../charts/LineChart";
import { BarChart } from "../charts/BarChart";
import { ANGLE_TICKS, NumCtl, PlayBar, SimFrame, Tile } from "./common";
import { usePlayhead } from "./playhead";
import { useResults } from "./resultsStore";
import type { Waveforms } from "../types";

const PH = ["A", "B", "C"] as const;

export function EmfTab() {
  const play = usePlayhead(360, 120, false);
  const cur = play.playing || play.angle > 0 ? play.angle : undefined;
  const theme = useStore((s) => s.theme);
  const ev = useStore((s) => s.evaluation);
  const c = useResults((s) => s.emf);
  const set = useResults((s) => s.set);
  const state = useSim<Waveforms, { speed_rpm: number; T_magnet: number; n: number }>(
    "waveforms-emf", (d, o, sig) => api.waveforms(d, o, sig), { speed_rpm: c.speed, T_magnet: c.Tm, n: 360 });
  const pc = PHASE_COLOR[theme];
  return (
    <div className="results">
      <div className="ctl-row">
        <NumCtl label="Speed" unit="rpm" value={c.speed} min={1} step={100} onChange={(v) => set("emf", { speed: v })} />
        <NumCtl label="Magnet temperature" unit="°C" value={c.Tm} min={-40} max={250} step={10} onChange={(v) => set("emf", { Tm: v })} />
        <span className="hint">Open circuit: the voltage the spinning magnets induce with no current.</span>
      </div>
      <PlayBar play={play} testId="emf-play" />
      <SimFrame state={state}>{(w) => {
        const h = w.emf_harmonics;
        const idx = h.order.map((_, i) => i).filter((i) => h.order[i] > 1 && h.order[i] <= 25 && (h.phase_rel[i] > 1e-4 || h.line_rel[i] > 1e-4));
        return (
          <>
            <div className="stat-grid">
              <Tile id="emf-phase-peak" label="Phase back-EMF, peak" value={fmt(w.emf_phase_peak_V, 3)} unit="V" sub={`at ${fmt(w.speed_rpm)} rpm`} />
              <Tile id="emf-line-peak" label={w.emf_line_labels[0] === "A" ? "Terminal back-EMF, peak" : "Line-to-line, peak"} value={fmt(w.emf_line_peak_V, 3)} unit="V" />
              <Tile id="emf-line-rms" label={w.emf_line_labels[0] === "A" ? "Terminal back-EMF, RMS" : "Line-to-line, RMS"} value={fmt(w.emf_line_rms_V, 3)} unit="V" />
              <Tile id="thd-phase" label="THD, phase" value={pct(h.thd_phase, 1)} />
              <Tile id="thd-line" label="THD, line to line" value={pct(h.thd_line, 1)} sub="triplen harmonics cancel" />
              {ev && <Tile id="emf-kv" label="Kv" value={fmt(ev.parameters.kv_rpm_per_V, 3)} unit="rpm/V" sub="at 20 °C" />}
            </div>
            <LineChart testId="chart-emf-phase" title="Phase back-EMF" subtitle={`One electrical period at ${fmt(w.speed_rpm)} rpm`}
              cursorX={cur} x={w.theta_e_deg} xDomain={[0, 360]} xTicks={ANGLE_TICKS} xLabel="Electrical angle (deg)" xUnit="° electrical" yLabel="Voltage (V)" yUnit="V" zeroLine
              series={PH.map((n, i) => ({ name: `Phase ${n}`, color: pc[n], y: w.emf_phase_V[i] }))} />
            <LineChart testId="chart-emf-line" title={w.emf_line_labels[0] === "A" ? "Back-EMF at the terminals (delta)" : "Line-to-line back-EMF"}
              subtitle="What a scope shows between two motor leads"
              cursorX={cur} x={w.theta_e_deg} xDomain={[0, 360]} xTicks={ANGLE_TICKS} xLabel="Electrical angle (deg)" xUnit="° electrical" yLabel="Voltage (V)" yUnit="V" zeroLine
              series={w.emf_line_labels.map((n, i) => ({ name: n, color: pc[PH[i]], y: w.emf_line_V[i] }))} />
            {idx.length > 0 && (
              <BarChart testId="chart-emf-harmonics" title="Back-EMF harmonics" subtitle="Relative to the fundamental, which is left out"
                categories={idx.map((i) => h.order[i])} xLabel="Harmonic order" yLabel="% of fundamental" yUnit="%"
                series={[
                  { name: "Phase", color: SERIES[theme][0], values: idx.map((i) => 100 * h.phase_rel[i]) },
                  { name: "Line to line", color: SERIES[theme][1], values: idx.map((i) => 100 * h.line_rel[i]) },
                ]} />
            )}
            <LineChart testId="chart-flux-linkage" title="Magnet flux linkage" height={190}
              cursorX={cur} x={w.theta_e_deg} xDomain={[0, 360]} xTicks={ANGLE_TICKS} xLabel="Electrical angle (deg)" xUnit="° electrical" yLabel="Flux linkage (mWb)" yUnit="mWb" zeroLine
              series={PH.map((n, i) => ({ name: `Phase ${n}`, color: pc[n], y: w.flux_linkage_Wb[i].map((v) => v * 1e3) }))} />
          </>
        );
      }}</SimFrame>
    </div>
  );
}
