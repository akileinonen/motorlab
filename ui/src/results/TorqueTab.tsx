import { api } from "../api";
import { useStore } from "../store";
import { useSim } from "../useSim";
import { PHASE_COLOR, SERIES } from "../colors";
import { fmt, si } from "../units";
import { Segmented } from "../ui";
import { LineChart } from "../charts/LineChart";
import { ANGLE_TICKS, Ctl, NumCtl, PlayBar, SimFrame, Tile } from "./common";
import { usePlayhead } from "./playhead";
import { useResults } from "./resultsStore";
import type { Waveforms } from "../types";

const PH = ["A", "B", "C"] as const;

export function TorqueTab() {
  const play = usePlayhead(360, 120, false);
  const cur = play.playing || play.angle > 0 ? play.angle : undefined;
  const theme = useStore((s) => s.theme);
  const ev = useStore((s) => s.evaluation);
  const c = useResults((s) => s.torque);
  const set = useResults((s) => s.set);
  const drive = ev?.design.drive;
  const iPeak = c.iPeak ?? drive?.i_max ?? 10;
  const mode = c.mode ?? drive?.control ?? "sine";
  const state = useSim<Waveforms, { i_peak: number; mode: "sine" | "six_step"; gamma_deg: number; T_magnet: number; n: number }>(
    "waveforms-torque", (d, o, sig) => api.waveforms(d, o, sig), { i_peak: iPeak, mode, gamma_deg: c.gamma, T_magnet: c.Tm, n: 360 });
  const pc = PHASE_COLOR[theme];
  return (
    <div className="results">
      <div className="ctl-row">
        <NumCtl label="Current" unit="A peak" value={iPeak} min={0} step={1} title="Peak line current" onChange={(v) => set("torque", { iPeak: v })} />
        <Ctl label="Drive">
          <Segmented value={mode} onChange={(v) => set("torque", { mode: v })}
            options={[{ value: "sine", label: "Sine (FOC)" }, { value: "six_step", label: "Six-step" }]} />
        </Ctl>
        <NumCtl label="Advance" unit="°" value={c.gamma} min={-90} max={90} step={5}
          title="Current advance angle gamma in electrical degrees; positive weakens the field" onChange={(v) => set("torque", { gamma: v })} />
        <NumCtl label="Magnet temperature" unit="°C" value={c.Tm} min={-40} max={250} step={10} onChange={(v) => set("torque", { Tm: v })} />
      </div>
      <PlayBar play={play} testId="torque-play" />
      <SimFrame state={state}>{(w) => {
        const em = w.torque_Nm.map((t, i) => t - w.torque_cogging_Nm[i]);
        const emMean = em.reduce((a, b) => a + b, 0) / Math.max(1, em.length);
        return (
          <>
            <div className="stat-grid">
              <Tile id="mean-torque" label="Mean torque" value={fmt(w.torque_mean_Nm, 4)} unit="N·m" sub={`at ${fmt(w.i_peak_A)} A peak, ${w.mode === "sine" ? "sine" : "six-step"} drive`} />
              <Tile id="ripple-pp" label="Ripple, peak to peak" value={si(w.torque_ripple_pp_Nm, "N·m")} sub={w.torque_ripple_pct === null ? undefined : `${fmt(w.torque_ripple_pct, 3)} % of the mean`} />
              <Tile id="cogging-peak" label="Cogging peak (estimate)" value={si(w.cogging.peak_Nm, "N·m")} sub={`period ${fmt(w.cogging.period_deg, 3)}° mechanical`} />
              {ev && <Tile id="torque-kt" label="Kt" value={fmt(ev.parameters.kt_Nm_per_Apeak, 3)} unit="N·m/A" sub="per amp peak, sine drive, 20 °C" />}
            </div>
            <LineChart testId="chart-torque" title="Torque over one electrical period" subtitle="Electromagnetic torque plus cogging; the scale is zoomed on the ripple"
              cursorX={cur} x={w.theta_e_deg} xDomain={[0, 360]} xTicks={ANGLE_TICKS} xLabel="Electrical angle (deg)" xUnit="° electrical" yLabel="Torque (N·m)" yUnit="N·m"
              series={[{ name: "Torque", color: SERIES[theme][0], y: w.torque_Nm }]} refLines={[{ y: w.torque_mean_Nm, label: "Mean" }]} />
            <LineChart testId="chart-torque-ripple" title="Where the ripple comes from" height={200}
              subtitle="Current and back-EMF harmonics versus cogging, each about its own mean"
              cursorX={cur} x={w.theta_e_deg} xDomain={[0, 360]} xTicks={ANGLE_TICKS} xLabel="Electrical angle (deg)" xUnit="° electrical" yLabel="Torque (mN·m)" yUnit="mN·m" zeroLine
              series={[
                { name: "Electromagnetic ripple", color: SERIES[theme][0], y: em.map((v) => (v - emMean) * 1e3) },
                { name: "Cogging (estimate)", color: SERIES[theme][1], y: w.torque_cogging_Nm.map((v) => v * 1e3) },
              ]} />
            <LineChart testId="chart-currents" title="Phase currents" height={200}
              cursorX={cur} x={w.theta_e_deg} xDomain={[0, 360]} xTicks={ANGLE_TICKS} xLabel="Electrical angle (deg)" xUnit="° electrical" yLabel="Current (A)" yUnit="A" zeroLine
              series={PH.map((n, i) => ({ name: `Phase ${n}`, color: pc[n], y: w.phase_current_A[i] }))}
              note={w.mode === "six_step" ? "Ideal 120° blocks; real commutation has finite rise time." : undefined} />
            <LineChart testId="chart-cogging" title="Cogging torque over one cogging period" height={200}
              subtitle={`Repeats every ${fmt(w.cogging.period_deg, 3)}° of rotor rotation, no current`}
              x={w.cogging.rotor_angle_deg} xLabel="Rotor angle (deg mechanical)" xUnit="° mechanical" yLabel="Torque (mN·m)" yUnit="mN·m" zeroLine
              series={[{ name: "Cogging", color: SERIES[theme][1], y: w.cogging.torque_Nm.map((v) => v * 1e3) }]}
              note={w.cogging.note} />
          </>
        );
      }}</SimFrame>
    </div>
  );
}
