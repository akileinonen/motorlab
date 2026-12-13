import type { ReactNode } from "react";
import "./results.css";
import { Notice, NumberInput, Stat } from "../ui";
import type { SimState } from "../useSim";
import { useStore } from "../store";
import type { usePlayhead } from "./playhead";

/** Stat tile with a stable test id (the wrapper does not take part in layout). */
export function Tile(p: { id: string; label: string; value: ReactNode; unit?: string; sub?: ReactNode; title?: string }) {
  return (
    <div data-testid={`stat-${p.id}`} style={{ display: "contents" }}>
      <Stat label={p.label} title={p.title} sub={p.sub} value={<>{p.value}{p.unit && <small>{p.unit}</small>}</>} />
    </div>
  );
}

/** Keeps the previous render on screen, dimmed, while new data loads. */
export function SimFrame<T>(p: { state: SimState<T>; children: (data: T) => ReactNode }) {
  const { data, loading, error } = p.state;
  const offline = useStore((st) => st.serverError !== null);
  const never = useStore((st) => (st.evaluation === null && st.evalError ? st.evalError : null));
  return (
    <>
      {error && <Notice level="error">{error}</Notice>}
      {data
        ? <div className={`sim-frame ${loading ? "loading" : ""}`} aria-busy={loading}>
          {loading && <span className="sim-busy"><span className="spinner" /> computing…</span>}
          {p.children(data)}
        </div>
        : !error && (never
          ? <Notice level="error">Nothing to show yet: the inputs on the left are not a valid motor ({never}). Fix them or load a preset.</Notice>
          : offline
          ? <div className="muted">Waiting for the server. This result appears as soon as it is reachable again.</div>
          : <div className="muted"><span className="spinner" /> Computing…</div>)}
    </>
  );
}

/** A labeled group of buttons (not a <label>: that would forward clicks to the first button). */
export function Ctl(p: { label: string; unit?: string; title?: string; children: ReactNode }) {
  return (
    <span className="ctl" role="group" aria-label={p.label} title={p.title}>
      <span>{p.label}</span>
      {p.children}
      {p.unit && <span className="u">{p.unit}</span>}
    </span>
  );
}

export function NumCtl(p: { label: string; unit?: string; value: number | null; onChange: (v: number) => void; min?: number; max?: number; step?: number; title?: string; placeholder?: string }) {
  return (
    <label className="ctl" title={p.title}>
      <span>{p.label}</span>
      <NumberInput value={p.value} onChange={p.onChange} min={p.min} max={p.max} step={p.step} placeholder={p.placeholder} aria-label={p.label} />
      {p.unit && <span className="u">{p.unit}</span>}
    </label>
  );
}

export type StatusLevel = "good" | "warning" | "serious" | "critical";
const ICON: Record<StatusLevel, string> = { good: "✓", warning: "!", serious: "!", critical: "✕" };
/** A state is never color alone: icon plus words. */
export function Status(p: { level: StatusLevel; children: ReactNode }) {
  return <span className={`status ${p.level}`}><span className="ico" aria-hidden>{ICON[p.level]}</span>{p.children}</span>;
}

export const ANGLE_TICKS = [0, 60, 120, 180, 240, 300, 360];

/** Play / pause and scrub for a cursor that sweeps one electrical period across the waveform charts. */
export function PlayBar(p: { play: ReturnType<typeof usePlayhead>; testId?: string }) {
  const { play } = p;
  return (
    <div className="ctl-row transport" role="group" aria-label="Waveform cursor">
      <button type="button" className={`btn ${play.playing ? "" : "primary"}`} data-testid={p.testId} aria-pressed={play.playing}
        onClick={() => play.setPlaying(!play.playing)} title="Sweep a cursor through one electrical period on the charts below">
        {play.playing ? "❚❚ Pause" : "▶ Play"}
      </button>
      <label className="ctl scrub">
        <span>Electrical angle</span>
        <input type="range" min={0} max={360} step="any" value={play.angle} aria-label="Electrical angle of the cursor"
          onChange={(e) => { play.setPlaying(false); play.scrub(Number(e.target.value)); }} />
      </label>
      <span className="ctl"><b className="num">{play.angle.toFixed(0)}°</b> elec</span>
    </div>
  );
}
