// Live read-out for the running-motor animation: the three phase currents over
// one electrical period with a cursor at the present rotor position, the
// instantaneous values and one line saying what is happening. Updated
// imperatively (refs) so the animation never re-renders React per frame.
import { forwardRef, useImperativeHandle, useMemo, useRef } from "react";
import { PHASE_COLOR } from "../colors";
import { si } from "../units";
import type { AnimState, DriveData } from "./scene";

export interface AnimPanelHandle { update(s: AnimState): void }

const W = 232, H = 64, PAD = 4;
const signed = (v: number, digits = 1) => `${v < 0 ? "−" : "+"}${Math.abs(v).toFixed(Math.abs(v) >= 100 ? 0 : digits)}`;

export const AnimPanel = forwardRef<AnimPanelHandle, { drive: DriveData; theme: "dark" | "light"; torqueMean: number; mode: string; folded?: boolean }>(
  function AnimPanel({ drive, theme, torqueMean, mode, folded }, ref) {
    const cursor = useRef<SVGLineElement>(null);
    const dots = [useRef<SVGCircleElement>(null), useRef<SVGCircleElement>(null), useRef<SVGCircleElement>(null)];
    const vals = [useRef<HTMLSpanElement>(null), useRef<HTMLSpanElement>(null), useRef<HTMLSpanElement>(null)];
    const angle = useRef<HTMLSpanElement>(null);
    const torque = useRef<HTMLSpanElement>(null);
    const line = useRef<HTMLDivElement>(null);
    const pc = PHASE_COLOR[theme];
    const colors = [pc.A, pc.B, pc.C];
    const y = (i: number) => H / 2 - (i / drive.iMax) * (H / 2 - PAD);
    const paths = useMemo(() => drive.currents.map((arr) => {
      const n = arr.length;
      let d = "";
      for (let k = 0; k <= n; k++) d += `${k ? "L" : "M"}${((k / n) * W).toFixed(1)},${y(arr[k % n]).toFixed(1)}`;
      return d;
    }), [drive]); // eslint-disable-line react-hooks/exhaustive-deps

    useImperativeHandle(ref, () => ({
      update(s: AnimState) {
        const x = (s.thetaEDeg / 360) * W;
        cursor.current?.setAttribute("x1", x.toFixed(1));
        cursor.current?.setAttribute("x2", x.toFixed(1));
        s.currents.forEach((i, k) => {
          dots[k].current?.setAttribute("cx", x.toFixed(1));
          dots[k].current?.setAttribute("cy", y(i).toFixed(1));
          if (vals[k].current) vals[k].current!.textContent = `${signed(i)} A`;
        });
        if (angle.current) angle.current.textContent = `${s.thetaEDeg.toFixed(0)}°`;
        if (torque.current) torque.current.textContent = s.torque === null ? "–" : si(s.torque, "N·m");
        if (line.current) {
          const on = s.currents.map((i, k) => ({ k, i })).filter((c) => Math.abs(c.i) > 0.06 * drive.iMax);
          const who = on.length === 3 ? "All three phases carry current"
            : on.length ? `Phase${on.length > 1 ? "s" : ""} ${on.map((c) => "ABC"[c.k]).join(" and ")} on, ${"ABC".split("").filter((_, k) => !on.some((c) => c.k === k)).join(" and ")} off`
              : "No current";
          const lead = s.leadDeg === null ? "" : ` · stator field ${s.leadDeg >= 0 ? "leads" : "lags"} the magnets by ${Math.abs(s.leadDeg).toFixed(0)}° electrical`;
          line.current.textContent = `${who}${lead}`;
        }
      },
    }));

    return (
      <div className={`vp-anim ${folded ? "folded" : ""}`} data-testid="vp-anim-panel" id="vp-anim-panel">
        <div className="hd">
          <span>Phase currents over one electrical turn</span>
          <span className="muted">{mode === "six_step" ? "six-step" : "sine"} drive</span>
        </div>
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Phase currents against electrical angle">
          <line x1={0} x2={W} y1={H / 2} y2={H / 2} className="axis" />
          {paths.map((d, k) => <path key={k} d={d} fill="none" stroke={colors[k]} strokeWidth={2} />)}
          <line ref={cursor} x1={0} x2={0} y1={0} y2={H} className="cursor" />
          {colors.map((c, k) => <circle key={k} ref={dots[k]} r={3.5} cx={0} cy={H / 2} fill={c} className="dot" />)}
        </svg>
        <div className="row3">
          {["A", "B", "C"].map((p, k) => (
            <span key={p} className="cell"><span className="sw" style={{ background: colors[k] }} />{p} <span ref={vals[k]} className="num">–</span></span>
          ))}
        </div>
        <div className="row3">
          <span className="cell">Electrical angle <span ref={angle} className="num">–</span></span>
          <span className="cell">Torque <span ref={torque} className="num">–</span> <span className="muted">(mean {torqueMean.toPrecision(3)})</span></span>
        </div>
        <div ref={line} className="say" data-testid="vp-anim-say" />
      </div>
    );
  });
