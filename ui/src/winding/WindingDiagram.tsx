// Radial winding diagram: the stator seen from the lead end, drawn to
// proportion, with every coil side in its slot.
import { useMemo } from "react";
import { radiiOf } from "../geometry";
import { useStore, type Selection } from "../store";
import type { Coil, Geometry, WindingInfo } from "../types";
import { intoPage, label, senseFromGap, SENSE_GLYPH } from "./steps";

export function coilActive(sel: Selection, c: Coil, index: number, concentrated: boolean): boolean {
  if (!sel) return true;
  switch (sel.kind) {
    case "coil": return sel.index === index;
    case "phase": return sel.phase === c.phase;
    case "slot": return c.slot_in === sel.index || c.slot_out === sel.index;
    case "tooth": return concentrated ? c.slot_in === sel.index : true;
    default: return true;
  }
}

interface Side { coil: number; side: "go" | "return"; slot: number }

/** Where a coil side sits inside its slot: angular fraction range (-1..1 of the
 *  half slot width) and radial fraction range (0 = gap side, 1 = slot bottom). */
function placement(w: WindingInfo, s: Side): { f: [number, number]; q: [number, number] } {
  if (w.layers === 1) return { f: [-1, 1], q: [0, 1] };
  if (w.concentrated) return s.side === "go" ? { f: [0, 1], q: [0, 1] } : { f: [-1, 0], q: [0, 1] };
  return s.side === "go" ? { f: [-1, 1], q: [0.5, 1] } : { f: [-1, 1], q: [0, 0.5] };
}

export function WindingDiagram(props: { geometry: Geometry; winding: WindingInfo }) {
  const { geometry: g, winding: w } = props;
  const hover = useStore((s) => s.hover);
  const selection = useStore((s) => s.selection);
  const setHover = useStore((s) => s.setHover);
  const setSelection = useStore((s) => s.setSelection);
  const focus = hover ?? selection;

  const d = useMemo(() => {
    const r = radiiOf(g);
    const Q = g.slots;
    const sgn = g.rotor_type === "inner" ? 1 : -1;
    const Rmax = Math.max(r.R_s, r.R_stator_back);
    const pad = w.concentrated ? (sgn < 0 ? 15 : 11) : (sgn < 0 ? 15 : 4 + 3 * Math.min(w.coil_span_slots, 5) + 4);
    const k = (100 - pad) / Rmax;
    const P = (R: number, th: number): [number, number] => [k * R * Math.cos(th), -k * R * Math.sin(th)];
    const pt = (R: number, th: number) => { const [x, y] = P(R, th); return `${x.toFixed(2)},${y.toFixed(2)}`; };
    const th = (s: number) => (2 * Math.PI * s) / Q;
    const hs = (R: number) => Math.max(Math.PI / Q - Math.asin(Math.min(1, g.tooth_width / (2 * R))), 0.02 / Q);
    const ho = Math.min(g.slot_opening / (2 * r.R_s), Math.PI / Q * 0.95);
    const arc = (R: number, a0: number, a1: number, n = 6) =>
      Array.from({ length: n + 1 }, (_, i) => pt(R, a0 + ((a1 - a0) * i) / n));
    const Rt = r.R_slot_top, Rb = r.R_slot_bottom;

    const slotPath = (s: number) => {
      const t = th(s);
      const pts = [
        pt(r.R_s, t - ho), pt(Rt, t - ho), ...arc(Rt, t - ho, t - hs(Rt), 3),
        ...arc(Rb, t - hs(Rb), t + hs(Rb)), ...arc(Rt, t + hs(Rt), t + ho, 3), pt(r.R_s, t + ho),
      ];
      return `M${pts.join("L")}Z`;
    };
    const radAt = (q: number) => Rt + (Rb - Rt) * q;
    const region = (s: number, f: [number, number], q: [number, number]) => {
      const t = th(s);
      const iq0 = q[0] + 0.05 * (q[1] - q[0]) + 0.02, iq1 = q[1] - 0.05 * (q[1] - q[0]) - 0.02;
      const m = 0.06;
      const f0 = f[0] + m * (f[0] <= -1 ? 1.4 : 0.7), f1 = f[1] - m * (f[1] >= 1 ? 1.4 : 0.7);
      const R0 = radAt(iq0), R1 = radAt(iq1);
      const pts = [...arc(R0, t + f0 * hs(R0), t + f1 * hs(R0), 4), ...arc(R1, t + f1 * hs(R1), t + f0 * hs(R1), 4)];
      const Rm = radAt((iq0 + iq1) / 2), fm = (f0 + f1) / 2;
      const c = P(Rm, t + fm * hs(Rm));
      const size = Math.min(k * Math.abs(R1 - R0), k * Rm * (f1 - f0) * hs(Rm)) * 0.3;
      return { path: `M${pts.join("L")}Z`, c, size };
    };

    const pitchLen = (k * r.R_s * 2 * Math.PI) / Q;
    const font = Math.min(6, Math.max(2.1, pitchLen * 0.3));
    const gapLabelR = k * r.R_s - sgn * (font * 1.15 + 1.2);
    // tooth numbers sit on the yoke, or just beyond it when the yoke is too thin for the text
    const yokeFits = k * g.stator_yoke > font * 1.45 || !w.concentrated;
    const yokeMidR = yokeFits ? (k * (Rb + r.R_stator_back)) / 2 : Math.max(k * r.R_stator_back + sgn * font * 0.95, font);
    const ringPath = (Ra: number, Rb2: number) => {
      const c = (R: number, sweep: number) => `M${(k * R).toFixed(2)},0A${(k * R).toFixed(2)},${(k * R).toFixed(2)} 0 1,${sweep} ${(-k * R).toFixed(2)},0A${(k * R).toFixed(2)},${(k * R).toFixed(2)} 0 1,${sweep} ${(k * R).toFixed(2)},0Z`;
      return c(Math.max(Ra, Rb2), 0) + c(Math.min(Ra, Rb2), 1);
    };

    // end-turn arcs for distributed coils, on the yoke side of the stator
    const lanes = Math.max(1, Math.min(w.coil_span_slots, 5));
    const endArc = (c: Coil, i: number) => {
      let delta = (c.slot_out - c.slot_in + Q) % Q;
      if (delta > Q / 2) delta -= Q;
      const a0 = th(c.slot_in), a1 = a0 + (2 * Math.PI * delta) / Q;
      const lane = (c.slot_in % lanes);
      const Ra = Math.max(k * r.R_stator_back + sgn * (3 + 3 * lane), 3 + 2 * lane) / k;
      const n = Math.max(6, Math.round(Math.abs(delta) * 6));
      return `M${[pt(r.R_stator_back, a0), ...arc(Ra, a0, a1, n), pt(r.R_stator_back, a1)].join("L")}`;
    };

    return { r, k, P, th, slotPath, region, font, gapLabelR, yokeMidR, ringPath, endArc, sgn, Q };
  }, [g, w]);

  const sides: Side[] = [];
  w.coils.forEach((c, i) => {
    sides.push({ coil: i, side: "go", slot: c.slot_in });
    sides.push({ coil: i, side: "return", slot: c.slot_out });
  });

  const polar = (R: number, a: number): [number, number] => [R * Math.cos(a), -R * Math.sin(a)];

  return (
    <svg className="winding-diagram" viewBox="-102 -102 204 204" role="img"
      aria-label={`Winding diagram, ${g.slots} slots, seen from the lead end`}
      onMouseLeave={() => setHover(null)}>
      {/* rotor side marker */}
      <circle r={d.k * d.r.R_m} className="wd-rotor" />
      <path d={d.ringPath(d.r.R_s, d.r.R_stator_back)} className="wd-steel" fillRule="evenodd" />
      {Array.from({ length: d.Q }, (_, s) => (
        <path key={s} d={d.slotPath(s)}
          className={`wd-slot ${focus?.kind === "slot" && focus.index === s ? "hl" : ""}`} />
      ))}
      {/* end turns (distributed) */}
      {!w.concentrated && w.coils.map((c, i) => (
        <path key={`e${i}`} d={d.endArc(c, i)} className={`wd-end ph-stroke-${c.phase} ${coilActive(focus, c, i, false) ? "" : "dim"}`}
          onMouseEnter={() => setHover({ kind: "coil", index: i })}
          onClick={() => setSelection(selection?.kind === "coil" && selection.index === i ? null : { kind: "coil", index: i })} />
      ))}
      {/* coil sides */}
      {sides.map((s) => {
        const c = w.coils[s.coil];
        const pl = placement(w, s);
        const reg = d.region(s.slot, pl.f, pl.q);
        const into = intoPage(c, s.side);
        const active = coilActive(focus, c, s.coil, w.concentrated);
        const rho = Math.max(reg.size, 0.9);
        const x = reg.c[0], y = reg.c[1], q = rho * 0.62;
        return (
          <g key={`${s.coil}${s.side}`} className={`wd-side ${active ? "" : "dim"} ${focus && active && focus.kind === "coil" ? "hl" : ""}`}
            data-coil={s.coil}
            onMouseEnter={() => setHover({ kind: "coil", index: s.coil })}
            onClick={() => setSelection(selection?.kind === "coil" && selection.index === s.coil ? null : { kind: "coil", index: s.coil })}>
            <title>{`Coil ${s.coil + 1}, phase ${c.phase}, slot ${label(s.slot)}: ${into ? "into the page" : "out of the page"}`}</title>
            <path d={reg.path} className={`wd-area ph-fill-${c.phase}`} />
            <circle cx={x} cy={y} r={rho} className="wd-sym-bg" />
            {into
              ? <path d={`M${x - q},${y - q}L${x + q},${y + q}M${x - q},${y + q}L${x + q},${y - q}`} className="wd-sym" strokeWidth={Math.max(rho * 0.28, 0.3)} />
              : <circle cx={x} cy={y} r={rho * 0.32} className="wd-sym-dot" />}
          </g>
        );
      })}
      {/* slot numbers on the gap side */}
      {Array.from({ length: d.Q }, (_, s) => {
        const [x, y] = polar(d.gapLabelR, d.th(s));
        return <text key={`s${s}`} x={x} y={y} fontSize={d.font * 0.85} className="wd-slotnum">{label(s)}</text>;
      })}
      {/* tooth numbers on the yoke, winding sense on the gap side */}
      {Array.from({ length: d.Q }, (_, t) => {
        const a = d.th(t + 0.5);
        const [x, y] = polar(d.yokeMidR, a);
        const ci = w.concentrated ? w.coils.findIndex((c) => c.slot_in === t) : -1;
        const c = ci >= 0 ? w.coils[ci] : null;
        const [gx, gy] = polar(d.gapLabelR, a);
        const active = c ? coilActive(focus, c, ci, true) : true;
        return (
          <g key={`t${t}`}>
            <text x={x} y={y} fontSize={d.font * 0.8} className={`wd-toothnum ${focus?.kind === "tooth" && focus.index === t ? "hl" : ""}`}>T{label(t)}</text>
            {c && (
              <text x={gx} y={gy} fontSize={d.font * 1.35} className={`wd-sense ph-text-${c.phase} ${active ? "" : "dim"}`}
                onMouseEnter={() => setHover({ kind: "coil", index: ci })}>
                <title>{`Tooth ${label(t)}: phase ${c.phase}, wind ${senseFromGap(c.sign, g.rotor_type)} seen from the air gap`}</title>
                {SENSE_GLYPH[senseFromGap(c.sign, g.rotor_type)]}
              </text>
            )}
          </g>
        );
      })}
    </svg>
  );
}

/** Unrolled view: the slots in a row, coil sides stacked per slot. */
export function StripDiagram(props: { geometry: Geometry; winding: WindingInfo }) {
  const { geometry: g, winding: w } = props;
  const hover = useStore((s) => s.hover);
  const selection = useStore((s) => s.selection);
  const setHover = useStore((s) => s.setHover);
  const focus = hover ?? selection;
  const perSlot: { coil: number; side: "go" | "return" }[][] = Array.from({ length: w.slots }, () => []);
  w.coils.forEach((c, i) => {
    perSlot[c.slot_in].push({ coil: i, side: "go" });
    perSlot[c.slot_out].push({ coil: i, side: "return" });
  });
  return (
    <div className="strip" onMouseLeave={() => setHover(null)} role="img" aria-label="Unrolled slot diagram">
      {perSlot.map((sides, s) => {
        // concentrated: the return side (lower-angle half) is drawn first, like in the radial view
        const ordered = w.concentrated ? [...sides].sort((a) => (a.side === "return" ? -1 : 1)) : sides;
        const tc = w.concentrated ? w.coils.findIndex((c) => c.slot_in === s) : -1;
        return (
          <div className="strip-col" key={s}>
            <div className="strip-num">{label(s)}</div>
            <div className={`strip-slot ${w.concentrated ? "side-by-side" : ""}`}>
              {ordered.map((x) => {
                const c = w.coils[x.coil];
                const into = intoPage(c, x.side);
                return (
                  <div key={`${x.coil}${x.side}`} className={`strip-cell ph-bg-${c.phase} ${coilActive(focus, c, x.coil, w.concentrated) ? "" : "dim"}`}
                    title={`Coil ${x.coil + 1}, phase ${c.phase}: ${into ? "into the page" : "out of the page"}`}
                    onMouseEnter={() => setHover({ kind: "coil", index: x.coil })}>
                    {c.phase}{into ? "⊗" : "⊙"}
                  </div>
                );
              })}
              {ordered.length === 0 && <div className="strip-cell empty">–</div>}
            </div>
            {w.concentrated && (
              <div className="strip-tooth" title={tc >= 0 ? `Tooth ${label(s)}` : `Tooth ${label(s)}: not wound`}>
                {tc >= 0 ? <span className={`ph-text-${w.coils[tc].phase}`}>T{label(s)} {SENSE_GLYPH[senseFromGap(w.coils[tc].sign, g.rotor_type)]}</span> : <span className="muted">T{label(s)}</span>}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
