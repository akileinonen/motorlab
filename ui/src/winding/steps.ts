// Pure plan-to-text logic for the hand-winding guide. No React in here, so it
// can be unit-tested against the server fixtures.
//
// Conventions (from motorlab.winding.layout):
//  * slot s is centerd at 360*s/Qs degrees, counted counter-clockwise when the
//    stator is viewed from the lead end (the "page" of the diagram);
//  * tooth s sits between slot s and slot s+1;
//  * a coil with sign +1 has its go side in slot_in carrying positive phase
//    current OUT of the page, toward the viewer (dot), and its return side in
//    slot_out going back INTO the page (cross). This is the core's convention
//    (+z current in slot_in, viewer at +z); upper case in the layout string = dot.
//
// The numbers shown to the person are 1-based (slot 1 = core slot 0).
import type { Coil, PhaseName, RotorType, WindingInfo, WindingPlan } from "../types";

export const LABEL_BASE = 1;
export const label = (index: number) => index + LABEL_BASE;

export type Sense = "CW" | "CCW";
export const SENSE_GLYPH: Record<Sense, string> = { CW: "↻", CCW: "↺" };

/** Winding sense of a coil as seen from the air gap, looking along the radius
 *  at the tooth tip.
 *
 *  Derivation for a +1 coil on tooth s: the current comes out of the page in
 *  slot s (lower angle) and goes back in at slot s+1 (higher angle), so on the
 *  viewer's end face it runs from slot s+1 to slot s. Seen from the bore
 *  looking outward (inner rotor: the gap is inside the stator) that loop is
 *  counter-clockwise; seen from outside looking inward (outer rotor) it is
 *  clockwise. Same rule as motorlab.pmsm.spec.winding_plan. */
export function senseFromGap(sign: number, rotorType: RotorType): Sense {
  const ccw = rotorType === "inner" ? sign > 0 : sign < 0;
  return ccw ? "CCW" : "CW";
}

/** Slot the wire goes down (away from the lead end) and the slot it comes back through. */
export function wirePath(c: Pick<Coil, "sign" | "slot_in" | "slot_out">): { down: number; back: number } {
  return c.sign > 0 ? { down: c.slot_out, back: c.slot_in } : { down: c.slot_in, back: c.slot_out };
}

/** True when the coil side in `slot` carries positive phase current into the page. */
export function intoPage(c: Pick<Coil, "sign" | "slot_in">, side: "go" | "return"): boolean {
  return side === "go" ? c.sign < 0 : c.sign > 0;
}

export interface StepRow {
  coil: number; // index into winding.coils
  phase: PhaseName;
  path: number;
  order: number;
  concentrated: boolean;
  where: string; // "Tooth 3" or "Slots 1 → 6"
  down: number; // 1-based slot the wire goes down
  back: number; // 1-based slot the wire returns through
  sense: Sense;
  turns: number;
  note: string;
}

export interface PathGuide {
  path: number;
  startLead: string;
  finishLead: string;
  rows: StepRow[];
}

export interface PhaseGuide {
  phase: PhaseName;
  terminal: string; // name of the joined start of the phase
  finish: string; // name of the joined finish of the phase
  paths: PathGuide[];
  parallelNote: string | null;
}

export interface Guide {
  phases: PhaseGuide[];
  phaseJoin: string[];
  convention: string[];
  totalCoils: number;
}

export function leadNames(phase: PhaseName, path: number, parallelPaths: number) {
  const tag = parallelPaths > 1 ? `${phase}${path}` : `${phase}`;
  return { start: `${tag}-start`, finish: `${tag}-end` };
}

const list = (xs: string[]) => (xs.length <= 1 ? xs.join("") : `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}`);

export function buildGuide(plan: WindingPlan, winding: Pick<WindingInfo, "coils">, rotorType: RotorType): Guide {
  const a = plan.parallel_paths;
  const phases: PhaseGuide[] = plan.phases.map((ph) => {
    const paths: PathGuide[] = ph.paths.map((p) => {
      const leads = leadNames(ph.phase, p.path, a);
      const steps = [...p.coils].sort((x, y) => x.order - y.order);
      const rows: StepRow[] = steps.map((st, i) => {
        const coil = winding.coils[st.coil] ?? { phase: ph.phase, sign: st.sign, slot_in: st.slot_in, slot_out: st.slot_out };
        const wp = wirePath(coil);
        const concentrated = st.tooth !== null && st.tooth !== undefined;
        const where = concentrated ? `Tooth ${label(st.tooth as number)}` : `Slots ${label(wp.down)} → ${label(wp.back)}`;
        const here = concentrated ? `tooth ${label(st.tooth as number)}` : `slot ${label(wp.down)}`;
        const notes: string[] = [];
        if (i === 0) notes.push(`Start lead ${leads.start} at ${here}.`);
        else {
          const prev = steps[i - 1];
          const prevWhere = prev.tooth !== null && prev.tooth !== undefined
            ? `tooth ${label(prev.tooth)}` : `slots ${label(wirePath(prev).down)} → ${label(wirePath(prev).back)}`;
          notes.push(`The end of coil ${i} (${prevWhere}) joins the start of this coil; you can carry the same wire across.`);
        }
        if (i === steps.length - 1) notes.push(`Finish lead ${leads.finish}.`);
        return {
          coil: st.coil, phase: ph.phase, path: p.path, order: i + 1, concentrated, where,
          down: label(wp.down), back: label(wp.back), sense: senseFromGap(coil.sign, rotorType),
          turns: st.turns, note: notes.join(" "),
        };
      });
      return { path: p.path, startLead: leads.start, finishLead: leads.finish, rows };
    });
    const terminal = `${ph.phase}-start`;
    const finish = `${ph.phase}-end`;
    const parallelNote = a > 1
      ? `Join ${list(paths.map((p) => p.startLead))} together: this is ${terminal}. Join ${list(paths.map((p) => p.finishLead))} together: this is ${finish}. All ${a} paths must have the same turns and the same wire.`
      : null;
    return { phase: ph.phase, terminal, finish, paths, parallelNote };
  });

  const phaseJoin = plan.connection === "delta"
    ? [
        "Delta connection: join A-end to B-start, B-end to C-start and C-end to A-start.",
        "The three joints are the motor terminals (A-start/C-end, B-start/A-end, C-start/B-end).",
      ]
    : [
        "Star (wye) connection: join A-end, B-end and C-end together. That joint is the neutral point; insulate it and tuck it into the end winding.",
        "The motor terminals are A-start, B-start and C-start.",
      ];

  const convention = [
    "Lead end: the end of the stator facing you in the diagram. All leads come out at this end.",
    "Slot numbers run counter-clockwise when you look at the lead end. Tooth n sits between slot n and slot n+1.",
    "↺ CCW / ↻ CW is the winding sense seen from the air gap, looking along the radius at the tooth tip"
      + (rotorType === "outer" ? " (from outside the stator, since the rotor runs outside)." : " (from inside the bore, since the rotor runs inside)."),
    "Equivalent rule that never depends on the viewpoint: starting at the lead end, the wire goes down the “down” slot away from you and comes back toward you through the “back” slot. In the diagram ⊗ is current into the page and ⊙ out of the page for positive phase current.",
    "Winding every coil in the opposite sense gives the same motor, but mixing senses does not: follow the table exactly.",
  ];
  return { phases, phaseJoin, convention, totalCoils: phases.reduce((n, p) => n + p.paths.reduce((m, q) => m + q.rows.length, 0), 0) };
}

/** Key for the bench checklist: changes whenever the layout or the path grouping changes. */
export function checklistKey(winding: Pick<WindingInfo, "slots" | "poles" | "slot_layout">, plan: Pick<WindingPlan, "parallel_paths" | "connection">) {
  return `motorlab.windcheck.v1.${winding.slots}s${winding.poles}p.a${plan.parallel_paths}.${winding.slot_layout.replace(/\s+/g, "_")}`;
}
