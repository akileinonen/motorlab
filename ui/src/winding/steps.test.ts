import { describe, expect, it } from "vitest";
import { buildGuide, checklistKey, intoPage, leadNames, senseFromGap, wirePath } from "./steps";
import ev from "../../fixtures/evaluate.json";
import evDist from "../../fixtures/evaluate_distributed.json";
import type { Evaluation, WindingPlan } from "../types";

const outr = ev as unknown as Evaluation;
const dist = evDist as unknown as Evaluation;

describe("buildGuide", () => {
  for (const e of [outr, dist]) {
    const name = `${e.winding.slots}s${e.winding.poles}p`;
    it(`${name}: every coil appears exactly once`, () => {
      const g = buildGuide(e.plan, e.winding, e.design.geometry.rotor_type);
      const seen = g.phases.flatMap((p) => p.paths.flatMap((q) => q.rows.map((r) => r.coil))).sort((a, b) => a - b);
      expect(seen).toEqual(e.winding.coils.map((_, i) => i));
      expect(g.totalCoils).toBe(e.winding.coils.length);
      for (const p of g.phases) for (const q of p.paths) for (const r of q.rows) expect(e.winding.coils[r.coil].phase).toBe(p.phase);
    });
    it(`${name}: first row starts a lead, last row finishes it`, () => {
      const g = buildGuide(e.plan, e.winding, e.design.geometry.rotor_type);
      for (const p of g.phases) for (const q of p.paths) {
        expect(q.rows[0].note).toContain(`Start lead ${p.phase}-start`);
        expect(q.rows[q.rows.length - 1].note).toContain(`Finish lead ${p.phase}-end`);
        if (q.rows.length > 1) expect(q.rows[1].note).toContain("end of coil 1");
        expect(q.rows.map((r) => r.order)).toEqual(q.rows.map((_, i) => i + 1));
      }
    });
  }

  it("tooth-wound rows name the tooth, distributed rows name both slots (1-based)", () => {
    const g = buildGuide(outr.plan, outr.winding, "outer");
    expect(g.phases[0].paths[0].rows[0].where).toBe("Tooth 1");
    const d = buildGuide(dist.plan, dist.winding, "inner");
    const r0 = d.phases[0].paths[0].rows[0];
    const c0 = dist.winding.coils[r0.coil];
    const wp = wirePath(c0);
    expect(r0.where).toBe(`Slots ${wp.down + 1} → ${wp.back + 1}`);
    expect(Math.abs(c0.slot_out - c0.slot_in)).toBe(dist.winding.coil_span_slots);
  });

  it("senses follow the tooth layout string (upper case = +1)", () => {
    const g = buildGuide(outr.plan, outr.winding, "outer");
    const layout = outr.winding.tooth_layout!; // "ACcbBAacCBba"
    for (const p of g.phases) for (const q of p.paths) for (const r of q.rows) {
      const ch = layout[outr.winding.coils[r.coil].slot_in];
      expect(ch.toUpperCase()).toBe(p.phase);
      expect(r.sense).toBe(ch === ch.toUpperCase() ? "CW" : "CCW"); // outer rotor: +1 is CW seen from the gap
    }
  });

  it("star and delta wording", () => {
    const star = buildGuide(outr.plan, outr.winding, "outer");
    expect(star.phaseJoin.join(" ")).toMatch(/neutral point/);
    expect(star.phaseJoin.join(" ")).toMatch(/A-end, B-end and C-end/);
    const delta = buildGuide({ ...outr.plan, connection: "delta" }, outr.winding, "outer");
    expect(delta.phaseJoin[0]).toBe("Delta connection: join A-end to B-start, B-end to C-start and C-end to A-start.");
    expect(delta.phaseJoin.join(" ")).not.toMatch(/neutral/);
  });

  it("parallel paths get numbered leads and a joining note", () => {
    const base = outr.plan;
    const plan: WindingPlan = {
      ...base, parallel_paths: 2,
      phases: base.phases.map((ph) => {
        const cs = ph.paths[0].coils;
        return { phase: ph.phase, paths: [
          { path: 1, coils: cs.filter((_, i) => i % 2 === 0).map((c, i) => ({ ...c, order: i + 1 })) },
          { path: 2, coils: cs.filter((_, i) => i % 2 === 1).map((c, i) => ({ ...c, order: i + 1 })) },
        ] };
      }),
    };
    const g = buildGuide(plan, outr.winding, "outer");
    expect(leadNames("A", 2, 2)).toEqual({ start: "A2-start", finish: "A2-end" });
    expect(g.phases[0].paths[1].rows[0].note).toContain("Start lead A2-start");
    expect(g.phases[0].parallelNote).toContain("Join A1-start and A2-start together: this is A-start.");
    expect(g.totalCoils).toBe(outr.winding.coils.length);
    expect(buildGuide(base, outr.winding, "outer").phases[0].parallelNote).toBeNull();
  });
});

describe("conventions", () => {
  it("sense seen from the gap flips between inner and outer rotor", () => {
    expect(senseFromGap(1, "outer")).toBe("CW");
    expect(senseFromGap(-1, "outer")).toBe("CCW");
    expect(senseFromGap(1, "inner")).toBe("CCW");
    expect(senseFromGap(-1, "inner")).toBe("CW");
  });
  it("wire path and current symbols agree with the slot layout string", () => {
    // layout string: upper case = out of the page (dot). Rebuild it from the coils.
    const w = outr.winding;
    const slots: string[][] = Array.from({ length: w.slots }, () => []);
    for (const c of w.coils) {
      slots[c.slot_in].push(intoPage(c, "go") ? c.phase.toLowerCase() : c.phase);
      slots[c.slot_out].push(intoPage(c, "return") ? c.phase.toLowerCase() : c.phase);
      const p = wirePath(c);
      expect(p.down).toBe(c.sign > 0 ? c.slot_out : c.slot_in);
    }
    expect(slots.map((s) => s.join("")).join(" ")).toBe(w.slot_layout);
  });
  it("checklist key depends on layout and paths", () => {
    expect(checklistKey(outr.winding, outr.plan)).not.toBe(checklistKey(dist.winding, dist.plan));
    expect(checklistKey(outr.winding, outr.plan)).not.toBe(checklistKey(outr.winding, { ...outr.plan, parallel_paths: 2 }));
  });
});
