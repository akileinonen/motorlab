import { describe, expect, it } from "vitest";
import { radiiOf, drawable } from "./geometry";
import ev from "../fixtures/evaluate.json";
import evIn from "../fixtures/evaluate_inrunner.json";
import type { Evaluation } from "./types";

describe("radiiOf mirrors the core geometry", () => {
  for (const e of [ev, evIn] as unknown as Evaluation[]) {
    it(`${e.design.geometry.slots}s${e.design.geometry.poles}p ${e.design.geometry.rotor_type}`, () => {
      const r = radiiOf(e.design.geometry);
      for (const [k, v] of Object.entries(e.radii)) expect(r[k as keyof typeof r]).toBeCloseTo(v, 12);
      expect(drawable(e.design.geometry)).toBe(true);
    });
  }
});
