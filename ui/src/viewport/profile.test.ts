import { describe, expect, it } from "vitest";
import { magnetPolygon, polygonArea, sectionDims, slotPolygon, slotWidthAt, statorProfile, toothedContour, toothPolygon, toothAt } from "./profile";
import evOut from "../../fixtures/evaluate.json";
import evIn from "../../fixtures/evaluate_inrunner.json";
import evDist from "../../fixtures/evaluate_distributed.json";
import type { Evaluation } from "../types";

const cases = [evOut, evIn, evDist] as unknown as Evaluation[];

describe("cross-section profile", () => {
  for (const e of cases) {
    const g = e.design.geometry;
    const d = sectionDims(g);
    const name = `${g.slots}s${g.poles}p ${g.rotor_type}`;

    it(`${name}: slot polygon area matches the core's slot area`, () => {
      const a = Math.abs(polygonArea(slotPolygon(d, 0)));
      expect(a / e.geometry_derived.slot_area_mm2).toBeGreaterThan(0.98);
      expect(a / e.geometry_derived.slot_area_mm2).toBeLessThan(1.02);
      // every slot is the same shape
      expect(Math.abs(polygonArea(slotPolygon(d, g.slots - 1)))).toBeCloseTo(a, 6);
    });

    it(`${name}: slot widths match the core`, () => {
      expect(slotWidthAt(d, d.Rt) / e.geometry_derived.slot_width_top_mm).toBeGreaterThan(0.93);
      expect(slotWidthAt(d, d.Rt) / e.geometry_derived.slot_width_top_mm).toBeLessThan(1.02);
      expect(slotWidthAt(d, d.Rb)).toBeGreaterThan(0);
    });

    it(`${name}: radii are ordered for the rotor type`, () => {
      const seq = [d.Rrb, d.Rr, d.Rm, d.Rs, d.Rt, d.Rb, d.Ry];
      const sorted = [...seq].sort((a, b) => (d.inner ? a - b : b - a));
      expect(seq).toEqual(sorted);
      expect(d.Rout).toBeCloseTo(Math.max(d.Ry, d.Rrb), 9);
    });

    it(`${name}: toothed contour is periodic and stays between bore and slot bottom`, () => {
      const c = toothedContour(d);
      expect(c.length % g.slots).toBe(0);
      const per = c.length / g.slots;
      const lo = Math.min(d.Rs, d.Rb), hi = Math.max(d.Rs, d.Rb);
      for (const [x, y] of c) {
        const r = Math.hypot(x, y);
        expect(r).toBeGreaterThan(lo - 1e-9);
        expect(r).toBeLessThan(hi + 1e-9);
      }
      // rotating by one slot pitch maps point i onto point i + per
      const cs = Math.cos(d.pitch), sn = Math.sin(d.pitch);
      for (let i = 0; i < per; i++) {
        const [x, y] = c[i], [x2, y2] = c[i + per];
        expect(x * cs - y * sn).toBeCloseTo(x2, 9);
        expect(x * sn + y * cs).toBeCloseTo(y2, 9);
      }
    });

    it(`${name}: iron area = ring minus slots minus slot openings`, () => {
      const p = statorProfile(g);
      const iron = Math.abs(polygonArea(p.outer)) - Math.abs(polygonArea(p.holes[0]));
      const ring = Math.PI * Math.abs(d.Ry ** 2 - d.Rs ** 2);
      const slots = g.slots * Math.abs(polygonArea(slotPolygon(d, 0)));
      const openings = g.slots * g.slot_opening * 1e3 * g.tooth_tip_height * 1e3;
      expect(iron / (ring - slots - openings)).toBeGreaterThan(0.985);
      expect(iron / (ring - slots - openings)).toBeLessThan(1.015);
    });

    it(`${name}: tooth is as wide as specified and the tip is wider than the body`, () => {
      const t = toothPolygon(d, 0);
      const a = t[0], b = t[t.length - 1];
      expect(Math.hypot(a[0] - b[0], a[1] - b[1])).toBeCloseTo(g.tooth_width * 1e3, 6);
      expect(d.aTip).toBeGreaterThanOrEqual(d.aT);
      expect(2 * d.Rs * (d.pitch / 2 - d.aTip)).toBeCloseTo(g.slot_opening * 1e3, 6);
    });

    it(`${name}: magnets cover magnet_arc_ratio of the rotor surface`, () => {
      const one = Math.abs(polygonArea(magnetPolygon(g, 0)));
      const full = Math.PI * Math.abs(d.Rm ** 2 - d.Rr ** 2);
      expect((g.poles * one) / full).toBeGreaterThan(g.magnet_arc_ratio * 0.99);
      expect((g.poles * one) / full).toBeLessThan(g.magnet_arc_ratio * 1.01);
    });

    it(`${name}: toothAt finds the tooth between slot s and s+1`, () => {
      const rm = (d.Rt + d.Rb) / 2;
      for (const s of [0, 1, g.slots - 1]) {
        const a = (s + 0.5) * d.pitch;
        expect(toothAt(d, rm * Math.cos(a), rm * Math.sin(a))).toBe(s);
      }
      expect(toothAt(d, (d.Ry + d.Rb) / 2 + (d.inner ? 1 : -1) * 0.5 * Math.abs(d.Ry - d.Rb), 0)).toBeNull();
    });
  }
});
