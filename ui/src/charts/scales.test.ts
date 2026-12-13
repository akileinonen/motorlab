import { describe, expect, it } from "vitest";
import {
  bilinear, colorScale, contourInput, contourLines, extentOf, formatTick, formatValue, nearestIndex,
  niceScale, rampRgb, sequentialStops, thinIndices, toCsv,
} from "./scales";
import eff from "../../fixtures/efficiency_map.json";

describe("ticks", () => {
  it("rounds the domain out to clean numbers that contain the data", () => {
    const s = niceScale(-8.67, 8.67, 5);
    expect(s.domain[0]).toBeLessThanOrEqual(-8.67);
    expect(s.domain[1]).toBeGreaterThanOrEqual(8.67);
    expect(s.ticks).toContain(0);
    for (const t of s.ticks) expect(t).toBeGreaterThanOrEqual(s.domain[0]);
    const step = s.ticks[1] - s.ticks[0];
    for (let i = 1; i < s.ticks.length; i++) expect(s.ticks[i] - s.ticks[i - 1]).toBeCloseTo(step, 12);
  });
  it("widens a flat series and can force zero into the domain", () => {
    const flat = niceScale(2.5, 2.5);
    expect(flat.domain[1]).toBeGreaterThan(flat.domain[0]);
    expect(niceScale(3, 9, 5, true).domain[0]).toBe(0);
    expect(niceScale(NaN, NaN).domain).toEqual([0, 1]);
  });
  it("formats tick labels with the digits the step needs", () => {
    expect(formatTick(0.25, 0.05)).toBe("0.25");
    expect(formatTick(2, 0.5)).toBe("2");
    expect(formatTick(1500, 500)).toBe("1500");
    expect(formatTick(20000, 5000)).toBe("20K");
    expect(formatTick(0)).toBe("0");
    expect(formatValue(null)).toBe("–");
    expect(formatValue(2.748366, 4)).toBe("2.748");
    expect(formatValue(123456, 4)).toBe("123,456");
  });
});

describe("lookup", () => {
  it("finds the nearest index in an ascending array", () => {
    const xs = [0, 10, 20, 30];
    expect(nearestIndex(xs, -5)).toBe(0);
    expect(nearestIndex(xs, 4.9)).toBe(0);
    expect(nearestIndex(xs, 5.1)).toBe(1);
    expect(nearestIndex(xs, 26)).toBe(3);
    expect(nearestIndex(xs, 99)).toBe(3);
    expect(nearestIndex([], 1)).toBe(-1);
  });
  it("skips nulls in extents", () => {
    expect(extentOf([1, null, 5], [-2, NaN])).toEqual([-2, 5]);
    expect(extentOf([null, null])).toBeNull();
  });
  it("thins long tables", () => {
    expect(thinIndices(5, 10)).toEqual([0, 1, 2, 3, 4]);
    const t = thinIndices(360, 60);
    expect(t.length).toBeLessThanOrEqual(60);
    expect(t[0]).toBe(0);
  });
});

describe("colour scales", () => {
  it("sequential endpoints are the ramp ends and the low end recedes toward the surface", () => {
    for (const theme of ["dark", "light"] as const) {
      const s = colorScale("sequential", 0.5, 0.9, theme);
      const stops = sequentialStops(theme);
      expect(s.css(0.5)).toBe(stops[0]);
      expect(s.css(0.9)).toBe(stops[stops.length - 1]);
      expect(s.css(0.1)).toBe(stops[0]); // clamped
      expect(s.css(2)).toBe(stops[stops.length - 1]);
    }
    const lum = (hex: string | null) => rampRgb([hex!, hex!], 0).reduce((a, b) => a + b, 0);
    expect(lum(colorScale("sequential", 0, 1, "light").css(0))).toBeGreaterThan(lum(colorScale("sequential", 0, 1, "light").css(1)));
    expect(lum(colorScale("sequential", 0, 1, "dark").css(0))).toBeLessThan(lum(colorScale("sequential", 0, 1, "dark").css(1)));
  });
  it("diverging is symmetric with a neutral midpoint", () => {
    const s = colorScale("diverging", -0.4, 1.0, "dark");
    expect(s.domain).toEqual([-1, 1]);
    expect(s.css(0)).toBe("#383838");
    expect(s.css(-1)).toBe("#257de0");
    expect(s.css(1)).toBe("#ec4647");
    expect(colorScale("diverging", -1, 1, "light").css(0)).toBe("#efefef");
  });
  it("missing values have no colour", () => {
    const s = colorScale("sequential", 0, 1, "dark");
    expect(s.css(null)).toBeNull();
    expect(s.rgb(undefined)).toBeNull();
    expect(s.rgb(NaN)).toBeNull();
  });
});

describe("grids", () => {
  const g = [[0, 1], [2, 3]];
  it("bilinear interpolation", () => {
    expect(bilinear(g, 0, 0)).toBe(0);
    expect(bilinear(g, 0.5, 0.5)).toBe(1.5);
    expect(bilinear(g, 1, 1)).toBe(3);
    expect(bilinear([[0, null], [2, 3]], 0.5, 0.5)).toBeNull();
  });
  it("contour input is row-major with missing cells replaced", () => {
    const c = contourInput([[1, null, 3], [4, 5, null]], -9);
    expect(c).toEqual({ values: [1, -9, 3, 4, 5, -9], cols: 3, rows: 2 });
  });
  it("iso-lines of a plane are straight and stay off the border", () => {
    const plane = Array.from({ length: 8 }, () => Array.from({ length: 8 }, (_, j) => j as number | null));
    const [c] = contourLines(plane, [3.5]);
    expect(c.level).toBe(3.5);
    const pts = c.lines.flat();
    for (const [x, y] of pts) {
      expect(x).toBeCloseTo(4, 6); // value 3.5 lies midway between samples 3 and 4, at x = 3.5 + 0.5
      expect(y).toBeGreaterThanOrEqual(0.5);
      expect(y).toBeLessThanOrEqual(7.5);
    }
  });
  it("drops contour pieces that only trace the edge of the missing region", () => {
    const grid = Array.from({ length: 8 }, (_, i) => Array.from({ length: 8 }, (_, j) => (i + j > 9 ? null : 1)));
    expect(contourLines(grid, [0.5])).toEqual([]);
  });
  it("works on the real efficiency map", () => {
    const lines = contourLines(eff.efficiency as (number | null)[][], [0.5, 0.7, 0.8, 0.85]);
    expect(lines.length).toBeGreaterThan(0);
    for (const c of lines) for (const l of c.lines) expect(l.length).toBeGreaterThanOrEqual(2);
  });
});

describe("csv", () => {
  it("quotes what needs quoting", () => {
    expect(toCsv(["a", "b,c"], [[1, 'x"y'], [null, 2]])).toBe('a,"b,c"\n1,"x""y"\n,2\n');
  });
});
