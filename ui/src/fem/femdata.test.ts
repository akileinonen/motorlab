import { describe, expect, it } from "vitest";
import {
  b64ToBytes, baseKey, colorLut, contourToWorld, decodeField, fluxLevels, frameKey, isoRings, onGridBorder,
  paintBmag, regionOutline, sample, sequenceAngles, torqueStats, u16ToFloat, worldToGrid, type FrameInputs,
} from "./femdata";
import type { FemField } from "../types";

const b64 = (bytes: number[]) => btoa(String.fromCharCode(...bytes));

function fakeField(n: number, fill: (i: number, j: number) => { b: number; a: number; r: number }, aMin = -2e-3, aMax = 2e-3): FemField {
  const bm: number[] = [], a: number[] = [], reg: number[] = [];
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const v = fill(i, j);
    bm.push(v.b);
    const u = Math.round(((v.a - aMin) / (aMax - aMin)) * 65535);
    a.push(u & 255, u >> 8);
    reg.push(v.r);
  }
  return {
    n, extent_m: 0.03, b_scale_T: 2.4, a_min: aMin, a_max: aMax, bmag: b64(bm), a: b64(a), region: b64(reg),
  } as unknown as FemField;
}

describe("decoding", () => {
  it("base64 round trip with known bytes", () => {
    expect(Array.from(b64ToBytes("AAECA/8="))).toEqual([0, 1, 2, 3, 255]);
    expect(Array.from(b64ToBytes(b64([7, 0, 200, 13])))).toEqual([7, 0, 200, 13]);
  });
  it("uint16 little endian scales to a_min..a_max", () => {
    const v = u16ToFloat(Uint8Array.from([0, 0, 255, 255, 0, 128, 1, 0]), -2, 6);
    expect(v[0]).toBeCloseTo(-2, 6);
    expect(v[1]).toBeCloseTo(6, 6);
    expect(v[2]).toBeCloseTo(-2 + (32768 / 65535) * 8, 5);
    expect(v[3]).toBeCloseTo(-2 + 8 / 65535, 5);
  });
  it("decodes a field and samples it in world coordinates (row 0 = top)", () => {
    const n = 5;
    const d = decodeField(fakeField(n, (i, j) => ({ b: j === 0 ? 255 : 0, a: i === 4 ? 2e-3 : -2e-3, r: i === 0 && j === 0 ? 255 : 1 })));
    expect(d.extentMm).toBeCloseTo(30);
    expect(d.h).toBeCloseTo(15);
    expect(sample(d, 0, 30)!.b).toBeCloseTo(2.4); // top row
    expect(sample(d, 0, -30)!.b).toBe(0);
    expect(sample(d, 30, 0)!.a).toBeCloseTo(2e-3, 6); // right column
    expect(sample(d, -30, 30)!.region).toBe(255);
    expect(sample(d, 100, 0)).toBeNull();
    expect(d.aAbsMax).toBeCloseTo(2e-3);
    expect(worldToGrid(d, -30, 30)).toEqual([0, 0]);
    const [x, y] = contourToWorld(d, 0.5, 0.5); // value (0,0) sits at contour coordinate (0.5, 0.5)
    expect(x).toBeCloseTo(-30);
    expect(y).toBeCloseTo(30);
    expect(() => decodeField({ ...fakeField(4, () => ({ b: 0, a: 0, r: 0 })), n: 5 } as FemField)).toThrow();
  });
});

describe("flux lines", () => {
  it("levels are evenly spaced, cover the range, avoid zero, and depend only on the range", () => {
    for (const count of [24, 25, 40]) {
      const l = fluxLevels(3e-3, count);
      expect(l).toHaveLength(count);
      expect(l[0]).toBeGreaterThan(-3e-3);
      expect(l[count - 1]).toBeLessThan(3e-3);
      expect(l[0] + 3e-3).toBeCloseTo((l[1] - l[0]) / 2, 12);
      expect(3e-3 - l[count - 1]).toBeCloseTo((l[1] - l[0]) / 2, 12);
      for (let i = 2; i < count; i++) expect(l[i] - l[i - 1]).toBeCloseTo(l[1] - l[0], 12);
      expect(Math.min(...l.map(Math.abs))).toBeGreaterThan(1e-6 * 3e-3 * (count % 2 ? 0 : 1) - 1e-12);
    }
    expect(fluxLevels(1e-3, 30).every((v) => v !== 0)).toBe(true); // even count: no zero level
    // two frames of one sequence share the sequence range, so their levels are identical
    expect(fluxLevels(2.5e-3, 30)).toEqual(fluxLevels(2.5e-3, 30));
  });
  it("iso-rings of a radial field are circles of the right radius", () => {
    const n = 81, c = (n - 1) / 2;
    const v = new Float32Array(n * n);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) v[j * n + i] = Math.hypot(i - c, j - c);
    const rings = isoRings(v, n, [20]);
    const pts = rings.flat().filter((p) => !onGridBorder(p, n));
    expect(pts.length).toBeGreaterThan(50);
    for (const [x, y] of pts) expect(Math.hypot(x - 0.5 - c, y - 0.5 - c)).toBeCloseTo(20, 0);
  });
});

describe("region outlines", () => {
  it("finds the boundary of a synthetic disc", () => {
    const n = 101, c = 50, R = 30;
    const reg = new Uint8Array(n * n);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) reg[j * n + i] = Math.hypot(i - c, j - c) <= R ? 3 : 0;
    const rings = regionOutline(reg, n, 3);
    expect(rings).toHaveLength(1);
    for (const [x, y] of rings[0]) expect(Math.abs(Math.hypot(x - 0.5 - c, y - 0.5 - c) - R)).toBeLessThan(1.0);
    // closed loop of about 2 pi R
    let len = 0;
    for (let i = 1; i < rings[0].length; i++) len += Math.hypot(rings[0][i][0] - rings[0][i - 1][0], rings[0][i][1] - rings[0][i - 1][1]);
    expect(len).toBeGreaterThan(2 * Math.PI * R * 0.95);
    expect(len).toBeLessThan(2 * Math.PI * R * 1.12);
    expect(regionOutline(reg, n, 4)).toEqual([]);
  });
});

describe("keys and sequences", () => {
  const base: FrameInputs = { epoch: 0, design: { geometry: { slots: 12 } }, mode: "load", iPeak: null, gammaDeg: 0, n: 320 };
  it("cache key changes with each input", () => {
    const k0 = frameKey(base, 0);
    const variants: [FrameInputs, number][] = [
      [{ ...base, epoch: 1 }, 0], [{ ...base, design: { geometry: { slots: 9 } } }, 0], [{ ...base, mode: "armature" }, 0],
      [{ ...base, iPeak: 12 }, 0], [{ ...base, gammaDeg: 10 }, 0], [{ ...base, n: 480 }, 0], [base, 1.5],
    ];
    const keys = new Set([k0, ...variants.map(([i, a]) => frameKey(i, a))]);
    expect(keys.size).toBe(variants.length + 1);
    expect(frameKey(base, 0)).toBe(k0);
  });
  it("open-circuit frames do not depend on current settings", () => {
    const o: FrameInputs = { ...base, mode: "open" };
    expect(baseKey({ ...o, iPeak: 5, gammaDeg: 20 })).toBe(baseKey(o));
  });
  it("sequence angles cover one electrical period without repeating the end", () => {
    const a = sequenceAngles(7, 24);
    expect(a).toHaveLength(24);
    expect(a[0]).toBe(0);
    expect(a[23]).toBeCloseTo((360 / 7) * (23 / 24), 9);
  });
  it("torque statistics", () => {
    const s = torqueStats([1.9, 2.1, 2.0, 2.0]);
    expect(s.mean).toBeCloseTo(2);
    expect(s.pp).toBeCloseTo(0.2);
    expect(s.ripplePct).toBeCloseTo(10);
    expect(torqueStats([0.01, -0.01]).ripplePct).toBeNull();
  });
});

describe("colour image", () => {
  it("lut endpoints and transparent outside", () => {
    const lut = colorLut(["#000000", "#ff8000", "#ffffff"]);
    expect(Array.from(lut.slice(0, 4))).toEqual([0, 0, 0, 255]);
    expect(Array.from(lut.slice(255 * 4))).toEqual([255, 255, 255, 255]);
    const d = decodeField(fakeField(2, (i, j) => ({ b: i === 1 && j === 1 ? 255 : 0, a: 0, r: i === 0 && j === 0 ? 255 : 1 })));
    const px = new Uint8ClampedArray(16);
    paintBmag(d, lut, px);
    expect(px[3]).toBe(0);
    expect(Array.from(px.slice(12))).toEqual([255, 255, 255, 255]);
    expect(Array.from(px.slice(4, 8))).toEqual([0, 0, 0, 255]);
  });
});

describe("rotor motion overlay", () => {
  it("places magnet k at angle + k pole pitches with the 3D view's gap polarity", async () => {
    const { rotorPoles } = await import("./femdata");
    const inner = rotorPoles({ poles: 14, inner: true, arcRatio: 0.8 }, 10);
    expect(inner).toHaveLength(14);
    expect(inner[0].center).toBeCloseTo((10 * Math.PI) / 180, 12);
    expect(inner[3].center - inner[2].center).toBeCloseTo((2 * Math.PI) / 14, 12);
    expect(inner[0].half).toBeCloseTo((0.8 * Math.PI) / 14, 12);
    expect(inner.map((p) => p.north).slice(0, 4)).toEqual([true, false, true, false]);
    const outer = rotorPoles({ poles: 14, inner: false, arcRatio: 1.2 }, 0);
    expect(outer.map((p) => p.north).slice(0, 2)).toEqual([false, true]);
    expect(outer[0].half).toBeCloseTo(Math.PI / 14, 12); // arc ratio is capped at a full pole
  });
  it("lap angle keeps turning across electrical periods and wraps at one revolution", async () => {
    const { lapAngle } = await import("./femdata");
    expect(lapAngle(7, 0, 12)).toBeCloseTo(12, 12);
    expect(lapAngle(7, 2, 12)).toBeCloseTo((2 * 360) / 7 + 12, 9);
    expect(lapAngle(7, 7, 12)).toBeCloseTo(12, 9); // p laps = one mechanical revolution
    expect(lapAngle(4, 3, 89.9999)).toBeCloseTo(359.9999, 6);
  });
});
