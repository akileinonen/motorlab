import { describe, expect, it } from "vitest";
import { arcFlux, ringAt, sampleRing, shiftPeriodic, toothSeries, type Ring } from "./periodic";

const N = 361;
const sine = (k = 1, phase = 0) => Array.from({ length: N }, (_, j) => Math.sin((2 * Math.PI * k * j) / (N - 1) + phase));

describe("periodic shifting", () => {
  it("a non-integer shift reproduces the shifted sine to 1e-3", () => {
    const y = sine();
    const s = 17.37;
    const out = shiftPeriodic(y, s);
    for (let j = 0; j < N; j++) expect(out[j]).toBeCloseTo(Math.sin((2 * Math.PI * (j - s)) / (N - 1)), 3);
  });
  it("shifting by one period is the identity", () => {
    const y = sine(3, 0.4);
    const out = shiftPeriodic(y, N - 1);
    for (let j = 0; j < N; j++) expect(out[j]).toBeCloseTo(y[j], 12);
    const back = shiftPeriodic(shiftPeriodic(y, 12.5), -12.5);
    for (let j = 0; j < N; j++) expect(Math.abs(back[j] - y[j])).toBeLessThan(2e-3); // two linear interpolations of a 3rd harmonic
  });
  it("sampleRing wraps on both sides", () => {
    const y = sine();
    expect(sampleRing(y, -1)).toBeCloseTo(y[N - 2], 12);
    expect(sampleRing(y, N)).toBeCloseTo(y[1], 12);
    expect(sampleRing(y, 0.5)).toBeCloseTo((y[0] + y[1]) / 2, 12);
  });
});

describe("tooth flux", () => {
  // B(theta) = B cos(p theta) sampled over one pole pair starting at -180/p degrees
  const p = 7, B = 0.9, R = 0.025, L = 0.02, Q = 12;
  const period = 360 / p;
  const ring: Ring = { y: Array.from({ length: N }, (_, j) => B * Math.cos((p * Math.PI / 180) * (-period / 2 + (j * period) / (N - 1)))), x0: -period / 2, period };
  const pitch = 360 / Q;
  it("matches 2 B R L sin(p pitch / 2) / p for a window centred on the pole", () => {
    const exact = (2 * B * R * L * Math.sin((p * pitch * Math.PI) / 360)) / p;
    expect(arcFlux(ring, -pitch / 2, pitch / 2, R, L)).toBeCloseTo(exact, 8);
    expect(Math.abs(arcFlux(ring, -pitch / 2, pitch / 2, R, L) / exact - 1)).toBeLessThan(1e-3);
  });
  it("ringAt is periodic and peaks at the pole centre", () => {
    expect(ringAt(ring, 0)).toBeCloseTo(B, 6);
    expect(ringAt(ring, period)).toBeCloseTo(B, 6);
    expect(ringAt(ring, period / 2)).toBeCloseTo(-B, 6);
  });
  it("a tooth sees peak flux when a north pole is centred on it", () => {
    const a = 0, b = pitch; // tooth 1 lies between slot 1 (0 deg) and slot 2
    const alphas = Array.from({ length: 181 }, (_, k) => (k * period) / 180);
    const t = toothSeries(ring, 0, alphas, a, b, R, L);
    const kMax = t.flux.indexOf(Math.max(...t.flux));
    expect(Math.abs(alphas[kMax] - pitch / 2)).toBeLessThan(period / 180); // rotor north at the tooth centre
    expect(t.B[kMax]).toBeCloseTo(B, 2);
    // flux follows the closed form R L B (2/p) sin(p pitch/2) cos(p (centre - alpha))
    const amp = (2 * B * R * L * Math.sin((p * pitch * Math.PI) / 360)) / p;
    for (let k = 0; k < alphas.length; k += 15) {
      expect(t.flux[k]).toBeCloseTo(amp * Math.cos((p * Math.PI / 180) * (pitch / 2 - alphas[k])), 7);
    }
  });
});
