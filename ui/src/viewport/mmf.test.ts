import { describe, expect, it } from "vitest";
import { sampleWave, slotAmpereTurns, toothHarmonic, toothMmf, gapPolarity } from "./mmf";
import ev from "../../fixtures/evaluate.json";
import evDist from "../../fixtures/evaluate_distributed.json";
import evIn from "../../fixtures/evaluate_inrunner.json";
import wf from "../../fixtures/waveforms.json";
import type { Coil, Evaluation, Waveforms } from "../types";

const outr = ev as unknown as Evaluation;
const dist = evDist as unknown as Evaluation;
const inr = evIn as unknown as Evaluation;
const wave = wf as unknown as Waveforms;
const sine = (th: number) => ({ A: Math.cos(th), B: Math.cos(th - (2 * Math.PI) / 3), C: Math.cos(th + (2 * Math.PI) / 3) });
const amp = (c: [number, number]) => Math.hypot(c[0], c[1]);

describe("slot ampere-turns and tooth MMF", () => {
  it("slot currents and tooth MMFs sum to zero", () => {
    for (const e of [outr, dist, inr]) {
      const Q = e.winding.slots;
      for (const th of [0, 0.4, 1.3, 2.9]) {
        const S = slotAmpereTurns(e.winding.coils, Q, 10, sine(th));
        expect(Math.abs(S.reduce((a, b) => a + b, 0))).toBeLessThan(1e-9);
        const F = toothMmf(e.winding.coils, Q, 10, sine(th));
        expect(Math.abs(F.reduce((a, b) => a + b, 0))).toBeLessThan(1e-9);
        for (let t = 0; t < Q; t++) expect(F[t] - F[(t + Q - 1) % Q]).toBeCloseTo(-S[t], 9);
      }
    }
  });

  it("one positive coil with positive current drives flux toward the axis through its tooth", () => {
    const Q = 12, t = 4;
    const coil: Coil = { phase: "A", sign: 1, slot_in: t, slot_out: t + 1 };
    const F = toothMmf([coil], Q, 20, { A: 3, B: 0, C: 0 });
    const min = Math.min(...F);
    expect(F[t]).toBe(min);
    expect(F.filter((x) => x === min).length).toBe(1);
    expect(F[t] - F[t + 1]).toBeCloseTo(-60, 9); // N*I across the coil
    // seen from the gap that tooth is a north pole for an inner rotor, south for an outer rotor
    expect(gapPolarity(F[t], true)).toBeGreaterThan(0);
    expect(gapPolarity(F[t], false)).toBeLessThan(0);
    // reversing the coil sign or the current reverses it
    expect(toothMmf([{ ...coil, sign: -1 }], Q, 20, { A: 3, B: 0, C: 0 })[t]).toBeCloseTo(-F[t], 9);
  });

  it("12s14p: dominant low-order harmonics are 5 and 7, and order 7 travels in +theta with the rotor", () => {
    const e = outr, Q = 12, p = 7;
    const F0 = toothMmf(e.winding.coils, Q, 1, sine(0.3));
    const amps = Array.from({ length: 12 }, (_, i) => amp(toothHarmonic(F0, i + 1)));
    const best = amps.indexOf(Math.max(...amps)) + 1;
    expect([5, 7]).toContain(best);
    expect(amps[6]).toBeGreaterThan(2 * Math.max(amps[0], amps[1], amps[2], amps[3], amps[5]));
    // use the core's own currents versus rotor angle (sine drive)
    const period = 360 / p;
    const at = (alphaDeg: number) => {
      const i = { A: sampleWave(wave.phase_current_A[0], alphaDeg, period), B: sampleWave(wave.phase_current_A[1], alphaDeg, period), C: sampleWave(wave.phase_current_A[2], alphaDeg, period) };
      const [re, im] = toothHarmonic(toothMmf(e.winding.coils, Q, 1, i), p);
      return Math.atan2(im, re); // F ~ cos(p*theta + phi): the pattern sits at theta = -phi/p
    };
    const d = 2; // mechanical degrees
    let dphi = at(d) - at(0);
    dphi = Math.atan2(Math.sin(dphi), Math.cos(dphi));
    // pattern position -phi/p must advance by d degrees: dphi = -p*d
    expect((-dphi * 180) / Math.PI / p).toBeCloseTo(d, 1);
  });

  it("24s4p distributed: the fundamental has 2 pole pairs", () => {
    const F = toothMmf(dist.winding.coils, 24, 1, sine(0.7));
    const amps = Array.from({ length: 11 }, (_, i) => amp(toothHarmonic(F, i + 1)));
    expect(amps.indexOf(Math.max(...amps)) + 1).toBe(2);
    expect(amps[0]).toBeLessThan(1e-9);
  });

  it("stator poles lead the magnets by a quarter electrical period (torque in +theta)", () => {
    // Outer rotor, sine drive, gamma = 0. Magnet 0 (centred at alpha) is magnetised radially
    // outward in the core's field model, so in an outrunner its gap face is a SOUTH face. It is
    // pulled forward by a stator pole that also drives flux outward (a north pole seen from the
    // gap) sitting a quarter of a pole-pair pitch ahead of it.
    const e = outr, Q = 12, p = 7, period = 360 / p;
    for (const alphaDeg of [0, 3, 11, 20]) {
      const i = { A: sampleWave(wave.phase_current_A[0], alphaDeg, period), B: sampleWave(wave.phase_current_A[1], alphaDeg, period), C: sampleWave(wave.phase_current_A[2], alphaDeg, period) };
      const pol = toothMmf(e.winding.coils, Q, 1, i).map((f) => gapPolarity(f, false));
      const [re, im] = toothHarmonic(pol, p);
      // polarity ~ cos(p*(theta - theta_N)): stator north pole centred at theta_N
      const thetaN = (-Math.atan2(im, re) / p) * (180 / Math.PI);
      const lead = (((thetaN - alphaDeg) % period) + period) % period;
      expect(lead / period).toBeCloseTo(0.25, 1);
    }
  });
});

describe("sampleWave", () => {
  it("interpolates periodically", () => {
    const t = [0, 1, 2, 3];
    expect(sampleWave(t, 0, 4)).toBe(0);
    expect(sampleWave(t, 1.5, 4)).toBeCloseTo(1.5);
    expect(sampleWave(t, 3.5, 4)).toBeCloseTo(1.5); // wraps 3 -> 0
    expect(sampleWave(t, -0.5, 4)).toBeCloseTo(1.5);
    expect(sampleWave(t, 9, 4)).toBeCloseTo(1);
  });
});
