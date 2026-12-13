// Stator (armature) air-gap MMF per tooth from the instantaneous coil currents.
// Pure maths, no three.js. Conventions are the core's: the stator is viewed
// from +z with angles counter-clockwise; slot s is centred at 2*pi*s/Q; tooth
// t sits between slot t and slot t+1; a coil with sign +1 carries positive
// phase current toward +z in slot_in and toward -z in slot_out.
import type { Coil, PhaseName } from "../types";

export type PhaseCurrents = Record<PhaseName, number>;

/** Net ampere-turns toward +z in each slot. `turns` = turns per coil; `currents`
 *  are the currents in one coil of each phase (phase current / parallel paths). */
export function slotAmpereTurns(coils: readonly Coil[], Q: number, turns: number, currents: PhaseCurrents): number[] {
  const S = new Array<number>(Q).fill(0);
  for (const c of coils) {
    const at = c.sign * turns * currents[c.phase];
    S[((c.slot_in % Q) + Q) % Q] += at;
    S[((c.slot_out % Q) + Q) % Q] -= at;
  }
  return S;
}

/** Radial MMF of each tooth, positive = flux driven outward (away from the axis).
 *
 *  Ampere's law on a loop that crosses the gap at tooth t-1 and returns at
 *  tooth t (iron infinitely permeable) encloses slot t. A +z current makes a
 *  counter-clockwise field, which points inward on its +theta side, so
 *      F_t - F_{t-1} = -S_t .
 *  The mean is removed because the total flux through the gap is zero. */
export function toothMmf(coils: readonly Coil[], Q: number, turns: number, currents: PhaseCurrents): number[] {
  const S = slotAmpereTurns(coils, Q, turns, currents);
  const F = new Array<number>(Q).fill(0);
  let acc = 0, sum = 0;
  for (let t = 0; t < Q; t++) {
    acc -= S[t];
    F[t] = acc;
    sum += acc;
  }
  const mean = sum / Q;
  for (let t = 0; t < Q; t++) F[t] -= mean;
  return F;
}

/** Complex amplitude of spatial order nu of a per-tooth pattern sampled at the tooth centres:
 *  F(theta) ~ |c| cos(nu*theta + arg c). Returns [re, im]. */
export function toothHarmonic(F: readonly number[], nu: number): [number, number] {
  const Q = F.length;
  let re = 0, im = 0;
  for (let t = 0; t < Q; t++) {
    const a = (nu * 2 * Math.PI * (t + 0.5)) / Q;
    re += F[t] * Math.cos(a);
    im -= F[t] * Math.sin(a);
  }
  return [(2 * re) / Q, (2 * im) / Q];
}

/** Periodic linear interpolation in a table that covers [0, period) uniformly. */
export function sampleWave(table: readonly number[], x: number, period: number): number {
  const n = table.length;
  if (!n) return 0;
  const u = ((((x / period) % 1) + 1) % 1) * n;
  const i = Math.floor(u) % n, f = u - Math.floor(u);
  return table[i] * (1 - f) + table[(i + 1) % n] * f;
}

/** Tooth polarity as seen from the air gap: > 0 = flux leaves the tooth into the gap (north). */
export const gapPolarity = (F: number, innerRotor: boolean) => (innerRotor ? -F : F);
