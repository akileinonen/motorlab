// Pure helpers for animating a field that is a rigid, periodic pattern.
// Convention: an array `y` of n samples covers exactly one period with the
// end point repeated (y[n-1] === y[0] up to rounding), i.e. the period is
// n - 1 samples. This is what numpy.linspace(a, a + period, n) produces.

const mod = (a: number, m: number) => ((a % m) + m) % m;

/** Value at fractional sample index f, periodic, linear interpolation. */
export function sampleRing(y: ArrayLike<number>, f: number): number {
  const m = y.length - 1;
  if (m <= 0) return y.length ? y[0] : NaN;
  const g = mod(f, m);
  const j = Math.min(m - 1, Math.floor(g));
  const v = g - j;
  return y[j] * (1 - v) + y[j + 1] * v;
}

/** The pattern moved forward by `shift` samples: out[j] = y(j - shift). */
export function shiftPeriodic(y: ArrayLike<number>, shift: number): number[] {
  const n = y.length;
  const out = new Array<number>(n);
  for (let j = 0; j < n; j++) out[j] = sampleRing(y, j - shift);
  return out;
}

/** A function of angle (degrees) sampled on [x0, x0 + period] with n points. */
export interface Ring { y: ArrayLike<number>; x0: number; period: number }

/** Value of the sampled periodic function at angle x (same unit as x0 / period). */
export function ringAt(r: Ring, x: number): number {
  return sampleRing(r.y, ((x - r.x0) / r.period) * (r.y.length - 1));
}

/** Integral of the ring over [a, b] (degrees), returned in value x radians.
 *  Composite trapezoid on a grid at least as fine as the samples. */
export function ringIntegralRad(r: Ring, a: number, b: number): number {
  const dx = r.period / (r.y.length - 1);
  const steps = Math.max(8, Math.ceil(Math.abs(b - a) / dx) * 2);
  const h = (b - a) / steps;
  let s = 0.5 * (ringAt(r, a) + ringAt(r, b));
  for (let k = 1; k < steps; k++) s += ringAt(r, a + k * h);
  return s * h * (Math.PI / 180);
}

/** Flux [Wb] through the stator surface between angles a and b (degrees) of a
 *  radial flux density ring [T] at radius R [m] over the stack length L [m]:
 *  Phi = R L * integral B_r dtheta. */
export function arcFlux(r: Ring, a: number, b: number, R: number, L: number): number {
  return R * L * ringIntegralRad(r, a, b);
}

/** What a fixed stator window sees while the rotor turns. `pattern` is the
 *  field in the stator frame for the rotor at `rotorAt` degrees; for the rotor
 *  at alpha it is pattern(theta - (alpha - rotorAt)). Returns the flux density
 *  at the window center and the flux through the window for each alpha. */
export function toothSeries(pattern: Ring, rotorAt: number, alphas: number[], a: number, b: number, R: number, L: number) {
  const center = (a + b) / 2;
  const B: number[] = [], flux: number[] = [];
  for (const al of alphas) {
    const d = al - rotorAt;
    B.push(ringAt(pattern, center - d));
    flux.push(arcFlux(pattern, a - d, b - d, R, L));
  }
  return { B, flux };
}
