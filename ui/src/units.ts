// Display helpers. The design is stored in SI; people read millimeters.
export const mm = (m: number) => m * 1e3;
export const fromMm = (v: number) => v / 1e3;

/** Compact number with a sensible count of significant digits. */
export function fmt(v: number | null | undefined, digits = 3): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e5 || a < 1e-3) return v.toExponential(Math.max(digits - 1, 0));
  if (a >= 1000) return Math.round(v).toLocaleString("en-US");
  return Number(v.toPrecision(digits)).toString();
}

/** Value with an SI prefix, e.g. si(0.00032, "H") -> "320 µH". */
export function si(v: number | null | undefined, unit: string, digits = 3): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  if (v === 0) return `0 ${unit}`;
  const steps: [number, string][] = [[1e6, "M"], [1e3, "k"], [1, ""], [1e-3, "m"], [1e-6, "µ"], [1e-9, "n"]];
  const a = Math.abs(v);
  const [f, p] = steps.find(([f]) => a >= f) ?? steps[steps.length - 1];
  return `${Number((v / f).toPrecision(digits))} ${p}${unit}`;
}

export const pct = (v: number | null | undefined, digits = 1) =>
  v === null || v === undefined || !Number.isFinite(v) ? "–" : `${(100 * v).toFixed(digits)} %`;
