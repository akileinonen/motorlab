// Pure helpers that turn the build kit's nested plan dictionaries into
// readable label / value rows. No React in here, so it is unit-tested.

/** Unit carried by the end of a key, longest suffix first. */
const UNIT_SUFFIXES: [string, string][] = [
  ["_Vrms_per_1000rpm", "V rms per 1000 rpm"],
  ["_Hz_per_1000rpm", "Hz per 1000 rpm"],
  ["_rpm_per_V", "rpm/V"],
  ["_per_m_ohm", "Ω/m"],
  ["_per_K", "/K"],
  ["_mm2", "mm²"],
  ["_ohm", "Ω"],
  ["_deg", "°"],
  ["_mm", "mm"],
  ["_uH", "µH"],
  ["_mV", "mV"],
  ["_m", "m"],
  ["_g", "g"],
  ["_C", "°C"],
  ["_A", "A"],
  ["_V", "V"],
];

const WORDS: Record<string, string> = {
  awg: "AWG", emf: "EMF", kv: "Kv", bom: "BOM", id: "ID", cad: "CAD",
};

export function splitKey(key: string): { label: string; unit: string } {
  let base = key;
  let unit = "";
  for (const [suffix, u] of UNIT_SUFFIXES) {
    if (key.endsWith(suffix) && key.length > suffix.length) {
      base = key.slice(0, -suffix.length);
      unit = u;
      break;
    }
  }
  const words = base.split("_").filter(Boolean).map((w) => WORDS[w.toLowerCase()] ?? w);
  let label = words.join(" ");
  label = label.charAt(0).toUpperCase() + label.slice(1);
  return { label, unit };
}

/** Number with a sensible count of significant digits; integers stay whole. */
export function fmtNumber(v: number, digits = 3): string {
  if (!Number.isFinite(v)) return "–";
  if (v === 0) return "0";
  if (Number.isInteger(v) && Math.abs(v) < 1e6) return String(v);
  const a = Math.abs(v);
  if (a >= 1e6 || a < 1e-4) return v.toExponential(Math.max(digits - 1, 0));
  if (a >= 1000) return String(Math.round(v));
  return String(Number(v.toPrecision(digits)));
}

/** Resistance with a prefix a hand multimeter shows: mΩ below 1 Ω. */
export function fmtOhm(v: number | null | undefined, digits = 3): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  if (Math.abs(v) < 1) return `${fmtNumber(v * 1e3, digits)} mΩ`;
  return `${fmtNumber(v, digits)} Ω`;
}

export function fmtBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${fmtNumber(n / 1024, 3)} kB`;
  return `${fmtNumber(n / 1024 / 1024, 3)} MB`;
}

export function fmtScalar(v: unknown, unit = "", digits = 3): string {
  if (v === null || v === undefined) return "–";
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (typeof v === "number") {
    if (unit === "Ω") return fmtOhm(v, digits);
    return unit ? `${fmtNumber(v, digits)} ${unit}` : fmtNumber(v, digits);
  }
  if (typeof v === "string") return v;
  if (Array.isArray(v)) return v.map((x) => fmtScalar(x, "", digits)).join(", ");
  return JSON.stringify(v);
}

export interface Row { key: string; label: string; value: string; unit: string }

/** Flatten a dictionary into rows. Nested dictionaries get a "Parent: child"
 *  label; a nested dictionary whose values are all scalars and whose parent
 *  key carries a unit (e.g. line_to_line_ohm: {A-B: ..}) inherits that unit. */
export function toRows(obj: Record<string, unknown> | null | undefined, opts: { skip?: string[]; digits?: number } = {}): Row[] {
  const rows: Row[] = [];
  if (!obj) return rows;
  const skip = new Set(opts.skip ?? []);
  const walk = (o: Record<string, unknown>, prefix: string, keyPrefix: string, inheritedUnit: string) => {
    for (const [k, v] of Object.entries(o)) {
      const fullKey = keyPrefix ? `${keyPrefix}.${k}` : k;
      if (skip.has(fullKey) || skip.has(k)) continue;
      const { label, unit } = inheritedUnit ? { label: k, unit: inheritedUnit } : splitKey(k);
      const shown = prefix ? `${prefix}: ${label}` : label;
      if (v !== null && typeof v === "object" && !Array.isArray(v)) {
        walk(v as Record<string, unknown>, shown, fullKey, unit);
      } else {
        rows.push({ key: fullKey, label: shown, value: fmtScalar(v, unit, opts.digits), unit });
      }
    }
  };
  walk(obj, "", "", "");
  return rows;
}

/** RFC 4180 CSV. */
export function toCsv(header: string[], rows: (string | number | null | undefined)[][]): string {
  const cell = (v: string | number | null | undefined) => {
    const s = v === null || v === undefined ? "" : String(v);
    return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [header, ...rows].map((r) => r.map(cell).join(",")).join("\r\n") + "\r\n";
}

export type FileGroup = "Guide" | "Diagrams" | "Bill of materials" | "Data" | "CAD for cutting (DXF)" | "CAD solids (STEP)" | "3D printing (STL)" | "Other";
export const GROUP_ORDER: FileGroup[] = ["Guide", "Diagrams", "Bill of materials", "Data", "CAD for cutting (DXF)", "CAD solids (STEP)", "3D printing (STL)", "Other"];

export function fileGroup(path: string): FileGroup {
  const ext = path.slice(path.lastIndexOf(".") + 1).toLowerCase();
  switch (ext) {
    case "html": case "md": return "Guide";
    case "svg": return "Diagrams";
    case "csv": return "Bill of materials";
    case "json": return "Data";
    case "dxf": return "CAD for cutting (DXF)";
    case "step": case "stp": return "CAD solids (STEP)";
    case "stl": return "3D printing (STL)";
    default: return "Other";
  }
}

export function groupFiles<T extends { path: string }>(files: T[]): { group: FileGroup; files: T[] }[] {
  return GROUP_ORDER
    .map((group) => ({ group, files: files.filter((f) => fileGroup(f.path) === group) }))
    .filter((g) => g.files.length > 0);
}

export const fileTestId = (path: string) => `build-file-${path.replace(/\//g, "-")}`;

/** Status of a slot-fill level from the build kit (0 easy .. 4 will not fit). */
export function fillStatus(level: number): { level: "good" | "warning" | "serious" | "critical"; word: string } {
  if (level <= 1) return { level: "good", word: level <= 0 ? "easy" : "comfortable" };
  if (level === 2) return { level: "warning", word: "tight" };
  if (level === 3) return { level: "serious", word: "very tight" };
  return { level: "critical", word: "will not fit by hand" };
}

/** Key under which the tick-off state of the build steps is stored. */
export function checklistKey(scheme: unknown, turns: unknown, naming: string, paths: unknown, connection: unknown): string {
  return `motorlab.build.steps.v1|${String(scheme)}|${String(turns)}|${naming}|${String(paths)}|${String(connection)}`;
}
