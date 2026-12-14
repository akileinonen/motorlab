// Pure helpers of the "Design for me" tab: labels and units for requirement
// fields and optimizer metrics, form -> requirements, and the prompt for an
// AI assistant. No physics: values are only scaled for display.
import type { OptCandidate, OptSchema, OptSchemaProp } from "../types";

export interface FieldInfo { label: string; unit?: string }

const FIELD: Record<string, FieldInfo> = {
  torque_Nm: { label: "Continuous torque", unit: "N·m" },
  speed_rpm: { label: "Rated speed", unit: "rpm" },
  v_dc: { label: "Battery / supply voltage", unit: "V" },
  max_outer_diameter_mm: { label: "Outer diameter", unit: "mm" },
  max_stack_length_mm: { label: "Longest stack", unit: "mm" },
  rotor_type: { label: "Rotor" },
  skill: { label: "Winding skill" },
  slots: { label: "Stator slots" },
  poles: { label: "Magnet poles" },
  i_max_A: { label: "Controller peak current", unit: "A" },
  peak_torque_Nm: { label: "Short-time peak torque", unit: "N·m" },
  target_kv_rpm_per_V: { label: "Target Kv", unit: "rpm/V" },
  max_mass_kg: { label: "Mass limit", unit: "kg" },
  max_material_cost: { label: "Material cost limit" },
  min_bore_diameter_mm: { label: "Smallest stator bore", unit: "mm" },
  ambient_C: { label: "Ambient temperature", unit: "°C" },
  h_conv_W_per_m2K: { label: "Cooling (heat transfer)", unit: "W/m²K" },
  T_winding_max_C: { label: "Winding temperature limit", unit: "°C" },
  magnet: { label: "Magnet grade" },
  steel: { label: "Lamination steel" },
  control: { label: "Controller type" },
};

const ENUM_LABEL: Record<string, string> = {
  outer: "Outrunner (outer rotor)", inner: "Inrunner (inner rotor)", sine: "Sine (FOC)", six_step: "Six-step (BLDC)",
  beginner: "Beginner", experienced: "Experienced",
};
export const enumLabel = (v: string): string => ENUM_LABEL[v] ?? v;

const UNIT_SUFFIX: [RegExp, string][] = [
  [/_Nm$/, "N·m"], [/_rpm$/, "rpm"], [/_mm$/, "mm"], [/_kg$/, "kg"], [/_A$/, "A"], [/_C$/, "°C"], [/_W$/, "W"], [/_T$/, "T"], [/_L$/, "L"], [/_pct$/, "%"], [/_m$/, "m"],
];

/** "max_outer_diameter_mm" -> label "Max outer diameter", unit "mm". */
export function humanize(key: string): FieldInfo {
  let k = key, unit: string | undefined;
  for (const [re, u] of UNIT_SUFFIX) if (re.test(k)) { k = k.replace(re, ""); unit = u; break; }
  const words = k.replace(/_/g, " ").trim();
  return { label: words.charAt(0).toUpperCase() + words.slice(1), unit };
}
export const fieldInfo = (key: string): FieldInfo => FIELD[key] ?? humanize(key);

export const MAIN_FIELDS = ["torque_Nm", "speed_rpm", "v_dc", "max_outer_diameter_mm", "max_stack_length_mm", "rotor_type", "skill"];
const HIDDEN_FIELDS = new Set(["name", "objectives"]);

/** Field keys in display order: the main ones, then every other schema field. */
export function fieldGroups(schema: OptSchema["schema"]): { main: string[]; more: string[] } {
  const keys = Object.keys(schema.properties).filter((k) => !HIDDEN_FIELDS.has(k));
  const main = [...new Set([...schema.required, ...MAIN_FIELDS])].filter((k) => keys.includes(k));
  return { main, more: keys.filter((k) => !main.includes(k)) };
}

const typeOf = (p: OptSchemaProp): string => (Array.isArray(p.type) ? p.type[0] : p.type) ?? "string";
export const isNumeric = (p: OptSchemaProp): boolean => typeOf(p) === "number" || typeOf(p) === "integer";

export type FormValues = Record<string, string>;

/** Start values of the form: the server's example, as text. */
export function formFromExample(example: Record<string, unknown>): { values: FormValues; objectives: string[] } {
  const values: FormValues = {};
  for (const [k, v] of Object.entries(example)) if (k !== "objectives" && v !== null && v !== undefined) values[k] = String(v);
  const obj = Array.isArray(example.objectives) ? example.objectives.filter((o): o is string => typeof o === "string") : [];
  return { values, objectives: obj.length ? obj : ["efficiency", "mass"] };
}

export interface Requirements { requirements: Record<string, unknown>; errors: Record<string, string> }

/** Form text -> requirements for the optimizer. Empty optional fields are left out so the core's defaults apply. */
export function toRequirements(schema: OptSchema["schema"], values: FormValues, objectives: string[]): Requirements {
  const requirements: Record<string, unknown> = {};
  const errors: Record<string, string> = {};
  for (const [key, prop] of Object.entries(schema.properties)) {
    if (HIDDEN_FIELDS.has(key)) continue;
    const raw = (values[key] ?? "").trim();
    const required = schema.required.includes(key);
    if (raw === "") {
      if (required) errors[key] = "Needed";
      continue;
    }
    if (isNumeric(prop)) {
      const v = Number(raw.replace(",", "."));
      if (!Number.isFinite(v)) errors[key] = "Not a number";
      else if (prop.exclusiveMinimum !== undefined && v <= prop.exclusiveMinimum) errors[key] = prop.exclusiveMinimum === 0 ? "Must be above zero" : `Must be above ${prop.exclusiveMinimum}`;
      else if (typeOf(prop) === "integer" && !Number.isInteger(v)) errors[key] = "Whole number";
      else requirements[key] = v;
    } else if (prop.enum && !prop.enum.includes(raw)) errors[key] = "Pick one of the options";
    else requirements[key] = raw;
  }
  if (objectives.length < 1 || objectives.length > 3) errors.objectives = "Pick one to three goals";
  else requirements.objectives = [...objectives];
  return { requirements, errors };
}

// ---- metrics ------------------------------------------------------------------
interface MetricInfo { label: string; unit: string; scale?: number; digits?: number }
const METRIC: Record<string, MetricInfo> = {
  op_efficiency: { label: "Efficiency", unit: "%", scale: 100, digits: 1 },
  mass_active_total_kg: { label: "Active mass", unit: "g", scale: 1000, digits: 0 },
  material_cost: { label: "Material cost", unit: "", digits: 2 },
  torque_ripple_pct: { label: "Torque ripple", unit: "%", digits: 1 },
  cogging_torque_peak_Nm: { label: "Cogging torque", unit: "mN·m", scale: 1000, digits: 1 },
  continuous_torque_Nm: { label: "Continuous torque", unit: "N·m", digits: 2 },
  peak_torque_Nm: { label: "Peak torque", unit: "N·m", digits: 2 },
  torque_density_Nm_per_kg: { label: "Torque density", unit: "N·m/kg", digits: 2 },
  active_volume_L: { label: "Active volume", unit: "L", digits: 3 },
  total_turns_wound: { label: "Turns to wind", unit: "", digits: 0 },
  op_loss_total_W: { label: "Total loss", unit: "W", digits: 1 },
  turns_per_coil: { label: "Turns per coil", unit: "", digits: 0 },
  strands: { label: "Wires in hand", unit: "", digits: 0 },
  wire_diameter_mm: { label: "Wire diameter", unit: "mm", digits: 2 },
  insulated_fill: { label: "Slot fill", unit: "%", scale: 100, digits: 0 },
  kv_rpm_per_V: { label: "Kv", unit: "rpm/V", digits: 1 },
  op_T_winding_C: { label: "Winding temperature", unit: "°C", digits: 0 },
  outer_diameter_mm: { label: "Outer diameter", unit: "mm", digits: 1 },
  demag_margin_T: { label: "Demagnetization margin", unit: "T", digits: 2 },
  B_tooth_T: { label: "Tooth flux density", unit: "T", digits: 2 },
  wire_length_m: { label: "Wire length", unit: "m", digits: 1 },
};

export function metricInfo(key: string): MetricInfo {
  if (METRIC[key]) return METRIC[key];
  const h = humanize(key.replace(/^op_/, ""));
  return { label: h.label, unit: h.unit ?? "" };
}

/** Value of a metric in its display unit (efficiency 0.75 -> 75). */
export function metricDisplay(key: string, v: number | null | undefined): number | null {
  if (v === null || v === undefined || !Number.isFinite(v)) return null;
  return v * (metricInfo(key).scale ?? 1);
}

export function fmtNum(v: number | null, digits?: number): string {
  if (v === null || !Number.isFinite(v)) return "–";
  if (digits !== undefined) return v.toFixed(digits);
  const a = Math.abs(v);
  return a >= 100 ? v.toFixed(0) : a >= 10 ? v.toFixed(1) : a >= 1 ? v.toFixed(2) : v.toPrecision(2);
}

export function fmtMetric(key: string, v: number | null | undefined, withUnit = true): string {
  const d = metricDisplay(key, v);
  if (d === null) return "–";
  const info = metricInfo(key);
  const text = fmtNum(d, info.digits);
  return withUnit && info.unit ? `${text} ${info.unit}` : text;
}

export const metricHeader = (key: string): string => {
  const i = metricInfo(key);
  return i.unit ? `${i.label} [${i.unit}]` : i.label;
};

/** The constraints closest to their limit first; violated ones before all. */
export function tightest(c: OptCandidate, n = 3) {
  return [...c.constraints]
    .sort((a, b) => Number(a.satisfied) - Number(b.satisfied) || (a.normalised_margin ?? Infinity) - (b.normalised_margin ?? Infinity))
    .slice(0, n);
}

export function fmtDuration(s: number | null | undefined): string {
  if (s === null || s === undefined || !Number.isFinite(s) || s < 0) return "";
  const r = Math.round(s);
  return r < 60 ? `${r} s` : `${Math.floor(r / 60)} min ${String(r % 60).padStart(2, "0")} s`;
}

/** Time left from the pace so far; null until there is something to extrapolate from. */
export function remaining(nEvals: number, budget: number, elapsed: number | null | undefined): number | null {
  if (!elapsed || nEvals < 5 || budget <= nEvals) return null;
  return (elapsed / nEvals) * (budget - nEvals);
}

/** A prompt the user can paste into an assistant that has the motorlab MCP tools. */
export function assistantPrompt(req: Record<string, unknown>, budget: number): string {
  return [
    "Use the motorlab tools to design a motor I can wind by hand.",
    `Requirements: ${JSON.stringify(req)}`,
    "Steps: call spec_from_requirements and tell me its notes and assumptions; run validate_spec with n_samples 60 to see that the problem is feasible;",
    `create_study, then run it in the background with a budget of ${budget} and poll status until it is done;`,
    "then show me the best-compromise candidate and two alternatives from results, with what limits each one, and recommend one.",
  ].join("\n");
}

/** The optimizer's one-sentence rationale without its leading list of raw objective values (the table shows those). */
export function rationaleText(r: string): string {
  const rest = r.includes("; ") ? r.slice(r.indexOf("; ") + 2) : r;
  return rest.charAt(0).toUpperCase() + rest.slice(1);
}
