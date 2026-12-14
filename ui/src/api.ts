import type {
  BuildFiles, BuildPlanResult, OptResults, OptSchema, OptSpecInfo, OptStart, OptStatus, OptStudies, Catalog, ComboRow, FemField, Fem3dFrame, Fem3dProbe, Fem3dStatus, Design, EfficiencyMap, Evaluation, FieldResult, OperatingPoint, Waveforms,
} from "./types";
import { isPreview, previewCall } from "./preview";

export class ApiError extends Error {
  constructor(public kind: string, message: string) {
    super(message);
  }
}

export interface Envelope<T> { ok: boolean; data?: T; error?: { type: string; message: string } }

async function httpCall<T>(route: string, body: unknown, signal?: AbortSignal): Promise<Envelope<T>> {
  let res: Response;
  try {
    res = await fetch(`api/${route}`, body === undefined
      ? { signal }
      : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError("network", "Cannot reach the motorlab server. Start it with: python ui/server/serve.py");
  }
  try {
    return (await res.json()) as Envelope<T>;
  } catch {
    throw new ApiError("network", `Server returned an unreadable response (HTTP ${res.status}).`);
  }
}

async function call<T>(route: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const json = isPreview()
    ? await previewCall<T>(route, (body ?? {}) as Record<string, unknown>)
    : await httpCall<T>(route, body, signal);
  if (signal?.aborted) throw new DOMException("aborted", "AbortError");
  if (!json.ok) throw new ApiError(json.error?.type ?? "internal", json.error?.message ?? "unknown error");
  return json.data as T;
}

export const api = {
  catalog: (s?: AbortSignal) => call<Catalog>("catalog", undefined, s),
  evaluate: (design: Design, s?: AbortSignal) => call<Evaluation>("evaluate", { design }, s),
  waveforms: (design: Design, o: { speed_rpm?: number; i_peak?: number; mode?: "sine" | "six_step"; gamma_deg?: number; T_magnet?: number; n?: number } = {}, s?: AbortSignal) =>
    call<Waveforms>("waveforms", { design, ...o }, s),
  field: (design: Design, o: { rotor_angle_deg?: number; T_magnet?: number; n_theta?: number; n_r?: number; span?: "pole_pair" | "full" } = {}, s?: AbortSignal) =>
    call<FieldResult>("field", { design, ...o }, s),
  operatingPoint: (design: Design, o: { speed_rpm: number; torque_Nm?: number; i_q?: number; i_d?: number; thermal?: boolean }, s?: AbortSignal) =>
    call<OperatingPoint>("operating_point", { design, ...o }, s),
  efficiencyMap: (design: Design, o: { n_speed?: number; n_torque?: number; max_speed_rpm?: number } = {}, s?: AbortSignal) =>
    call<EfficiencyMap>("efficiency_map", { design, ...o }, s),
  femField: (design: Design, o: { rotor_angle_deg?: number; mode?: "open" | "load" | "armature"; i_peak?: number; gamma_deg?: number; n?: number } = {}, s?: AbortSignal) =>
    call<FemField>("fem_field", { design, ...o }, s),
  fem3dStart: (design: Design, o: { mode?: "open" | "load"; i_peak?: number; gamma_deg?: number; rotor_angle_deg?: number; overhang_mm?: number; quality?: "fast" | "fine"; compare?: boolean; frames?: number; lines?: boolean } = {}, s?: AbortSignal) =>
    call<{ job: string }>("fem3d_start", { design, ...o }, s),
  fem3dStatus: (job: string, s?: AbortSignal) => call<Fem3dStatus>("fem3d_status", { job }, s),
  fem3dFrame: (job: string, index: number, o: { cut_start_deg?: number; cut_deg?: number } = {}, s?: AbortSignal) =>
    call<Fem3dFrame>("fem3d_frame", { job, index, ...o }, s),
  fem3dProbe: (job: string, index: number, p: { x_mm: number; y_mm: number; z_mm: number }, s?: AbortSignal) =>
    call<Fem3dProbe>("fem3d_probe", { job, index, ...p }, s),
  fem3dExport: (job: string, index: number, s?: AbortSignal) =>
    call<{ url: string; name: string; bytes: number; cells: number; sector_fraction: number; half_length: boolean }>("fem3d_export", { job, index }, s),
  buildPlan: (design: Design, o: { naming?: "ABC" | "UVW" | "RST" } = {}, s?: AbortSignal) =>
    call<BuildPlanResult>("build_plan", { design, ...o }, s),
  buildFiles: (design: Design, o: { naming?: "ABC" | "UVW" | "RST" } = {}, s?: AbortSignal) =>
    call<BuildFiles>("build_files", { design, ...o }, s),
  optSchema: (s?: AbortSignal) => call<OptSchema>("opt_schema", undefined, s),
  optSpec: (requirements: Record<string, unknown>, s?: AbortSignal) => call<OptSpecInfo>("opt_spec", { requirements }, s),
  optStart: (requirements: Record<string, unknown>, o: { budget: number }, s?: AbortSignal) =>
    call<OptStart>("opt_start", { requirements, ...o }, s),
  optContinue: (study: string, o: { budget: number }, s?: AbortSignal) => call<{ run: string; state: string }>("opt_continue", { study, ...o }, s),
  optStatus: (study: string, s?: AbortSignal) => call<OptStatus>("opt_status", { study }, s),
  optResults: (study: string, o: { top?: number } = {}, s?: AbortSignal) => call<OptResults>("opt_results", { study, ...o }, s),
  optStudies: (s?: AbortSignal) => call<OptStudies>("opt_studies", undefined, s),
  combos: (o: { max_slots?: number; max_poles?: number; layers?: number; concentrated_only?: boolean } = {}, s?: AbortSignal) =>
    call<{ rows: ComboRow[] }>("combos", o, s),
};
