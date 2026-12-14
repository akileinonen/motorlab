// Single application store. Panels read and write the design here; the store
// debounces a call to /api/evaluate after every change and keeps the last
// good evaluation so the views never go blank while a value is being typed.
import { create } from "zustand";
import { api, ApiError } from "./api";
import { onPreviewChange, previewMode, type PreviewMode } from "./preview";
import type { Catalog, Design, Drive, Evaluation, Geometry, PhaseName, Thermal, WindingSpec } from "./types";

export type Selection =
  | { kind: "coil"; index: number }
  | { kind: "slot"; index: number }
  | { kind: "tooth"; index: number }
  | { kind: "magnet"; index: number }
  | { kind: "phase"; phase: PhaseName }
  | null;

export interface ViewOptions {
  showStator: boolean;
  showRotor: boolean; // rotor back iron
  showMagnets: boolean;
  showCoils: boolean;
  showLabels: boolean; // slot / tooth numbers
  showAxes: boolean;
  phaseVisible: Record<PhaseName, boolean>;
  colorBy: "phase" | "direction"; // coil coloring
  explode: number; // 0..1 axial separation of rotor and stator
  sectionCut: boolean; // cut the model in half to show the cross-section
  rotorAngleDeg: number; // mechanical
  spin: boolean; // animate the rotor
  energize: boolean; // while showing/animating: drive the coils with phase currents, show the stator field
  animSpeed: number; // animation speed multiplier (1 = default)
  camera: "iso" | "front" | "side"; // preset requested by the toolbar
  cameraNonce: number; // bump to re-apply the preset
}

export type ResultsTab = "summary" | "winding" | "emf" | "torque" | "field" | "fem" | "fem3d" | "efficiency" | "operating" | "build" | "designer";
export type EvalStatus = "idle" | "loading" | "ok" | "error";

interface State {
  catalog: Catalog | null;
  serverError: string | null; // the server cannot be reached at all
  design: Design | null;
  /** Last successful evaluation. May lag behind `design` (see `stale`). */
  evaluation: Evaluation | null;
  evalStatus: EvalStatus;
  /** Message from the core when the current design is invalid. */
  evalError: string | null;
  /** True while `evaluation` belongs to an older design than `design`. */
  stale: boolean;
  view: ViewOptions;
  selection: Selection;
  hover: Selection;
  tab: ResultsTab;
  theme: "dark" | "light";
  past: Design[];
  future: Design[];
  /** Web preview only: where the numbers come from (see preview.ts). */
  /** Which pane fills the window, if any. */
  maximized: null | "view" | "results";
  setMaximized(m: null | "view" | "results"): void;
  /** Try the server again now (after an outage). */
  retry(): void;
  /** A result request could not reach the server: show the outage and keep retrying. */
  reportServerDown(message: string): void;
  previewMode: PreviewMode;
  /** Bumped when the backend changes, so cached results are fetched again. */
  backendEpoch: number;

  init(): Promise<void>;
  setDesign(d: Design, opts?: { history?: boolean }): void;
  patchGeometry(p: Partial<Geometry>): void;
  patchWinding(p: Partial<WindingSpec>): void;
  patchDrive(p: Partial<Drive>): void;
  patchThermal(p: Partial<Thermal>): void;
  patchDesign(p: Partial<Pick<Design, "magnet" | "steel" | "rotor_steel">>): void;
  undo(): void;
  redo(): void;
  setView(p: Partial<ViewOptions>): void;
  setSelection(s: Selection): void;
  setHover(s: Selection): void;
  setTab(t: ResultsTab): void;
  setTheme(t: "dark" | "light"): void;
}

const LS_DESIGN = "motorlab.design.v1";
const LS_THEME = "motorlab.theme";

export const defaultView: ViewOptions = {
  showStator: true, showRotor: true, showMagnets: true, showCoils: true, showLabels: true, showAxes: false,
  phaseVisible: { A: true, B: true, C: true }, colorBy: "phase",
  explode: 0, sectionCut: false, rotorAngleDeg: 0, spin: false, energize: true, animSpeed: 1, camera: "iso", cameraNonce: 0,
};

let timer: ReturnType<typeof setTimeout> | undefined;
let inflight: AbortController | undefined;
let seq = 0;
let retryTimer: ReturnType<typeof setTimeout> | undefined;
const RETRY_MS = 3000;
let subscribed = false;

function loadSaved(): Design | null {
  try {
    const s = localStorage.getItem(LS_DESIGN);
    const d = s ? (JSON.parse(s) as Design) : null;
    return d && d.geometry && d.winding ? d : null;
  } catch {
    return null;
  }
}

/** Fill fields that a saved or imported design lacks from the defaults. */
export function completeDesign(d: Partial<Design>, base: Design): Design {
  // only the fields the server knows: a file from another version must not make the design invalid for good
  const known = <T extends object>(ref: T, src: unknown): T => {
    const out = { ...ref } as Record<string, unknown>;
    if (src && typeof src === "object") for (const k of Object.keys(ref)) if (k in (src as object)) out[k] = (src as Record<string, unknown>)[k];
    return out as T;
  };
  const str = (v: unknown, fallback: string) => (typeof v === "string" && v ? v : fallback);
  return {
    machine_type: "spm",
    geometry: known(base.geometry, d.geometry),
    winding: known(base.winding, d.winding),
    magnet: str(d.magnet, base.magnet),
    steel: str(d.steel, base.steel),
    rotor_steel: str(d.rotor_steel, base.rotor_steel),
    drive: known(base.drive, d.drive),
    thermal: known(base.thermal, d.thermal),
    ...(d.rotor && typeof d.rotor === "object" ? { rotor: d.rotor } : {}),
  };
}

export const useStore = create<State>((set, get) => {
  function schedule(delay = 180) {
    clearTimeout(timer);
    set({ stale: true });
    timer = setTimeout(run, delay);
  }

  async function run() {
    const design = get().design;
    if (!design) return;
    inflight?.abort();
    const ctl = (inflight = new AbortController());
    const my = ++seq;
    if (!get().serverError) set({ evalStatus: "loading" });
    try {
      const evaluation = await api.evaluate(design, ctl.signal);
      if (my !== seq) return;
      // back after an outage: results fetched meanwhile failed, so fetch them again
      const back = get().serverError !== null;
      set({ evaluation, evalStatus: "ok", evalError: null, stale: false, serverError: null,
        backendEpoch: get().backendEpoch + (back ? 1 : 0) });
    } catch (e) {
      if ((e as Error).name === "AbortError" || my !== seq) return;
      if (e instanceof ApiError && e.kind === "network") {
        set({ evalStatus: "error", serverError: e.message });
        clearTimeout(retryTimer);
        retryTimer = setTimeout(run, RETRY_MS); // keep trying quietly until the server is back
      }
      else set({ evalStatus: "error", evalError: (e as Error).message, serverError: null });
    }
  }

  function commit(next: Design, history = true) {
    const cur = get().design;
    try {
      localStorage.setItem(LS_DESIGN, JSON.stringify(next));
    } catch { /* private mode */ }
    set({
      design: next,
      past: history && cur ? [...get().past.slice(-99), cur] : get().past,
      future: history ? [] : get().future,
    });
    schedule();
  }

  return {
    catalog: null, serverError: null, design: null, evaluation: null, evalStatus: "idle",
    evalError: null, stale: false, view: defaultView, selection: null, hover: null, tab: "summary",
    theme: (typeof localStorage !== "undefined" && (localStorage.getItem(LS_THEME) as "dark" | "light")) || "dark",
    past: [], future: [], previewMode: previewMode(), backendEpoch: 0, maximized: null,
    setMaximized: (maximized) => set({ maximized }),
    retry() { clearTimeout(retryTimer); if (get().design) void run(); else void get().init(); },
    reportServerDown(message) {
      if (get().serverError) return;
      set({ serverError: message });
      clearTimeout(retryTimer);
      retryTimer = setTimeout(run, RETRY_MS);
    },

    async init() {
      if (!subscribed) subscribed = true, onPreviewChange(() => {
        const was = get().previewMode;
        set({ previewMode: previewMode() });
        if (previewMode() === "live" && was !== "live") { set({ backendEpoch: get().backendEpoch + 1 }); schedule(0); }
      });
      try {
        const catalog = await api.catalog();
        const saved = loadSaved();
        const design = saved ? completeDesign(saved, catalog.default_design) : catalog.default_design;
        set({ catalog, design, serverError: null });
        schedule(0);
      } catch (e) {
        set({ serverError: (e as Error).message });
        clearTimeout(retryTimer);
        retryTimer = setTimeout(() => { if (!get().design) void get().init(); }, RETRY_MS);
      }
    },
    setDesign: (d, opts) => commit(d, opts?.history ?? true),
    patchGeometry: (p) => { const d = get().design; if (d) commit({ ...d, geometry: { ...d.geometry, ...p } }); },
    patchWinding: (p) => { const d = get().design; if (d) commit({ ...d, winding: { ...d.winding, ...p } }); },
    patchDrive: (p) => { const d = get().design; if (d) commit({ ...d, drive: { ...d.drive, ...p } }); },
    patchThermal: (p) => { const d = get().design; if (d) commit({ ...d, thermal: { ...d.thermal, ...p } }); },
    patchDesign: (p) => { const d = get().design; if (d) commit({ ...d, ...p }); },
    undo() {
      const { past, design, future } = get();
      if (!past.length || !design) return;
      set({ design: past[past.length - 1], past: past.slice(0, -1), future: [design, ...future] });
      schedule(0);
    },
    redo() {
      const { past, design, future } = get();
      if (!future.length || !design) return;
      set({ design: future[0], future: future.slice(1), past: [...past, design] });
      schedule(0);
    },
    setView: (p) => set({ view: { ...get().view, ...p } }),
    setSelection: (selection) => set({ selection }),
    setHover: (hover) => set({ hover }),
    setTab: (tab) => set({ tab }),
    setTheme: (theme) => {
      try { localStorage.setItem(LS_THEME, theme); } catch { /* ignore */ }
      set({ theme });
    },
  };
});
