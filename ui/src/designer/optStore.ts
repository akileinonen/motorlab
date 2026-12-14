// State of the "Design for me" tab. It lives outside the component so a run
// keeps reporting progress while the user looks at other tabs.
import { create } from "zustand";
import { api, ApiError } from "../api";
import type { OptResults, OptSchema, OptSpecInfo, OptStatus, OptStudies } from "../types";
import { formFromExample, toRequirements, type FormValues } from "./format";

const LS = "motorlab.designer.v1";
const POLL_MS = 1500;
const RESULTS_EVERY = 4; // refresh candidates every 4th status poll while running

interface Saved { values?: FormValues; objectives?: string[]; budget?: number; study?: string | null }
const load = (): Saved => { try { return JSON.parse(localStorage.getItem(LS) ?? "{}") as Saved; } catch { return {}; } };

interface OptState {
  schema: OptSchema | null;
  schemaError: string | null;
  values: FormValues;
  objectives: string[];
  budget: number;
  touched: boolean;
  study: string | null;
  info: OptSpecInfo | null;
  status: OptStatus | null;
  results: OptResults | null;
  selected: number | null; // candidate index (the optimizer's evaluation number)
  picked: boolean; // the user chose `selected` (otherwise it follows the best compromise)
  starting: boolean;
  error: string | null;
  studies: OptStudies | null;
  init(): Promise<void>;
  setValue(key: string, v: string): void;
  toggleObjective(name: string): void;
  setBudget(b: number): void;
  resetForm(): void;
  start(): Promise<void>;
  more(): Promise<void>;
  open(study: string): Promise<void>;
  select(index: number | null): void;
  refreshStudies(): Promise<void>;
}

let timer: ReturnType<typeof setTimeout> | undefined;
let polls = 0;
let epoch = 0; // bumps whenever another study becomes current: late answers of the old one are dropped
const msg = (e: unknown) => (e instanceof ApiError || e instanceof Error ? e.message : String(e));

export const useOpt = create<OptState>((set, get) => {
  const save = () => {
    const { values, objectives, budget, study } = get();
    try { localStorage.setItem(LS, JSON.stringify({ values, objectives, budget, study })); } catch { /* private mode */ }
  };

  async function fetchResults(study: string, my: number) {
    try {
      const results = await api.optResults(study, { top: 12 });
      if (my !== epoch) return;
      const { selected, picked } = get();
      // the user's own pick stays; the automatic one follows the best compromise as the search improves
      const keep = picked && selected !== null && results.candidates.some((c) => c.index === selected);
      const knee = results.knee !== null ? results.candidates[results.knee] : results.candidates[0];
      set({ results, selected: keep ? selected : knee?.index ?? null });
    } catch (e) {
      // no evaluations recorded yet: not an error while the run is starting
      if (my === epoch && get().status?.state !== "running") set({ error: msg(e) });
    }
  }

  async function poll(study: string, my: number) {
    clearTimeout(timer);
    if (my !== epoch) return;
    try {
      const status = await api.optStatus(study);
      if (my !== epoch) return;
      set({ status });
      polls += 1;
      if (status.state === "running") {
        if (polls % RESULTS_EVERY === 0 && (status.progress?.n_evals ?? 0) > 0) void fetchResults(study, my);
        timer = setTimeout(() => void poll(study, my), POLL_MS);
      } else {
        await fetchResults(study, my);
        void get().refreshStudies();
      }
    } catch (e) {
      if (my !== epoch) return;
      if (e instanceof ApiError && e.kind === "network") timer = setTimeout(() => void poll(study, my), POLL_MS * 2); // server restarting
      else set({ error: msg(e) });
    }
  }

  function follow(study: string) {
    epoch += 1;
    polls = 0;
    void poll(study, epoch);
  }

  return {
    schema: null, schemaError: null, values: {}, objectives: [], budget: 600, touched: false,
    study: null, info: null, status: null, results: null, selected: null, picked: false, starting: false, error: null, studies: null,

    async init() {
      if (get().schema) return;
      try {
        const schema = await api.optSchema();
        const saved = load();
        const start = formFromExample(schema.example);
        const known = Object.keys(schema.objective_names);
        const objectives = (saved.objectives ?? start.objectives).filter((o) => known.includes(o));
        set({
          schema, schemaError: null,
          values: saved.values ?? start.values,
          objectives: objectives.length ? objectives : start.objectives,
          budget: saved.budget ?? 600,
        });
        void get().refreshStudies();
        if (saved.study) void get().open(saved.study).catch(() => undefined);
      } catch (e) {
        set({ schemaError: msg(e) });
      }
    },

    setValue(key, v) { set({ values: { ...get().values, [key]: v } }); save(); },
    toggleObjective(name) {
      const cur = get().objectives;
      set({ objectives: cur.includes(name) ? cur.filter((o) => o !== name) : [...cur, name] });
      save();
    },
    setBudget(budget) { set({ budget }); save(); },
    resetForm() {
      const { schema } = get();
      if (!schema) return;
      set({ ...formFromExample(schema.example), touched: false });
      save();
    },

    async start() {
      const { schema, values, objectives, budget, starting } = get();
      if (!schema || starting) return;
      set({ touched: true });
      const { requirements, errors } = toRequirements(schema.schema, values, objectives);
      if (Object.keys(errors).length) return;
      epoch += 1;
      clearTimeout(timer);
      set({ starting: true, error: null });
      try {
        const r = await api.optStart(requirements, { budget });
        set({
          study: r.study, info: { description: r.description, assumptions: r.assumptions, notes: r.notes },
          status: { study: r.study, run: r.run, state: "running", budget, progress: { n_evals: 0, budget, n_feasible: 0 } },
          results: null, selected: null, picked: false,
        });
        save();
        follow(r.study);
      } catch (e) {
        set({ error: msg(e) });
      } finally {
        set({ starting: false });
      }
    },

    async more() {
      const { study, budget, starting } = get();
      if (!study || starting) return;
      set({ starting: true, error: null });
      try {
        const r = await api.optContinue(study, { budget });
        set({ status: { study, run: r.run, state: "running", budget, progress: { n_evals: 0, budget, n_feasible: 0 } } });
        follow(study);
      } catch (e) {
        set({ error: msg(e) });
      } finally {
        set({ starting: false });
      }
    },

    async open(study) {
      epoch += 1;
      clearTimeout(timer);
      const my = epoch;
      set({ error: null });
      try {
        const status = await api.optStatus(study);
        if (my !== epoch) return;
        const desc = get().studies?.studies.find((s) => s.name === study)?.description ?? "";
        const same = get().study === study;
        set({ study, status, results: same ? get().results : null, selected: same ? get().selected : null, picked: same && get().picked, info: same ? get().info : { description: desc, assumptions: {}, notes: [] } });
        save();
        follow(study);
      } catch (e) {
        if (my !== epoch) return;
        // a remembered study that is gone (folder deleted, other working directory): start clean
        set({ study: null, status: null, results: null, info: null });
        save();
        throw e;
      }
    },

    select(index) { set({ selected: index, picked: index !== null }); },

    async refreshStudies() {
      try { set({ studies: await api.optStudies() }); } catch { /* list is optional */ }
    },
  };
});
