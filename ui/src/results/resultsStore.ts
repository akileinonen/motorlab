// View state of the result tabs (inputs survive switching tabs) and the
// operating point shared between the efficiency map and the operating-point tab.
import { create } from "zustand";
import type { FieldQuantity } from "../charts/PolarFieldMap";

interface ResultsState {
  emf: { speed: number; Tm: number };
  torque: { iPeak: number | null; mode: "sine" | "six_step" | null; gamma: number; Tm: number };
  field: { angle: number; span: "pole_pair" | "full"; Tm: number; quantity: FieldQuantity; ticks: boolean };
  eff: { res: 15 | 25 | 40; maxSpeed: number | null; second: "loss" | "power" };
  /** null = use the default derived from the design */
  op: { speed: number | null; torque: number | null; iq: number | null; by: "torque" | "current"; thermal: boolean };
  set<K extends "emf" | "torque" | "field" | "eff" | "op">(k: K, p: Partial<ResultsState[K]>): void;
}

export const useResults = create<ResultsState>((set, get) => ({
  emf: { speed: 1000, Tm: 20 },
  torque: { iPeak: null, mode: null, gamma: 0, Tm: 20 },
  field: { angle: 0, span: "pole_pair", Tm: 20, quantity: "Bmag", ticks: true },
  eff: { res: 25, maxSpeed: null, second: "loss" },
  op: { speed: null, torque: null, iq: null, by: "torque", thermal: true },
  set: (k, p) => set({ [k]: { ...get()[k], ...p } } as Partial<ResultsState>),
}));

/** Default operating point: about 60 % of no-load speed, 30 % of the torque at the current limit. */
export function defaultOperatingPoint(noLoadRpm: number, kt: number, iMax: number) {
  const round = (v: number) => (v > 0 ? Number(v.toPrecision(2)) : 0);
  return { speed: round(0.6 * noLoadRpm), torque: round(0.3 * kt * iMax) };
}
