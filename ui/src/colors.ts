// Colours shared by the 3D view, the winding diagram and the charts.
// Phase colours are the first three categorical slots of the palette, which
// stay distinguishable for colour-blind readers in any pairing.
import type { PhaseName } from "./types";

export const PHASE_COLOR: Record<"dark" | "light", Record<PhaseName, string>> = {
  dark: { A: "#338ced", B: "#e76624", C: "#00a888" },
  light: { A: "#257de0", B: "#f47230", C: "#00b894" },
};
export const SERIES: Record<"dark" | "light", string[]> = {
  dark: ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
  light: ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
};
/** Single-hue ramp (light to dark) for magnitudes such as efficiency or |B|. */
export const SEQ_BLUE = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"];
/** Diverging pair for signed values such as B_r: blue (negative) - neutral - red (positive). */
export const DIVERGING = { neg: "#257de0", mid: { dark: "#383838", light: "#efefef" }, pos: "#ec4647" };
export const STATUS = { good: "#0aac23", warning: "#fbb315", serious: "#f18a59", critical: "#dc3c3d" };
/** Materials in the 3D view. Magnet north / south use the diverging pair. */
export const MATERIAL = {
  steel: "#8a94a3", rotorSteel: "#6f7785", magnetN: "#dc4a4b", magnetS: "#3a7fd6", copper: "#c77b3a", shaft: "#4a4f58",
};
