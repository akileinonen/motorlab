import { describe, expect, it } from "vitest";
import {
  assistantPrompt, rationaleText, fieldGroups, fieldInfo, fmtDuration, fmtMetric, formFromExample, humanize, metricDisplay, metricHeader, remaining, tightest, toRequirements,
} from "./format";
import type { OptCandidate, OptSchema } from "../types";

const schema: OptSchema["schema"] = {
  required: ["torque_Nm", "speed_rpm"],
  properties: {
    name: { type: "string" },
    torque_Nm: { type: "number", exclusiveMinimum: 0 },
    speed_rpm: { type: "number", exclusiveMinimum: 0 },
    slots: { type: "integer" },
    ambient_C: { type: "number", default: 25 },
    rotor_type: { type: "string", enum: ["outer", "inner"], default: "outer" },
    magnet: { type: "string", default: "N42SH" },
    objectives: { type: "array" },
  },
};

describe("requirements form", () => {
  it("leaves empty optional fields out and converts numbers", () => {
    const r = toRequirements(schema, { torque_Nm: "0,6", speed_rpm: " 600 ", slots: "", ambient_C: "-10", rotor_type: "inner" }, ["efficiency"]);
    expect(r.errors).toEqual({});
    expect(r.requirements).toEqual({ torque_Nm: 0.6, speed_rpm: 600, ambient_C: -10, rotor_type: "inner", objectives: ["efficiency"] });
  });
  it("reports missing, non-numeric, non-positive and non-integer values", () => {
    const r = toRequirements(schema, { torque_Nm: "abc", speed_rpm: "0", slots: "12.5", rotor_type: "sideways" }, []);
    expect(r.errors).toEqual({ torque_Nm: "Not a number", speed_rpm: "Must be above zero", slots: "Whole number", rotor_type: "Pick one of the options", objectives: "Pick one to three goals" });
    expect(toRequirements(schema, {}, ["a", "b", "c", "d"]).errors).toMatchObject({ torque_Nm: "Needed", speed_rpm: "Needed", objectives: "Pick one to three goals" });
  });
  it("never sends the name or a field that is not in the schema", () => {
    const r = toRequirements(schema, { torque_Nm: "1", speed_rpm: "1", name: "x", bogus: "1" }, ["mass"]);
    expect(Object.keys(r.requirements).sort()).toEqual(["objectives", "speed_rpm", "torque_Nm"]);
  });
  it("groups required and main fields first and hides name and objectives", () => {
    const g = fieldGroups(schema);
    expect(g.main).toEqual(["torque_Nm", "speed_rpm", "rotor_type"]);
    expect(g.more).toEqual(["slots", "ambient_C", "magnet"]);
  });
  it("starts from the example", () => {
    const f = formFromExample({ torque_Nm: 0.6, rotor_type: "outer", objectives: ["efficiency", "mass"] });
    expect(f).toEqual({ values: { torque_Nm: "0.6", rotor_type: "outer" }, objectives: ["efficiency", "mass"] });
    expect(formFromExample({}).objectives).toEqual(["efficiency", "mass"]);
  });
});

describe("labels and numbers", () => {
  it("names known fields and derives the rest from the key", () => {
    expect(fieldInfo("v_dc")).toEqual({ label: "Battery / supply voltage", unit: "V" });
    expect(humanize("max_shaft_length_mm")).toEqual({ label: "Max shaft length", unit: "mm" });
    expect(metricHeader("op_efficiency")).toBe("Efficiency [%]");
    expect(metricHeader("op_copper_loss_W")).toBe("Copper loss [W]");
  });
  it("scales metrics for display only", () => {
    expect(metricDisplay("op_efficiency", 0.7515)).toBeCloseTo(75.15, 10);
    expect(fmtMetric("op_efficiency", 0.7521)).toBe("75.2 %");
    expect(fmtMetric("mass_active_total_kg", 0.3708)).toBe("371 g");
    expect(fmtMetric("cogging_torque_peak_Nm", 0.015, false)).toBe("15.0");
    expect(fmtMetric("turns_per_coil", 26)).toBe("26");
    expect(fmtMetric("anything", null)).toBe("–");
    expect(fmtMetric("anything", NaN)).toBe("–");
  });
  it("formats durations and the time left", () => {
    expect(fmtDuration(42.4)).toBe("42 s");
    expect(fmtDuration(125)).toBe("2 min 05 s");
    expect(fmtDuration(undefined)).toBe("");
    expect(remaining(100, 600, 50)).toBeCloseTo(250, 10);
    expect(remaining(2, 600, 1)).toBeNull();
    expect(remaining(600, 600, 300)).toBeNull();
  });
  it("lists broken limits first, then the smallest margins", () => {
    const k = (name: string, satisfied: boolean, m: number | null) => ({ name, metric: name, value: 1, op: "<=", limit: 1, satisfied, normalised_margin: m });
    const c = { constraints: [k("a", true, 0.5), k("b", true, 0.01), k("c", false, -0.2), k("d", true, null)] } as unknown as OptCandidate;
    expect(tightest(c, 3).map((x) => x.name)).toEqual(["c", "b", "a"]);
  });
  it("drops the raw objective values from the rationale", () => {
    expect(rationaleText("op_efficiency 0.75, mass_active_total_kg 0.37; 26 turns per coil of 0.6 mm wire; limited by slot fill.")).toBe("26 turns per coil of 0.6 mm wire; limited by slot fill.");
    expect(rationaleText("limited by slot fill.")).toBe("Limited by slot fill.");
  });
  it("puts the requirements and the budget into the assistant prompt", () => {
    const t = assistantPrompt({ torque_Nm: 0.6, objectives: ["efficiency"] }, 600);
    expect(t).toContain('"torque_Nm":0.6');
    expect(t).toContain("budget of 600");
    expect(t).toContain("spec_from_requirements");
  });
});
