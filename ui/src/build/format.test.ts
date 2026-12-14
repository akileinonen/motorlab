import { describe, expect, it } from "vitest";
import {
  checklistKey, fileGroup, fileTestId, fillStatus, fmtBytes, fmtNumber, fmtOhm, fmtScalar, groupFiles, splitKey, toCsv, toRows,
} from "./format";

describe("splitKey", () => {
  it("turns snake case into words and reads the unit from the suffix", () => {
    expect(splitKey("bare_diameter_mm")).toEqual({ label: "Bare diameter", unit: "mm" });
    expect(splitKey("slot_area_mm2")).toEqual({ label: "Slot area", unit: "mm²" });
    expect(splitKey("length_to_buy_m")).toEqual({ label: "Length to buy", unit: "m" });
    expect(splitKey("copper_mass_g")).toEqual({ label: "Copper mass", unit: "g" });
    expect(splitKey("temperature_C")).toEqual({ label: "Temperature", unit: "°C" });
    expect(splitKey("line_to_line_ohm")).toEqual({ label: "Line to line", unit: "Ω" });
    expect(splitKey("resistance_per_m_ohm")).toEqual({ label: "Resistance", unit: "Ω/m" });
    expect(splitKey("kv_rpm_per_V")).toEqual({ label: "Kv", unit: "rpm/V" });
    expect(splitKey("line_to_line_inductance_uH")).toEqual({ label: "Line to line inductance", unit: "µH" });
    expect(splitKey("back_emf_line_to_line_Vrms_per_1000rpm")).toEqual({ label: "Back EMF line to line", unit: "V rms per 1000 rpm" });
    expect(splitKey("awg_equivalent")).toEqual({ label: "AWG equivalent", unit: "" });
    expect(splitKey("pieces_to_cut")).toEqual({ label: "Pieces to cut", unit: "" });
  });
  it("does not strip a suffix that is the whole key", () => {
    expect(splitKey("_m").unit).toBe("");
  });
});

describe("numbers", () => {
  it("uses sensible significant digits", () => {
    expect(fmtNumber(0.5527031956625749)).toBe("0.553");
    expect(fmtNumber(71.48085526903265)).toBe("71.5");
    expect(fmtNumber(12)).toBe("12");
    expect(fmtNumber(1234.56)).toBe("1235");
    expect(fmtNumber(0)).toBe("0");
    expect(fmtNumber(NaN)).toBe("–");
    expect(fmtNumber(0.00393)).toBe("0.00393");
  });
  it("shows small resistances in milliohm", () => {
    expect(fmtOhm(0.04690972440577258)).toBe("46.9 mΩ");
    expect(fmtOhm(0.5418290074089731)).toBe("542 mΩ");
    expect(fmtOhm(2.2)).toBe("2.2 Ω");
    expect(fmtOhm(null)).toBe("–");
  });
  it("formats scalars, booleans, arrays and bytes", () => {
    expect(fmtScalar(true)).toBe("yes");
    expect(fmtScalar(null)).toBe("–");
    expect(fmtScalar(3.14159, "mm")).toBe("3.14 mm");
    expect(fmtScalar([1, 2])).toBe("1, 2");
    expect(fmtBytes(1593)).toBe("1.56 kB");
    expect(fmtBytes(500)).toBe("500 B");
    expect(fmtBytes(3 * 1024 * 1024)).toBe("3 MB");
  });
});

describe("toRows", () => {
  const wire = { bare_diameter_mm: 0.5, awg_equivalent: 24.2, pieces_to_cut: 12, length_to_buy_m: 42.14030158552936 };
  it("makes one row per scalar", () => {
    const rows = toRows(wire);
    expect(rows.map((r) => r.label)).toEqual(["Bare diameter", "AWG equivalent", "Pieces to cut", "Length to buy"]);
    expect(rows.map((r) => r.value)).toEqual(["0.5 mm", "24.2", "12", "42.1 m"]);
  });
  it("flattens nested dictionaries and passes the parent unit down", () => {
    const rows = toRows({ line_to_line_ohm: { "A-B": 0.0469, "B-C": 0.0466 }, layer_plan: { build_mm: 1.51, fits: true } });
    expect(rows).toEqual([
      { key: "line_to_line_ohm.A-B", label: "Line to line: A-B", value: "46.9 mΩ", unit: "Ω" },
      { key: "line_to_line_ohm.B-C", label: "Line to line: B-C", value: "46.6 mΩ", unit: "Ω" },
      { key: "layer_plan.build_mm", label: "Layer plan: Build", value: "1.51 mm", unit: "mm" },
      { key: "layer_plan.fits", label: "Layer plan: Fits", value: "yes", unit: "" },
    ]);
  });
  it("skips keys by name or by path and tolerates null", () => {
    expect(toRows({ a: 1, b: { c: 2, d: 3 } }, { skip: ["a", "b.d"] }).map((r) => r.key)).toEqual(["b.c"]);
    expect(toRows(null)).toEqual([]);
    expect(toRows({ terminal_to_star_point_ohm: null })[0].value).toBe("–");
  });
});

describe("csv, files, status", () => {
  it("quotes cells that need it", () => {
    expect(toCsv(["item", "note"], [["Wire, enamelled", 'say "hi"'], ["Tape", null]]))
      .toBe('item,note\r\n"Wire, enamelled","say ""hi"""\r\nTape,\r\n');
  });
  it("groups files by kind in a fixed order", () => {
    const files = ["cad/stator_core.stl", "bom.csv", "winding_guide.html", "cad/stator_lamination.dxf", "cad/stator_core.step", "build.json", "winding_diagram.svg", "winding_guide.md"]
      .map((path) => ({ path }));
    const g = groupFiles(files);
    expect(g.map((x) => x.group)).toEqual(["Guide", "Diagrams", "Bill of materials", "Data", "CAD for cutting (DXF)", "CAD solids (STEP)", "3D printing (STL)"]);
    expect(g[0].files.map((f) => f.path)).toEqual(["winding_guide.html", "winding_guide.md"]);
    expect(fileGroup("x.bin")).toBe("Other");
    expect(fileTestId("cad/stator_core.step")).toBe("build-file-cad-stator_core.step");
  });
  it("maps fill levels to a status with words", () => {
    expect(fillStatus(0)).toEqual({ level: "good", word: "easy" });
    expect(fillStatus(1).word).toBe("comfortable");
    expect(fillStatus(2).level).toBe("warning");
    expect(fillStatus(3).level).toBe("serious");
    expect(fillStatus(4).level).toBe("critical");
  });
  it("checklist key changes with scheme, turns, naming, paths and connection", () => {
    const k = checklistKey("ACcbBAacCBba", 20, "ABC", 1, "star");
    expect(checklistKey("ACcbBAacCBba", 20, "UVW", 1, "star")).not.toBe(k);
    expect(checklistKey("ACcbBAacCBba", 21, "ABC", 1, "star")).not.toBe(k);
    expect(checklistKey("ACcbBAacCBba", 20, "ABC", 2, "star")).not.toBe(k);
    expect(checklistKey("ACcbBAacCBba", 20, "ABC", 1, "delta")).not.toBe(k);
    expect(checklistKey("ACcbBAacCBba", 20, "ABC", 1, "star")).toBe(k);
  });
});
