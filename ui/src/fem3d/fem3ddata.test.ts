import { describe, expect, it } from "vitest";
import { assemble, byteValue, decodeLines, decodePart, decodeSliceGeo, formatValue, lineSegments, openEdges, scaleTicks, signedPct, sliceMesh, type PartData } from "./fem3ddata";

const b64 = (a: ArrayBufferView) => btoa(String.fromCharCode(...new Uint8Array(a.buffer, a.byteOffset, a.byteLength)));

// a tetrahedron standing on the mirror plane: base (3 vertices at z = 0) + apex at z = 1 mm
const pos = new Float32Array([0, 0, 0, 1e-3, 0, 0, 0, 1e-3, 0, 0, 0, 1e-3]);
const bytes = new Uint8Array([10, 20, 30, 40]);
const part: PartData = { pos, b: bytes, h: bytes, mu: bytes, tri: new Uint32Array([0, 1, 3, 1, 2, 3, 2, 0, 3]), triMid: new Uint32Array([0, 2, 1]) };
const scales = { bScale: 2.4, hLog: [1, 6] as [number, number], muLog: [0, 4] as [number, number] };

describe("3D field geometry", () => {
  it("decodes the server arrays and checks their sizes", () => {
    const wire = { n_vertices: 4, n_triangles: 3, n_triangles_mid: 1, pos: b64(pos), b: b64(bytes), h: b64(bytes), mu: b64(bytes), tri: b64(part.tri), tri_mid: b64(part.triMid) };
    const d = decodePart(wire);
    expect(Array.from(d.tri)).toEqual(Array.from(part.tri));
    expect(d.pos[9 + 2]).toBeCloseTo(1e-3, 9);
    expect(() => decodePart({ ...wire, n_vertices: 5 })).toThrow();
  });
  it("mirrors a half model into a closed surface without a seam", () => {
    const g = assemble(part, "full");
    expect(g.src.length).toBe(5); // only the apex is duplicated
    expect(g.index.length).toBe(18);
    expect(openEdges(g.index)).toBe(0);
    expect(g.pos[3 * 4 + 2]).toBeCloseTo(-1, 6); // millimetres
    expect(g.src[4]).toBe(3);
  });
  it("closes the lower half with the mid-stack faces", () => {
    const g = assemble(part, "half");
    expect(openEdges(g.index)).toBe(0);
    expect(Math.max(...Array.from(g.pos).filter((_, i) => i % 3 === 2))).toBeLessThanOrEqual(0);
  });
  it("formats factors as signed percent", () => {
    expect(signedPct(0.9923)).toBe("−0.8 %");
    expect(signedPct(1.087)).toBe("+8.7 %");
  });
});

describe("flux lines", () => {
  const q = new Int16Array([0, 0, 0, 32767, 0, 0, 32767, 32767, 16384, /* line 2 */ 0, 0, 0, 0, -32767, 0]);
  const wire = { n_lines: 2, n_points: 5, bound_m: 0.05, pos: b64(q), b: b64(new Uint8Array([1, 2, 3, 4, 5])), start: b64(new Uint32Array([0, 3, 5])) };
  it("decodes quantised points to millimetres", () => {
    const l = decodeLines(wire);
    expect(l.pos[3]).toBeCloseTo(50, 4);
    expect(l.pos[8]).toBeCloseTo(25, 2);
    expect(() => decodeLines({ ...wire, n_points: 6 })).toThrow();
    expect(decodeLines({ ...wire, n_lines: 0, n_points: 0, pos: "", b: "", start: "" }).pos.length).toBe(0);
  });
  it("makes segments within lines only, and mirrored copies", () => {
    const l = decodeLines(wire);
    const s = lineSegments(l, false);
    expect(s.b.length).toBe(2 * 3); // 2 + 1 segments
    expect(Array.from(s.b)).toEqual([1, 2, 2, 3, 4, 5]);
    const m = lineSegments(l, true);
    expect(m.b.length).toBe(12);
    expect(m.pos[3 * 9 + 2]).toBeCloseTo(-25, 2); // mirrored copy of point 2
  });
});

describe("axial slices", () => {
  const meta = {
    n_nodes: 4, n_triangles: 2, x: b64(new Float32Array([0.01, 0.02, 0.01, 0.03])), y: b64(new Float32Array([0, 0, 0.01, 0])),
    tri: b64(new Uint32Array([0, 1, 2, 1, 3, 2])), node_rotor: b64(new Uint8Array([0, 0, 0, 1])), z_m: [0, 0.004, 0.01], n_sectors: 2, region_names: {},
  };
  it("replicates the sector and turns only the rotor nodes", () => {
    const g = decodeSliceGeo(meta);
    expect(g.nLayers).toBe(2);
    const s = sliceMesh(g, 1, 90);
    expect(s.tri.length).toBe(4);
    expect(s.pos.length).toBe(36);
    expect(s.pos[2]).toBeCloseTo(7, 6); // middle of layer 1, mm
    // node 3 (rotor) at (30, 0) mm turned by 90 degrees -> (0, 30)
    expect(s.pos[9 + 3]).toBeCloseTo(0, 4);
    expect(s.pos[9 + 4]).toBeCloseTo(30, 4);
    // second sector: stator node 0 at (10, 0) turned by 180 degrees
    expect(s.pos[18]).toBeCloseTo(-10, 4);
  });
});

describe("colour scales", () => {
  it("maps bytes to physical values", () => {
    expect(byteValue("b", 255, scales)).toBeCloseTo(2.4, 9);
    expect(byteValue("h", 0, scales)).toBeCloseTo(10, 9);
    expect(byteValue("h", 255, scales)).toBeCloseTo(1e6, 3);
    expect(byteValue("mu", 127.5, scales)).toBeCloseTo(100, 6);
  });
  it("labels values and ticks", () => {
    expect(formatValue("b", 1.234)).toBe("1.23 T");
    expect(formatValue("h", 25000)).toBe("25 kA/m");
    expect(formatValue("mu", 1234)).toBe("μr 1234");
    expect(scaleTicks("mu", scales).map((t) => t[1])).toEqual(["1", "10", "100", "1000", "10000"]);
    expect(scaleTicks("b", scales).map((t) => t[1])).toEqual(["0.5", "1", "1.5", "2"]);
  });
});
