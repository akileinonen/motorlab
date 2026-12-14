import { describe, expect, it } from "vitest";
import { assemble, decodePart, openEdges, signedPct, type PartData } from "./fem3ddata";

const b64 = (a: ArrayBufferView) => btoa(String.fromCharCode(...new Uint8Array(a.buffer, a.byteOffset, a.byteLength)));

// a tetrahedron standing on the mirror plane: base (3 vertices at z = 0) + apex at z = 1 mm
const pos = new Float32Array([0, 0, 0, 1e-3, 0, 0, 0, 1e-3, 0, 0, 0, 1e-3]);
const part: PartData = { pos, b: new Uint8Array([10, 20, 30, 40]), tri: new Uint32Array([0, 1, 3, 1, 2, 3, 2, 0, 3]), triMid: new Uint32Array([0, 2, 1]) };

describe("3D field geometry", () => {
  it("decodes the server arrays and checks their sizes", () => {
    const wire = { n_vertices: 4, n_triangles: 3, n_triangles_mid: 1, pos: b64(pos), b: b64(part.b), tri: b64(part.tri), tri_mid: b64(part.triMid) };
    const d = decodePart(wire);
    expect(Array.from(d.tri)).toEqual(Array.from(part.tri));
    expect(d.pos[9 + 2]).toBeCloseTo(1e-3, 9);
    expect(() => decodePart({ ...wire, n_vertices: 5 })).toThrow();
  });
  it("mirrors a half model into a closed surface without a seam", () => {
    const g = assemble(part, "full");
    expect(g.b.length).toBe(5); // only the apex is duplicated
    expect(g.index.length).toBe(18);
    expect(openEdges(g.index)).toBe(0);
    expect(g.pos[3 * 4 + 2]).toBeCloseTo(-1, 6); // millimetres
    expect(g.b[4]).toBe(40);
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
