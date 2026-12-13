// Coil solids for the 3D view. Millimetres, motor axis = Z.
//
// Two builders:
//  * toothCoil  - a tooth-wound coil (span 1): the trapezoidal half-slot (or
//    full-slot for single-layer) cross-section lofted around the tooth, so the
//    copper hugs the tooth flanks and never enters the iron.
//  * lapCoil    - a distributed coil (span > 1) drawn as a diamond coil: go side
//    in the layer at the slot bottom, return side in the layer at the gap, end
//    turns rising to a knuckle where the coil changes layer. Neighbouring
//    coils then nest like a real lap winding instead of intersecting.
//
// Current direction (core convention, right-handed linkage psi = L (A_go -
// A_return)): for a coil with sign +1 and positive phase current the current
// flows toward +Z in slot_in and toward -Z in slot_out.
import * as THREE from "three";
import type { SectionDims } from "./profile";
import { slotWidthAt } from "./profile";

export interface CoilSolid {
  geometry: THREE.BufferGeometry;
  /** Arrow anchors: position and unit direction of positive current for sign = +1. */
  arrows: { pos: THREE.Vector3; dir: THREE.Vector3; normal: THREE.Vector3; size: number }[];
  /** Highest |z| reached by the coil. */
  zMax: number;
}

/** Build a closed tube from rings of `m` corner points; hard edges between faces, smooth along the path. */
function loft(rings: THREE.Vector3[][]): THREE.BufferGeometry {
  const n = rings.length, m = rings[0].length;
  const pos = new Float32Array(n * m * 2 * 3);
  const idx: number[] = [];
  let p = 0;
  for (let k = 0; k < m; k++) {
    const k2 = (k + 1) % m;
    const base = k * n * 2;
    for (let j = 0; j < n; j++) {
      const a = rings[j][k], b = rings[j][k2];
      pos[p++] = a.x; pos[p++] = a.y; pos[p++] = a.z;
      pos[p++] = b.x; pos[p++] = b.y; pos[p++] = b.z;
    }
    for (let j = 0; j < n; j++) {
      const j2 = (j + 1) % n;
      const a = base + 2 * j, b = a + 1, c = base + 2 * j2, d = c + 1;
      idx.push(a, c, b, b, c, d);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

/** Rounded-rectangle path in the (v, z) plane: half-width a, half-length c, corner radius rc. Returns points and outward normals. */
function racetrack(a: number, c: number, rc: number, seg = 6): { p: [number, number][]; n: [number, number][] } {
  const p: [number, number][] = [], n: [number, number][] = [];
  const corners: [number, number, number][] = [
    [a - rc, c - rc, 0], [-(a - rc), c - rc, Math.PI / 2], [-(a - rc), -(c - rc), Math.PI], [a - rc, -(c - rc), 1.5 * Math.PI],
  ];
  for (const [cv, cz, a0] of corners) {
    for (let i = 0; i <= seg; i++) {
      const t = a0 + (i / seg) * (Math.PI / 2);
      p.push([cv + rc * Math.cos(t), cz + rc * Math.sin(t)]);
      n.push([Math.cos(t), Math.sin(t)]);
    }
  }
  return { p, n };
}

/**
 * Tooth-wound coil around tooth `s`.
 * layers = 2: the coil takes the half of each neighbouring slot next to its tooth.
 * layers = 1: it takes the whole slot on both sides.
 */
export function toothCoil(d: SectionDims, s: number, layers: number, endClear: number): CoilSolid {
  const th = (s + 0.5) * d.pitch;
  const u = new THREE.Vector3(Math.cos(th), Math.sin(th), 0); // along the tooth
  const v = new THREE.Vector3(-Math.sin(th), Math.cos(th), 0); // tangential
  const slotW = Math.min(slotWidthAt(d, d.Rt), slotWidthAt(d, d.Rb));
  const m = Math.min(0.25, Math.max(0.05, 0.08 * slotW)); // liner / clearance
  const a = d.w / 2 + m;
  const c = d.L / 2 + endClear;
  const tanH = Math.tan(d.pitch / 2);
  // outer boundary of the cross-section at distance u along the tooth axis
  const vOut = (uu: number) => {
    if (layers === 2) return uu * tanH - m / 2;
    const cp = Math.cos(d.pitch), sp = Math.sin(d.pitch);
    return cp > 0.05 ? (uu * sp - d.w / 2) / cp - m : uu * tanH * 2 - a;
  };
  // radial extent, measured along the tooth axis, kept clear of the slot-top and slot-bottom arcs
  const rLo = Math.min(d.Rt, d.Rb), rHi = Math.max(d.Rt, d.Rb);
  const u1 = rLo + m;
  let u2 = rHi - m;
  for (let i = 0; i < 4; i++) { const vv = Math.max(a, vOut(u2)); u2 = Math.sqrt(Math.max(rHi * rHi - vv * vv, u1 * u1)) - m; }
  if (u2 < u1 + 0.2) u2 = u1 + 0.2;
  const t1 = Math.max(0.15, vOut(u1) - a), t2 = Math.max(0.15, vOut(u2) - a);
  const rc = Math.min(a * 0.6, 1.5);
  const { p, n } = racetrack(a, c, rc, 6);
  const rings = p.map(([pv, pz], j) => {
    const [nv, nz] = n[j];
    const at = (uu: number, t: number) =>
      new THREE.Vector3().addScaledVector(u, uu).addScaledVector(v, pv + nv * t).setZ(pz + nz * t);
    return [at(u1, 0), at(u1, t1), at(u2, t2), at(u2, 0)];
  });
  const geometry = loft(rings);
  // faces must point away from the band's centre line; test with one known vertex
  fixWinding(geometry, rings);
  // arrow on the gap-side part of the end-turn face (the tooth label sits on the yoke side)
  const fa = 0.72;
  const ua = d.Rb + (d.Rt - d.Rb) * fa;
  const ta = t1 + ((t2 - t1) * (ua - u1)) / (u2 - u1);
  const size = Math.max(0.6, Math.min(1.7 * a, 0.9 * Math.abs(u2 - u1)));
  const mk = (zSign: number) => ({
    pos: new THREE.Vector3().addScaledVector(u, ua).setZ(zSign * (c + ta)),
    // +Z end: from slot_in (lower angle) to slot_out (higher angle) = +v
    dir: v.clone().multiplyScalar(zSign),
    // the end face slopes because the coil is thicker where the slot is wider
    normal: new THREE.Vector3(0, 0, zSign).addScaledVector(u, -(t2 - t1) / (u2 - u1)).normalize(),
    size,
  });
  return { geometry, arrows: [mk(1), mk(-1)], zMax: c + Math.max(t1, t2) };
}

/** Flip triangles if the first face does not point away from the ring centroid. */
function fixWinding(g: THREE.BufferGeometry, rings: THREE.Vector3[][]) {
  const r0 = rings[0], r1 = rings[1];
  const centroid = r0.reduce((acc, q) => acc.add(q), new THREE.Vector3()).multiplyScalar(1 / r0.length);
  // face 0 of the loft is spanned by corner 0 -> corner 1 of ring 0 and ring 1
  const e1 = new THREE.Vector3().subVectors(r1[0], r0[0]);
  const e2 = new THREE.Vector3().subVectors(r0[1], r0[0]);
  const nrm = new THREE.Vector3().crossVectors(e1, e2); // matches index order (a, c, b)
  const mid = new THREE.Vector3().addVectors(r0[0], r0[1]).multiplyScalar(0.5).sub(centroid);
  if (nrm.dot(mid) < 0) {
    const idx = g.getIndex()!;
    const a = idx.array as Uint16Array | Uint32Array;
    for (let i = 0; i < a.length; i += 3) { const t = a[i + 1]; a[i + 1] = a[i + 2]; a[i + 2] = t; }
    idx.needsUpdate = true;
    g.computeVertexNormals();
  }
}

const smooth = (x: number) => { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t); };

/** Distributed (lap) coil with its go side in slot a and return side `span` slots further. */
export function lapCoil(d: SectionDims, a: number, span: number, layers: number, endClear: number): CoilSolid {
  const thA = a * d.pitch, dTh = span * d.pitch;
  const depth = d.Rt - d.Rb; // signed: from slot bottom toward the gap
  const rAt = (f: number) => d.Rb + depth * f;
  const fGo = 0.27, fRet = 0.73;
  const hrLayer = Math.abs(depth) * 0.2;
  const hrSlot = layers === 2 ? hrLayer : Math.abs(depth) * 0.42;
  const fSlotGo = layers === 2 ? fGo : 0.5, fSlotRet = layers === 2 ? fRet : 0.5;
  const widthAt = (f: number, hr: number) => {
    const r1 = rAt(f) - hr, r2 = rAt(f) + hr;
    return Math.max(0.3, Math.min(slotWidthAt(d, r1), slotWidthAt(d, r2)) * 0.86);
  };
  const hbSlotGo = widthAt(fSlotGo, hrSlot) / 2, hbSlotRet = widthAt(fSlotRet, hrSlot) / 2;
  // in the end turns the bundle must fit between its neighbours: pitch * sin(alpha) >= width
  const rArm = Math.min(rAt(fGo), rAt(fRet));
  const pitchLen = rArm * d.pitch;
  const hbArm = Math.min(hbSlotGo, hbSlotRet, 0.42 * pitchLen);
  const sinA = Math.min(0.9, Math.max(0.3, (2 * hbArm) / (0.9 * pitchLen)));
  const alpha = Math.asin(sinA);
  const halfSpan = (rArm * dTh) / 2;
  const H = halfSpan * Math.tan(alpha);
  const z0 = d.L / 2 + endClear;
  const kn = Math.min(0.5, 0.75 / span); // half-width of the knuckle in units of f
  const delta = 0.1;
  const tri = (f: number) => {
    const t = Math.abs(2 * f - 1);
    return (Math.sqrt(1 + delta * delta) - Math.sqrt(t * t + delta * delta)) / (Math.sqrt(1 + delta * delta) - delta);
  };

  interface Node { p: THREE.Vector3; ang: number; hr: number; hb: number }
  const nodes: Node[] = [];
  const add = (ang: number, r: number, z: number, hr: number, hb: number) =>
    nodes.push({ p: new THREE.Vector3(r * Math.cos(ang), r * Math.sin(ang), z), ang, hr, hb });
  const nEnd = Math.max(24, Math.min(72, Math.round(10 * span)));
  const blend = 0.1;
  // end turn from angle A0 to A1 at z sign zs, starting in layer (f0, hb0) and ending in (f1, hb1)
  const endTurn = (A0: number, A1: number, zs: number, f0s: number, f1s: number, f0: number, f1: number, hb0: number, hb1: number) => {
    for (let i = 1; i < nEnd; i++) {
      const f = i / nEnd;
      const s = smooth((f - (0.5 - kn)) / (2 * kn));
      const eIn = smooth(f / blend), eOut = smooth((1 - f) / blend);
      const e = Math.min(eIn, eOut); // 0 at the slots, 1 in the arms
      const fa = f0 + (f1 - f0) * s; // layer in the arms
      const fsl = f < 0.5 ? f0s : f1s; // layer in the slot it is leaving / entering
      const fl = fsl + (fa - fsl) * e;
      const hr = hrSlot + (hrLayer - hrSlot) * e;
      const hbS = f < 0.5 ? hb0 : hb1;
      const hb = hbS + (hbArm - hbS) * e;
      add(A0 + (A1 - A0) * f, rAt(fl), zs * (z0 + H * tri(f)), hr, hb);
    }
  };
  const nSlot = 2;
  // go side in slot a: from -z to +z
  for (let i = 0; i <= nSlot; i++) add(thA, rAt(fSlotGo), -z0 + (2 * z0 * i) / nSlot, hrSlot, hbSlotGo);
  endTurn(thA, thA + dTh, 1, fSlotGo, fSlotRet, fGo, fRet, hbSlotGo, hbSlotRet);
  for (let i = 0; i <= nSlot; i++) add(thA + dTh, rAt(fSlotRet), z0 - (2 * z0 * i) / nSlot, hrSlot, hbSlotRet);
  endTurn(thA + dTh, thA, -1, fSlotRet, fSlotGo, fRet, fGo, hbSlotRet, hbSlotGo);

  const n = nodes.length;
  const rings: THREE.Vector3[][] = [];
  const T = new THREE.Vector3(), R = new THREE.Vector3(), W = new THREE.Vector3();
  for (let j = 0; j < n; j++) {
    const cur = nodes[j];
    T.subVectors(nodes[(j + 1) % n].p, nodes[(j - 1 + n) % n].p).normalize();
    R.set(Math.cos(cur.ang), Math.sin(cur.ang), 0);
    R.addScaledVector(T, -R.dot(T)).normalize();
    W.crossVectors(T, R).normalize();
    // widen at bends so the section keeps its width when mitred
    const q = (sr: number, sw: number) => cur.p.clone().addScaledVector(R, sr * cur.hr).addScaledVector(W, sw * cur.hb);
    rings.push([q(-1, -1), q(-1, 1), q(1, 1), q(1, -1)]);
  }
  const geometry = loft(rings);
  fixWinding(geometry, rings);
  const apex = (zs: number) => {
    const ang = thA + dTh / 2;
    const r = rAt((fGo + fRet) / 2);
    const tang = new THREE.Vector3(-Math.sin(ang), Math.cos(ang), 0);
    return {
      pos: new THREE.Vector3(r * Math.cos(ang), r * Math.sin(ang), zs * (z0 + H + hbArm)),
      dir: tang.multiplyScalar(zs), // +Z end: slot_in -> slot_out = +theta
      normal: new THREE.Vector3(0, 0, zs),
      size: Math.max(0.6, 2.2 * hbArm),
    };
  };
  return { geometry, arrows: [apex(1), apex(-1)], zMax: z0 + H + hbArm };
}
