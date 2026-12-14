// three.js canvas: the solved field on the motor. Bodies coloured by a field quantity (or
// ghosted), flux lines, and a slice at any mesh layer. Built objects are cached per frame,
// so playing an animation only swaps groups.
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { B_RAMP } from "../fem/FemMap";
import { colorLut } from "../fem/femdata";
import { assemble, byteValue, formatValue, lineSegments, sliceMesh, type LineData, type PartData, type Quantity, type Scales, type SliceGeo } from "./fem3ddata";

export type PartName = "stator" | "rotor" | "magnet";
export const PART_LABEL: Record<PartName, string> = { stator: "Stator iron", rotor: "Rotor iron", magnet: "Magnets" };
export type Bodies = "field" | "ghost" | "hidden";

/** Flux-line colours, weak -> strong field. Distinct from the body ramp so lines read on top of it. */
export const LINE_RAMP: Record<"dark" | "light", string[]> = {
  dark: ["#5b6ee1", "#2bb3c0", "#62d26f", "#f2e24b", "#ff8a3c"],
  light: ["#3b4cc0", "#1f8f99", "#2f9e44", "#b8860b", "#d9480f"],
};

export interface FrameView {
  key: string; // changes whenever the data to draw changes
  parts: Partial<Record<PartName, PartData>>;
  lines: LineData;
  slice: Record<Quantity, Uint8Array>; // per layer and cross-section triangle
  alphaDeg: number;
}

export interface ViewOptions {
  quantity: Quantity;
  bodies: Bodies;
  lines: boolean;
  slice: boolean;
  layer: number;
  half: boolean; // show the lower half with the mid-stack cross-section on top
  visible: Record<PartName, boolean>;
  edges: boolean;
}

interface Props {
  frame: FrameView;
  sliceGeo: SliceGeo;
  mirror: boolean;
  scales: Scales;
  opts: ViewOptions;
  theme: "dark" | "light";
  lookFromDeg: number; // direction the camera starts from (centre of the cut)
  radiusMm: number;
  probe?: [number, number, number] | null; // marker, mm
  onProbe?: (p: [number, number, number]) => void;
  dimmed?: boolean;
  testId?: string;
}

const BG = { dark: 0x101114, light: 0xffffff };
const EDGE = { dark: 0xffffff, light: 0x141414 };
const GHOST = { dark: 0x9aa4b5, light: 0x5b6472 };

function linearLut(stops: string[]): Float32Array {
  const lut = colorLut(stops), lin = new Float32Array(256 * 3), c = new THREE.Color();
  for (let v = 0; v < 256; v++) {
    c.setRGB(lut[4 * v] / 255, lut[4 * v + 1] / 255, lut[4 * v + 2] / 255, THREE.SRGBColorSpace);
    lin[3 * v] = c.r; lin[3 * v + 1] = c.g; lin[3 * v + 2] = c.b;
  }
  return lin;
}

interface Pick { mesh: THREE.Mesh; byteAt: (face: THREE.Face, faceIndex: number) => number; label: string }
interface Built { group: THREE.Group; picks: Pick[] }

function disposeGroup(g: THREE.Object3D) {
  g.traverse((o) => {
    const m = o as THREE.Mesh;
    m.geometry?.dispose();
    const mat = m.material as THREE.Material | THREE.Material[] | undefined;
    if (mat) (Array.isArray(mat) ? mat : [mat]).forEach((x) => x.dispose());
  });
}

function build(p: Props): Built {
  const { frame, opts, theme } = p;
  const group = new THREE.Group(), picks: Pick[] = [];
  const bodyLut = linearLut(B_RAMP[theme]);
  const mode = !p.mirror ? "whole" : opts.half ? "half" : "full";
  if (opts.bodies !== "hidden") {
    for (const name of ["stator", "rotor", "magnet"] as PartName[]) {
      const d = frame.parts[name];
      if (!d || !opts.visible[name]) continue;
      const a = assemble(d, mode);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(a.pos, 3));
      geo.setIndex(new THREE.BufferAttribute(a.index, 1));
      let mat: THREE.Material;
      if (opts.bodies === "field") {
        const bytes = d[opts.quantity], col = new Float32Array(3 * a.src.length);
        for (let i = 0; i < a.src.length; i++) { const v = 3 * bytes[a.src[i]]; col[3 * i] = bodyLut[v]; col[3 * i + 1] = bodyLut[v + 1]; col[3 * i + 2] = bodyLut[v + 2]; }
        geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
        mat = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
      } else {
        mat = new THREE.MeshBasicMaterial({ color: GHOST[theme], transparent: true, opacity: theme === "dark" ? 0.16 : 0.14, depthWrite: false, side: THREE.DoubleSide });
      }
      const mesh = new THREE.Mesh(geo, mat);
      mesh.renderOrder = opts.bodies === "ghost" ? 2 : 0;
      group.add(mesh);
      const bytes = d[opts.quantity], src = a.src;
      picks.push({ mesh, label: PART_LABEL[name], byteAt: (f) => (bytes[src[f.a]] + bytes[src[f.b]] + bytes[src[f.c]]) / 3 });
      if (opts.edges) {
        group.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo, 28),
          new THREE.LineBasicMaterial({ color: EDGE[theme], transparent: true, opacity: opts.bodies === "ghost" ? 0.3 : theme === "dark" ? 0.38 : 0.5 })));
      }
    }
  }
  if (opts.slice && p.sliceGeo.nLayers > 0) {
    const layer = Math.min(Math.max(0, opts.layer), p.sliceGeo.nLayers - 1);
    const s = sliceMesh(p.sliceGeo, layer, frame.alphaDeg);
    if (p.mirror && opts.half) for (let i = 2; i < s.pos.length; i += 3) s.pos[i] = -s.pos[i];
    const vals = frame.slice[opts.quantity], nt = p.sliceGeo.nTri, col = new Float32Array(s.pos.length);
    for (let t = 0; t < s.tri.length; t++) {
      const v = 3 * vals[layer * nt + s.tri[t]];
      for (let k = 0; k < 3; k++) { col[9 * t + 3 * k] = bodyLut[v]; col[9 * t + 3 * k + 1] = bodyLut[v + 1]; col[9 * t + 3 * k + 2] = bodyLut[v + 2]; }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(s.pos, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
    const mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide }));
    mesh.renderOrder = 1;
    group.add(mesh);
    picks.push({ mesh, label: "Slice", byteAt: (_f, fi) => vals[layer * nt + s.tri[fi]] });
  }
  if (opts.lines && frame.lines.b.length) {
    const seg = lineSegments(frame.lines, p.mirror);
    const lut = linearLut(LINE_RAMP[theme]), col = new Float32Array(3 * seg.b.length);
    for (let i = 0; i < seg.b.length; i++) { const v = 3 * seg.b[i]; col[3 * i] = lut[v]; col[3 * i + 1] = lut[v + 1]; col[3 * i + 2] = lut[v + 2]; }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(seg.pos, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
    const ls = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.95 }));
    ls.renderOrder = 3;
    group.add(ls);
  }
  return { group, picks };
}

export function Fem3dView(p: Props) {
  const host = useRef<HTMLDivElement>(null);
  const three = useRef<{ renderer: THREE.WebGLRenderer; scene: THREE.Scene; camera: THREE.PerspectiveCamera; controls: OrbitControls; root: THREE.Group; marker: THREE.Mesh } | null>(null);
  const cache = useRef(new Map<string, Built>());
  const sig = useRef("");
  const current = useRef<Built | null>(null);
  const down = useRef<[number, number] | null>(null);
  const [tip, setTip] = useState<{ x: number; y: number; text: string } | null>(null);
  const [failed, setFailed] = useState(false);
  const framed = useRef(false);
  const props = useRef(p);
  props.current = p;

  useEffect(() => {
    const el = host.current!;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    } catch {
      setFailed(true);
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(30, 1, 0.5, 20000);
    camera.up.set(0, 0, 1);
    const controls = new OrbitControls(camera, renderer.domElement);
    const root = new THREE.Group();
    const marker = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 12), new THREE.MeshBasicMaterial({ color: 0xf5b93b, depthTest: false }));
    marker.renderOrder = 10;
    marker.visible = false;
    scene.add(root, marker);
    let raf = 0;
    const render = () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; renderer.render(scene, camera); }); };
    controls.addEventListener("change", render);
    const resize = () => {
      const w = el.clientWidth, h = el.clientHeight;
      if (!w || !h) return;
      renderer.setSize(w, h, false);
      renderer.domElement.style.width = "100%";
      renderer.domElement.style.height = "100%";
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.render(scene, camera);
    };
    const ro = new ResizeObserver(resize);
    ro.observe(el);
    three.current = { renderer, scene, camera, controls, root, marker };
    resize();
    const store = cache.current;
    return () => {
      ro.disconnect();
      cancelAnimationFrame(raf);
      controls.dispose();
      for (const b of store.values()) disposeGroup(b.group);
      store.clear();
      marker.geometry.dispose();
      (marker.material as THREE.Material).dispose();
      renderer.dispose();
      renderer.domElement.remove();
      three.current = null;
    };
  }, []);

  useEffect(() => {
    const t = three.current;
    if (!t) return;
    const o = p.opts;
    const s = JSON.stringify([o, p.theme, p.mirror]);
    if (s !== sig.current) {
      for (const b of cache.current.values()) disposeGroup(b.group);
      cache.current.clear();
      sig.current = s;
    }
    let b = cache.current.get(p.frame.key);
    if (!b) {
      if (cache.current.size >= 64) {
        const [k, old] = cache.current.entries().next().value as [string, Built];
        disposeGroup(old.group);
        cache.current.delete(k);
      }
      b = build(p);
      cache.current.set(p.frame.key, b);
    }
    t.scene.background = new THREE.Color(BG[p.theme]);
    t.root.clear();
    t.root.add(b.group);
    current.current = b;
    t.marker.visible = !!p.probe;
    if (p.probe) { t.marker.position.set(...p.probe); t.marker.scale.setScalar(Math.max(0.25, p.radiusMm / 90)); }
    if (!framed.current) {
      const r = p.radiusMm, a = (p.lookFromDeg * Math.PI) / 180;
      t.camera.position.set(Math.cos(a) * r * 4.0, Math.sin(a) * r * 4.0, r * 3.3);
      t.controls.target.set(0, 0, 0);
      t.controls.update();
      framed.current = true;
    }
    t.renderer.render(t.scene, t.camera);
  }, [p.frame, p.opts, p.theme, p.mirror, p.sliceGeo, p.probe, p.radiusMm, p.lookFromDeg]); // eslint-disable-line react-hooks/exhaustive-deps

  const hit = (e: React.PointerEvent) => {
    const t = three.current, b = current.current;
    if (!t || !b) return null;
    const r = t.renderer.domElement.getBoundingClientRect();
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), t.camera);
    const h = ray.intersectObjects(b.picks.map((x) => x.mesh), false)[0];
    if (!h?.face || h.faceIndex == null) return null;
    const src = b.picks.find((x) => x.mesh === h.object)!;
    return { h, src, x: e.clientX - r.left, y: e.clientY - r.top };
  };
  const onMove = (e: React.PointerEvent) => {
    if (e.buttons) { setTip(null); return; }
    const q = hit(e);
    if (!q) { setTip(null); return; }
    const pr = props.current;
    const byte = q.src.byteAt(q.h.face!, q.h.faceIndex!);
    const v = byteValue(pr.opts.quantity, byte, pr.scales);
    const top = byte >= 254.5 ? "≥ " : "";
    setTip({ x: q.x, y: q.y, text: `${q.src.label}: ${top}${formatValue(pr.opts.quantity, v)} at z = ${Math.abs(q.h.point.z).toFixed(1)} mm` });
  };
  const onUp = (e: React.PointerEvent) => {
    const d = down.current;
    down.current = null;
    if (!d || Math.hypot(e.clientX - d[0], e.clientY - d[1]) > 4) return;
    const q = hit(e);
    if (q) props.current.onProbe?.([q.h.point.x, q.h.point.y, q.h.point.z]);
  };

  if (failed) return <div className="muted">This browser could not start WebGL, so the 3D picture cannot be drawn. The numbers are still valid.</div>;
  return (
    <div className={`f3-canvas ${p.dimmed ? "dimmed" : ""}`} ref={host} data-testid={p.testId} onPointerMove={onMove} onPointerLeave={() => setTip(null)}
      onPointerDown={(e) => { down.current = [e.clientX, e.clientY]; }} onPointerUp={onUp}
      role="img" aria-label="3D picture of the motor with the solved magnetic field">
      {tip && <div className="f3-tip" style={{ left: Math.min(tip.x + 14, (host.current?.clientWidth ?? 400) - 250), top: tip.y + 14 }}>{tip.text}</div>}
    </div>
  );
}
