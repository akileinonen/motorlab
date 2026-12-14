// three.js canvas: the solid parts of the motor, cut open, coloured by flux density.
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { B_RAMP } from "../fem/FemMap";
import { colorLut } from "../fem/femdata";
import { assemble, type PartData } from "./fem3ddata";

export type PartName = "stator" | "rotor" | "magnet";
export const PART_LABEL: Record<PartName, string> = { stator: "Stator iron", rotor: "Rotor iron", magnet: "Magnets" };

interface Props {
  parts: Partial<Record<PartName, PartData>>;
  mirror: boolean;
  half: boolean; // show the lower half with the mid-stack cross-section on top
  visible: Record<PartName, boolean>;
  edges: boolean;
  bScale: number;
  theme: "dark" | "light";
  lookFromDeg: number; // direction the camera starts from (centre of the cut)
  radiusMm: number;
  dimmed?: boolean;
  testId?: string;
}

const BG = { dark: 0x101114, light: 0xffffff };
const EDGE = { dark: 0xffffff, light: 0x141414 };

export function Fem3dView(p: Props) {
  const host = useRef<HTMLDivElement>(null);
  const three = useRef<{ renderer: THREE.WebGLRenderer; scene: THREE.Scene; camera: THREE.PerspectiveCamera; controls: OrbitControls; root: THREE.Group; render: () => void } | null>(null);
  const pick = useRef<{ mesh: THREE.Mesh; b: Uint8Array; name: PartName }[]>([]);
  const [tip, setTip] = useState<{ x: number; y: number; text: string } | null>(null);
  const [failed, setFailed] = useState(false);
  const framed = useRef(false);

  // renderer, once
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
    controls.enableDamping = false;
    const root = new THREE.Group();
    scene.add(root);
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
    three.current = { renderer, scene, camera, controls, root, render };
    resize();
    return () => {
      ro.disconnect();
      cancelAnimationFrame(raf);
      controls.dispose();
      root.traverse((o) => { const m = o as THREE.Mesh; m.geometry?.dispose(); (m.material as THREE.Material | undefined)?.dispose?.(); });
      renderer.dispose();
      renderer.domElement.remove();
      three.current = null;
    };
  }, []);

  // geometry
  useEffect(() => {
    const t = three.current;
    if (!t) return;
    t.scene.background = new THREE.Color(BG[p.theme]);
    for (const o of [...t.root.children]) {
      t.root.remove(o);
      const m = o as THREE.Mesh;
      m.geometry?.dispose();
      (m.material as THREE.Material).dispose();
    }
    pick.current = [];
    const lut = colorLut(B_RAMP[p.theme]);
    const lin = new Float32Array(256 * 3), c = new THREE.Color();
    for (let v = 0; v < 256; v++) {
      c.setRGB(lut[4 * v] / 255, lut[4 * v + 1] / 255, lut[4 * v + 2] / 255, THREE.SRGBColorSpace);
      lin[3 * v] = c.r; lin[3 * v + 1] = c.g; lin[3 * v + 2] = c.b;
    }
    const mode = !p.mirror ? "whole" : p.half ? "half" : "full";
    for (const name of ["stator", "rotor", "magnet"] as PartName[]) {
      const d = p.parts[name];
      if (!d || !p.visible[name]) continue;
      const a = assemble(d, mode);
      const col = new Float32Array(3 * a.b.length);
      for (let i = 0; i < a.b.length; i++) { const v = 3 * a.b[i]; col[3 * i] = lin[v]; col[3 * i + 1] = lin[v + 1]; col[3 * i + 2] = lin[v + 2]; }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(a.pos, 3));
      geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
      geo.setIndex(new THREE.BufferAttribute(a.index, 1));
      const mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }));
      t.root.add(mesh);
      pick.current.push({ mesh, b: a.b, name });
      if (p.edges) {
        const lines = new THREE.LineSegments(new THREE.EdgesGeometry(geo, 28),
          new THREE.LineBasicMaterial({ color: EDGE[p.theme], transparent: true, opacity: p.theme === "dark" ? 0.38 : 0.5 }));
        t.root.add(lines);
      }
    }
    if (!framed.current && pick.current.length) {
      const r = p.radiusMm, a = (p.lookFromDeg * Math.PI) / 180;
      t.camera.position.set(Math.cos(a) * r * 4.0, Math.sin(a) * r * 4.0, r * 3.3);
      t.controls.target.set(0, 0, 0);
      t.controls.update();
      framed.current = true;
    }
    t.renderer.render(t.scene, t.camera);
  }, [p.parts, p.mirror, p.half, p.visible, p.edges, p.theme, p.radiusMm, p.lookFromDeg]);

  const onMove = (e: React.PointerEvent) => {
    const t = three.current;
    if (!t || e.buttons) { setTip(null); return; }
    const r = t.renderer.domElement.getBoundingClientRect();
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), t.camera);
    const hit = ray.intersectObjects(pick.current.map((x) => x.mesh), false)[0];
    if (!hit?.face) { setTip(null); return; }
    const src = pick.current.find((x) => x.mesh === hit.object)!;
    const bT = ((src.b[hit.face.a] + src.b[hit.face.b] + src.b[hit.face.c]) / 3 / 255) * p.bScale;
    const z = hit.point.z;
    setTip({ x: e.clientX - r.left, y: e.clientY - r.top, text: `${PART_LABEL[src.name]}: ${bT >= p.bScale * 0.995 ? "≥ " : ""}${bT.toFixed(2)} T at z = ${z.toFixed(1)} mm` });
  };

  if (failed) return <div className="muted">This browser could not start WebGL, so the 3D picture cannot be drawn. The numbers above are still valid.</div>;
  return (
    <div className={`f3-canvas ${p.dimmed ? "dimmed" : ""}`} ref={host} data-testid={p.testId} onPointerMove={onMove} onPointerLeave={() => setTip(null)}
      role="img" aria-label="3D picture of the motor cut open, coloured by flux density">
      {tip && <div className="f3-tip" style={{ left: Math.min(tip.x + 14, (host.current?.clientWidth ?? 400) - 230), top: tip.y + 14 }}>{tip.text}</div>}
    </div>
  );
}
