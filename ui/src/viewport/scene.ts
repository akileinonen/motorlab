// three.js scene of the motor. Millimeters, motor axis = Z, angles counter-
// clockwise from +X seen from +Z (the core's convention).
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { MATERIAL, PHASE_COLOR } from "../colors";
import { drawable } from "../geometry";
import type { Selection, ViewOptions } from "../store";
import type { Coil, Geometry, PhaseName, WindingSpec } from "../types";
import { lapCoil, toothCoil } from "./coils";
import { gapPolarity, sampleWave, toothHarmonic, toothMmf } from "./mmf";
import { arc, circle, magnetPolygon, sectionDims, slotPolygon, statorProfile, toothAt, toothPolygon, type Pt, type SectionDims } from "./profile";

export type CutMode = "half" | "mid";
export type Theme = "dark" | "light";
export interface BuildInput {
  geometry: Geometry;
  winding: WindingSpec;
  coils: Coil[] | null;
}
export interface SceneStats { coilCount: number; slotCount: number; magnetCount: number }
/** Phase currents and torque over one electrical period, tabulated against the rotor angle. */
export interface DriveData {
  periodDeg: number; // mechanical degrees per electrical period (360 / pole pairs)
  currents: [number[], number[], number[]]; // phase-winding currents A, B, C [A]
  torque: number[]; // [N m]
  iMax: number; // largest |phase current| in the table
}
export interface AnimState {
  running: boolean;
  energized: boolean;
  rotorAngleDeg: number; // mechanical, slider + spin
  thetaEDeg: number; // position within the electrical period, 0..360
  currents: [number, number, number];
  torque: number | null;
  toothMmf: number[]; // ampere-turns per tooth, + = outward
  leadDeg: number | null; // electrical angle by which the stator field leads the magnets
}

const DIRECTION_COLOR = { pos: "#d28e05", neg: "#9887ef" }; // sign +1 / -1
const BG: Record<Theme, string> = { dark: "#14161a", light: "#eef0f3" };
const ACCENT: Record<Theme, string> = { dark: "#ffd34d", light: "#b26a00" };

function shapeOf(outer: Pt[], holes: Pt[][] = []): THREE.Shape {
  const s = new THREE.Shape(outer.map(([x, y]) => new THREE.Vector2(x, y)));
  for (const h of holes) s.holes.push(new THREE.Path(h.map(([x, y]) => new THREE.Vector2(x, y))));
  return s;
}

function extrude(outer: Pt[], holes: Pt[][], length: number, z0 = -length / 2): THREE.BufferGeometry {
  const g = new THREE.ExtrudeGeometry(shapeOf(outer, holes), { depth: length, bevelEnabled: false, steps: 1 });
  g.translate(0, 0, z0);
  return g;
}

const labelCache = new Map<string, THREE.CanvasTexture>();
function labelTexture(text: string, style: "slot" | "tooth" | "pole", theme: Theme): THREE.CanvasTexture {
  const key = `${text}|${style}|${theme}`;
  const hit = labelCache.get(key);
  if (hit) return hit;
  const c = document.createElement("canvas");
  c.width = c.height = 96;
  const x = c.getContext("2d")!;
  const fg = theme === "dark" ? "#ffffff" : "#111111";
  const bg = theme === "dark" ? "rgba(20,22,26,0.82)" : "rgba(255,255,255,0.88)";
  x.textAlign = "center";
  x.textBaseline = "middle";
  if (style === "tooth") {
    x.fillStyle = bg;
    x.strokeStyle = fg;
    x.lineWidth = 4;
    x.beginPath();
    x.roundRect(8, 22, 80, 52, 14);
    x.fill();
    x.stroke();
    x.fillStyle = fg;
    x.font = `600 ${text.length > 3 ? 28 : 34}px system-ui, sans-serif`;
    x.fillText(text, 48, 50);
  } else if (style === "slot") {
    x.fillStyle = bg;
    x.beginPath();
    x.arc(48, 48, 34, 0, 2 * Math.PI);
    x.fill();
    x.fillStyle = fg;
    x.font = `600 ${text.length > 2 ? 34 : 42}px system-ui, sans-serif`;
    x.fillText(text, 48, 51);
  } else {
    x.fillStyle = "#ffffff";
    x.font = "700 60px system-ui, sans-serif";
    x.fillText(text, 48, 52);
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  labelCache.set(key, t);
  return t;
}

/** Flat arrow in the XY plane pointing along +X, one unit long. */
function arrowGeometry(): THREE.BufferGeometry {
  const s = new THREE.Shape();
  const hw = 0.11, head = 0.34, hh = 0.3;
  s.moveTo(-0.5, -hw); s.lineTo(0.5 - head, -hw); s.lineTo(0.5 - head, -hh); s.lineTo(0.5, 0);
  s.lineTo(0.5 - head, hh); s.lineTo(0.5 - head, hw); s.lineTo(-0.5, hw); s.closePath();
  return new THREE.ShapeGeometry(s);
}

interface CapGroup { color: THREE.Color; meshes: THREE.Mesh[] }
interface ArrowEntry { mesh: THREE.Mesh; qPos: THREE.Quaternion; qNeg: THREE.Quaternion; size: number }
interface CoilEntry {
  mesh: THREE.Mesh; mat: THREE.MeshStandardMaterial; arrows: ArrowEntry[]; coil: Coil; index: number;
  focus: number; vis: boolean; dim: boolean; // set by applyStyles, used by applyDrive
}
const DARK_COIL = new THREE.Color("#20242b");
const TMP = new THREE.Color();

export class MotorScene {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(32, 1, 0.1, 5000);
  readonly controls: OrbitControls;
  stats: SceneStats = { coilCount: 0, slotCount: 0, magnetCount: 0 };
  onStats?: (s: SceneStats) => void;
  /** Called when the animation state changes (throttled to about 15 Hz while running). */
  onAnim?: (s: AnimState) => void;
  anim: AnimState | null = null;
  private drive: DriveData | null = null;
  private fMax = 0; // largest tooth MMF over the period, for a steady color scale
  private toothTips: { mesh: THREE.Mesh; mat: THREE.MeshStandardMaterial }[] = [];
  private lastEmit = 0;

  private root = new THREE.Group();
  private statorGroup = new THREE.Group();
  private rotorGroup = new THREE.Group();
  private coilGroup = new THREE.Group();
  private labelGroup = new THREE.Group();
  private overlayGroup = new THREE.Group();
  private ironRotor: THREE.Object3D[] = [];
  private magnets: { mesh: THREE.Mesh; mat: THREE.MeshStandardMaterial; north: boolean }[] = [];
  private poleLabels: THREE.Sprite[] = [];
  private coils: CoilEntry[] = [];
  private statorMesh: THREE.Mesh | null = null;
  private slotMeshes: THREE.Mesh[] = [];
  private toothMeshes: THREE.Mesh[] = [];
  private clipMats: THREE.Material[] = [];
  private arrowMats: THREE.Material[] = [];
  private fitSize = 1;
  private capGroup = new THREE.Group();
  private capObjects: THREE.Object3D[] = [];
  private toothLabels: THREE.Sprite[] = [];
  private slotLabels: THREE.Sprite[] = [];
  private dims: SectionDims | null = null;
  private input: BuildInput | null = null;
  private view: ViewOptions | null = null;
  private cut: CutMode = "half";
  private theme: Theme = "dark";
  private selection: Selection = null;
  private hover: Selection = null;
  private bound = 50;
  private zTop = 10;
  private spinAngle = 0;
  private raf = 0;
  private lastT = 0;
  private needs = false;
  private disposed = false;
  private headlight = new THREE.DirectionalLight(0xffffff, 1.5);
  private fill = new THREE.DirectionalLight(0xffffff, 0.7);
  private hemi = new THREE.HemisphereLight(0xffffff, 0x444444, 1.1);
  private raycaster = new THREE.Raycaster();
  private planes: Record<CutMode, THREE.Plane> = {
    half: new THREE.Plane(new THREE.Vector3(0, -1, 0), 0),
    mid: new THREE.Plane(new THREE.Vector3(0, 0, -1), 0),
  };
  private fitted = false;

  constructor(private host: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, stencil: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.localClippingEnabled = true;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    host.appendChild(this.renderer.domElement);
    this.renderer.domElement.style.display = "block";
    this.camera.up.set(0, 1, 0);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = false;
    this.controls.addEventListener("change", () => this.invalidate());
    this.scene.add(this.root, this.hemi, this.camera);
    this.camera.add(this.headlight, this.fill);
    this.headlight.position.set(0.4, 0.7, 1);
    this.fill.position.set(-1, -0.4, 0.3);
    this.root.add(this.statorGroup, this.rotorGroup, this.coilGroup, this.labelGroup, this.overlayGroup, this.capGroup);
    this.setTheme("dark");
    this.resize();
  }

  // ---- lifecycle --------------------------------------------------------
  invalidate() {
    this.needs = true;
    if (!this.raf && !this.disposed) this.raf = requestAnimationFrame(this.frame);
  }

  private frame = (t: number) => {
    this.raf = 0;
    if (this.disposed) return;
    const spinning = !!this.view?.spin;
    if (spinning) {
      // one electrical period every 2.5 s at speed 1, whatever the pole count
      const dt = this.lastT ? Math.min(0.1, (t - this.lastT) / 1000) : 0;
      const pp = Math.max(1, (this.dims?.poles ?? 2) / 2);
      const omega = ((2 * Math.PI) / pp / 2.5) * (this.view?.animSpeed ?? 1);
      this.spinAngle = (this.spinAngle + dt * omega) % (2 * Math.PI);
      this.applyRotor();
      this.applyDrive(t);
      this.lastT = t;
    } else this.lastT = 0;
    if (this.needs || spinning) {
      this.needs = false;
      this.renderer.render(this.scene, this.camera);
    }
    // nothing to draw while the pane is hidden; resize() starts the loop again
    if (spinning && this.host.clientWidth >= 2) this.raf = requestAnimationFrame(this.frame);
  };

  resize() {
    const w = this.host.clientWidth, h = this.host.clientHeight;
    if (w < 2 || h < 2) return; // the pane is hidden: keep the last size, the loop idles (see frame)
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = "100%";
    this.renderer.domElement.style.height = "100%";
    const before = this.camera.aspect;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    // a pane that changed shape would crop the motor: keep the viewing direction and fit again
    if (this.fitted && Math.abs(before - w / h) > 0.02 * before) this.refit();
    this.invalidate();
  }

  dispose() {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.clear();
    this.controls.dispose();
    this.renderer.dispose();
    this.renderer.forceContextLoss?.();
    this.renderer.domElement.remove();
  }

  private clear() {
    this.clearCaps();
    for (const grp of [this.statorGroup, this.rotorGroup, this.coilGroup, this.labelGroup, this.overlayGroup]) {
      grp.traverse((o) => {
        const m = o as THREE.Mesh;
        if (m.geometry) m.geometry.dispose();
        const mat = (m as { material?: THREE.Material | THREE.Material[] }).material;
        if (mat) (Array.isArray(mat) ? mat : [mat]).forEach((x) => x.dispose());
      });
      grp.clear();
    }
    this.coils = [];
    this.magnets = [];
    this.poleLabels = [];
    this.ironRotor = [];
    this.slotMeshes = [];
    this.toothMeshes = [];
    this.clipMats = [];
    this.arrowMats = [];
    this.toothTips = [];
    this.fMax = 0;
    this.statorMesh = null;
  }

  // ---- build ------------------------------------------------------------
  /** Rebuild all meshes. Returns false (and keeps the previous model) when the geometry cannot be drawn. */
  build(input: BuildInput): boolean {
    if (!drawable(input.geometry)) return false;
    const g = input.geometry;
    const d = sectionDims(g);
    this.clear();
    this.dims = d;
    this.input = input;
    const std = (color: string, o: Partial<THREE.MeshStandardMaterialParameters> = {}) => {
      const m = new THREE.MeshStandardMaterial({ color, roughness: 0.78, metalness: 0.08, ...o });
      this.clipMats.push(m);
      return m;
    };
    const edges = (geom: THREE.BufferGeometry, parent: THREE.Object3D) => {
      const lm = new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.28 });
      this.clipMats.push(lm);
      const l = new THREE.LineSegments(new THREE.EdgesGeometry(geom, 28), lm);
      l.raycast = () => {};
      parent.add(l);
    };

    // stator
    const sp = statorProfile(g);
    const sg = extrude(sp.outer, sp.holes, d.L);
    this.statorMesh = new THREE.Mesh(sg, std(MATERIAL.steel));
    this.statorMesh.userData.kind = "stator";
    this.statorGroup.add(this.statorMesh);
    edges(sg, this.statorGroup);

    // highlight volumes for slots and teeth (hidden until selected)
    for (let s = 0; s < d.Q; s++) {
      const mk = (poly: Pt[], grow: number) => {
        const m = new THREE.Mesh(extrude(poly, [], d.L + grow), new THREE.MeshBasicMaterial({
          color: ACCENT[this.theme], transparent: true, opacity: 0.5, depthTest: false, depthWrite: false,
        }));
        this.clipMats.push(m.material as THREE.Material);
        m.visible = false;
        m.renderOrder = 5;
        this.overlayGroup.add(m);
        return m;
      };
      const sm = mk(slotPolygon(d, s), 0.2);
      sm.userData.pick = { kind: "slot", index: s } satisfies Selection;
      this.slotMeshes.push(sm);
      this.toothMeshes.push(mk(toothPolygon(d, s), 0.2));
    }

    // tooth-tip tints: thin shells on the gap face of each tooth, colored by the stator MMF
    {
      const sg2 = Math.sign(d.Rt - d.Rs) || 1;
      const eps = Math.min(0.05, 0.12 * Math.abs(d.Rs - d.Rm));
      const r0 = d.Rs - sg2 * eps, r1 = d.Rt - sg2 * 0.02;
      for (let t = 0; t < d.Q; t++) {
        const c = (t + 0.5) * d.pitch;
        const poly: Pt[] = [...arc(r0, c - d.aTip, c + d.aTip), ...arc(r1, c + d.aTip, c - d.aTip)];
        const mat = std(MATERIAL.steel, { roughness: 0.6 });
        const mesh = new THREE.Mesh(extrude(poly, [], d.L + Math.min(0.8, 0.04 * d.L)), mat); // slightly proud of the end faces
        mesh.visible = false;
        mesh.raycast = () => {};
        this.statorGroup.add(mesh);
        this.toothTips.push({ mesh, mat });
      }
    }

    // rotor iron
    const n = Math.max(96, 4 * g.poles);
    const ring = extrude(circle(Math.max(d.Rr, d.Rrb), n), [circle(Math.min(d.Rr, d.Rrb), n)], d.L);
    const ringMesh = new THREE.Mesh(ring, std(MATERIAL.rotorSteel));
    ringMesh.userData.kind = "rotor";
    this.rotorGroup.add(ringMesh);
    edges(ring, this.rotorGroup);
    this.ironRotor.push(ringMesh, this.rotorGroup.children[this.rotorGroup.children.length - 1]);
    if (d.inner) {
      const sh = new THREE.CylinderGeometry(d.Rrb, d.Rrb, d.L * 1.5 + 2 * d.Rrb, 48);
      sh.rotateX(Math.PI / 2);
      const shaft = new THREE.Mesh(sh, std(MATERIAL.shaft, { roughness: 0.55 }));
      shaft.userData.kind = "rotor";
      this.rotorGroup.add(shaft);
      this.ironRotor.push(shaft);
    }
    // magnets
    const rMag = (d.Rr + d.Rm) / 2;
    const magW = ((g.magnet_arc_ratio * 2 * Math.PI) / g.poles) * rMag;
    for (let k = 0; k < g.poles; k++) {
      // Magnet 0 is magnetized radially outward (the core's field model). Its face on the air gap
      // is therefore a north face for an inner rotor and a south face for an outer rotor.
      const north = (k % 2 === 0) === d.inner;
      const mat = std(north ? MATERIAL.magnetN : MATERIAL.magnetS, { roughness: 0.7 });
      const mesh = new THREE.Mesh(extrude(magnetPolygon(g, k), [], d.L), mat);
      mesh.userData.pick = { kind: "magnet", index: k } satisfies Selection;
      this.rotorGroup.add(mesh);
      this.magnets.push({ mesh, mat, north });
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
        map: labelTexture(north ? "N" : "S", "pole", this.theme), depthTest: false, depthWrite: false, transparent: true,
      }));
      const a = (k * 2 * Math.PI) / g.poles;
      const sz = Math.max(0.8, Math.min(magW * 0.7, Math.abs(d.Rm - d.Rr) * 1.1));
      sprite.scale.set(sz, sz, 1);
      sprite.position.set(rMag * Math.cos(a), rMag * Math.sin(a), d.L / 2 + 0.05);
      sprite.renderOrder = 9;
      sprite.raycast = () => {};
      this.rotorGroup.add(sprite);
      this.poleLabels.push(sprite);
    }

    // coils
    let zTop = d.L / 2;
    const coils = input.coils ?? [];
    const endClear = Math.max(0.2, Math.min(input.winding.end_extension * 1e3, 6) * 0.5);
    const arrowGeo = arrowGeometry();
    coils.forEach((c, i) => {
      const span = (((c.slot_out - c.slot_in) % d.Q) + d.Q) % d.Q;
      const solid = span === 1
        ? toothCoil(d, c.slot_in, input.winding.layers, endClear)
        : lapCoil(d, c.slot_in, span, input.winding.layers, endClear + 0.5 * input.winding.end_extension * 1e3);
      zTop = Math.max(zTop, solid.zMax);
      const mat = std(MATERIAL.copper, { roughness: 0.6 });
      const mesh = new THREE.Mesh(solid.geometry, mat);
      mesh.userData.pick = { kind: "coil", index: i } satisfies Selection;
      this.coilGroup.add(mesh);
      const arrows = solid.arrows.map((a) => {
        const am = new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide });
        this.arrowMats.push(am);
        const cone = new THREE.Mesh(arrowGeo.clone(), am);
        cone.scale.setScalar(a.size);
        // a.dir is the sense of current that flows toward +Z in slot_in (core convention:
        // that is positive phase current in a sign +1 coil)
        const quat = (sgn: number) => {
          const dir = a.dir.clone().multiplyScalar(sgn).normalize();
          const side = new THREE.Vector3().crossVectors(a.normal, dir);
          return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(dir, side, a.normal));
        };
        cone.position.copy(a.pos).addScaledVector(a.normal, 0.06);
        cone.raycast = () => {};
        cone.renderOrder = 3;
        this.coilGroup.add(cone);
        return { mesh: cone, qPos: quat(1), qNeg: quat(-1), size: a.size };
      });
      this.coils.push({ mesh, mat, arrows, coil: c, index: i, focus: 0, vis: true, dim: false });
    });
    arrowGeo.dispose();
    this.zTop = zTop;
    this.bound = Math.hypot(d.Rout, zTop);
    this.buildLabels();
    this.stats = { coilCount: this.coils.length, slotCount: d.Q, magnetCount: g.poles };
    this.onStats?.(this.stats);
    this.applyView();
    this.applyStyles();
    const size = d.Rout + d.L;
    if (!this.fitted) { this.setCamera("iso"); this.fitted = true; }
    else if (Math.abs(size - this.fitSize) > 0.08 * this.fitSize) this.refit(); // e.g. another preset
    this.fitSize = size;
    this.invalidate();
    return true;
  }

  private buildLabels() {
    const d = this.dims, input = this.input;
    this.labelGroup.traverse((o) => { const s = o as THREE.Sprite; if (s.isSprite) s.material.dispose(); });
    this.labelGroup.clear();
    this.toothLabels = [];
    this.slotLabels = [];
    if (!d || !input) return;
    const concentrated = !!input.coils?.length && input.coils.every((c) => (((c.slot_out - c.slot_in) % d.Q) + d.Q) % d.Q === 1);
    const pitchLen = Math.min(d.Rb, d.Rt) * d.pitch;
    const sz = Math.max(0.8, Math.min(pitchLen * 0.5, 0.11 * d.Rout));
    const mk = (text: string, style: "slot" | "tooth", r: number, a: number, scale: number) => {
      const s = new THREE.Sprite(new THREE.SpriteMaterial({
        map: labelTexture(text, style, this.theme), depthTest: false, depthWrite: false, transparent: true,
      }));
      s.scale.set(scale, scale, 1);
      s.position.set(r * Math.cos(a), r * Math.sin(a), 0);
      s.renderOrder = 10;
      s.raycast = () => {};
      this.labelGroup.add(s);
      return s;
    };
    const rSlot = (d.Rb + d.Ry) / 2;
    // tooth labels sit on the yoke-side third of the coil, leaving the gap side for the current arrow
    const rTooth = d.Rb + (d.Rt - d.Rb) * 0.3;
    // past 36 slots a label per slot is too small to read: number slot 1 and every step-th one, larger
    const step = d.Q > 36 ? Math.ceil(d.Q / 24) : 1;
    const big = Math.min(step, 2.4);
    for (let s = 0; s < d.Q; s++) {
      if (s % step) continue;
      this.slotLabels.push(mk(String(s + 1), "slot", rSlot, s * d.pitch, sz * big));
      if (concentrated) this.toothLabels.push(mk(`T${s + 1}`, "tooth", rTooth, (s + 0.5) * d.pitch, sz * 1.1 * Math.min(big, 1.6)));
    }
  }

  // ---- state ------------------------------------------------------------
  setTheme(theme: Theme) {
    if (theme !== this.theme || !this.scene.background) {
      this.theme = theme;
      this.scene.background = new THREE.Color(BG[theme]);
      this.hemi.intensity = theme === "dark" ? 0.8 : 1.0;
      this.headlight.intensity = theme === "dark" ? 1.25 : 1.3;
      this.fill.intensity = 0.45;
      if (this.input) { this.buildLabels(); this.applyView(); this.applyStyles(); }
      for (const m of [...this.slotMeshes, ...this.toothMeshes]) (m.material as THREE.MeshBasicMaterial).color.set(ACCENT[theme]);
      this.invalidate();
    }
  }

  setView(view: ViewOptions, cut: CutMode) {
    const prev = this.view;
    this.view = view;
    this.cut = cut;
    this.applyView();
    this.applyStyles();
    if (prev && prev.explode !== view.explode) this.refit();
    this.invalidate();
  }

  setHighlight(selection: Selection, hover: Selection) {
    this.selection = selection;
    this.hover = hover;
    this.applyStyles();
    this.invalidate();
  }

  private activePlane(): THREE.Plane | null {
    return this.view?.sectionCut ? this.planes[this.cut] : null;
  }

  /** Sprites are not clipped by the section plane, so hide the ones that sit in the removed half. */
  private hideClipped(sprites: THREE.Sprite[], on: boolean) {
    const plane = this.activePlane();
    const p = new THREE.Vector3();
    for (const s of sprites) {
      s.visible = on;
      if (on && plane && this.cut === "half") {
        s.getWorldPosition(p);
        if (plane.distanceToPoint(p) < -1e-6) s.visible = false;
      }
    }
  }

  /** Mechanical rotor angle in degrees: slider value plus the running animation. */
  private rotorAngleDeg(): number {
    return (this.view?.rotorAngleDeg ?? 0) + THREE.MathUtils.radToDeg(this.spinAngle);
  }

  setDrive(drive: DriveData | null) {
    this.drive = drive;
    this.fMax = 0;
    this.applyStyles();
    this.invalidate();
  }

  private coilCurrents(alphaDeg: number): [number, number, number] {
    const dr = this.drive!;
    return [0, 1, 2].map((k) => sampleWave(dr.currents[k], alphaDeg, dr.periodDeg)) as [number, number, number];
  }

  private mmfAt(i: [number, number, number]): number[] {
    const inp = this.input!, d = this.dims!;
    const a = Math.max(1, inp.winding.parallel_paths);
    return toothMmf(inp.coils ?? [], d.Q, inp.winding.turns_per_coil, { A: i[0] / a, B: i[1] / a, C: i[2] / a });
  }

  /** Coil glow, current arrows and tooth-tip polarity for the present rotor angle. Cheap: no geometry work. */
  private applyDrive(now = performance.now()) {
    const v = this.view, d = this.dims, dr = this.drive;
    if (!v || !d) return;
    const on = !!(dr && v.energize && this.coils.length && this.input?.coils);
    const alpha = this.rotorAngleDeg();
    const cur: [number, number, number] = on ? this.coilCurrents(alpha) : [0, 0, 0];
    const pc = PHASE_COLOR[this.theme];
    const arrowColor = this.theme === "dark" ? "#ffffff" : "#15171b";
    for (const c of this.coils) {
      const ph = c.coil.phase as PhaseName;
      const rel = on ? cur["ABC".indexOf(ph)] / dr!.iMax : 0; // signed, -1..1
      const mag = Math.min(1, Math.abs(rel));
      const flow = c.coil.sign * (rel >= 0 ? 1 : -1); // +1: current toward +Z in slot_in
      const hue = v.colorBy === "phase" ? pc[ph]
        : on ? (mag < 0.03 ? "#6b7078" : flow > 0 ? DIRECTION_COLOR.pos : DIRECTION_COLOR.neg)
          : c.coil.sign > 0 ? DIRECTION_COLOR.pos : DIRECTION_COLOR.neg;
      if (on) {
        c.mat.color.set(hue).lerp(DARK_COIL, 0.6);
        c.mat.emissive.set(hue);
        c.mat.emissiveIntensity = Math.min(1.3, 0.08 + 0.92 * mag + c.focus);
      } else {
        c.mat.color.set(hue);
        c.mat.emissive.set(c.focus ? hue : "#000000");
        c.mat.emissiveIntensity = c.focus;
      }
      for (const a of c.arrows) {
        const m = a.mesh;
        (m.material as THREE.MeshBasicMaterial).color.set(arrowColor);
        if (on) {
          m.visible = c.vis && !c.dim && mag > 0.06;
          m.quaternion.copy(flow > 0 ? a.qPos : a.qNeg);
          m.scale.setScalar(a.size * (0.45 + 0.55 * mag));
        } else {
          m.visible = c.vis && !c.dim;
          m.quaternion.copy(c.coil.sign > 0 ? a.qPos : a.qNeg);
          m.scale.setScalar(a.size);
        }
      }
    }
    let F: number[] = [];
    let lead: number | null = null;
    if (on) {
      if (!this.fMax) {
        const n = dr!.currents[0].length;
        for (let k = 0; k < n; k += Math.max(1, Math.floor(n / 72))) {
          const a = (k / n) * dr!.periodDeg;
          for (const f of this.mmfAt(this.coilCurrents(a))) this.fMax = Math.max(this.fMax, Math.abs(f));
        }
        this.fMax = Math.max(this.fMax, 1e-12);
      }
      F = this.mmfAt(cur);
      const pp = d.poles / 2;
      const [re, im] = toothHarmonic(F, pp);
      if (Math.hypot(re, im) > 0.02 * this.fMax) {
        // F ~ cos(pp*(theta - thetaOut)); magnet 0 (outward magnetized) is centerd at alpha
        const e = -THREE.MathUtils.radToDeg(Math.atan2(im, re)) - pp * alpha;
        lead = ((((e + 180) % 360) + 360) % 360) - 180;
      }
    }
    this.toothTips.forEach((tt, t) => {
      tt.mesh.visible = on && v.showStator;
      if (!on) return;
      const pol = gapPolarity(F[t], d.inner) / this.fMax; // > 0: flux leaves the tooth into the gap
      const k = Math.min(1, Math.abs(pol));
      TMP.set(pol >= 0 ? MATERIAL.magnetN : MATERIAL.magnetS);
      tt.mat.color.set(MATERIAL.steel).lerp(TMP, Math.min(1, 0.15 + 0.85 * k));
      tt.mat.emissive.copy(TMP);
      tt.mat.emissiveIntensity = 0.9 * k;
    });
    const periodDeg = dr ? dr.periodDeg : 360 / Math.max(1, d.poles / 2);
    this.anim = {
      running: !!v.spin, energized: on, rotorAngleDeg: ((alpha % 360) + 360) % 360,
      thetaEDeg: ((((alpha / periodDeg) % 1) + 1) % 1) * 360,
      currents: cur, torque: on ? sampleWave(dr!.torque, alpha, dr!.periodDeg) : null, toothMmf: F, leadDeg: lead,
    };
    if (!v.spin || now - this.lastEmit > 66) {
      this.lastEmit = now;
      this.onAnim?.(this.anim);
    }
  }

  private applyRotor() {
    const v = this.view, d = this.dims;
    this.rotorGroup.rotation.z = THREE.MathUtils.degToRad(this.rotorAngleDeg());
    if (v && d) {
      this.rotorGroup.updateMatrixWorld(true);
      this.hideClipped(this.poleLabels, v.showMagnets && v.showLabels && d.poles <= 64);
    }
  }

  /** Axial distance between rotor and stator for the current explode setting. */
  private explodeOffset(): number {
    const v = this.view, d = this.dims;
    return v && d ? v.explode * 1.6 * (d.L / 2 + this.zTop) : 0;
  }

  private applyView() {
    const v = this.view, d = this.dims;
    if (!v || !d) return;
    this.statorGroup.visible = v.showStator;
    for (const o of this.ironRotor) o.visible = v.showRotor;
    for (const m of this.magnets) m.mesh.visible = v.showMagnets;
    const off = this.explodeOffset();
    this.rotorGroup.position.z = off / 2;
    for (const grp of [this.statorGroup, this.coilGroup, this.labelGroup, this.overlayGroup]) grp.position.z = -off / 2;
    const cutMid = v.sectionCut && this.cut === "mid";
    const coilsShown = v.showCoils && this.coils.length > 0;
    for (const s of this.slotLabels) s.position.z = (cutMid ? off / 2 : d.L / 2) + 0.3;
    for (const s of this.toothLabels) s.position.z = (cutMid ? off / 2 : coilsShown ? this.zTop : d.L / 2) + 0.3;
    for (const s of this.poleLabels) s.position.z = (cutMid ? -off / 2 : d.L / 2) + 0.05;
    this.root.updateMatrixWorld(true);
    this.hideClipped(this.slotLabels, v.showLabels);
    this.hideClipped(this.toothLabels, v.showLabels);
    this.applyRotor();
    const planes = v.sectionCut ? [this.planes[this.cut]] : [];
    for (const m of [...this.clipMats, ...this.arrowMats]) {
      m.clippingPlanes = planes;
      if (m.side !== THREE.DoubleSide || this.clipMats.includes(m)) m.side = v.sectionCut ? THREE.DoubleSide : THREE.FrontSide;
      m.needsUpdate = true;
    }
    for (const m of this.arrowMats) m.side = THREE.DoubleSide;
  }

  // ---- section caps (stencil technique: fill the cut face of every closed solid) ----
  private clearCaps() {
    for (const o of this.capObjects) {
      o.parent?.remove(o);
      const mat = (o as THREE.Mesh).material as THREE.Material | undefined;
      mat?.dispose();
    }
    this.capObjects = [];
    this.capGroup.traverse((o) => { const m = o as THREE.Mesh; if (m.isMesh) m.geometry.dispose(); });
    this.capGroup.clear();
  }

  private rebuildCaps() {
    this.clearCaps();
    const plane = this.activePlane();
    const v = this.view;
    if (!plane || !v) return;
    const groups = new Map<string, CapGroup>();
    const add = (mesh: THREE.Mesh | null | undefined, color: THREE.Color) => {
      if (!mesh || !mesh.visible || !mesh.parent?.visible) return;
      const key = color.getHexString();
      let grp = groups.get(key);
      if (!grp) groups.set(key, (grp = { color: color.clone(), meshes: [] }));
      grp.meshes.push(mesh);
    };
    const colorOf = (m: THREE.Mesh) => (m.material as THREE.MeshStandardMaterial).color;
    if (this.statorMesh) add(this.statorMesh, colorOf(this.statorMesh));
    for (const o of this.ironRotor) if ((o as THREE.Mesh).isMesh) add(o as THREE.Mesh, colorOf(o as THREE.Mesh));
    for (const m of this.magnets) add(m.mesh, m.mat.color);
    for (const c of this.coils) if (!c.mat.transparent) add(c.mesh, c.mat.color);
    let order = 0;
    const size = 4 * (this.bound + this.explodeOffset());
    for (const grp of groups.values()) {
      order += 1;
      for (const src of grp.meshes) {
        for (const back of [true, false]) {
          const op = back ? THREE.IncrementWrapStencilOp : THREE.DecrementWrapStencilOp;
          const sm = new THREE.MeshBasicMaterial({
            depthWrite: false, depthTest: false, colorWrite: false, stencilWrite: true, stencilFunc: THREE.AlwaysStencilFunc,
            side: back ? THREE.BackSide : THREE.FrontSide, clippingPlanes: [plane], stencilFail: op, stencilZFail: op, stencilZPass: op,
          });
          const m = new THREE.Mesh(src.geometry, sm);
          m.renderOrder = order;
          m.raycast = () => {};
          src.parent!.add(m);
          this.capObjects.push(m);
        }
      }
      const cm = new THREE.MeshStandardMaterial({
        color: grp.color.clone().multiplyScalar(0.82), roughness: 0.8, metalness: 0.05, side: THREE.DoubleSide,
        stencilWrite: true, stencilRef: 0, stencilFunc: THREE.NotEqualStencilFunc,
        stencilFail: THREE.ReplaceStencilOp, stencilZFail: THREE.ReplaceStencilOp, stencilZPass: THREE.ReplaceStencilOp,
      });
      const cap = new THREE.Mesh(new THREE.PlaneGeometry(size, size), cm);
      cap.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), plane.normal.clone().negate());
      cap.renderOrder = order + 0.5;
      cap.raycast = () => {};
      cap.onAfterRender = (r) => r.clearStencil();
      this.capGroup.add(cap);
    }
  }

  private applyStyles() {
    const v = this.view;
    if (!v) return;
    const sel = this.selection, hov = this.hover;
    const focusCoil = (c: CoilEntry, s: Selection) => !!s && (
      (s.kind === "coil" && s.index === c.index) || (s.kind === "phase" && s.phase === c.coil.phase)
      || (s.kind === "slot" && (c.coil.slot_in === s.index || c.coil.slot_out === s.index))
      || (s.kind === "tooth" && this.isToothCoil(c) && c.coil.slot_in === s.index));
    const anySel = !!sel && this.coils.some((c) => focusCoil(c, sel));
    for (const c of this.coils) {
      const isSel = focusCoil(c, sel), isHov = focusCoil(c, hov);
      c.focus = isSel ? 0.55 : isHov ? 0.35 : 0;
      const dim = anySel && !isSel && !isHov;
      if (c.mat.transparent !== dim) c.mat.needsUpdate = true;
      c.mat.transparent = dim;
      c.mat.opacity = dim ? 0.16 : 1;
      c.mat.depthWrite = !dim;
      c.dim = dim;
      c.vis = v.showCoils && v.phaseVisible[c.coil.phase as PhaseName];
      c.mesh.visible = c.vis;
    }
    this.applyDrive();
    const idx = (s: Selection, kind: "slot" | "tooth" | "magnet") => (s && s.kind === kind ? s.index : -1);
    this.slotMeshes.forEach((m, i) => { m.visible = i === idx(sel, "slot") || i === idx(hov, "slot"); });
    this.toothMeshes.forEach((m, i) => { m.visible = i === idx(sel, "tooth") || i === idx(hov, "tooth"); });
    this.magnets.forEach((m, i) => {
      const on = i === idx(sel, "magnet") ? 0.6 : i === idx(hov, "magnet") ? 0.35 : 0;
      m.mat.emissive.set(on ? (m.north ? MATERIAL.magnetN : MATERIAL.magnetS) : "#000000");
      m.mat.emissiveIntensity = on;
    });
    this.rebuildCaps();
  }

  private isToothCoil(c: CoilEntry) {
    const Q = this.dims?.Q ?? 1;
    return (((c.coil.slot_out - c.coil.slot_in) % Q) + Q) % Q === 1;
  }

  // ---- camera -----------------------------------------------------------
  private fitDistance(axial = false): number {
    const fov = THREE.MathUtils.degToRad(this.camera.fov);
    const asp = Math.max(0.2, this.camera.aspect);
    const half = Math.min(fov / 2, Math.atan(Math.tan(fov / 2) * asp));
    const d = this.dims;
    const zExt = d ? this.zTop + this.explodeOffset() / 2 + (d.inner ? 0.25 * d.L + d.Rrb : 0) : 0;
    if (d && axial) return (d.Rout * 1.08) / Math.tan(half) + zExt; // looking along the axis only the radius matters
    const r = d ? Math.hypot(d.Rout, zExt) : this.bound;
    return (r / Math.sin(half)) * 1.06;
  }

  /** Keep the viewing direction, change only the distance so the whole model stays in view. */
  private refit() {
    const dist = this.fitDistance();
    const dir = this.camera.position.clone().sub(this.controls.target).normalize();
    this.controls.target.set(0, 0, 0);
    this.camera.position.copy(dir.multiplyScalar(dist));
    this.camera.near = dist / 200;
    this.camera.far = dist * 20;
    this.camera.updateProjectionMatrix();
    this.controls.maxDistance = dist * 6;
    this.controls.update();
    this.invalidate();
  }

  setCamera(preset: "iso" | "front" | "side") {
    const dist = this.fitDistance(preset === "front");
    const dir = preset === "front" ? new THREE.Vector3(0, 0, 1)
      : preset === "side" ? new THREE.Vector3(1, 0, 0.0001)
      : new THREE.Vector3(0.52, 0.62, 1);
    this.camera.position.copy(dir.normalize().multiplyScalar(dist));
    this.camera.near = dist / 200;
    this.camera.far = dist * 20;
    this.camera.updateProjectionMatrix();
    this.controls.target.set(0, 0, 0);
    this.controls.minDistance = this.bound * 0.15;
    this.controls.maxDistance = dist * 6;
    this.controls.update();
    this.invalidate();
  }

  // ---- picking ----------------------------------------------------------
  pick(clientX: number, clientY: number): Selection {
    const v = this.view, d = this.dims;
    if (!v || !d) return null;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    const targets: THREE.Object3D[] = [];
    for (const c of this.coils) if (c.mesh.visible) targets.push(c.mesh);
    if (v.showMagnets) for (const m of this.magnets) targets.push(m.mesh);
    if (v.showRotor) for (const o of this.ironRotor) if ((o as THREE.Mesh).isMesh) targets.push(o);
    if (v.showStator && this.statorMesh) targets.push(this.statorMesh);
    if (!v.showCoils || !this.coils.length) targets.push(...this.slotMeshes);
    const plane = v.sectionCut ? this.planes[this.cut] : null;
    for (const hit of this.raycaster.intersectObjects(targets, false)) {
      if (plane && plane.distanceToPoint(hit.point) < 0) continue;
      const o = hit.object;
      if (o.userData.pick) {
        // slot volumes sit inside the iron outline; only accept them when nothing solid was in front
        return o.userData.pick as Selection;
      }
      if (o === this.statorMesh) {
        const t = toothAt(d, hit.point.x, hit.point.y);
        if (t === null) return null;
        // inside the slot band only the tooth body counts as a tooth
        const a = (t + 0.5) * d.pitch;
        const r = Math.hypot(hit.point.x, hit.point.y);
        const off = Math.abs(r * Math.sin(Math.atan2(hit.point.y, hit.point.x) - a));
        const inTip = (r - d.Rs) * (r - d.Rt) <= 0;
        if (inTip || off <= d.w / 2 + 0.05) return { kind: "tooth", index: t };
        // between two teeth: the slot wall or slot bottom
        const ang = Math.atan2(hit.point.y, hit.point.x);
        return { kind: "slot", index: ((Math.round(ang / d.pitch) % d.Q) + d.Q) % d.Q };
      }
      return null; // rotor iron / shaft blocks what is behind it
    }
    return null;
  }
}
