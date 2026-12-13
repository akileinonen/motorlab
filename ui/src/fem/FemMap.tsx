// Canvas view of one FEM frame: |B| colour image, flux lines (contours of A)
// and material outlines, with pan / zoom and a hover readout. The per-frame
// artwork (image, vector paths) is cached on the decoded frame, so drawing a
// frame during playback is one image blit and two path strokes.
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useWidth } from "../charts/common";
import {
  colorLut, contourToWorld, isoRings, onGridBorder, paintBmag, REGION, REGION_LABEL, regionOutline, sample,
  type Decoded,
} from "./femdata";

export type Theme = "dark" | "light";

/** Single-hue ramps, low -> high |B|. The top stays away from the line colour so flux lines read everywhere. */
export const B_RAMP: Record<Theme, string[]> = {
  dark: ["#15171c", "#12305c", "#1757ac", "#2370cd", "#519ced", "#9dc8f7"],
  light: ["#f7fafe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0f4a96"],
};
const INK: Record<Theme, { line: string; outline: string; bg: string }> = {
  dark: { line: "rgba(255,255,255,0.78)", outline: "rgba(255,255,255,0.42)", bg: "#101114" },
  light: { line: "rgba(20,20,20,0.72)", outline: "rgba(20,20,20,0.45)", bg: "#ffffff" },
};

interface Art {
  theme?: Theme;
  img?: HTMLCanvasElement;
  levelsKey?: string;
  lines?: Path2D;
  outlines?: Path2D;
}
const ART = new WeakMap<Decoded, Art>();

function ringsToPath(d: Decoded, rings: [number, number][][], skipBorder: boolean): Path2D {
  const p = new Path2D();
  for (const ring of rings) {
    let pen = false;
    for (const pt of ring) {
      if (skipBorder && onGridBorder(pt, d.n)) { pen = false; continue; }
      const [x, y] = contourToWorld(d, pt[0], pt[1]);
      if (pen) p.lineTo(x, -y); else { p.moveTo(x, -y); pen = true; }
    }
  }
  return p;
}

/** Build (once) and return the artwork of a frame. Paths are in mm with y pointing DOWN. */
export function artFor(d: Decoded, theme: Theme, levels: number[]): Required<Art> {
  let a = ART.get(d);
  if (!a) { a = {}; ART.set(d, a); }
  if (!a.img || a.theme !== theme) {
    const c = a.img ?? document.createElement("canvas");
    c.width = c.height = d.n;
    const ctx = c.getContext("2d")!;
    const im = ctx.createImageData(d.n, d.n);
    paintBmag(d, colorLut(B_RAMP[theme]), im.data);
    ctx.putImageData(im, 0, 0);
    a.img = c;
    a.theme = theme;
  }
  const lk = `${levels.length}:${levels[0]}:${levels[levels.length - 1]}`;
  if (!a.lines || a.levelsKey !== lk) {
    a.lines = ringsToPath(d, isoRings(d.a, d.n, levels), true);
    a.levelsKey = lk;
  }
  if (!a.outlines) {
    const rings = [REGION.statorIron, REGION.rotorIron, REGION.magnet, REGION.coil].flatMap((id) => regionOutline(d.region, d.n, id));
    a.outlines = ringsToPath(d, rings, true);
  }
  return a as Required<Art>;
}

export interface View { cx: number; cy: number; span: number } // centre [mm, y up] and visible width [mm]

export function FemMap(p: {
  frame: Decoded;
  outerRadiusMm: number;
  levels: number[];
  theme: Theme;
  show: { color: boolean; lines: boolean; outlines: boolean };
  /** Close-up offered by the "Air gap" button. */
  gapView: View;
  dimmed?: boolean;
  testId?: string;
}) {
  const [wrapRef, width] = useWidth<HTMLDivElement>();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const fit: View = useMemo(() => ({ cx: 0, cy: 0, span: 2.06 * p.outerRadiusMm }), [p.outerRadiusMm]);
  const [view, setView] = useState<View | null>(null); // null = fit
  const [preset, setPreset] = useState<"fit" | "gap" | "free">("fit");
  const [tip, setTip] = useState<{ x: number; y: number; wx: number; wy: number } | null>(null);
  const v = view ?? fit;
  const W = Math.max(120, width - 64); // room for the colour bar
  const H = Math.round(Math.min(W, 560));
  const scale = Math.min(W, H) / v.span; // px per mm

  // a different machine: go back to the whole view
  useEffect(() => { setView(null); setPreset("fit"); }, [p.outerRadiusMm]);

  const draw = useCallback(() => {
    const c = canvasRef.current;
    if (!c) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
    const ctx = c.getContext("2d")!;
    const d = p.frame;
    const art = artFor(d, p.theme, p.levels);
    const ink = INK[p.theme];
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = ink.bg;
    ctx.fillRect(0, 0, W, H);
    ctx.translate(W / 2, H / 2);
    ctx.scale(scale, scale);
    ctx.translate(-v.cx, v.cy);
    if (p.show.color) {
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      const e = d.extentMm + d.h / 2;
      ctx.drawImage(art.img, -e, -e, 2 * e, 2 * e);
    }
    ctx.lineJoin = "round";
    if (p.show.outlines) {
      ctx.strokeStyle = ink.outline;
      ctx.lineWidth = 1 / scale;
      ctx.stroke(art.outlines);
      ctx.beginPath();
      ctx.arc(0, 0, p.outerRadiusMm, 0, 2 * Math.PI);
      ctx.stroke();
    }
    if (p.show.lines) {
      ctx.save();
      ctx.beginPath();
      ctx.arc(0, 0, p.outerRadiusMm - 0.6 * d.h, 0, 2 * Math.PI);
      ctx.clip();
      ctx.strokeStyle = ink.line;
      ctx.lineWidth = 1.1 / scale;
      ctx.stroke(art.lines);
      ctx.restore();
    }
  }, [p.frame, p.theme, p.levels, p.show.color, p.show.lines, p.show.outlines, p.outerRadiusMm, W, H, scale, v.cx, v.cy]);
  useLayoutEffect(draw, [draw]);

  const toWorld = (px: number, py: number): [number, number] => [v.cx + (px - W / 2) / scale, v.cy - (py - H / 2) / scale];
  const zoomAt = (px: number, py: number, factor: number) => {
    const [wx, wy] = toWorld(px, py);
    const span = Math.min(fit.span * 1.2, Math.max(fit.span / 60, v.span * factor));
    const k = span / v.span;
    setView({ cx: wx + (v.cx - wx) * k, cy: wy + (v.cy - wy) * k, span });
    setPreset("free");
  };

  // Ctrl / Shift + wheel zooms (a plain wheel keeps scrolling the page)
  const zoomRef = useRef(zoomAt);
  zoomRef.current = zoomAt;
  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    const onWheel = (e: WheelEvent) => {
      if (!(e.ctrlKey || e.metaKey || e.shiftKey)) return;
      e.preventDefault();
      const r = c.getBoundingClientRect();
      const dy = e.deltaY || e.deltaX; // shift + wheel arrives as horizontal scroll in some browsers
      zoomRef.current(e.clientX - r.left, e.clientY - r.top, Math.exp(Math.sign(dy) * 0.18));
    };
    c.addEventListener("wheel", onWheel, { passive: false });
    return () => c.removeEventListener("wheel", onWheel);
  }, []);

  const drag = useRef<{ x: number; y: number; cx: number; cy: number } | null>(null);
  const onDown = (e: React.PointerEvent) => {
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    drag.current = { x: e.clientX, y: e.clientY, cx: v.cx, cy: v.cy };
  };
  const onMove = (e: React.PointerEvent) => {
    const r = (e.currentTarget as HTMLElement).getBoundingClientRect();
    const px = e.clientX - r.left, py = e.clientY - r.top;
    const g = drag.current;
    if (g) {
      if (Math.abs(e.clientX - g.x) + Math.abs(e.clientY - g.y) > 2) {
        setView({ cx: g.cx - (e.clientX - g.x) / scale, cy: g.cy + (e.clientY - g.y) / scale, span: v.span });
        setPreset("free");
        setTip(null);
      }
      return;
    }
    const [wx, wy] = toWorld(px, py);
    setTip({ x: px, y: py, wx, wy });
  };
  const onUp = () => { drag.current = null; };

  const s = tip ? sample(p.frame, tip.wx, tip.wy) : null;
  const inside = s && s.region !== REGION.outside;
  const ticks = [0, 0.5, 1, 1.5, 2].filter((t) => t < p.frame.bScale);
  const btn = (id: "fit" | "gap", label: string, title: string, to: View | null) => (
    <button type="button" className={`btn ${preset === id ? "active" : ""}`} title={title} aria-pressed={preset === id}
      data-testid={`fem-view-${id}`} onClick={() => { setView(to); setPreset(id); }}>{label}</button>
  );
  return (
    <div className="fem-map" ref={wrapRef}>
      <div className="fem-map-tools">
        {btn("fit", "Whole motor", "Show the whole cross-section", null)}
        {btn("gap", "Air gap", "Close-up of the air gap at tooth 1 (3 o'clock)", p.gapView)}
        <button type="button" className="btn icon" aria-label="Zoom in" title="Zoom in" onClick={() => zoomAt(W / 2, H / 2, 1 / 1.4)}>+</button>
        <button type="button" className="btn icon" aria-label="Zoom out" title="Zoom out" onClick={() => zoomAt(W / 2, H / 2, 1.4)}>−</button>
        <span className="hint">Drag to pan · Ctrl or Shift + wheel to zoom</span>
      </div>
      <div className="fem-map-row">
        <div className={`fem-canvas-wrap ${p.dimmed ? "dimmed" : ""}`} data-testid={p.testId} style={{ width: W, height: H }}
          onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={onUp} onPointerLeave={() => { if (!drag.current) setTip(null); }}>
          <canvas ref={canvasRef} style={{ width: W, height: H }} role="img"
            aria-label="Finite-element field map of the motor cross-section: flux density as colour, flux lines, material outlines" />
          {tip && inside && s && (
            <div className="fem-tip" style={{ left: Math.min(tip.x + 14, W - 178), top: Math.min(tip.y + 14, H - 92) }}>
              <div><b>{s.b >= p.frame.bScale * 0.996 ? `≥ ${p.frame.bScale.toFixed(1)}` : s.b.toFixed(2)} T</b> · {REGION_LABEL[s.region] ?? "?"}</div>
              <div>x {tip.wx.toFixed(1)} mm, y {tip.wy.toFixed(1)} mm</div>
              <div>radius {Math.hypot(tip.wx, tip.wy).toFixed(1)} mm, angle {(Math.round((Math.atan2(tip.wy, tip.wx) * 180) / Math.PI + 360) % 360)}°</div>
              <div>A {(s.a * 1e3).toFixed(3)} mWb/m</div>
            </div>
          )}
        </div>
        <div className="fem-colorbar" style={{ height: H }} aria-label={`Colour scale for flux density, 0 to ${p.frame.bScale} tesla`}>
          <div className="lbl">|B| (T)</div>
          <div className="bar-wrap">
            <div className="bar" style={{ background: `linear-gradient(to top, ${B_RAMP[p.theme].join(", ")})`, opacity: p.show.color ? 1 : 0.25 }} />
            {ticks.map((t) => <span key={t} className="tick" style={{ bottom: `${(100 * t) / p.frame.bScale}%` }}>{t}</span>)}
            <span className="tick" style={{ bottom: "100%" }}>≥{p.frame.bScale}</span>
          </div>
        </div>
      </div>
    </div>
  );
}
