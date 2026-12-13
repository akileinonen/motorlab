// Animation clock for the result tabs. The angle lives outside React so that
// canvases can follow it every frame; React state is refreshed at about 15 Hz
// for readouts and SVG charts.
import { useEffect, useMemo, useRef, useState } from "react";

export interface AngleClock {
  get(): number;
  set(a: number): void;
  subscribe(fn: (a: number) => void): () => void;
}

export function createClock(): AngleClock {
  let angle = 0;
  const subs = new Set<(a: number) => void>();
  return {
    get: () => angle,
    set(a) { angle = a; subs.forEach((f) => f(a)); },
    subscribe(fn) { subs.add(fn); return () => { subs.delete(fn); }; },
  };
}

export const reducedMotion = () =>
  typeof window !== "undefined" && !!window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

/** Drives a clock through [0, period) at `degPerSecond` while playing.
 *  Stops advancing while the document is hidden. */
export function usePlayhead(period: number, degPerSecond: number, autoplay = true) {
  const clock = useMemo(createClock, []);
  const [playing, setPlaying] = useState(() => autoplay && !reducedMotion());
  const [speed, setSpeed] = useState(1);
  const [angle, setAngle] = useState(0);
  const live = useRef({ period, degPerSecond, speed });
  live.current = { period, degPerSecond, speed };

  // keep the angle inside the period when the period changes
  useEffect(() => {
    if (clock.get() >= period) { clock.set(0); setAngle(0); }
  }, [period, clock]);

  useEffect(() => {
    if (!playing) return;
    let raf = 0, last = performance.now(), lastState = 0;
    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      if (!document.hidden) {
        const { period: P, degPerSecond: w, speed: k } = live.current;
        const a = (clock.get() + w * k * dt) % P;
        clock.set(a);
        if (now - lastState > 66) { lastState = now; setAngle(a); }
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, clock]);

  const scrub = (a: number) => { clock.set(a); setAngle(a); };
  return { clock, playing, setPlaying, speed, setSpeed, angle, scrub };
}
