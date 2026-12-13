// Web preview backend (no Python server). Used when the page sets
// window.__MOTORLAB_PREVIEW__ (see ui/scripts/build_preview.py).
//
// Two sources, in order of preference:
//  1. "live": the real motorlab Python package running in the browser through
//     Pyodide in a Web Worker. Same code as the local server, so the numbers
//     are the simulator's own. Takes a while to download on first load.
//  2. "precomputed": results computed ahead of time for the presets. Used
//     until Pyodide is ready, and for good if it cannot be loaded.
import type { Envelope } from "./api";
import type { Design } from "./types";

export type PreviewMode = "off" | "precomputed" | "loading" | "live";

interface PreviewData {
  pyodide_url: string;
  catalog: unknown;
  combos: unknown;
  presets: Record<string, Record<string, unknown>>; // preset name -> route -> data
  python: Record<string, string>; // path -> source
}

declare global {
  interface Window { __MOTORLAB_PREVIEW__?: boolean }
}

export const isPreview = () => typeof window !== "undefined" && !!window.__MOTORLAB_PREVIEW__;

let mode: PreviewMode = isPreview() ? "loading" : "off";
let detail = "";
const listeners = new Set<() => void>();
export const previewMode = () => mode;
export const previewDetail = () => detail;
export function onPreviewChange(fn: () => void) { listeners.add(fn); return () => { listeners.delete(fn); }; }
function setMode(m: PreviewMode, d = "") { mode = m; detail = d; listeners.forEach((f) => f()); }

let dataPromise: Promise<PreviewData> | undefined;
function loadData(): Promise<PreviewData> {
  dataPromise ??= fetch("preview.json").then((r) => {
    if (!r.ok) throw new Error(`preview data missing (HTTP ${r.status})`);
    return r.json() as Promise<PreviewData>;
  });
  return dataPromise;
}

// ---- live: Pyodide worker ---------------------------------------------------
const WORKER_SRC = `
let call;
const ready = new Promise((resolve, reject) => {
  self.onmessage = async (e) => {
    const m = e.data;
    if (m.type === "init") {
      try {
        importScripts(m.url + "pyodide.js");
        const py = await loadPyodide({ indexURL: m.url });
        await py.loadPackage(["numpy", "scipy"]);
        for (const [path, src] of Object.entries(m.files)) {
          const dir = path.split("/").slice(0, -1).join("/");
          if (dir) py.FS.mkdirTree("/app/" + dir);
          py.FS.writeFile("/app/" + path, src);
        }
        py.runPython("import sys, json\\nsys.path[:0] = ['/app/src', '/app/server']\\nimport api\\ndef _call(route, body):\\n    return json.dumps(api.call_route(route, json.loads(body)), allow_nan=False)\\n");
        call = py.globals.get("_call");
        postMessage({ type: "ready" });
        resolve();
      } catch (err) {
        postMessage({ type: "failed", message: String(err && err.message || err) });
        reject(err);
      }
      return;
    }
    try {
      await ready;
      postMessage({ type: "result", id: m.id, json: call(m.route, JSON.stringify(m.body)) });
    } catch (err) {
      postMessage({ type: "result", id: m.id, json: JSON.stringify({ ok: false, error: { type: "internal", message: String(err && err.message || err) } }) });
    }
  };
});
ready.catch(() => {});
`;

let worker: Worker | undefined;
let nextId = 1;
const pending = new Map<number, (json: string) => void>();

function startLive(data: PreviewData) {
  try {
    worker = new Worker(URL.createObjectURL(new Blob([WORKER_SRC], { type: "text/javascript" })));
  } catch (e) {
    setMode("precomputed", `Web Workers are not available here (${(e as Error).message}).`);
    return;
  }
  const timeout = setTimeout(() => {
    if (mode === "loading") fail("loading the Python runtime timed out");
  }, 120_000);
  const fail = (why: string) => {
    clearTimeout(timeout);
    worker?.terminate();
    worker = undefined;
    for (const r of pending.values()) r(JSON.stringify({ ok: false, error: { type: "internal", message: why } }));
    pending.clear();
    setMode("precomputed", why);
  };
  worker.onmessage = (e: MessageEvent) => {
    const m = e.data as { type: string; id?: number; json?: string; message?: string };
    if (m.type === "ready") { clearTimeout(timeout); setMode("live"); }
    else if (m.type === "failed") fail(m.message ?? "the Python runtime failed to start");
    else if (m.type === "result" && m.id !== undefined) { pending.get(m.id)?.(m.json ?? "{}"); pending.delete(m.id); }
  };
  worker.onerror = (e) => fail(e.message || "the Python runtime could not be loaded");
  worker.postMessage({ type: "init", url: data.pyodide_url, files: data.python });
}

function liveCall<T>(route: string, body: Record<string, unknown>): Promise<Envelope<T>> {
  return new Promise((resolve) => {
    const id = nextId++;
    pending.set(id, (json) => resolve(JSON.parse(json) as Envelope<T>));
    worker!.postMessage({ type: "call", id, route, body });
  });
}

// ---- precomputed -------------------------------------------------------------
const GEOM_KEYS = ["slots", "poles", "rotor_type"] as const;

function presetFor(data: PreviewData, design: Design): { name: string; exact: boolean } | null {
  const presets = (data.catalog as { presets: { name: string; design: Design }[] }).presets;
  const hit = presets.find((p) => GEOM_KEYS.every((k) => p.design.geometry[k] === design.geometry[k])
    && p.design.winding.layers === design.winding.layers && p.design.winding.coil_span === design.winding.coil_span);
  if (!hit) return null;
  return { name: hit.name, exact: JSON.stringify(hit.design) === JSON.stringify(design) };
}

function precomputed<T>(data: PreviewData, route: string, body: Record<string, unknown>): Envelope<T> {
  if (route === "catalog") return { ok: true, data: data.catalog as T };
  if (route === "combos") return { ok: true, data: data.combos as T };
  const design = body.design as Design;
  const p = presetFor(data, design);
  const wait = mode === "loading" ? " The live simulator is still loading; this will update by itself." : "";
  if (!p) {
    return { ok: false, error: { type: "design", message: `Precomputed results only exist for the presets.${wait || " Run motorlab on your computer to simulate any design."}` } };
  }
  const res = data.presets[p.name][route];
  if (res === undefined) return { ok: false, error: { type: "not_found", message: `no precomputed ${route}` } };
  if (route !== "evaluate") return { ok: true, data: res as T };
  const ev = res as { design: Design; warnings: { level: string; code: string; message: string }[] };
  if (p.exact) return { ok: true, data: ev as T };
  return {
    ok: true,
    data: {
      ...ev, design,
      warnings: [{ level: "warning", code: "preview", message: `These numbers are for the unmodified "${p.name}" preset, not for your edits.${wait}` }, ...ev.warnings],
    } as T,
  };
}

let started = false;
export async function previewCall<T>(route: string, body: Record<string, unknown>): Promise<Envelope<T>> {
  let data: PreviewData;
  try {
    data = await loadData();
  } catch (e) {
    return { ok: false, error: { type: "network", message: (e as Error).message } };
  }
  if (!started) { started = true; startLive(data); }
  if (mode === "live" && worker) return liveCall<T>(route, body);
  return precomputed<T>(data, route, body);
}
