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
  packages?: string[]; // Pyodide packages to load (default numpy, scipy)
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

// ---- live: Pyodide, in a worker when possible, else on the main thread ---------
type PyCall = (route: string, body: string) => string;
interface Boot { url: string; files: Record<string, string>; packages: string[] }

/** Self-contained (it is also stringified into the worker): no outer references. */
async function bootPyodide(loadPyodide: (o: { indexURL: string }) => Promise<any>, b: Boot): Promise<PyCall> {
  const py = await loadPyodide({ indexURL: b.url });
  if (b.packages.length) await py.loadPackage(b.packages);
  for (const path of Object.keys(b.files)) {
    const dir = path.split("/").slice(0, -1).join("/");
    if (dir) py.FS.mkdirTree("/app/" + dir);
    py.FS.writeFile("/app/" + path, b.files[path]);
  }
  py.runPython([
    "import sys, json",
    "sys.path[:0] = ['/app/src', '/app/server']",
    "import api",
    "def _call(route, body):",
    "    return json.dumps(api.call_route(route, json.loads(body)), allow_nan=False)",
  ].join(String.fromCharCode(10)));
  return py.globals.get("_call") as PyCall;
}

const WORKER_SRC = `
const boot = ${bootPyodide.toString()};
let call;
self.onmessage = async (e) => {
  const m = e.data;
  if (m.type === "init") {
    try {
      importScripts(m.boot.url + "pyodide.js");
      call = await boot(self.loadPyodide, m.boot);
      postMessage({ type: "ready" });
    } catch (err) {
      postMessage({ type: "failed", message: String((err && err.message) || err) });
    }
    return;
  }
  let json;
  try {
    json = call(m.route, JSON.stringify(m.body));
  } catch (err) {
    json = JSON.stringify({ ok: false, error: { type: "internal", message: String((err && err.message) || err) } });
  }
  postMessage({ type: "result", id: m.id, json });
};
`;

let worker: Worker | undefined;
let mainCall: PyCall | undefined;
let nextId = 1;
const pending = new Map<number, (json: string) => void>();
const LOAD_TIMEOUT_MS = 300_000;

function startWorker(boot: Boot): Promise<void> {
  return new Promise((resolve, reject) => {
    let w: Worker;
    try {
      w = new Worker(URL.createObjectURL(new Blob([WORKER_SRC], { type: "text/javascript" })));
    } catch (e) {
      reject(new Error(`worker: ${(e as Error).message}`));
      return;
    }
    const timeout = setTimeout(() => { w.terminate(); reject(new Error("worker: timed out")); }, LOAD_TIMEOUT_MS);
    w.onmessage = (e: MessageEvent) => {
      const m = e.data as { type: string; id?: number; json?: string; message?: string };
      if (m.type === "ready") { clearTimeout(timeout); worker = w; resolve(); }
      else if (m.type === "failed") { clearTimeout(timeout); w.terminate(); reject(new Error(`worker: ${m.message}`)); }
      else if (m.type === "result" && m.id !== undefined) { pending.get(m.id)?.(m.json ?? "{}"); pending.delete(m.id); }
    };
    w.onerror = (e) => { clearTimeout(timeout); w.terminate(); reject(new Error(`worker: ${e.message || "could not start"}`)); };
    w.postMessage({ type: "init", boot });
  });
}

function startMainThread(boot: Boot): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    const s = document.createElement("script");
    s.src = boot.url + "pyodide.js";
    s.onload = () => resolve();
    s.onerror = () => reject(new Error(`page: could not load ${s.src}`));
    document.head.appendChild(s);
  }).then(async () => {
    const lp = (window as unknown as { loadPyodide?: (o: { indexURL: string }) => Promise<any> }).loadPyodide;
    if (!lp) throw new Error("page: pyodide.js did not define loadPyodide");
    try {
      mainCall = await bootPyodide(lp, boot);
    } catch (e) {
      throw new Error(`page: ${(e as Error).message}`);
    }
  });
}

async function startLive(data: PreviewData) {
  const boot: Boot = { url: data.pyodide_url, files: data.python, packages: data.packages ?? ["numpy", "scipy"] };
  const errors: string[] = [];
  for (const start of [startWorker, startMainThread]) {
    try {
      await start(boot);
      setMode("live");
      return;
    } catch (e) {
      errors.push((e as Error).message);
    }
  }
  setMode("precomputed", errors.join("; "));
}

function liveCall<T>(route: string, body: Record<string, unknown>): Promise<Envelope<T>> {
  if (worker) {
    return new Promise((resolve) => {
      const id = nextId++;
      pending.set(id, (json) => resolve(JSON.parse(json) as Envelope<T>));
      worker!.postMessage({ type: "call", id, route, body });
    });
  }
  // main thread: yield first so the UI can paint the "computing" state
  return new Promise((resolve) => setTimeout(() => {
    try {
      resolve(JSON.parse(mainCall!(route, JSON.stringify(body))) as Envelope<T>);
    } catch (e) {
      resolve({ ok: false, error: { type: "internal", message: (e as Error).message } });
    }
  }, 0));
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
  if (!started) { started = true; void startLive(data); }
  if (mode === "live" && (worker || mainCall)) return liveCall<T>(route, body);
  return precomputed<T>(data, route, body);
}
