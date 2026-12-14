// End-to-end regression run. Needs the bridge server with a built bundle:
//   npm run build && python server/serve.py &   then   npm run e2e
// Set MOTORLAB_URL to test another address (for example the Vite dev server),
// MOTORLAB_DEMO=1 for the static preview (no live recomputation: the checks
// that edit the design are skipped). Screenshots go to e2e/out/.
// Exits non-zero when any check fails. Takes about two minutes (the last part runs a real design search).
import { createRequire } from "node:module";
import { mkdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
const require = createRequire(import.meta.url);
const { chromium } = require("playwright");

const TARGET = process.env.MOTORLAB_URL ?? "http://127.0.0.1:8765/";
const DEMO = process.env.MOTORLAB_DEMO === "1"; // static preview: no live recomputation
const OUT = fileURLToPath(new URL("./out/", import.meta.url));
mkdirSync(OUT, { recursive: true });
const T0 = Date.now();

const errors = [];
let failed = 0;
const check = (name, ok, detail = "") => {
  console.log(`${ok ? "ok  " : "FAIL"} ${name}${detail ? "  " + detail : ""}`);
  if (!ok) failed++;
};
const tid = (id) => `[data-testid="${id}"]`;

const browser = await chromium.launch({ args: ["--use-gl=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] });
const context = await browser.newContext({ viewport: { width: 1600, height: 950 }, deviceScaleFactor: Number(process.env.DSF ?? 1), acceptDownloads: true });
const page = await context.newPage();
page.setDefaultTimeout(15000);
page.on("console", (m) => { if (m.type() === "error" && !/Failed to load resource|net::ERR_FAILED/.test(m.text())) errors.push(m.text()); });
page.on("pageerror", (e) => errors.push(String(e)));

await page.goto(TARGET);
await page.evaluate(() => { try { localStorage.clear(); } catch { /* sandboxed */ } });
await page.reload();
await page.waitForSelector(`${tid("viewport-canvas")} canvas`);
await page.waitForFunction(() => window.__motorlabViewport?.coilCount > 0);
const shot = (n) => page.screenshot({ path: `${OUT}${n}.png` });
const settle = (ms = 500) => page.waitForTimeout(ms);
const statusText = () => page.evaluate(() => document.querySelector('[data-testid="eval-status"]')?.textContent ?? "");
const upToDate = (timeout = 15000) => page.waitForFunction(() => /up to date/.test(document.querySelector('[data-testid="eval-status"]')?.textContent ?? ""), null, { timeout }).then(() => true, () => false);
const count = (sel) => page.locator(sel).count();
/** Text that must never reach the screen, found in the results pane. */
const badText = () => page.evaluate(() => {
  const t = document.querySelector('[data-testid="results-pane"]')?.innerText ?? "";
  return [...new Set(t.match(/NaN|undefined|\[object Object\]|Infinity/g) ?? [])];
});
const resultsIdle = () => page.waitForFunction(() => !document.querySelector('[data-testid="results-pane"] .spinner'), null, { timeout: 25000 }).then(() => true, () => false);
const box = (sel) => page.evaluate((s) => {
  const e = document.querySelector(s);
  if (!e || getComputedStyle(e).display === "none") return null;
  const r = e.getBoundingClientRect();
  return r.width && r.height ? { x: r.x, y: r.y, r: r.right, b: r.bottom, w: r.width, h: r.height } : null;
}, sel);
const overlap = (a, b) => (!a || !b ? 0 : Math.max(0, Math.min(a.r, b.r) - Math.max(a.x, b.x)) * Math.max(0, Math.min(a.b, b.b) - Math.max(a.y, b.y)));
const inside = (a, b, tol = 1) => !!a && !!b && a.x >= b.x - tol && a.y >= b.y - tol && a.r <= b.r + tol && a.b <= b.b + tol;

// ---- first run ------------------------------------------------------------
const vp = await page.evaluate(() => window.__motorlabViewport);
check("3D view built for the default 12s14p design", vp.coilCount === 12 && vp.slotCount === 12 && vp.magnetCount === 14, JSON.stringify(vp));
const kv = await page.textContent(tid("stat-kv"));
check("summary shows Kv", /\d/.test(kv ?? ""), kv?.replace(/\s+/g, " "));
check("first-run hint is shown and can be dismissed", DEMO || (await count(tid("first-run-hint"))) === 1);
if (await count(tid("hint-dismiss"))) await page.click(tid("hint-dismiss"));
check("first-run hint stays away", (await count(tid("first-run-hint"))) === 0);
if (!DEMO) check("no preview banner when served by the local server", (await count(tid("preview-banner"))) === 0);
await page.click(tid("about-button"));
const aboutText = (await count(tid("about"))) ? await page.textContent(tid("about")) : "";
check("About explains units, numbering, direction and analytic vs FEM", /Units/.test(aboutText) && /counter-clockwise/.test(aboutText) && /air gap/.test(aboutText) && /finite elements/.test(aboutText));
await page.keyboard.press("Escape");
check("About closes with Escape", (await count(tid("about"))) === 0);
await settle();
await shot("01-summary");

// ---- every tab ------------------------------------------------------------
const TAB_CHECKS = [
  ["summary", [tid("stat-kv"), tid("stat-kt"), tid("summary-identity")]],
  ["winding", [tid("winding-guide"), "svg.winding-diagram", tid("winding-slot-layout")]],
  ["emf", [tid("chart-emf-phase"), tid("chart-emf-line")]],
  ["torque", [tid("chart-torque"), tid("chart-cogging"), tid("stat-mean-torque")]],
  ["field", [tid("chart-field-map"), tid("chart-gap-field"), tid("chart-tooth-flux")]],
  ["efficiency", [tid("chart-efficiency"), tid("stat-peak-efficiency")]],
  ["operating", [tid("chart-losses"), tid("op-status")]],
];
async function visitTabs(label, shots = false) {
  for (const [tab, sels] of TAB_CHECKS) {
    await page.click(tid(`tab-${tab}`));
    let missing = [];
    for (const s of sels) {
      try { await page.waitForSelector(`${tid("results-pane")} ${s}`, { timeout: 25000 }); } catch { missing.push(s); }
    }
    await resultsIdle();
    const bad = await badText();
    check(`${label}tab ${tab} renders`, missing.length === 0 && bad.length === 0, [missing.length ? `missing ${missing.join(", ")}` : "", bad.length ? `bad text ${bad.join(", ")}` : ""].filter(Boolean).join("; "));
    if (shots) { await settle(300); await shot(`02-${tab}`); }
  }
}
await visitTabs("", true);
check("FEM and Build tabs are offered", (await count(tid("tab-fem"))) === 1 && (await count(tid("tab-build"))) === 1);

// efficiency map -> operating point link
await page.click(tid("tab-efficiency"));
await page.waitForSelector(tid("chart-efficiency"));
{
  const c = await box(`${tid("chart-efficiency")} svg`);
  await page.mouse.click(c.x + c.w * 0.35, c.y + c.h * 0.6);
  const picked = await page.waitForSelector(tid("eff-selected"), { timeout: 5000 }).then(() => true, () => false);
  if (picked) await page.click(`${tid("eff-selected")} button`);
  const opened = picked && await page.waitForSelector(tid("op-status"), { timeout: 15000 }).then(() => true, () => false);
  check("a point picked on the efficiency map opens in Operating point", !!opened && (await badText()).length === 0);
}

// ---- run mode -------------------------------------------------------------
await page.click(tid("vp-run"));
await page.waitForFunction(() => window.__motorlabViewport?.anim?.running);
const a0 = await page.evaluate(() => window.__motorlabViewport.anim.rotorAngleDeg);
await page.waitForTimeout(1000);
const an = await page.evaluate(() => window.__motorlabViewport.anim);
check("run mode turns the rotor with currents on", an.rotorAngleDeg !== a0 && an.energized && an.currents.some((i) => Math.abs(i) > 1), `angle ${a0.toFixed(1)} -> ${an.rotorAngleDeg.toFixed(1)}`);
check("phase currents sum to zero", Math.abs(an.currents[0] + an.currents[1] + an.currents[2]) < 1e-6 * 20 + 1e-9);
await shot("06-run");

// ---- layout at 1280 x 720 while running -----------------------------------
await page.setViewportSize({ width: 1280, height: 720 });
await settle(400);
{
  const stage = await box(tid("vp-stage")), top = await box(tid("vp-toolbar")), bottom = await box(tid("vp-bottombar"));
  const pane = await box(tid("viewport-pane")), results = await box(tid("results-pane")), params = await box(tid("param-pane"));
  const legend = await box(tid("vp-legend")), anim = await box(tid("vp-anim-panel"));
  check("1280x720: toolbars do not cover the 3D stage", overlap(top, stage) === 0 && overlap(bottom, stage) === 0 && inside(top, pane) && inside(bottom, pane));
  check("1280x720: the 3D stage keeps a usable size", !!stage && stage.w >= 300 && stage.h >= 300, stage ? `${Math.round(stage.w)}x${Math.round(stage.h)}` : "");
  const covered = (overlap(legend, stage) + overlap(anim, stage)) / (stage.w * stage.h);
  check("1280x720: legend and current panel leave the motor visible", covered < 0.2 && overlap(legend, anim) === 0, `${Math.round(100 * covered)} % of the stage covered`);
  check("1280x720: panes do not overlap", overlap(params, pane) === 0 && overlap(pane, results) === 0 && results.r <= 1281);
  const stray = await page.evaluate(() => {
    const out = [];
    for (const [paneSel, sel] of [['[data-testid="viewport-pane"]', "button, select, input"], ['[data-testid="results-pane"]', ".tab, .max-btn"], [".topbar", "button, select"]]) {
      const p = document.querySelector(paneSel).getBoundingClientRect();
      for (const e of document.querySelectorAll(sel.split(", ").map((x) => `${paneSel} ${x}`).join(", "))) {
        const r = e.getBoundingClientRect();
        if (r.width && (r.x < p.x - 1 || r.right > p.right + 1 || r.y < p.y - 1 || r.bottom > p.bottom + 1)) out.push((e.dataset.testid || e.textContent || "").slice(0, 24));
      }
    }
    const d = document.documentElement;
    if (d.scrollWidth > d.clientWidth + 1 || d.scrollHeight > d.clientHeight + 1) out.push("page scrolls");
    return out;
  });
  check("1280x720: every toolbar control and tab is inside its pane", stray.length === 0, stray.join(", "));
  // folded overlays open on request, one at a time when there is little room
  await page.click(tid("vp-legend-toggle"));
  await page.click(tid("vp-anim-toggle"));
  await settle(200);
  const l2 = await box(tid("vp-legend")), a2 = await box(tid("vp-anim-panel")), st2 = await box(tid("vp-stage"));
  check("1280x720: opened overlays stay inside the stage and off each other", overlap(l2, a2) === 0 && (!a2 || inside(a2, st2, 2)) && (!l2 || inside(l2, st2, 2)) && !!(l2 || a2));
  await shot("08-1280x720-run");
  // maximize and restore
  await page.click(tid("max-view"));
  await settle(250);
  const big = await box(tid("viewport-pane"));
  check("maximize 3D view fills the window", !!big && big.w >= 1270 && (await box(tid("results-pane"))) === null);
  await page.keyboard.press("Escape");
  await settle(250);
  await page.click(tid("max-results"));
  await settle(250);
  const bigR = await box(tid("results-pane"));
  check("maximize results fills the window", !!bigR && bigR.w >= 1270 && (await box(tid("viewport-pane"))) === null);
  await page.click(tid("max-results"));
  await settle(250);
  check("restore brings back the three panes", !!(await box(tid("param-pane"))) && !!(await box(tid("viewport-pane"))) && !!(await box(tid("results-pane"))));
  // splitter
  const w0 = (await box(tid("results-pane"))).w;
  const sp = await box(tid("split-right"));
  await page.mouse.move(sp.x + 2, sp.y + 300); await page.mouse.down(); await page.mouse.move(sp.x + 82, sp.y + 300, { steps: 4 }); await page.mouse.up();
  const w1 = (await box(tid("results-pane"))).w;
  check("splitter resizes the results pane", Math.abs(w0 - w1 - 80) < 6, `${Math.round(w0)} -> ${Math.round(w1)}`);
}
await page.click(tid("vp-run"));
await page.setViewportSize({ width: 1600, height: 950 });
await settle(300);
check("animation loop stops when paused", await page.evaluate(() => new Promise((res) => {
  let n = 0; const o = window.requestAnimationFrame;
  window.requestAnimationFrame = (f) => { n++; return o(f); };
  setTimeout(() => { window.requestAnimationFrame = o; res(n <= 2); }, 600);
})));

await page.click(tid("tab-field"));
await page.waitForSelector(tid("chart-tooth-flux"));
if (/Play/.test(await page.textContent(tid("field-play")))) await page.click(tid("field-play"));
const f0 = await page.textContent(tid("field-angle"));
await page.waitForTimeout(700);
await shot("07-field-anim");
check("field animation advances", (await page.textContent(tid("field-angle"))) !== f0);
await page.click(tid("field-play"));

if (!DEMO) {
  // ---- editing ------------------------------------------------------------
  await page.click(tid("tab-summary"));
  const num = (s) => Number((s ?? "").replace(/[^0-9.]/g, " ").trim().split(/\s+/)[0]);
  const kv0 = await page.textContent(tid("stat-kv"));
  const turns = page.locator(tid("param-turns_per_coil"));
  await turns.fill("10");
  await page.waitForFunction((old) => document.querySelector('[data-testid="stat-kv"]')?.textContent !== old, kv0);
  const kv1 = await page.textContent(tid("stat-kv"));
  check("halving the turns doubles Kv", Math.abs(num(kv1) / num(kv0) - 2) < 0.03, `${num(kv0)} -> ${num(kv1)}`);

  // text that is not a usable number is flagged and never reaches the model
  for (const t of ["", "-", "-5", "0", "abc", "1e", "2.5", "1e9"]) {
    await turns.fill(t);
    await settle(120);
    const flagged = /invalid/.test((await turns.getAttribute("class")) ?? "");
    if (t !== "" && !flagged) check(`turns "${t}" is flagged`, false);
  }
  await settle(500);
  await upToDate();
  check("bad text in a number box does not change the design", (await page.textContent(tid("stat-kv"))) === kv1 && /up to date/.test(await statusText()));
  await turns.blur();
  check("a number box returns to the design value on blur", (await turns.inputValue()) === "10");
  // decimal comma
  const stack = page.locator(tid("param-stack_length"));
  await stack.fill("12,5");
  await upToDate();
  await stack.blur();
  check("decimal comma is accepted", (await stack.inputValue()) === "12.5");

  // undo / redo: keyboard and buttons
  await page.click(tid("undo"));
  await upToDate();
  check("undo button restores the stack length", (await stack.inputValue()) === "20");
  await turns.focus();
  await page.keyboard.press("Control+z");
  await upToDate();
  check("Ctrl+Z undoes while a number box has the focus", (await turns.inputValue()) === "20", await turns.inputValue());
  await page.keyboard.press("Control+Shift+z");
  await upToDate();
  check("Ctrl+Shift+Z redoes", (await turns.inputValue()) === "10", await turns.inputValue());
  await turns.blur();

  // an impossible design is reported, the old results are marked, the app recovers
  await page.fill(tid("param-slots"), "13");
  await page.waitForFunction(() => /invalid/.test(document.querySelector('[data-testid="eval-status"]')?.textContent ?? ""));
  check("invalid slot count is reported", (await count(tid("param-error"))) === 1);
  check("results and 3D view are marked as the last valid design", (await count(tid("stale-banner"))) === 1 && (await count(tid("vp-stale"))) === 1 && /\d/.test(await page.textContent(tid("stat-kv"))));
  await page.fill(tid("param-slots"), "12");
  check("recovers after fixing the value", (await upToDate()) && (await count(tid("stale-banner"))) === 0);

  // ---- save / open ----------------------------------------------------------
  const [dl] = await Promise.all([page.waitForEvent("download"), page.click(tid("save-json"))]);
  const savedPath = `${OUT}saved-design.json`;
  await dl.saveAs(savedPath);
  const saved = JSON.parse(readFileSync(savedPath, "utf8"));
  check("Save JSON writes the design", saved.geometry?.slots === 12 && saved.winding?.turns_per_coil === 10 && dl.suggestedFilename() === "motor-12s14p.json");
  const openDesign = async (name, content) => {
    await page.setInputFiles(tid("open-file"), { name, mimeType: "application/json", buffer: Buffer.from(typeof content === "string" ? content : JSON.stringify(content)) });
    await settle(350);
  };
  const identity = () => page.textContent(tid("param-identity"));
  const message = async () => ((await count(tid("import-message"))) ? (await page.getAttribute(tid("import-message"), "title")) ?? "" : "");
  await turns.fill("33");
  await upToDate();
  await openDesign("saved-design.json", saved);
  await upToDate();
  check("Open restores the saved design", (await turns.inputValue()) === "10" && (await message()) === "");
  await page.click(tid("undo"));
  await upToDate();
  check("Open can be undone", (await turns.inputValue()) === "33");
  await page.click(tid("redo"));
  await upToDate();
  for (const [name, content, re] of [
    ["broken.json", "{ not json", /not valid JSON/],
    ["empty.json", "{}", /not a motorlab design/],
    ["list.json", "[1, 2]", /not a motorlab design/],
    ["wrong-type.json", { geometry: { ...saved.geometry, slots: "twelve" }, winding: saved.winding }, /should be a number/],
  ]) {
    await openDesign(name, content);
    const m = await message();
    check(`opening ${name} gives a clear message and keeps the design`, re.test(m) && (await turns.inputValue()) === "10" && /up to date/.test(await statusText()), m.slice(0, 90));
  }
  await openDesign("extra.json", { ...saved, comment: "x", geometry: { ...saved.geometry, bogus: 1 } });
  check("unknown fields are ignored and reported", /Unknown values were ignored/.test(await message()) && (await upToDate()));
  await openDesign("partial.json", { geometry: { slots: 9, poles: 6 }, winding: {} });
  check("missing fields are filled with defaults and reported", /Missing values were filled/.test(await message()) && (await upToDate()) && /9 slots \/ 6 poles/.test(await identity()), (await identity()) ?? "");

  // ---- awkward designs ------------------------------------------------------
  const base = (await page.evaluate(() => fetch("/api/catalog").then((r) => r.json()))).data;
  const D = base.default_design;
  const dist = base.presets.find((p) => /24s4p/.test(p.name))?.design ?? D;
  const mk = (b, g = {}, w = {}, drive = {}) => ({ ...b, geometry: { ...b.geometry, ...g }, winding: { ...b.winding, ...w }, drive: { ...b.drive, ...drive } });
  const AWKWARD = [
    ["6s4p", mk(D, { slots: 6, poles: 4 }), 6, 4],
    ["9s8p", mk(D, { slots: 9, poles: 8 }), 9, 8],
    ["12s10p single layer", mk(D, { slots: 12, poles: 10 }, { layers: 1 }), 12, 10],
    ["18s16p", mk(D, { slots: 18, poles: 16, tooth_width: 0.0035 }), 18, 16],
    ["24s4p coil span 5", mk(dist, {}, { coil_span: 5 }), 24, 4],
    ["24s4p coil span 6", mk(dist, {}, { coil_span: 6 }), 24, 4],
    ["48s8p", mk(dist, { slots: 48, poles: 8, tooth_width: 0.0022 }, { coil_span: 5 }), 48, 8],
    ["2 mm stack", mk(D, { stack_length: 0.002 }), 12, 14],
    ["300 mm stack", mk(D, { stack_length: 0.3 }), 12, 14],
    ["inner rotor of the same size", mk(D, { rotor_type: "inner" }), 12, 14],
    ["delta, 2 parallel paths, six-step", mk(D, {}, { connection: "delta", parallel_paths: 2 }, { control: "six_step" }), 12, 14],
  ];
  await page.click(tid("tab-winding"));
  for (const [name, design, q, p] of AWKWARD) {
    await openDesign(`${name}.json`, design);
    const ok = await page.waitForFunction(([q, p]) => {
      const v = window.__motorlabViewport;
      return v && v.slotCount === q && v.magnetCount === p && v.coilCount > 0
        && /up to date/.test(document.querySelector('[data-testid="eval-status"]')?.textContent ?? "");
    }, [q, p], { timeout: 15000 }).then(() => true, () => false);
    const guide = (await count(`${tid("winding-guide")} svg.winding-diagram`)) === 1;
    const bad = await badText();
    const wide = await page.evaluate(() => { const s = document.querySelector('[data-testid="results-pane"] .pane-scroll'); return s.scrollWidth - s.clientWidth; });
    check(`awkward design: ${name}`, ok && guide && bad.length === 0 && wide <= 2 && (await message()) === "",
      [ok ? "" : `status "${(await statusText()).trim()}"`, guide ? "" : "no winding diagram", bad.join(","), wide > 2 ? `results pane overflows by ${wide}px` : "", await message()].filter(Boolean).join("; "));
    if (/48s8p/.test(name)) await shot("09-48-slots");
  }
  await visitTabs("delta six-step: ");

  // ---- persistence ----------------------------------------------------------
  await page.click(tid("theme-toggle"));
  const idBefore = await identity();
  const themeBefore = await page.evaluate(() => document.documentElement.dataset.theme);
  await page.reload();
  await page.waitForSelector(`${tid("viewport-canvas")} canvas`);
  await upToDate();
  check("reload restores the design and the theme", (await identity()) === idBefore && (await page.evaluate(() => document.documentElement.dataset.theme)) === themeBefore && (await count(tid("first-run-hint"))) === 0);
  await page.click(tid("theme-toggle"));

  // ---- server outage --------------------------------------------------------
  await page.click(tid("tab-summary"));
  await page.route("**/api/**", (r) => r.abort());
  await page.fill(tid("param-turns_per_coil"), "17");
  const banner = await page.waitForSelector(tid("server-banner"), { timeout: 8000 }).then(() => true, () => false);
  await page.click(tid("tab-torque"));
  await settle(1200);
  check("server outage: banner, status in words, no endless spinner", banner && /offline/.test(await statusText()) && (await count(".spinner")) === 0 && /\S/.test(await page.textContent(`${tid("results-pane")} .pane-scroll`)));
  await page.unroute("**/api/**");
  const back = await page.waitForFunction(() => !document.querySelector('[data-testid="server-banner"]'), null, { timeout: 10000 }).then(() => true, () => false);
  const chart = await page.waitForSelector(tid("chart-torque"), { timeout: 15000 }).then(() => true, () => false);
  check("server outage: reconnects by itself and loads the open tab", back && chart && (await upToDate()));
}

// ---- presets --------------------------------------------------------------
await page.click(tid("tab-summary"));
const presets = await page.$$eval('[data-testid="preset"] option:not([disabled])', (o) => o.map((x) => x.value));
check("five presets are offered", presets.length === 5, String(presets.length));
for (const [i, name] of presets.entries()) {
  await page.selectOption(tid("preset"), name);
  const m = name.match(/(\d+)s(\d+)p/);
  const ok = await page.waitForFunction(([q, p]) => {
    const v = window.__motorlabViewport;
    return v && v.slotCount === q && v.magnetCount === p && v.coilCount > 0
      && /up to date/.test(document.querySelector('[data-testid="eval-status"]')?.textContent ?? "");
  }, [Number(m[1]), Number(m[2])], { timeout: 15000 }).then(() => true, () => false);
  const bad = await badText();
  check(`preset ${name}`, ok && bad.length === 0, bad.join(","));
  await settle(300);
  await shot(`03-preset-${i}`);
}
if (!DEMO) {
  await page.click(tid("undo"));
  check("undo after a preset returns to the previous preset", await page.waitForFunction((n) => (document.querySelector('[data-testid="param-identity"]')?.textContent ?? "").startsWith(n), presets[3].match(/(\d+)s(\d+)p/).slice(1, 3).join(" slots / ").replace(/^(\d+) slots \/ (\d+)$/, "$1 slots / $2 poles"), { timeout: 8000 }).then(() => true, () => false));
  await page.click(tid("redo"));
  await upToDate();
}
await visitTabs(`${presets[presets.length - 1].split(" ")[0]}: `);
await page.click(tid("tab-winding"));
await settle();
await shot("04-winding-last-preset");
await page.selectOption(tid("preset"), presets[1]);
await settle(900);
await shot("05-winding-inrunner");

// ---- keyboard -------------------------------------------------------------
await page.click(".brand");
const seen = new Set();
for (let i = 0; i < 14; i++) {
  await page.keyboard.press("Tab");
  seen.add(await page.evaluate(() => { const e = document.activeElement; const cs = getComputedStyle(e); return `${e.dataset.testid ?? e.tagName}|${cs.outlineStyle !== "none" && parseFloat(cs.outlineWidth) >= 1 ? "ring" : "none"}`; }));
}
const noRing = [...seen].filter((s) => s.endsWith("|none"));
check("keyboard: Tab reaches the controls and each shows a focus ring", seen.size >= 10 && noRing.length === 0, noRing.join(", "));

// ---- FEM flux lines and build files (live server only) ----------------------
if (!DEMO) {
  await page.selectOption(tid("preset"), { index: 2 }); // 9s6p: fast FEM
  await page.waitForFunction(() => window.__motorlabViewport?.slotCount === 9 && /up to date/.test(document.querySelector('[data-testid="eval-status"]')?.textContent ?? ""), null, { timeout: 15000 });
  await page.click(tid("tab-fem"));
  await page.waitForSelector(`${tid("chart-fem-map")} canvas`, { timeout: 30000 });
  await page.waitForFunction(() => /\d/.test(document.querySelector('[data-testid="stat-fem-torque"]')?.textContent ?? ""), null, { timeout: 30000 });
  const kt = await page.evaluate(async () => {
    const d = JSON.parse(localStorage.getItem("motorlab.design.v1"));
    const r = await (await fetch("api/evaluate", { method: "POST", body: JSON.stringify({ design: d }) })).json();
    return r.data.parameters.kt_Nm_per_Apeak * d.drive.i_max;
  });
  const femT = await page.evaluate(async () => {
    const d = JSON.parse(localStorage.getItem("motorlab.design.v1"));
    const r = await (await fetch("api/fem_field", { method: "POST", body: JSON.stringify({ design: d, mode: "load", n: 96 }) })).json();
    return r.data.torque_Nm;
  });
  check("FEM load torque is within 15 % of Kt x I", Math.abs(femT / kt - 1) < 0.15, `${femT.toFixed(3)} vs ${kt.toFixed(3)} N·m`);
  await page.click(tid("fem-compute"));
  await page.waitForSelector(tid("chart-fem-torque"), { timeout: 60000 });
  await page.waitForTimeout(1500);
  await shot("08-fem");
  check("FEM animation computed with a torque curve", (await count(tid("chart-fem-torque"))) === 1);

  // 3D field: animation as a background job, flux lines, slice, probe
  await page.click(tid("tab-fem3d"));
  await page.click(tid("fem3d-animate"));
  await page.waitForSelector(tid("fem3d-progress"), { timeout: 10000 });
  await page.waitForSelector(`${tid("fem3d-view")} canvas`, { timeout: 180000 });
  await page.waitForFunction(() => /%/.test(document.querySelector('[data-testid="stat-fem3d-flux"]')?.textContent ?? ""), null, { timeout: 400000 });
  const flux3d = await page.textContent(tid("stat-fem3d-flux"));
  const ff = Number((flux3d.match(/([\d.]+) ×/) ?? [])[1]);
  check("3D animation solved; end effect on flux is a few percent at most", ff > 0.9 && ff < 1.0, flux3d);
  check("3D animation has 12 frames and charts", /\/ 12/.test((await page.textContent(tid("fem3d-angle")).catch(() => "")) + (await page.locator(".transport").nth(0).textContent())) && (await count(tid("chart-fem3d-regions"))) === 1);
  if ((await page.getAttribute(tid("fem3d-play"), "aria-pressed")) === "true") await page.click(tid("fem3d-play"));
  await page.locator(tid("fem3d-view")).scrollIntoViewIfNeeded();
  const box3 = await page.locator(tid("fem3d-view")).boundingBox();
  let tip3 = null;
  for (let i = 0; i < 40 && !tip3; i++) {
    await page.mouse.move(box3.x + box3.width * (0.2 + 0.015 * i), box3.y + box3.height * 0.5);
    await page.waitForTimeout(40);
    tip3 = await page.evaluate(() => document.querySelector(".f3-tip")?.textContent ?? null);
  }
  check("3D view reads flux density under the pointer", !!tip3 && / T at z = /.test(tip3), tip3 ?? "no readout");
  await shot("08b-fem3d-lines");
  await page.click(`${tid("fem3d-slice")} input`);
  await page.waitForTimeout(400);
  await page.mouse.click(box3.x + box3.width * 0.5, box3.y + box3.height * 0.45);
  await page.waitForFunction(() => /tangential/.test(document.querySelector('[data-testid="fem3d-probe"]')?.textContent ?? ""), null, { timeout: 10000 }).catch(() => {});
  const probe3 = await page.textContent(tid("fem3d-probe"));
  check("3D probe returns the field vector at a clicked point", /\|B\| [\d.e-]+ T/.test(probe3), probe3);
  check("3D region table lists the iron parts", /Tooth bodies/.test(await page.textContent(tid("fem3d-regions"))));
  await shot("08c-fem3d-slice");

  await page.click(tid("tab-build"));
  await page.waitForSelector(`${tid("build-winding-svg")} svg`, { timeout: 20000 });
  await page.click(tid("build-generate"));
  await page.waitForSelector(tid("build-zip"), { timeout: 20000 });
  const [dl] = await Promise.all([page.waitForEvent("download"), page.click(tid("build-zip"))]);
  const zipPath = await dl.path();
  const { statSync } = await import("node:fs");
  check("build package downloads as a named zip", /motor-9s6p-build\.zip/.test(dl.suggestedFilename()) && statSync(zipPath).size > 20000, `${dl.suggestedFilename()} ${statSync(zipPath).size} bytes`);
  check("build tab lists the stator DXF", (await count(tid("build-file-cad-stator_lamination.dxf"))) === 1);
  await shot("09-build");
  check("no bad text in FEM/build tabs", !/NaN|undefined|\[object Object\]/.test(await page.textContent(tid("results-pane"))));
}

// ---- "Design for me": requirements -> optimizer run -> open a proposal (live server only) ----
if (!DEMO) {
  await page.click(tid("tab-designer"));
  await page.waitForSelector(tid("designer-form"));
  check("designer form starts from the example requirements", (await page.inputValue(tid("req-torque_Nm"))) !== "" && (await page.inputValue(tid("req-max_outer_diameter_mm"))) !== "");
  const torque = await page.inputValue(tid("req-torque_Nm"));
  await page.fill(tid("req-torque_Nm"), "");
  await page.click(tid("designer-start"));
  check("designer refuses to start without a required value", (await count(tid("designer-form-error"))) === 1 && (await count(tid("designer-run"))) === 0);
  await page.fill(tid("req-torque_Nm"), torque);
  await page.selectOption(tid("designer-budget"), "200");
  await page.click(tid("designer-start"));
  await page.waitForSelector(tid("designer-run"), { timeout: 20000 });
  const sawProgress = await page.waitForFunction(() => /^[1-9]\d* of 200/.test(document.querySelector('[data-testid="designer-progress"]')?.textContent ?? ""), null, { timeout: 60000 }).then(() => true, () => false);
  check("designer shows progress while searching", sawProgress);
  const done = await page.waitForFunction(() => document.querySelector('[data-testid="designer-state"]')?.getAttribute("data-state") !== "running", null, { timeout: 240000 }).then(() => true, () => false);
  const state = await page.getAttribute(tid("designer-state"), "data-state");
  check("designer search finishes", done && state === "done", `state ${state}, ${await page.textContent(tid("designer-progress"))}`);
  await page.waitForSelector(`${tid("designer-table")}[data-evals="200"]`, { timeout: 30000 }); // the final proposals, not a mid-run snapshot
  const rows = await count(`${tid("designer-table")} tbody tr`);
  check("designer proposes several designs with a trade-off chart", rows >= 3 && (await count(`${tid("chart-designer-pareto")} svg`)) === 1, `${rows} rows`);
  check("designer explains the selected design and its limits", (await count(`${tid("designer-constraints")} tbody tr`)) >= 5 && (await page.textContent(tid("designer-detail"))).includes("turns per coil"));
  const proposal = await page.evaluate(async () => {
    const st = JSON.parse(localStorage.getItem("motorlab.designer.v1")).study;
    const r = await (await fetch("api/opt_results", { method: "POST", body: JSON.stringify({ study: st, top: 12 }) })).json();
    const c = r.data.candidates[r.data.knee ?? 0];
    return { stack: c.design.geometry.stack_length, turns: c.design.winding.turns_per_coil, feasible: c.feasible };
  });
  await page.click(tid("designer-open"));
  const opened = await page.waitForFunction((p) => {
    const d = JSON.parse(localStorage.getItem("motorlab.design.v1") ?? "{}");
    return d.geometry?.stack_length === p.stack && d.winding?.turns_per_coil === p.turns && /up to date/.test(document.querySelector('[data-testid="eval-status"]')?.textContent ?? "");
  }, proposal, { timeout: 20000 }).then(() => true, () => false);
  check("opening a proposal loads exactly that design into the viewer", opened && proposal.feasible, JSON.stringify(proposal));
  await settle(800);
  await shot("10-designer");
  check("designer offers the assistant command and prompt", /motorlab\.opt\.mcp_server/.test(await page.textContent(tid("designer-mcp"))) && /torque_Nm/.test(await page.textContent(tid("designer-prompt"))));
  check("no bad text in the designer tab", (await badText()).length === 0, (await badText()).join(","));
  await page.click(tid("tab-summary"));
  await resultsIdle();
  check("summary shows the opened proposal without errors", (await count(tid("stale-banner"))) === 0 && (await badText()).length === 0);
}

check("no console errors", errors.length === 0, errors.slice(0, 5).join(" | "));
await browser.close();
console.log(`${failed ? `${failed} check(s) FAILED` : "all checks passed"} in ${Math.round((Date.now() - T0) / 1000)} s`);
process.exit(failed ? 1 : 0);
