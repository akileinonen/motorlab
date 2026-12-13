// End-to-end smoke test. Needs the bridge server with a built bundle:
//   npm run build && python server/serve.py &   then   npm run e2e
// Set MOTORLAB_URL to test another address; screenshots go to e2e/out/.
import { createRequire } from "node:module";
import { mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
const require = createRequire(import.meta.url);
const { chromium } = require("playwright");

const TARGET = process.env.MOTORLAB_URL ?? "http://127.0.0.1:8765/";
const DEMO = process.env.MOTORLAB_DEMO === "1"; // static preview: no live recomputation
const OUT = fileURLToPath(new URL("./out/", import.meta.url));
mkdirSync(OUT, { recursive: true });

const errors = [];
let failed = 0;
const check = (name, ok, detail = "") => {
  console.log(`${ok ? "ok  " : "FAIL"} ${name}${detail ? "  " + detail : ""}`);
  if (!ok) failed++;
};

const browser = await chromium.launch({ args: ["--use-gl=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] });
const page = await browser.newPage({ viewport: { width: 1600, height: 950 }, deviceScaleFactor: Number(process.env.DSF ?? 1) });
page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
page.on("pageerror", (e) => errors.push(String(e)));

await page.goto(TARGET);
await page.evaluate(() => { try { localStorage.clear(); } catch { /* sandboxed */ } });
await page.reload();
await page.waitForSelector('[data-testid="viewport-canvas"] canvas', { timeout: 15000 });
await page.waitForFunction(() => window.__motorlabViewport?.coilCount > 0, null, { timeout: 15000 });
const shot = (n) => page.screenshot({ path: `${OUT}${n}.png` });
const settle = () => page.waitForTimeout(900);

const vp = await page.evaluate(() => window.__motorlabViewport);
check("3D view built for the default 12s14p design", vp.coilCount === 12 && vp.slotCount === 12 && vp.magnetCount === 14, JSON.stringify(vp));
const kv = await page.textContent('[data-testid="stat-kv"]');
check("summary shows Kv", /\d/.test(kv ?? ""), kv?.replace(/\s+/g, " "));
await settle();
await shot("01-summary");

for (const [tab, sel] of [
  ["winding", "svg"], ["emf", '[data-testid="chart-emf-phase"]'], ["torque", '[data-testid="chart-torque"]'],
  ["field", '[data-testid="chart-field-map"]'], ["efficiency", '[data-testid="chart-efficiency"]'],
  ["operating", '[data-testid="chart-losses"]'],
]) {
  await page.click(`[data-testid="tab-${tab}"]`);
  let ok = true;
  try { await page.waitForSelector(`[data-testid="results-pane"] ${sel}`, { timeout: 20000 }); } catch { ok = false; }
  await settle();
  check(`tab ${tab} renders`, ok);
  await shot(`02-${tab}`);
}

// run mode: the rotor turns and the coils carry current
await page.click('[data-testid="vp-run"]');
await page.waitForFunction(() => window.__motorlabViewport?.anim?.running, null, { timeout: 10000 });
const a0 = await page.evaluate(() => window.__motorlabViewport.anim.rotorAngleDeg);
await page.waitForTimeout(1200);
const an = await page.evaluate(() => window.__motorlabViewport.anim);
check("run mode turns the rotor with currents on", an.rotorAngleDeg !== a0 && an.energized && an.currents.some((i) => Math.abs(i) > 1), `angle ${a0.toFixed(1)} -> ${an.rotorAngleDeg.toFixed(1)}`);
check("phase currents sum to zero", Math.abs(an.currents[0] + an.currents[1] + an.currents[2]) < 1e-6 * 20 + 1e-9);
await shot("06-run");
await page.click('[data-testid="vp-run"]');
await page.click('[data-testid="tab-field"]');
await page.waitForSelector('[data-testid="chart-tooth-flux"]', { timeout: 20000 });
const f0 = await page.textContent('[data-testid="field-angle"]');
await page.waitForTimeout(700);
await shot("07-field-anim");
check("field animation advances", (await page.textContent('[data-testid="field-angle"]')) !== f0);
await page.click('[data-testid="field-play"]');

if (!DEMO) {
  // editing a parameter re-evaluates and rebuilds the 3D model
  await page.click('[data-testid="tab-summary"]');
  const kv0 = await page.textContent('[data-testid="stat-kv"]');
  await page.fill('[data-testid="param-turns_per_coil"]', "10");
  await page.waitForFunction((old) => document.querySelector('[data-testid="stat-kv"]')?.textContent !== old, kv0, { timeout: 10000 });
  const kv1 = await page.textContent('[data-testid="stat-kv"]');
  const num = (s) => Number((s ?? "").replace(/[^0-9.]/g, " ").trim().split(/\s+/)[0]);
  check("halving the turns doubles Kv", Math.abs(num(kv1) / num(kv0) - 2) < 0.03, `${num(kv0)} -> ${num(kv1)}`);

  // an impossible design is reported and the app recovers
  await page.fill('[data-testid="param-slots"]', "13");
  await page.waitForFunction(() => /invalid/.test(document.querySelector('[data-testid="eval-status"]')?.textContent ?? ""), null, { timeout: 10000 });
  check("invalid slot count is reported", true);
  await page.fill('[data-testid="param-slots"]', "12");
  await page.waitForFunction(() => /up to date/.test(document.querySelector('[data-testid="eval-status"]')?.textContent ?? ""), null, { timeout: 10000 });
  check("recovers after fixing the value", true);
}

// every preset builds
await page.click('[data-testid="tab-summary"]');
const presets = await page.$$eval('select[aria-label="Preset"] option:not([disabled])', (o) => o.map((x) => x.value));
for (const [i, name] of presets.entries()) {
  await page.selectOption('select[aria-label="Preset"]', name);
  const m = name.match(/(\d+)s(\d+)p/);
  await page.waitForFunction(([q, p]) => {
    const v = window.__motorlabViewport;
    return v && v.slotCount === q && v.magnetCount === p && v.coilCount > 0
      && /up to date/.test(document.querySelector('[data-testid="eval-status"]')?.textContent ?? "");
  }, [Number(m[1]), Number(m[2])], { timeout: 15000 }).then(() => check(`preset ${name}`, true), () => check(`preset ${name}`, false));
  await settle();
  await shot(`03-preset-${i}`);
}
await page.click('[data-testid="tab-winding"]');
await settle();
await shot("04-winding-last-preset");
await page.selectOption('select[aria-label="Preset"]', presets[1]);
await settle();
await shot("05-winding-inrunner");

check("no console errors", errors.length === 0, errors.slice(0, 5).join(" | "));
await browser.close();
process.exit(failed ? 1 : 0);
