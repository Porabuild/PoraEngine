#!/usr/bin/env node
// Loads the real browser game and proves it runs 60 simulation ticks per second at any display refresh rate.
// Display frames are simulated by handing the page's animation-frame callback timestamps at the chosen rate.
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const req = createRequire(import.meta.url);
const pw = [process.env.PLAYWRIGHT_PATH, path.join(ROOT, "node_modules/playwright"), "/Users/svecherenko/work/porabuild-website/node_modules/playwright"]
  .filter(Boolean).find((p) => fs.existsSync(p));
const { chromium } = req(pw || "playwright");
const PORT = 18000 + (process.pid % 2000);
const server = spawn("node", ["web/lobby_server.mjs", "--port", String(PORT), "--quiet"], { cwd: ROOT, stdio: "ignore" });
let browser;
try {
  const chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
  browser = await chromium.launch({
    headless: true,
    args: ["--headless=new", "--enable-unsafe-webgpu", "--use-angle=metal", "--ignore-gpu-blocklist"],
    ...(fs.existsSync(chrome) ? { executablePath: chrome } : {}),
  });
  const page = await browser.newPage({ viewport: { width: 640, height: 360 } });
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.addInitScript(() => {
    window.__ticks = 0;
    const wrap = (r) => {
      const real = r.instance.exports;
      const step = real.pora_web_step;
      const ex = { ...real, pora_web_step: (...a) => { if (a[1] > 0) window.__ticks++; return step(...a); } };
      return { module: r.module, instance: { exports: ex } };
    };
    for (const k of ["instantiate", "instantiateStreaming"]) {
      const orig = WebAssembly[k].bind(WebAssembly);
      WebAssembly[k] = async (...a) => wrap(await orig(...a));
    }
    window.requestAnimationFrame = (cb) => { window.__cb = cb; return 1; };
  });
  for (let i = 0; ; i++) {
    try { await page.goto(`http://127.0.0.1:${PORT}/web/index.html?w=640&h=360`, { waitUntil: "domcontentloaded" }); break; }
    catch (e) { if (i > 40) throw e; await new Promise((r) => setTimeout(r, 100)); }
  }
  await page.waitForFunction(() => Boolean(window.__cb), null, { timeout: 30000, polling: 100 })
    .catch(async () => { throw new Error(`game did not start: ${await page.evaluate(() => window.__PORA_CAPTURE_ERROR || "no reason given")} ${errors.join(" ")}`); });
  let bad = false;
  for (const hz of [30, 60, 144, 240]) {
    const rate = await page.evaluate((hz) => {
      window.__now = Math.max(window.__now || 0, performance.now()) + 1000;
      window.__cb(window.__now);
      const t0 = window.__ticks, frames = hz * 3;
      for (let i = 0; i < frames; i++) { window.__now += 1000 / hz; window.__cb(window.__now); }
      return (window.__ticks - t0) / 3;
    }, hz);
    const ok = Math.abs(rate - 60) < 1;
    bad ||= !ok;
    console.log(`${ok ? "ok  " : "FAIL"} ${hz} Hz display: ${rate.toFixed(1)} ticks/s`);
  }
  if (errors.length) { console.error(errors); bad = true; }
  process.exitCode = bad ? 1 : 0;
} finally {
  await browser?.close();
  server.kill();
}
