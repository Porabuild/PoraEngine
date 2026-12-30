#!/usr/bin/env node
// Three players on a bad connection: a native host, another native player and a browser. The host leaves, and the
// other two must keep playing the same match. Then the second native player leaves, and the browser plays on.
// Usage: node scripts/test_coop_leave.mjs (needs out/pora, web/pora_web.wasm, Chrome and a GPU)
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const PORA = path.join(ROOT, "out", "pora");
const CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const req = createRequire(import.meta.url);
const { chromium } = req([process.env.PLAYWRIGHT_PATH, path.join(ROOT, "node_modules/playwright"),
  "/Users/svecherenko/work/porabuild-website/node_modules/playwright"].find((p) => p && fs.existsSync(p)) || "playwright");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const children = new Set();
let browser = null;

function start(cmd, args) {
  const child = spawn(cmd, args, { cwd: ROOT, env: { ...process.env, PORA_HEADLESS: "1" }, stdio: ["ignore", "pipe", "inherit"] });
  children.add(child);
  child.on("exit", () => children.delete(child));
  return child;
}

function play(frames, args) {
  const child = start(PORA, ["play", "320", "180", String(frames), "beauty", ...args]);
  let out = "";
  child.stdout.on("data", (d) => { out += d; });
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => { child.kill(); reject(new Error(`native player never finished: the match hangs. ${out}`)); }, 90_000);
    child.on("close", () => {
      clearTimeout(timer);
      try { resolve(JSON.parse(out.trim().split("\n").pop())); } catch { reject(new Error(`not JSON: ${out}`)); }
    });
  });
}

try {
  const lobby = start(process.execPath, [path.join(ROOT, "web", "lobby_server.mjs"), "--port", "0",
    "--rtt-ms", "120", "--jitter-ms", "25", "--loss-pct", "15", "--reorder-pct", "15"]);
  const port = await new Promise((resolve, reject) => {
    let out = "";
    lobby.on("exit", () => reject(new Error("lobby exited")));
    lobby.stdout.on("data", (d) => {
      out += d;
      const m = out.match(/PORA_LOBBY_READY .*?"port":(\d+)/);
      if (m) resolve(Number(m[1]));
    });
  });

  // The host starts the match once all three are there; it is killed mid-match, like a crash or a lost connection
  const room = ["--room", "ABCD-EF25", "--lobby", `ws://127.0.0.1:${port}/ws`];
  const host = start(PORA, ["play", "320", "180", "100000", "beauty", ...room, "--players", "3"]);
  await sleep(1500);
  const native = play(2400, [...room, "--players", "3"]);
  await sleep(1500);
  browser = await chromium.launch({
    headless: true, executablePath: fs.existsSync(CHROME) ? CHROME : undefined,
    args: ["--headless=new", "--enable-unsafe-webgpu", "--use-angle=metal", "--ignore-gpu-blocklist",
      "--disable-background-timer-throttling", "--disable-renderer-backgrounding"],
  });
  const page = await (await browser.newContext({ viewport: { width: 640, height: 360 } })).newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto(`http://127.0.0.1:${port}/web/index.html?room=ABCD-EF25&w=640&h=360`, { waitUntil: "domcontentloaded" });
  const snap = () => page.evaluate(() => window.__PORA_COOP?.getSnapshot() || null);

  let before = null;
  for (let i = 0; i < 300 && !(before?.confirmedTick > 200); i++) { await sleep(100); before = await snap(); }
  assert.ok(before?.confirmedTick > 200, `three players play together: ${JSON.stringify(before)}`);
  assert.deepEqual([before.slot, before.peers], [2, 3]);
  host.kill("SIGKILL");
  await sleep(3000);
  const after = await snap();
  assert.equal(after.peers, 2);
  assert.ok(after.confirmedTick > before.confirmedTick + 100,
    `the match goes on after the host is gone: ${before.confirmedTick} -> ${after.confirmedTick}`);

  const n = await native;
  assert.equal(n.ok, true, n.error);
  assert.equal(n.net_slot, 1);
  assert.ok(n.net_confirmed_tick > after.confirmedTick);
  assert.equal(n.net_desync_count, 0);
  assert.ok(n.net_verified_audits > 0, "checksums were compared");

  await sleep(500);
  const a = await snap();
  assert.equal(a.slot, 2);
  // About 25 checksums are sent after the host is gone; some are lost on purpose
  assert.ok(a.verifiedAudits >= before.verifiedAudits + 5,
    `the two who stay still compare checksums: ${before.verifiedAudits} -> ${a.verifiedAudits}`);
  assert.equal(a.desyncCount, 0);
  await sleep(2000);
  const b = await snap();
  assert.ok(b.confirmedTick > a.confirmedTick + 60 && b.confirmedTick > n.net_tick,
    `the browser plays on alone: ${a.confirmedTick} -> ${b.confirmedTick}, native left at ${n.net_tick}`);
  assert.deepEqual(errors, []);
  console.log(`co-op leave: ok (host killed near ${before.confirmedTick}, native left at ${n.net_tick}, browser at ${b.confirmedTick}, ` +
    `audits ${n.net_verified_audits}/${b.verifiedAudits}, desyncs 0)`);
} finally {
  await browser?.close();
  for (const c of children) c.kill();
}
