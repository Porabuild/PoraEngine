#!/usr/bin/env node
// Pora Engine — Automated Live Native macOS Metal (`pora play`) <-> Browser WebGPU Playwright Cross-Play Soak Test
// Launches `web/lobby_server.mjs --rtt-ms 120 --jitter-ms 25 --loss-pct 15 --reorder-pct 15`,
// spawns Peer 0 = compiled native macOS Metal `./out/pora play` and Peer 1 = Playwright Chromium WebGPU page
// joining the SAME room code with deterministic `soak_v1` inputs over 300 ticks, and strictly asserts:
//   1. >= 10 smooth rollbacks executed on BOTH native Metal peer AND browser WebGPU peer
//   2. 0 disconnects, 0 console/page errors, 0 desyncs
//   3. Real network impairment occurred (packets dropped & reordered on the wire)
//   4. BIT-IDENTICAL 64-bit FNV-1a WorldChecksum (`nativeStats.checksum === browserStats.checksum`) on tick 300
//   5. 1920x1080 Native Metal PNG vs 1920x1080 Browser WebGPU PNG passes `uidiff --profile render-tolerant` with `fg_iou >= 0.99`
// Always kills `lobby_server.mjs`, native `./out/pora`, and Chromium in `finally` (zero orphan processes!).

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";
import { execFileSync, spawn, spawnSync } from "node:child_process";

// Feature bits every full-quality frame must report. Hardware ray tracing (4096) and later bits are optional.
const REQUIRED_RENDER_FLAGS = 118687;
const hasRequiredFlags = (flags) => (flags & REQUIRED_RENDER_FLAGS) === REQUIRED_RENDER_FLAGS;

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

function loadPlaywright() {
  const candidates = [
    process.env.PLAYWRIGHT_PATH,
    path.join(ROOT, "node_modules/playwright"),
    "/Users/svecherenko/work/porabuild-website/node_modules/playwright",
  ].filter(Boolean);
  const req = createRequire(import.meta.url);
  for (const c of candidates) {
    if (fs.existsSync(c)) return req(c);
  }
  return req("playwright");
}

function spawnLobbyServer(extraArgs) {
  return new Promise((resolve, reject) => {
    const serverPath = path.join(ROOT, "web", "lobby_server.mjs");
    const child = spawn(process.execPath, [serverPath, "--port", "0", "--quiet", ...extraArgs], {
      cwd: ROOT,
      stdio: ["ignore", "pipe", "pipe"],
    });
    let stdoutBuf = "";
    let stderrBuf = "";
    let settled = false;

    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        child.kill("SIGKILL");
        reject(new Error(`Timed out starting lobby_server.mjs | stderr=${stderrBuf}`));
      }
    }, 10000);

    child.stdout.on("data", (d) => {
      stdoutBuf += d.toString("utf8");
      for (const line of stdoutBuf.split("\n")) {
        if (line.startsWith("PORA_LOBBY_READY ")) {
          clearTimeout(timer);
          if (!settled) {
            settled = true;
            const info = JSON.parse(line.slice("PORA_LOBBY_READY ".length));
            resolve({ child, port: info.port, info });
          }
        }
      }
    });
    child.stderr.on("data", (d) => { stderrBuf += d.toString("utf8"); });
    child.on("exit", (code) => {
      clearTimeout(timer);
      if (!settled) {
        settled = true;
        reject(new Error(`lobby_server.mjs exited early (${code}): ${stderrBuf}`));
      }
    });
  });
}

async function killChild(child) {
  if (!child || child.exitCode !== null) return;
  try { child.kill("SIGTERM"); } catch {}
  await new Promise((resolve) => {
    const t = setTimeout(() => {
      try { child.kill("SIGKILL"); } catch {}
      resolve();
    }, 1500);
    child.once("exit", () => { clearTimeout(t); resolve(); });
  });
}

function launchChrome(chromium) {
  const chromePath = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
  const opts = {
    headless: true,
    args: [
      "--headless=new",
      "--enable-unsafe-webgpu",
      "--use-angle=metal",
      "--ignore-gpu-blocklist",
      "--disable-background-timer-throttling",
      "--disable-renderer-backgrounding",
      "--disable-backgrounding-occluded-windows",
      "--no-sandbox",
    ],
  };
  if (process.platform === "darwin" && fs.existsSync(chromePath)) {
    opts.executablePath = chromePath;
  }
  return chromium.launch(opts);
}

async function main() {
  const poraBin = process.env.PORA_BIN || path.join(ROOT, "out", "pora");
  const wasmPath = path.join(ROOT, "web", "pora_web.wasm");
  if (!fs.existsSync(poraBin)) {
    throw new Error(`Missing native binary ${poraBin}; build with: blood build pora_cli.main --export-rt --release -o out/pora`);
  }
  if (!fs.existsSync(wasmPath)) {
    throw new Error(`Missing ${wasmPath}; build with: blood build pora_web --target wasm32-unknown-unknown --emit cdylib --release --opt z --lto full -o web/pora_web.wasm`);
  }
  const ppakPath = path.join(ROOT, "web", "wave9_assets.ppak");
  const needCookPpak =
    !fs.existsSync(ppakPath) ||
    fs.statSync(ppakPath).size === 0 ||
    fs.statSync(ppakPath).mtimeMs < fs.statSync(poraBin).mtimeMs;
  if (needCookPpak) {
    execFileSync(poraBin, ["cook-web-assets", ppakPath], { cwd: ROOT, stdio: "inherit" });
  }

  const width = 1920;
  const height = 1080;
  const targetTicks = Number(process.env.PORA_COOP_TICKS ?? 300);
  const outDir = path.join(ROOT, "out");
  fs.mkdirSync(outDir, { recursive: true });

  const nativePng = path.join(outDir, "crossplay_native_metal_1080p.png");
  const nativeStatsPath = path.join(outDir, "crossplay_native_metal_stats.json");
  const browserPng = path.join(outDir, "crossplay_browser_webgpu_1080p.png");
  const diffDir = path.join(outDir, "crossplay_native_browser_diff");
  const showcaseOut = process.env.PORA_CROSSPLAY_SCREENSHOT || path.join(outDir, "wave6_crossplay_native_browser_1080p.png");

  for (const f of [nativePng, nativeStatsPath, browserPng]) {
    try { fs.rmSync(f, { force: true }); } catch {}
  }

  const { chromium } = loadPlaywright();
  const { child: serverProc, port } = await spawnLobbyServer([
    "--rtt-ms", "120",
    "--jitter-ms", "25",
    "--loss-pct", "15",
    "--reorder-pct", "15",
    "--seed", "1337",
  ]);

  let nativeProc = null;
  let browser = null;

  try {
    const newRoomRes = await fetch(`http://127.0.0.1:${port}/api/new-room`).then((r) => r.json());
    const roomCode = newRoomRes.room;
    const roomSeed = newRoomRes.seed;
    if (!roomCode || roomCode.length !== 9 || roomCode[4] !== "-") {
      throw new Error(`Invalid room code from lobby: ${JSON.stringify(newRoomRes)}`);
    }
    const lobbyWsUrl = `ws://127.0.0.1:${port}/ws`;
    console.log(
      `=== Live Native Metal <-> Browser WebGPU Cross-Play Soak (room=${roomCode}, seed=${roomSeed}, ` +
      `ticks=${targetTicks}, 120ms RTT / 25ms jitter / 15% loss / 15% reorder) ===`
    );

    // 1. Spawn Peer 0: Real compiled native macOS Metal `./out/pora play`
    let nativeStdout = "";
    let nativeStderr = "";
    const location = process.env.PORA_CROSSPLAY_LOCATION || "ashen_highlands";
    const nativeArgs = [
      "play",
      String(width),
      String(height),
      "--room", roomCode,
      "--lobby", lobbyWsUrl,
      "--coop-script", "soak_v1",
      "--coop-ticks", String(targetTicks),
      "--capture-out", nativePng,
      "--stats-out", nativeStatsPath,
    ];
    if (location !== "ashen_highlands") nativeArgs.push("--location", location);
    nativeProc = spawn(
      poraBin,
      nativeArgs,
      {
        cwd: ROOT,
        stdio: ["ignore", "pipe", "pipe"],
        env: { ...process.env, PORA_RT_POLICY: process.env.PORA_RT_POLICY || "sw_sdf" },
      }
    );
    nativeProc.stdout.on("data", (d) => { nativeStdout += d.toString("utf8"); });
    nativeProc.stderr.on("data", (d) => { nativeStderr += d.toString("utf8"); });

    const nativeExitPromise = new Promise((resolve) => {
      nativeProc.once("exit", (code, signal) => resolve({ code, signal }));
    });

    // Wait until Peer 0 (Native Metal) has connected and created/joined the room on lobby_server.mjs
    const joinDeadline = Date.now() + 10000;
    let joined = false;
    while (Date.now() < joinDeadline) {
      if (nativeProc.exitCode !== null) {
        throw new Error(`Native Peer 0 exited before Browser joined (code=${nativeProc.exitCode}): stdout=${nativeStdout} stderr=${nativeStderr}`);
      }
      const health = await fetch(`http://127.0.0.1:${port}/health`).then((r) => r.json());
      if (health.clients >= 1 && health.rooms >= 1) {
        joined = true;
        break;
      }
      await new Promise((r) => setTimeout(r, 60));
    }
    if (!joined) {
      throw new Error(`Timed out waiting for Native Peer 0 to join room ${roomCode} on ${lobbyWsUrl}`);
    }
    console.log(`PEER_0_NATIVE_READY: joined room ${roomCode} on ${lobbyWsUrl}`);

    // 2. Spawn Peer 1: Real Playwright Chromium WebGPU 1920x1080 page joining the SAME room
    browser = await launchChrome(chromium);
    const ctxB = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: 1 });
    const pageB = await ctxB.newPage();

    const browserErrors = [];
    pageB.on("pageerror", (e) => browserErrors.push(String(e)));
    pageB.on("console", (m) => { if (m.type() === "error") browserErrors.push(m.text()); });

    const locQuery = location !== "ashen_highlands" ? `&location=${encodeURIComponent(location)}` : "";
    const browserUrl =
      `http://127.0.0.1:${port}/web/index.html` +
      `?room=${encodeURIComponent(roomCode)}` +
      `&coopScript=soak_v1&coopTicks=${targetTicks}` +
      `&hud=0&w=${width}&h=${height}${locQuery}`;
    await pageB.goto(browserUrl, { waitUntil: "domcontentloaded", timeout: 30000 });

    // 3. Wait for BOTH Peer 1 (Browser WebGPU) AND Peer 0 (Native Metal) to converge to tick 300
    const soakDeadline = Date.now() + 45000;
    let browserSnap = null;
    while (Date.now() < soakDeadline) {
      browserSnap = await pageB.evaluate(() => window.__PORA_COOP?.getSnapshot() || null);
      if (browserSnap?.confirmedTick >= targetTicks) break;
      if (nativeProc.exitCode !== null && nativeProc.exitCode !== 0) {
        throw new Error(`Native Peer 0 failed mid-soak (code=${nativeProc.exitCode}): stdout=${nativeStdout} stderr=${nativeStderr}`);
      }
      await new Promise((r) => setTimeout(r, 120));
    }
    if (!browserSnap || browserSnap.confirmedTick < targetTicks) {
      throw new Error(
        `Browser Peer 1 failed to converge to tick ${targetTicks}: snap=${JSON.stringify(browserSnap)} ` +
        `errors=${browserErrors.join("; ")} nativeStdout=${nativeStdout} nativeStderr=${nativeStderr}`
      );
    }

    // Render converged tick-300 1920x1080 frame on Browser WebGPU canvas (matching fresh Metal frameSeq=0)
    // and capture the live zero-desync HUD showcase while both peers are still synced (2/2 · WS Relay)!
    browserSnap = await pageB.evaluate(() => window.__PORA_COOP.renderConfirmedFrame());
    await pageB.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    await pageB.screenshot({ path: browserPng, type: "png" });

    await pageB.evaluate(async () => {
      window.__PORA_COOP.setHudVisible(true);
      await window.__PORA_COOP.renderConfirmedFrame();
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    });
    fs.mkdirSync(path.dirname(showcaseOut), { recursive: true });
    await pageB.screenshot({ path: showcaseOut, type: "png" });
    console.log(`CROSSPLAY_SHOWCASE_SCREENSHOT: ${showcaseOut}`);

    // Wait for Native Peer 0 to finish its graceful convergence drain + Metal 4 1080p PNG render + exit 0
    const nativeExit = await Promise.race([
      nativeExitPromise,
      new Promise((_, reject) => setTimeout(() => reject(new Error("Timed out waiting for Native Peer 0 to finish PNG capture & exit")), 20000)),
    ]);
    if (nativeExit.code !== 0) {
      throw new Error(`Native Peer 0 exited with ${nativeExit.code} (signal=${nativeExit.signal}): stdout=${nativeStdout} stderr=${nativeStderr}`);
    }
    if (!fs.existsSync(nativeStatsPath)) {
      throw new Error(`Native Peer 0 did not write --stats-out ${nativeStatsPath}; stdout=${nativeStdout}`);
    }
    if (!fs.existsSync(nativePng)) {
      throw new Error(`Native Peer 0 did not write --capture-out ${nativePng}; stdout=${nativeStdout}`);
    }

    const nativeStats = JSON.parse(fs.readFileSync(nativeStatsPath, "utf8"));
    const health = await fetch(`http://127.0.0.1:${port}/health`).then((r) => r.json());

    console.log("NATIVE_METAL_PEER_0:", JSON.stringify(nativeStats));
    console.log("BROWSER_WEBGPU_PEER_1:", JSON.stringify(browserSnap));
    console.log("LOBBY_HEALTH:", JSON.stringify(health));

    // 4. Strict Cross-Play Zero-Desync Assertions
    if (!nativeStats.ok) {
      throw new Error(`Native Peer 0 stats.ok is false: ${JSON.stringify(nativeStats)}`);
    }
    if (nativeStats.slot !== 0 || browserSnap.slot !== 1) {
      throw new Error(`Unexpected slots: native=${nativeStats.slot}, browser=${browserSnap.slot}`);
    }
    if (browserErrors.length > 0) {
      throw new Error(`Browser errors detected: [${browserErrors.join("; ")}]`);
    }
    if (nativeStats.disconnects !== 0 || browserSnap.disconnectCount !== 0) {
      throw new Error(`Unexpected disconnects: native=${nativeStats.disconnects}, browser=${browserSnap.disconnectCount}`);
    }
    if (nativeStats.desync_count !== 0 || browserSnap.desyncCount !== 0) {
      throw new Error(`Desync count non-zero: native=${nativeStats.desync_count}, browser=${browserSnap.desyncCount}`);
    }
    if (nativeStats.confirmed_tick < targetTicks || browserSnap.confirmedTick < targetTicks) {
      throw new Error(`Incomplete confirmation: native=${nativeStats.confirmed_tick}, browser=${browserSnap.confirmedTick}`);
    }
    if (nativeStats.tick !== targetTicks || browserSnap.checksumTick !== targetTicks) {
      throw new Error(`Frozen tick mismatch: native=${nativeStats.tick}, browser=${browserSnap.checksumTick}`);
    }
    if (nativeStats.rollbacks < 10 || browserSnap.rollbacks < 10) {
      throw new Error(`Expected >= 10 smooth rollbacks on BOTH peers: native=${nativeStats.rollbacks}, browser=${browserSnap.rollbacks}`);
    }
    if (health.stats.dropped <= 0 || health.stats.reordered <= 0) {
      throw new Error(`Expected real packet loss & reorder on wire: ${JSON.stringify(health.stats)}`);
    }
    if (nativeStats.checksum !== browserSnap.checksumHex) {
      throw new Error(`CROSS-PLAY WORLD CHECKSUM MISMATCH! native=${nativeStats.checksum} !== browser=${browserSnap.checksumHex}`);
    }
    if (nativeStats.coop_score <= 0 || nativeStats.coop_kills <= 0 ||
        nativeStats.coop_score !== browserSnap.score || nativeStats.coop_kills !== browserSnap.kills) {
      throw new Error(
        `Combat state mismatch: native=(score=${nativeStats.coop_score},kills=${nativeStats.coop_kills}) ` +
        `browser=(score=${browserSnap.score},kills=${browserSnap.kills})`
      );
    }
    if (nativeStats.instances !== browserSnap.instanceCount || nativeStats.instances < 75) {
      throw new Error(`Instance count mismatch: native=${nativeStats.instances}, browser=${browserSnap.instanceCount}`);
    }
    const expRtPolicy = process.env.PORA_RT_POLICY || "sw_sdf";
    const flagsOk = hasRequiredFlags(nativeStats.render_flags) && (expRtPolicy !== "sw_sdf" || (nativeStats.render_flags & 4096) === 0);
    if (!flagsOk || (nativeStats.pcg_instances_emitted || 0) <= 0 || !(nativeStats.mesh_count > 0) || !(nativeStats.nb_svt_vram_kb > 0)) {
      throw new Error(`Wave 10 native cross-play metadata gate failed (required feature bits, pcg, blas or nb_svt missing): ${JSON.stringify(nativeStats)}`);
    }

    // 5. 1920x1080 Native Metal PNG vs 1920x1080 Browser WebGPU PNG visual parity via `uidiff --profile render-tolerant` (`fg_iou >= 0.99`)
    const uidiffBin = process.env.UIDIFF_BIN || "uidiff";
    const diffRun = spawnSync(
      uidiffBin,
      [
        nativePng,
        browserPng,
        "--profile", "render-tolerant",
        "--out", diffDir,
        "--format", "json",
        "--max-mae", "1.0",
        "--min-iou", "0.99",
      ],
      { cwd: ROOT, encoding: "utf-8" }
    );
    console.log("CROSSPLAY_UIDIFF:", diffRun.stdout.trim());
    if (diffRun.stderr && diffRun.stderr.trim()) {
      console.error("CROSSPLAY_UIDIFF_STDERR:", diffRun.stderr.trim());
    }
    const diffJson = diffRun.stdout.trim() ? JSON.parse(diffRun.stdout) : null;
    if (!diffJson || (diffJson.fg_iou ?? 0) < 0.99 || (diffJson.whole_mae ?? 999) > 1.0) {
      throw new Error(`Native Metal vs Browser WebGPU parity failed: ${JSON.stringify(diffJson)}`);
    }
    if ((diffJson.ref_fg_px ?? 0) < 100000 || (diffJson.after_fg_px ?? 0) < 100000) {
      throw new Error(`Rendered cross-play frame appears blank: ref_fg_px=${diffJson.ref_fg_px}, after_fg_px=${diffJson.after_fg_px}`);
    }
    if (diffRun.status !== 0) {
      throw new Error(`uidiff parity gate exited ${diffRun.status}`);
    }

    await ctxB.close();
    console.log(
      `=== LIVE NATIVE METAL <-> BROWSER WEBGPU CROSS-PLAY SOAK PASSED ` +
      `(room=${roomCode}, tick=${targetTicks}, cs=${nativeStats.checksum}, ` +
      `rollbacks=native:${nativeStats.rollbacks}/browser:${browserSnap.rollbacks}, ` +
      `fg_iou=${diffJson.fg_iou.toFixed(6)}, whole_mae=${(diffJson.whole_mae ?? 0).toFixed(3)}, ` +
      `dropped=${health.stats.dropped}, reordered=${health.stats.reordered}) ===`
    );
  } finally {
    if (browser) {
      try { await browser.close(); } catch {}
    }
    await killChild(nativeProc);
    await killChild(serverProc);
  }
}

main().catch((err) => {
  console.error("NATIVE_BROWSER_CROSSPLAY_ERROR:", err?.stack || String(err));
  process.exit(1);
});
