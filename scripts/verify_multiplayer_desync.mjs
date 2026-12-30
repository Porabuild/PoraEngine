#!/usr/bin/env node
// Pora Engine — Automated 2-Browser Playwright Harsh-Network Zero-Desync Multiplayer Gate
// Spawns `web/lobby_server.mjs --rtt-ms 120 --jitter-ms 25 --loss-pct 15 --reorder-pct 15`,
// opens 2 independent Chromium WebGPU 1080p browser contexts connected via `?room=XXXX-XXXX`,
// drives distinct deterministic P1 & P2 movement/combat inputs for 300 ticks, and asserts:
//   1. >= 10 smooth rollbacks executed on both peers & 0 disconnects/console/page errors
//   2. Real network impairment occurred (packets dropped & reordered on the wire)
//   3. Bit-identical 64-bit FNV-1a WorldChecksum (`csA === csB`) on converged tick 300
//   4. Peer-A vs Peer-B 1080p WebGPU screenshots pass `uidiff --profile render-tolerant` (`fg_iou >= 0.99`)
//   5. Direct P2P WebRTC `RTCDataChannel` (`ordered: false, maxRetransmits: 0`) handshake succeeds cleanly
// Always kills all spawned lobby servers and Chromium instances in `finally`.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";
import { execFileSync, spawn, spawnSync } from "node:child_process";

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
      const lines = stdoutBuf.split("\n");
      for (const line of lines) {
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
  child.kill("SIGTERM");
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

async function runHarshNetworkDesyncGate(chromium) {
  const width = 1920;
  const height = 1080;
  const targetTicks = Number(process.env.PORA_COOP_TICKS ?? 300);
  const outDir = path.join(ROOT, "out");
  fs.mkdirSync(outDir, { recursive: true });
  const peerAPng = path.join(outDir, "coop_peerA_1080p.png");
  const peerBPng = path.join(outDir, "coop_peerB_1080p.png");
  const diffDir = path.join(outDir, "coop_parity_diff");
  const hudScreenshot = process.env.PORA_COOP_SCREENSHOT || path.join(outDir, "wave5_eday_coop_1080p.png");

  const { child: serverProc, port } = await spawnLobbyServer([
    "--rtt-ms", "120",
    "--jitter-ms", "25",
    "--loss-pct", "15",
    "--reorder-pct", "15",
    "--seed", "1337",
  ]);
  let browser = null;
  let browserB = null;

  try {
    const newRoomRes = await fetch(`http://127.0.0.1:${port}/api/new-room`).then((r) => r.json());
    const roomCode = newRoomRes.room;
    if (!roomCode || roomCode.length !== 9 || roomCode[4] !== "-") {
      throw new Error(`Invalid generated room code: ${JSON.stringify(newRoomRes)}`);
    }
    console.log(`LOBBY_ROOM: ${roomCode} (port=${port}, 120ms RTT / 25ms jitter / 15% loss / 15% reorder)`);

    // One browser per player: in a shared one, a busy first page can keep the second waiting for a GPU adapter
    browser = await launchChrome(chromium);
    browserB = await launchChrome(chromium);
    const ctxA = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: 1 });
    const ctxB = await browserB.newContext({ viewport: { width, height }, deviceScaleFactor: 1 });
    const pageA = await ctxA.newPage();
    const pageB = await ctxB.newPage();

    const errorsA = [];
    const errorsB = [];
    pageA.on("pageerror", (e) => errorsA.push(String(e)));
    pageA.on("console", (m) => { if (m.type() === "error") errorsA.push(m.text()); });
    pageB.on("pageerror", (e) => errorsB.push(String(e)));
    pageB.on("console", (m) => { if (m.type() === "error") errorsB.push(m.text()); });

    const locParam = process.env.PORA_COOP_LOCATION || "ashen_highlands";
    const locQuery = locParam !== "ashen_highlands" ? `&location=${encodeURIComponent(locParam)}` : "";
    const baseUrl = `http://127.0.0.1:${port}/web/index.html?room=${encodeURIComponent(roomCode)}&seed=2026&script_ticks=${targetTicks}&hud=0&w=${width}&h=${height}${locQuery}`;

    // Connect Host (Peer A, slot 0), wait until joined room, then connect Friend (Peer B, slot 1)
    await pageA.goto(baseUrl, { waitUntil: "domcontentloaded", timeout: 30000 });
    await pageA.waitForFunction(
      () => Boolean(window.__PORA_COOP && window.__PORA_COOP.getNetState()?.roomCode),
      { timeout: 15000 }
    );

    await pageB.goto(baseUrl, { waitUntil: "domcontentloaded", timeout: 30000 });

    // Wait for BOTH independent Chromium WebGPU browsers to execute 300 ticks and converge
    const deadline = Date.now() + 30000;
    let snapA = null, snapB = null;
    while (Date.now() < deadline) {
      [snapA, snapB] = await Promise.all([
        pageA.evaluate(() => window.__PORA_COOP?.getSnapshot() || null),
        pageB.evaluate(() => window.__PORA_COOP?.getSnapshot() || null),
      ]);
      if (snapA?.confirmedTick >= targetTicks && snapB?.confirmedTick >= targetTicks) {
        break;
      }
      await new Promise((r) => setTimeout(r, 120));
    }

    if (!snapA || !snapB || snapA.confirmedTick < targetTicks || snapB.confirmedTick < targetTicks) {
      throw new Error(
        `Peers failed to converge to tick ${targetTicks}: A=${JSON.stringify(snapA)} | B=${JSON.stringify(snapB)} | ` +
        `errA=${errorsA.join("; ")} | errB=${errorsB.join("; ")}`
      );
    }

    const health = await fetch(`http://127.0.0.1:${port}/health`).then((r) => r.json());
    console.log("LOBBY_HEALTH:", JSON.stringify(health));

    // Render converged tick 300 frame on both independent WebGPU canvases
    [snapA, snapB] = await Promise.all([
      pageA.evaluate(() => window.__PORA_COOP.renderConfirmedFrame()),
      pageB.evaluate(() => window.__PORA_COOP.renderConfirmedFrame()),
    ]);
    await Promise.all([
      pageA.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))),
      pageB.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))),
    ]);

    console.log("PEER_A:", JSON.stringify(snapA));
    console.log("PEER_B:", JSON.stringify(snapB));

    // Strict Zero-Desync Assertions
    if (errorsA.length > 0 || errorsB.length > 0) {
      throw new Error(`Browser errors detected: A=[${errorsA.join("; ")}] B=[${errorsB.join("; ")}]`);
    }
    if (snapA.disconnectCount !== 0 || snapB.disconnectCount !== 0) {
      throw new Error(`Unexpected disconnects: A=${snapA.disconnectCount}, B=${snapB.disconnectCount}`);
    }
    if (snapA.desyncCount !== 0 || snapB.desyncCount !== 0) {
      throw new Error(`Desync audit mismatch detected: A=${snapA.desyncCount}, B=${snapB.desyncCount}`);
    }
    if (snapA.rollbacks < 10 || snapB.rollbacks < 10) {
      throw new Error(`Expected >= 10 smooth rollbacks on both peers under harsh network: A=${snapA.rollbacks}, B=${snapB.rollbacks}`);
    }
    if (snapA.checksumTick !== targetTicks || snapB.checksumTick !== targetTicks) {
      throw new Error(`Expected converged tick ${targetTicks}: A=${snapA.checksumTick}, B=${snapB.checksumTick}`);
    }
    if (snapA.checksumHex !== snapB.checksumHex) {
      throw new Error(`WORLD CHECKSUM MISMATCH! csA=${snapA.checksumHex} !== csB=${snapB.checksumHex}`);
    }
    if (snapA.score <= 0 || snapA.kills <= 0 || snapA.score !== snapB.score || snapA.kills !== snapB.kills) {
      throw new Error(`Combat state mismatch: A=(score=${snapA.score},kills=${snapA.kills}) B=(score=${snapB.score},kills=${snapB.kills})`);
    }
    if (!(snapA.meshPoolMeshes > 0)) {
      throw new Error(`Expected a non-empty mesh pool on both peers: A=${snapA.meshPoolMeshes}, B=${snapB.meshPoolMeshes}`);
    }
    if (snapA.meshPoolMeshes !== snapB.meshPoolMeshes) {
      throw new Error(`Mesh pool mismatch: A=${snapA.meshPoolMeshes}, B=${snapB.meshPoolMeshes}`);
    }
    if (snapA.hasNbSvt && !(snapA.nbSvtVramKb > 0)) {
      throw new Error(`Expected a loaded NB-SVT atlas, got: ${snapA.nbSvtVramKb}`);
    }
    if (snapA.instanceCount < 75 || snapA.instanceCount !== snapB.instanceCount) {
      throw new Error(`Expected >= 75 identical Wave 9 Ashen Highlands co-op instances: A=${snapA.instanceCount}, B=${snapB.instanceCount}`);
    }
    if (fs.existsSync(path.join(ROOT, "out", "shaders", "arena_pbr.slang.wgsl")) && (!snapA.v4Pipeline || !snapB.v4Pipeline)) {
      throw new Error(`Expected active multi-pass WebGPU v4/v5 pipeline when out/shaders exists: A=${snapA.v4Pipeline}, B=${snapB.v4Pipeline}`);
    }
    if (health.stats.dropped <= 0 || health.stats.reordered <= 0) {
      throw new Error(`Impairment proxy did not drop/reorder packets: ${JSON.stringify(health.stats)}`);
    }

    // Peer-A vs Peer-B 1080p WebGPU visual parity via uidiff (--profile render-tolerant, fg_iou >= 0.99)
    await Promise.all([
      pageA.screenshot({ path: peerAPng, type: "png" }),
      pageB.screenshot({ path: peerBPng, type: "png" }),
    ]);

    const uidiffBin = process.env.UIDIFF_BIN || "uidiff";
    const diffRun = spawnSync(
      uidiffBin,
      [
        peerAPng,
        peerBPng,
        "--profile", "render-tolerant",
        "--out", diffDir,
        "--format", "json",
        "--min-iou", "0.99",
        "--max-mae", "1.0",
      ],
      { cwd: ROOT, encoding: "utf-8" }
    );
    console.log("COOP_UIDIFF:", diffRun.stdout.trim());
    if (diffRun.stderr && diffRun.stderr.trim()) {
      console.error("COOP_UIDIFF_STDERR:", diffRun.stderr.trim());
    }
    if (diffRun.status !== 0) {
      throw new Error(`Peer-A vs Peer-B uidiff parity failed (exit ${diffRun.status})`);
    }
    const diffJson = JSON.parse(diffRun.stdout);
    if (!diffJson || (diffJson.ref_fg_px ?? 0) < 100000 || (diffJson.after_fg_px ?? 0) < 100000) {
      throw new Error(`Rendered co-op frame appears blank/black: ref_fg_px=${diffJson?.ref_fg_px}, after_fg_px=${diffJson?.after_fg_px}`);
    }

    // Capture full 1920x1080 WebGPU co-op screenshot WITH live Play-With-Friends zero-desync HUD visible!
    await pageA.evaluate(async () => {
      window.__PORA_COOP.setHudVisible(true);
      await window.__PORA_COOP.renderConfirmedFrame();
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    });
    fs.mkdirSync(path.dirname(hudScreenshot), { recursive: true });
    await pageA.screenshot({ path: hudScreenshot, type: "png" });
    console.log(`COOP_HUD_SCREENSHOT: ${hudScreenshot}`);

    await ctxA.close();
    await ctxB.close();
    return { roomCode, snapA, snapB, health, hudScreenshot };
  } finally {
    if (browser) await browser.close();
    if (browserB) await browserB.close();
    await killChild(serverProc);
  }
}

async function runWebRtcDataChannelGate(chromium) {
  const { child: serverProc, port } = await spawnLobbyServer(["--seed", "2027"]);
  let browser = null;
  try {
    const { room: roomCode } = await fetch(`http://127.0.0.1:${port}/api/new-room`).then((r) => r.json());
    browser = await launchChrome(chromium);
    const ctxA = await browser.newContext({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 });
    const ctxB = await browser.newContext({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 });
    const pageA = await ctxA.newPage();
    const pageB = await ctxB.newPage();

    const url = `http://127.0.0.1:${port}/web/index.html?room=${encodeURIComponent(roomCode)}&seed=2027&transport=webrtc&script_ticks=60&hud=0&w=1280&h=720`;
    await pageA.goto(url, { waitUntil: "domcontentloaded", timeout: 30000 });
    await pageA.waitForFunction(() => Boolean(window.__PORA_COOP?.getNetState()?.roomCode), { timeout: 15000 });
    await pageB.goto(url, { waitUntil: "domcontentloaded", timeout: 30000 });

    const deadline = Date.now() + 15000;
    let snapA = null, snapB = null;
    while (Date.now() < deadline) {
      [snapA, snapB] = await Promise.all([
        pageA.evaluate(() => window.__PORA_COOP?.getSnapshot() || null),
        pageB.evaluate(() => window.__PORA_COOP?.getSnapshot() || null),
      ]);
      if (snapA?.confirmedTick >= 60 && snapB?.confirmedTick >= 60 && snapA.dcOpen && snapB.dcOpen) {
        break;
      }
      await new Promise((r) => setTimeout(r, 100));
    }

    if (!snapA?.dcOpen || !snapB?.dcOpen) {
      throw new Error(`WebRTC DataChannel failed to open: A=${JSON.stringify(snapA)} | B=${JSON.stringify(snapB)}`);
    }
    if (snapA.checksumHex !== snapB.checksumHex) {
      throw new Error(`WebRTC P2P checksum mismatch: ${snapA.checksumHex} !== ${snapB.checksumHex}`);
    }
    console.log(
      `WEBRTC_P2P_PASS: room=${roomCode} transport=${snapA.transportName}/${snapB.transportName} ` +
      `ticks=${snapA.confirmedTick} cs=${snapA.checksumHex}`
    );

    await ctxA.close();
    await ctxB.close();
  } finally {
    if (browser) await browser.close();
    await killChild(serverProc);
  }
}

async function runNativeLobbyCrossplayGate() {
  const { child: serverProc, port } = await spawnLobbyServer(["--seed", "2028"]);
  try {
    const run = spawnSync(
      "blood",
      ["test", "pora_net_native.tests.native_ws_client_live_lobby_server_crossplay_probe", "--guard"],
      {
        cwd: ROOT,
        encoding: "utf-8",
        env: { ...process.env, PORA_LIVE_LOBBY_PORT: String(port) },
      }
    );
    if (run.stdout && run.stdout.trim()) console.log(run.stdout.trim());
    if (run.stderr && run.stderr.trim()) console.error(run.stderr.trim());
    if (run.status !== 0) {
      throw new Error(`Native-to-lobby RFC-6455 cross-play test failed (exit ${run.status})`);
    }
    const health = await fetch(`http://127.0.0.1:${port}/health`).then((r) => r.json());
    console.log(`NATIVE_CROSSPLAY_PASS: port=${port} lobby_health=${JSON.stringify(health)}`);
  } finally {
    await killChild(serverProc);
  }
}

async function main() {
  const wasmPath = path.join(ROOT, "web", "pora_web.wasm");
  if (!fs.existsSync(wasmPath)) {
    throw new Error(`Missing ${wasmPath}; build with blood build pora_web --target wasm32-unknown-unknown --emit cdylib --release --opt z --lto full -o web/pora_web.wasm`);
  }
  const poraBin = process.env.PORA_BIN || path.join(ROOT, "out", "pora");
  const ppakPath = path.join(ROOT, "web", "wave9_assets.ppak");
  const ppakMissing = !fs.existsSync(ppakPath) || fs.statSync(ppakPath).size === 0;
  const ppakStale = !ppakMissing && fs.existsSync(poraBin) && fs.statSync(ppakPath).mtimeMs < fs.statSync(poraBin).mtimeMs;
  if (ppakMissing || ppakStale) {
    if (!fs.existsSync(poraBin)) {
      throw new Error(`Missing ${ppakPath} and ${poraBin}; build out/pora and run ./out/pora cook-web-assets web/wave9_assets.ppak`);
    }
    execFileSync(poraBin, ["cook-web-assets", ppakPath], { cwd: ROOT, stdio: "inherit" });
  }
  const { chromium } = loadPlaywright();

  console.log("=== 1. Harsh-Network 2-Browser WebGPU Ashen Highlands Co-Op Zero-Desync Gate (120ms RTT, 25ms jitter, 15% loss, 15% reorder) ===");
  const res = await runHarshNetworkDesyncGate(chromium);

  console.log("=== 2. Direct P2P WebRTC RTCDataChannel (ordered:false, maxRetransmits:0) Signaling Gate ===");
  await runWebRtcDataChannelGate(chromium);

  console.log("=== 3. Native Cross-Play RFC-6455 TCP WebSocket -> Live lobby_server.mjs Gate ===");
  await runNativeLobbyCrossplayGate();

  console.log(
    `=== MULTIPLAYER ZERO-DESYNC GATE PASSED (room=${res.roomCode}, cs=${res.snapA.checksumHex}, ` +
    `meshes=${res.snapA.meshPoolMeshes}, inst=${res.snapA.instanceCount}, v4=${res.snapA.v4Pipeline}, ` +
    `rollbacks=${res.snapA.rollbacks}/${res.snapB.rollbacks}, dropped=${res.health.stats.dropped}, reordered=${res.health.stats.reordered}) ===`
  );
}

main().catch((err) => {
  console.error("MULTIPLAYER_GATE_ERROR:", err?.stack || String(err));
  process.exit(1);
});
