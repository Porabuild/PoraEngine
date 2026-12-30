#!/usr/bin/env node
// Pora Engine — Automated Playwright Browser WebGPU 1080p Capture + Metal-vs-WebGPU `uidiff` Parity Gate.
// Boots an ephemeral local COOP/COEP HTTP server, renders Pora Arena in Chromium WebGPU (Dawn/Metal)
// from the compiled Blood WASM32 binary (`web/pora_web.wasm`) at 1920x1080, and compares the output
// pixel-for-pixel against native macOS Metal (`out/arena_1080p_metal.png`) via `uidiff`.

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";
import { execFileSync, spawnSync } from "node:child_process";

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

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".wgsl": "text/plain; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".png": "image/png",
  ".ppak": "application/octet-stream",
};

function startServer() {
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      const reqUrl = new URL(req.url || "/", "http://127.0.0.1");
      if (reqUrl.pathname === "/api/shaders") {
        const shaderDir = path.join(ROOT, "out", "shaders");
        const v4Files = [
          "mega_geometry.slang.wgsl",
          "vsm_shadow.slang.wgsl",
          "hiz_downsample.slang.wgsl",
          "arena_pbr.slang.wgsl",
          "radiance_cascades_gi.slang.wgsl",
          "post_agx_bloom.slang.wgsl",
        ];
        const v8Files = [
          "nanite_cull.slang.wgsl",
          "nanite_raster.slang.wgsl",
          "nanite_shade.slang.wgsl",
          "nanite_tsr.slang.wgsl",
        ];
        const hasFile = (f) => fs.existsSync(path.join(shaderDir, f));
        const v4Ready = v4Files.every(hasFile);
        const hasParticles = hasFile("gpu_particles.slang.wgsl");
        const hasRtSdf = hasFile("rt_sdf_trace.slang.wgsl");
        const hasNaniteCull = hasFile(v8Files[0]);
        const hasNaniteRaster = hasFile(v8Files[1]);
        const hasNaniteShade = hasFile(v8Files[2]);
        const hasNaniteTsr = hasFile(v8Files[3]);
        const hasPcgScatter = hasFile("pcg_scatter.slang.wgsl");
        const v5Ready = v4Ready && hasParticles;
        const v6Ready = v5Ready && hasRtSdf;
        const v8Ready = v6Ready && hasNaniteCull && hasNaniteRaster && hasNaniteShade && hasNaniteTsr;
        const w10Ready = v8Ready && hasPcgScatter;
        const files = v4Ready
          ? [
              ...v4Files,
              ...(hasParticles ? ["gpu_particles.slang.wgsl"] : []),
              ...(hasRtSdf ? ["rt_sdf_trace.slang.wgsl"] : []),
              ...(v8Ready ? v8Files : []),
              ...(w10Ready ? ["pcg_scatter.slang.wgsl"] : []),
            ]
          : [];
        res.writeHead(200, { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" });
        res.end(JSON.stringify({
          v4Ready, v5Ready, v6Ready, v8Ready, w10Ready,
          hasParticles, hasRtSdf,
          hasNaniteCull, hasNaniteRaster, hasNaniteShade, hasNaniteTsr,
          hasPcgScatter,
          files,
        }));
        return;
      }
      let rel = decodeURIComponent(reqUrl.pathname).replace(/^\/+/, "");
      if (!rel || rel === "web" || rel === "web/") rel = "web/index.html";
      const abs = path.resolve(ROOT, rel);
      const allowed = [
        path.join(ROOT, "web") + path.sep,
        path.join(ROOT, "shaders") + path.sep,
        path.join(ROOT, "out", "shaders") + path.sep,
      ].some((p) => abs.startsWith(p));
      if (!allowed || !fs.existsSync(abs) || fs.statSync(abs).isDirectory()) {
        res.writeHead(404);
        res.end("Not found");
        return;
      }
      const ext = path.extname(abs);
      res.writeHead(200, {
        "Content-Type": MIME[ext] || "application/octet-stream",
        "Cross-Origin-Opener-Policy": "same-origin",
        "Cross-Origin-Embedder-Policy": "require-corp",
        "Cache-Control": "no-store",
      });
      fs.createReadStream(abs).pipe(res);
    });
    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ server, port: addr.port });
    });
  });
}

async function main() {
  const ticks = Number(process.env.PORA_PARITY_TICKS ?? 90);
  const mode = Number(process.env.PORA_PARITY_MODE ?? 0);
  const location = process.env.PORA_PARITY_LOCATION || process.env.PORA_PARITY_BIOME || "ashen_highlands";
  const biome = location;
  const preset = process.env.PORA_PARITY_PRESET || "ultra_aaa";
  const isDefaultLocation = location === "ashen_highlands";
  const modeName = ["beauty", "albedo", "normals", "depth", "lights", "clusters", "vsm", "gi", "ao", "svt", "rt", "tris", "nanite_rast", "motion"][mode] ?? "beauty";
  const width = 1920;
  const height = 1080;
  const outMetal = path.join(ROOT, "out", `arena_1080p_metal_${modeName}.png`);
  const outWebgpu = path.join(ROOT, "out", `arena_1080p_webgpu_${modeName}.png`);
  const outDiffDir = path.join(ROOT, "out", `parity_diff_${modeName}`);
  fs.mkdirSync(path.join(ROOT, "out"), { recursive: true });

  // 1. Render reference 1080p frame on native macOS Metal (deterministic SW SDF policy for pixel-parity vs WebGPU)
  const poraBin = path.join(ROOT, "out", "pora");
  if (!fs.existsSync(poraBin)) {
    throw new Error(`Missing ${poraBin}; build with: blood build pora_cli.main --export-rt --release -o out/pora`);
  }
  const rtPolicy = process.env.PORA_RT_POLICY || "sw_sdf";
  const renderArgs = ["render", outMetal, String(width), String(height), modeName, String(ticks)];
  if (!isDefaultLocation) renderArgs.push("--location", location);
  if (preset !== "ultra_aaa") renderArgs.push("--preset", preset);
  const metalRun = spawnSync(
    poraBin,
    renderArgs,
    { cwd: ROOT, encoding: "utf-8", env: { ...process.env, PORA_RT_POLICY: rtPolicy } }
  );
  if (metalRun.status !== 0) {
    throw new Error(`Metal render failed: ${metalRun.stdout}\n${metalRun.stderr}`);
  }
  console.log("METAL:", metalRun.stdout.trim());
  const metalMeta = JSON.parse(metalRun.stdout.trim());
  const expMetalFlagsOk = preset === "ultra_aaa"
    ? hasRequiredFlags(metalMeta.render_flags) && (rtPolicy !== "sw_sdf" || (metalMeta.render_flags & 4096) === 0)
    : (metalMeta.render_flags & 8192) !== 0;
  if (!metalMeta.ok || !expMetalFlagsOk || !(metalMeta.mesh_count > 0) || !(metalMeta.nb_svt_vram_kb > 0)) {
    throw new Error(`Wave 10 Metal reference gate failed (required feature bits, blas or nb_svt missing): ${JSON.stringify(metalMeta)}`);
  }

  // Ensure Wave 9 cooked asset pack exists and is fresh relative to out/pora before serving.
  const ppakPath = path.join(ROOT, "web", "wave9_assets.ppak");
  const needCookPpak =
    !fs.existsSync(ppakPath) ||
    fs.statSync(ppakPath).size === 0 ||
    fs.statSync(ppakPath).mtimeMs < fs.statSync(poraBin).mtimeMs;
  if (needCookPpak) {
    execFileSync(poraBin, ["cook-web-assets", ppakPath], { cwd: ROOT, stdio: "inherit" });
  }

  // 2. Capture Browser WebGPU 1080p frame via Playwright Chromium (Dawn/Metal backend)
  const { chromium } = loadPlaywright();
  const { server, port } = await startServer();
  let browser;
  try {
    const chromePath = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
    const launchOpts = {
      headless: true,
      args: [
        "--headless=new",
        "--enable-unsafe-webgpu",
        "--use-angle=metal",
        "--ignore-gpu-blocklist",
        "--no-sandbox",
      ],
    };
    if (process.platform === "darwin" && fs.existsSync(chromePath)) {
      launchOpts.executablePath = chromePath;
    }

    browser = await chromium.launch(launchOpts);
    const context = await browser.newContext({
      viewport: { width, height },
      deviceScaleFactor: 1,
    });
    const page = await context.newPage();

    const consoleErrors = [];
    page.on("pageerror", (err) => consoleErrors.push(String(err)));
    page.on("console", (msg) => {
      if (msg.type() === "error" || msg.type() === "warning") consoleErrors.push(`[${msg.type()}] ${msg.text()}`);
    });

    const extraQ = `${!isDefaultLocation ? `&location=${encodeURIComponent(location)}` : ""}${preset !== "ultra_aaa" ? `&preset=${encodeURIComponent(preset)}` : ""}`;
    const url = `http://127.0.0.1:${port}/web/index.html?capture=1&seed=2026&enemies=260&ticks=${ticks}&mode=${mode}&w=${width}&h=${height}${extraQ}`;
    await page.goto(url, { waitUntil: "domcontentloaded", timeout: 30000 });
    await page.waitForFunction(
      () => Boolean(window.__PORA_CAPTURE_READY || window.__PORA_CAPTURE_ERROR),
      { timeout: 30000 }
    );

    const err = await page.evaluate(() => window.__PORA_CAPTURE_ERROR || null);
    if (err) {
      throw new Error(`WebGPU capture error: ${err} | console: ${consoleErrors.join("; ")}`);
    }
    const meta = await page.evaluate(() => window.__PORA_CAPTURE_READY);
    console.log("WEBGPU:", JSON.stringify(meta));
    if (!meta?.v6Pipeline) {
      throw new Error(`Expected full Wave 9 WebGPU pipeline (v6Pipeline=true), got: ${JSON.stringify(meta)}`);
    }
    if (!meta?.hasNbSvt || !(meta.nbSvtVramKb > 0)) {
      throw new Error(`Expected Wave 9 8:1 NB-SVT atlas (nbSvtVramKb > 0), got: ${JSON.stringify(meta)}`);
    }
    if (meta.meshPoolMeshes !== metalMeta.mesh_count) {
      throw new Error(`Browser mesh pool (${meta.meshPoolMeshes}) differs from native (${metalMeta.mesh_count})`);
    }
    const hudHiddenCheck = await page.evaluate(() => {
      const ids = ["hud-top-left", "party-frames", "hud-top-right", "boss-hp-bar", "arpg-bottom-bar", "arpg-drawer", "arpg-tooltip", "hud", "diag", "scene-controls", "weapon-toggle", "telemetry-strip", "controls", "coop-panel"];
      return ids.every((id) => {
        const el = document.getElementById(id);
        return !el || getComputedStyle(el).display === "none";
      });
    });
    if (!hudHiddenCheck) {
      throw new Error("Expected ALL dark-fantasy Diabloid HUD containers to be display:none under ?capture=1!");
    }
    if (consoleErrors.length > 0) console.error("WEBGPU_CONSOLE:", consoleErrors.slice(0, 10).join(" || "));

    // Give browser compositor one animation frame to present the submitted WebGPU swapchain texture
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    await page.screenshot({ path: outWebgpu, type: "png" });

    // Wave 9 smoke verification on the same Chromium instance: verify `?location=sunken_mire&preset=competitive`
    // unpacks bit-2 CompetitiveEsports, skips heavy GI/SSR/Bloom/RT passes, and auto-hides ALL HUD containers in ?capture=1.
    if (mode === 0 && isDefaultLocation && preset === "ultra_aaa" && process.env.PORA_SKIP_WAVE7_WEB_SMOKE !== "1") {
      const compPage = await context.newPage();
      const compErrors = [];
      compPage.on("pageerror", (e) => compErrors.push(String(e)));
      compPage.on("console", (m) => { if (m.type() === "error") compErrors.push(m.text()); });
      const compUrl = `http://127.0.0.1:${port}/web/index.html?capture=1&seed=2026&enemies=120&ticks=15&mode=0&location=sunken_mire&preset=competitive&w=1280&h=720`;
      await compPage.goto(compUrl, { waitUntil: "domcontentloaded", timeout: 30000 });
      await compPage.waitForFunction(
        () => Boolean(window.__PORA_CAPTURE_READY || window.__PORA_CAPTURE_ERROR),
        { timeout: 30000 }
      );
      const compErr = await compPage.evaluate(() => window.__PORA_CAPTURE_ERROR || null);
      if (compErr || compErrors.length > 0) {
        throw new Error(`Wave 9 WebGPU SunkenMire+Competitive smoke error: ${compErr || compErrors.join("; ")}`);
      }
      const compCheck = await compPage.evaluate(() => {
        const ids = ["hud-top-left", "party-frames", "hud-top-right", "boss-hp-bar", "arpg-bottom-bar", "arpg-drawer", "arpg-tooltip", "hud", "diag", "scene-controls", "weapon-toggle", "telemetry-strip", "controls", "coop-panel"];
        const allHidden = ids.every((id) => {
          const el = document.getElementById(id);
          return !el || getComputedStyle(el).display === "none";
        });
        return { meta: window.__PORA_CAPTURE_READY, controlsHidden: allHidden };
      });
      const cm = compCheck.meta;
      const heavyMask = 4 | 8 | 128 | 256 | 2048; // RESTIR | RC_GI_AO | PARTICLES | SSR | RT
      if (!cm?.ok || cm.biomeId !== 1 || cm.location !== "sunken_mire" || cm.preset !== "competitive_esports" || cm.qualityId !== 1 || !cm.competitiveMode || (cm.activeRenderFlags & 8192) === 0 || (cm.activeRenderFlags & heavyMask) !== 0 || cm.rtMode !== 0 || !compCheck.controlsHidden) {
        throw new Error(`Wave 9 WebGPU SunkenMire+Competitive assertion failed: ${JSON.stringify(compCheck)}`);
      }
      console.log("WEBGPU_WAVE9_SMOKE:", JSON.stringify({ location: cm.location, preset: cm.preset, flags: cm.activeRenderFlags, rtMode: cm.rtMode, controlsHidden: compCheck.controlsHidden }));
      await compPage.close();
    }
  } finally {
    if (browser) await browser.close();
    server.close();
  }

  // 3. Compare Native macOS Metal 1080p vs Browser WebGPU 1080p using `uidiff`
  const uidiffBin = process.env.UIDIFF_BIN || "uidiff";
  const maxMae = process.env.PORA_PARITY_MAX_MAE || "1.0";
  const minIou = process.env.PORA_PARITY_MIN_IOU || "0.99";
  const diffRun = spawnSync(
    uidiffBin,
    [
      outMetal,
      outWebgpu,
      "--profile", "render-tolerant",
      "--out", outDiffDir,
      "--format", "json",
      "--max-mae", maxMae,
      "--min-iou", minIou,
    ],
    { cwd: ROOT, encoding: "utf-8" }
  );

  console.log("UIDIFF:", diffRun.stdout.trim());
  if (diffRun.stderr && diffRun.stderr.trim()) {
    console.error("UIDIFF_STDERR:", diffRun.stderr.trim());
  }
  if (diffRun.status !== 0) {
    process.exit(diffRun.status || 2);
  }
  if (process.env.PORA_PARITY_ASSERT_ZERO_BOXES === "1") {
    const parsed = JSON.parse(diffRun.stdout.trim());
    const boxes = parsed.boxes || [];
    if (boxes.length !== 0) {
      throw new Error(`Expected zero variance boxes=[] on ${modeName}, got ${boxes.length}: ${JSON.stringify(boxes)}`);
    }
  }
  console.log(`=== Metal vs WebGPU 1080p (${modeName}) PARITY PASSED ===`);
}

main().catch((err) => {
  console.error("PARITY_ERROR:", err?.stack || String(err));
  process.exit(1);
});
