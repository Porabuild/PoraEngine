#!/usr/bin/env node
// Automated Live Persistent-Pipe (Non-EOF) Streaming Test for `pora mcp`.
// Proves that request #1 gets an immediate JSON-RPC reply while stdin remains OPEN,
// followed by requests exercising all 14 MCP tools (7 original + 4 Wave 4 + 3 Wave 5:
// `pora_scene_mutate` with live persistent undo, `pora_net_inspect`, `pora_compare_renders`,
// plus 8 per-pass `pass_*_us` hardware GPU timings in `pora_perf_report`) on ONE live pipe.
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const binPath = process.argv[2] || "./out/pora";
const minMtWorkers = os.cpus().length >= 2 ? 2 : 1;
const uidiffProbe = spawnSync("uidiff", ["--help"], { stdio: "ignore" });
const hasUidiff = !uidiffProbe.error && uidiffProbe.status === 0;
const expectedCompareEngine = hasUidiff ? "uidiff" : "pure_blood";

async function run() {
  const proc = spawn(binPath, ["mcp"], { stdio: ["pipe", "pipe", "pipe"] });
  let stderrBuf = "";
  proc.stderr.on("data", (d) => { stderrBuf += d.toString(); });

  const lineQueue = [];
  let pendingResolve = null;
  let partial = "";

  proc.stdout.on("data", (chunk) => {
    partial += chunk.toString("utf8");
    let idx;
    while ((idx = partial.indexOf("\n")) !== -1) {
      const line = partial.slice(0, idx);
      partial = partial.slice(idx + 1);
      if (pendingResolve) {
        const res = pendingResolve;
        pendingResolve = null;
        res(line);
      } else {
        lineQueue.push(line);
      }
    }
  });

  function readLine(timeoutMs = 20000) {
    if (lineQueue.length > 0) return Promise.resolve(lineQueue.shift());
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        pendingResolve = null;
        reject(new Error(`TIMEOUT (${timeoutMs}ms) waiting for streaming MCP response while stdin open! stderr=${stderrBuf}`));
      }, timeoutMs);
      pendingResolve = (line) => {
        clearTimeout(timer);
        resolve(line);
      };
    });
  }

  async function rpc(req, timeoutMs = 25000) {
    const t0 = Date.now();
    // Write single newline-delimited JSON-RPC request WITHOUT closing stdin!
    proc.stdin.write(JSON.stringify(req) + "\n");
    const raw = await readLine(timeoutMs);
    const ms = Date.now() - t0;
    const msg = JSON.parse(raw);
    if (msg.id !== req.id) throw new Error(`ID mismatch: expected ${req.id}, got ${raw}`);
    if (msg.error) throw new Error(`RPC error for id=${req.id}: ${JSON.stringify(msg.error)}`);
    return { msg, ms };
  }

  const cleanupFiles = [];
  try {
    // 1. Request #1 replies IMMEDIATELY while stdin stays open (proves EOF deadlock is fixed)
    const r1 = await rpc({ jsonrpc: "2.0", id: 1, method: "initialize", params: {} });
    if (r1.msg.result?.protocolVersion !== "2025-03-26" || r1.msg.result?.serverInfo?.version !== "0.9.0") {
      throw new Error("Unexpected initialize result: " + JSON.stringify(r1.msg));
    }
    console.log(`[1] initialize (${r1.ms}ms): ok v0.9.0 (stdin still open)`);

    // 2. Request #2 on SAME open pipe -> verify all 21 tools registered
    const r2 = await rpc({ jsonrpc: "2.0", id: 2, method: "tools/list", params: {} });
    const names = r2.msg.result.tools.map((t) => t.name);
    const expected = [
      "pora_scene_lint",
      "pora_playtest",
      "pora_render_frame",
      "pora_visual_audit",
      "pora_emit_abi",
      "pora_reload",
      "pora_streaming_stats",
      "pora_perf_report",
      "pora_shader_check",
      "pora_query_spatial",
      "pora_capture_grid",
      "pora_scene_mutate",
      "pora_net_inspect",
      "pora_compare_renders",
      "pora_load_level",
      "pora_spawn_prefab",
      "pora_export_scene",
      "pora_zoom_audit",
      "pora_arpg_inspect",
      "pora_arpg_action",
      "pora_import_glb",
    ];
    for (const reqTool of expected) {
      if (!names.includes(reqTool)) {
        throw new Error(`Missing expected MCP tool: ${reqTool} (got: ${names.join(", ")})`);
      }
    }
    if (names.length !== 21) {
      throw new Error(`Expected exactly 21 MCP tools, got ${names.length}: ${names.join(", ")}`);
    }
    console.log(`[2] tools/list (${r2.ms}ms): all ${names.length} tools verified`);

    // 3..7: Original tools backwards compatibility on SAME open pipe
    const r3 = await rpc({ jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "pora_scene_lint", arguments: {} } });
    if (!r3.msg.result.structuredContent.ok) throw new Error("pora_scene_lint failed");
    console.log(`[3] pora_scene_lint (${r3.ms}ms): ok`);

    const r4 = await rpc({ jsonrpc: "2.0", id: 4, method: "tools/call", params: { name: "pora_playtest", arguments: { ticks: 60, enemies: 140 } } });
    if (!r4.msg.result.structuredContent.ok) throw new Error("pora_playtest failed");
    console.log(`[4] pora_playtest (${r4.ms}ms): kills=${r4.msg.result.structuredContent.kills}`);

    const wave8Keys = [
      "pass_nanite_sw_us",
      "pass_nanite_hw_us",
      "pass_tsr_us",
      "nanite_sw_clusters",
      "nanite_hw_clusters",
      "nanite_tris_drawn",
      "nb_svt_vram_kb",
      "mt_worker_threads",
    ];
    const r5 = await rpc({ jsonrpc: "2.0", id: 5, method: "tools/call", params: { name: "pora_streaming_stats", arguments: { ticks: 30 } } });
    const ss = r5.msg.result.structuredContent;
    if (!ss.ok || !ss.ppak_verified || !ss.respawn_verified || ss.nvme_page_bytes !== 4096 || ss.world_size_m !== 16384 || ss.world_logical_props < 100000 || !ss.jobs_deterministic || ss.nb_svt_vram_kb !== 513 || ss.nb_svt_blocks_w !== 256 || ss.nb_svt_blocks_h !== 128 || ss.nb_svt_materials !== 16 || ss.rt_blas_count !== 27 || ss.location !== "ashen_highlands" || typeof ss.weapon !== "string" || typeof ss.foot_ik_err_m !== "number" || typeof ss.world_ppak_hits !== "number" || typeof ss.arpg_level !== "number" || typeof ss.arpg_enemies !== "number" || ss.mt_worker_threads < minMtWorkers || !(ss.mt_dispatches >= 3) || !(ss.mt_jobs_executed > 0)) {
      throw new Error("pora_streaming_stats Wave 9 live MT telemetry failed: " + JSON.stringify(ss));
    }
    for (const wk of wave8Keys) {
      if (typeof ss[wk] !== "number") {
        throw new Error(`pora_streaming_stats missing Wave 8 field ${wk}: ` + JSON.stringify(ss));
      }
    }
    console.log(`[5] pora_streaming_stats (${r5.ms}ms): ok nvme=${ss.nvme_backend} nb_svt=${ss.nb_svt_vram_kb}KB mt=${ss.mt_worker_threads}T(dispatches=${ss.mt_dispatches},jobs=${ss.mt_jobs_executed}) world_props=${ss.world_logical_props}`);

    const r6 = await rpc({ jsonrpc: "2.0", id: 6, method: "tools/call", params: { name: "pora_reload", arguments: { ticks: 15, rebuild: true } } }, 60000);
    if (!r6.msg.result.structuredContent.ok || r6.msg.result.structuredContent.generation !== 1) {
      throw new Error("pora_reload gen1 failed: " + JSON.stringify(r6.msg.result.structuredContent));
    }
    const r7 = await rpc({ jsonrpc: "2.0", id: 7, method: "tools/call", params: { name: "pora_reload", arguments: { ticks: 20, rebuild: false } } }, 30000);
    if (!r7.msg.result.structuredContent.ok || r7.msg.result.structuredContent.generation !== 2 || !r7.msg.result.structuredContent.state_preserved) {
      throw new Error("pora_reload gen2 failed: " + JSON.stringify(r7.msg.result.structuredContent));
    }
    console.log(`[6-7] pora_reload gen1->gen2 (${r6.ms}ms/${r7.ms}ms): state_preserved=true ticks=${r7.msg.result.structuredContent.tick_after}`);

    // 8..13: Wave 4 Agent Superpowers + Wave 6 9-pass GPU & RT Telemetry Profiler verification
    const r8 = await rpc({ jsonrpc: "2.0", id: 8, method: "tools/call", params: { name: "pora_perf_report", arguments: { frames: 4, width: 1280, height: 720, mode: "beauty" } } }, 120000);
    const perf = r8.msg.result.structuredContent;
    const passKeys = [
      "pass_cull_us",
      "pass_vsm_us",
      "pass_hiz_us",
      "pass_restir_us",
      "pass_gi_ao_us",
      "pass_rt_us",
      "pass_pbr_us",
      "pass_particles_us",
      "pass_post_us",
      "pass_nanite_sw_us",
      "pass_nanite_hw_us",
      "pass_tsr_us",
    ];
    const rtKeys = ["rt_mode", "rt_blas_count", "rt_tlas_instances"];
    if (!perf.ok || typeof perf.cpu_p50_ms !== "number" || typeof perf.gpu_p99_ms !== "number" || typeof perf.vsm_cache_hit_pct !== "number" || typeof perf.svt_compression_ratio !== "number" || typeof perf.passes_us !== "object") {
      throw new Error("pora_perf_report missing fields: " + JSON.stringify(perf));
    }
    const passShortKeys = ["cull", "vsm", "hiz", "restir", "gi_ao", "rt", "pbr", "particles", "post", "nanite_sw", "nanite_hw", "tsr"];
    for (let pi = 0; pi < passKeys.length; pi++) {
      const pk = passKeys[pi];
      const sk = passShortKeys[pi];
      if (typeof perf[pk] !== "number" || typeof perf.passes_us[sk] !== "number") {
        throw new Error(`pora_perf_report missing per-pass GPU field ${pk}/${sk}: ` + JSON.stringify(perf));
      }
    }
    for (const rk of rtKeys) {
      if (typeof perf[rk] !== "number") {
        throw new Error(`pora_perf_report missing Wave 6 RT field ${rk}: ` + JSON.stringify(perf));
      }
    }
    for (const wk of wave8Keys) {
      if (typeof perf[wk] !== "number") {
        throw new Error(`pora_perf_report missing Wave 8 field ${wk}: ` + JSON.stringify(perf));
      }
    }
    if (perf.nb_svt_vram_kb !== 513 || perf.rt_blas_count !== 27 || perf.mt_worker_threads < minMtWorkers || !(perf.mt_dispatches >= 3) || !(perf.mt_jobs_executed > 0)) {
      throw new Error("pora_perf_report live MT/NB-SVT/RT telemetry failed: " + JSON.stringify(perf));
    }
    console.log(`[8] pora_perf_report + 12-pass Wave 8 GPU/RT profiler (${r8.ms}ms): gpu_p50=${perf.gpu_p50_ms}ms rt_mode=${perf.rt_mode} nb_svt=${perf.nb_svt_vram_kb}KB mt=${perf.mt_worker_threads}T(jobs=${perf.mt_jobs_executed})`);

    const r9 = await rpc({ jsonrpc: "2.0", id: 9, method: "tools/call", params: { name: "pora_shader_check", arguments: { targets: ["spirv", "metal", "wgsl", "hlsl"] } } }, 30000);
    const sc = r9.msg.result.structuredContent;
    if (!sc.ok || sc.checked_count < 4 || sc.error_count !== 0) {
      throw new Error("pora_shader_check failed: " + JSON.stringify(sc));
    }
    console.log(`[9] pora_shader_check (${r9.ms}ms): checked=${sc.checked_count} passed=${sc.passed_count} errors=${sc.error_count}`);

    // Negative test: invalid shader syntax reports structured JSON error without crashing MCP server
    const badShader = "out/.tmp_bad_shader.slang";
    cleanupFiles.push(badShader);
    fs.mkdirSync(path.dirname(badShader), { recursive: true });
    fs.writeFileSync(badShader, '[shader("fragment")] float4 broken_fs() : SV_Target { return nonexistent_sym; }\n');
    const r10 = await rpc({ jsonrpc: "2.0", id: 10, method: "tools/call", params: { name: "pora_shader_check", arguments: { shader: badShader, targets: ["spirv"] } } }, 20000);
    const scBad = r10.msg.result.structuredContent;
    if (scBad.ok !== false || scBad.error_count < 1) {
      throw new Error("pora_shader_check should have reported error on invalid shader: " + JSON.stringify(scBad));
    }
    console.log(`[10] pora_shader_check negative (${r10.ms}ms): caught error_count=${scBad.error_count} cleanly`);

    // Include resolution via `-I shaders`
    const incShader = "out/.tmp_inc_test.slang";
    cleanupFiles.push(incShader);
    fs.writeFileSync(incShader, '#include "pora_abi_gen.hlsl"\n[shader("fragment")] float4 inc_fs() : SV_Target { return float4(1.0, 0.0, 0.0, 1.0); }\n');
    const r10b = await rpc({ jsonrpc: "2.0", id: 101, method: "tools/call", params: { name: "pora_shader_check", arguments: { shader: incShader, targets: ["spirv", "hlsl"] } } }, 20000);
    const scInc = r10b.msg.result.structuredContent;
    if (!scInc.ok || scInc.checked_count !== 2 || scInc.error_count !== 0) {
      throw new Error("pora_shader_check -I shaders include test failed: " + JSON.stringify(scInc));
    }
    console.log(`[10b] pora_shader_check -I shaders include (${r10b.ms}ms): passed=${scInc.passed_count}/2`);

    const r11 = await rpc({ jsonrpc: "2.0", id: 11, method: "tools/call", params: { name: "pora_query_spatial", arguments: { query: "radius", x: 0, y: 1, z: 0, radius: 18, filter: "all", ticks: 30 } } });
    const qs = r11.msg.result.structuredContent;
    if (!qs.ok || qs.returned < 5) throw new Error("pora_query_spatial radius failed");
    const r12 = await rpc({ jsonrpc: "2.0", id: 12, method: "tools/call", params: { name: "pora_query_spatial", arguments: { query: "frustum", filter: "destructibles", ticks: 30 } } });
    const qsf = r12.msg.result.structuredContent;
    if (!qsf.ok || qsf.query !== "frustum" || qsf.returned < 1) throw new Error("pora_query_spatial frustum failed");
    console.log(`[11-12] pora_query_spatial (${r11.ms}ms/${r12.ms}ms): radius=${qs.total_matches} frustum_destructibles=${qsf.returned}`);

    const gridOut = "out/test_mcp_contact_grid_1080p.png";
    cleanupFiles.push(gridOut);
    const r13 = await rpc({ jsonrpc: "2.0", id: 13, method: "tools/call", params: { name: "pora_capture_grid", arguments: { out_path: gridOut, width: 1920, height: 1080, modes: ["beauty", "vsm", "gi", "clusters"], ticks: 45 } } }, 120000);
    const grid = r13.msg.result.structuredContent;
    if (!grid.ok || grid.width !== 1920 || grid.height !== 1080 || !fs.existsSync(gridOut)) {
      throw new Error("pora_capture_grid failed: " + JSON.stringify(grid));
    }
    const hdr = fs.readFileSync(gridOut).subarray(0, 24);
    const pngW = hdr.readUInt32BE(16);
    const pngH = hdr.readUInt32BE(20);
    if (hdr[0] !== 137 || hdr[1] !== 80 || pngW !== 1920 || pngH !== 1080) {
      throw new Error(`Invalid stitched PNG header: ${pngW}x${pngH}`);
    }
    console.log(`[13] pora_capture_grid 1080p (${r13.ms}ms): verified ${pngW}x${pngH} Pure-Blood PNG (${grid.png_bytes} bytes)`);

    // 14..17: Wave 5 Tool #12 — `pora_scene_mutate` (weather, cover fracture, preview PNG, persistent multi-step undo)
    const mutPreviewA = "out/test_mcp_mut_eclipse.png";
    const mutPreviewB = "out/test_mcp_mut_rain.png";
    cleanupFiles.push(mutPreviewA, mutPreviewB);

    const r14 = await rpc({
      jsonrpc: "2.0", id: 14, method: "tools/call",
      params: {
        name: "pora_scene_mutate",
        arguments: {
          weather: "BloodEclipse",
          exposure_ev: 1.18,
          godray_strength: 0.65,
          sharpen_strength: 0.42,
          blast_cover_mask: 1,
          render_preview: true,
          out_path: mutPreviewA,
          width: 640,
          height: 360,
          ticks: 30,
        },
      },
    }, 120000);
    const m1 = r14.msg.result.structuredContent;
    if (!m1.ok || m1.undo_depth !== 1 || m1.config.weather !== "blood_eclipse" || m1.config.blast_cover_mask !== 1 || !m1.preview?.ok || m1.preview.fractured_chunks < 8 || !fs.existsSync(mutPreviewA)) {
      throw new Error("pora_scene_mutate BloodEclipse failed: " + JSON.stringify(m1));
    }
    console.log(`[14] pora_scene_mutate BloodEclipse + preview (${r14.ms}ms): depth=${m1.undo_depth} fractured_chunks=${m1.preview.fractured_chunks}`);

    const r15 = await rpc({
      jsonrpc: "2.0", id: 15, method: "tools/call",
      params: {
        name: "pora_scene_mutate",
        arguments: {
          weather: "OvercastRain",
          ssr_strength: 0.92,
          wetness: 0.95,
          cam_yaw_offset_deg: 25,
          render_preview: true,
          out_path: mutPreviewB,
          width: 640,
          height: 360,
          ticks: 30,
        },
      },
    }, 120000);
    const m2 = r15.msg.result.structuredContent;
    if (!m2.ok || m2.undo_depth !== 2 || m2.config.weather !== "overcast_rain" || !m2.preview?.ok || !fs.existsSync(mutPreviewB)) {
      throw new Error("pora_scene_mutate OvercastRain failed: " + JSON.stringify(m2));
    }

    const r16 = await rpc({ jsonrpc: "2.0", id: 16, method: "tools/call", params: { name: "pora_scene_mutate", arguments: { action: "undo" } } });
    const mUndo1 = r16.msg.result.structuredContent;
    if (!mUndo1.ok || !mUndo1.undone || mUndo1.undo_depth !== 1 || mUndo1.config.weather !== "blood_eclipse") {
      throw new Error("pora_scene_mutate undo #1 failed: " + JSON.stringify(mUndo1));
    }
    const r17 = await rpc({ jsonrpc: "2.0", id: 17, method: "tools/call", params: { name: "pora_scene_mutate", arguments: { action: "undo" } } });
    const mUndo2 = r17.msg.result.structuredContent;
    if (!mUndo2.ok || !mUndo2.undone || mUndo2.undo_depth !== 0 || mUndo2.config.weather !== "storm_dusk") {
      throw new Error("pora_scene_mutate undo #2 failed: " + JSON.stringify(mUndo2));
    }
    console.log(`[15-17] pora_scene_mutate OvercastRain + 2x persistent undo (${r15.ms}ms/${r16.ms}ms/${r17.ms}ms): restored storm_dusk depth=0`);

    // 18: Wave 5 Tool #13 — `pora_net_inspect`
    const r18 = await rpc({
      jsonrpc: "2.0", id: 18, method: "tools/call",
      params: {
        name: "pora_net_inspect",
        arguments: { room_code: "EDAY-5555", ticks: 120, rtt_ms: 120, jitter_ms: 25, loss_pct: 15, transport: "webrtc" },
      },
    });
    const net = r18.msg.result.structuredContent;
    if (!net.ok || net.room_code !== "EDAY-5555" || net.peer_count !== 2 || net.desync_count !== 0 || net.desync_status !== "match" || net.peer0_checksum_hex !== net.peer1_checksum_hex || net.rollback_count < 1) {
      throw new Error("pora_net_inspect failed: " + JSON.stringify(net));
    }
    console.log(`[18] pora_net_inspect (${r18.ms}ms): room=${net.room_code} rollbacks=${net.rollback_count} max_depth=${net.max_rollback_depth} checksum=${net.checksum_hex} status=${net.desync_status}`);

    // 19..21: Wave 5 Tool #14 — `pora_compare_renders` (identical PASS, distinct FAIL, Pure-Blood fallback PASS)
    const r19 = await rpc({
      jsonrpc: "2.0", id: 19, method: "tools/call",
      params: { name: "pora_compare_renders", arguments: { ref_path: mutPreviewA, after_path: mutPreviewA, profile: "render-tolerant" } },
    }, 30000);
    const cmpSame = r19.msg.result.structuredContent;
    if (!cmpSame.ok || cmpSame.engine !== expectedCompareEngine || cmpSame.pass !== true || cmpSame.whole_mae > 0.01 || cmpSame.fg_iou < 0.999) {
      throw new Error(`pora_compare_renders identical (${expectedCompareEngine}) should PASS: ` + JSON.stringify(cmpSame));
    }
    const r20 = await rpc({
      jsonrpc: "2.0", id: 20, method: "tools/call",
      params: { name: "pora_compare_renders", arguments: { ref_path: mutPreviewA, after_path: mutPreviewB, profile: "render-tolerant" } },
    }, 30000);
    const cmpDiff = r20.msg.result.structuredContent;
    if (!cmpDiff.ok || cmpDiff.engine !== expectedCompareEngine || cmpDiff.pass !== false || cmpDiff.whole_mae <= 1.5) {
      throw new Error(`pora_compare_renders BloodEclipse vs OvercastRain (${expectedCompareEngine}) should FAIL: ` + JSON.stringify(cmpDiff));
    }
    const r21 = await rpc({
      jsonrpc: "2.0", id: 21, method: "tools/call",
      params: { name: "pora_compare_renders", arguments: { ref_path: mutPreviewA, after_path: mutPreviewA, force_pure_blood: true } },
    }, 30000);
    const cmpPb = r21.msg.result.structuredContent;
    if (!cmpPb.ok || cmpPb.engine !== "pure_blood" || cmpPb.pass !== true || cmpPb.whole_mae !== 0) {
      throw new Error("pora_compare_renders Pure-Blood fallback failed: " + JSON.stringify(cmpPb));
    }
    console.log(`[19-21] pora_compare_renders (${r19.ms}ms/${r20.ms}ms/${r21.ms}ms): engine=${cmpSame.engine} (expected=${expectedCompareEngine}) same_mae=${cmpSame.whole_mae} diff_mae=${cmpDiff.whole_mae.toFixed(2)} pure_blood_fallback=ok`);

    // 22..23: `pora_render_frame` verify 9 per-pass `pass_*_us` + Wave 6 RT fields & DiagnosticMode.RtReflections(10) (`rt`)
    const renderOut = "out/test_mcp_render_pass_check.png";
    const renderRtOut = "out/test_mcp_render_rt_mode10.png";
    cleanupFiles.push(renderOut, renderRtOut);
    const r22 = await rpc({
      jsonrpc: "2.0", id: 22, method: "tools/call",
      params: { name: "pora_render_frame", arguments: { out_path: renderOut, width: 640, height: 360, mode: "beauty", ticks: 30 } },
    }, 120000);
    const rf = r22.msg.result.structuredContent;
    if (!rf.ok || !fs.existsSync(renderOut)) {
      throw new Error("pora_render_frame failed: " + JSON.stringify(rf));
    }
    for (const pk of passKeys) {
      if (typeof rf[pk] !== "number") {
        throw new Error(`pora_render_frame missing ${pk}: ` + JSON.stringify(rf));
      }
    }
    for (const rk of rtKeys) {
      if (typeof rf[rk] !== "number") {
        throw new Error(`pora_render_frame missing Wave 6 RT field ${rk}: ` + JSON.stringify(rf));
      }
    }
    for (const wk of wave8Keys) {
      if (typeof rf[wk] !== "number") {
        throw new Error(`pora_render_frame missing Wave 8 field ${wk}: ` + JSON.stringify(rf));
      }
    }
    if (rf.nb_svt_vram_kb !== 513 || rf.rt_blas_count !== 27 || rf.mt_worker_threads < minMtWorkers || !(rf.mt_dispatches >= 3) || !(rf.mt_jobs_executed > 0)) {
      throw new Error("pora_render_frame live MT/NB-SVT/RT telemetry failed: " + JSON.stringify(rf));
    }
    const r23 = await rpc({
      jsonrpc: "2.0", id: 23, method: "tools/call",
      params: { name: "pora_render_frame", arguments: { out_path: renderRtOut, width: 640, height: 360, mode: "rt", ticks: 30 } },
    }, 120000);
    const rfRt = r23.msg.result.structuredContent;
    if (!rfRt.ok || rfRt.mode !== "rt" || rfRt.mode_id !== 10 || !fs.existsSync(renderRtOut)) {
      throw new Error("pora_render_frame DiagnosticMode.RtReflections(10) failed: " + JSON.stringify(rfRt));
    }
    // Wave 8 Diagnostic Modes 11 (tris), 12 (nanite_rast), 13 (motion)
    const w8Modes = [
      { mode: "tris", id: 11, out: "out/test_mcp_mode11_tris.png" },
      { mode: "nanite_rast", id: 12, out: "out/test_mcp_mode12_nanite_rast.png" },
      { mode: "motion", id: 13, out: "out/test_mcp_mode13_motion.png" },
    ];
    for (const wm of w8Modes) {
      cleanupFiles.push(wm.out);
      const rm = await rpc({
        jsonrpc: "2.0", id: 230 + wm.id, method: "tools/call",
        params: { name: "pora_render_frame", arguments: { out_path: wm.out, width: 640, height: 360, mode: wm.mode, ticks: 20 } },
      }, 120000);
      const rfm = rm.msg.result.structuredContent;
      if (!rfm.ok || rfm.mode !== wm.mode || rfm.mode_id !== wm.id || !fs.existsSync(wm.out)) {
        throw new Error(`pora_render_frame Wave 8 mode ${wm.id} (${wm.mode}) failed: ` + JSON.stringify(rfm));
      }
    }
    console.log(`[22-23] pora_render_frame + 12-pass Wave 8 telemetry & modes 10..13 (rt/tris/nanite_rast/motion) (${r22.ms}ms/${r23.ms}ms): gpu_us=${rf.gpu_time_us} nb_svt=${rf.nb_svt_vram_kb}KB`);

    // 24..31: Wave 7 Tools #15-#17 (`pora_load_level`, `pora_spawn_prefab`, `pora_export_scene` round-trip)
    // plus `preset: "competitive"` on `pora_scene_mutate` & `pora_perf_report` on the SAME live open pipe!
    const mirePreviewOut = "out/test_mcp_sunken_mire.png";
    const exportedLevelPath = "out/test_mcp_exported_level.json";
    cleanupFiles.push(mirePreviewOut, exportedLevelPath);

    const r24 = await rpc({
      jsonrpc: "2.0", id: 24, method: "tools/call",
      params: {
        name: "pora_load_level",
        arguments: {
          biome: "sunken_mire",
          render_preview: true,
          out_path: mirePreviewOut,
          width: 640,
          height: 360,
          ticks: 20,
        },
      },
    }, 120000);
    const ll1 = r24.msg.result.structuredContent;
    if (!ll1.ok || ll1.biome !== "sunken_mire" || ll1.pso_compiles !== 0 || !ll1.summary?.lint_passed || !(ll1.summary.reachable_landmarks >= 1) || !ll1.preview?.ok || !fs.existsSync(mirePreviewOut)) {
      throw new Error("pora_load_level sunken_mire failed: " + JSON.stringify(ll1));
    }
    console.log(`[24] pora_load_level sunken_mire + preview (${r24.ms}ms): pso_compiles=${ll1.pso_compiles} props=${ll1.summary.prop_count} landmarks=${ll1.summary.reachable_landmarks}/${ll1.summary.total_landmarks}`);

    const r25 = await rpc({
      jsonrpc: "2.0", id: 25, method: "tools/call",
      params: {
        name: "pora_spawn_prefab",
        arguments: {
          kind: "crypt_lantern",
          x: 5.4,
          z: -2.2,
          yaw_deg: 45,
          scale: [0.9, 2.3, 0.9],
          material: "aether_shard",
        },
      },
    });
    const sp1 = r25.msg.result.structuredContent;
    if (!sp1.ok || sp1.status !== "ok" || sp1.kind !== "crypt_lantern" || sp1.placement_count !== 1 || !sp1.snapped_to_ground) {
      throw new Error("pora_spawn_prefab crypt_lantern failed: " + JSON.stringify(sp1));
    }

    const r26 = await rpc({
      jsonrpc: "2.0", id: 26, method: "tools/call",
      params: {
        name: "pora_spawn_prefab",
        arguments: { kind: "magma_brute", x: -4.5, z: -4.5, yaw_deg: 180 },
      },
    });
    const sp2 = r26.msg.result.structuredContent;
    if (!sp2.ok || sp2.kind !== "magma_brute" || !sp2.is_enemy || sp2.placement_count !== 2) {
      throw new Error("pora_spawn_prefab magma_brute failed: " + JSON.stringify(sp2));
    }

    // Negative bounds & overlap validation checks: cleanly rejected without crashing MCP server
    const r27 = await rpc({
      jsonrpc: "2.0", id: 27, method: "tools/call",
      params: {
        name: "pora_spawn_prefab",
        arguments: { kind: "fluted_column", x: 300.0, z: -300.0 },
      },
    });
    const spBad = r27.msg.result.structuredContent;
    if (spBad.ok !== false || spBad.status !== "out_of_bounds" || spBad.placement_count !== 2) {
      throw new Error("pora_spawn_prefab should reject out-of-bounds coordinates: " + JSON.stringify(spBad));
    }
    const r27b = await rpc({
      jsonrpc: "2.0", id: 271, method: "tools/call",
      params: {
        name: "pora_spawn_prefab",
        arguments: { kind: "fluted_column", x: 5.4, z: -2.2 },
      },
    });
    const spOv = r27b.msg.result.structuredContent;
    if (spOv.ok !== false || spOv.status !== "overlap_rejected" || spOv.overlap_depth_m <= 0 || spOv.placement_count !== 2) {
      throw new Error("pora_spawn_prefab should reject overlap at placed crypt_lantern (5.4,-2.2): " + JSON.stringify(spOv));
    }
    console.log(`[25-27] pora_spawn_prefab (${r25.ms}ms/${r26.ms}ms/${r27.ms}ms/${r27b.ms}ms): spawned 2 prefabs + rejected out_of_bounds & overlap_rejected (${spOv.overlap_depth_m.toFixed(2)}m) cleanly`);

    // Switch live quality preset to CompetitiveEsports via `pora_scene_mutate`
    const r28 = await rpc({
      jsonrpc: "2.0", id: 28, method: "tools/call",
      params: { name: "pora_scene_mutate", arguments: { preset: "competitive", blast_cover_mask: 5 } },
    });
    const mutComp = r28.msg.result.structuredContent;
    if (!mutComp.ok || mutComp.preset !== "competitive_esports" || mutComp.quality_id !== 1 || mutComp.config.blast_cover_mask !== 5) {
      throw new Error("pora_scene_mutate preset=competitive failed: " + JSON.stringify(mutComp));
    }

    // `pora_export_scene` -> switch biome away -> `pora_load_level(level_json)` -> re-export exact round-trip!
    const r29 = await rpc({
      jsonrpc: "2.0", id: 29, method: "tools/call",
      params: { name: "pora_export_scene", arguments: { out_path: exportedLevelPath } },
    });
    const exp1 = r29.msg.result.structuredContent;
    if (!exp1.ok || exp1.version !== 1 || exp1.biome !== "sunken_mire" || exp1.preset !== "competitive_esports" || exp1.cover_mask !== 5 || exp1.level_spec?.placements?.length !== 2 || !fs.existsSync(exportedLevelPath)) {
      throw new Error("pora_export_scene failed: " + JSON.stringify(exp1));
    }

    const r30a = await rpc({
      jsonrpc: "2.0", id: 301, method: "tools/call",
      params: { name: "pora_load_level", arguments: { biome: "ashen_highlands", preset: "ultra" } },
    });
    if (!r30a.msg.result.structuredContent.ok || r30a.msg.result.structuredContent.biome !== "ashen_highlands" || r30a.msg.result.structuredContent.pso_compiles !== 0) {
      throw new Error("pora_load_level switch to ashen_highlands failed");
    }

    const r30b = await rpc({
      jsonrpc: "2.0", id: 302, method: "tools/call",
      params: { name: "pora_load_level", arguments: { level_json: exp1.level_spec } },
    });
    const reloaded = r30b.msg.result.structuredContent;
    if (!reloaded.ok || reloaded.biome !== "sunken_mire" || reloaded.preset !== "competitive_esports" || reloaded.placement_count !== 2 || reloaded.cover_mask !== 5 || reloaded.pso_compiles !== 0) {
      throw new Error("pora_load_level level_json round-trip failed: " + JSON.stringify(reloaded));
    }

    const r30c = await rpc({
      jsonrpc: "2.0", id: 303, method: "tools/call",
      params: { name: "pora_export_scene", arguments: {} },
    });
    const exp2 = r30c.msg.result.structuredContent;
    if (JSON.stringify(exp1.level_spec) !== JSON.stringify(exp2.level_spec)) {
      throw new Error(`pora_export_scene -> pora_load_level round-trip drift!\nexp1=${JSON.stringify(exp1.level_spec)}\nexp2=${JSON.stringify(exp2.level_spec)}`);
    }
    console.log(`[28-30] pora_scene_mutate(competitive) + pora_export_scene -> pora_load_level deterministic round-trip (${r29.ms}ms/${r30b.ms}ms): exact match, pso_compiles=0`);

    // `pora_perf_report` with `preset: "competitive"`
    const r31 = await rpc({
      jsonrpc: "2.0", id: 31, method: "tools/call",
      params: { name: "pora_perf_report", arguments: { frames: 3, width: 1280, height: 720, mode: "beauty", preset: "competitive" } },
    }, 120000);
    const perfComp = r31.msg.result.structuredContent;
    if (!perfComp.ok || perfComp.preset !== "competitive_esports" || perfComp.quality_id !== 1 || perfComp.target_gpu_budget_us !== 2000) {
      throw new Error("pora_perf_report preset=competitive failed: " + JSON.stringify(perfComp));
    }
    console.log(`[31] pora_perf_report preset=competitive (${r31.ms}ms): gpu_p50=${perfComp.gpu_p50_ms}ms budget=${perfComp.target_gpu_budget_us}us`);

    // 32: Wave 8 18th Streaming MCP Tool — `pora_zoom_audit` (`1m -> 500m`)
    const zoomDir = "out/test_mcp_zoom_audit";
    cleanupFiles.push(zoomDir);
    const r32 = await rpc({
      jsonrpc: "2.0", id: 32, method: "tools/call",
      params: {
        name: "pora_zoom_audit",
        arguments: { out_dir: zoomDir, frames: 16, width: 640, height: 360, mode: "beauty", biome: "ashen_highlands", preset: "ultra" },
      },
    }, 180000);
    const za = r32.msg.result.structuredContent;
    if (!za.ok || !za.gpu_nanite_active || za.telemetry_source !== "gpu_visbuf" || za.dist_min_m !== 1 || za.dist_max_m !== 500 || !(za.peak_tris > za.far_tris) || !za.monotonic_tri_drop || za.discrete_lod_jumps !== 0 || !za.hybrid_sw_hw_active || za.pso_compiles !== 0 || za.nb_svt_vram_kb !== 513 || za.rt_blas_count !== 27 || za.location !== "ashen_highlands" || za.mt_worker_threads < minMtWorkers || !(za.mt_dispatches >= 3) || !Array.isArray(za.sweep) || za.sweep.length !== 16) {
      throw new Error("pora_zoom_audit failed: " + JSON.stringify(za));
    }
    if (hasUidiff && (!za.uidiff_available || za.stutter_frames !== 0 || za.teleport_count !== 0)) {
      throw new Error("pora_zoom_audit uidiff motion gate failed: " + JSON.stringify(za));
    }
    console.log(`[32] pora_zoom_audit 1m->500m (${r32.ms}ms): src=${za.telemetry_source} near=${za.near_tris} peak=${za.peak_tris}@${za.peak_dist_m.toFixed(1)}m far=${za.far_tris} sw_peak=${za.sw_clusters_peak} hw_peak=${za.hw_clusters_peak} pso=${za.pso_compiles} nb_svt=${za.nb_svt_vram_kb}KB motion=${za.motion_status}(stutter=${za.stutter_frames},teleports=${za.teleport_count})`);

    // 33..37: Wave 9 MCP Tools #19–#20 — `pora_arpg_inspect` & `pora_arpg_action`
    const r33 = await rpc({
      jsonrpc: "2.0", id: 33, method: "tools/call",
      params: { name: "pora_arpg_inspect", arguments: { ticks: 5, player_id: 0 } },
    });
    const ai0 = r33.msg.result.structuredContent;
    const hasBossObj = ai0.boss && typeof ai0.boss.active === "boolean" && typeof ai0.boss.hp === "number" && typeof ai0.boss.max_hp === "number" && typeof ai0.boss.phase === "number" && typeof ai0.boss.flags === "number" && typeof ai0.boss.x === "number" && typeof ai0.boss.y === "number" && typeof ai0.boss.z === "number";
    if (!ai0.ok || ai0.location !== "ashen_highlands" || ai0.tick !== 5 || ai0.hero?.weapon !== "greatsword" || !ai0.checksum?.startsWith("0x") || ai0.hero?.foot_ik_err_m > 0.001 || !hasBossObj) {
      throw new Error("pora_arpg_inspect initial failed: " + JSON.stringify(ai0));
    }

    const r34 = await rpc({
      jsonrpc: "2.0", id: 34, method: "tools/call",
      params: { name: "pora_arpg_action", arguments: { action: "swap_weapon", arg: "staff", aim_yaw_deg: 45, aim_dist_m: 8.5, ticks: 2 } },
    });
    const aaSw = r34.msg.result.structuredContent;
    if (!aaSw.ok || aaSw.state?.hero?.weapon !== "staff" || aaSw.state?.hero?.weapon_kind !== 2 || aaSw.state?.tick !== 7) {
      throw new Error("pora_arpg_action swap_weapon failed: " + JSON.stringify(aaSw));
    }

    const r35 = await rpc({
      jsonrpc: "2.0", id: 35, method: "tools/call",
      params: { name: "pora_arpg_action", arguments: { action: "switch_location", arg: "sunken_mire", ticks: 1 } },
    });
    const aaLoc = r35.msg.result.structuredContent;
    if (!aaLoc.ok || aaLoc.state?.location !== "sunken_mire" || aaLoc.state?.biome_id !== 1 || aaLoc.state?.hero?.foot_ik_err_m > 0.001) {
      throw new Error("pora_arpg_action switch_location failed: " + JSON.stringify(aaLoc));
    }

    const r36 = await rpc({
      jsonrpc: "2.0", id: 36, method: "tools/call",
      params: { name: "pora_arpg_action", arguments: { action: "spawn_loot", arg: "legendary", ticks: 1 } },
    });
    const aaLoot = r36.msg.result.structuredContent;
    const spawnedDrop = aaLoot.state?.ground_loot?.find((l) => l.id === aaLoot.spawned_item_id);
    if (!aaLoot.ok || aaLoot.state?.ground_loot_count !== 3 || !spawnedDrop || spawnedDrop.rarity !== "legendary" || !(aaLoot.spawned_item_id > 0)) {
      throw new Error("pora_arpg_action spawn_loot failed: " + JSON.stringify(aaLoot));
    }

    const r37a = await rpc({
      jsonrpc: "2.0", id: 371, method: "tools/call",
      params: { name: "pora_arpg_action", arguments: { action: "cast_skill", arg: "frost_nova", ticks: 1 } },
    });
    const r37b = await rpc({
      jsonrpc: "2.0", id: 372, method: "tools/call",
      params: { name: "pora_arpg_action", arguments: { action: "alloc_stat", arg: "int", ticks: 1 } },
    });
    const r37c = await rpc({
      jsonrpc: "2.0", id: 373, method: "tools/call",
      params: { name: "pora_arpg_action", arguments: { action: "unlock_node", arg: 0, ticks: 1 } },
    });
    const r37d = await rpc({
      jsonrpc: "2.0", id: 374, method: "tools/call",
      params: { name: "pora_arpg_action", arguments: { action: "equip", arg: 0, ticks: 1 } },
    });
    const r37Bad = await rpc({
      jsonrpc: "2.0", id: 375, method: "tools/call",
      params: { name: "pora_arpg_action", arguments: { action: "bogus_op" } },
    });
    if (!r37a.msg.result.structuredContent.ok || !r37b.msg.result.structuredContent.ok || !r37c.msg.result.structuredContent.ok || !r37d.msg.result.structuredContent.ok || r37Bad.msg.result.structuredContent.ok !== false) {
      throw new Error("pora_arpg_action commands or negative validation failed!");
    }
    const r38 = await rpc({
      jsonrpc: "2.0", id: 38, method: "tools/call",
      params: { name: "pora_arpg_inspect", arguments: { ticks: 0, player_id: 0 } },
    });
    const aiEnd = r38.msg.result.structuredContent;
    if (!aiEnd.ok || aiEnd.location !== "sunken_mire" || aiEnd.hero?.weapon !== "staff" || aiEnd.ground_loot_count !== 3 || aiEnd.checksum === ai0.checksum) {
      throw new Error("pora_arpg_inspect persistence check failed: " + JSON.stringify(aiEnd));
    }
    console.log(`[33-38] pora_arpg_inspect & pora_arpg_action (swap/switch/loot/cast/stat/node/equip/neg): ok loc=${aiEnd.location} weapon=${aiEnd.hero.weapon} loot=${aiEnd.ground_loot_count} boss=${JSON.stringify(aiEnd.boss)} cs=${aiEnd.checksum}`);

    // 39: Wave 10 MCP Tool #21 — `pora_import_glb` structured validation probe
    const r39 = await rpc({
      jsonrpc: "2.0", id: 39, method: "tools/call",
      params: { name: "pora_import_glb", arguments: { in_path: "nonexistent.glb", out_path: "out/test.ppak", tile_res: 256 } },
    });
    const ig = r39.msg.result.structuredContent;
    if (ig.ok !== false || !String(ig.error || "").includes("not found")) {
      throw new Error("pora_import_glb validation check failed: " + JSON.stringify(ig));
    }
    console.log(`[39] pora_import_glb (#21): ok validation=${ig.error}`);

    // Close stdin cleanly and confirm graceful exit code 0
    proc.stdin.end();
    const exitCode = await new Promise((resolve) => proc.on("close", resolve));
    if (exitCode !== 0) {
      throw new Error(`pora mcp exited with code ${exitCode}; stderr=${stderrBuf}`);
    }
    console.log("ALL 39 PERSISTENT-PIPE STREAMING MCP CHECKS (ALL 21 TOOLS + WAVE 10 ARPG/GLB) PASSED (exit=0)!");
  } catch (err) {
    proc.kill("SIGKILL");
    throw err;
  } finally {
    for (const f of cleanupFiles) {
      try { fs.rmSync(f, { force: true, recursive: true }); } catch {}
    }
  }
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
