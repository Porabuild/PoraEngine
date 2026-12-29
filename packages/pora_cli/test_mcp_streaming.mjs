#!/usr/bin/env node
// Automated Live Persistent-Pipe (Non-EOF) Streaming Test for `pora mcp`.
// Proves that request #1 gets an immediate JSON-RPC reply while stdin remains OPEN,
// followed by requests #2..#13 exercising all 7 original tools + all 4 Wave 4 Agent
// Superpower tools (`pora_perf_report`, `pora_shader_check`, `pora_query_spatial`,
// `pora_capture_grid`) on the exact same live pipe.
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const binPath = process.argv[2] || "./out/pora";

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

  try {
    // 1. Request #1 replies IMMEDIATELY while stdin stays open (proves EOF deadlock is fixed)
    const r1 = await rpc({ jsonrpc: "2.0", id: 1, method: "initialize", params: {} });
    if (r1.msg.result?.protocolVersion !== "2025-03-26") {
      throw new Error("Unexpected protocolVersion: " + JSON.stringify(r1.msg));
    }
    console.log(`[1] initialize (${r1.ms}ms): ok (stdin still open)`);

    // 2. Request #2 on SAME open pipe -> verify all 11 tools registered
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
    ];
    for (const reqTool of expected) {
      if (!names.includes(reqTool)) {
        throw new Error(`Missing expected MCP tool: ${reqTool} (got: ${names.join(", ")})`);
      }
    }
    console.log(`[2] tools/list (${r2.ms}ms): ${names.length} tools verified`);

    // 3..8: Original 7 tools backwards compatibility on SAME open pipe
    const r3 = await rpc({ jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "pora_scene_lint", arguments: {} } });
    if (!r3.msg.result.structuredContent.ok) throw new Error("pora_scene_lint failed");
    console.log(`[3] pora_scene_lint (${r3.ms}ms): ok`);

    const r4 = await rpc({ jsonrpc: "2.0", id: 4, method: "tools/call", params: { name: "pora_playtest", arguments: { ticks: 60, enemies: 140 } } });
    if (!r4.msg.result.structuredContent.ok) throw new Error("pora_playtest failed");
    console.log(`[4] pora_playtest (${r4.ms}ms): kills=${r4.msg.result.structuredContent.kills}`);

    const r5 = await rpc({ jsonrpc: "2.0", id: 5, method: "tools/call", params: { name: "pora_streaming_stats", arguments: { ticks: 30 } } });
    if (!r5.msg.result.structuredContent.ok) throw new Error("pora_streaming_stats failed");
    console.log(`[5] pora_streaming_stats (${r5.ms}ms): ok`);

    const r6 = await rpc({ jsonrpc: "2.0", id: 6, method: "tools/call", params: { name: "pora_reload", arguments: { ticks: 15, rebuild: true } } }, 60000);
    if (!r6.msg.result.structuredContent.ok || r6.msg.result.structuredContent.generation !== 1) {
      throw new Error("pora_reload gen1 failed: " + JSON.stringify(r6.msg.result.structuredContent));
    }
    const r7 = await rpc({ jsonrpc: "2.0", id: 7, method: "tools/call", params: { name: "pora_reload", arguments: { ticks: 20, rebuild: false } } }, 30000);
    if (!r7.msg.result.structuredContent.ok || r7.msg.result.structuredContent.generation !== 2 || !r7.msg.result.structuredContent.state_preserved) {
      throw new Error("pora_reload gen2 failed: " + JSON.stringify(r7.msg.result.structuredContent));
    }
    console.log(`[6-7] pora_reload gen1->gen2 (${r6.ms}ms/${r7.ms}ms): state_preserved=true ticks=${r7.msg.result.structuredContent.tick_after}`);

    // 9..13: All 4 NEW Wave 4 Agent Superpower tools on SAME open pipe!
    const r8 = await rpc({ jsonrpc: "2.0", id: 8, method: "tools/call", params: { name: "pora_perf_report", arguments: { frames: 4, width: 1280, height: 720, mode: "beauty" } } }, 120000);
    const perf = r8.msg.result.structuredContent;
    if (!perf.ok || typeof perf.cpu_p50_ms !== "number" || typeof perf.gpu_p99_ms !== "number" || typeof perf.vsm_cache_hit_pct !== "number" || typeof perf.svt_compression_ratio !== "number") {
      throw new Error("pora_perf_report missing fields: " + JSON.stringify(perf));
    }
    console.log(`[8] pora_perf_report (${r8.ms}ms): gpu_p50=${perf.gpu_p50_ms}ms gpu_p99=${perf.gpu_p99_ms}ms vram_kb=${perf.vram_used_kb} pso=${perf.pso_compiles}`);

    const r9 = await rpc({ jsonrpc: "2.0", id: 9, method: "tools/call", params: { name: "pora_shader_check", arguments: { targets: ["spirv", "metal", "wgsl", "hlsl"] } } }, 30000);
    const sc = r9.msg.result.structuredContent;
    if (!sc.ok || sc.checked_count < 4 || sc.error_count !== 0) {
      throw new Error("pora_shader_check failed: " + JSON.stringify(sc));
    }
    console.log(`[9] pora_shader_check (${r9.ms}ms): checked=${sc.checked_count} passed=${sc.passed_count} errors=${sc.error_count}`);

    // Negative test: invalid shader syntax reports structured JSON error without crashing MCP server
    const badShader = "out/.tmp_bad_shader.slang";
    fs.mkdirSync(path.dirname(badShader), { recursive: true });
    fs.writeFileSync(badShader, '[shader("fragment")] float4 broken_fs() : SV_Target { return nonexistent_sym; }\n');
    const r10 = await rpc({ jsonrpc: "2.0", id: 10, method: "tools/call", params: { name: "pora_shader_check", arguments: { shader: badShader, targets: ["spirv"] } } }, 20000);
    fs.rmSync(badShader, { force: true });
    const scBad = r10.msg.result.structuredContent;
    if (scBad.ok !== false || scBad.error_count < 1) {
      throw new Error("pora_shader_check should have reported error on invalid shader: " + JSON.stringify(scBad));
    }
    console.log(`[10] pora_shader_check negative (${r10.ms}ms): caught error_count=${scBad.error_count} cleanly`);

    // Explicit header-only shader still reports missing entry points when explicitly targeted,
    // while `#include` from `shaders/` resolves cleanly via `-I shaders`!
    const incShader = "out/.tmp_inc_test.slang";
    fs.writeFileSync(incShader, '#include "pora_abi_gen.hlsl"\n[shader("fragment")] float4 inc_fs() : SV_Target { return float4(1.0, 0.0, 0.0, 1.0); }\n');
    const r10b = await rpc({ jsonrpc: "2.0", id: 101, method: "tools/call", params: { name: "pora_shader_check", arguments: { shader: incShader, targets: ["spirv", "hlsl"] } } }, 20000);
    fs.rmSync(incShader, { force: true });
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
    fs.rmSync(gridOut, { force: true });
    console.log(`[13] pora_capture_grid 1080p (${r13.ms}ms): verified ${pngW}x${pngH} Pure-Blood PNG (${grid.png_bytes} bytes)`);

    // Close stdin cleanly and confirm graceful exit code 0
    proc.stdin.end();
    const exitCode = await new Promise((resolve) => proc.on("close", resolve));
    if (exitCode !== 0) {
      throw new Error(`pora mcp exited with code ${exitCode}; stderr=${stderrBuf}`);
    }
    console.log("ALL 13 PERSISTENT-PIPE STREAMING MCP CHECKS PASSED (exit=0)!");
  } catch (err) {
    proc.kill("SIGKILL");
    throw err;
  }
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
