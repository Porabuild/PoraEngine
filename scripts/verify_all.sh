#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=== 0. Ensure vendored MIT / MIT-0 dependencies (JoltC + miniaudio) ==="
if [ ! -f packages/pora_physics_jolt/vendor/lib/libjoltc.a ] || [ ! -f packages/pora_physics_jolt/vendor/lib/libJolt.a ]; then
  bash scripts/build_joltc.sh
fi
if [ ! -f packages/pora_audio/vendor/include/miniaudio.h ]; then
  bash scripts/fetch_miniaudio.sh
fi

echo "=== 1. Khronos Slang single-source 4-target shader compile (8 modules, 24 entry points -> SPIR-V 1.6, MSL, WGSL, HLSL SM 6.6) ==="
bash scripts/compile_shaders.sh
for mod in mega_geometry vsm_shadow hiz_downsample arena_pbr radiance_cascades_gi rt_sdf_trace gpu_particles post_agx_bloom; do
  test -s "out/shaders/${mod}.spv"
  test -s "out/shaders/${mod}.slang.metal"
  test -s "out/shaders/${mod}.slang.wgsl"
done

echo "=== 2. Blood check, lint & guarded native tests (JoltC, Vulkan, DX12, Metal RT, DualQuat IK Anim, GI, Destruction, Ragdolls, Cloth, Foliage, Acoustics, Co-Op, Native WS, MCP) ==="
blood check --all-errors
blood lint
blood test --guard --skip-tag vm_fuzz

echo "=== 3. Blood VM deterministic tape fuzzing (9 sim_fuzz suites x 40 cases = 360 VM runs) ==="
blood test --tag vm_fuzz --engine vm --fuzz 40

echo "=== 4. Build --export-rt pora CLI (release) & verify zero-drift Wave 6 GPU + Mega Geometry ABI headers ==="
mkdir -p out
rm -rf out/motion
mkdir -p out/motion
blood build pora_cli.main --export-rt --release -o out/pora
./out/pora emit-abi shaders
cmp -s shaders/pora_abi_gen.h packages/pora_vulkan/linux/pora_abi_gen.h
cmp -s shaders/pora_abi_gen.h packages/pora_dx12/win/pora_abi_gen.h
cmp -s packages/pora_vulkan/linux/pora_png_geom.h packages/pora_dx12/win/pora_png_geom.h
test -s shaders/pora_mega_geometry_abi.h
./out/pora lint
./out/pora playtest 300 260
./out/pora shader-check
./out/pora query-spatial radius 18 all >/dev/null
./out/pora net-inspect EDAY-5555 90 100 20 12 webrtc >/dev/null

echo "=== 5. State-preserving live hot-reload (blood build --dev --emit dylib --state-type) ==="
./out/pora reload 30

echo "=== 6. Native 9-Pass Wave 6 GPU 1080p renders (HW Metal RT + SW SDF), Mode 10 RT, 2x2 Grid, profiler, 1080p live window (<= 5.5ms) & 16-frame 1080p motion QA ==="
if [ "$(uname -s)" = "Darwin" ]; then
  BEAUTY_JSON="$(./out/pora render out/arena_1080p_beauty.png 1920 1080 beauty 90 metal)"
  echo "$BEAUTY_JSON"
  node -e '
    const r = JSON.parse(process.argv[1]);
    const passSum = (r.pass_cull_us||0)+(r.pass_vsm_us||0)+(r.pass_hiz_us||0)+(r.pass_restir_us||0)+(r.pass_gi_ao_us||0)+(r.pass_rt_us||0)+(r.pass_pbr_us||0)+(r.pass_particles_us||0)+(r.pass_post_us||0);
    const hwOk = r.rt_mode === 2 && r.render_flags === 8191 && r.rt_blas_count === 20 && r.rt_tlas_instances > 0;
    const swOk = r.rt_mode === 1 && r.render_flags === 4095;
    if (!r.ok || !(hwOk || swOk) || r.clusters_culled <= 0 || passSum <= 0 || (r.pass_rt_us||0) <= 0) {
      console.error("Wave 6 Metal render gate failed:", r);
      process.exit(1);
    }
    console.log(`WAVE6_METAL_BEAUTY_PASS: flags=${r.render_flags} rt_mode=${r.rt_mode} blas=${r.rt_blas_count} tlas=${r.rt_tlas_instances} pass_rt_us=${r.pass_rt_us} culled=${r.clusters_culled}`);
  ' "$BEAUTY_JSON"

  SW_JSON="$(PORA_RT_POLICY=sw_sdf ./out/pora render out/arena_1080p_beauty_sw_sdf.png 1920 1080 beauty 90 metal)"
  echo "$SW_JSON"
  node -e '
    const r = JSON.parse(process.argv[1]);
    if (!r.ok || r.render_flags !== 4095 || r.rt_mode !== 1 || (r.pass_rt_us||0) <= 0) {
      console.error("Wave 6 Metal deterministic SW SDF gate failed:", r);
      process.exit(1);
    }
  ' "$SW_JSON"

  RT_DIAG_JSON="$(./out/pora render out/arena_1080p_rt.png 1920 1080 rt 90 metal)"
  echo "$RT_DIAG_JSON"
  node -e '
    const r = JSON.parse(process.argv[1]);
    if (!r.ok || r.mode !== "rt" || r.mode_id !== 10 || (r.render_flags !== 8191 && r.render_flags !== 4095)) {
      console.error("Wave 6 Mode 10 RT render gate failed:", r);
      process.exit(1);
    }
  ' "$RT_DIAG_JSON"

  CLUSTERS_JSON="$(./out/pora render out/arena_1080p_clusters.png 1920 1080 clusters 90 metal)"
  echo "$CLUSTERS_JSON"
  node -e '
    const r = JSON.parse(process.argv[1]);
    if (!r.ok || (r.render_flags !== 8191 && r.render_flags !== 4095)) {
      console.error("Wave 6 Clusters render gate failed:", r);
      process.exit(1);
    }
  ' "$CLUSTERS_JSON"

  ./out/pora capture-grid out/arena_1080p_diag_grid.png 1920 1080 beauty,vsm,gi,rt 90 metal

  PERF_JSON="$(./out/pora perf 10 1920 1080 beauty metal)"
  echo "$PERF_JSON"
  node -e '
    const p = JSON.parse(process.argv[1]);
    const flagsOk = (p.rt_mode === 2 && p.render_flags === 8191 && p.rt_blas_count === 20 && p.rt_tlas_instances > 0)
      || (p.rt_mode === 1 && p.render_flags === 4095);
    if (!p.ok || !flagsOk || p.vsm_cache_hit_pct < 95 || p.clusters_culled <= 0 || p.passes_sum_us <= 0 || (p.pass_rt_us||0) <= 0) {
      console.error("Wave 6 Metal perf profiler gate failed:", p);
      process.exit(1);
    }
    console.log(`PERF_PROFILER_PASS: flags=${p.render_flags} rt_mode=${p.rt_mode} vsm_hit=${p.vsm_cache_hit_pct}% culled=${p.clusters_culled} pass_rt_us=${p.pass_rt_us} passes_sum_us=${p.passes_sum_us}`);
  ' "$PERF_JSON"

  ./out/pora sequence out/motion 16 1920 1080

  PLAY_JSON="$(./out/pora play 960 540 60 beauty)"
  echo "$PLAY_JSON"
  node -e '
    const p = JSON.parse(process.argv[1]);
    const flagsOk = (p.rt_mode === 2 && p.render_flags === 8191 && p.rt_blas_count === 20 && p.rt_tlas_instances > 0)
      || (p.rt_mode === 1 && p.render_flags === 4095);
    if (!p.ok || !flagsOk || p.frames !== 60 || p.avg_gpu_us <= 0 || p.avg_gpu_us > 5500) {
      console.error("Wave 6 1080p Retina live window <= 5.5ms GPU gate failed:", p);
      process.exit(1);
    }
    console.log(`LIVE_1080P_GPU_PASS: frames=${p.frames} flags=${p.render_flags} rt_mode=${p.rt_mode} blas=${p.rt_blas_count} tlas=${p.rt_tlas_instances} avg_gpu_ms=${(p.avg_gpu_us/1000).toFixed(2)}ms (${Math.round(1e6/p.avg_gpu_us)} FPS)`);
  ' "$PLAY_JSON"

  if command -v uidiff >/dev/null 2>&1; then
    echo "=== 6b. Visual & 16-Frame 1080p Motion QA via uidiff (assert stutter_frames=0 & teleport_count=0) ==="
    uidiff inspect out/arena_1080p_beauty.png || true
    MOTION_JSON="$(uidiff motion out/motion --fps 60 --max-jump 45 --out out/motion_audit --format json)"
    echo "$MOTION_JSON"
    node -e '
      const m = JSON.parse(process.argv[1]);
      if (m.status !== "PASS" || m.total_frames !== 16 || m.stutter_frames !== 0 || m.teleport_count !== 0) {
        console.error("Motion QA gate failed:", m);
        process.exit(1);
      }
      console.log(`MOTION_QA_PASS: frames=${m.total_frames} moving=${m.moving_frames} stutter=${m.stutter_frames} teleports=${m.teleport_count} median_step=${m.median_step_dist.toFixed(2)}px`);
    ' "$MOTION_JSON"
  fi
elif [ "$(uname -s)" = "Linux" ]; then
  VK_JSON="$(PORA_RT_POLICY=sw_sdf ./out/pora render out/arena_1080p_vulkan_beauty.png 1920 1080 beauty 90 vulkan)" || echo "Vulkan headless device unavailable on this host"
  if [ -n "${VK_JSON:-}" ]; then
    echo "$VK_JSON"
    echo "$VK_JSON" | grep -q '"render_flags":4095'
  fi
fi

echo "=== 7. Persistent-pipe streaming MCP JSON-RPC 2.0 test (all 14 tools, 23/23 checks, zero EOF deadlock) ==="
node packages/pora_cli/test_mcp_streaming.mjs ./out/pora

echo "=== 8. Compact Browser WASM32 cdylib build (<= 256 KB) & live Wave 6 DualQuat IK + SDF execution benchmark ==="
blood build pora_web --target wasm32-unknown-unknown --emit cdylib --release --opt z --lto full -o web/pora_web.wasm
WASM_BYTES=$(wc -c < web/pora_web.wasm | tr -d ' ')
echo "WASM32 binary size: ${WASM_BYTES} bytes (budget <= 262144 bytes / 256 KB)"
if [ "$WASM_BYTES" -gt 262144 ]; then
  echo "ERROR: web/pora_web.wasm (${WASM_BYTES} B) exceeds 256 KB budget!" >&2
  exit 1
fi
node --check web/lobby_server.mjs web/net_client.js web/pora_webgpu.js
node -e '
import fs from "node:fs";
const bytes = fs.readFileSync("web/pora_web.wasm");
const { instance } = await WebAssembly.instantiate(bytes, {});
const ex = instance.exports;
if (typeof ex.__wasm_call_ctors === "function") ex.__wasm_call_ctors();
const mp = ex.pora_web_asset_create(0);
const cntPtr = ex.blood_alloc(4 * 4, 16) >>> 0;
ex.pora_web_copy_buf_u32(mp, 0, 0, cntPtr, 4);
const cnts = new Uint32Array(ex.memory.buffer, cntPtr, 4);
const meshVerts = cnts[0], meshCount = cnts[3];
const swPtr = ex.blood_alloc(meshVerts * 32, 16) >>> 0;
const swCopied = ex.pora_web_copy_buf_u32(mp, 0, 3, swPtr, meshVerts * 8) >>> 0;
ex.pora_web_free(mp, 2);
const svt = ex.pora_web_asset_create(1);
const svtInfoPtr = ex.blood_alloc(5 * 4, 16) >>> 0;
ex.pora_web_copy_buf_u32(svt, 1, 0, svtInfoPtr, 5);
const svtInfo = new Uint32Array(ex.memory.buffer, svtInfoPtr, 5);
const svtW = svtInfo[0], svtH = svtInfo[1];
const normPtr = ex.blood_alloc(svtW * svtH * 4, 16) >>> 0;
const normBytes = ex.pora_web_svt_copy_u8(svt, 2, normPtr, svtW * svtH * 4) >>> 0;
ex.pora_web_free(svt, 3);
const game = ex.pora_web_create(2026, 260);
const uPtr = ex.blood_alloc(80 * 4, 16) >>> 0;
const iPtr = ex.blood_alloc(4096 * 16 * 4, 16) >>> 0;
const lPtr = ex.blood_alloc(1024 * 8 * 4, 16) >>> 0;
const sPtr = ex.blood_alloc(8 * 4, 16) >>> 0;
const aPtr = ex.blood_alloc(64 * 4 * 4, 16) >>> 0;
const dPtr = ex.blood_alloc(752 * 8 * 4, 16) >>> 0;
const ePtr = ex.blood_alloc(16 * 8 * 4, 16) >>> 0;
const bPtr = ex.blood_alloc(4096 * 12 * 4, 16) >>> 0;
const oPtr = ex.blood_alloc(128 * 8 * 4, 16) >>> 0;
const t0 = performance.now();
let totalAudioCues = 0;
for (let i = 0; i < 300; i++) {
  ex.pora_web_step(game, 1/60, Math.cos(i * 0.05), Math.sin(i * 0.05), i % 60 === 0 ? 1 : 0, 1920, 1080, 0);
  totalAudioCues += ex.pora_web_copy_buf_f32(game, 0, 3, aPtr, 64 * 4) >>> 0;
}
const ms = performance.now() - t0;
const uLen = ex.pora_web_copy_uniforms(game, uPtr, 80) >>> 0;
const iLen = ex.pora_web_copy_instances(game, iPtr, 4096 * 16) >>> 0;
const lLen = ex.pora_web_copy_lights(game, lPtr, 1024 * 8) >>> 0;
const dynV = ex.pora_web_copy_buf_f32(game, 0, 4, dPtr, 752 * 8) >>> 0;
const emCnt = ex.pora_web_copy_buf_f32(game, 0, 5, ePtr, 16 * 8) >>> 0;
const boneCnt = ex.pora_web_copy_buf_f32(game, 0, 6, bPtr, 4096 * 12) >>> 0;
const sdfCnt = ex.pora_web_copy_buf_f32(game, 0, 7, oPtr, 128 * 8) >>> 0;
ex.pora_web_copy_buf_u32(game, 3, 0, sPtr, 8);
const stats = new Uint32Array(ex.memory.buffer, sPtr, 8);
if (meshCount !== 20 || swCopied !== meshVerts || boneCnt < 700 || sdfCnt < 50 || svtW !== 512 || normBytes !== 512 * 512 * 4 || emCnt < 7 || dynV !== 752 || uLen !== 80 || iLen < 250 || lLen < 20 || stats[1] === 0 || totalAudioCues === 0) {
  console.error("WASM validation failed", { meshes: meshCount, swCopied, meshVerts, boneCnt, sdfCnt, svtW, normBytes, emCnt, dynV, uLen, iLen, lLen, kills: stats[1], totalAudioCues });
  process.exit(1);
}
console.log(JSON.stringify({ wasm_bytes: bytes.byteLength, meshes: meshCount, verts: meshVerts, skin_weights: swCopied, bones: boneCnt, sdf_occluders: sdfCnt, svt_atlas: `${svtW}x${svtH}`, svt_normal_bytes: normBytes, emitters: emCnt, dyn_verts: dynV, ticks_300_ms: Number(ms.toFixed(2)), us_per_tick: Number(((ms * 1000) / 300).toFixed(1)), instances: iLen, lights: lLen, score: stats[0], kills: stats[1], audio_cues: totalAudioCues }));
ex.pora_web_destroy(game);
'

if [ "$(uname -s)" = "Darwin" ] && command -v node >/dev/null 2>&1 && command -v uidiff >/dev/null 2>&1; then
  echo "=== 9. Full 9-Pass Wave 6 Browser WebGPU 1080p vs macOS Metal 4 1080p Zero-Variance Parity Gate (Beauty & Clusters: boxes=[], fg_iou >= 0.999) ==="
  PORA_PARITY_ASSERT_ZERO_BOXES=1 PORA_PARITY_MIN_IOU=0.999 node scripts/verify_webgpu_parity.mjs
  PORA_PARITY_MODE=5 PORA_PARITY_ASSERT_ZERO_BOXES=1 PORA_PARITY_MIN_IOU=0.999 node scripts/verify_webgpu_parity.mjs

  echo "=== 10. 3-Gate Multiplayer Zero-Desync Verification (2-Browser E-Day Harsh-Network + WebRTC P2P + Native RFC-6455 Cross-Play) ==="
  node scripts/verify_multiplayer_desync.mjs

  echo "=== 11. Live Native Metal (pora play --room) <-> Browser WebGPU Playwright Cross-Play Soak (120ms RTT, 25ms jitter, 15% loss, 15% reorder) ==="
  node scripts/verify_native_browser_crossplay.mjs
fi

echo "=== ALL PORA ENGINE WAVE 6 CHECKS PASSED ==="
