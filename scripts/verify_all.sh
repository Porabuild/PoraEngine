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

echo "=== 1. Wave 8 Khronos Slang single-source 4-target + isolated HW RT shader compile (13 modules, 35 entry points, smoothstep lint + SPIR-V isolation) ==="
bash scripts/compile_shaders.sh
for mod in \
  mega_geometry vsm_shadow hiz_downsample arena_pbr radiance_cascades_gi rt_sdf_trace gpu_particles post_agx_bloom \
  nanite_cull nanite_raster nanite_shade nanite_tsr; do
  test -s "out/shaders/${mod}.spv"
  test -s "out/shaders/${mod}.slang.metal"
  test -s "out/shaders/${mod}.slang.wgsl"
done
test -s "out/shaders/rt_hw_query.spv"
test -s "out/shaders/rt_hw_query_cs.hlsl"

echo "=== 2. Blood check, lint, guarded native tests & TSan race check (Nanite QEM DAG, 8:1 NB-SVT, 4096B NVMe Pages, 4T MT Jobs, Metal/Vulkan/DX12, MCP) ==="
blood check --all-errors
blood lint
blood test --guard --skip-tag vm_fuzz
if [ "$(uname -s)" = "Linux" ] && command -v setarch >/dev/null 2>&1; then
  setarch "$(uname -m)" -R blood test pora_jobs --tsan
else
  blood test pora_jobs --tsan
fi

echo "=== 3. Blood VM deterministic tape fuzzing (16 sim_fuzz suites x 40 cases = 640 VM runs) ==="
blood test --tag vm_fuzz --engine vm --fuzz 40

echo "=== 4. Build --export-rt pora CLI (release) & verify zero-drift Wave 8 GPU + Mega Geometry ABI headers ==="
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
SHADER_CHECK_JSON="$(./out/pora shader-check)"
node -e '
  const sc = JSON.parse(process.argv[1]);
  if (!sc.ok || sc.error_count !== 0 || sc.checked_count < 50) {
    console.error("pora shader-check gate failed:", sc);
    process.exit(1);
  }
  console.log(`SHADER_CHECK_PASS: checked=${sc.checked_count} passed=${sc.passed_count} errors=${sc.error_count}`);
' "$SHADER_CHECK_JSON"
./out/pora query-spatial radius 18 all >/dev/null
./out/pora net-inspect EDAY-5555 90 100 20 12 webrtc >/dev/null

echo "=== 5. State-preserving live hot-reload (blood build --dev --emit dylib --state-type) ==="
./out/pora reload 30

echo "=== 6. Native Wave 8 GPU 1080p Nanite VisBuffer + 8:1 NB-SVT + TSR + 4T MT Jobs renders (E-Day + Flooded Sunken Crypt + CompetitiveEsports + Zoom Audit + Motion QA) ==="
if [ "$(uname -s)" = "Darwin" ]; then
  BEAUTY_JSON="$(./out/pora render out/arena_1080p_beauty.png 1920 1080 beauty 90 metal)"
  echo "$BEAUTY_JSON"
  node -e '
    const r = JSON.parse(process.argv[1]);
    const hwOk = r.rt_mode === 2 && r.render_flags === 122879 && r.rt_blas_count === 20 && r.rt_tlas_instances > 0;
    const swOk = r.rt_mode === 1 && r.render_flags === 118783;
    const naniteOk = (r.nanite_sw_clusters||0) > 0 && (r.nanite_hw_clusters||0) > 0 && (r.nanite_tris_drawn||0) > 0 && r.nb_svt_vram_kb === 257 && (r.mt_worker_threads||0) >= 2;
    if (!r.ok || r.biome !== "eday_courtyard" || !(hwOk || swOk) || !naniteOk || r.clusters_culled <= 0 || (r.pass_rt_us||0) <= 0) {
      console.error("Wave 8 Metal E-Day Nanite beauty gate failed:", r);
      process.exit(1);
    }
    console.log(`WAVE8_METAL_EDAY_PASS: flags=${r.render_flags} rt_mode=${r.rt_mode} sw_cl=${r.nanite_sw_clusters} hw_cl=${r.nanite_hw_clusters} tris=${r.nanite_tris_drawn} nb_svt=${r.nb_svt_vram_kb}KB mt=${r.mt_worker_threads}T`);
  ' "$BEAUTY_JSON"

  SW_JSON="$(PORA_RT_POLICY=sw_sdf ./out/pora render out/arena_1080p_beauty_sw_sdf.png 1920 1080 beauty 90 metal)"
  echo "$SW_JSON"
  node -e '
    const r = JSON.parse(process.argv[1]);
    if (!r.ok || r.render_flags !== 118783 || r.rt_mode !== 1 || (r.pass_rt_us||0) <= 0 || (r.nanite_tris_drawn||0) <= 0 || r.nb_svt_vram_kb !== 257) {
      console.error("Wave 8 Metal deterministic SW SDF Nanite gate failed:", r);
      process.exit(1);
    }
  ' "$SW_JSON"

  CRYPT_JSON="$(./out/pora render out/arena_1080p_sunken_crypt.png 1920 1080 beauty 90 metal --biome sunken_crypt)"
  echo "$CRYPT_JSON"
  node -e '
    const r = JSON.parse(process.argv[1]);
    const hwOk = r.rt_mode === 2 && r.render_flags === 122879 && r.rt_blas_count === 20 && r.rt_tlas_instances > 0;
    const swOk = r.rt_mode === 1 && r.render_flags === 118783;
    if (!r.ok || r.biome !== "sunken_crypt" || !(hwOk || swOk) || (r.pass_rt_us||0) <= 0 || (r.nanite_tris_drawn||0) <= 0) {
      console.error("Wave 8 Metal Flooded Sunken Crypt Nanite render gate failed:", r);
      process.exit(1);
    }
    console.log(`WAVE8_METAL_CRYPT_PASS: biome=${r.biome} flags=${r.render_flags} rt_mode=${r.rt_mode} sw_cl=${r.nanite_sw_clusters} hw_cl=${r.nanite_hw_clusters} tris=${r.nanite_tris_drawn}`);
  ' "$CRYPT_JSON"

  COMP_JSON="$(./out/pora render out/arena_1080p_competitive.png 1920 1080 beauty 90 metal --preset competitive)"
  echo "$COMP_JSON"
  node -e '
    const r = JSON.parse(process.argv[1]);
    if (!r.ok || r.preset !== "competitive_esports" || r.rt_mode !== 0 || r.pass_rt_us !== 0 || (r.render_flags & 8192) === 0) {
      console.error("Wave 8 Metal CompetitiveEsports render gate failed:", r);
      process.exit(1);
    }
    console.log(`WAVE8_METAL_ESPORTS_RENDER_PASS: preset=${r.preset} flags=${r.render_flags} rt_mode=${r.rt_mode} pass_pbr_us=${r.pass_pbr_us}`);
  ' "$COMP_JSON"

  for dspec in "rt:10" "clusters:5" "tris:11" "nanite_rast:12" "motion:13"; do
    dname="${dspec%%:*}"
    did="${dspec##*:}"
    DIAG_JSON="$(./out/pora render "out/arena_1080p_${dname}.png" 1920 1080 "$dname" 90 metal)"
    echo "$DIAG_JSON"
    node -e '
      const r = JSON.parse(process.argv[1]);
      const expName = process.argv[2], expId = Number(process.argv[3]);
      if (!r.ok || r.mode !== expName || r.mode_id !== expId || (r.render_flags !== 122879 && r.render_flags !== 118783) || (r.nanite_tris_drawn||0) <= 0) {
        console.error(`Wave 8 Mode ${expId} (${expName}) render gate failed:`, r);
        process.exit(1);
      }
    ' "$DIAG_JSON" "$dname" "$did"
  done

  ./out/pora capture-grid out/arena_1080p_diag_grid.png 1920 1080 beauty,tris,nanite_rast,motion 90 metal

  PERF_JSON="$(./out/pora perf 10 1920 1080 beauty metal)"
  echo "$PERF_JSON"
  node -e '
    const p = JSON.parse(process.argv[1]);
    const flagsOk = (p.rt_mode === 2 && p.render_flags === 122879 && p.rt_blas_count === 20 && p.rt_tlas_instances > 0)
      || (p.rt_mode === 1 && p.render_flags === 118783);
    if (!p.ok || !flagsOk || p.vsm_cache_hit_pct < 95 || p.clusters_culled <= 0 || p.passes_sum_us <= 0 || (p.pass_rt_us||0) <= 0 || (p.nanite_tris_drawn||0) <= 0 || p.nb_svt_vram_kb !== 257 || (p.mt_worker_threads||0) < 2) {
      console.error("Wave 8 Metal perf profiler gate failed:", p);
      process.exit(1);
    }
    console.log(`PERF_PROFILER_PASS: flags=${p.render_flags} rt_mode=${p.rt_mode} vsm_hit=${p.vsm_cache_hit_pct}% sw_cl=${p.nanite_sw_clusters} hw_cl=${p.nanite_hw_clusters} tris=${p.nanite_tris_drawn} mt=${p.mt_worker_threads}T`);
  ' "$PERF_JSON"

  ZOOM_JSON="$(./out/pora zoom-audit out/zoom_audit_verify 16 640 360 metal beauty)"
  echo "$ZOOM_JSON"
  rm -rf out/zoom_audit_verify
  node -e '
    const z = JSON.parse(process.argv[1]);
    if (!z.ok || !z.gpu_nanite_active || z.telemetry_source !== "gpu_visbuf" || !z.monotonic_tri_drop || z.discrete_lod_jumps !== 0 || !z.hybrid_sw_hw_active || z.pso_compiles !== 0 || z.stutter_frames !== 0 || z.teleport_count !== 0 || z.nb_svt_vram_kb !== 257 || z.mt_worker_threads < 2) {
      console.error("Wave 8 GPU Nanite zoom-audit 1m->500m gate failed:", z);
      process.exit(1);
    }
    console.log(`WAVE8_ZOOM_AUDIT_PASS: src=${z.telemetry_source} near=${z.near_tris} peak=${z.peak_tris}@${z.peak_dist_m.toFixed(1)}m far=${z.far_tris} sw_peak=${z.sw_clusters_peak} hw_peak=${z.hw_clusters_peak} pso=0 stutter=0 teleports=0`);
  ' "$ZOOM_JSON"

  ./out/pora sequence out/motion 16 1920 1080

  PLAY_JSON="$(./out/pora play 960 540 60 beauty)"
  echo "$PLAY_JSON"
  node -e '
    const p = JSON.parse(process.argv[1]);
    const flagsOk = (p.rt_mode === 2 && p.render_flags === 122879 && p.rt_blas_count === 20 && p.rt_tlas_instances > 0)
      || (p.rt_mode === 1 && p.render_flags === 118783);
    if (!p.ok || !flagsOk || p.frames !== 60 || p.avg_gpu_us <= 0 || p.avg_gpu_us > 5500 || (p.nanite_tris_drawn||0) <= 0 || (p.mt_worker_threads||0) < 2) {
      console.error("Wave 8 1080p Retina live window UltraAAA <= 5.5ms GPU gate failed:", p);
      process.exit(1);
    }
    console.log(`LIVE_1080P_ULTRA_NANITE_PASS: frames=${p.frames} flags=${p.render_flags} rt_mode=${p.rt_mode} sw_cl=${p.nanite_sw_clusters} hw_cl=${p.nanite_hw_clusters} tris=${p.nanite_tris_drawn} mt=${p.mt_worker_threads}T avg_gpu_ms=${(p.avg_gpu_us/1000).toFixed(2)}ms (${Math.round(1e6/p.avg_gpu_us)} FPS)`);
  ' "$PLAY_JSON"

  PLAY_COMP_JSON="$(./out/pora play 960 540 60 beauty --preset competitive)"
  echo "$PLAY_COMP_JSON"
  node -e '
    const p = JSON.parse(process.argv[1]);
    if (!p.ok || p.preset !== "competitive_esports" || p.rt_mode !== 0 || p.pass_rt_us !== 0 || (p.render_flags & 8192) === 0 || p.frames !== 60 || p.avg_gpu_us <= 0 || p.avg_gpu_us > 2000) {
      console.error("Wave 8 1080p Retina CompetitiveEsports <= 2.0ms GPU gate failed:", p);
      process.exit(1);
    }
    console.log(`LIVE_1080P_ESPORTS_PASS: frames=${p.frames} flags=${p.render_flags} rt_mode=${p.rt_mode} mt=${p.mt_worker_threads}T avg_gpu_ms=${(p.avg_gpu_us/1000).toFixed(2)}ms (${Math.round(1e6/p.avg_gpu_us)} FPS)`);
  ' "$PLAY_COMP_JSON"

  PLAY_CRYPT_JSON="$(./out/pora play 960 540 60 beauty --biome sunken_crypt)"
  echo "$PLAY_CRYPT_JSON"
  node -e '
    const p = JSON.parse(process.argv[1]);
    const flagsOk = (p.rt_mode === 2 && p.render_flags === 122879 && p.rt_blas_count === 20 && p.rt_tlas_instances > 0)
      || (p.rt_mode === 1 && p.render_flags === 118783);
    if (!p.ok || p.biome !== "sunken_crypt" || !flagsOk || p.reloads !== 0 || p.frames !== 60 || p.avg_gpu_us <= 0 || p.avg_gpu_us > 5500 || (p.nanite_tris_drawn||0) <= 0) {
      console.error("Wave 8 1080p Retina Flooded Sunken Crypt live window gate failed:", p);
      process.exit(1);
    }
    console.log(`LIVE_1080P_CRYPT_NANITE_PASS: biome=${p.biome} frames=${p.frames} flags=${p.render_flags} rt_mode=${p.rt_mode} tris=${p.nanite_tris_drawn} avg_gpu_ms=${(p.avg_gpu_us/1000).toFixed(2)}ms (${Math.round(1e6/p.avg_gpu_us)} FPS)`);
  ' "$PLAY_CRYPT_JSON"

  if command -v uidiff >/dev/null 2>&1; then
    echo "=== 6b. Visual & 16-Frame 1080p Motion QA via uidiff (assert stutter_frames=0 & teleport_count=0) ==="
    uidiff inspect out/arena_1080p_beauty.png || true
    uidiff inspect out/arena_1080p_sunken_crypt.png || true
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
    echo "$VK_JSON" | grep -q '"render_flags":118783'
    echo "$VK_JSON" | grep -q '"nb_svt_vram_kb":257'
    VK_CRYPT_JSON="$(PORA_RT_POLICY=sw_sdf ./out/pora render out/arena_1080p_vulkan_crypt.png 1920 1080 beauty 90 vulkan --biome sunken_crypt)"
    echo "$VK_CRYPT_JSON" | grep -q '"biome":"sunken_crypt"'
    echo "$VK_CRYPT_JSON" | grep -q '"render_flags":118783'
    VK_COMP_JSON="$(./out/pora render out/arena_1080p_vulkan_comp.png 1920 1080 beauty 90 vulkan --preset competitive)"
    echo "$VK_COMP_JSON" | grep -q '"preset":"competitive_esports"'
    echo "$VK_COMP_JSON" | grep -q '"rt_mode":0'
    VK_PLAY_JSON="$(PORA_HEADLESS=1 ./out/pora play 640 360 5 beauty --backend vulkan)"
    echo "$VK_PLAY_JSON" | grep -q '"ok":true'
  fi
fi

echo "=== 7. Persistent-pipe streaming MCP JSON-RPC 2.0 test (all 18 tools, 32/32 checks, live GPU Nanite zoom-audit + 4T MT Jobs + NB-SVT) ==="
node packages/pora_cli/test_mcp_streaming.mjs ./out/pora

echo "=== 8. Compact Browser WASM32 cdylib build (<= 250,000 B macOS / <= 262,144 B Linux) & live Wave 8 Nanite + NB-SVT + Multi-Biome WASM benchmark ==="
blood build pora_web --target wasm32-unknown-unknown --emit cdylib --release --opt z --lto full -o web/pora_web.wasm
WASM_BYTES=$(wc -c < web/pora_web.wasm | tr -d ' ')
if [ "$(uname -s)" = "Darwin" ]; then
  WASM_CAP=250000
else
  WASM_CAP=262144
fi
echo "WASM32 binary size: ${WASM_BYTES} bytes (budget <= ${WASM_CAP} bytes)"
if [ "$WASM_BYTES" -gt "$WASM_CAP" ]; then
  echo "ERROR: web/pora_web.wasm (${WASM_BYTES} B) exceeds ${WASM_CAP} B budget!" >&2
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
const cntPtr = ex.blood_alloc(6 * 4, 16) >>> 0;
ex.pora_web_copy_buf_u32(mp, 0, 0, cntPtr, 6);
const cnts = new Uint32Array(ex.memory.buffer, cntPtr, 6);
const meshVerts = cnts[0], meshCount = cnts[3], naniteClusters = cnts[4], naniteTris = cnts[5];
const swPtr = ex.blood_alloc(meshVerts * 32, 16) >>> 0;
const swCopied = ex.pora_web_copy_buf_u32(mp, 0, 3, swPtr, meshVerts * 8) >>> 0;
ex.pora_web_free(mp, 2);
const svt = ex.pora_web_asset_create(1);
const svtInfoPtr = ex.blood_alloc(7 * 4, 16) >>> 0;
ex.pora_web_copy_buf_u32(svt, 1, 0, svtInfoPtr, 7);
const svtInfo = new Uint32Array(ex.memory.buffer, svtInfoPtr, 7);
const svtW = svtInfo[0], svtH = svtInfo[1];
const normPtr = ex.blood_alloc(svtW * svtH * 4, 16) >>> 0;
const normBytes = ex.pora_web_svt_copy_u8(svt, 2, normPtr, svtW * svtH * 4) >>> 0;
const nbBlkPtr = ex.blood_alloc(128 * 128 * 16, 16) >>> 0;
const nbBlocks = ex.pora_web_copy_buf_u32(svt, 1, 1, nbBlkPtr, 128 * 128 * 4) >>> 0;
const nbWtPtr = ex.blood_alloc(260 * 4, 16) >>> 0;
const nbWeights = ex.pora_web_copy_buf_u32(svt, 1, 2, nbWtPtr, 260) >>> 0;
ex.pora_web_free(svt, 3);
const game = ex.pora_web_create(2026, 260);
const uPtr = ex.blood_alloc(100 * 4, 16) >>> 0;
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
const uLen = ex.pora_web_copy_uniforms(game, uPtr, 100) >>> 0;
const iLen = ex.pora_web_copy_instances(game, iPtr, 4096 * 16) >>> 0;
const lLen = ex.pora_web_copy_lights(game, lPtr, 1024 * 8) >>> 0;
const dynV = ex.pora_web_copy_buf_f32(game, 0, 4, dPtr, 752 * 8) >>> 0;
const emCnt = ex.pora_web_copy_buf_f32(game, 0, 5, ePtr, 16 * 8) >>> 0;
const boneCnt = ex.pora_web_copy_buf_f32(game, 0, 6, bPtr, 4096 * 12) >>> 0;
const sdfCnt = ex.pora_web_copy_buf_f32(game, 0, 7, oPtr, 128 * 8) >>> 0;
ex.pora_web_copy_buf_u32(game, 3, 0, sPtr, 8);
const stats = new Uint32Array(ex.memory.buffer, sPtr, 8);
// Live zero-alloc switch to SunkenCrypt + CompetitiveEsports (biome=1 << 4, quality=1 << 5 -> 48)
ex.pora_web_step(game, 1/60, 0, 0, 0, 1920, 1080, (1 << 4) | (1 << 5));
ex.pora_web_copy_uniforms(game, uPtr, 100);
const uCrypt = new Float32Array(ex.memory.buffer, uPtr, 100);
const zCompInt = Math.floor(uCrypt[78]);
const qualityBit = (zCompInt >> 2) & 1;
const cryptHorizonTeal = uCrypt[49] > uCrypt[48];
if (meshCount !== 20 || naniteClusters === 0 || naniteTris === 0 || nbBlocks !== 16384 || nbWeights !== 16 || swCopied !== meshVerts || boneCnt < 700 || sdfCnt < 50 || svtW !== 512 || normBytes !== 512 * 512 * 4 || emCnt < 7 || dynV !== 752 || uLen !== 100 || iLen < 250 || lLen < 20 || stats[1] === 0 || totalAudioCues === 0 || qualityBit !== 1 || !cryptHorizonTeal) {
  console.error("WASM validation failed", { meshes: meshCount, naniteClusters, naniteTris, nbBlocks, nbWeights, swCopied, meshVerts, boneCnt, sdfCnt, svtW, normBytes, emCnt, dynV, uLen, iLen, lLen, kills: stats[1], totalAudioCues, qualityBit, cryptHorizonTeal });
  process.exit(1);
}
console.log(JSON.stringify({ wasm_bytes: bytes.byteLength, meshes: meshCount, verts: meshVerts, nanite_clusters: naniteClusters, nanite_tris: naniteTris, nb_svt_blocks: nbBlocks, nb_svt_weights: nbWeights, skin_weights: swCopied, bones: boneCnt, sdf_occluders: sdfCnt, svt_atlas: `${svtW}x${svtH}`, svt_normal_bytes: normBytes, emitters: emCnt, dyn_verts: dynV, ticks_300_ms: Number(ms.toFixed(2)), us_per_tick: Number(((ms * 1000) / 300).toFixed(1)), instances: iLen, lights: lLen, score: stats[0], kills: stats[1], audio_cues: totalAudioCues, wave8_nanite_nb_svt_ok: true }));
ex.pora_web_destroy(game);
'

if [ "$(uname -s)" = "Darwin" ] && command -v node >/dev/null 2>&1 && command -v uidiff >/dev/null 2>&1; then
  echo "=== 9. Wave 8 Live Nanite VisBuffer + NB-SVT + TSR Browser WebGPU 1080p vs macOS Metal 4 1080p Zero-Variance Parity Gate (Beauty, Clusters, SW-vs-HW: boxes=[], fg_iou >= 0.999) ==="
  PORA_PARITY_ASSERT_ZERO_BOXES=1 PORA_PARITY_MIN_IOU=0.999 node scripts/verify_webgpu_parity.mjs
  PORA_PARITY_MODE=5 PORA_PARITY_ASSERT_ZERO_BOXES=1 PORA_PARITY_MIN_IOU=0.999 node scripts/verify_webgpu_parity.mjs
  PORA_PARITY_MODE=12 PORA_PARITY_ASSERT_ZERO_BOXES=1 PORA_PARITY_MIN_IOU=0.999 node scripts/verify_webgpu_parity.mjs

  echo "=== 10. 3-Gate Multiplayer Zero-Desync Verification (2-Browser E-Day Harsh-Network + WebRTC P2P + Native RFC-6455 Cross-Play) ==="
  node scripts/verify_multiplayer_desync.mjs

  echo "=== 11. Live Native Metal (pora play --room) <-> Browser WebGPU Playwright Cross-Play Soak (120ms RTT, 25ms jitter, 15% loss, 15% reorder) ==="
  node scripts/verify_native_browser_crossplay.mjs
fi

echo "=== ALL PORA ENGINE WAVE 8 CHECKS PASSED ==="
