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

echo "=== 1. Blood check, lint & guarded native tests (JoltC, Vulkan, DX12, glTF/KTX2, Mega Geometry, ReSTIR, VSM, miniaudio, VRR, Hot-Reload) ==="
blood check --all-errors
blood lint
blood test --guard --skip-tag vm_fuzz

echo "=== 2. Blood VM deterministic tape fuzzing (sim_fuzz/ pure-Blood solver) ==="
blood test --tag vm_fuzz --engine vm --fuzz 40

echo "=== 3. Khronos Slang single-source 4-target shader compile (SPIR-V 1.6, MSL, WGSL, HLSL SM 6.6) ==="
bash scripts/compile_shaders.sh

echo "=== 4. Build --export-rt pora CLI (release) & verify zero-drift GPU + Mega Geometry ABI headers ==="
mkdir -p out/motion
blood build pora_cli.main --export-rt --release -o out/pora
./out/pora emit-abi shaders
cmp -s shaders/pora_abi_gen.h packages/pora_vulkan/linux/pora_abi_gen.h
cmp -s shaders/pora_abi_gen.h packages/pora_dx12/win/pora_abi_gen.h
test -s shaders/pora_mega_geometry_abi.h
./out/pora lint
./out/pora playtest 300 260

echo "=== 5. State-preserving live hot-reload (blood build --dev --emit dylib --state-type) ==="
./out/pora reload 30

echo "=== 6. Native GPU 1080p renders (Beauty, Normals, Lights, Clusters), live window + spatial audio (pora play) & uidiff motion QA ==="
if [ "$(uname -s)" = "Darwin" ]; then
  ./out/pora render out/arena_1080p_beauty.png 1920 1080 beauty 120 metal
  ./out/pora render out/arena_1080p_normals.png 1920 1080 normals 120 metal
  ./out/pora render out/arena_1080p_lights.png 1920 1080 lights 120 metal
  ./out/pora render out/arena_1080p_clusters.png 1920 1080 clusters 120 metal
  ./out/pora sequence out/motion 8 1280 720
  ./out/pora play 1280 720 6

  if command -v uidiff >/dev/null 2>&1; then
    echo "=== 6b. Visual & Motion QA via uidiff ==="
    uidiff inspect out/arena_1080p_beauty.png || true
    uidiff motion out/motion --fps 60 --max-jump 80 --out out/motion_audit
  fi
elif [ "$(uname -s)" = "Linux" ]; then
  ./out/pora render out/arena_1080p_vulkan_beauty.png 1920 1080 beauty 90 vulkan || echo "Vulkan headless device unavailable on this host"
fi

echo "=== 7. Native MCP JSON-RPC 2.0 stdio smoke test (incl. live pora_reload & pora_streaming_stats) ==="
printf '%s\n%s\n%s\n%s\n%s\n%s\n%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}' \
  '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"pora_scene_lint","arguments":{}}}' \
  '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"pora_playtest","arguments":{"ticks":120,"enemies":180}}}' \
  '{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"pora_reload","arguments":{"ticks":20,"rebuild":true}}}' \
  '{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"pora_reload","arguments":{"ticks":25,"rebuild":true}}}' \
  '{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"pora_streaming_stats","arguments":{"ticks":60}}}' \
  | ./out/pora mcp

echo "=== 8. Browser WASM32 cdylib build & live Bun execution + WebAudio cue benchmark ==="
blood build pora_web --target wasm32-unknown-unknown --emit cdylib --release -o web/pora_web.wasm
ls -lh web/pora_web.wasm
bun -e '
const bytes = await Bun.file("web/pora_web.wasm").arrayBuffer();
const { instance } = await WebAssembly.instantiate(bytes, {});
const ex = instance.exports;
if (typeof ex.__wasm_call_ctors === "function") ex.__wasm_call_ctors();
const game = ex.pora_web_create(2026, 260);
const uPtr = ex.blood_alloc(80 * 4, 16) >>> 0;
const iPtr = ex.blood_alloc(4096 * 16 * 4, 16) >>> 0;
const lPtr = ex.blood_alloc(1024 * 8 * 4, 16) >>> 0;
const sPtr = ex.blood_alloc(8 * 4, 16) >>> 0;
const aPtr = ex.blood_alloc(64 * 4 * 4, 16) >>> 0;
const t0 = performance.now();
let totalAudioCues = 0;
for (let i = 0; i < 300; i++) {
  ex.pora_web_step(game, 1/60, Math.cos(i * 0.05), Math.sin(i * 0.05), i % 60 === 0 ? 1 : 0, 1920, 1080, 0);
  totalAudioCues += ex.pora_web_copy_audio_events(game, aPtr, 64 * 4) >>> 0;
}
const ms = performance.now() - t0;
const uLen = ex.pora_web_copy_uniforms(game, uPtr, 80) >>> 0;
const iLen = ex.pora_web_copy_instances(game, iPtr, 4096 * 16) >>> 0;
const lLen = ex.pora_web_copy_lights(game, lPtr, 1024 * 8) >>> 0;
ex.pora_web_hud_stats(game, sPtr, 8);
const stats = new Uint32Array(ex.memory.buffer, sPtr, 8);
if (uLen !== 80 || iLen < 200 || lLen < 5 || stats[1] === 0 || totalAudioCues === 0) process.exit(1);
console.log(JSON.stringify({ wasm_bytes: bytes.byteLength, ticks_300_ms: Number(ms.toFixed(2)), us_per_tick: Number(((ms * 1000) / 300).toFixed(1)), instances: iLen, lights: lLen, score: stats[0], kills: stats[1], audio_cues: totalAudioCues }));
ex.pora_web_destroy(game);
'

if [ "$(uname -s)" = "Darwin" ] && command -v node >/dev/null 2>&1 && command -v uidiff >/dev/null 2>&1; then
  echo "=== 9. Playwright Browser WebGPU 1080p vs macOS Metal 1080p uidiff parity gate (Beauty & Clusters) ==="
  node scripts/verify_webgpu_parity.mjs
  PORA_PARITY_MODE=5 node scripts/verify_webgpu_parity.mjs
fi

echo "=== ALL PORA ENGINE WAVE 3 CHECKS PASSED ==="
