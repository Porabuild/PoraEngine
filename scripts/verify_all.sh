#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=== 0. Ensure static deterministic Jolt Physics (joltc, MIT) is built ==="
if [ ! -f packages/pora_physics_jolt/vendor/lib/libjoltc.a ] || [ ! -f packages/pora_physics_jolt/vendor/lib/libJolt.a ]; then
  bash scripts/build_joltc.sh
fi

echo "=== 1. Blood check, lint & guarded native tests (incl. JoltC, Vulkan, DX12, VRR, Hot-Reload) ==="
blood check --all-errors
blood lint
blood test --guard --skip-tag vm_fuzz

echo "=== 2. Blood VM deterministic tape fuzzing (sim_fuzz/ pure-Blood solver) ==="
blood test --tag vm_fuzz --engine vm --fuzz 40

echo "=== 3. Khronos Slang single-source 4-target shader compile (SPIR-V, MSL, WGSL, HLSL SM 6.6) ==="
bash scripts/compile_shaders.sh

echo "=== 4. Build --export-rt pora CLI (release) & verify zero-drift GPU ABI headers ==="
mkdir -p out/motion
blood build pora_cli.main --export-rt --release -o out/pora
./out/pora emit-abi shaders
cmp -s shaders/pora_abi_gen.h packages/pora_vulkan/linux/pora_abi_gen.h
cmp -s shaders/pora_abi_gen.h packages/pora_dx12/win/pora_abi_gen.h
./out/pora lint
./out/pora playtest 300 260

echo "=== 5. State-preserving live hot-reload (blood build --dev --emit dylib --state-type) ==="
./out/pora reload 30

echo "=== 6. Native Apple Silicon Metal 1080p renders, live window (pora play) & uidiff motion QA ==="
if [ "$(uname -s)" = "Darwin" ]; then
  ./out/pora render out/arena_1080p_beauty.png 1920 1080 beauty 120
  ./out/pora render out/arena_1080p_normals.png 1920 1080 normals 120
  ./out/pora render out/arena_1080p_lights.png 1920 1080 lights 120
  ./out/pora sequence out/motion 8 1280 720
  ./out/pora play 1280 720 6

  if command -v uidiff >/dev/null 2>&1; then
    echo "=== 6b. Visual & Motion QA via uidiff ==="
    uidiff inspect out/arena_1080p_beauty.png || true
    uidiff motion out/motion --fps 60 --max-jump 80 --out out/motion_audit
  fi
fi

echo "=== 7. Native MCP JSON-RPC 2.0 stdio smoke test (incl. live pora_reload gen 1 -> gen 2) ==="
printf '%s\n%s\n%s\n%s\n%s\n%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}' \
  '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"pora_scene_lint","arguments":{}}}' \
  '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"pora_playtest","arguments":{"ticks":120,"enemies":180}}}' \
  '{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"pora_reload","arguments":{"ticks":20,"rebuild":true}}}' \
  '{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"pora_reload","arguments":{"ticks":25,"rebuild":true}}}' \
  | ./out/pora mcp

echo "=== 8. Browser WASM32 cdylib build & live Bun execution benchmark ==="
blood build pora_web --target wasm32-unknown-unknown --emit cdylib --release -o web/pora_web.wasm
ls -lh web/pora_web.wasm
bun -e '
const bytes = await Bun.file("web/pora_web.wasm").arrayBuffer();
const { instance } = await WebAssembly.instantiate(bytes, {});
const ex = instance.exports;
if (typeof ex.__wasm_call_ctors === "function") ex.__wasm_call_ctors();
const game = ex.pora_web_create(2026, 260);
const uPtr = ex.blood_alloc(48 * 4, 16) >>> 0;
const iPtr = ex.blood_alloc(1536 * 16 * 4, 16) >>> 0;
const lPtr = ex.blood_alloc(64 * 8 * 4, 16) >>> 0;
const sPtr = ex.blood_alloc(8 * 4, 16) >>> 0;
const t0 = performance.now();
for (let i = 0; i < 300; i++) {
  ex.pora_web_step(game, 1/60, Math.cos(i * 0.05), Math.sin(i * 0.05), i % 60 === 0 ? 1 : 0, 1920, 1080, 0);
}
const ms = performance.now() - t0;
const uLen = ex.pora_web_copy_uniforms(game, uPtr, 48) >>> 0;
const iLen = ex.pora_web_copy_instances(game, iPtr, 1536 * 16) >>> 0;
const lLen = ex.pora_web_copy_lights(game, lPtr, 64 * 8) >>> 0;
ex.pora_web_hud_stats(game, sPtr, 8);
const stats = new Uint32Array(ex.memory.buffer, sPtr, 8);
if (uLen !== 48 || iLen < 200 || lLen < 5 || stats[1] === 0) process.exit(1);
console.log(JSON.stringify({ wasm_bytes: bytes.byteLength, ticks_300_ms: Number(ms.toFixed(2)), us_per_tick: Number(((ms * 1000) / 300).toFixed(1)), instances: iLen, lights: lLen, score: stats[0], kills: stats[1] }));
ex.pora_web_destroy(game);
'

if [ "$(uname -s)" = "Darwin" ] && command -v node >/dev/null 2>&1 && command -v uidiff >/dev/null 2>&1; then
  echo "=== 9. Playwright Browser WebGPU 1080p vs macOS Metal 1080p uidiff parity gate ==="
  node scripts/verify_webgpu_parity.mjs
fi

echo "=== ALL PORA ENGINE WAVE 1 CHECKS PASSED ==="
