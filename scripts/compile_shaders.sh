#!/usr/bin/env bash
# Compiles single-source Khronos Slang (`shaders/arena_pbr.slang`) to ALL 4 GPU targets:
#   1. SPIR-V 1.6 (Linux / Windows Vulkan 1.4)
#   2. Metal Shading Language + .metallib binary archive (macOS / iOS Metal 4)
#   3. WebGPU WGSL (Browser WebGPU)
#   4. HLSL SM 6.6 (Windows DirectX 12)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SLANGC="${SLANGC:-$ROOT/.tools/slang/bin/slangc}"
if [ ! -x "$SLANGC" ]; then
  SLANGC="$(command -v slangc || true)"
fi
if [ -z "$SLANGC" ] || [ ! -x "$SLANGC" ]; then
  echo "slangc not found (expected $ROOT/.tools/slang/bin/slangc)" >&2
  exit 1
fi

SRC="shaders/arena_pbr.slang"
OUT_DIR="out/shaders"
mkdir -p "$OUT_DIR"

echo "=== Slang $($SLANGC -version 2>&1) single-source 4-target compile ==="

# 1. Vulkan SPIR-V 1.6 (4 entry points)
"$SLANGC" "$SRC" -target spirv -profile spirv_1_6 -emit-spirv-directly -entry sky_vs -entry sky_fs -entry arena_vs -entry arena_fs -o "$OUT_DIR/arena_pbr.spv"

# 2. Metal Shading Language (+ offline .metallib binary archive when Xcode MetalToolchain is installed)
"$SLANGC" "$SRC" -target metal -entry sky_vs -entry sky_fs -entry arena_vs -entry arena_fs -o "$OUT_DIR/arena_pbr.slang.metal"
if [ "$(uname -s)" = "Darwin" ] && xcrun -sdk macosx metal --version >/dev/null 2>&1; then
  xcrun -sdk macosx metal -c "$OUT_DIR/arena_pbr.slang.metal" -o "$OUT_DIR/arena_pbr.air"
  xcrun -sdk macosx metallib "$OUT_DIR/arena_pbr.air" -o "$OUT_DIR/arena_pbr.metallib"
  rm -f "$OUT_DIR/arena_pbr.air"
  echo "  -> offline .metallib built"
else
  echo "  -> Metal MSL emitted (install Xcode MetalToolchain for offline .metallib)"
fi

# 3. Browser WebGPU WGSL
"$SLANGC" "$SRC" -target wgsl -entry sky_vs -entry sky_fs -entry arena_vs -entry arena_fs -o "$OUT_DIR/arena_pbr.slang.wgsl"

# 4. DirectX 12 HLSL SM 6.6 (+ offline DXIL bytecode when dxc is installed)
"$SLANGC" "$SRC" -target hlsl -profile sm_6_6 -entry arena_vs -o "$OUT_DIR/arena_vs.hlsl"
"$SLANGC" "$SRC" -target hlsl -profile sm_6_6 -entry arena_fs -o "$OUT_DIR/arena_fs.hlsl"
"$SLANGC" "$SRC" -target hlsl -profile sm_6_6 -entry sky_vs -o "$OUT_DIR/sky_vs.hlsl"
"$SLANGC" "$SRC" -target hlsl -profile sm_6_6 -entry sky_fs -o "$OUT_DIR/sky_fs.hlsl"
if command -v dxc >/dev/null 2>&1; then
  dxc -T vs_6_6 -E sky_vs   "$OUT_DIR/sky_vs.hlsl"   -Fo "$OUT_DIR/sky_vs.dxil"
  dxc -T ps_6_6 -E sky_fs   "$OUT_DIR/sky_fs.hlsl"   -Fo "$OUT_DIR/sky_fs.dxil"
  dxc -T vs_6_6 -E arena_vs "$OUT_DIR/arena_vs.hlsl" -Fo "$OUT_DIR/arena_vs.dxil"
  dxc -T ps_6_6 -E arena_fs "$OUT_DIR/arena_fs.hlsl" -Fo "$OUT_DIR/arena_fs.dxil"
  echo "  -> offline DXIL SM 6.6 bytecode built"
else
  echo "  -> HLSL SM 6.6 emitted (install DXC / Windows SDK for offline .dxil)"
fi

# 5. Mega Geometry Compute & V-Buffer Shaders (`shaders/mega_geometry.slang` -> 4 targets)
MEGA_SRC="shaders/mega_geometry.slang"
if [ -f "$MEGA_SRC" ]; then
  "$SLANGC" "$MEGA_SRC" -target spirv -profile spirv_1_6 -emit-spirv-directly \
    -entry mega_cull_cs -entry megalights_restir_cs -entry xpbd_cloth_cs \
    -entry mega_vbuf_vs -entry mega_vbuf_fs -o "$OUT_DIR/mega_geometry.spv"
  "$SLANGC" "$MEGA_SRC" -target metal \
    -entry mega_cull_cs -entry megalights_restir_cs -entry xpbd_cloth_cs \
    -entry mega_vbuf_vs -entry mega_vbuf_fs -o "$OUT_DIR/mega_geometry.slang.metal"
  "$SLANGC" "$MEGA_SRC" -target wgsl \
    -entry mega_cull_cs -entry megalights_restir_cs -entry xpbd_cloth_cs \
    -entry mega_vbuf_vs -entry mega_vbuf_fs -o "$OUT_DIR/mega_geometry.slang.wgsl"
  "$SLANGC" "$MEGA_SRC" -target hlsl -profile sm_6_6 -entry mega_cull_cs -o "$OUT_DIR/mega_cull_cs.hlsl"
  "$SLANGC" "$MEGA_SRC" -target hlsl -profile sm_6_6 -entry megalights_restir_cs -o "$OUT_DIR/megalights_restir_cs.hlsl"
  "$SLANGC" "$MEGA_SRC" -target hlsl -profile sm_6_6 -entry xpbd_cloth_cs -o "$OUT_DIR/xpbd_cloth_cs.hlsl"
  "$SLANGC" "$MEGA_SRC" -target hlsl -profile sm_6_6 -entry mega_vbuf_vs -o "$OUT_DIR/mega_vbuf_vs.hlsl"
  "$SLANGC" "$MEGA_SRC" -target hlsl -profile sm_6_6 -entry mega_vbuf_fs -o "$OUT_DIR/mega_vbuf_fs.hlsl"
fi

ls -lh "$OUT_DIR"
echo "=== Slang 4-target compilation PASSED ==="
