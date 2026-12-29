#!/usr/bin/env bash
# Compiles ALL 8 single-source Khronos Slang Wave 6 GPU Pipeline shader modules (24 entry points)
# to ALL 4 GPU targets:
#   1. SPIR-V 1.6 (Linux / Windows Vulkan 1.4, explicit OpEntryPoint names preserved)
#   2. Metal Shading Language + .metallib binary archive (macOS / iOS Metal 4)
#   3. WebGPU WGSL (Browser WebGPU)
#   4. HLSL SM 6.6 + DXIL (Windows DirectX 12)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SLANGC="${SLANGC:-$ROOT/.tools/slang/bin/slangc}"
if [ ! -x "$SLANGC" ] && [ -x "$ROOT/.tools/slang/bin/slangc.exe" ]; then
  SLANGC="$ROOT/.tools/slang/bin/slangc.exe"
fi
if [ ! -x "$SLANGC" ]; then
  SLANGC="$(command -v slangc || true)"
fi
if [ -z "$SLANGC" ] || [ ! -x "$SLANGC" ]; then
  echo "slangc not found (expected $ROOT/.tools/slang/bin/slangc)" >&2
  exit 1
fi

OUT_DIR="out/shaders"
mkdir -p "$OUT_DIR"
# Invalidate stale Metal binary PSO archive whenever shaders are recompiled
rm -f "$OUT_DIR/pora_metal_pso_cache.bin"

HAS_METAL_CLI=0
if [ "$(uname -s)" = "Darwin" ] && xcrun -sdk macosx metal --version >/dev/null 2>&1; then
  HAS_METAL_CLI=1
fi
DXC_BIN="$(command -v dxc || command -v dxc.exe || true)"
if [ -z "$DXC_BIN" ] && [ -d "/c/Program Files (x86)/Windows Kits/10/bin" ]; then
  DXC_BIN="$(find "/c/Program Files (x86)/Windows Kits/10/bin" -name "dxc.exe" 2>/dev/null | grep x64 | sort | tail -n 1 || true)"
fi

echo "=== Slang $($SLANGC -version 2>&1) Wave 6 single-source 4-target compile ==="

compile_slang_module() {
  local src="$1"
  local stem="$2"
  shift 2
  local entry_args=()
  for ep in "$@"; do
    entry_args+=(-entry "$ep")
  done

  # 1. Vulkan SPIR-V 1.6 (preserve explicit entry-point names even for single-entry modules!)
  "$SLANGC" "$src" -I shaders -target spirv -profile spirv_1_6 -emit-spirv-directly -fvk-use-entrypoint-name \
    "${entry_args[@]}" -o "$OUT_DIR/${stem}.spv"

  # 2. Metal MSL (+ offline .metallib when Xcode MetalToolchain is installed)
  "$SLANGC" "$src" -I shaders -target metal \
    "${entry_args[@]}" -o "$OUT_DIR/${stem}.slang.metal"
  if [ "$HAS_METAL_CLI" -eq 1 ]; then
    xcrun -sdk macosx metal -c "$OUT_DIR/${stem}.slang.metal" -o "$OUT_DIR/${stem}.air"
    xcrun -sdk macosx metallib "$OUT_DIR/${stem}.air" -o "$OUT_DIR/${stem}.metallib"
    rm -f "$OUT_DIR/${stem}.air"
  fi

  # 3. Browser WebGPU WGSL
  "$SLANGC" "$src" -I shaders -target wgsl \
    "${entry_args[@]}" -o "$OUT_DIR/${stem}.slang.wgsl"

  # 4. DirectX 12 HLSL SM 6.6 (+ offline DXIL when dxc / Windows SDK is installed)
  for ep in "$@"; do
    "$SLANGC" "$src" -I shaders -target hlsl -profile sm_6_6 -entry "$ep" -o "$OUT_DIR/${ep}.hlsl"
    if [ -n "$DXC_BIN" ]; then
      local profile="cs_6_6"
      case "$ep" in
        *_vs) profile="vs_6_6" ;;
        *_fs) profile="ps_6_6" ;;
        *_cs) profile="cs_6_6" ;;
      esac
      "$DXC_BIN" -T "$profile" -E "$ep" "$OUT_DIR/${ep}.hlsl" -Fo "$OUT_DIR/${ep}.dxil"
    fi
  done
}

# Pass 1: Mega Geometry Compute Culling, ReSTIR DI MegaLights (w/ Local Shadows), XPBD Cloth & VisBuffer
compile_slang_module "shaders/mega_geometry.slang" "mega_geometry" \
  mega_cull_cs megalights_restir_cs xpbd_cloth_cs mega_vbuf_vs mega_vbuf_fs

# Pass 2: Cached 2048x2048 Virtual Shadow Maps (VSM) Depth & Page Residency Feedback
compile_slang_module "shaders/vsm_shadow.slang" "vsm_shadow" \
  vsm_depth_vs vsm_depth_fs vsm_feedback_cs

# Pass 2B: Coarse Hi-Z Max-Depth & ReSTIR Center-Depth Downsample
compile_slang_module "shaders/hiz_downsample.slang" "hiz_downsample" \
  hiz_downsample_cs

# Pass 3: Primary HDR PBR + VSM PCSS + Contact Shadows + ReSTIR + GI + GTAO + SVT Albedo/Normal Detail + Specular IBL
compile_slang_module "shaders/arena_pbr.slang" "arena_pbr" \
  sky_vs sky_fs arena_vs arena_fs

# Pass 4: 4-Cascade Radiance Cascades GI + 4-Direction Screen-Space GTAO
compile_slang_module "shaders/radiance_cascades_gi.slang" "radiance_cascades_gi" \
  rc_gtao_cs rc_cascade_merge_cs

# Pass 4B: Deterministic Cross-Backend Software SDF Ray-Traced Shadows & Specular Reflections
compile_slang_module "shaders/rt_sdf_trace.slang" "rt_sdf_trace" \
  rt_sdf_trace_cs

# Pass 5B: GPU Particle System (4,096 deterministic HDR embers/ash/motes/sparks)
compile_slang_module "shaders/gpu_particles.slang" "gpu_particles" \
  particle_sim_cs particle_vs particle_fs

# Pass 5/6: Half-Res Hi-Z SSR + Dual-Kawase Bloom + Volumetric God-Rays + Troy Sobotka AgX + RCAS
compile_slang_module "shaders/post_agx_bloom.slang" "post_agx_bloom" \
  ssr_trace_cs bloom_downsample_cs bloom_upsample_cs post_agx_vs post_agx_fs

if [ "$HAS_METAL_CLI" -eq 1 ]; then
  echo "  -> offline .metallib binary archives built for all 8 Wave 6 modules"
else
  echo "  -> Metal MSL emitted (install Xcode MetalToolchain for offline .metallib; runtime MTLBinaryArchive cache active)"
fi
if [ -n "$DXC_BIN" ]; then
  echo "  -> offline DXIL SM 6.6 bytecode built for all 24 entry points ($DXC_BIN)"
else
  echo "  -> HLSL SM 6.6 emitted (install DXC / Windows SDK for offline .dxil)"
fi

ls -lh "$OUT_DIR"
echo "=== Slang 4-target compilation PASSED (8 modules, 24 entry points) ==="
