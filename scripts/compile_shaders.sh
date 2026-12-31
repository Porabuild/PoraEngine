#!/usr/bin/env bash
# Compiles ALL 15 core single-source Khronos Slang shader modules (41 entry points) to ALL 4 GPU targets,
# PLUS the isolated Hardware RT inline RayQuery shader (`shaders/rt_hw_query.slang`) to Vulkan SPIR-V 1.6
# (`-capability spvRayQueryKHR`) and DirectX 12 HLSL/DXIL SM 6.6 (keeping ALL 15 core Lavapipe `.spv` modules
# strictly within `{1, 50, 4427}` and `pcg_scatter.spv` strictly `{1}`!).
# Enforces strict `smoothstep(edge0 < edge1)` discrete-GPU compliance across all shader sources before compiling.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# =============================================================================
# Wave 7 Static Guard: Reject ANY literal inverted `smoothstep(edge0 >= edge1, ...)`
# across `shaders/*.{slang,wgsl}` and `packages/pora_metal/mac/arena_shader_msl.h`.
# Undefined behavior in SPIR-V (GLSL.std.450), Metal MSL, and WebGPU WGSL!
# =============================================================================
check_smoothstep_spec() {
  local failed=0
  local files=(shaders/*.slang shaders/*.wgsl packages/pora_metal/mac/arena_shader_msl.h)
  for f in "${files[@]}"; do
    [ -f "$f" ] || continue
    if ! awk -v fname="$f" '
      BEGIN { in_call = 0; paren = 0; buf = ""; buf_line = 0; errs = 0; }
      function check_call(args, start_line,    i, ch, p, n, a0, a1, v0, v1, num_re) {
        num_re = "^[[:space:]]*[-+]?([0-9]+(\\.[0-9]*)?|\\.[0-9]+)([eE][-+]?[0-9]+)?[fFhH]?[[:space:]]*$"
        p = 0; n = 0; a0 = ""; a1 = ""
        for (i = 1; i <= length(args); i++) {
          ch = substr(args, i, 1)
          if (ch == "(") p++
          else if (ch == ")") p--
          if (ch == "," && p == 0) {
            n++
            if (n >= 2) break
          } else {
            if (n == 0) a0 = a0 ch
            else if (n == 1) a1 = a1 ch
          }
        }
        if (a0 ~ num_re && a1 ~ num_re) {
          gsub(/[[:space:]fFhH]/, "", a0)
          gsub(/[[:space:]fFhH]/, "", a1)
          v0 = a0 + 0.0
          v1 = a1 + 0.0
          if (v0 >= v1) {
            printf("ERROR: inverted smoothstep(%s, %s, ...) UB at %s:%d — edge0 MUST be strictly < edge1!\n", a0, a1, fname, start_line) > "/dev/stderr"
            errs++
          }
        }
      }
      {
        line = $0
        gsub(/\\n"/, " ", line)
        gsub(/"/, " ", line)
        sub(/\/\/.*$/, "", line)
        pos = 1
        L = length(line)
        while (pos <= L) {
          if (!in_call) {
            rest = substr(line, pos)
            idx = index(rest, "smoothstep(")
            if (idx == 0) break
            pos = pos + idx + 10
            in_call = 1
            paren = 1
            buf = ""
            buf_line = NR
          } else {
            ch = substr(line, pos, 1)
            pos++
            if (ch == "(") {
              paren++
              buf = buf ch
            } else if (ch == ")") {
              paren--
              if (paren == 0) {
                check_call(buf, buf_line)
                in_call = 0
                buf = ""
              } else {
                buf = buf ch
              }
            } else {
              buf = buf ch
            }
          }
        }
      }
      END {
        if (errs > 0) exit 1
      }
    ' "$f"; then
      failed=1
    fi
  done
  if [ "$failed" -ne 0 ]; then
    echo "FATAL: smoothstep(edge0 < edge1) spec lint guard FAILED!" >&2
    exit 1
  fi
}

check_smoothstep_spec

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

echo "=== Slang $($SLANGC -version 2>&1) Wave 8 single-source 4-target + isolated HW RT compile ==="

compile_hlsl_entry() {
  local src="$1" ep="$2" out="$OUT_DIR/$3$2" profile="cs_6_6"
  case "$ep" in
    *_vs) profile="vs_6_6" ;;
    *_fs) profile="ps_6_6" ;;
  esac
  "$SLANGC" "$src" -I shaders -target hlsl -profile sm_6_6 -entry "$ep" -o "$out.hlsl"
  if [ -n "$DXC_BIN" ]; then "$DXC_BIN" -T "$profile" -E "$ep" "$out.hlsl" -Fo "$out.dxil"; fi
}

# Every entry point gets a file of its own, `<prefix><entry>`: modules that share the name of an entry need a prefix.
# Four at a time; one that fails stops the build.
compile_hlsl() {
  local src="$1" prefix="$2" ep pid pids=()
  shift 2
  for ep in "$@"; do
    (set -e; compile_hlsl_entry "$src" "$ep" "$prefix") &
    pids+=($!)
    if [ "${#pids[@]}" -eq 4 ]; then
      for pid in "${pids[@]}"; do wait "$pid"; done
      pids=()
    fi
  done
  for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid"; done
}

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
  compile_hlsl "$src" "" "$@"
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
# Re-emit Metal MSL for `arena_pbr` with dedicated high-occupancy `arena_esports_fs` (<= 2.0 ms CompetitiveEsports)
"$SLANGC" "shaders/arena_pbr.slang" -I shaders -target metal \
  -entry sky_vs -entry sky_fs -entry arena_vs -entry arena_fs -entry arena_esports_fs \
  -o "$OUT_DIR/arena_pbr.slang.metal"
if [ "$HAS_METAL_CLI" -eq 1 ]; then
  xcrun -sdk macosx metal -c "$OUT_DIR/arena_pbr.slang.metal" -o "$OUT_DIR/arena_pbr.air"
  xcrun -sdk macosx metallib "$OUT_DIR/arena_pbr.air" -o "$OUT_DIR/arena_pbr.metallib"
  rm -f "$OUT_DIR/arena_pbr.air"
fi
compile_hlsl shaders/arena_pbr.slang "" arena_esports_fs

# Pass 4: 4-Cascade Radiance Cascades GI + 4-Direction Screen-Space GTAO
compile_slang_module "shaders/radiance_cascades_gi.slang" "radiance_cascades_gi" \
  rc_gtao_cs rc_cascade_merge_cs

# Pass 4B (Core): Deterministic Cross-Backend Software SDF Ray-Traced Shadows & Specular Reflections
compile_slang_module "shaders/rt_sdf_trace.slang" "rt_sdf_trace" \
  rt_sdf_trace_cs

# Pass 5B: GPU Particle System (4,096 deterministic HDR embers/ash/motes/sparks)
compile_slang_module "shaders/gpu_particles.slang" "gpu_particles" \
  particle_sim_cs particle_vs particle_fs

# Pass 5/6: Half-Res Hi-Z SSR + Dual-Kawase Bloom + Volumetric God-Rays + Troy Sobotka AgX + RCAS
compile_slang_module "shaders/post_agx_bloom.slang" "post_agx_bloom" \
  ssr_trace_cs bloom_downsample_cs bloom_upsample_cs post_agx_vs post_agx_fs

# Wave 8 Pass N0: Nanite Continuous DAG Cut + Frustum/Cone/Hi-Z Culling + Hybrid SW/HW Split + Pre-Skinning
compile_slang_module "shaders/nanite_cull.slang" "nanite_cull" \
  nanite_cull_cs nanite_skin_verts_cs

# Wave 8 Pass N1: Hybrid Non-Indexed Vertex-Pull HW VisBuffer + 2-Pass 32-Bit Atomic SW Micro-Triangle Raster + Merge
compile_slang_module "shaders/nanite_raster.slang" "nanite_raster" \
  nanite_hw_vis_vs nanite_hw_vis_fs nanite_sw_clear_cs nanite_sw_depth_cs nanite_sw_vis_cs nanite_vis_merge_cs

# Wave 8 Pass N2: Deferred Visibility Buffer Material Shade + Open MIT 8:1 NB-SVT Decoder + RGBA16F Motion Vectors
compile_slang_module "shaders/nanite_shade.slang" "nanite_shade" \
  nanite_material_shade_cs

# Wave 8 Pass N3: Clean-Room MIT Temporal Super Resolution (`TSR`)
compile_slang_module "shaders/nanite_tsr.slang" "nanite_tsr" \
  nanite_tsr_resolve_cs

# Wave 10 Pass N-1: Deterministic GPU PCG Procedural Scatter (fixed-slot 24x24, caps=[1], 3/8 storage bufs)
compile_slang_module "shaders/pcg_scatter.slang" "pcg_scatter" \
  pcg_scatter_cs

# Sprites, panels and text of new games, over the finished picture
compile_slang_module "shaders/scene_rich.slang" "scene_rich" \
  lamp_vs bounce_points_cs occlusion_cs occlusion_blur_cs

compile_hlsl shaders/first_sample.slang "" first_sample_cs

# Ray traced lighting of new games, on Metal and DirectX 12: only GPUs with ray tracing hardware load it
compile_metal() {
  local name="$1" entries=()
  shift
  for e in "$@"; do entries+=(-entry "$e"); done
  "$SLANGC" "shaders/$name.slang" -I shaders -target metal "${entries[@]}" -o "$OUT_DIR/$name.slang.metal"
  if [ "$HAS_METAL_CLI" -eq 1 ]; then
    xcrun -sdk macosx metal -c "$OUT_DIR/$name.slang.metal" -o "$OUT_DIR/$name.air"
    xcrun -sdk macosx metallib "$OUT_DIR/$name.air" -o "$OUT_DIR/$name.metallib"
    rm -f "$OUT_DIR/$name.air"
  fi
}
traced=(noise_cs pose_cs probe_cs trace_cs around_cs mirror_cs remember_cs smooth_cs)
compile_metal scene_traced "${traced[@]}"
compile_hlsl shaders/scene_traced.slang scene_traced. "${traced[@]}"
compile_metal arena_traced arena_vs arena_esports_fs small_vs small_fs small_sky_fs
compile_hlsl shaders/arena_traced.slang arena_traced. arena_vs arena_esports_fs
compile_metal flat_traced flat_vs flat_fs
compile_hlsl shaders/flat_traced.slang flat_traced. flat_vs flat_fs

compile_slang_module "shaders/flat_layer.slang" "flat_layer" \
  flat_vs flat_fs

# Pass 4B (Isolated Hardware RT): Vulkan VK_KHR_ray_query + DX12 DXR 1.1+/1.2 inline RayQuery
# Compiled ONLY to SPIR-V (`-capability spvRayQueryKHR`) and HLSL/DXIL `sm_6_6` — NEVER pollutes core Lavapipe/WebGPU modules!
"$SLANGC" shaders/rt_hw_query.slang -I shaders \
  -target spirv -profile spirv_1_6 -capability spvRayQueryKHR \
  -emit-spirv-directly -fvk-use-entrypoint-name \
  -entry rt_hw_query_cs -o "$OUT_DIR/rt_hw_query.spv"

"$SLANGC" shaders/rt_hw_query.slang -I shaders \
  -target hlsl -profile sm_6_6 \
  -entry rt_hw_query_cs -o "$OUT_DIR/rt_hw_query_cs.hlsl"
if [ -n "$DXC_BIN" ]; then
  "$DXC_BIN" -T cs_6_6 -E rt_hw_query_cs "$OUT_DIR/rt_hw_query_cs.hlsl" -Fo "$OUT_DIR/rt_hw_query_cs.dxil"
fi

# Verify SPIR-V capability isolation when python3 or node is available:
#   - All 8 core modules MUST stay within `{1 (Shader), 50 (StorageImageWriteWithoutFormat), 4427 (DrawParameters)}`
#   - Isolated `rt_hw_query.spv` MUST advertise `4472 (RayQueryKHR)`
verify_spv_caps() {
  if command -v node >/dev/null 2>&1; then
    node -e '
      const fs = require("fs");
      function readCaps(path) {
        const b = fs.readFileSync(path);
        if (b.length < 20 || b.readUInt32LE(0) !== 0x07230203) {
          throw new Error("Invalid SPIR-V magic: " + path);
        }
        const caps = new Set();
        let off = 20;
        while (off + 4 <= b.length) {
          const w = b.readUInt32LE(off);
          const op = w & 0xFFFF;
          const wc = w >>> 16;
          if (wc === 0) break;
          if (op === 17 && wc >= 2 && off + 8 <= b.length) {
            caps.add(b.readUInt32LE(off + 4));
          }
          off += wc * 4;
        }
        return [...caps].sort((a, b) => a - b);
      }
      const allowedCore = new Set([1, 50, 4427]);
      const coreMods = ["mega_geometry","vsm_shadow","hiz_downsample","arena_pbr","radiance_cascades_gi","rt_sdf_trace","gpu_particles","post_agx_bloom","nanite_cull","nanite_raster","nanite_shade","nanite_tsr","pcg_scatter","flat_layer","scene_rich"];
      for (const m of coreMods) {
        const p = "out/shaders/" + m + ".spv";
        const caps = readCaps(p);
        for (const c of caps) {
          if (!allowedCore.has(c)) {
            console.error(`FATAL: core module ${p} leaked forbidden SPIR-V capability ${c} (caps=[${caps.join(",")}])`);
            process.exit(1);
          }
        }
      }
      const pcgCaps = readCaps("out/shaders/pcg_scatter.spv");
      if (pcgCaps.length !== 1 || pcgCaps[0] !== 1) {
        console.error(`FATAL: out/shaders/pcg_scatter.spv must have strictly caps=[1], got [${pcgCaps.join(",")}]`);
        process.exit(1);
      }
      const hwCaps = readCaps("out/shaders/rt_hw_query.spv");
      if (!hwCaps.includes(4472)) {
        console.error(`FATAL: out/shaders/rt_hw_query.spv missing OpCapability RayQueryKHR (4472), got [${hwCaps.join(",")}]`);
        process.exit(1);
      }
      console.log(`  -> SPIR-V capability isolation PASSED (15 core modules <= {1,50,4427}; pcg_scatter.spv caps=[${pcgCaps.join(",")}]; rt_hw_query.spv caps=[${hwCaps.join(",")}])`);
    '
  fi
}
verify_spv_caps

# `sky_hash21` and `ns_hash21` are `precise`. A driver that may rearrange them gives cells that share a corner different
# numbers for it, and noise breaks into facets. Only a real graphics card shows that, the compiled code shows it anywhere:
# no multiplication by a factor of these hashes (127.1, 311.7, 123.34, 456.21) may be `fast`.
verify_exact_hashes() {
  local hlsl code factor='(0x405FC66660000000|0x40737B3340000000|0x405ED5C280000000|0x407C835C20000000)' seen=0
  for hlsl in $(grep -l -E '(127\.09999|123\.33999)' "$OUT_DIR"/*.hlsl); do
    code="$("$DXC_BIN" -dumpbin "${hlsl%.hlsl}.dxil")"
    if grep -q -E "fmul fast .*$factor" <<< "$code"; then
      echo "FATAL: ${hlsl%.hlsl}.dxil lets the driver rearrange a noise hash; it must stay \`precise\`" >&2
      exit 1
    fi
    if grep -q -E "fmul float .*$factor" <<< "$code"; then seen=$((seen + 1)); fi
  done
  if [ "$seen" -lt 3 ]; then
    echo "FATAL: the noise hashes were found in $seen programs instead of 3 or more; update verify_exact_hashes" >&2
    exit 1
  fi
  echo "  -> noise hashes are exact in $seen programs"
}
if [ -n "$DXC_BIN" ]; then verify_exact_hashes; fi

if [ "$HAS_METAL_CLI" -eq 1 ]; then
  echo "  -> offline .metallib binary archives built for all 15 core modules"
else
  echo "  -> Metal MSL emitted (install Xcode MetalToolchain for offline .metallib; runtime MTLBinaryArchive cache active)"
fi
if [ -n "$DXC_BIN" ]; then
  echo "  -> offline DXIL SM 6.6 bytecode built for all 41 entry points incl. pcg_scatter_cs & rt_hw_query_cs ($DXC_BIN)"
else
  echo "  -> HLSL SM 6.6 emitted for all 41 entry points incl. pcg_scatter_cs & rt_hw_query_cs (install DXC / Windows SDK for offline .dxil)"
fi

ls -lh "$OUT_DIR"
echo "=== Slang 4-target + isolated HW RT compilation PASSED (16 modules, 41 entry points) ==="
