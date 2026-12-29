# Pora Engine — Wave 6 Frozen Cross-Backend GPU ABI & Workstream Contract

**Phase 6.0 Freeze** — Single source of truth for **Hardware RT `ray_query` + Deterministic SW SDF Fallback**, **Cross-4-Backend GPU Skeletal Skinning (LBS + Dual-Quaternion)**, **Grazing-Safe Mega Geometry Culling**, **Pure-Blood Skeletal/IK Animation (`pora_anim`)**, and **Native+Browser Co-Op Cross-Play Soak (`pora play`)** across **Metal 4**, **Vulkan 1.4**, **DirectX 12 (SM 6.6)**, and **Browser WebGPU (WGSL)**.

All GPU POD structs are derived directly from Blood (`packages/pora_rhi/rhi.blood`) via `@repr(C, nopad)` + `@derive(Copy, abi.C, abi.Metal, abi.Wgsl, abi.Hlsl)` and emitted by `./out/pora emit-abi shaders` into:
- `shaders/pora_abi_gen.h` (copied byte-identically to `packages/pora_vulkan/linux/pora_abi_gen.h` and `packages/pora_dx12/win/pora_abi_gen.h`)
- `shaders/pora_abi_gen.metal`, `shaders/pora_abi_gen.wgsl`, `shaders/pora_abi_gen.hlsl`
- Mirrored 1:1 with `_Static_assert` checks in `packages/pora_metal/mac/pora_metal.h` and `shaders/pora_common.slang`.

---

## 1. Frozen GPU POD Struct Layout (v6 ABI — 100% Backwards-Compatible with v4/v5)

| Struct | Size (B) | Align (B) | Notes |
| --- | ---: | ---: | --- |
| `FrameUniforms` | **320** | 16 | Unchanged size! `reserved0 = (ssr_strength, godray_sharpen_packed, rt_policy_plus_dt_s, packed_pool_sdf_rt_params)` |
| `DrawInstance` | **64** | 16 | Unchanged size! `metal_emit_flash.w` packs `(bone_offset + 1) << 12 | tag12` (exact 24-bit f32 integer; `< 4096` = unskinned) |
| `PointLightGpu` | **32** | 16 | `pos_radius`, `color_intensity` (`MAX_POINT_LIGHTS = 1024`) |
| `VertexGpu` | **32** | 16 | Unchanged size! Static meshes pay **0 extra bytes** (`pos_u`, `norm_v`) |
| `MeshDescriptorGpu` | **32** | 4 | `first_vertex`, `vertex_count`, `first_index`, `index_count`, `first_cluster`, `cluster_count`, `material_flags`, `pad0` |
| `MeshletClusterGpu` | **64** | 16 | `bound_sphere`, `cone_axis_cutoff`, `lod_parent_sphere`, `index_lod_err` |
| `SvtFeedbackGpu` | **16** | 4 | `asset_id`, `mip_level`, `tile_x`, `tile_y` |
| `ParticleGpu` | **48** | 16 | `pos_age`, `vel_life`, `color_size` (`MAX_GPU_PARTICLES = 4096`) |
| `ParticleEmitterGpu` | **32** | 16 | `pos_radius`, `rate_kind_vel` (`MAX_PARTICLE_EMITTERS = 16`) |
| **`SkinWeightGpu` (NEW)** | **32** | 16 | `j0, j1, j2, j3: u32` (offsets `0..12`), `weights: f32x4` (offset `16`). Side buffer aligned **1:1** with `GpuMeshPool.vertices` |
| **`BoneMatGpu` (NEW)** | **48** | 16 | `row0, row1, row2: f32x4` (affine 3x4 row-major skinning matrix, fits `<= 64B` `Copy` lint rule; `MAX_SKIN_BONES = 4096`, `MAX_BONES_PER_SKELETON = 64`) |
| **`DualQuatGpu` (NEW)** | **32** | 16 | `real: f32x4` `(qx, qy, qz, qw)`, `dual: f32x4` `(dx, dy, dz, dw)` — volume-preserving Dual-Quaternion skeletal blend POD with exact `to_bone_mat()` / `dual_quat_to_bone_mat()` |
| **`SdfOccluderGpu` (NEW)** | **32** | 16 | `center_radius (cx, cy, cz, bound_r)`, `half_extents_kind (hx, hy, hz, kind + mat_hint)` (`MAX_SDF_OCCLUDERS = 128`) |
| **`RenderStats` (UPGRADED)** | **112** | 8 | Wave 5 96B prefix + 4 `u32` RT telemetry fields (`pass_rt_us`, `rt_mode`, `rt_blas_count`, `rt_tlas_instances`); non-`Copy` in Blood (`> 64B` lint law) |

### 1.1 `FrameUniforms.reserved0` Packing (Zero Size Break)
- `reserved0.x`: `ssr_strength` (`[0.0, 1.0]`, default `0.65` in StormDusk, `0.90` in OvercastRain)
- `reserved0.y`: `godray_sharpen_packed = pora_rhi.pack_godray_sharpen(godray_strength, sharpen_strength)`
- **`reserved0.z` (`rt_policy_plus_dt_s = pora_rhi.pack_dt_rt_policy(dt_s, rt_policy)`)**:
  - `dt_s = frac(max(reserved0.z, 0.0))` (clamped `[0.0, 0.5]`; legacy Wave 5 callers passing `1/60` unpack identically as `dt_s = 1/60`, `rt_policy = 0`!)
  - `rt_policy = floor(max(reserved0.z, 0.0))`:
    - `0` (`RT_POLICY_AUTO`): Use **Hardware RT** when supported by GPU (Apple M5 Pro Metal RT `rt_mode=2`, Vulkan `VK_KHR_ray_query` `rt_mode=3`, DXR 1.1 `rt_mode=4`), else **Deterministic SW SDF** (`rt_mode=1`).
    - `1` (`RT_POLICY_FORCE_SW_SDF`): Force **Deterministic Software SDF RT** (`rt_mode=1`) even on hardware-RT GPUs so cross-4-backend parity CI (`verify_webgpu_parity.mjs` / `boxes=[]`) compares bit-consistent SDF lighting & shadows across Metal, Vulkan Lavapipe, DX12 WARP, and Browser WebGPU — while native runs can compare Hardware Metal RT (`RT_POLICY_AUTO` / `2`) vs SDF (`1`)!
    - `2` (`RT_POLICY_FORCE_HW_RT`): Prefer Hardware RT (`rt_mode >= 2`); gracefully falls back to SW SDF (`rt_mode = 1`) on software/paravirtual devices.
    - `3` (`RT_POLICY_OFF`): Disable RT pass (`rt_mode = 0`, `PORA_FLAG_RT_SHADOWS_REFL` unset).
- **`reserved0.w` (`packed_pool_sdf_rt_params = pora_rhi.pack_pool_rt_params(mesh_count, sdf_count, rt_refl_strength)`)**:
  - Exact 24-bit integer packing in IEEE-754 `f32`:
    - bits `0..7` (`0xFF`): `mesh_pool_count` (`0..64`; legacy Wave 5 `mesh_count.to_f32()` unpacks cleanly with `sdf_count=0`, `rt_refl_strength=default 0.72`!)
    - bits `8..15` (`0xFF`): `sdf_occluder_count` (`0..128`)
    - bits `16..23` (`0xFF`): `rt_refl_strength_q` (`0` = default `0.72`, `1..255` = `rq / 255.0`)

### 1.2 Per-Instance Bone Palette Offset Encoding (`DrawInstance.metal_emit_flash.w`)
Zero bloat to `DrawInstance` (remains 64B) and 100% backwards-compatible with every existing static instance (`packed < 4096`):
- Exact 24-bit IEEE-754 integer `uint p = (uint)round(max(inst.metal_emit_flash.w, 0.0))` (uses `round` — NEVER `floor(x + 0.5)`, which corrupts odd integers with bit 23 set where `f32` ULP = `1.0`!):
  - **bits `0..11` (`p & 0xFFFu`)**: existing `mat_class_and_cluster_tag` (`0..4095`, low 4 bits = `svt_asset_id 0..15`, bits `4..11` = `cluster_tag 0..255`). `arena_vs` unpacks `tag12` via `unpack_instance_tag12(...)` before storing into `VSOut.uv_mesh_tag.w` so triangle interpolation never drifts 24-bit values!
  - **bits `12..23` (`(p >> 12u) & 0xFFFu`)**: `skin_slot` (`0` = **unskinned / static mesh**, `1..4095` = **skinned**, with **`bone_base = skin_slot - 1u`** indexing `bone_palettes[bone_base + j]`)
- CPU helpers: `pora_rhi.pack_instance_skin_tag(tag12, bone_offset)`, `unpack_instance_tag12(f)`, `unpack_instance_bone_offset(f)`
- GPU helpers (`shaders/pora_common.slang`): `unpack_instance_tag12(f)` and `unpack_instance_skin_base(f, out uint bone_base)`
- **Identical Shadow + Depth + Main PBR Skinning Law:**
  Because `GpuMeshPool` rebases every mesh's indices into global vertex space and ALL 4 backends execute indexed draws with **`baseVertex == 0`**, `SV_VertexID` (`[[vertex_id]]`, `gl_VertexIndex`, `SV_VertexID`, `@builtin(vertex_index)`) resolves to the **exact same global vertex index** (`0 .. total_vertices - 1`) in VSM shadow, depth prepass, and main PBR passes.
  - Vulkan (`pora_vulkan.c`), DX12 (`pora_dx12.c`), and WebGPU (`web/pora_webgpu.js`) reuse Slang `arena_vs` directly for Pass 2 depth prepass, so both depth prepass and main PBR automatically share the exact `apply_skin_4bones(...)` path from `shaders/pora_common.slang` alongside `vsm_depth_vs` in `shaders/vsm_shadow.slang`.
  - Metal (`pora_metal.m`) currently uses inline MSL `depth_prepass_vs` in `packages/pora_metal/mac/arena_shader_msl.h` (which does not `#include "pora_common.slang"`). WS-6A must either switch Metal `depth_prepass_pso` to Slang `arena_vs` OR mirror `apply_skin_4bones` identically in `arena_shader_msl.h` (`uint vid [[vertex_id]]`, `[[buffer(11)]]`, `[[buffer(12)]]`).
  - All skinned passes check `(flags & PORA_FLAG_GPU_SKINNING) != 0u && unpack_instance_skin_base(inst.metal_emit_flash.w, bone_base)` and index `skin_weights[vid]` + `bone_palettes[min(bone_base + j, MAX_SKIN_BONES - 1u)]`, so animated characters cast **pixel-exact animated VSM shadows and depth prepass silhouettes** while static meshes incur zero skin-buffer reads!

### 1.3 `RenderStats` 112-Byte Layout (`Metal` / `Vulkan` / `DX12`)
Bytes `0..95` are byte-identical to Wave 5 (`gpu_time_us` .. `pass_post_us`).
Bytes `96..111` append 4 `uint32_t` Wave 6 Ray Tracing telemetry fields (`_Static_assert(sizeof == 112)` in C/ObjC, `std.mem.size_of == 112u64` in Blood):
1. `pass_rt_us` (`u32`, offset 96): Hardware/SW RT shadow + reflection pass duration in microseconds.
2. `rt_mode` (`u32`, offset 100):
   - `0` = `RT_MODE_OFF`
   - `1` = `RT_MODE_SW_SDF` (Deterministic Slang software SDF raymarcher — Lavapipe / WARP / WebGPU / Paravirtual Metal / `RT_POLICY_FORCE_SW_SDF`)
   - `2` = `RT_MODE_HW_METAL` (Native Apple Silicon Hardware Metal RT BLAS+TLAS `ray_query`)
   - `3` = `RT_MODE_HW_VULKAN` (Native Vulkan `VK_KHR_acceleration_structure` + `VK_KHR_ray_query`)
   - `4` = `RT_MODE_HW_DXR` (Native DirectX 12 DXR 1.1+ inline `RayQuery`)
3. `rt_blas_count` (`u32`, offset 104): Resident hardware BLAS count (`> 0` when `rt_mode >= 2`, `0` in SW SDF).
4. `rt_tlas_instances` (`u32`, offset 108): Active hardware TLAS instance count (`> 0` when `rt_mode >= 2`, or active SDF occluder count in SW SDF? Strictly hardware TLAS instances: `> 0` when `rt_mode >= 2`, `0` when `rt_mode <= 1`).

### 1.4 `render_flags` Telemetry Bitmask (`PORA_FLAG_*`) & `DiagnosticMode` (`0..10`)

| Bit | Value | Constant | Subsystem |
| --- | ---: | --- | --- |
| 0..9 | `1..512` | `PORA_FLAG_WAVE5_ALL (1023)` | Mega Geom, VSM, ReSTIR, RC GI+AO, HDR Post, SVT Albedo, SVT Normal, GPU Particles, Hi-Z SSR, Cluster Indirect |
| **10** | **`1024`** | **`PORA_FLAG_GPU_SKINNING`** | GPU 4-bone skeletal skinning (`t11` `skin_weights` + `t12` `bone_palettes`) active in VSM, Depth Prepass, and Main PBR |
| **11** | **`2048`** | **`PORA_FLAG_RT_SHADOWS_REFL`** | Pass 4B RT Shadows & Glossy Reflections active (`t10` `rt_shadow_refl_tex`, either SW SDF or HW RT) |
| **12** | **`4096`** | **`PORA_FLAG_HW_RT_ACTIVE`** | Real Hardware Ray Tracing active (`rt_mode >= 2`, `rt_blas_count > 0`, `rt_tlas_instances > 0`) |
| SW All | `4095` | `PORA_FLAG_WAVE6_SW_ALL` | Full Wave 6 pipeline with SW SDF RT fallback (`1023 \| 1024 \| 2048`) |
| HW All | `8191` | `PORA_FLAG_WAVE6_HW_ALL` | Full Wave 6 pipeline with Hardware RT active (`4095 \| 4096`) |

**`DiagnosticMode` (`0..10`):**
`0=beauty`, `1=albedo`, `2=normals`, `3=depth`, `4=lights`, `5=clusters`, `6=vsm`, `7=gi`, `8=ao`, `9=svt`, **`10=rt` (`DiagnosticMode.RtReflections`, key `-` in Metal window & WebGPU UI, `?mode=rt` or `?mode=10`)**.

---

## 2. Frozen Shader Slot Contract (Zero Collisions Across SPIR-V, Metal MSL, WGSL, HLSL)

> **CRITICAL METAL SLOT INVARIANT:** In `pora_metal.m`, vertex stage-in buffer `vd.layouts[10]` uses **`[[buffer(10)]]`**. Slang maps `bN` / `tN`-buffer / `uN`-buffer to Metal `[[buffer(N)]]`, `tN`-texture to Metal `[[texture(N)]]`, `sN` to Metal `[[sampler(N)]]`, and `WTexture2D` `uN` to Metal `[[texture(0)]]` (when `t0` is unused). Therefore **no raster shader may bind a buffer at index `10`**; textures at `t10` (`[[texture(10)]]`) and buffers at `t11`/`t12` (`[[buffer(11)]]`, `[[buffer(12)]]`) have **ZERO collisions** across all 4 targets!

### 2.1 Complete Module-by-Module Set 0 / Space 0 / `@group(0)` Binding Table

| Module | Slot | HLSL Reg | Metal Slot | Resource Type & Name |
| --- | ---: | --- | --- | --- |
| **`mega_geometry.slang`** | `0..9` | `b0,b1,t2,t3,u4,u5,t6,t7,u8,u9` | `buffer(0..9)` | Unchanged Wave 5 (`u`, `cu`, `clusters`, `hiz_depth`, `out_cmds`, `draw_counter`, `mega_lights`, `prev_reservoirs`, `curr_reservoirs`, `cloth_particles`). Metal VBuf = `buffer(10)` |
| **`vsm_shadow.slang`** | `0..4` | `b0,t1,t2,t3,u4` | `buf(0,1,2,4), tex(3)` | Unchanged Wave 5 (`u`, `instances`, `meshes`, `scene_depth`, `vsm_page_flags`). Metal VBuf = `buffer(10)` |
| **`vsm_shadow.slang` (W6)** | **`11`** | **`t11, space0`** | **`buffer(11)`** | **`StructuredBuffer<SkinWeightGpu> skin_weights`** (1:1 with `GpuMeshPool.vertices`) |
| **`vsm_shadow.slang` (W6)** | **`12`** | **`t12, space0`** | **`buffer(12)`** | **`StructuredBuffer<BoneMatGpu> bone_palettes`** (`MAX_SKIN_BONES = 4096`, identity fallback) |
| **`hiz_downsample.slang`** | `0..3` | `b0,t1,u2,u3` | `buf(0,2,3), tex(1)` | Unchanged Wave 5 |
| **`radiance_cascades_gi.slang`** | `0..4` | `b0,t1,t2,t3,u4` | `buf(0,3), tex(1,2,0)` | Unchanged Wave 5 (`u4 gi_ao_out` -> Metal `texture(0)`) |
| **`rt_sdf_trace.slang` (NEW)** | **`0`** | **`b0, space0`** | **`buffer(0)`** | **`ConstantBuffer<FrameUniforms> u`** |
| **`rt_sdf_trace.slang` (NEW)** | **`1`** | **`t1, space0`** | **`texture(1)`** | **`Texture2D<float> scene_depth`** (`1x D32F` primary depth) |
| **`rt_sdf_trace.slang` (NEW)** | **`2`** | **`t2, space0`** | **`texture(2)`** | **`Texture2D<float4> prev_hdr`** (previous-frame HDR radiance for multi-bounce tint; `1x1` black fallback on frame 0) |
| **`rt_sdf_trace.slang` (NEW)** | **`3`** | **`t3, space0`** | **`buffer(3)`** | **`StructuredBuffer<SdfOccluderGpu> sdf_occluders`** (up to `MAX_SDF_OCCLUDERS = 128`) |
| **`rt_sdf_trace.slang` (NEW)** | **`4`** | **`t4, space0`** | **`buffer(4)`** | **`StructuredBuffer<PointLightGpu> lights`** (`MAX_POINT_LIGHTS = 1024`) |
| **`rt_sdf_trace.slang` (NEW)** | **`5`** | **`u5, space0`** | **`texture(0)`** | **`[[vk::image_format("rgba16f")]] WTexture2D<float4> rt_out`** (half-res `RGBA16F`: `rgb = HDR RT reflection`, `a = RT sun shadow vis [0,1]`) |
| **`arena_pbr.slang`** | `0..9` | `b0,t1..t3,s4,t5..t9` | `buf(0,1,2,8), tex(3,5,6,7,9), smp(4)` | Unchanged Wave 5. Metal VBuf = `buffer(10)` |
| **`arena_pbr.slang` (W6)** | **`10`** | **`t10, space0`** | **`texture(10)`** | **`Texture2D<float4> rt_shadow_refl_tex`** (half-res `RGBA16F`; neutral `1x1` fallback `(0, 0, 0, 1)` when RT off) |
| **`arena_pbr.slang` (W6)** | **`11`** | **`t11, space0`** | **`buffer(11)`** | **`StructuredBuffer<SkinWeightGpu> skin_weights`** (1:1 with `GpuMeshPool.vertices`; `1`-elem zero fallback) |
| **`arena_pbr.slang` (W6)** | **`12`** | **`t12, space0`** | **`buffer(12)`** | **`StructuredBuffer<BoneMatGpu> bone_palettes`** (`MAX_SKIN_BONES = 4096`; `1`-elem identity fallback) |
| **`gpu_particles.slang`** | `0..7` | `b0,b1,t2,t3,u4,u5,t6,s7` | `buf(0,1,2,4,5,6), tex(3), smp(7)` | Unchanged Wave 5 |
| **`post_agx_bloom.slang`** | `0..7` | `b0,t1..t3,s4,t5,u6,t7` | `buf(0), tex(1,2,3,5,0,7), smp(4)` | Unchanged Wave 5 (`u6 bloom_out` -> Metal `texture(0)`) |

> **WebGPU Core Limits Verification (`arena_pbr.slang`):** 6 sampled textures (`<= 16`), 5 storage buffers total (`3` vertex + `2` fragment, `<= 8`), 1 sampler (`<= 16`), 1 uniform buffer (`<= 12`), 13 bindings (`<= 1000`). Passes default WebGPU adapter limits with zero feature extensions!

### 2.2 Pass 4B RT Output Contract (`rt_shadow_refl_tex`, Half-Res `RGBA16F`)
Both **Hardware RT** (Apple M5 Pro Metal `metal::raytracing::intersector<triangle_data, instancing>` BLAS/TLAS kernel `rt_hw_trace_cs`, Vulkan `VK_KHR_ray_query`, DX12 DXR 1.1 `RayQuery`) AND **Deterministic Software SDF RT** (`shaders/rt_sdf_trace.slang` `rt_sdf_trace_cs`, `[numthreads(8, 8, 1)]`) write the **exact same `RGBA16F` half-res texture** (`ceil(w/2) x ceil(h/2)`):
- **`rgb`**: Linear HDR glossy reflection radiance (hit surface radiance for geometry hits, or analytical storm-cathedral sky + sun glint radiance on miss — never black off-screen!).
- **`a`**: Ray-traced directional sun shadow visibility in `[0.0, 1.0]` (`1.0` = lit, `0.0` = ray-traced umbra).
- **Neutral 1x1 fallback texel** when `PORA_FLAG_RT_SHADOWS_REFL` is unset: `RGBA16F(0.0, 0.0, 0.0, 1.0)`.
- **Material shading in `arena_fs`**:
  - Combines VSM PCSS + RT shadow visibility cleanly (`min(vsm_vis, lerp(1.0, rt.a, 0.85))` or crisp RT contact umbra) when `(flags & PORA_FLAG_RT_SHADOWS_REFL) != 0u`.
  - Blends `rt.rgb` into `spec_ibl` weighted by physically-based Fresnel `F(NdotV, F0)` and smoothness `(1.0 - roughness)^2 * unpack_rt_refl_strength(u.reserved0.w)` so wet basalt puddles, ceramite armor, tarnished bronze, and obsidian monolith reflect off-screen pillars, braziers, and enemies!
  - In `DiagnosticMode.RtReflections` (`mode == 10`): visualizes `rt_shadow_refl_tex.rgb` + `rt_shadow_refl_tex.a` shadow mask cleanly.

### 2.3 Grazing-Angle Culling Epsilon Strategy (`shaders/mega_geometry.slang`)
To eliminate grazing-angle silhouette cracks, anisotropic-scale cone over-culling, and 1-frame Hi-Z lag false culls (especially on animated/skinned meshes):
1. **Normal-Cone Grazing Epsilon (`PORA_CONE_CULL_EPS = 0.06`, `~3.4°`):**
   - Only cone-cull when `cutoff < 0.92` and `d > radius * 1.15`.
   - Normalize `c.cone_axis_cutoff.xyz` and test `dot(to_c / d, axis_n) >= (cutoff + radius / d + PORA_CONE_CULL_EPS)`.
2. **Conservative Frustum Pad:** `w_pad = clip.w + radius * 2.0` (headroom for limb swing & oblique silhouettes).
3. **Hi-Z Occlusion Grazing Epsilon (`PORA_HIZ_CULL_EPS = 0.0025`):**
   - Test `min_ndc_z > max_tile_d + PORA_HIZ_CULL_EPS` (5x wider safety band than Wave 5's `0.0005`, eliminating oblique depth-precision false culls).
4. **Skinned Instance Cluster Margin:**
   - When building world-space clusters for skinned instances (`unpack_instance_skin_base(...) == true`), inflate `wr *= 1.35` and force `cone_cutoff = 1.0` so joint animation never gets falsely backface-culled.

---

## 3. Frozen Native Backend Upload Hooks & Pure-Blood FFI Law

Added in Phase 6.0 across `pora_metal`, `pora_metal_stub`, `pora_vulkan`, and `pora_dx12` (100% additive, zero breaking changes):
- `upload_skin_weights(weights: [pora_rhi.SkinWeightGpu])`
  -> C: `int32_t pora_<backend>_upload_skin_weights(const SkinWeightGpu *weights, size_t weight_count)`
- `upload_bone_palettes(bones: [pora_rhi.BoneMatGpu])`
  -> C: `int32_t pora_<backend>_upload_bone_palettes(const BoneMatGpu *bones, size_t bone_count)`
- `upload_sdf_occluders(occluders: [pora_rhi.SdfOccluderGpu])`
  -> C: `int32_t pora_<backend>_upload_sdf_occluders(const SdfOccluderGpu *occluders, size_t occluder_count)`

**Pure-Blood Isolation Law (`pora_anim`):**
- New `packages/pora_anim/` (WS-6B) MUST declare `caps: []` with **zero C FFI** (auto-discovered by `workspace.blood`'s `"packages/*"` glob) so it compiles cleanly into the compact `wasm32` cdylib (`<= 256 KB` budget!) and runs under deterministic Blood VM fuzzing (`blood test --tag vm_fuzz --engine vm --fuzz 40`) with `@budget(max_heap_allocs: 0)` on per-tick pose evaluation wrappers.

---

## 4. Frozen CLI Cross-Play & Soak Flags (`pora play`, WS-6C)

`pora play` supports both interactive local/co-op sessions and deterministic headless/captured native-vs-browser cross-play soak gates:

| Flag | Default | Description |
| --- | --- | --- |
| `--room <XXXX-XXXX>` | `""` | Join or create a deterministic co-op room (derives shared `sim_seed = RoomCode.seed()`) |
| `--lobby <ws://...>` | `ws://127.0.0.1:8787` | Lobby WebSocket relay URL (auto-defaulted when `--room` is set) |
| `--coop-script <mode>` | `none` | Deterministic input script (`none`, `circle`, `combat`, `soak`) matching `web/pora_webgpu.js` `getScriptedInput(slot, tick)` bit-for-bit |
| `--coop-ticks <N>` | `0` (unlimited) | Target confirmed co-op simulation ticks (`confirmed_tick >= N`) before freezing confirmed state & exiting cleanly |
| `--capture-out <path.png>` | `""` | Optional PNG capture path rendered from the exact frozen confirmed `CoopState` at tick `N` using the shared co-op camera (enables `uidiff` native Metal vs Browser WebGPU pixel parity in live cross-play!) |
| `--stats-out <path.json>` | `""` | Optional JSON telemetry file written on exit with `{ ok, room_code, slot, local_tick, confirmed_tick, rollbacks, max_rollback_depth, desync_count, checksum_hex, net_tx_packets, net_rx_packets, avg_gpu_us, render_flags, rt_mode }` |

**Canonical Bit-Exact Scripted Co-Op Input Formula (`--coop-script soak|combat`, shared by `pora play` and `web/pora_webgpu.js`):**
- Slot `0`: `a = tick * 0.08`, `mx = cos(a)`, `mz = sin(a)`, `buttons = 2 | ((tick % 40 == 10) ? 1 : 0)`
- Slot `1`: `a = tick * 0.11 + 1.2`, `mx = -sin(a)`, `mz = cos(a)`, `buttons = 2 | ((tick % 55 == 20) ? 1 : 0)`
- Quantized identically through `NetInputFrame.from_analog(tick, mx, mz, buttons, 0.0)` before stepping `RollbackPeer`!

---

## 5. Wave 6 Strictly Disjoint Workstream Ownership Matrix

After Phase 6.0 is verified and committed on `main`, 3 parallel workers run on isolated git worktrees (`wave6/gpu-rt`, `wave6/anim-skin`, `wave6/crossplay-soak`) with **ZERO file collisions**:

| Workstream | Branch | Exclusive Owned Files / Directories |
| --- | --- | --- |
| **WS-6A (Hardware RT `ray_query`, Deterministic SW SDF RT, GPU Skinning Shaders, Grazing-Safe Cull & Native Backends)** | `wave6/gpu-rt` | `shaders/*.slang` (excl. `pora_common.slang`), `scripts/compile_shaders.sh`, `packages/pora_metal/**`, `packages/pora_vulkan/**`, `packages/pora_dx12/**`, `packages/pora_geometry/**`, `packages/pora_gi/**`, `packages/pora_rhi/render_graph.blood`, `packages/pora_rhi/rhi_tests.blood` |
| **WS-6B (Pure-Blood Skeletal Animation, Dual-Quaternion/Matrix Blending, Foot/Look IK, Skinned Character Rigs & VM Fuzz)** | `wave6/anim-skin` | NEW `packages/pora_anim/**` (Pure-Blood `caps: []`), `packages/pora_assets/**`, `packages/pora_scene/**`, `sim_fuzz/**` |
| **WS-6C (Native+Browser Live Cross-Play Soak, `pora play` Soak Flags, WebGPU Wave 6 RT/Skin Parity & Cross-Play Verification)** | `wave6/crossplay-soak` | `packages/pora_net/**`, `packages/pora_net_native/**`, `packages/pora_web/**`, `packages/pora_cli/**`, `web/*`, `scripts/verify_webgpu_parity.mjs`, `scripts/verify_multiplayer_desync.mjs`, NEW `scripts/verify_native_browser_crossplay.mjs` |
| **Phase 6.5 (`@architect-6` Integration & Final Verification)** | `main` (post-merge) | `packages/pora_game_survivors/**`, `scripts/verify_all.sh`, `.github/workflows/ci.yml` |

> **Freeze Rule:** No Wave 6 worker edits `packages/pora_rhi/rhi.blood`, `packages/pora_rhi/gpu_mesh_pool.blood`, `shaders/pora_common.slang`, or `docs/WAVE6_ABI_CONTRACT.md` without an explicit coordinator/architect ABI revision.
