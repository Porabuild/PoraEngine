# Pora Engine — Wave 7 Frozen Cross-OS Windowing, Hardware RT, Competitive Esports, Declarative Levels, NVMe Direct I/O, Open Worlds & Parallel Jobs ABI Contract

**Phase 7.0 Freeze** — Single source of truth for **Shader UB Hardening (`smoothstep` `edge0 < edge1`)**, **Isolated Cross-Vendor Hardware RT (`shaders/rt_hw_query.slang` for Vulkan `VK_KHR_ray_query` & DXR 1.2)**, **Competitive High-FPS Rendering (`RenderQualityPreset`: `UltraAAA` vs `CompetitiveEsports`, `<= 2.0 ms` / `500+ FPS`)**, **Cross-OS Interactive Windowing (macOS AppKit/Metal, Linux `dlopen` Wayland/X11 Vulkan, Windows Win32/DXGI 1.5 `ALLOW_TEARING` DX12)**, **Declarative `LevelSpec v1` & `SunkenCrypt` Second Biome (`level_api.blood`)**, **3 New Streaming MCP Tools (`14 -> 17`)**, **Direct Drive NVMe `.ppak` Streaming & Instant Respawn (`< 0.1 ms`, `pora_io` / `pora_io_native`)**, **16 km × 16 km Large Open Worlds (`pora_world`)**, **Deterministic Multi-Threaded Work-Stealing Jobs (`pora_jobs`)**, and **Strict `<= 256 KB` WASM32 Budget Discipline**.

> **Zero GPU POD Churn Law:** `packages/pora_rhi/rhi.blood` (`FrameUniforms` 320B, `DrawInstance` 64B, `RenderStats` 112B, `SkinWeightGpu` 32B, `BoneMatGpu` 48B, `DualQuatGpu` 32B, `SdfOccluderGpu` 32B) and `shaders/pora_common.slang` remain **100% byte-identical** to `docs/WAVE6_ABI_CONTRACT.md` so 4-backend `boxes=[]` parity (Metal 4, Vulkan 1.4 Lavapipe, DX12 SM 6.6 WARP, Browser WebGPU) is preserved without ABI drift.

---

## 1. Exact Inverted-`smoothstep(edge0 > edge1)` Audit List & Strict `edge0 < edge1` Law

In **SPIR-V (`GLSL.std.450 SmoothStep`)**, **Metal MSL (`metal::smoothstep`)**, and **WebGPU WGSL (`smoothstep`)**, calling `smoothstep(edge0, edge1, x)` with `edge0 >= edge1` is **undefined behavior** (whereas HLSL/DXIL tolerates `edge0 > edge1`).

**Complete audit across all 9 `shaders/*.slang` files + `packages/pora_metal/mac/arena_shader_msl.h` (32 total `smoothstep` calls audited -> exactly 4 inverted UB sites found; 0 in `arena_shader_msl.h`):**

| # | File & Line | Current Inverted Call (`edge0 > edge1` UB) | Exact Wave 7 Replacement (`edge0 < edge1`) |
| ---: | --- | --- | --- |
| 1 | `shaders/arena_pbr.slang:490` | `smoothstep(1.80, 1.75, inp.world_pos.y)` | `(1.0 - smoothstep(1.75, 1.80, inp.world_pos.y))` |
| 2 | `shaders/arena_pbr.slang:491` | `smoothstep(1.29, 1.24, inp.world_pos.y)` | `(1.0 - smoothstep(1.24, 1.29, inp.world_pos.y))` |
| 3 | `shaders/arena_pbr.slang:521` | `smoothstep(1.88, 1.22, inp.world_pos.y)` | `(1.0 - smoothstep(1.22, 1.88, inp.world_pos.y))` |
| 4 | `shaders/rt_sdf_trace.slang:260` | `smoothstep(-0.015, -0.06, R.y)` | `(1.0 - smoothstep(-0.06, -0.015, R.y))` |

**Strict Replacement Rule (Enforced Across All Shaders in WS-7A):**
- Every `smoothstep(edge0, edge1, x)` in every `.slang`, `.metal`, `.wgsl`, and `.hlsl` file MUST satisfy **`edge0 < edge1`** strictly.
- Because the cubic Hermite polynomial satisfies `h(1 - u) = 3(1-u)^2 - 2(1-u)^3 = 1 - (3u^2 - 2u^3) = 1 - h(u)` identically for all `u in [0, 1]`, replacing `smoothstep(hi, lo, x)` with `(1.0 - smoothstep(lo, hi, x))` produces the **exact mathematical curve** with zero UB across SPIR-V, MSL, WGSL, and DXIL, preserving 4-backend `boxes=[]`.
- All remaining 28 `smoothstep` calls across `arena_pbr.slang`, `gpu_particles.slang`, `mega_geometry.slang`, `post_agx_bloom.slang`, `rt_sdf_trace.slang`, and `arena_shader_msl.h` were audited and already satisfy `edge0 < edge1`.

---

## 2. Isolated Hardware RT (`shaders/rt_hw_query.slang`) & Competitive Esports Fast Path (`RenderQualityPreset`)

### 2.1 Strict Lavapipe / WARP Isolation Invariant
- **NEVER** add `RayQuery` or `RaytracingAccelerationStructure` to any of the 8 existing Slang modules (`mega_geometry`, `vsm_shadow`, `hiz_downsample`, `arena_pbr`, `radiance_cascades_gi`, `rt_sdf_trace`, `gpu_particles`, `post_agx_bloom`).
- Those 8 `.spv` binaries MUST remain strictly within core Lavapipe-safe SPIR-V capabilities **`{1 (Shader), 50 (StorageImageWriteWithoutFormat), 4427 (DrawParameters)}`** (`OpCapability RayQueryKHR = 4472` forbidden in core modules!).
- Hardware inline ray tracing lives exclusively in **NEW `shaders/rt_hw_query.slang`** (`entry: rt_hw_query_cs`, `[numthreads(8, 8, 1)]`), compiled ONLY to:
  1. **`out/shaders/rt_hw_query.spv`** (Vulkan 1.4 `VK_KHR_acceleration_structure` + `VK_KHR_ray_query`):
     ```bash
     slangc shaders/rt_hw_query.slang -I shaders \
       -target spirv -profile spirv_1_6 -capability spvRayQueryKHR \
       -emit-spirv-directly -fvk-use-entrypoint-name \
       -entry rt_hw_query_cs -o out/shaders/rt_hw_query.spv
     ```
     Emits SPIR-V capabilities `{1, 50, 4472}` (or `{1, 4472}`). Loaded by `pora_vulkan.c` **ONLY** when the physical device advertises `VK_KHR_acceleration_structure` + `VK_KHR_ray_query` + `VK_KHR_buffer_device_address` + `VK_KHR_deferred_host_operations`, and `rt_policy != RT_POLICY_FORCE_SW_SDF && rt_policy != RT_POLICY_OFF` and `quality_preset == 0`.
  2. **`out/shaders/rt_hw_query_cs.hlsl` -> `out/shaders/rt_hw_query_cs.dxil`** (DirectX 12 DXR 1.1+ / 1.2 inline `RayQuery`):
     ```bash
     slangc shaders/rt_hw_query.slang -I shaders \
       -target hlsl -profile sm_6_6 \
       -entry rt_hw_query_cs -o out/shaders/rt_hw_query_cs.hlsl
     dxc -T cs_6_6 -E rt_hw_query_cs out/shaders/rt_hw_query_cs.hlsl -Fo out/shaders/rt_hw_query_cs.dxil
     ```
     Loaded by `pora_dx12.c` **ONLY** when `D3D12_FEATURE_DATA_D3D12_OPTIONS5.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1` (`warp_fallback == 0`), `rt_policy != RT_POLICY_FORCE_SW_SDF && rt_policy != RT_POLICY_OFF`, and `quality_preset == 0`.
  3. **Not compiled to Metal or WGSL:** Metal continues using native Apple Silicon `rt_hw_trace_cs` (`rt_mode=2`, `render_flags=8191`) in `arena_shader_msl.h`; WebGPU uses `rt_sdf_trace.slang.wgsl` (`rt_mode=1`).

### 2.2 Frozen `shaders/rt_hw_query.slang` Set 0 / Space 0 Binding Table
Preserves slots `0, 1, 2, 4, 5` 1:1 with `shaders/rt_sdf_trace.slang` and writes the identical half-res `RGBA16F` Pass 4B output (`rgb = HDR glossy reflection [0..10]`, `a = RT sun shadow visibility [0..1]`):

| Binding (`vk::binding(N, 0)`) | HLSL Register (`space0`) | Vulkan Descriptor / DX12 Resource | Declaration | Purpose |
| ---: | --- | --- | --- | --- |
| `0` | `b0, space0` | `UNIFORM_BUFFER` / CBV | `ConstantBuffer<FrameUniforms> u` | 320B per-frame uniforms (`invert_mat4_cols` reconstructs `inv_vp` in-shader!) |
| `1` | `t1, space0` | `SAMPLED_IMAGE` / SRV | `Texture2D<float> scene_depth` | Full-res `1x D32F` primary depth buffer |
| `2` | `t2, space0` | `SAMPLED_IMAGE` / SRV | `Texture2D<float4> prev_hdr` | Previous-frame HDR radiance (`1x1` black fallback on frame 0) |
| **`3`** | **`t3, space0`** | **`ACCELERATION_STRUCTURE_KHR` / SRV** | **`RaytracingAccelerationStructure tlas`** | **Hardware TLAS over per-mesh BLASes (`mask 0x2` skips floor for sun shadow rays; `mask 0x3` hits all geometry for reflection rays)** |
| `4` | `t4, space0` | `STORAGE_BUFFER` / SRV | `StructuredBuffer<PointLightGpu> lights` | Active point lights (`MAX_POINT_LIGHTS = 1024`) |
| `5` | `u5, space0` | `STORAGE_IMAGE (rgba16f)` / UAV | `[[vk::image_format("rgba16f")]] WTexture2D<float4> rt_out` | Half-res `RGBA16F` output -> `arena_pbr.slang` `t10` (`rt_shadow_refl_tex`) |
| `6` | `t6, space0` | `STORAGE_BUFFER` / SRV | `StructuredBuffer<DrawInstance> instances` | Active frame `DrawInstance` buffer (64B POD) |
| `7` | `t7, space0` | `STORAGE_BUFFER` / SRV | `StructuredBuffer<VertexGpu> vertices` | Unified `GpuMeshPool` vertices (32B POD) for smooth barycentric normals |
| `8` | `t8, space0` | `STORAGE_BUFFER` / SRV | `StructuredBuffer<uint> indices` | Unified `GpuMeshPool` global triangle indices |
| `9` | `t9, space0` | `STORAGE_BUFFER` / SRV | `StructuredBuffer<MeshDescriptorGpu> meshes` | Unified `GpuMeshPool` mesh descriptors (32B POD) |
| `10` | `t10, space0` | `STORAGE_BUFFER` / SRV | `StructuredBuffer<uint> tlas_inst_map` | Maps `CommittedInstanceID()` (`0..rt_tlas_instances-1`) -> `instances[]` index |

### 2.3 Hardware RT vs Lavapipe/WARP vs Competitive Esports Telemetry Contract

| Backend & Mode | `rt_mode` | `render_flags` | `rt_blas_count` | `rt_tlas_instances` | Notes / Parity Guarantee |
| --- | ---: | ---: | ---: | ---: | --- |
| Metal 4 Apple Silicon HW RT (`UltraAAA`, `RT_POLICY_AUTO`) | `2` | `8191` | `20` | `> 0` | Native Metal `intersection_query` |
| Vulkan 1.4 HW RT (`UltraAAA`, `VK_KHR_ray_query`) | **`3`** | **`8191`** | **`mesh_count`** | **`> 0`** | `out/shaders/rt_hw_query.spv` |
| DX12 DXR 1.1+/1.2 HW RT (`UltraAAA`, `RT_POLICY_AUTO`) | **`4`** | **`8191`** | **`mesh_count`** | **`> 0`** | `out/shaders/rt_hw_query_cs.dxil` |
| Lavapipe / WARP / WebGPU / `PORA_RT_POLICY=sw_sdf` (`UltraAAA`) | `1` | `4095` | `0` | `0` | **Deterministic SW SDF (`boxes=[]` across all 4 backends!)** |
| **Competitive Esports (`RenderQualityPreset.CompetitiveEsports = 1`)** | **`0`** | **`bit 13 (8192) \| active`** | **`0`** | **`0`** | **Ultra-low-latency fast path targeting `<= 2.0 ms` (`500+ FPS`) at 1080p on M5 Pro, `0` PSO compiles** |

### 2.4 `RenderQualityPreset` Zero-ABI-Break Packing (`FrameUniforms.reserved0.z`)
- Frozen in `packages/pora_scene/level_api.blood` (`UltraAAA = 0`, `CompetitiveEsports = 1`, `PORA_FLAG_COMPETITIVE_ESPORTS = 8192u32`), keeping `packages/pora_rhi/rhi.blood` (320B `FrameUniforms`) 100% untouched:
  - `z_int = floor(max(reserved0.z, 0.0))`:
    - **bits `0..1` (`z_int & 3u`)**: `rt_policy` (`0..3`, unchanged!)
    - **bit `2` (`(z_int >> 2u) & 1u`)**: `quality_preset` (`0 = UltraAAA`, `1 = CompetitiveEsports`)
  - Fractional part `frac(max(reserved0.z, 0.0))`: `dt_s` (`[0.0, 0.5]`, unchanged!)
  - When `quality_preset == 0` (`UltraAAA`), `reserved0.z` is **bit-for-bit identical** to Wave 6!
  - Optional env override when `quality_preset == 0`: `PORA_QUALITY=esports|competitive` forces `CompetitiveEsports` (`1`).
- **WS-7A `CompetitiveEsports` Fast Path Pass Schedule (Metal 4 / Vulkan / DX12):**
  - **Keep:** Pass 0 `mega_cull_cs`, Pass 1 cached VSM shadow depth (`vsm_depth_vs`), Pass 3 primary PBR (`sky_vs/fs` + `arena_vs/fs` with GPU skinning & SVT albedo/normal, single-sample / low-overhead MSAA), direct AgX + crisp RCAS sharpen blit (zero bloom mips, zero god-rays).
  - **Skip:** Pass 2B Hi-Z downsample, Pass 3 ReSTIR DI temporal/spatial reservoirs, Pass 4 Radiance Cascades GI + GTAO, Pass 4B HW/SW RT (`rt_mode = 0`, `pass_rt_us = 0`), Pass 5B GPU particles, Pass 5 Hi-Z SSR + 5-mip Dual-Kawase Bloom + Volumetric God-Rays.
  - **Result:** Sets `PORA_FLAG_COMPETITIVE_ESPORTS` (`8192u`) alongside active pass flags, guarantees `0` runtime PSO compiles on preset toggle, and targets **`<= 2.0 ms` (`500+ FPS`) GPU frame time at 1080p on Apple M5 Pro**.

---

## 3. Cross-OS Interactive Windowing FFI Contract (`pora play`)

Frozen across `pora_metal`, `pora_vulkan`, and `pora_dx12` with **byte-identical 32-byte `WindowInput`** (`_Static_assert(sizeof == 32)` in C/ObjC, `std.mem.size_of == 32u64` in Blood):

```c
typedef struct {
    float move_x;              // [-1, 1] A/D or Left/Right
    float move_z;              // [-1, 1] W/S or Up/Down
    uint32_t dash;             // Space bar
    uint32_t diag_mode;        // 0..10 mapped to keys 1-9, 0, -
    uint32_t reload_requested; // R key (edge-triggered)
    uint32_t quit_requested;   // Esc or WM_CLOSE / window close button
    uint32_t width;            // Current drawable width in physical pixels
    uint32_t height;           // Current drawable height in physical pixels
} Pora<Backend>WindowInput;    // Exact 32 bytes
```

### 3.1 Frozen C FFI Signatures & Linear Blood Wrappers
- **Flags (`flags` bitmask):**
  - `bit 0` (`1u`): `WIN_FLAG_ACTIVATE` (bring OS window to foreground; unset for automated timed runs)
  - `bit 1` (`2u`): `WIN_FLAG_HEADLESS_OK` (seamlessly fall back to offscreen headless presentation on CI runners without a display server!)
  - `bit 2` (`4u`): `WIN_FLAG_VRR_TEARING` (request low-latency VRR / `MAILBOX`/`IMMEDIATE` on Vulkan, `DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING` on DX12)
- **Window Backend Kind (`win_backend_kind(handle) -> u32`):**
  - `0 = none`, `1 = metal_appkit`, `2 = wayland`, `3 = x11`, `4 = vulkan_headless`, `5 = win32_dxgi_vrr`, `6 = dx12_headless`
- **C Symbols (identical pattern across `pora_vulkan_*` and `pora_dx12_*`):**
  - `uint64_t pora_<backend>_win_open(uint32_t width, uint32_t height, const char *title, const char *shader_dir, uint32_t flags);`
    (`shader_dir == NULL || shader_dir[0] == '\0'` defaults to `"out/shaders"`, overridable by `PORA_SHADER_DIR`)
  - `int32_t pora_<backend>_win_poll(uint64_t win_handle, Pora<Backend>WindowInput *out_input);`
  - `int32_t pora_<backend>_win_present(uint64_t win_handle, const FrameUniforms *uniforms, const DrawInstance *instances, size_t instance_count, const PointLightGpu *lights, size_t light_count, Pora<Backend>RenderStats *out_stats);`
  - `void pora_<backend>_win_close(uint64_t win_handle);`
  - `uint32_t pora_<backend>_win_backend_kind(uint64_t win_handle);`
- **Linear Blood Wrappers:** `pora_vulkan.VulkanWindow` and `pora_dx12.Dx12Window` mirror `pora_metal.MetalWindow` (`open`, `open_with_shaders`, `poll`, `present`, `backend_kind`, `backend_name`, `close`).

### 3.2 Linux X11/Wayland (`dlopen`, Zero New Apt/Link Deps) Contract (WS-7A)
- **ZERO new `apt` packages or `package.blood` link libraries:** `packages/pora_vulkan/package.blood` keeps `libs: ["vulkan", "m"]` (on glibc >= 2.34 / Ubuntu 24.04, `dlopen`/`dlsym`/`dlclose` are in `libc` via `<dlfcn.h>`).
- **Runtime Windowing Resolution Order in `pora_vulkan_win_open`:**
  1. If `PORA_HEADLESS=1` or neither `WAYLAND_DISPLAY` nor `DISPLAY` is set -> open **Headless CI Fallback** (`PORA_VK_WIN_BACKEND_HEADLESS = 4`) when `(flags & PORA_VK_WIN_FLAG_HEADLESS_OK) != 0` (renders frames via persistent Vulkan 1.4 9-pass offscreen targets and fills all `PoraVulkanRenderStats` fields!).
  2. Else if `WAYLAND_DISPLAY` is set -> `dlopen("libwayland-client.so.0")` + `vkGetInstanceProcAddr(inst, "vkCreateWaylandSurfaceKHR")` (`VK_KHR_surface` + `VK_KHR_wayland_surface`) -> `PORA_VK_WIN_BACKEND_WAYLAND = 2`.
  3. Else if `DISPLAY` is set -> `dlopen("libX11.so.6")` + `vkGetInstanceProcAddr(inst, "vkCreateXlibSurfaceKHR")` (`VK_KHR_surface` + `VK_KHR_xlib_surface`) -> `PORA_VK_WIN_BACKEND_X11 = 3`.
  4. If `dlopen` or swapchain creation fails and `(flags & PORA_VK_WIN_FLAG_HEADLESS_OK) != 0` -> fall back seamlessly to `PORA_VK_WIN_BACKEND_HEADLESS = 4`.
- **Swapchain Present Mode Priority:** `VK_PRESENT_MODE_MAILBOX_KHR` -> `VK_PRESENT_MODE_IMMEDIATE_KHR` (if `VRR_TEARING`) -> `VK_PRESENT_MODE_FIFO_KHR`.

### 3.3 Windows Win32 + DXGI 1.5 `ALLOW_TEARING` VRR Contract (WS-7A)
- **ZERO new link libraries:** `packages/pora_dx12/package.blood` already links `libs: ["d3d12", "dxgi", "dxguid", "user32"]`.
- **Runtime Windowing Resolution Order in `pora_dx12_win_open`:**
  1. If `PORA_HEADLESS=1` -> open **Headless CI Fallback** (`PORA_DX_WIN_BACKEND_HEADLESS = 6`) when `(flags & PORA_DX_WIN_FLAG_HEADLESS_OK) != 0`.
  2. Create Win32 window (`RegisterClassExW`, `CreateWindowExW`) + DXGI 1.5 `IDXGISwapChain3` (`DXGI_SWAP_EFFECT_FLIP_DISCARD`, `BufferCount = 3`, `DXGI_FORMAT_R8G8B8A8_UNORM`).
  3. Query `IDXGIFactory5::CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING)`. When supported and `(flags & PORA_DX_WIN_FLAG_VRR_TEARING) != 0`, set `DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING` and present via `Present(0, DXGI_PRESENT_ALLOW_TEARING)` (`Present(1, 0)` otherwise) -> `PORA_DX_WIN_BACKEND_WIN32_VRR = 5`.
  4. On headless Windows CI where swapchain/HWND creation is unavailable and `(flags & PORA_DX_WIN_FLAG_HEADLESS_OK) != 0` -> fall back seamlessly to `PORA_DX_WIN_BACKEND_HEADLESS = 6` (executes 9-pass DX12 WARP/HW offscreen pipeline and populates all `PoraDx12RenderStats` telemetry).

---

## 4. Declarative Levels, Second Biome, 17-Tool MCP, NVMe Direct I/O, 256 km² Open Worlds, Parallel Jobs & WASM32 Budget

### 4.1 Frozen Pure-Blood Types (`packages/pora_scene/level_api.blood`, `caps: []`)
- **`BiomeKind`** (`Copy`): `EdayCourtyard = 0` (`"eday_courtyard"`), `SunkenCrypt = 1` (`"sunken_crypt"`), with `to_u32`, `from_u32`, `name`, `from_name`, `display_name`, `default_weather`, `default_arena_half_m`.
- **`RenderQualityPreset`** (`Copy`): `UltraAAA = 0` (`"ultra_aaa"`), `CompetitiveEsports = 1` (`"competitive_esports"`), with `to_u32`, `from_u32`, `name`, `from_name`, `display_name`, `target_gpu_budget_us`, `pack_dt_rt_quality`, `unpack_quality_preset`, `unpack_rt_policy_v7`, `apply_quality_to_uniforms`.
- **`PrefabKind`** (`Copy`, 11 variants):
  `FlutedColumn` (0), `GothicArch` (1), `OrnateBrazier` (2), `CoverWall` (3), `BannerStandard` (4), `RunicObelisk` (5), `CryptLantern` (6), `PerimeterBattlement` (7), `SkylineSpire` (8), `BlightSwarm` (9), `MagmaBrute` (10), with `to_u32`, `from_u32`, `name`, `from_name`, `default_mesh_id`, `default_scene_mesh_kind`, `default_scale`, `default_material`, `default_light`, `is_enemy`, `is_solid_prop`, `is_destructible_cover`, `is_skyline`.
- **`PrefabPlacement`** (`56B <= 64B` `Copy`): `(x, y, z, yaw_deg, scale_x/y/z, light_r/g/b/intensity/radius, tag_id, flags, material_override, kind)`.
- **`LevelSpec`**: Pure-Blood level IR (`version = 1`, `name`, `biome`, `weather`, `seed`, `arena_half_m`, `hero_spawn_x/z`, `initial_enemies`, `placements: Vec<PrefabPlacement>`).
- **`LevelSpawnResult`** (`<= 64B` `Copy`): `{ ok, status: LevelSpawnStatus, kind, placement_index, entity_id, world_x, world_y, world_z, yaw_deg, collider_radius, overlap_depth_m, is_enemy, snapped_to_ground }`.
- **`LevelSummary`** (`<= 64B` `Copy`): `{ biome, weather, seed, arena_half_m, hero_spawn_x/z, prop_count, solid_prop_count, cover_count, light_count, skyline_count, enemy_spawn_count, lint_finding_count, reachable_landmarks, total_landmarks, lint_passed }`.

### 4.2 `LevelSpec v1` Declarative JSON Schema & Second Biome (`SunkenCrypt`)
```json
{
  "version": 1,
  "name": "sunken_crypt_default",
  "biome": "sunken_crypt",
  "weather": "overcast_rain",
  "seed": 3980878374,
  "arena_half_m": 19.4,
  "hero_spawn": [0.0, 5.4],
  "initial_enemies": 260,
  "placements": [
    {
      "kind": "crypt_lantern",
      "x": -7.5,
      "y": 0.0,
      "z": -7.5,
      "yaw_deg": 45.0,
      "scale": [0.85, 2.25, 0.85],
      "material": "aether_shard",
      "solid": true,
      "destructible": false,
      "snap_ground": true,
      "tag_id": 101,
      "light": { "color": [0.14, 0.96, 0.72], "intensity": 18.0, "radius": 14.0 }
    }
  ]
}
```
- **Validation (`level_loader.blood`, WS-7B):** `version` must be `1` (omitted -> `1`); `biome` defaults `"eday_courtyard"`; `weather` defaults to `biome.default_weather()`; `placements.len() <= MAX_LEVEL_PREFABS (256)`; unknown `biome`/`kind`, non-finite floats, or out-of-bounds positions return structured errors. Every loaded level runs `SceneBuilder.resolve()` + `lint_scene(scene, 64, 0.50)`.
- **Two Frozen Biomes:**
  1. **`eday_courtyard` (`BiomeKind.EdayCourtyard = 0`):** Unchanged canonical E-Day Ruined Cathedral-Fortress Courtyard (`StormDusk`, warm orange braziers, wet basalt cobbles, 12 colonnade pillars, 8 cover walls, 4 cardinal Gothic arches, 12 perimeter battlements, 16 skyline spires). Preserves 4-backend `boxes=[]` bit-for-bit!
  2. **`sunken_crypt` (`BiomeKind.SunkenCrypt = 1`, `packages/pora_scene/sunken_crypt.blood`):** Flooded subterranean Gothic catacomb arena (`OvercastRain` high-wetness reflections, mossy flooded flagstone floor, octagonal crypt nave columns, 6 fractured sarcophagus/tomb cover walls, 8 bioluminescent jade-teal `CryptLantern`s, central jade conduit dais, 4 crypt arches, 12 vaulted outer crypt buttresses, 16 cavern monolith spires, 4/4 reachable landmarks, **0 overlaps, 0 floating props**). Reuses existing 20-mesh `GpuMeshPool` + new Sunken Crypt OpenPBR material overrides in `materials_openpbr.blood` (zero GPU buffer churn).

### 4.3 Three New Streaming MCP Tools (`14 -> 17` Total in `packages/pora_cli/mcp.blood`, WS-7C)

| Tool | Required / Optional Input Schema | Structured JSON Response |
| --- | --- | --- |
| **`pora_load_level`** | `{ biome?: "eday_courtyard"\|"sunken_crypt", level_path?: string, level_json?: object\|string, weather?: string, seed?: integer, render_preview?: boolean, out_path?: string, width?: integer, height?: integer, mode?: string, backend?: string }` | `{ ok, version, biome, weather, seed, summary: { prop_count, solid_prop_count, cover_count, light_count, skyline_count, enemy_spawn_count, lint_passed, lint_finding_count, reachable_landmarks, total_landmarks }, lint: { passed, findings }, out_path? }` |
| **`pora_spawn_prefab`** | `{ kind: PrefabKind (required), x: number (required), z: number (required), y?: number, yaw_deg?: number, scale?: [number,number,number], material?: string, light?: { color:[r,g,b], intensity, radius }\|false, snap_ground?: boolean, allow_overlap?: boolean, tag_id?: integer, render_preview?: boolean, out_path?: string, width?: integer, height?: integer, mode?: string, backend?: string }` | `{ ok, status, kind, placement_index, entity_id, world_x, world_y, world_z, yaw_deg, collider_radius, overlap_depth_m, is_enemy, snapped_to_ground, prop_count, enemy_count, out_path? }` |
| **`pora_export_scene`** | `{ out_path?: string, include_base_props?: boolean }` | `{ ok, version: 1, biome, weather, seed, out_path?, summary: { ... }, level_spec: { version: 1, name, biome, weather, seed, arena_half_m, hero_spawn, initial_enemies, placements: [...] } }` |

**CLI Flags (WS-7C, `packages/pora_cli/{main,play}.blood`):**
- `pora render ... [--biome eday_courtyard|sunken_crypt] [--level path.json] [--quality ultra_aaa|competitive_esports]`
- `pora play ... [--backend auto|metal|vulkan|dx12] [--biome eday_courtyard|sunken_crypt] [--level path.json] [--quality ultra_aaa|competitive_esports]`

### 4.4 Direct Drive NVMe Asset Streaming, Instant Respawn (`< 0.1 ms`), & Instant Level Switch (`pora_io` + `pora_io_native`, WS-7D)
- **`packages/pora_io` (`caps: []` Pure Blood, WASM32 & VM-fuzz safe, auto-discovered by `workspace.blood`):**
  - **4096-byte NVMe Page-Aligned `.ppak` Zero-Seek Pack Format:**
    - 64-byte header (`magic = 0x4B415050` `"PPAK"`, `version = 1`, `page_size = 4096`, `entry_count`, `dir_offset`, `data_offset`, `toc_fnv64`).
    - O(1) FNV-1a 64-bit asset-ID hash directory (64B entries: `asset_hash_u64`, `aligned_offset_u64`, `stored_bytes_u32`, `raw_bytes_u32`, `codec_u16` (`0 = Raw`, `1 = Lz4Block`), `flags_u16`, `payload_fnv64`).
    - Pure-Blood LZ4 block encoder/decoder (`caps: []`, zero heap allocs into caller buffer) + deterministic verification tests.
  - **Zero-Alloc Async Streaming Queue (`IoRequestQueue`):** fixed-capacity ring of pending/in-flight/completed asset reads (`@budget(max_heap_allocs: 0)` on submit/poll).
  - **`RespawnSnapshot` Instant Checkpoint Ring:** captures compact deterministic arena/player/wave/enemy/cover/seed checkpoint slots in fixed pre-allocated storage so death respawn restores live state in **`< 0.1 ms` (`< 100 us`)** with **0 level reloads, 0 PSO compiles, 0 GPU reallocs, and 0 heap allocations**! Also supports instant pre-warmed biome/level switching (`0` stutter, `0` PSO compiles).
- **`packages/pora_io_native` (`allow_ffi: true`, STRICTLY NATIVE-ONLY — NEVER imported by `pora_web`!):**
  - 100% open-source MIT / OS-native direct NVMe async I/O (zero proprietary SDKs, zero new `apt`/link dependencies!):
    - **macOS:** `MTLIOCommandQueue` (`Metal.framework`) + `fcntl(fd, F_NOCACHE, 1)` page-aligned `pread` / `mmap` zero-copy NVMe read path.
    - **Linux:** `O_DIRECT` + native kernel **`io_uring`** via raw Linux syscalls (`__NR_io_uring_setup`, `__NR_io_uring_enter`, `__NR_io_uring_register` — zero `liburing-dev` apt dependency!) with automatic `O_DIRECT` / `pread` fallback when container seccomp filters `io_uring`.
    - **Windows:** `CreateFileW(..., FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)` asynchronous overlapped DMA (`kernel32` only; optional runtime `LoadLibraryW(L"dstorage.dll")` DirectStorage hook if user supplies Microsoft DirectStorage runtime).

### 4.5 Huge Open Worlds (`16 km × 16 km` = `256 km²`, `100,000+` Props, `< 0.5 ms` CPU, Zero Stutters — `packages/pora_world`, WS-7D)
- **Pure Blood (`caps: []`, WASM32 & VM-fuzz safe, auto-discovered by `workspace.blood`):**
  - **64-bit Large World Coordinates (`WorldCoord64` & `WorldOrigin`):**
    - Represents absolute world positions via `(sector_x: i32, sector_y: i32, sector_z: i32, local_x: f32, local_y: f32, local_z: f32)` (with `SECTOR_SIZE_M = 256.0f32` and exact `f64` conversion helpers).
    - Automatic camera-relative **Origin Rebasing (`WorldOrigin.update_for_camera`)** shifts floating origin whenever camera drifts `>= 128.0 m` from origin, keeping GPU `f32` render coordinates strictly within `[-256m, +256m]` with **zero floating-point jitter `50+ km` from world origin**!
  - **Hierarchical World Partition Grid + 4-Ring HLOD Streaming (`WorldPartition`):**
    - `64 × 64` top-level `256 m` cells covering **`16,384 m × 16,384 m` (`256 km²`)** with deterministic procedural/baked prop indexing (`100,000+` props across the full world).
    - 4 deterministic HLOD distance rings:
      - **`Near`** (`0 .. 128 m`): Full LOD0 props + physics/colliders
      - **`Mid`** (`128 .. 384 m`): LOD1 cluster geometry
      - **`Far`** (`384 .. 2,048 m`): HLOD2 merged cell proxies
      - **`Horizon`** (`2,048 .. 16,384 m`): HLOD3 distant landmarks / mountain spires
    - **Predictive Velocity Prefetch + Bounded Stutter Budget:** projects camera velocity lookahead (`t_lookahead = 1.5 s`) and strictly caps streaming transitions to **`<= 1 cell load + <= 1 cell unload per frame`**.
    - **Performance & Memory Gate:** traversing `100,000+` open-world props across `16 km × 16 km` executes frustum/HLOD query + cell streaming update in **`< 0.5 ms` CPU** with **`@budget(max_heap_allocs: 0)`** and **zero stutters**.

### 4.6 Multi-Threaded Work-Stealing Parallel Job System (`packages/pora_jobs`, WS-7D)
- **Thin MIT C23 Runtime (`allow_ffi: true`, STRICTLY NATIVE-ONLY — NEVER imported by `pora_web`!):**
  - OS-native threads: POSIX `pthread` on macOS/Linux (zero extra link libs on glibc 2.34+ / macOS), Win32 `CreateThread` / `SRWLOCK` / `CONDITION_VARIABLE` on Windows (`kernel32` only).
  - **Concurrency Safety Law:** defaults worker thread count to **`min(hw_cores, 4)`** (overridable via `PORA_THREADS=1..16` env var) so CI and side-by-side agent worktrees NEVER saturate CPU cores or trigger swap!
  - **Deterministic `parallel_for` API:**
    - `pora_jobs_parallel_for(uint32_t item_count, uint32_t grain_size, void (*fn)(uint32_t start, uint32_t end, uint32_t worker_id, void *ctx), void *ctx)` + Pure-Blood deterministic chunked range helpers (`parallel_chunks`, worker pool init/shutdown/telemetry).
    - Chase-Lev work-stealing deques per worker + deterministic index-range partitioning (every output index `i` is written exclusively by one range -> zero race conditions, **100% bit-identical output & multiplayer checksums** vs single-threaded execution!).
    - Verified in unit/bench tests across skeletal animation/IK batch evaluation, open-world broadphase/HLOD culling, and instance extraction, proving genuine multi-core speedup (`threads = min(hw_cores, 4)` vs `1` thread) AND bit-for-bit identical output hash!

### 4.7 Strict WASM32 Binary Budget Law (`<= 256 KB` on BOTH macOS AND Linux CI)
Current Wave 6 `web/pora_web.wasm` size: **`246,019 B`** (~240.3 KB) on macOS, **`252,171 B`** (~246.3 KB) on Linux CI (hard CI cap: **`262,144 B` / 256 KB** -> `~9.9 KB` headroom on Linux!).

1. **NEVER import native-FFI packages (`pora_io_native`, `pora_jobs`) or `level_loader.blood` JSON parsing/formatting into `pora_web` or `pora_game_survivors`!**
   - `pora_io_native` and `pora_jobs` are strictly native-only (`allow_ffi: true`, used by `pora_cli` / native benches).
   - `level_loader.blood` (`std.json` parse + export) is imported ONLY by `pora_cli` and `pora_scene` tests; `--release --opt z --lto full` dead-code-eliminates it from `web/pora_web.wasm`.
2. **Numeric-only biome hook in `pora_web` & `sunken_crypt.blood`:**
   - Expose biome switching in `pora_web` via a single compact numeric selector (`0 = EdayCourtyard`, `1 = SunkenCrypt`, e.g. `pora_web_set_biome(handle: u64, biome_id: u32) -> u32`), passing `BiomeKind.from_u32(biome_id)` with zero string tables or JSON formatting.
   - Target `web/pora_web.wasm <= 254,000 B` on Linux CI (`<= 248,000 B` on macOS) so CI retains `>= 8 KB` safety margin.

---

## 5. Wave 7 Strictly Disjoint 4-Workstream File Ownership Matrix

After Phase 7.0 is verified and committed on `main`, **4 parallel workers** execute in isolated `wave7/*` git worktrees with **ZERO file collisions**:

| Workstream | Branch | Exclusive Owned Files / Directories |
| --- | --- | --- |
| **WS-7A (Shader UB Fixes, Vulkan `VK_KHR_ray_query` + DXR 1.2 `rt_hw_query.slang`, `CompetitiveEsports <= 2.0 ms` Fast Path, Linux Wayland/X11 `dlopen` & Windows Win32/DXGI 1.5 VRR Windowing)** | `wave7/gpu-rt-win` | `shaders/*.slang` (incl. NEW `shaders/rt_hw_query.slang`; excl. frozen `shaders/pora_common.slang`), `scripts/compile_shaders.sh`, `packages/pora_metal/**`, `packages/pora_vulkan/**`, `packages/pora_dx12/**`, `packages/pora_rhi/render_graph.blood`, `packages/pora_rhi/rhi_tests.blood` |
| **WS-7B (Declarative `LevelSpec v1` Loader, `SunkenCrypt` Second Biome, Crypt OpenPBR Materials & VM Fuzz)** | `wave7/level-biome` | `packages/pora_scene/**` (excl. frozen `level_api.blood` unless strictly additive; owns NEW `level_loader.blood`, NEW `sunken_crypt.blood`, `materials_openpbr.blood`, `arena_architecture.blood`, `scene_tests.blood`), `packages/pora_assets/**`, `sim_fuzz/**` |
| **WS-7C (3 New Streaming MCP Tools `14 -> 17`, Cross-OS `pora play` + `--biome` + `--quality` CLI Wiring, Compact WASM32 Biome Switch & WebGPU UI)** | `wave7/mcp-web-7` | `packages/pora_cli/**`, `packages/pora_web/**`, `web/*`, `scripts/verify_webgpu_parity.mjs` |
| **WS-7D (Direct Drive NVMe `.ppak` & Instant `< 0.1 ms` Respawn, 16 km × 16 km `256 km²` Open Worlds + 4-Ring HLOD, & Multi-Threaded Work-Stealing Parallel Job System)** | `wave7/nvme-world-jobs` | NEW `packages/pora_io/**` (Pure-Blood `caps: []`), NEW `packages/pora_io_native/**` (`allow_ffi: true`, native-only), NEW `packages/pora_world/**` (Pure-Blood `caps: []`), NEW `packages/pora_jobs/**` (`allow_ffi: true`, native-only) |
| **Phase 7.5 (`@architect-7` Integration, Survivors Biome/Quality/Respawn/Jobs Wiring & Final CI Verification)** | `main` (post-merge) | `packages/pora_game_survivors/**`, `scripts/verify_all.sh`, `.github/workflows/ci.yml` |

> **Freeze Rule:** No Wave 7 workstream modifies `packages/pora_rhi/rhi.blood`, `packages/pora_rhi/gpu_mesh_pool.blood`, `packages/pora_scene/level_api.blood`, `shaders/pora_common.slang`, or `docs/WAVE7_ABI_CONTRACT.md` without an explicit `@architect-7` ABI revision.
