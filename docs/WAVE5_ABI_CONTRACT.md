# Pora Engine — Wave 5 Frozen Cross-Backend GPU ABI & Workstream Contract

**Phase 5.0 Freeze** — Single source of truth for **Metal 4**, **Vulkan 1.4**, **DirectX 12 (SM 6.6)**, **Browser WebGPU (WGSL)**, **Pure-Blood Scene/Net/AI-MCP**, and **Native Cross-Play (`pora_net_native`)**.

All GPU POD structs are derived directly from Blood (`packages/pora_rhi/rhi.blood`) via `@repr(C, nopad)` + `@derive(abi.C, abi.Metal, abi.Wgsl, abi.Hlsl)` and emitted by `./out/pora emit-abi shaders` into:
- `shaders/pora_abi_gen.h` (copied byte-identically to `packages/pora_vulkan/linux/pora_abi_gen.h` and `packages/pora_dx12/win/pora_abi_gen.h`)
- `shaders/pora_abi_gen.metal`, `shaders/pora_abi_gen.wgsl`, `shaders/pora_abi_gen.hlsl`
- Mirrored 1:1 with `_Static_assert` checks in `packages/pora_metal/mac/pora_metal.h` and `shaders/pora_common.slang`.

---

## 1. Frozen GPU POD Struct Layout (v5 ABI — 100% Backwards-Compatible with v4)

| Struct | Size (B) | Align (B) | Notes |
| --- | ---: | ---: | --- |
| `FrameUniforms` | **320** | 16 | Unchanged size! `reserved0 = (ssr_strength, godray_sharpen_packed, dt_s, mesh_pool_count_f)` |
| `DrawInstance` | **64** | 16 | `pos_yaw`, `scale_mesh`, `albedo_rough`, `metal_emit_flash` |
| `PointLightGpu` | **32** | 16 | `pos_radius`, `color_intensity` (up to `MAX_POINT_LIGHTS = 1024`) |
| `VertexGpu` | **32** | 16 | `pos_u`, `norm_v` |
| `MeshDescriptorGpu` | **32** | 4 | `first_vertex`, `vertex_count`, `first_index`, `index_count`, `first_cluster`, `cluster_count`, `material_flags`, `pad0` |
| `MeshletClusterGpu` | **64** | 16 | `bound_sphere`, `cone_axis_cutoff`, `lod_parent_sphere`, `index_lod_err` |
| `SvtFeedbackGpu` | **16** | 4 | `asset_id`, `mip_level`, `tile_x`, `tile_y` |
| **`ParticleGpu` (NEW)** | **48** | 16 | `pos_age (xyz, age_s)`, `vel_life (xyz, lifetime_s)`, `color_size (rgb, packed_size_kind)` (`MAX_GPU_PARTICLES = 4096`) |
| **`ParticleEmitterGpu` (NEW)** | **32** | 16 | `pos_radius (xyz, spawn_radius_m)`, `rate_kind_vel (spawn_rate_hz, kind, init_speed_mps, spread_rad)` (`MAX_PARTICLE_EMITTERS = 16`) |
| **`RenderStats` (UPGRADED)** | **96** | 8 | Wave 4 64B prefix + 8 per-pass GPU timing `u32` fields (`pass_*_us`); non-`Copy` in Blood (`> 64B` lint law) |

### `FrameUniforms.reserved0` Packing (Zero Size Break)
- `reserved0.x`: `ssr_strength` (`[0.0, 1.0]`, default `0.65` in StormDusk, `0.90` in OvercastRain; `0.0` disables SSR)
- `reserved0.y`: `godray_sharpen_packed = pora_rhi.pack_godray_sharpen(godray_strength, sharpen_strength)`
  - GPU unpack (`shaders/pora_common.slang`):
    - `unpack_godray_strength(p) = floor(max(p, 0.0)) / 256.0` (range `[0.0, 4.0]`)
    - `unpack_sharpen_strength(p) = frac(max(p, 0.0))` (range `[0.0, 0.995]`)
  - `0.0` unpacks to `(0.0, 0.0)` — 100% backwards-compatible with Wave 4 callers!
- `reserved0.z`: `dt_s` (frame delta time in seconds)
- `reserved0.w`: `mesh_pool_count_f` (uploaded mesh count in `GpuMeshPool`)

### `RenderStats` 96-Byte Layout (Metal / Vulkan / DX12)
Bytes `0..63` are identical to Wave 4 (`gpu_time_us`, `cpu_time_us`, `instances_drawn`, `lights_active`, `width`, `height`, `status`, `pso_compiles`, `clusters_drawn`, `clusters_culled`, `vsm_cache_hit_pct`, `vram_used_kb`, `svt_resident_pages`, `render_flags`).
Bytes `64..95` append 8 hardware-timestamped per-pass microsecond counters (`uint32_t`):
1. `pass_cull_us` (Pass 0 + Pass 1B Mega Geometry cluster cull & indirect compaction)
2. `pass_vsm_us` (Pass 1 VSM shadow raster + feedback)
3. `pass_hiz_us` (Pass 1B Depth Pre-Pass + Hi-Z pyramid)
4. `pass_restir_us` (Pass 2 ReSTIR DI MegaLights reservoir resampling)
5. `pass_gi_ao_us` (Pass 4 Radiance Cascades GI + GTAO compute)
6. `pass_pbr_us` (Pass 3 Main 4x MSAA PBR + SVT albedo/normal shading)
7. `pass_particles_us` (Pass 5B GPU Particle compute sim + soft-depth additive/alpha render)
8. `pass_post_us` (Pass 5/6 Hi-Z SSR + Dual-Kawase Bloom + Volumetric God-Rays + AgX + RCAS)

### `render_flags` Telemetry Bitmask (`PORA_FLAG_*`)
| Bit | Value | Constant | Subsystem |
| --- | ---: | --- | --- |
| 0 | `1` | `PORA_FLAG_MEGA_GEOM` | GPU Mega Geometry cluster culling |
| 1 | `2` | `PORA_FLAG_VSM` | Cached Virtual Shadow Maps + GPU page feedback |
| 2 | `4` | `PORA_FLAG_RESTIR` | Spatio-Temporal ReSTIR DI MegaLights |
| 3 | `8` | `PORA_FLAG_RC_GI_AO` | Half-res Radiance Cascades GI + GTAO |
| 4 | `16` | `PORA_FLAG_HDR_POST` | Dual-Kawase Bloom + AgX Filmic Post |
| 5 | `32` | `PORA_FLAG_SVT_ATLAS` | GPU SVT Physical Albedo Atlas + Indirection |
| 6 | `64` | `PORA_FLAG_SVT_NORMAL` | GPU SVT Tangent-Space Normal & Roughness/AO Atlas (`t9`) |
| 7 | `128` | `PORA_FLAG_GPU_PARTICLES` | GPU Compute Particles (4,096 soft-depth embers/rain/smoke) |
| 8 | `256` | `PORA_FLAG_SSR` | Half-res Hi-Z Screen-Space Reflections on wet cobbles/metal |
| 9 | `512` | `PORA_FLAG_CLUSTER_INDIRECT` | True GPU-driven cluster indirect draw execution |
| All | `1023` | `PORA_FLAG_WAVE5_ALL` | Full Wave 5 pipeline active (`render_flags == 1023` on Metal/Vulkan/DX12/WebGPU) |

---

## 2. Frozen Shader Slot Contract (Wave 5 Additions)

### Pass 3 (`shaders/arena_pbr.slang`) — Additive SVT Normal/Detail Atlas (`t9`)
All Wave 4 Set 0 / Space 0 / `@group(0)` slots (`b0`, `t1..t3`, `s4`, `t5..t8`) remain **unchanged**:
- `[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u : register(b0, space0)`
- `[[vk::binding(1, 0)]] StructuredBuffer<DrawInstance> instances : register(t1, space0)`
- `[[vk::binding(2, 0)]] StructuredBuffer<PointLightGpu> lights : register(t2, space0)`
- `[[vk::binding(3, 0)]] Texture2D<float> vsm_atlas : register(t3, space0)`
- `[[vk::binding(4, 0)]] SamplerState linear_clamp : register(s4, space0)`
- `[[vk::binding(5, 0)]] Texture2D<float4> gi_ao_tex : register(t5, space0)`
- `[[vk::binding(6, 0)]] Texture2D<float4> svt_atlas : register(t6, space0)`
- `[[vk::binding(7, 0)]] Texture2D<float4> svt_indirection : register(t7, space0)`
- `[[vk::binding(8, 0)]] StructuredBuffer<LightReservoirGpu> restir_reservoirs : register(t8, space0)`
- **`[[vk::binding(9, 0)]] Texture2D<float4> svt_normal_atlas : register(t9, space0)` (NEW)**:
  - Canonical `RGBA8Unorm` channel packing (shared 1:1 between WS-5B producer and WS-5A shader consumer):
    - `R`: tangent-space `Nx` (`nx = r * 2.0 - 1.0`, neutral `128`)
    - `G`: tangent-space `Ny` (`ny = g * 2.0 - 1.0`, neutral `128`; `nz = sqrt(max(1.0 - nx*nx - ny*ny, 0.01))`)
    - `B`: **cavity / soot occlusion** (`0` = deep dark crevice/soot, `255` = clean unoccluded surface; neutral `255`)
    - `A`: **edge-wear / moss & micro-roughness detail** (`128` = neutral zero delta; `< 128` = rougher moss/weathered dust, `> 128` = burnished edge-wear / wet specular polish)
  - Sampled at the exact virtual-to-physical tile UV computed from `t7` (`svt_indirection`) and perturbed via screen-space cotangent frame (`ddx`/`ddy` of `world_pos` and `uv`).
  - **Neutral 1x1 fallback texel** when `PORA_FLAG_SVT_NORMAL` is unset: `RGBA8(128, 128, 255, 128)` (`N=(0,0,1)`, `cavity=1.0`, `wear_delta=0.0`).

### Pass 5B (`shaders/gpu_particles.slang` — NEW) — Compute Sim + Soft-Depth Billboards
Set 0 / Space 0 / `@group(0)` non-colliding bindings:
- **Compute (`particle_sim_cs`, `[numthreads(64, 1, 1)]`, 64 groups = 4,096 particles):**
  - `[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u : register(b0, space0)`
  - `[[vk::binding(1, 0)]] ConstantBuffer<ParticleSimUniforms> sim_u : register(b1, space0)` (32B: `wind_dt (wx, wy, wz, dt_s)`, `counts_seed (emitter_count, max_particles, weather_kind, frame_seed)`)
  - `[[vk::binding(2, 0)]] StructuredBuffer<ParticleEmitterGpu> emitters : register(t2, space0)` (up to 16 emitters)
  - `[[vk::binding(3, 0)]] Texture2D<float> scene_depth : register(t3, space0)` (collision/floor kill check)
  - `[[vk::binding(4, 0)]] RWStructuredBuffer<ParticleGpu> particles : register(u4, space0)` (4,096 persistent particles)
  - `[[vk::binding(5, 0)]] RWStructuredBuffer<uint> alive_counter : register(u5, space0)` (1 `u32`, telemetry)
- **Graphics (`particle_vs` / `particle_fs`, camera-facing quads, soft-depth fade into HDR color buffer BEFORE Pass 6 post):**
  - `[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u : register(b0, space0)`
  - `[[vk::binding(1, 0)]] StructuredBuffer<ParticleGpu> particles : register(t1, space0)`
  - `[[vk::binding(2, 0)]] Texture2D<float> scene_depth : register(t2, space0)` (soft-depth edge fade `saturate((scene_z - part_z) / 0.35)`)
  - `[[vk::binding(3, 0)]] SamplerState linear_clamp : register(s3, space0)`

### Pass 5/6 (`shaders/post_agx_bloom.slang`) — Hi-Z SSR + Volumetric God-Rays + AgX + RCAS
Existing Set 0 / Space 0 / `@group(0)` slots remain **unchanged** (`b0` `u`, `t1` `hdr_scene`, `t2` `scene_depth`, `t3` `bloom_tex`, `s4` `linear_clamp`, `t5` `vsm_atlas`, `u6` `bloom_out`):
- Adds half-res Hi-Z SSR compute (`ssr_trace_cs` writing `RGBA16F` reflection + confidence to `u6` `bloom_out` or dedicated SSR target) and binds **`[[vk::binding(7, 0)]] Texture2D<float4> ssr_tex : register(t7, space0)`** in `post_agx_fs` (with `1x1` transparent black fallback `(0, 0, 0, 0)` when `PORA_FLAG_SSR` is unset), weighted by `u.reserved0.x` (`ssr_strength`).
- `post_agx_fs` reads `unpack_godray_strength(u.reserved0.y)` for screen-space volumetric sun shafts occluded by `scene_depth` & `vsm_atlas`, applies Troy Sobotka AgX Punchy tonemapping, and applies 5-tap RCAS contrast-adaptive sharpening weighted by `unpack_sharpen_strength(u.reserved0.y)`.

---

## 3. Frozen Native Backend Upload Hooks (Backwards-Compatible)

Added in Phase 5.0 across `pora_metal`, `pora_metal_stub`, `pora_vulkan`, and `pora_dx12` (zero signature drift for WS-5A/5B/5D):
- `upload_svt_normal_atlas(normal_rgba: [u8], width: u32, height: u32)` -> C: `int32_t pora_<backend>_upload_svt_normal_atlas(const uint8_t *normal_rgba, size_t normal_len, uint32_t width, uint32_t height)`
- `upload_particle_emitters(emitters: [pora_rhi.ParticleEmitterGpu])` -> C: `int32_t pora_<backend>_upload_particle_emitters(const ParticleEmitterGpu *emitters, size_t emitter_count)`

---

## 4. FFI Isolation Law (Cross-Play Networking — WS-5C)

- `packages/pora_net/` MUST remain `caps: []` with **zero C FFI** so Blood WASM32 (`--target wasm32-unknown-unknown`) and Blood VM fuzz tests (`--tag vm_fuzz`) stay 100% pure and portable.
- Native OS TCP/WebSocket client transport MUST live in a **new** sibling package `packages/pora_net_native/` (automatically discovered by `workspace.blood`'s `"packages/*"` glob) using standard POSIX/WinSock2 TCP + RFC 6455 WebSocket framing in C (`c/pora_net_native.c`) — zero third-party vendor libs, 100% MIT/Apache-2.0 compatible.

---

## 5. Wave 5 Strictly Disjoint Workstream Ownership Matrix

After Phase 5.0 is verified and committed on `main`, 4 parallel workers run on isolated git worktrees (`wave5/gpu-pipeline`, `wave5/lookdev-assets`, `wave5/multiplayer-web`, `wave5/physics-audio-mcp`) with **ZERO file collisions**:

| Workstream | Branch | Exclusive Owned Files / Directories |
| --- | --- | --- |
| **WS-5A (GPU Pipeline, Indirect Clusters, SSR, Particles, Hardware Timers & Native Backends)** | `wave5/gpu-pipeline` | `shaders/*.slang` (excl. `pora_common.slang`), `scripts/compile_shaders.sh`, `packages/pora_metal/**`, `packages/pora_vulkan/**`, `packages/pora_dx12/**`, `packages/pora_geometry/**`, `packages/pora_gi/**`, `packages/pora_rhi/render_graph.blood`, `packages/pora_rhi/rhi_tests.blood` |
| **WS-5B (E-Day Hero & Courtyard Look-Dev, Procedural SVT Normal/Detail Maps & Combat VFX)** | `wave5/lookdev-assets` | `packages/pora_assets/**`, `packages/pora_scene/materials_openpbr.blood`, `packages/pora_scene/arena_architecture.blood`, `packages/pora_scene/scene_tests.blood`, `packages/pora_scene/combat_vfx.blood` (new) |
| **WS-5C (Native+Browser Live Cross-Play Multiplayer, WebGPU Wave 5 Parity & Web HUD)** | `wave5/multiplayer-web` | `packages/pora_net/**`, `packages/pora_net_native/**` (new), `packages/pora_web/**`, `web/index.html`, `web/lobby_server.mjs`, `web/net_client.js`, `web/pora_webgpu.js`, `web/pora_audioworklet.js`, `web/serve.py`, `scripts/verify_webgpu_parity.mjs`, `scripts/verify_multiplayer_desync.mjs` |
| **WS-5D (Physics Destruction/Cloth, Spatial Audio, AI-Agent Mutation MCP & CLI Telemetry)** | `wave5/physics-audio-mcp` | `packages/pora_physics/**`, `packages/pora_physics_jolt/**`, `packages/pora_audio/**`, `packages/pora_cli/**`, `sim_fuzz/**` |
| **Phase 5.5 (`@architect` Integration & Final Verification)** | `main` (post-merge) | `packages/pora_game_survivors/**`, `scripts/verify_all.sh`, `.github/workflows/ci.yml` |

> **Rule:** No Wave 5 worker edits `packages/pora_rhi/rhi.blood`, `packages/pora_scene/scene_mutate_api.blood`, `packages/pora_scene/scene.blood`, `shaders/pora_common.slang`, or `docs/WAVE5_ABI_CONTRACT.md` without an explicit coordinator/architect ABI revision.
