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

### Pass 3 (`shaders/arena_pbr.slang`) — Additive SVT Normal/Roughness Atlas (`t9`)
All Wave 4 slots (`b0`, `t1..t8`, `s0`) remain **unchanged**:
- `b0`: `FrameUniforms`
- `t1`: `DrawInstance[]`, `t2`: `PointLightGpu[]`, `t3`: `vsm_atlas` (D32F), `t4`: `restir_reservoirs`, `t5`: `gi_ao_merged`, `t6`: `svt_atlas` (RGBA8 albedo), `t7`: `svt_indirection` (RGBA8), `t8`: `scene_depth_copy` (R32F, optional / fallback)
- **`t9` (NEW)**: `Texture2D<float4> svt_normal_atlas` — Tangent-space normal `(RG)` + micro-roughness `(B)` + cavity AO `(A)`, sampled with the exact same virtual-to-physical tile UV computed from `t7` (`svt_indirection`), perturbed in screen-space via cotangent frame (`ddx`/`ddy` of `world_pos` and `uv`). When `PORA_FLAG_SVT_NORMAL` is unset, backends bind a `1x1` neutral fallback `(128, 128, 128, 255)` (`N=(0,0,1)`, neutral roughness/AO).

### Pass 5B (`shaders/gpu_particles.slang` — NEW) — Compute Sim + Soft-Depth Billboards
Set 0 / Space 0 / `@group(0)` uniform layout:
- **Compute (`particle_sim_cs`, `[numthreads(64, 1, 1)]`, 64 groups = 4,096 particles):**
  - `b0`: `FrameUniforms`
  - `b1`: `ParticleSimUniforms` (32B: `wind_dt (wx, wy, wz, dt_s)`, `counts_seed (emitter_count, max_particles, weather_kind, frame_seed)`)
  - `t2`: `StructuredBuffer<ParticleEmitterGpu>` (up to 16 emitters)
  - `t3`: `Texture2D<float>` `scene_depth` (collision/floor kill check)
  - `u4`: `RWStructuredBuffer<ParticleGpu>` (4,096 persistent particles, ping-pong or in-place atomic-safe per-index)
  - `u5`: `RWStructuredBuffer<uint>` `alive_counter` (1 `u32`, telemetry)
- **Graphics (`particle_vs` / `particle_fs`, camera-facing quads, soft-depth alpha fade into HDR color buffer BEFORE Pass 6 post):**
  - `b0`: `FrameUniforms`
  - `t1`: `StructuredBuffer<ParticleGpu>`
  - `t2`: `Texture2D<float>` `scene_depth` (soft-depth edge fade `saturate((scene_z - part_z) / 0.35)`)
  - `s0`: `SamplerState` linear clamp

### Pass 6 (`shaders/post_hdr.slang`) — Hi-Z SSR + Volumetric God-Rays + AgX + RCAS
- Adds optional Hi-Z SSR compute pass (`ssr_trace_cs`, half-res, reads `hdr_color`, `scene_depth`, `hiz_max`, writes `ssr_tex`) composited cleanly onto wet/low-roughness surfaces weighted by `reserved0.x` (`ssr_strength`).
- `post_agx_fs` reads `unpack_godray_strength(reserved0.y)` for screen-space radial sun-shaft scattering occluded by `scene_depth`, applies AgX Punchy tonemapping, and applies 5-tap AMD FidelityFX RCAS-style contrast-adaptive sharpening weighted by `unpack_sharpen_strength(reserved0.y)`.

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

After Phase 5.0 is verified and committed on `main`, 4 parallel workers run on isolated git worktrees (`wave5/ws5a-gpu`, `wave5/ws5b-lookdev`, `wave5/ws5c-net`, `wave5/ws5d-agent`) with **ZERO file collisions**:

| Workstream | Branch | Exclusive Owned Files / Directories |
| --- | --- | --- |
| **WS-5A (GPU Pipeline, Indirect Clusters, SSR, Particles, Hardware Timers & 4-Backend Parity)** | `wave5/ws5a-gpu` | `shaders/arena_pbr.slang`, `shaders/mega_geometry.slang`, `shaders/post_hdr.slang`, `shaders/gpu_particles.slang` (new), `scripts/compile_shaders.sh`, `packages/pora_metal/**`, `packages/pora_vulkan/**`, `packages/pora_dx12/**`, `packages/pora_rhi/rhi_tests.blood` |
| **WS-5B (E-Day Hero & Courtyard Look-Dev, Procedural SVT Normal/Roughness Maps, Destruction & Cloth)** | `wave5/ws5b-lookdev` | `packages/pora_assets/**`, `packages/pora_geometry/**`, `packages/pora_scene/arena_architecture.blood`, `packages/pora_scene/materials_openpbr.blood`, `packages/pora_scene/scene.blood`, `packages/pora_scene/scene_tests.blood`, `packages/pora_physics/**`, `packages/pora_game_survivors/**` |
| **WS-5C (Native+Browser Live Cross-Play Multiplayer & Lobby)** | `wave5/ws5c-net` | `packages/pora_net/**`, `packages/pora_net_native/**` (new), `web/lobby_server.mjs`, `web/net_client.mjs`, `web/tests/**` |
| **WS-5D (AI-Agent Live Mutation MCP, Live HUD, WebGPU Wave 5 Parity & Telemetry)** | `wave5/ws5d-agent` | `packages/pora_cli/**`, `packages/pora_web/**`, `web/renderer_webgpu.mjs`, `web/index.html`, `web/main.mjs`, `web/play.mjs` |

> **Rule:** No Wave 5 worker edits `packages/pora_rhi/rhi.blood`, `packages/pora_scene/scene_mutate_api.blood`, `shaders/pora_common.slang`, or `docs/WAVE5_ABI_CONTRACT.md` without an explicit coordinator/architect ABI revision.
