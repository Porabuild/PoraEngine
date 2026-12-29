# Pora Engine — Wave 4 Frozen GPU ABI, Binding Slot & Interface Contract

> **Status:** FROZEN (Phase 4.0) — Single source of truth for parallel Wave 4 workstreams (`WS-A gpu-pipeline`, `WS-B lookdev-assets`, `WS-C multiplayer-web`, `WS-D physics-audio-mcp`, and `Phase 4.5` integration).
> Every GPU struct is emitted directly from Blood (`packages/pora_rhi/rhi.blood` and `packages/pora_geometry/mega_geometry.blood`) via `@repr(C, nopad) @derive(abi.C, abi.Metal, abi.Wgsl, abi.Hlsl)` and byte-verified with C11 `_Static_assert`.

---

## 1. Frozen Global Constants & Coordinate Invariants

| Constant | Value | Meaning |
|---|---|---|
| Coordinate System | Right-Handed, **Y-up**, **-Z forward**, **1 unit = 1 meter**, `[0, 1]` clip depth | Matches Metal, Vulkan (negative viewport height), DX12, and WebGPU identically |
| `MAX_POINT_LIGHTS` | `1024` | ReSTIR DI MegaLights light buffer capacity |
| `MAX_MESH_ASSETS` | `64` | Cooked `.glb` / procedural mesh slots in `GpuMeshPool` |
| `MAX_DRAW_INSTANCES` | `4096` | Per-frame instanced draw buffer capacity |
| `FRAME_UNIFORMS_BYTES` | `320` (`80` floats) | 16-byte aligned; DX12 CBV upload rounds up to `512` bytes (256B rule) |
| `MAX_COOP_PLAYERS` | `4` | Co-op rollback / lockstep player cap (`pora_net/net_coop_api.blood`) |

---

## 2. Frozen CPU–GPU POD Struct Layout (`pora_abi_gen.{h,metal,wgsl,hlsl}`)

| Struct | Size | Align | Field Layout (Exact Offsets) |
|---|---|---|---|
| **`FrameUniforms`** | **320 B** | 16 B | `0`: `vp_col0` · `16`: `vp_col1` · `32`: `vp_col2` · `48`: `vp_col3` · `64`: `sun_vp_col0` · `80`: `sun_vp_col1` · `96`: `sun_vp_col2` · `112`: `sun_vp_col3` · `128`: `camera_pos_time(x,y,z,t)` · `144`: `sun_dir_intensity(dx,dy,dz,I)` · `160`: `sun_color_ambient(r,g,b,amb)` · `176`: `sky_zenith_fog(r,g,b,fog_d)` · `192`: `sky_horizon_exp(r,g,b,exp)` · `208`: `ground_color_mode(r,g,b,diag_mode)` · `224`: `viewport_counts(w,h,n_lights,n_inst)` · `240`: `player_pos_aura(x,y,z,r)` · `256`: `post_params(ev,bloom_thr,bloom_int,fog_h)` · `272`: `gi_vsm_params(vsm_dim,vsm_bias,rc_scale,ao_str)` · `288`: `svt_params(mip_blend,tile_dim,frame_f,flags)` · `304`: `reserved0(jit_x,jit_y,dt,mesh_cnt)` |
| **`DrawInstance`** | **64 B** | 16 B | `0`: `pos_yaw(x,y,z,yaw)` · `16`: `scale_mesh(sx,sy,sz,mesh_id)` · `32`: `albedo_rough(r,g,b,rough)` · `48`: `metal_emit_flash(metal,emit,flash,mat_cluster_tag)` |
| **`PointLightGpu`** | **32 B** | 16 B | `0`: `pos_radius(x,y,z,radius_m)` · `16`: `color_intensity(r,g,b,intensity)` |
| **`VertexGpu`** | **32 B** | 16 B | `0`: `pos_u(px,py,pz,uv_u)` · `16`: `norm_v(nx,ny,nz,uv_v)` |
| **`MeshDescriptorGpu`** | **32 B** | 4 B | `0`: `first_vertex` · `4`: `vertex_count` · `8`: `first_index` · `12`: `index_count` · `16`: `first_cluster` · `20`: `cluster_count` · `24`: `material_flags` · `28`: `pad0` |
| **`MeshletClusterGpu`** | **64 B** | 16 B | `0`: `bound_sphere(cx,cy,cz,r)` · `16`: `cone_axis_cutoff(ax,ay,az,cut)` · `32`: `lod_parent_sphere(pcx,pcy,pcz,perr)` · `48`: `index_lod_err(first_idx,idx_cnt,lod,serr)` |
| **`SvtFeedbackGpu`** | **16 B** | 4 B | `0`: `asset_id` · `4`: `mip_level` · `8`: `tile_x` · `12`: `tile_y` |
| **`IndirectClusterCmd`** (`pora_mega_geometry_abi.h`) | **16 B** | 4 B | `0`: `cluster_id` · `4`: `instance_id` · `8`: `first_index` · `12`: `index_count` |
| **`LightReservoirGpu`** (`pora_mega_geometry_abi.h`) | **32 B** | 4 B | `0`: `light_id` · `4`: `sample_count` · `8`: `weight_sum` · `12`: `target_pdf` · `16`: `final_weight` · `20`: `hit_x` · `24`: `hit_y` · `28`: `hit_z` |
| **`RenderStats`** (C/Blood FFI) | **64 B** | 8 B | `0`: `gpu_time_us` · `8`: `cpu_time_us` · `16`: `instances_drawn` · `20`: `lights_active` · `24`: `width` · `28`: `height` · `32`: `status` · `36`: `pso_compiles` · `40`: `clusters_drawn` · `44`: `clusters_culled` · `48`: `vsm_cache_hit_pct` · `52`: `vram_used_kb` · `56`: `svt_resident_pages` · `60`: `render_flags` |

### `render_flags` Bitmask (Shared Between `FrameUniforms.svt_params.w` & `RenderStats.render_flags`)
- Bit `0` (`1`): GPU Mega Geometry Compute Culling + Indirect Draw active
- Bit `1` (`2`): Cached Virtual Shadow Maps (VSM) active
- Bit `2` (`4`): GPU ReSTIR DI MegaLights active
- Bit `3` (`8`): Radiance Cascades Multi-Bounce GI + GTAO active
- Bit `4` (`16`): FP16 HDR + Volumetric Fog + Dual-Kawase Bloom + AgX active
- Bit `5` (`32`): GPU Sparse Virtual Texturing (SVT) Atlas + `mip_blend` active

---

## 3. Frozen Diagnostic Modes (`FrameUniforms.ground_color_mode.w`, `0.0 .. 9.0`)

| ID | Enum (`pora_rhi.DiagnosticMode`) | CLI / MCP Name | Key (Native / Web) | Output Specification |
|---:|---|---|---|---|
| `0` | `Beauty` | `beauty` | `1` | Final HDR -> Volumetrics -> Bloom -> Troy Sobotka AgX -> sRGB |
| `1` | `Albedo` | `albedo` | `2` | Linear PBR base albedo (post-SVT + micro-detail) -> sRGB |
| `2` | `WorldNormals` | `normals` | `3` | `N * 0.5 + 0.5` world-space shading normal |
| `3` | `Depth` | `depth` | `4` | `1.0 - saturate(view_dist / 48.0)` linear depth visualization |
| `4` | `LightHeatmap` | `lights` | `5` | Active light density / ReSTIR reservoir heat (blue -> green -> red) |
| `5` | `ClusterHeatmap` | `clusters` | `6` | Authentic GPU Visibility Buffer / meshlet `(ClusterID, LOD)` pastel color |
| `6` | `ShadowMask` | `vsm` | `7` | VSM + contact shadow occlusion factor `[0, 1]` |
| `7` | `GiRadiance` | `gi` | `8` | Radiance Cascades multi-bounce indirect irradiance (sRGB) |
| `8` | `AmbientOcclusion` | `ao` | `9` | Ground-truth horizon-based GTAO factor `[0, 1]` |
| `9` | `SvtHeatmap` | `svt` | `0` | SVT mip level & smooth `mip_blend` cross-fade diagnostic |

---

## 4. Frozen Cross-Backend Slang / Vulkan / DX12 / Metal / WebGPU Binding Slot Table

All passes use **Set 0 / Space 0 / `@group(0)`** for per-frame and pass inputs so Vulkan SPIR-V, DX12 HLSL SM 6.6, Metal MSL (via Slang), and WebGPU WGSL stay 1:1 with zero per-API binding remapping bugs.

### Pass 1 — `shaders/mega_geometry.slang` (GPU Compute: Culling, ReSTIR DI, XPBD Cloth)
| Slot (`vk::binding`, `group(0)`) | HLSL Register | Metal Buffer/Tex | Type | Resource |
|---:|---|---|---|---|
| `0` | `b0` | `buffer(0)` | `ConstantBuffer<FrameUniforms>` | Per-frame uniforms (320B) |
| `1` | `b1` | `buffer(1)` | `ConstantBuffer<MegaCullUniforms>` | Culling / tile / cloth dispatch params (64B) |
| `2` | `t2` | `buffer(2)` | `StructuredBuffer<MeshletClusterGpu>` | Unified `GpuMeshPool.clusters` |
| `3` | `t3` | `buffer(3)` | `StructuredBuffer<float>` | Previous-frame coarse Hi-Z depth pyramid |
| `4` | `u4` | `buffer(4)` | `RWStructuredBuffer<IndirectClusterCmd>` | Surviving cluster indirect commands |
| `5` | `u5` | `buffer(5)` | `RWStructuredBuffer<Atomic<uint>>` | Atomic surviving cluster draw counter |
| `6` | `t6` | `buffer(6)` | `StructuredBuffer<PointLightGpu>` | Up to 1,024 active MegaLights |
| `7` | `t7` | `buffer(7)` | `StructuredBuffer<LightReservoirGpu>` | Previous-frame ReSTIR reservoirs |
| `8` | `u8` | `buffer(8)` | `RWStructuredBuffer<LightReservoirGpu>` | Current-frame ReSTIR reservoirs |
| `9` | `u9` | `buffer(9)` | `RWStructuredBuffer<ClothParticleGpu>` | GPU XPBD cloth particles |

- **Entry points:** `mega_cull_cs` `[64,1,1]`, `megalights_restir_cs` `[8,8,1]`, `xpbd_cloth_cs` `[64,1,1]`, `mega_vbuf_vs`, `mega_vbuf_fs`.

### Pass 2 — `shaders/vsm_shadow.slang` (Cached 2048² Virtual Shadow Map Atlas Depth Pass)
| Slot | HLSL Register | Type | Resource |
|---:|---|---|---|
| `0` | `b0` | `ConstantBuffer<FrameUniforms>` | Uses `sun_vp_col0..3` |
| `1` | `t1` | `StructuredBuffer<DrawInstance>` | Scene instances |
| `2` | `t2` | `StructuredBuffer<MeshDescriptorGpu>` | Mesh descriptor table |
| Vertex `0` | `POSITION` | `float4 pos_u` (stride 32B) | `VertexGpu.pos_u` |
| **Output** | DSV | `D32_FLOAT` (`2048x2048`, 16×16 pages of 128²) | Physical VSM depth atlas |
- **Entry points:** `vsm_depth_vs`, `vsm_depth_fs` (depth-only / alpha-test), `vsm_feedback_cs` `[8,8,1]`.

### Pass 3 — `shaders/arena_pbr.slang` (Primary HDR PBR + VSM + ReSTIR + GI + SVT Shading Pass)
| Slot | HLSL Register | Type | Resource |
|---:|---|---|---|
| `0` | `b0` | `ConstantBuffer<FrameUniforms>` | Per-frame uniforms (320B) |
| `1` | `t1` | `StructuredBuffer<DrawInstance>` | Scene instances (bucketed or indirect-indexed) |
| `2` | `t2` | `StructuredBuffer<PointLightGpu>` | Up to 1,024 dynamic MegaLights |
| `3` | `t3` | `Texture2D<float>` | 2048² VSM Physical Depth Atlas (Pass 2 output) |
| `4` | `s4` | `SamplerComparisonState` / `SamplerState` | Shadow comparison / linear clamp sampler |
| `5` | `t5` | `Texture2D<float4>` | Radiance Cascades GI + GTAO packed texture (`rgb=GI, a=AO`) |
| `6` | `t6` | `Texture2D<float4>` | KTX2 SVT Physical Page Atlas (`RGBA8_UNORM`) |
| `7` | `t7` | `Texture2D<float4>` | SVT Indirection Page Table (`r=page_x, g=page_y, b=mip, a=fade_alpha`) |
| `8` | `t8` | `StructuredBuffer<LightReservoirGpu>` | GPU ReSTIR DI resolved screen-tile reservoirs |
| **Vertex Input** | Loc 0 / Loc 1 | `VertexGpu` (32B stride: `pos_u` @ 0, `norm_v` @ 16) — legacy 24B `(pos,norm)` still supported until WS-A switches all 4 backends in lockstep |
| **Outputs** | MRT 0 / DSV | `RGBA16_FLOAT` HDR color + `D32_FLOAT` depth (and optional `R32_UINT` VisBuffer ClusterID) |
- **Entry points:** `sky_vs`, `sky_fs`, `arena_vs`, `arena_fs`.
- **Single-source guarantee:** `scripts/compile_shaders.sh` emits SPIR-V 1.6 (`arena_pbr.spv`), Metal MSL + `.metallib` (`arena_pbr.slang.metal`, `arena_pbr.metallib`), WebGPU WGSL (`arena_pbr.slang.wgsl`), and HLSL/DXIL SM 6.6 (`arena_vs/fs.hlsl|.dxil`, `sky_vs/fs.hlsl|.dxil`).

### Pass 4 — `shaders/radiance_cascades_gi.slang` (4-Cascade Multi-Bounce GI + 4-Dir GTAO Compute)
| Slot | HLSL Register | Type | Resource |
|---:|---|---|---|
| `0` | `b0` | `ConstantBuffer<FrameUniforms>` | Per-frame uniforms |
| `1` | `t1` | `Texture2D<float>` | Primary depth buffer (`D32F`) |
| `2` | `t2` | `Texture2D<float4>` | Previous-frame HDR radiance (for temporal multi-bounce) |
| `3` | `t3` | `StructuredBuffer<PointLightGpu>` | Emissive / light emitters seeding cascades |
| `4` | `u4` | `RWTexture2D<float4>` | Output GI+AO (`rgb=irradiance, a=gtao`) |
- **Entry points:** `rc_gtao_cs` `[8,8,1]`, `rc_cascade_merge_cs` `[8,8,1]`.

### Pass 5 — `shaders/post_agx_bloom.slang` (Volumetric Height Fog + Dual-Kawase Bloom + Troy Sobotka AgX)
| Slot | HLSL Register | Type | Resource |
|---:|---|---|---|
| `0` | `b0` | `ConstantBuffer<FrameUniforms>` | `post_params`, `sky_zenith_fog`, `sun_dir_intensity` |
| `1` | `t1` | `Texture2D<float4>` | HDR Scene Color (`RGBA16F`) |
| `2` | `t2` | `Texture2D<float>` | Scene Depth (`D32F`) |
| `3` | `t3` | `Texture2D<float4>` | Bloom mip chain input |
| `4` | `s4` | `SamplerState` | Linear clamp sampler |
| `5` | `t5` | `Texture2D<float>` | VSM Shadow Atlas (for volumetric sun shafts) |
- **Entry points:** `bloom_downsample_cs` `[8,8,1]`, `bloom_upsample_cs` `[8,8,1]`, `post_agx_vs`, `post_agx_fs`.

---

## 5. Frozen Native & WASM Upload / Netcode FFI Contracts

### Native GPU Backends (`pora_metal`, `pora_vulkan`, `pora_dx12`)
All three backends expose identical signatures:
- `upload_mesh_pool(pool: pora_rhi.GpuMeshPool)` -> C symbol `pora_<backend>_upload_mesh_pool(verts, n_v, idxs, n_i, clusters, n_c, meshes, n_m)`
- `upload_svt_atlas(rgba, w, h, indirection_rgba, iw, ih)` -> C symbol `pora_<backend>_upload_svt_atlas(...)`
- `render_frame_png(...) -> <Backend>RenderStats` (64B struct with `pso_compiles`, `clusters_drawn`, `clusters_culled`, `vsm_cache_hit_pct`, `vram_used_kb`, `svt_resident_pages`, `render_flags`)

### Browser WASM32 Bridge (`packages/pora_web/web.blood` <-> `web/pora_webgpu.js`)
- `pora_web_copy_uniforms(handle, out_f32_80) -> 80` (320B)
- `pora_web_copy_instances(handle, out_f32_max4096x16) -> count`
- `pora_web_copy_lights(handle, out_f32_max1024x8) -> count`
- WS-C may add `pora_web_copy_mesh_pool_*`, `pora_web_net_step`, `pora_web_net_recv`, `pora_web_net_metrics` strictly inside `packages/pora_web/web.blood` without altering existing exports.

### Multiplayer Co-op Contract (`packages/pora_net/net_coop_api.blood`)
- `CoopPlayerInput`, `CoopTickBatch` (4-slot fixed array), `CoopPlayerPose` (with bit-exact `mix_checksum`), `CoopNetMetrics` (with `checksum_u64`/`set_checksum`), and `TransportKind`.
