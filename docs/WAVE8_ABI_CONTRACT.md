# Pora Engine — Wave 8 Frozen Nanite Virtualized Geometry, 8:1 Neural-Block SVT, TSR Motion Vectors & Multi-Threaded Live Wiring ABI Contract

**Phase 8.0 Clean-Slate Freeze (Law #0: Zero Legacy / Bleeding-Edge 2026–2030 Frontier)** — Single source of truth for **True Crack-Free QEM Cluster Group DAG Virtualized Micropolygon Geometry (UE 5.9 Nanite-class)**, **4-Backend Portable Hybrid SW/HW GPU Visibility Buffer (`R32_UINT` + `D32_FLOAT`)**, **Open MIT 8:1 On-GPU Neural-Block Sparse Virtual Textures (`NB-SVT`)**, **Per-Pixel `RGBA16F` Motion Vectors `(mv.x, mv.y, reactive, disocclusion)` + Clean-Room Temporal Super Resolution (`TSR`)**, **Continuous Nanite `.ppak` Open-World Cluster Page Streaming (replacing discrete HLOD rings)**, **Live Multi-Threaded `pora_jobs` + Instant `< 0.1 ms` `pora_io` Respawn**, and **`pora zoom-audit` (`1m -> 500m`, 18th MCP Tool)**.

> **Law #0 Clean-Slate Modernization:** Rather than packing hacks around legacy structs, Phase 8.0 cleanly upgrades `FrameUniforms` (`320 B -> 400 B`), `RenderStats` (`112 B -> 144 B`), `DiagnosticMode` (`0..10 -> 0..13`), and `GpuMeshPool` with five new zero-padding `@repr(C, nopad) @derive(abi.C, abi.Metal, abi.Wgsl, abi.Hlsl)` GPU PODs (`NaniteClusterGpu`, `NaniteDrawTaskGpu`, `NanitePrevInstanceGpu`, `NbSvtBlockGpu`, `NbSvtWeightsGpu`), synchronized byte-identically across Blood, C23, Metal MSL, SPIR-V 1.6, WGSL, and HLSL SM 6.6.

---

## 1. Frozen Wave 8 GPU POD Layouts, Flags, Telemetry & Native FFI

### 1.1 All 18 Auto-Derived GPU POD Structs (`packages/pora_rhi/rhi.blood` -> `pora_abi_gen.{h,metal,wgsl,hlsl}`)

Every struct below is generated directly from Blood via `./out/pora emit-abi shaders`, copied byte-identically (`cmp -s`) to `packages/pora_vulkan/linux/pora_abi_gen.h` and `packages/pora_dx12/win/pora_abi_gen.h`, and `_Static_assert`-verified in `packages/pora_metal/mac/pora_metal.h`, `packages/pora_vulkan/linux/pora_vulkan.c`, and `packages/pora_dx12/win/pora_dx12.c`.

| Struct | Size (B) | Align (B) | Blood `Copy` | Wave 8 Role / Exact Field Layout |
| --- | ---: | ---: | :---: | --- |
| **`FrameUniforms`** | **400** | **16** | No (`>64B`) | `0..304`: existing 20 `float4`s (`vp_col0..reserved0`); **`320..368`**: `prev_vp_col0..3` (previous unjittered VP); **`384`**: `jitter_prev_jitter` `(jx, jy, prev_jx, prev_jy)` |
| **`NaniteClusterGpu`** | **96** | **16** | No (`>64B`) | `0`: `cull_sphere (cx,cy,cz,cull_r)`; `16`: `cone_axis_cutoff (ax,ay,az,cutoff)`; `32`: `lod_sphere_err (lx,ly,lz,self_err)`; `48`: `parent_sphere_err (px,py,pz,parent_err)`; `64`: `first_vertex`; `68`: `first_tri`; `72`: `counts_lod_page`; `76`: `radii_f16_packed`; `80`: `group_id`; `84`: `material_slot_tag`; `88`: `mesh_id`; `92`: `cluster_flags` |
| **`NaniteDrawTaskGpu`** | **16** | **4** | Yes | `0`: `instance_id`; `4`: `cluster_id`; `8`: `vis_slot_id` (`0..16383`); `12`: `flags_lod_mesh` (`is_sw[0] \| is_skinned[1] \| lod[7:4] \| mesh_id[15:8] \| skin_slot64[31:16]`) |
| **`NanitePrevInstanceGpu`** | **32** | **16** | Yes | `0`: `prev_pos_yaw (px,py,pz,pyaw)`; `16`: `prev_scale_pad (psx,psy,psz,prev_bone_base_f)` |
| **`NbSvtBlockGpu`** | **16** | **4** | Yes | `0`: `albedo_ep0_ep1` (`2×RGB565`); `4`: `weights_2bpp` (`16×2b`); `8`: `normal_ep_i8x4` (`4×snorm8`); `12`: `pbr_mlp_meta` (`8×4b` nibbles) — **1.0 B/texel** for 8 PBR channels! |
| **`NbSvtWeightsGpu`** | **64** | **16** | Yes | `0`: `layer0_scale`; `16`: `layer0_bias`; `32`: `moss_tint_rough`; `48`: `wear_tint_rough` (16 material slots = 1024 B) |
| `MeshDescriptorGpu` | 32 | 4 | Yes | Unchanged size/fields; `pad0` stores `pack_nanite_mesh_range(first_nanite_cluster_16, nanite_cluster_count_16)` |
| `DrawInstance` / `PointLightGpu` / `VertexGpu` / `MeshletClusterGpu` / `SvtFeedbackGpu` / `ParticleGpu` / `ParticleEmitterGpu` / `SkinWeightGpu` / `BoneMatGpu` / `DualQuatGpu` / `SdfOccluderGpu` | 64 / 32 / 32 / 64 / 16 / 48 / 32 / 32 / 48 / 32 / 32 | 16 / 16 / 16 / 16 / 4 / 16 / 16 / 16 / 16 / 16 / 16 | Yes | Byte-identical to Wave 7 |

#### Additional Frozen Shader-Only Uniform Structs (`shaders/pora_common.slang`)
- **`NaniteCullParams` (`64 B`, `b1, space0` in `nanite_cull.slang`):**
  `float4 proj_err_sw_total` (`proj_y, err_thresh_px, sw_px_thresh, total_pairs_f`), `uint4 dims_limits` (`hiz_w, hiz_h, max_vis_clusters, static_vert_count`), `uint4 counts_flags` (`instance_count, mesh_count, cluster_count, cull_flags`), `float4 reserved_pad` (`fov_scale, near_plane, far_plane, 0.0`).
- **`NbSvtWeightsUbo` (`1,040 B` = `16 × 64 B + 16 B`, `b1, space0` in `nanite_shade.slang`):**
  `NbSvtWeightsGpu mats[16]` (`1024 B`, offsets `0..1023`) + `uint4 atlas_dims` (`16 B`, offset `1024`: `blocks_w, blocks_h, weight_count, flags`).

#### Exact Wave 8 Bit-Packing Rules (Shared 1:1 in `packages/pora_rhi/rhi.blood` and `shaders/pora_common.slang`)
- **`NaniteClusterGpu.counts_lod_page`**: `tri_count[7:0] | (vert_count[7:0] << 8) | (lod_level[3:0] << 16) | (page_id[11:0] << 20)` (`tri_count <= 124`, `vert_count <= 64`, `lod_level <= 15`, `page_id <= 4095`).
- **`NaniteClusterGpu.radii_f16_packed`**: `pack_f16_ceil_u16(lod_radius_m)[15:0] | (pack_f16_ceil_u16(parent_radius_m)[15:0] << 16)`. Encoding rounds **UP (`+inf`)** so spheres NEVER shrink; GPU decodes via pure-bitwise `unpack_f16_bits(uint)` (zero WGSL `f16` extension required!).
- **`NaniteClusterGpu.cluster_flags`**: `bit 0 = NANITE_CLUSTER_LEAF (1)`, `bit 1 = NANITE_CLUSTER_ROOT (2)`, `bit 2 = NANITE_CLUSTER_SKINNED (4)`, `bit 3 = NANITE_CLUSTER_DOUBLE_SIDED (8)`.
- **`GpuMeshPool.nanite_packed_tris[]`**: `1 u32` per triangle = `v0[5:0] | (v1[5:0] << 6) | (v2[5:0] << 12)` (`0..63` local vertex offsets; decoded identically via `unpack_nanite_tri(uint)` in `pora_common.slang` and `unpack_nanite_tri_v{0,1,2}` in `rhi.blood`).
- **Visibility Buffer Word (`R32_UINT`)**:
  - `0u` (or `0x80000000u` alone) = sky / background.
  - Bit 31 (`NANITE_VIS_SW_BIT = 0x80000000u`) flags SW-rasterized pixels (`is_nanite_vis_sw(vis_word)`).
  - Payload bits `0..30`: `((vis_slot_id + 1u) << 7u) | (tri_id & 0x7Fu)` where `vis_slot_id in [0, 16383]` indexes `vis_tasks[]` and `tri_id in [0, 123]` indexes the triangle.
  - `unpack_nanite_vis_word` **ALWAYS** masks `uint w = vis_word & 0x7FFFFFFFu;` before extracting `vis_slot_id = (w >> 7u) - 1u` and `tri_id = w & 0x7Fu`, preventing any OOB access when bit 31 is set!
- **Skinned Nanite DAG Pool Invariant (`packages/pora_rhi/gpu_mesh_pool.blood`):**
  - `GpuMeshPool.set_mesh_nanite_dag_skinned(mesh_id, dag_verts, dag_skin_weights, dag_tris, dag_clusters)` preserves real per-vertex `SkinWeightGpu` entries aligned 1:1 with `pool.vertices` so `NANITE_CLUSTER_SKINNED` meshes deform cleanly in `nanite_skin_verts_cs` (`set_mesh_nanite_dag` delegates with `[]` for static meshes).

### 1.2 Wave 8 `RenderStats` (`144 B`), `render_flags` (`bits 0..16`), and `DiagnosticMode` (`0..13`)

- **`RenderStats` (`144 B`, exact `_Static_assert(sizeof == 144)` in Metal/Vulkan/DX12 and `size_of == 144u64` in Blood):**
  Appends 8 `u32` fields (`+32 B`) directly after `rt_tlas_instances`:
  `pass_nanite_sw_us`, `pass_nanite_hw_us`, `pass_tsr_us`, `nanite_sw_clusters`, `nanite_hw_clusters`, `nanite_tris_drawn`, `nb_svt_vram_kb`, `mt_worker_threads`.
- **`render_flags` Bitmask Extensions (`pora_rhi` & `pora_common.slang`):**
  - `PORA_FLAG_COMPETITIVE_ESPORTS = 8192u32` (bit 13)
  - `PORA_FLAG_NANITE_VISBUF       = 16384u32` (bit 14 — Nanite GPU Visibility Buffer + Hybrid SW/HW Raster active)
  - `PORA_FLAG_NB_SVT              = 32768u32` (bit 15 — Open MIT 8:1 Neural-Block SVT on-GPU decoder active)
  - `PORA_FLAG_TSR_MOTION          = 65536u32` (bit 16 — `RGBA16F` Motion Vectors + Clean-Room TSR active)
  - `PORA_FLAG_WAVE8_SW_ALL        = 118783u32` (`4095 | 16384 | 32768 | 65536`)
  - `PORA_FLAG_WAVE8_HW_ALL        = 122879u32` (`8191 | 16384 | 32768 | 65536`)
- **`DiagnosticMode` (`0..13`, fits cleanly in 4-bit `m & 0xFu32` mask used by `pora_web.pack_web_mode_flags`):**
  - `0..10`: unchanged (`beauty..rt`; mode `5` `clusters` renders true per-cluster VisBuffer hash when `PORA_FLAG_NANITE_VISBUF` is active).
  - **`11`: `NaniteTriangles`** — canonical `"tris"` (aliases `"nanite_tris"`, `"triangles"`): authentic per-triangle VisBuffer hash color (`pcg_hash(vis_word & 0x7FFFFFFFu)`).
  - **`12`: `NaniteSwVsHw`** — canonical `"nanite_rast"` (aliases `"sw_hw"`, `"nanite_sw_hw"`): SW compute micro-triangle rasterizer pixels (`is_nanite_vis_sw(vis_word)`) in **electric cyan `(0.08, 0.92, 1.0)`** vs HW vertex-pull rasterizer pixels in **warm amber-orange `(1.0, 0.45, 0.08)`**.
  - **`13`: `MotionVectors`** — canonical `"motion"` (aliases `"velocity"`, `"mv"`, `"tsr_motion"`): screen-space `RGBA16F` velocity visualization (`abs(mv.x) * 40` red, `abs(mv.y) * 40` green, speed magnitude blue).

### 1.3 Frozen Native FFI Upload Signatures & Non-Destructive `prev_instances` Contract

```c
int32_t pora_<backend>_upload_nanite_dag(
    const NaniteClusterGpu *clusters, size_t cluster_count,
    const uint32_t *packed_tris, size_t tri_count,
    const NanitePrevInstanceGpu *prev_instances, size_t prev_instance_count
);

int32_t pora_<backend>_upload_nb_svt_atlas(
    const NbSvtBlockGpu *blocks, size_t block_count,
    uint32_t blocks_w, uint32_t blocks_h,
    const NbSvtWeightsGpu *weights, size_t weight_count
);
```

- **Frozen `upload_nanite_dag` Semantics (identical across `pora_metal.m`, `pora_vulkan.c`, `pora_dx12.c`):**
  1. **Upload static DAG (`cluster_count > 0 && tri_count > 0`):** Replaces resident `nanite_clusters` and `nanite_packed_tris` buffers; if `prev_instance_count > 0`, also stages `prev_instances`. (Passing only one of `cluster_count`/`tri_count` non-zero returns `-1`.)
  2. **Per-frame `prev_instances`-only update (`cluster_count == 0 && tri_count == 0 && prev_instance_count > 0`):** Updates ONLY `prev_instances` while **preserving** the resident static `nanite_clusters` and `nanite_packed_tris` buffers intact!
  3. **Full reset (`cluster_count == 0 && tri_count == 0 && prev_instance_count == 0`):** Releases all three buffers cleanly.
  4. **Automatic backend fallback:** When a frame renders with `prev_instance_count == 0`, each backend (`Metal`, `Vulkan`, `DX12`, `WebGPU`) automatically snapshots the previous frame's `DrawInstance[]` poses into `NanitePrevInstanceGpu[]` (defaulting frame 0 to current poses -> zero initial motion vector spike).

---

## 2. True Crack-Free QEM Cluster Group DAG & Continuous Open-World Page Streaming (`WS-8B`)

### 2.1 Pure-Blood Crack-Free Cluster Group DAG Builder (`packages/pora_geometry/nanite_dag.blood`, `caps: []`)

Replaces discrete mesh LODs with a genuine **UE 5.9 Nanite-class Directed Acyclic Graph (DAG)** of connected micro-clusters (`<= 64` vertices, `<= 124` triangles per cluster):

1. **LOD 0 Connected Graph Partitioning:**
   - Build triangle adjacency graph on the cooked mesh (`<= 64` unique vertices and `<= 124` triangles per leaf cluster) via greedy BFS / lowest-valence frontier expansion so each leaf cluster is spatially tight with minimal boundary perimeter.
   - Deduplicate and pack each cluster's vertices (and optional `SkinWeightGpu`s) contiguously into `dag_verts[first_vertex .. first_vertex + vert_count]` and pack triangles as `1 u32` (`pack_nanite_tri(v0, v1, v2)`).
2. **Sibling Cluster Grouping (`2..4` Connected Clusters per Group):**
   - Partition the current LOD level's clusters into **Cluster Groups** of 2–4 spatially adjacent clusters that maximize shared internal boundary edges.
3. **Boundary-Locked Quadric Error Metric (QEM) Edge-Collapse Simplification:**
   - Merge all triangles of the 2–4 sibling clusters in a group into one temporary local mesh.
   - Classify every edge:
     - **Exterior group boundary edges** (incident to another cluster group OR open mesh border): **HARD-LOCKED** (both endpoints receive infinite collapse penalty — their positions & normals are NEVER altered during this group's simplification!).
     - **Interior edges** (including seam edges shared between siblings INSIDE this group!): **FREE TO COLLAPSE** using Garland–Heckbert 4×4 symmetric plane Quadric Error Metric (`Q_v = sum(p * p^T)` + UV/normal continuity weight), decimating to `~50%` triangle count.
   - Record exact maximum geometric collapse error `group_qem_err = max(max_child_error + sqrt(max_quadric_cost), max_child_error + 1e-4)` so error is **strictly monotone increasing** up the DAG!
4. **Parent Cluster Re-Split & Shared Group Sphere Freezing:**
   - Partition the simplified group mesh into `1..2` parent clusters (`<= 64` verts, `<= 124` tris).
   - Compute ONE enclosing bounding sphere `S_parent = (parent_cx, parent_cy, parent_cz, parent_r)` that strictly encloses ALL child clusters' `lod_sphere`s AND all parent vertices (`parent_r = max_child(dist(S_parent.c, child.lod_c) + child.lod_r)`), packed with `pack_f16_ceil_u16`.
   - Stamp **bit-identical** `parent_sphere_err = (S_parent.xyz, group_qem_err)` and `parent_r_f16` onto **every child cluster** in the group, AND stamp `lod_sphere_err = (S_parent.xyz, group_qem_err)` and `lod_r_f16` onto **every parent cluster** produced by the group.
   - Recurse until `1` root cluster remains (`cluster_flags |= NANITE_CLUSTER_ROOT`, `parent_error = 1.0e9`).

#### Mathematical Proof of 0 Cracks, 0 Overlaps, 0 Coplanar Z-Fighting
- **Exact Cut Predicate (identical across CPU verification & GPU `nanite_cull_cs`):**
  For any cluster `c` and camera `eye` with projection scale `proj_y = 0.5 * viewport_h / tan(fov_y / 2)` and pixel error threshold `tau_px = 1.0`:
  ```
  proj_err(sphere_center, sphere_r, err_m) = (err_m * proj_y) / max(length(world_center - eye) - world_r, 0.05)
  draw_cluster(c)  <=>  proj_err(c.lod_sphere, c.self_err) <= tau_px
                     && proj_err(c.parent_sphere, c.parent_err) > tau_px
  ```
- **Why 0 Cracks:** Every sibling cluster in group `G` shares **bit-identical** `(parent_sphere, parent_err)` and evaluates `proj_err(parent) > tau_px` identically — the ENTIRE group switches to/from its parents atomically on the exact same frame! Meanwhile, every exterior seam edge between `G` and any neighbor group `G'` was **hard-locked** during `G`'s QEM simplification, so both sides of any group boundary share **identical vertex positions** regardless of whether `G` or `G'` is at LOD `k` or `k+1`!
- **Why 0 Overlaps / 0 Z-Fighting:** Because `parent_sphere` strictly encloses every child's `lod_sphere` (rounded UP via `pack_f16_ceil_u16`) and `parent_err > child_err`, `proj_err(parent) > proj_err(child)` holds monotonically along EVERY root-to-leaf path in the DAG. Therefore, for EVERY camera position `eye`, **EXACTLY ONE** cluster along every root-to-leaf path satisfies `self_px <= tau_px < parent_px`!

### 2.2 Continuous Open-World Nanite Cluster Page Pool (`packages/pora_world` + `packages/pora_io`)

- **Deletes and replaces discrete 4-ring HLODs (`Near/Mid HLOD1/Far HLOD2/Horizon`)** in `packages/pora_world` with ONE unified **`NaniteWorldPagePool`** backed by **4096-byte NVMe-aligned `.ppak` Nanite Cluster Pages** (`pora_io` / `pora_io_native`).
- Each 4096B page packs `1..4` `NaniteClusterGpu` headers + local vertices + packed triangles aligned to 4096B boundaries for zero-seek `MTLIOCommandQueue` / `io_uring` / Win32 overlapped DMA.
- **Zero-Alloc Streaming Loop (`@budget(max_heap_allocs: 0)`):** traverses `16 km × 16 km` (`256 km²`, `100,000+` props, 64-bit `WorldCoord64` with `>= 128 m` camera-relative origin rebasing) in **`< 0.5 ms` CPU**, promotes/demotes cluster pages smoothly based on screen-space error priority with a hard per-frame page budget (`<= 4` pages / `16 KB` DMA/frame), guaranteeing **0 discrete HLOD ring pops**!

---

## 3. Single-Source Khronos Slang Wave 8 Shaders, Portability Laws & Frozen Slot Tables (`WS-8A`)

### 3.1 Empirically Verified Khronos Slang `2026.24.2` 4-Target Portability Laws
Every new Wave 8 shader (`shaders/nanite_cull.slang`, `shaders/nanite_raster.slang`, `shaders/nanite_shade.slang`, `shaders/nanite_tsr.slang`) MUST satisfy ALL 7 invariants across Metal MSL, Vulkan SPIR-V 1.6 (Lavapipe), DX12 HLSL SM 6.6 (WARP), and Core WebGPU WGSL:

1. **NO `Atomic<uint64_t>` / `uint64_t`:** Fails Core WebGPU WGSL and leaks SPIR-V capabilities `[11 (Int64), 12 (Int64Atomics)]`. Instead, SW micro-triangle rasterization uses **2-pass deterministic 32-bit `RWStructuredBuffer<Atomic<uint>>` (`atomicMin(asuint(z))` -> barrier -> `atomicMax(vis_word)`)** with full 32-bit `D32_FLOAT` precision (zero spinlocks, zero precision loss, SPIR-V caps `[1]` ONLY!).
2. **NO `SV_PrimitiveID`:** Hard compile error `E55202` on WGSL and leaks SPIR-V `Geometry` cap `[2]`. Instead, HW rasterization uses **non-indexed vertex-pull `SV_VertexID / 3u`** (`1× drawIndirect({ vertexCount: 372, instanceCount: hw_count })`), passing `nointerpolation uint vis_word` to `R32_UINT` RT + native `D32_FLOAT` depth (SPIR-V caps `[1, 4427]`, 0 fragment atomics!).
3. **NO `rg16f` / `rg32f` Storage Image Formats:** Empirically verified on `slangc 2026.24.2`: `rg16f` leaks **`OpCapability 49` (`StorageImageExtendedFormats`)** (fails `{1, 50, 4427}` Lavapipe gate) AND triggers WGSL `warning[E31105]`. Motion vectors use **`[[vk::image_format("rgba16f")]] WTexture2D<float4>`** storing `(mv.x, mv.y, reactive, disocclusion)` — `0` warnings, SPIR-V caps `[1]`, 100% portable across all 4 targets!
4. **STRICT `<= 8` Storage Buffers per Shader Stage:** Core WebGPU (`adapter.requestDevice()` default limits) caps `maxStorageBuffersPerShaderStage = 8` (`maxUniformBuffersPerShaderStage = 12`). Every entry point below is explicitly verified at **`<= 8` storage buffers per stage** with **zero duplicate module-level bindings**!
5. **NO Metal Vertex `buffer(10)` Collisions:** `nanite_hw_vis_vs` uses pure storage-buffer vertex pulling with **zero `[[stage_in]]` vertex inputs**.
6. **NO `f16` WGSL Extension & STRICT SPIR-V Caps `<= {1, 50, 4427}`:** All core `.spv` modules (including the 4 new `nanite_*.spv` modules) MUST pass `scripts/compile_shaders.sh`'s `verify_spv_caps` check (`<= {1 (Shader), 50 (StorageImageWriteWithoutFormat), 4427 (DrawParameters)}`) and `check_smoothstep_spec` (`edge0 < edge1`).
7. **Core WebGPU `groupshared` Ceiling (`<= 16 KB`):** SW compute rasterizer caches only `groupshared float4 gs_clip[64]` (`1,024 B << 16,384 B`).

### 3.2 Frozen Binding Tables (Unified Non-Colliding Set 0 / Space 0 / `@group(0)` / Metal Slots)

#### Pass N0: `shaders/nanite_cull.slang` (Unified Module Bindings `0..11`, Zero Collisions!)
- **Entry 1: `nanite_cull_cs` `[numthreads(64, 1, 1)]`** — Evaluates monotone screen-space error cut + frustum + cone + Hi-Z occlusion culling across `(instance_id, cluster_id)` pairs, routes small clusters (`proj_bbox_px <= 32.0` OR `avg_tri_px2 <= 16.0`) to SW queue and large clusters to HW queue, writes indirect draw/dispatch args + page feedback.
  - **Active bindings:** `0, 1, 2, 3, 4, 5, 6, 7, 8` -> `2` Uniforms + `1` Texture + **`6 / 8` Storage Buffers (Core WebGPU SAFE!)**.
- **Entry 2: `nanite_skin_verts_cs` `[numthreads(64, 1, 1)]`** — Pre-skins ONLY visible skinned clusters (`(task.flags_lod_mesh & 2u) != 0u`) into `vertices[static_vert_count + skin_slot64 * 64 + tid]` so ALL downstream raster/shade passes read one unified `vertices[]` buffer.
  - **Active bindings:** `0, 1, 3, 5, 6, 8, 9, 10, 11` -> `2` Uniforms + **`7 / 8` Storage Buffers (Core WebGPU SAFE!)**.

| Binding (`vk::binding(N,0)`) | HLSL (`space0`) | Used By | Class | Declaration | Purpose |
| ---: | --- | --- | --- | --- | --- |
| `0` | `b0` | Cull, Skin | Uniform #1 | `ConstantBuffer<FrameUniforms> u` | 400B frame uniforms |
| `1` | `b1` | Cull, Skin | Uniform #2 | `ConstantBuffer<NaniteCullParams> cull_u` | 64B cull & skinning limits (`static_vert_count`, `proj_y`, `tau_px`) |
| `2` | `t2` | Cull | Texture #1 | `Texture2D<float> hiz_depth` | Previous-frame Hi-Z max-depth pyramid |
| `3` | `t3` | Cull, Skin | Storage | `StructuredBuffer<DrawInstance> instances` | Active frame instances (64B) |
| `4` | `t4` | Cull | Storage | `StructuredBuffer<MeshDescriptorGpu> meshes` | Mesh descriptors (`pad0` -> Nanite cluster range) |
| `5` | `t5` | Cull, Skin | Storage | `StructuredBuffer<NaniteClusterGpu> nanite_clusters` | 96B Nanite DAG clusters |
| `6` | `u6` | Cull, Skin | Storage RW | `RWStructuredBuffer<NaniteDrawTaskGpu> vis_tasks` | Unified visible cluster table (`[0..16383]`, indexed by `vis_slot_id`) |
| `7` | `u7` | Cull | Storage RW | `RWStructuredBuffer<uint> queues_packed` | `[0..16383]` = HW `vis_slot_id` list; `[16384..32767]` = SW `vis_slot_id` list |
| `8` | `u8` | Cull, Skin | Storage RW | `RWStructuredBuffer<Atomic<uint>> counters_and_args` | `[0]=vis_cnt, [1]=hw_cnt, [2]=sw_cnt, [3]=culled_cnt, [4]=tris_cnt, [5]=skin_slot_cnt, [8..11]=HW DrawIndirect(372,hw,0,0), [12..14]=SW DispatchIndirect(sw,1,1), [16..4095]=page_req_bits` |
| `9` | `t9` | Skin | Storage | `StructuredBuffer<SkinWeightGpu> skin_weights` | 32B per-vertex skin weights (aligned 1:1 with `vertices`) |
| `10` | `t10` | Skin | Storage | `StructuredBuffer<BoneMatGpu> bone_palettes` | 48B live 3×4 bone matrices |
| `11` | `u11` | Skin | Storage RW | `RWStructuredBuffer<VertexGpu> vertices` | Unified pool vertices (static `[0..S-1]` + pre-skinned scratch tail `[S..]`) |

#### Pass N1: `shaders/nanite_raster.slang` (Unified Module Bindings `0..12`, Zero Collisions!)
- **HW Path (`nanite_hw_vis_vs` + `nanite_hw_vis_fs`):** Dispatched via `1× drawIndirect({ vertexCount: 372, instanceCount: hw_count, firstVertex: 0, firstInstance: 0 })`. `tri_id = SV_VertexID / 3u`; `corner = SV_VertexID % 3u`; triangles `>= cluster.tri_count` emit degenerate `(0,0,2,1)` clipped off-screen. Outputs `R32_UINT` `vis_word = pack_nanite_vis_word(vis_slot_id, tri_id)` + hardware `D32_FLOAT` depth (`LessEqual` depth test).
  - **Active bindings:** `0..6` -> `1` Uniform + **`6 / 8` Storage Buffers**.
- **SW Path (`nanite_sw_depth_cs` -> UAV barrier -> `nanite_sw_vis_cs`, `[numthreads(64, 1, 1)]`):** Dispatched via `dispatchIndirect(sw_count, 1, 1)` (1 workgroup = 1 micro-cluster). Loads `<= 64` vertices into `groupshared float4 gs_clip[64]` (`1 KB`), loops over `<= 124` triangles, edge-function rasterizes pixel centers inside clipped bbox:
  - Pass 1 (`nanite_sw_depth_cs`): `vis_sw_depth[px].min(asuint(z_ndc))` (exact `D32_FLOAT` bit-order since `z_ndc in [0, 1]`).
  - Pass 2 (`nanite_sw_vis_cs`): `if (asuint(z_ndc) == vis_sw_depth[px].load()) vis_sw_id[px].max(pack_nanite_vis_word_sw(vis_slot_id, tri_id))` (deterministic tie-break, bit 31 = `NANITE_VIS_SW_BIT`, zero spinlocks!).
  - **Active bindings:** SW Depth `0..7` (**`7 / 8` Storage Buffers**); SW Vis `0..8` (**`8 / 8` Storage Buffers**).
- **Merge Pass (`nanite_vis_merge_cs`, `[numthreads(8, 8, 1)]`):** Compares `hw_depth (D32F)` vs `asfloat(vis_sw_depth[px])` and writes winning `(vis_word, min_depth)` into canonical `merged_vis_out (R32_UINT)` + `merged_depth_out (R32_FLOAT)`.
  - **Active bindings:** `0, 7..12` -> `1` Uniform + **`2 / 8` Storage Buffers** + `4` Textures.

| Binding (`vk::binding(N,0)`) | HLSL (`space0`) | Used By | Class | Declaration |
| ---: | --- | --- | --- | --- |
| `0` | `b0` | HW VS, SW CS, Merge | Uniform #1 | `ConstantBuffer<FrameUniforms> u` |
| `1` | `t1` | HW VS, SW CS | Storage #1 | `StructuredBuffer<DrawInstance> instances` |
| `2` | `t2` | HW VS, SW CS | Storage #2 | `StructuredBuffer<NaniteClusterGpu> nanite_clusters` |
| `3` | `t3` | HW VS, SW CS | Storage #3 | `StructuredBuffer<NaniteDrawTaskGpu> vis_tasks` |
| `4` | `t4` | HW VS, SW CS | Storage #4 | `StructuredBuffer<uint> queues_packed` |
| `5` | `t5` | HW VS, SW CS | Storage #5 | `StructuredBuffer<VertexGpu> vertices` |
| `6` | `t6` | HW VS, SW CS | Storage #6 | `StructuredBuffer<uint> nanite_packed_tris` |
| `7` | `u7` | SW Depth, SW Vis, Merge | Storage RW #7 | `RWStructuredBuffer<Atomic<uint>> vis_sw_depth` (cleared to `0x3F800000u` = `1.0f`) |
| `8` | `u8` | SW Vis, Merge | Storage RW #8 | `RWStructuredBuffer<Atomic<uint>> vis_sw_id` (cleared to `0u`; bit 31 = `NANITE_VIS_SW_BIT`) |
| `9` | `t9` | Merge CS | Texture #1 | `Texture2D<uint> hw_vis_tex` (`R32_UINT` HW VisBuffer RT) |
| `10` | `t10` | Merge CS | Texture #2 | `Texture2D<float> hw_depth_tex` (`D32_FLOAT` HW Depth) |
| `11` | `u11` | Merge CS | StorageTex #1 | `[[vk::image_format("r32ui")]] WTexture2D<uint> merged_vis_out` |
| `12` | `u12` | Merge CS | StorageTex #2 | `[[vk::image_format("r32f")]] WTexture2D<float> merged_depth_out` |

#### Pass N2: `shaders/nanite_shade.slang` (`nanite_material_shade_cs`, `[numthreads(8, 8, 1)]`)
Deferred Visibility Buffer Material Shader + Open MIT 8:1 `NB-SVT` Decoder + `RGBA16F` Motion Vector Generator.
- **Active bindings:** `2 / 12` Uniform Buffers + **`8 / 8` Storage Buffers** + `4` Sampled Textures + `2` Storage Textures (**100% Core WebGPU, Metal, Vulkan, DX12 SAFE!**).

| Binding (`vk::binding(N,0)`) | HLSL (`space0`) | Class | Declaration | Purpose |
| ---: | --- | --- | --- | --- |
| `0` | `b0` | Uniform #1 | `ConstantBuffer<FrameUniforms> u` | 400B frame uniforms (`vp`, `prev_vp`, `jitter`, lighting, `diag_mode`) |
| `1` | `b1` | Uniform #2 | `ConstantBuffer<NbSvtWeightsUbo> nb_weights_u` | 1040B (`NbSvtWeightsGpu mats[16]` + `uint4 atlas_dims`) |
| `2` | `t2` | Texture #1 | `Texture2D<uint> merged_vis_tex` | Canonical `R32_UINT` VisBuffer (bit 31 = `NANITE_VIS_SW_BIT`) |
| `3` | `t3` | Texture #2 | `Texture2D<float> vsm_depth_tex` | Cached 2048×2048 D32F VSM |
| `4` | `t4` | Texture #3 | `Texture2D<float4> gi_ao_tex` | Radiance Cascades GI + GTAO |
| `5` | `t5` | Texture #4 | `Texture2D<float4> rt_shadow_refl_tex` | HW/SW RT reflections + sun shadow |
| `6` | `t6` | Storage #1 | `StructuredBuffer<DrawInstance> instances` | Active instances (64B) |
| `7` | `t7` | Storage #2 | `StructuredBuffer<NanitePrevInstanceGpu> prev_instances` | Previous-frame poses (32B) for object-space motion vectors |
| `8` | `t8` | Storage #3 | `StructuredBuffer<NaniteDrawTaskGpu> vis_tasks` | Visible tasks (16B) |
| `9` | `t9` | Storage #4 | `StructuredBuffer<NaniteClusterGpu> nanite_clusters` | Cluster headers (96B) |
| `10` | `t10` | Storage #5 | `StructuredBuffer<VertexGpu> vertices` | Unified static + pre-skinned vertices (32B) |
| `11` | `t11` | Storage #6 | `StructuredBuffer<uint> nanite_packed_tris` | Packed triangles (`1 u32`/tri) |
| `12` | `t12` | Storage #7 | `StructuredBuffer<NbSvtBlockGpu> nb_svt_blocks` | 8:1 Neural-Block SVT 16B blocks (`1 B/texel`) |
| `13` | `t13` | Storage #8 | `StructuredBuffer<PointLightGpu> lights` | Active MegaLights (1024 max) |
| `14` | `u14` | StorageTex #1 | `[[vk::image_format("rgba16f")]] WTexture2D<float4> hdr_out` | Primary HDR lit color (or diag modes `0..13`) |
| `15` | `u15` | StorageTex #2 | `[[vk::image_format("rgba16f")]] WTexture2D<float4> motion_out` | Per-pixel `(mv_u, mv_v, reactive, disocclusion)` — zero WGSL warnings, SPIR-V caps `[1]`! |

#### Pass N3: `shaders/nanite_tsr.slang` (`nanite_tsr_resolve_cs`, `[numthreads(8, 8, 1)]`)
Clean-room 100% MIT Temporal Super Resolution (`50%..100%` render scale -> native output resolution, 3×3 YCoCg variance clamp, 5-tap Catmull-Rom history filter, velocity-dilated `RGBA16F` motion reprojection, reactive/disocclusion alpha weighting).
- **Active bindings:** `1` Uniform Buffer + **`0 / 8` Storage Buffers** + `4` Sampled Textures + `1` Sampler + `1` Storage Texture.

| Binding (`vk::binding(N,0)`) | HLSL (`space0`) | Class | Declaration | Purpose |
| ---: | --- | --- | --- | --- |
| `0` | `b0` | Uniform #1 | `ConstantBuffer<FrameUniforms> u` | 400B uniforms (`jitter_prev_jitter`, `viewport_counts`, `diag_mode`) |
| `1` | `t1` | Texture #1 | `Texture2D<float4> curr_hdr` | Current jittered HDR frame (render resolution) |
| `2` | `t2` | Texture #2 | `Texture2D<float4> motion_tex` | Per-pixel `RGBA16F` `(mv_u, mv_v, reactive, disocclusion)` |
| `3` | `t3` | Texture #3 | `Texture2D<float> curr_depth` | Canonical `R32_FLOAT` merged depth (for 3×3 closest-depth velocity dilation) |
| `4` | `t4` | Texture #4 | `Texture2D<float4> history_hdr` | Previous frame resolved HDR history (`RGBA16F`, `1×1` black on frame 0) |
| `5` | `s5` | Sampler #1 | `SamplerState linear_clamp` | Bilinear clamp sampler for 5-tap Catmull-Rom history reconstruction |
| `6` | `u6` | StorageTex #1 | `[[vk::image_format("rgba16f")]] WTexture2D<float4> tsr_out` | Temporally super-resolved HDR output -> feeds Bloom + AgX + RCAS! |

### 3.3 Open MIT 8:1 Neural-Block SVT (`NB-SVT`) Compression & Decoder Proof
- **Legacy Dual `RGBA8` Atlas (`512 × 512`):** `albedo_rough (1,048,576 B)` + `normal_cavity (1,048,576 B)` = **`2,097,152 B` (`2,048 KB` = `8.0 B/texel`)**.
- **Wave 8 `NB-SVT` (`512 × 512` = `128 × 128` 4×4 blocks):** `16,384 × 16 B` (`NbSvtBlockGpu`) + `16 × 64 B` (`NbSvtWeightsGpu`) = **`263,168 B` (`257 KB` = `1.004 B/texel`)** -> **`7.97×` (~8:1) VRAM reduction**!
- **On-GPU Decoder (`decode_nb_svt_block` in `shaders/pora_common.slang`):** 12 ALU instructions, zero `f16`/tensor extensions, decodes all 8 PBR channels (`albedo.rgb`, `roughness`, `ts_normal.xyz`, `cavity`, `edge_wear`) with deterministic bit-exact parity across Metal 4, Vulkan 1.4 Lavapipe, DX12 SM 6.6 WARP, and Core WebGPU!

---

## 4. `pora zoom-audit` (`1m -> 500m`) CLI & 18th MCP Tool Contract (`WS-8D`)

- **CLI:** `./out/pora zoom-audit [out_dir] [frames=32] [w=1280] [h=720] [backend=auto|metal|vulkan|dx12]`
- **MCP Tool #18 (`pora_zoom_audit`):** `{ out_dir?: string, frames?: integer (default 32), width?: integer, height?: integer, backend?: string, mode?: string ("beauty"|"clusters"|"tris"|"nanite_rast") }`
- **Deterministic Logarithmic Pull-Back Trajectory:**
  For frame `i in 0..frames-1`, `t = i / (frames - 1)`, camera distance `d(i) = 1.0 * pow(500.0, t)` (`1.0 m -> 500.0 m` smoothly along the courtyard/crypt hero axis with zero sudden jumps).
- **Structured JSON Output & Automated Pass Invariants:**
  ```json
  {
    "ok": true,
    "backend": "metal",
    "frames": 32,
    "dist_min_m": 1.0,
    "dist_max_m": 500.0,
    "near_tris": 185000,
    "far_tris": 2400,
    "monotonic_tri_drop": true,
    "sw_clusters_peak": 420,
    "hw_clusters_peak": 180,
    "hybrid_sw_hw_active": true,
    "crack_pixels": 0,
    "pso_compiles": 0,
    "nb_svt_vram_kb": 257,
    "avg_gpu_ms": 3.4
  }
  ```
  Verified externally by `uidiff motion <out_dir> --format json` asserting **`stutter=0, teleports=0`**!

---

## 5. Strictly Disjoint Wave 8 4-Workstream Ownership Matrix & Quantitative Exit Gates

After Phase 8.0 is verified by `@verifier-8` and committed on `main`, **4 parallel workers** execute in isolated `wave8/*` git worktrees with **ZERO file collisions** (100% aligned with `#183`):

| Workstream | Branch | Exclusive Owned Files / Directories |
| --- | --- | --- |
| **WS-8A (`gpu-nanite-tsr` — GPU Nanite VisBuffer Hybrid SW/HW Raster, 8:1 NB-SVT Decoder & Clean-Room TSR)** | `wave8/nanite-gpu` | `shaders/*.slang` (incl. NEW `nanite_cull.slang`, `nanite_raster.slang`, `nanite_shade.slang`, `nanite_tsr.slang`; excl. frozen `shaders/pora_common.slang`), `scripts/compile_shaders.sh`, `packages/pora_metal/**`, `packages/pora_vulkan/**`, `packages/pora_dx12/**`, `packages/pora_rhi/render_graph.blood`, `packages/pora_rhi/rhi_tests.blood` |
| **WS-8B (`dag-world-nbsvt` — True Crack-Free QEM Cluster Group DAG, NB-SVT 8:1 Encoder & Continuous Open-World Nanite Page Streaming)** | `wave8/nanite-dag-world` | `packages/pora_geometry/**` (incl. NEW `nanite_dag.blood`), `packages/pora_assets/**` (incl. NEW `nb_svt_encoder.blood`), `packages/pora_world/**` (DELETE discrete 4-ring HLODs -> unified `.ppak` Nanite Cluster Page Pool!), `packages/pora_io/**`, `packages/pora_io_native/**`, `sim_fuzz/**` |
| **WS-8C (`live-mt-jobs` — Multi-Threaded `pora_jobs` Parallel Animation/IK, Physics & Scene Loops)** | `wave8/live-mt-jobs` | `packages/pora_jobs/**`, `packages/pora_anim/**`, `packages/pora_physics/**`, `packages/pora_scene/**` (excl. frozen ABI structs) |
| **WS-8D (`web-mcp-nanite` — Browser WebGPU Nanite + NB-SVT + TSR Parity, `pora zoom-audit` CLI + 18th MCP Tool & `<= 256 KB` WASM)** | `wave8/web-mcp-nanite` | `packages/pora_cli/**`, `packages/pora_web/**`, `web/*`, `scripts/verify_webgpu_parity.mjs` |
| **Phase 8.5 (`nanite-architect` — Merge, Live `ArenaGame` Nanite/MT/Respawn Integration, 1080p Showcase Reel & Final 3-OS CI Gate)** | `main` (post-merge) | `packages/pora_game_survivors/**`, `scripts/verify_all.sh`, `.github/workflows/ci.yml`, `README.md`, `docs/*` |

> **Phase 8.0 Freeze Rule:** No Wave 8 workstream modifies `packages/pora_rhi/rhi.blood`, `packages/pora_rhi/gpu_mesh_pool.blood`, `shaders/pora_common.slang`, `shaders/pora_abi_gen.*`, or `docs/WAVE8_ABI_CONTRACT.md` without an explicit `@nanite-architect` ABI revision.

### Quantitative Wave 8 Exit Gates
1. **Crack-Free Continuous Nanite DAG:** 100% of arena & open-world meshes partitioned into `<= 64`-vert / `<= 124`-tri QEM Cluster Group DAGs; **0 cracks, 0 overlaps, 0 coplanar Z-fighting** proven analytically in `pora_geometry` tests AND visually across `1.0 m -> 500.0 m` in `pora zoom-audit` (`uidiff motion` **`stutter=0, teleports=0`**).
2. **Genuine Hybrid SW/HW GPU Visibility Buffer:** Both `nanite_sw_clusters > 0` and `nanite_hw_clusters > 0` on live 1080p frames; Modes `5` (`clusters`), `11` (`tris`), `12` (`nanite_rast`), `13` (`motion`) render real GPU Visibility Buffer & velocity data across all 4 backends.
3. **Open MIT 8:1 `NB-SVT`:** Real `>= 7.5×` VRAM savings (`<= 260 KB` vs `2,048 KB` raw dual-`RGBA8` at `512×512`) with on-GPU micro-MLP decoding on all 4 backends.
4. **Live Multi-Threaded `pora_jobs` & `< 0.1 ms` `pora_io` Respawn:** `mt_worker_threads >= 2` measurable speedup in live `ArenaGame`, `pora_anim`, `pora_physics`, `pora_scene`, and `pora_world` loops with **bit-identical** FNV-1a checksums vs `PORA_THREADS=1`, and `< 100 us` zero-alloc death respawn.
5. **Performance, WASM & 4-Backend Parity:**
   - Apple M5 Pro 1080p UltraAAA HW Metal RT + Nanite + NB-SVT + TSR **`<= 5.5 ms`** (`>= 180 FPS`), `0` runtime PSO compiles.
   - `CompetitiveEsports` 1080p **`<= 2.0 ms`** (`>= 500 FPS`), `0` runtime PSO compiles.
   - `web/pora_web.wasm <= 250,000 B` on macOS (**`<= 262,144 B` / 256 KB** hard Linux CI cap).
   - 4-backend parity (Metal 4 vs Vulkan 1.4 Lavapipe vs DX12 SM 6.6 WARP vs Browser WebGPU): literal **`boxes=[]`** (`fg_iou >= 0.999`).
   - 3-OS GitHub Actions CI (`macOS + Linux + Windows + WebGPU`): **4/4 GREEN**.
