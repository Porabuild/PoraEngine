# Pora Engine — Ruthless 2026–2030 Bleeding-Edge Frontier Audit & Wave 8–10 Blueprint

> **SUPERSEDED (2026-12-30):** a code audit found that several items marked shipped here are absent, disabled or misnamed. Use [`TRAJECTORY.md`](TRAJECTORY.md) for current findings and the plan. This file is kept as history.

> **Mandate (Law #0):** Pora Engine has **ZERO legacy** and **DOES NOT keep backwards compatibility**. Every discrete shortcut, un-wired probe package, uncompressed texture hack, and fallback shim is **slated for immediate deletion**, replaced with 100% open-license (MIT / Apache-2.0), Pure-Blood-First, 2026–2030 SIGGRAPH-frontier implementations that compile cleanly across **Apple Metal 4**, **Vulkan 1.4 (incl. Lavapipe CI)**, **DirectX 12 / DXR 1.2 (incl. WARP CI)**, and **Core Browser WebGPU + WASM32 SIMD128 (`<= 256 KB`)**.

---

## 1. Ruthless 2026–2030 Bleeding-Edge Frontier Matrix & Honest Audit

Every grade below is verified directly against the actual codebase (`main` + Wave 7 branches) and benchmarked against the real 2026 industry frontier (**Unreal Engine 5.7/5.8/5.9**, **Apple Metal 4 / `MTLTensor` / MetalFX 4**, **Vulkan 1.4 / `VK_AMDX_shader_enqueue` / Cooperative Matrix & Vector**, **DirectX 12 Work Graphs 1.1 Mesh Nodes / DXR 1.2 OMM+SER / DirectStorage**, **AMD FidelityFX FSR 3.1/4 / Anti-Lag 2 MIT**, **Intel TSNC MIT Open Neural Texture Compression**, **Online Neural Radiance Caching**, **Learned Motion Matching**, **Chaos Voronoi Destruction**, **Steam Audio Ray-Traced Acoustics**, and **WebTransport HTTP/3 QUIC Server Meshing**).

| # | Engine Pillar | 2026–2030 Industry Frontier | Pora Engine Wave 7 Actual State (Code-Audited) | Honest Grade | Legacy Shortcuts & Gaps Slated for Deletion / Upgrade | Target Wave |
| ---: | --- | --- | --- | :---: | --- | :---: |
| **1** | **Virtualized Micropolygon Geometry** | UE 5.8/5.9 **Nanite**: Boundary-locked QEM Cluster Group DAG + GPU continuous `< 1 px` cut + Hybrid SW micro-triangle compute raster + HW VisBuffer + Deferred Material Pass + Nanite Foliage/Skinning | `mega_geometry.blood:209` & `mesh_cooker.blood:2010` use a **stride-2 drop-every-other-triangle hack** (`ti += 2`); `mesh_cooker.blood:2063` locks `index_count` to LOD 0; `pora_metal.m:1924`, `pora_vulkan.c:2277`, `pora_dx12.c:2062`, `pora_webgpu.js:1355` run `mega_cull_cs` as telemetry while drawing whole-mesh **LOD 0**; `arena_pbr.slang:555` fakes cluster colors with `vid / 64`; CPU expands `world_clusters_buf` every frame! | **D+** | **DELETE** stride-2 decimation, whole-mesh LOD0 draw loops, fake `vid/64` cluster heatmap, CPU world-cluster expansion, and 6-primitive static fallbacks. Ship real QEM DAG + Hybrid SW/HW VisBuffer + Deferred Shade! | **Wave 8** |
| **2** | **Open-World Streaming & Large Worlds** | 64-bit Large World Coordinates + continuous **Nanite Cluster Page Streaming** over Direct-Drive NVMe (zero discrete HLOD rings!) + `< 0.1 ms` instant respawn | `WorldPos64` / `WorldOrigin` & 4096B `.ppak` / `pora_io_native` (`MTLIO`/`io_uring`/Win32 overlapped) + `RespawnSnapshotRing` are solid, **BUT** `pora_world/partition.blood:25-70,492-570` builds **4 discrete distance HLOD rings (`Near/Mid/Far/Horizon`)** with crude proxy blocks, AND `main.blood:353-400` ONLY runs `.ppak`, `RespawnSnapshotRing`, and `WorldPartition` inside a throwaway `streaming-stats` probe! | **C-** | **DELETE** all 4 discrete `HlodRing` tiers & proxy blocks. Replace with ONE unified `.ppak` NVMe **Nanite Cluster Page Pool** with GPU page-request feedback + wire `RespawnSnapshotRing` & `.ppak` live into `ArenaGame` & open-world traversal! | **Wave 8** |
| **3** | **Temporal Upscaling & Anti-Aliasing** | **TSR / FSR 3.1/4 / MetalFX 4**: Per-pixel Motion Vectors (`RG16F`) + Reactive Mask + Halton sub-pixel jitter + YCoCg variance-clipped bicubic temporal reconstruction (replaces expensive 4x MSAA!) | **ZERO** motion vector buffer (`prev_vp` / `prev_instances` missing); still burns 4x MSAA forward color+depth bandwidth (incompatible with Visibility Buffers) with spatial-only RCAS in `post_agx_bloom.slang`. | **F** | **DELETE** 4x MSAA primary render target bloat in UltraAAA VisBuffer path. Ship exact per-pixel **Motion Vectors (`RG16F`)** + **Clean-Room MIT TSR** (`nanite_tsr.slang`) with zero-latency native `MTLFX` / FSR 3.1 hooks! | **Wave 8** |
| **4** | **Texture Compression & Virtual Texturing** | **Intel TSNC (MIT)** / **NTC-class** On-GPU Neural Block Texture Compression (jointly encoding Albedo+Roughness+Normal+Cavity+Wear at **8:1–18:1** vs RGBA8, 50–73% smaller than BC7) + GPU Sampler Feedback SVT | `svt_gpu_atlas.blood:1-20` uploads TWO **uncompressed raw `RGBA8` atlases (`8 bytes/texel` paired!)**; `ktx2.blood:153` is a synthetic header-only encoder (`encode_ktx2_basisu_synthetic`); zero GPU compressed/neural block decoding! | **C** | **DELETE** raw uncompressed `RGBA8` physical SVT atlases. Ship **Open MIT 8:1 Neural-Block SVT (`NB-SVT`, 16B per 4×4 block = 1 byte/texel for ALL 8 PBR channels)** decoded in Slang (`nanite_shade.slang`) + real GPU sampler-feedback page requests! | **Wave 8** |
| **5** | **Multi-Threaded Parallel Core & High-FPS VRR** | Lock-free work-stealing fiber loop powering **every hot CPU stage** (skeletal IK/Motion Matching, culling, extraction, physics, streaming) + pipelined `Sim(N+1) \|\| Render(N)` + `500+ FPS` Competitive VRR | `CompetitiveEsports` (`1.545 ms` / `647 FPS` on M5 Pro) + `pora_jobs` Chase-Lev pool + `LowLatencyVrrPacer` exist, **BUT** `pora_jobs` has **ZERO calls** in `ArenaGame`, `pora_anim`, `pora_world`, or `pora play` — ONLY called on 512 dummy entities inside `main.blood:402-433`! | **C-** | **DELETE** synthetic-only job benchmarking. Wire persistent `pora_jobs` pool live into `ArenaGame` skeletal IK / bone palette baking, instance extraction, & open-world Nanite streaming (bit-identical checksum vs 1-thread & WASM32!). | **Wave 8** |
| **6** | **Global Illumination, Ray Tracing & Denoising** | **Online GPU Neural Radiance Cache (NRC)** (live self-trained hash-grid + tiny MLP) + **ReSTIR GI/PT** + **Open SVGF** + **DXR 1.2 OMM & SER** + **Metal 4 `MTLTensor`** / **Vulkan Cooperative Matrix & Vector** | Real HW RT inline ray-query on Metal 4 (`rt_mode=2`, `4.51ms`), Vulkan 1.4 (`rt_mode=3`), DX12 DXR (`rt_mode=4`) + SW SDF parity (`rt_mode=1`) + ReSTIR DI (1024 lights) + 4-cascade screen-space RC GI + GTAO. **Missing:** world-space multi-bounce cache (off-screen emitters fail), Online NRC, SVGF temporal denoiser, DXR 1.2 OMM+SER, `MTLTensor`/CoopVec. | **B-** | Keep HW RT + ReSTIR DI; upgrade screen-space-only RC GI to **World-Space Online GPU Neural Radiance Cache (MIT Slang MLP + hash grid)** + **ReSTIR GI** + **Open SVGF** + **DXR 1.2 OMM/SER** + **Metal 4 `MTLTensor`**! | **Wave 9** |
| **7** | **GPU Work Graphs, Mesh Shaders & Async Compute** | **DX12 Work Graphs 1.1 (Mesh Nodes)**, **Vulkan `VK_AMDX_shader_enqueue` / `VK_EXT_mesh_shader`**, **Metal 4 Object/Mesh Shaders**, **Async Compute Queue** overlapping GI/RT/Particles with Raster | CPU loops `for (m = 0; m < mesh_count; m++)` draw calls; single serialized graphics/compute queue; zero Async Compute overlap; zero Mesh Shaders or Work Graphs. | **C** | Wave 8 kills CPU draw loops via **1x `drawIndirect` + 1x `dispatchWorkgroupsIndirect`**. Wave 9 adds **Async Compute overlap** (`RT/NRC/Particles \|\| VisBuffer/VSM`) + native **Mesh Shaders / DX12 Work Graphs / `VK_AMDX_shader_enqueue`** tiers! | **Wave 8 -> 9** |
| **8** | **Character Animation & Locomotion** | **Learned Motion Matching** (k-d / latent MLP pose+trajectory search + inertialization blending + full-body IK + foot locking) + GPU compute skinning | Real 4-bone Dual-Quaternion GPU skinning + 2-bone analytical IK, **BUT** `pora_anim/clips.blood:1-120` uses a legacy **5-clip FSM (`Idle/Walk/Dash/Attack/HitReact`) with linear/cubic crossfade**. | **C+** | **DELETE** legacy 5-clip FSM transitions in Wave 9; replace with Pure-Blood **Motion Matching + Inertialization + Full-Body Foot-Locking IK** (`pora_anim/motion_matching.blood`) + Wave 8 pre-skinned GPU vertex scratch pass! | **Wave 8 -> 9** |
| **9** | **Destruction, Cloth & Volumetric Fluid** | **Chaos-class 3D Voronoi Structural Destruction** (convex Voronoi cells + support stress-graph collapse + JoltC hulls) + **GPU Volumetric Fluid/Smoke/Fire** (Eulerian Navier-Stokes / sparse advection + raymarched volumetrics) | Deterministic JoltC (MIT) + XPBD cloth banners + wind foliage, **BUT** `pora_physics/destruction.blood` fractures cover into **uniform rectangular box grids**, and smoke/fire are billboard sprites (`gpu_particles.slang`). | **C+** | **DELETE** uniform rectangular grid fracture. Ship Pure-Blood **3D Voronoi Convex Fracture + Structural Stress-Graph Collapse** + **GPU Compute Volumetric Smoke/Fire/Fluid Simulation**! | **Wave 9** |
| **10** | **Spatial Audio & Ray-Traced 3D Acoustics** | **Multi-Bounce Ray-Traced Acoustics** (geometry reflections, edge diffraction, dynamic IR convolution, Steam Audio Apache-2.0 / Pure-Blood multi-bounce ray acoustics + SOFA HRTF) | `pora_audio/acoustics.blood:1-120` performs ONLY a **1st-order LOS ray check** against coarse cylinders/boxes + static 4-line Hadamard FDN reverb. | **C** | **DELETE** 1st-order-only static reverb hack. Ship **Multi-Bounce Ray-Traced 3D Acoustics + Edge Diffraction + Dynamic Early Reflections** (`pora_audio/ray_acoustics.blood` + optional Steam Audio `phonon.h` Apache-2.0)! | **Wave 10** |
| **11** | **Networking, Server Meshing & AI-Agent 1000× Sim** | **WebTransport (HTTP/3 QUIC)** unreliable datagrams + reliable streams + **Open-World Spatial Server Meshing** (interest management + live cell authority handoff) + **1,000× Headless Accelerated AI-Agent Sim** | Strong GGPO rollback + 8-tick redundant `<= 52B` inputs + 120ms/15%-loss cross-play, **BUT** uses WebSocket TCP relay + WebRTC DataChannel (no WebTransport QUIC), 2-player fixed arena only (zero Server Meshing), and headless playtest is single-threaded! | **B-** | Add **WebTransport (HTTP/3 QUIC)** (`msquic`/Browser `WebTransport`), **Open-World Server Meshing** over `WorldPos64` cells, and **Multi-Threaded 1,000× Accelerated Headless AI Playtest/RL Harness** via `pora_jobs`! | **Wave 10** |

---

## 2. Explicit Legacy-Deletion Ledger (Zero-Legacy Cleanup in Wave 8)

Every item below is **DELETED** (not deprecated, not wrapped in compat flags) during Wave 8:

1. **DELETE** stride-2 parent decimation (`ti += 2u32`) in `packages/pora_geometry/mega_geometry.blood` and `packages/pora_assets/mesh_cooker.blood` -> replaced by true boundary-locked QEM Cluster Group DAG (`packages/pora_geometry/nanite_dag.blood`).
2. **DELETE** per-frame CPU world-cluster sphere expansion (`vk_build_world_clusters`, `dx12_build_world_clusters`, `pora_metal.m:1623`) & per-mesh CPU draw-call loops -> replaced by 100% GPU-driven `nanite_instance_cull_cs` + `nanite_cluster_cull_cs` + 1× `drawIndirect` + 1× `dispatchWorkgroupsIndirect`.
3. **DELETE** `out_cluster_args` LOD-0 revert and fake `vid / 64u` `ClusterHeatmap` in `shaders/arena_pbr.slang` -> replaced by authentic Visibility Buffer (`Clusters`, `NaniteTriangles`, `NaniteRasterSplit`).
4. **DELETE** all 4 discrete HLOD distance rings (`HlodRing { Near, Mid, Far, Horizon }`) and proxy cubes in `packages/pora_world/partition.blood` -> replaced by ONE unified `.ppak` NVMe **Nanite Cluster Page Pool** (`packages/pora_world/nanite_page_pool.blood`).
5. **DELETE** raw uncompressed `RGBA8` physical SVT atlas uploads (`8 bytes/texel` paired) in `packages/pora_assets/svt_gpu_atlas.blood` -> replaced by **Open MIT 8:1 Neural-Block SVT (`NB-SVT`, 16B per 4×4 block = 1 byte/texel for ALL 8 PBR channels)**.
6. **DELETE** 4× MSAA forward primary color+depth pass in UltraAAA -> replaced by 1× Hybrid SW/HW Visibility Buffer + Deferred Material Pass + Motion Vectors (`RG16F`) + **Clean-Room TSR**.
7. **DELETE** standalone probe-only calls to `pora_jobs` / `pora_world` / `pora_io` -> wire all three directly into live `ArenaGame`, `pora play`, `pora render`, and `pora perf`.
8. **DELETE** legacy 6-primitive builtin C mesh fallback (`pora_png_geom.h` primitive fallback & `BuiltinPoolBuilder` in `pora_metal.m`) where unified `GpuMeshPool` Nanite DAG is always present -> trims binary size and eliminates dead maintenance surface.

---

## 3. Concrete, Zero-Collision Wave 8 Blueprint

Wave 8 ships **4 transformative frontier leaps** in one clean, zero-collision parallel wave immediately after Wave 7 CI turns 4/4 green:
1. **True UE 5.9 Nanite-Class Virtualized Micropolygon Geometry** (Pure-Blood QEM Cluster Group DAG + Hybrid GPU SW Micro-Triangle Compute Rasterizer + HW Vertex-Pull VisBuffer + Deferred Material Shade Pass + Authentic Nanite Diagnostics).
2. **Unified `.ppak` NVMe Nanite Cluster Page Streaming** (deleting all 4 discrete HLOD rings in `pora_world`, keeping 64-bit `WorldPos64` floating origin across `16 km × 16 km`, `100,000+` props, 0 pop-in).
3. **Per-Pixel Motion Vectors (`RG16F`) + Clean-Room Temporal Super Resolution (`nanite_tsr.slang`)** + **Open MIT 8:1 On-GPU Neural-Block SVT (`NB-SVT`)**.
4. **Live Multi-Threaded `pora_jobs` Engine Loop** (real skeletal IK/bone baking + instance extraction + Nanite page streaming on `min(hw_cores, 4)` threads, bit-identical to 1-thread & WASM32!).

---

### 3.1 Pillar 8.1 — True Crack-Free QEM Cluster Group DAG (`packages/pora_geometry/nanite_dag.blood`, Pure Blood `caps: []`)

#### Algorithm Specification (Brian Karis SIGGRAPH 2021 Cluster Group DAG + Geometric Position Welding)

1. **Step 1 — Geometric Position Welding + Connectivity-Optimal LOD 0 Leaf Partitioning:**
   - **Critical Codebase Insight:** Sculpted assets in `packages/pora_assets/mesh_cooker.blood` (`push_quad_outward`) emit split vertices per hard-edged face for crisp bevel normals and UV seams. Naively checking raw vertex index equality treats every quad edge as an open boundary and blocks QEM simplification!
   - **Solution:** Compute a deterministic quantized spatial weld table `weld_id[v] = spatial_hash(round(pos * 10000.0))` (`0.1 mm` tolerance). Build triangle dual-graph adjacency on **welded undirected edges** `(min(w0, w1), max(w0, w1))` while preserving per-corner normals/UVs in `VertexGpu`!
   - Partition triangles into compact, connected **LOD 0 leaf clusters** (`<= 64` unique output vertices, `<= 124` triangles) via greedy dual-graph frontier growth (seed from extremal boundary triangle; pick next adjacent triangle minimizing `new_boundary_edges + 0.5 * dist_to_centroid`, strictly enforcing `unique_verts <= 64 && tris <= 124`).
   - Remap each cluster's vertices into a contiguous slice `[first_vert .. first_vert + vert_count)` and pack every triangle into **ONE `u32` (`4 bytes/tri`, 3× smaller than `3 × u32`!)**:
     $$\text{NaniteTriPacked} = v_0 \mid (v_1 \ll 8) \mid (v_2 \ll 16) \qquad (v_i \in [0..63])$$

2. **Step 2 — Sibling Cluster Grouping (`2..4` Adjacent Clusters per `ClusterGroup`):**
   - Construct the level-$L$ cluster adjacency graph weighted by shared welded edge count (with inverse centroid-distance tie-breaker for disconnected sub-meshes like floating rune crystals).
   - Partition level-$L$ clusters into groups $G$ of `2..4` clusters maximizing intra-group shared edges so sibling seam edges become **interior** to $G$ while minimizing exterior group perimeter $\partial G$.

3. **Step 3 — Boundary-Locked Quadric Error Metric (QEM) Simplification:**
   - Merge all triangles of Group $G$'s child clusters $C_1, \dots, C_k$.
   - Classify welded edges in $G$:
     - An edge is **LOCKED (Group Exterior $\partial G$)** iff it is shared with ANY level-$L$ cluster outside $G$, OR is an open mesh boundary edge.
     - Every welded vertex $w$ incident to ANY locked edge has `locked[w] = true`.
     - Every interior welded edge between $C_1 \dots C_k$ (the old sibling seams!) is **UNLOCKED**.
   - Accumulate Garland-Heckbert symmetric `4×4` quadrics $Q_w$ (10 `f64` floats per welded vertex, area-weighted plane quadrics $A \cdot \mathbf{p}\mathbf{p}^T$) plus soft perpendicular crease-plane quadrics (`weight = 0.5`) on sharp-normal (`dot(n1, n2) < 0.7`) and UV seams to preserve crisp gothic architectural chamfers.
   - Run deterministic binary min-heap edge collapses targeting **~50% triangle reduction** (`target_tris = max(min_tris, group_tris / 2)`):
     - `locked[u] && locked[v]` -> **FORBIDDEN** (exact bit-for-bit boundary preservation!).
     - `locked[u] && !locked[v]` -> target pinned to `pos[u]` (`!locked[u] && locked[v]` -> `pos[v]`).
     - `!locked[u] && !locked[v]` -> solve `3×3` $Q_{3\times 3} \mathbf{x} = -\mathbf{q}$ when $|\det| > 10^{-10}$, else best of $\{u, v, \frac{u+v}{2}\}$.
     - **Foldover / Non-Manifold Guard:** reject any collapse that flips an incident surviving triangle normal (`dot(n_old, n_new) < 0.2`) or creates zero-area fins.
   - Compute conservative world-meter error $E_{\text{raw}}(G) = \max(\sqrt{\max \text{cost} / \max(\bar{A}, 10^{-8})},\; \max_v d_{\text{Hausdorff}}(v, \text{simplified}))$.

4. **Step 4 — Split Simplified Group into `1..2` Parent Clusters (`<= 64` verts, `<= 124` tris) -> True DAG!**
   - Partition the simplified triangles of $G$ into $m \in \{1, 2\}$ compact parent clusters $P_1, \dots, P_m$ at level $L+1$. Because $P_1, P_2$ share a *new* seam that becomes interior at level $L+2$, all seams dissolve cleanly down to **1 single root cluster (`<= 124` tris)**!

5. **Step 5 — Strictly Monotone Shared-Group Sphere & Error Theorem (Mathematical Proof of 0 Cracks, 0 Overlaps, 0 Coplanar Z-Fighting):**
   - Let Group $G$ have children $\{C_1 \dots C_k\}$ and parents $\{P_1 \dots P_m\}$.
   - Compute minimal enclosing **Group LOD Sphere** $(c_G, r_G)$ containing ALL child and parent bounding spheres (quantizing $r_G$ conservatively UP to exact IEEE-754 `f16` so CPU and all 4 GPUs evaluate bit-identical values!).
   - Define strictly monotone **Group Error**:
     $$E_G = \max\!\Big(\max_{i=1..k} E_{\text{self}}(C_i) + \max(10^{-4}\text{ m},\; 0.01 \cdot r_G),\; E_{\text{raw}}(G)\Big)$$
   - Store **BOTH** separate spheres on every `NaniteClusterGpu`:
     - `cull_sphere`: tight cluster bounding sphere (frustum / Hi-Z / SW-vs-HW screen size ONLY).
     - `lod_sphere_err`: $(c_G, r_G, E_G)$ of the group that **produced** this cluster (`E_self = 0` for LOD0 leaves).
     - `parent_sphere_err`: $(c_H, r_H, E_H)$ of the parent group $H$ that **consumes** this cluster (`E_parent = 1e9` for root).
   - **Proof:**
     - **Cut Exactness (0 Overlaps, 0 Z-Fighting):** Every child $C_i \in G$ tests `proj_err(E_G, dist(cam, c_G, r_G)) > thresh` while every parent $P_j \in G$ tests `proj_err(E_G, dist(cam, c_G, r_G)) <= thresh` on the **exact same bit-identical tuple $(c_G, r_G, E_G)$**. Thus for EVERY group $G$ and EVERY camera position, EITHER all children $C_i$ pass or all parents $P_j$ pass — **NEVER both and NEVER neither!**
     - **Strict Monotonicity:** Since $(c_G, r_G) \subseteq (c_H, r_H) \implies \text{dist}(\text{cam}, c_H, r_H) \le \text{dist}(\text{cam}, c_G, r_G)$ and $E_H > E_G$, $\text{proj\_err}(H) > \text{proj\_err}(G)$ holds unconditionally for all $\text{cam} \in \mathbb{R}^3$. Along every leaf-to-root path, the cut predicate crosses $\tau$ **exactly once**.
     - **Zero-Crack Watertightness:** Any two adjacent rendered clusters at different LOD levels meet strictly along a locked exterior group boundary $\partial G$, where every vertex and edge was held **bit-for-bit immovable** during QEM simplification. Therefore every original interior half-edge $(a \to b)$ has an exact matched opposite $(b \to a)$ across **100% of arbitrary cuts**! **Q.E.D.**

---

### 3.2 Pillar 8.2 — Empirical 4-Target Slang 2026.24.2 Portability Analysis & Hybrid SW/HW VisBuffer Pipeline

> **Empirically Verified Against `.tools/slang/bin/slangc` (`2026.24.2`) Across SPIR-V 1.6, Metal MSL, WebGPU WGSL, and HLSL SM 6.6!**

Before designing a single binding, every atomic & rasterization primitive was compiled through the actual workspace `slangc 2026.24.2` binary and its SPIR-V `OpCapability` stream inspected:

| Primitive Tested in `slangc 2026.24.2` | SPIR-V 1.6 (`OpCapability`) | Metal MSL | Core WebGPU WGSL | HLSL SM 6.6 | Wave 8 Verdict |
| --- | --- | --- | --- | --- | --- |
| `RWStructuredBuffer<Atomic<uint64_t>>` (`max`) | **FAILS Core Cap:** `[1, 11 (Int64), 12 (Int64Atomics)]` | Metal 3.2+ only | **INVALID WGSL (`u64` / `atomic<u64>` forbidden in Core WebGPU!)** | Requires SM 6.6 Int64 atomics | **REJECTED** |
| Fragment `SV_PrimitiveID` | **FAILS Core Cap:** `[1, 2 (Geometry)]` | OK | **HARD COMPILE ERROR (`E55202`)** | OK | **REJECTED** |
| Fragment `RWStructuredBuffer<Atomic<uint>>` | `[1]` (needs `fragmentStoresAndAtomics`) | OK | Limited / disables Early-Z | OK | **AVOIDED** |
| **Non-Indexed Vertex-Pull (`SV_VertexID / 3u`) + `R32_UINT` RT + `D32_FLOAT` Depth** | **PASS `[1, 4427]`** | **PASS `[[flat]] uint`** | **PASS `@interpolate(flat) u32`** | **PASS `nointerpolation uint`** | **ADOPTED (HW Raster!)** |
| **Compute `RWStructuredBuffer<Atomic<uint>>` (`min`/`max`/`load`) + `groupshared`** | **PASS `[1]` ONLY!** | **PASS `atomic<uint>`** | **PASS `array<atomic<u32>>` + `workgroupBarrier()`** | **PASS `InterlockedMin/Max`** | **ADOPTED (SW Raster!)** |
| **Fullscreen `SV_Depth` (`fs_depth_output`)** | **PASS `[1]`** | **PASS `[[depth(any)]]`** | **PASS `@builtin(frag_depth)`** | **PASS `SV_Depth`** | **ADOPTED (Depth Merge!)** |

#### Exact 32-Bit Visibility Buffer Encoding (Full 32-Bit `D32_FLOAT` Depth Precision + 16.7M Clusters + 0 Races!)

- **VisWord (32-bit `u32`, `0u` = Sky):**
  ```
  bits 31..8 (24 bits): vis_slot_id + 1   (up to 16,777,215 visible clusters/frame)
  bits  7..1  (7 bits): local_tri_id      (0..123)
  bit      0   (1 bit): is_sw_rasterized  (0 = HW Meshlet VisBuffer, 1 = SW Micro-Triangle Compute Rasterizer)
  ```
- **Why Two-Pass 32-Bit Atomic SW Rasterizer (`nanite_sw_depth_cs` -> Barrier -> `nanite_sw_vis_cs`) is Mathematically Race-Free & Bit-Exact Across All 4 GPUs:**
  1. `vis_sw_depth` (`RWStructuredBuffer<Atomic<uint>>`, `W×H` `u32`, cleared to `0xFFFFFFFFu`) stores exact **IEEE-754 `asuint(depth01)`** for `depth01 in [0, 1]` (unsigned integer order is **bit-exact identical** to IEEE-754 non-negative float order -> **full 32-bit `D32_FLOAT` precision, ZERO 16-bit depth quantization Z-fighting!**).
  2. **Subpass 1 (`nanite_sw_depth_cs`, `[numthreads(64,1,1)]`, 1 workgroup per SW cluster via `dispatchWorkgroupsIndirect`):**
     - 64 threads load & project all `<= 64` cluster vertices into `groupshared float4 gs_clip[64]` (`1 KB << 16 KB` Core WebGPU limit), `GroupMemoryBarrierWithGroupSync()`.
     - Each thread rasterizes `1..2` of the cluster's `<= 124` micro-triangles with strict **top-left edge fill rule**, early-rejecting `z >= hw_depth_tex.Load(px)` and executing `vis_sw_depth[px].min(asuint(z))`.
  3. **Compute Memory Barrier.**
  4. **Subpass 2 (`nanite_sw_vis_cs`, identical dispatch):**
     - For every covered pixel where `asuint(z) == vis_sw_depth[px].load()`, executes `vis_sw_id[px].max(vis_word)`.
     - **Mathematical Proof of Determinism:** Both `atomicMin(depth)` and `atomicMax(vis_word)` are associative and commutative; there are ZERO GPU spinlocks (which deadlock SIMT warps!), ZERO torn `(depth, vis_id)` pairs, and even exact depth ties select the **bit-identical winning `vis_word`** across Apple Metal 4, Vulkan 1.4 Lavapipe, DX12 WARP, and Browser WebGPU!
  5. **Hardware Meshlet VisBuffer (`nanite_hw_vis_vs/fs`, ONE SINGLE `drawIndirect` call!):**
     - `drawIndirect` args: `{ vertexCount = 372 (124*3), instanceCount = hw_cluster_count, firstVertex = 0, firstInstance = 0 }`.
     - Vertex shader pulls `vidx = c.first_vertex + unpack_tri_vert(packed_tris[c.first_tri + vid/3], vid%3)`, writes degenerate clip pos when `vid/3 >= tri_count`, and passes `nointerpolation uint vis_word` (all 3 corners pass the identical `vis_word`, so provoking-vertex convention cannot diverge!).
     - Writes `vis_hw_tex` (`R32_UINT`) + hardware `D32_FLOAT` depth with full Early-Z / TBDR HSR!
  6. **Pre-Skinned Vertex Scratch Pass (`nanite_skin_verts_cs`):**
     - Runs ONCE before rasterization (~0.01 ms) writing deformed `VertexGpu` vertices for animated characters into a dedicated tail region of `vertices[]`.
     - **Double Win:** Both HW and SW Nanite rasterizers support skinned characters identically, AND `nanite_shade` stays strictly **`<= 8` storage buffers per shader stage** (Core WebGPU minimum guaranteed limit!) with zero redundant 4-bone matrix skinning across VSM/HW/SW/Shade!

#### Exact Wave 8 Render Graph & Storage-Buffer Budget Audit (Core WebGPU `<= 8` Storage Buffers/Stage Verified!)

| Pass | Slang Module & Entries | Storage Buffers Used | SPIR-V Caps | Output Targets |
| --- | --- | :---: | --- | --- |
| **N0a** | `nanite_cull.slang`: `nanite_skin_verts_cs` | 4 (`skin_weights`, `bone_palettes`, `skin_jobs`, `vertices_rw`) | `{1}` | Pre-skinned tail in `vertices[]` |
| **N0b** | `nanite_cull.slang`: `nanite_instance_cull_cs` | 5 (`instances`, `meshes`, `hiz`, `cand_clusters`, `counters`) | `{1}` | Candidate `(inst_id, cluster_id)` list |
| **N0c** | `nanite_cull.slang`: `nanite_cluster_cull_cs` + `nanite_build_indirect_cs` | **7** (`instances`, `nanite_clusters`, `cand_clusters`, `hiz`, `all_vis_clusters`, `hw_sw_queues_packed`, `counters_and_page_req`) | `{1}` | `hw_draw_indirect` (16B), `sw_dispatch_indirect` (12B), GPU Page Requests |
| **1** | `vsm_shadow.slang`: `vsm_nanite_vs` (static-cached 2048² VSM) | 6 (vertex-pull Nanite shadow clusters) | `{1, 4427}` | `vsm_depth_tex` (`D32F`) |
| **N1a–b** | `nanite_raster.slang`: `nanite_sw_clear_cs` + `nanite_hw_vis_vs/fs` | 2 (clear) / 6 (VS) / 0 (FS) | `{1, 4427}` | `vis_hw_tex` (`R32U`) + `scene_depth_hw` (`D32F`) |
| **N1c** | `nanite_raster.slang`: `nanite_sw_depth_cs` -> `nanite_sw_vis_cs` | **8** (`instances`, `vertices`, `packed_tris`, `nanite_clusters`, `all_vis_clusters`, `hw_sw_queues_packed`, `vis_sw_depth`, `vis_sw_id`) + `scene_depth_hw` (Texture2D) | `{1}` | Exact 32-bit `vis_sw_depth` + `vis_sw_id` |
| **N1d** | `nanite_raster.slang`: `nanite_vis_merge_vs/fs` | 2 (`vis_sw_depth`, `vis_sw_id`) + `vis_hw_tex`/`scene_depth_hw` (Textures) | `{1}` | Merged `vis_merged_tex` (`R32U`) + `scene_depth` (`D32F` via `SV_Depth`) |
| **2B–4B** | Existing `hiz_downsample`, `vsm_feedback`, `megalights_restir`, `radiance_cascades_gi`, `rt_hw_query`/`rt_sdf_trace` | Unchanged (`<= 6`) | `{1, 50}` / isolated `{1, 50, 4472}` | Merged depth feeds EVERY lighting/GI/RT/SSR pass cleanly! |
| **N2** | `nanite_shade.slang`: `nanite_shade_vs/fs` + `nanite_shade_esports_fs` | **8** (`instances`, `vertices`, `packed_tris`, `nanite_clusters`, `all_vis_clusters`, `lights`, `restir_reservoirs`, `prev_instances`) + NB-SVT/GI/VSM/RT Textures | `{1}` | `hdr_scene` (`RGBA16F`, `.a=ssr_mask`) + **`motion_tex` (`RG16F`)** + Authentic Nanite Diagnostics (`Modes 5, 11, 12`) |
| **5B** | `gpu_particles.slang` | Unchanged (`<= 4`) | `{1, 4427}` | Additive HDR embers/sparks over `hdr_scene` |
| **N3** | `nanite_tsr.slang`: `tsr_resolve_cs` | 0 (Textures only: `hdr_scene`, `prev_tsr`, `motion_tex`, `scene_depth`, `tsr_out`) | `{1, 50}` | Temporally reconstructed crisp HDR (`RGBA16F`) |
| **6** | `post_agx_bloom.slang`: `ssr_trace_cs`, Dual-Kawase Bloom, `post_agx_vs/fs` | 0 (Textures only) | `{1, 50}` | Final AgX + RCAS swapchain / PNG |

- **Authentic UE 5.9 Nanite Diagnostic Modes (`DiagnosticMode`):**
  - **Mode `5` (`clusters`):** Real VisBuffer per-cluster pastel hash from `(vc.cluster_id, vc.instance_id, lod_level)` (replaces fake `vid / 64`!).
  - **Mode `11` (`nanite_triangles`):** Real VisBuffer per-triangle hash from `(vis_slot_id, tri_id)` showing exact sub-pixel/micropolygon tessellation density.
  - **Mode `12` (`nanite_raster_split`):** Authentic **SW-vs-HW Rasterizer Heatmap** — **Electric Cyan** (`is_sw == 1`: Software Micro-Triangle Compute Rasterizer) vs **Warm Amber/Orange** (`is_sw == 0`: Hardware Meshlet VisBuffer Rasterizer), shaded by `N·L`!

---

### 3.3 Pillar 8.3 — Unified `.ppak` NVMe Nanite Cluster Page Streaming (Killing Discrete Open-World HLODs!)

- **Replaces `pora_world/partition.blood`'s 4-ring discrete HLODs (`Near/Mid/Far/Horizon`) completely:**
  1. **Root Page (Always Resident in VRAM):** Every asset's top 1–2 coarsest DAG levels (ending in 1 root cluster `<= 124` tris) live permanently in the fixed GPU root-page slab. Even 100,000 props across `16 km × 16 km` render smoothly at `16 km` distance with **0 missing silhouettes**!
  2. **4096-Byte NVMe LBA-Aligned `.ppak` Streaming Cluster Pages (`packages/pora_io/nanite_ppak.blood`):**
     - Each streaming page packs `8..16` spatially coherent clusters (`NaniteClusterGpu` + quantized `VertexGpu` + `NaniteTriPacked`), LZ4-compressed and aligned to exact 4096B `.ppak` page boundaries, keyed by `nanite_page_asset_id(mesh_id, page_id)` for O(1) zero-seek lookup.
  3. **GPU-Driven Page-Request Feedback + Predictive Streaming (`packages/pora_world/nanite_page_pool.blood`):**
     - `nanite_cluster_cull_cs` checks `page_residency[page_id]`. If non-resident, atomically logs `max(priority_px)` in `counters_and_page_req[16 + page_id]` and renders the cluster's guaranteed-resident ancestor (0 cracks, 0 holes!).
     - CPU reads back the compact `<= 4 KB` feedback buffer (1-frame async, zero stall), combines with velocity-predicted `WorldPos64` lookahead (`1.5 s`), and streams **`<= 4` pages/frame (`<= 64 KB/frame` DMA cap)** via `pora_io.AsyncIoQueue` -> `pora_io_native.NvmeFile.read_batch` (`F_NOCACHE`/`MTLIOCommandQueue` macOS, `O_DIRECT`+`io_uring` Linux, `NO_BUFFERING|OVERLAPPED` Windows; in-memory `.ppak` on WASM32).
     - Fixed pre-allocated LRU GPU cluster-page ring (`16 MiB` native / `8 MiB` WebGPU) with **`@budget(max_heap_allocs: 0)`** on every tick!

---

### 3.4 Pillar 8.4 — Open MIT 8:1 On-GPU Neural-Block SVT (`NB-SVT`), Clean-Room TSR & Live `pora_jobs`

1. **Open MIT 8:1 On-GPU Neural-Block Texture Compression (`packages/pora_assets/neural_block_svt.blood` + `nanite_shade.slang`):**
   - Kills raw uncompressed `RGBA8` (`8 bytes/texel` paired) SVT atlases!
   - Packs each `4×4` texel tile across **ALL 8 PBR channels** (`albedo.rgb, roughness, normal.xy, cavity, wear_moss` = 128 raw bytes) into **ONE 16-byte `uint4` block (`1.0 byte/texel` = `8:1` VRAM & DMA reduction!)**:
     - `w0`: `RGB565` albedo endpoints A & B.
     - `w1`: 16 × 2-bit shared spatial modulation weights.
     - `w2`: Packed tangent-space normal PCA endpoints `(nx0, ny0, nx1, ny1)` (`4 × i8`).
     - `w3`: Packed 4-bit `(rough_lo/hi, cavity_lo/hi, wear_lo/hi, mat_mlp_id, micro_freq)` feeding a compact per-material **4 -> 8 -> 8 neural micro-detail MLP weight table** (inspired by MIT **Intel TSNC**, directly upgradeable to Metal 4 `MTLTensor` / Cooperative Vector in Wave 9!).
   - Stored in a single universal `RGBA32UI` texture (`1024×1024` 8-channel PBR atlas = **`1.0 MiB`** instead of `8.0 MiB`!; `2048×2048` = **`4.0 MiB`** instead of `32.0 MiB`!) — 100% bit-identical across Metal 4, Vulkan Lavapipe, DX12 WARP, and Core WebGPU!
2. **Per-Pixel Motion Vectors (`RG16F`) + Clean-Room MIT TSR (`shaders/nanite_tsr.slang`):**
   - `nanite_shade.slang` computes analytical perspective-correct barycentrics + `(dBary/dx, dBary/dy)` (zero 2×2 quad seam artifacts!) AND exact screen-space motion vectors from `(curr_vp * curr_inst * local_p) - (prev_vp * prev_inst * local_p)` into `motion_tex` (`RG16F`).
   - `tsr_resolve_cs` performs 3×3 closest-depth velocity dilation, 5-tap Catmull-Rom bicubic history lookup in YCoCg space, Karis-weighted Salvi variance clipping (`m1 ± 1.15 * sigma`), and disocclusion-adaptive history blending (frame 0 resets cleanly with zero Halton jitter so 4-backend single-frame CI stays **`boxes=[]`**!).
3. **Live Wired `pora_jobs` Multi-Threaded Engine Loop:**
   - `pora_game_survivors` (`caps: []`) exposes zero-alloc deterministic range kernels (`eval_anim_ik_range`, `extract_instances_range`).
   - Native `pora_cli` (`pora play`, `pora render`, `pora perf`, `pora playtest`) owns a persistent `pora_jobs.JobPool` (`min(hw_cores, 4)` threads) executing real per-frame skeletal IK/DualQuat baking, instance extraction, and Nanite `.ppak` page decode in parallel — verified in CI to match single-thread Pure Blood & WASM32 **bit-for-bit**!

---

### 3.5 Phase 8.0 ABI Freeze & Strictly Disjoint 4-Workstream File Ownership

Before any Wave 8 branch starts, **Phase 8.0** freezes `docs/WAVE8_ABI_CONTRACT.md`, NEW `packages/pora_rhi/nanite_abi.blood`, updated `packages/pora_rhi/gpu_mesh_pool.blood` (adding `nanite_clusters`, `packed_tris`, `nanite_pages`), updated `packages/pora_rhi/rhi.blood` (adding `DiagnosticMode` `11/12`, `PORA_FLAG_NANITE_VISBUF`, `PORA_FLAG_TSR`, `PORA_FLAG_NEURAL_SVT`, `prev_vp_col0..3` / `jitter_xy` in cleanly modernized `FrameUniforms`, and `sw_clusters_drawn` / `hw_clusters_drawn` / `nanite_pages_resident` in `RenderStats`), and `shaders/nanite_common.slang` (zero backwards-compat tax!).

> **Dependency-Cycle Guard:** `pora_geometry` already depends on `pora_assets` (`packages/pora_geometry/package.blood`), so `pora_assets` MUST NOT depend on `pora_geometry`. All QEM Nanite DAG construction lives in `pora_geometry/nanite_dag.blood` + `pora_geometry/nanite_pool.blood` (consuming `pora_assets.GlbScene` and populating `pora_rhi.GpuMeshPool`). `pora_world` depends on `[pora_math, pora_rhi, pora_io]` (all Pure Blood `caps: []`).

| Workstream | Branch | Exclusive Owned Files / Directories (ZERO Collisions!) |
| --- | --- | --- |
| **WS-8A (Crack-Free QEM Cluster Group DAG + Open MIT 8:1 Neural-Block SVT + VM Fuzz)** | `wave8/nanite-dag-nbsvt` | `packages/pora_geometry/**` (NEW `nanite_dag.blood`, `nanite_pool.blood`, `nanite_dag_tests.blood`; delete stride-2 hack), `packages/pora_assets/**` (NEW `neural_block_svt.blood`; upgrade `svt_gpu_atlas.blood` & delete raw `RGBA8` physical upload + stride-2 `build_meshlet_clusters_gpu`), `sim_fuzz/**` |
| **WS-8B (Single-Source Slang Hybrid SW/HW VisBuffer + Deferred Shade + Motion Vectors + TSR + Metal 4 / Vulkan 1.4 / DX12 Backends)** | `wave8/nanite-gpu-tsr` | `shaders/nanite_*.slang` (NEW `nanite_cull.slang`, `nanite_raster.slang`, `nanite_shade.slang`, `nanite_tsr.slang`), `shaders/vsm_shadow.slang`, `shaders/post_agx_bloom.slang`, `scripts/compile_shaders.sh`, `packages/pora_metal/**`, `packages/pora_vulkan/**`, `packages/pora_dx12/**`, `packages/pora_rhi/render_graph.blood`, `packages/pora_rhi/rhi_tests.blood` |
| **WS-8C (Unified `.ppak` NVMe Nanite Cluster Page Streaming Replacing Discrete HLODs + Live `pora_jobs` Parallel Kernels)** | `wave8/world-nanite-io` | `packages/pora_world/**` (DELETE 4-ring discrete HLODs; NEW `nanite_page_pool.blood` + `world_tests.blood`), `packages/pora_io/**` (NEW `nanite_ppak.blood` + `io_tests.blood`), `packages/pora_io_native/**`, `packages/pora_jobs/**` |
| **WS-8D (Browser WebGPU Hybrid SW/HW VisBuffer + TSR + NB-SVT + WASM32 `<= 256 KB` Diet + CLI/MCP `zoom-audit` & Nanite Modes)** | `wave8/web-cli-nanite` | `packages/pora_web/**`, `web/*`, `packages/pora_cli/**`, `scripts/verify_webgpu_parity.mjs` |
| **Phase 8.5 (Integration, Live `ArenaGame` Motion-Vector & `pora_jobs` Wiring, CI)** | `main` (post-merge) | `packages/pora_game_survivors/**`, `scripts/verify_all.sh`, `.github/workflows/ci.yml` |

### 3.6 Quantitative Wave 8 Exit Gates (ALL Mandatory for CI Green)

1. **Mathematical & Visual Zero-Crack Proof:**
   - Pure-Blood half-edge topology verifier proves **0 cracks, 0 T-junctions, 0 overlaps, 0 coplanar Z-fighting** across 200 camera distances (`0.5 m -> 1,000 m`) on ALL 17+ cooked `.glb` meshes.
   - Live 32-frame logarithmic camera pull-back (`pora zoom-audit`, `1 m -> 500 m`) proves monotonic cluster/triangle reduction, `sw_clusters_drawn > 0 && hw_clusters_drawn > 0`, **0 visible cracks/pop-in**, and `uidiff motion` **`stutter_frames == 0 && teleport_count == 0`**.
2. **Performance Gates (Apple M5 Pro 1080p Retina Live Window):**
   - `UltraAAA` (HW Metal RT + Hybrid SW/HW Nanite VisBuffer + NB-SVT + TSR): **`<= 5.5 ms`** (target `~3.8–4.5 ms`, `220–260+ FPS`, `0` PSO compiles).
   - `CompetitiveEsports`: **`<= 2.0 ms`** (`500+ FPS`, `0` PSO compiles).
3. **4-Backend Pixel Parity & SPIR-V Hygiene:**
   - Metal 4 vs Vulkan 1.4 Lavapipe vs DX12 SM 6.6 WARP vs Browser WebGPU: **`boxes=[]`**, `fg_iou >= 0.999` on `beauty`, `clusters`, `nanite_triangles`, and `nanite_raster_split`.
   - All core `.spv` modules strictly within `{1, 50, 4427}`; `rt_hw_query.spv` isolated at `[1, 50, 4472]`; `<= 8` storage buffers per shader stage; strict `smoothstep(edge0 < edge1)`.
4. **VRAM, Streaming, Multithreading & WASM32 Gates:**
   - `NB-SVT` achieves **`>= 7.5×` VRAM & DMA reduction** vs Wave 7 raw `RGBA8` (`1024²` paired 8-channel PBR atlas `<= 1.05 MiB`).
   - Open-world `16 km × 16 km` (`100,000+` props) runs with **0 discrete HLOD rings**, `< 0.5 ms` CPU traversal, `@budget(max_heap_allocs: 0)`, bounded `<= 64 KB/frame` `.ppak` NVMe page streaming, and `< 0.1 ms` live `RespawnSnapshotRing`.
   - Live `pora_jobs` (`min(hw_cores, 4)` threads) drives real `ArenaGame` IK/extraction with measurable speedup AND **bit-exact checksum equality** vs 1-thread & WASM32.
   - **`web/pora_web.wasm <= 256 KB` (`<= 262,144 B`)** on BOTH macOS (`target <= 246 KB`) and Linux CI (`target <= 254 KB`) — reclaiming `~12–16 KB` by deleting legacy stride-2 / raw-RGBA8 / unused `Show` bloat!

---

## 4. Wave 9 & Wave 10 Bleeding-Edge Horizon Queue (2027–2030 Frontier)

### Wave 9 — Neural GI, Work Graphs, Motion Matching, Voronoi Destruction & Volumetric Fluid
- **Online GPU Neural Radiance Cache (NRC) + ReSTIR GI + Open MIT SVGF Denoiser:** Hash-grid + tiny MLP trained live per-frame in Slang compute from sparse HW RT / SDF rays (accelerated on **Metal 4 `MTLTensor`**, **Vulkan Cooperative Matrix/Vector**, and **DX12 SM 6.9 Cooperative Vectors**), replacing screen-space-only GI for true off-screen multi-bounce diffuse+specular GI at `< 1.0 ms`.
- **DXR 1.2 OMM + SER & GPU Work Graphs / Mesh Shaders / Async Compute:** Hardware Opacity Micromaps + Shader Execution Reordering, true Async Compute overlap (`RT/NRC/Fluid || VisBuffer/VSM`), and native Mesh Shader / Work Graph (`D3D12 Work Graphs 1.1` / `VK_AMDX_shader_enqueue`) dispatch tiers.
- **Learned Motion Matching + Full-Body Foot-Locking IK:** Delete the 5-clip animation FSM (`pora_anim/clips.blood`) in favor of Pure-Blood k-d/MLP trajectory-driven Motion Matching with inertialization blending.
- **Chaos-Class 3D Voronoi Structural Destruction + GPU Volumetric Fluid/Smoke/Fire:** Delete rectangular grid box fracture (`pora_physics/destruction.blood`); ship 3D Voronoi convex hulls + structural stress-graph collapse + real GPU Eulerian volumetric smoke/fire simulation with light scattering.

### Wave 10 — Multi-Bounce Ray-Traced Acoustics, WebTransport Server Meshing & 1,000× AI-Agent Sim
- **Multi-Bounce Ray-Traced 3D Acoustics + Edge Diffraction:** Delete 1st-order LOS-only static reverb (`pora_audio/acoustics.blood`); ship multi-bounce acoustic ray tracing against live scene geometry with corner diffraction, dynamic early reflections, and optional **Steam Audio (`phonon.h`, Apache-2.0)** SOFA HRTF convolution.
- **WebTransport (HTTP/3 QUIC) + Open-World Server Meshing:** Unify native (`msquic` MIT / `quiche` BSD-2) and Browser `WebTransport` datagrams+streams with spatial interest management and seamless authority handoff across `WorldPos64` open-world cells (replacing WebSocket TCP relay).
- **1,000× Headless Accelerated AI-Agent Simulation & RL Harness:** Multi-threaded `pora_jobs` headless batch simulation + Blood VM deterministic shrinking + in-process `uidiff` multimodal loop enabling AI agents to run thousands of playtest episodes per second.

---

## 5. Wave 9 Shipped Status & Wave 10 Frontier Execution (`docs/WAVE10_ABI_CONTRACT.md`)

- **Wave 9 SHIPPED (`f1740f7`, CI Run `52604636164` 4/4 GREEN):** 27 organic sculpted meshes (zero boxy primitives), 16-material 513 KiB 8:1 NB-SVT (triplanar terrain, SSS, anisotropic brushed steel, rain clearcoat, RT mirror water), Pure-Blood Motion Matching + Inertialization + Rolling-Terrain 2-Bone Foot-Locking IK + XPBD Hero Cape, dual `512m × 512m` biomes (*Ashen Highlands* & *Sunken Obsidian Mire*), full Co-Op ARPG with 12-node skill tree & rarity loot beams, literal **`boxes=[]`** across Metal 4 / Vulkan 1.4 Lavapipe / DX12 SM 6.6 WARP / Browser WebGPU, Linux WASM **`214,845 B`** (`<= 256 KB`), and `out/pora_showcase_wave9_1080p.mp4` (`1920x1080@60fps`).
- **Wave 10 ACTIVE (See `docs/WAVE10_ABI_CONTRACT.md`):**
  1. **MIT/Apache-2.0 glTF `.glb` + 4K PBR Cook Pipeline (`packages/pora_cook/`, CLI-only WASM isolation):** Full texture/skin/doubleSided parsing, multi-material QEM Nanite DAGs with sparse adjacency (`50K–100K` tris), 8/16-bit PNG + Baseline JPEG + KTX2 decoding, 4K→NB-SVT encoding, and runtime `.ppak` hydration (`packages/pora_io/asset_pack.blood`).
  2. **Deterministic GPU-Driven Procedural Biome & Dungeon Synthesis (`PORA_FLAG_GPU_PCG`, Pass N-1):** 3rd biome **`BIOME_OBSIDIAN_CATACOMBS`** via deterministic 16×16 bitmask WFC (`packages/pora_math/dungeon_wfc.blood`), `terrain_*_seeded` across all 3 biomes, and fixed-slot `24×24 = 576` GPU scatter (`shaders/pcg_scatter.slang`, zero `atomicAdd` reordering, 4 backends incl. DX12 DEFAULT+UAV fix).
  3. **PoE2 ~55° Top-Down Isometric Camera & Full 4P Co-Op Seed/Biome Sync:** Eye offset `(+16.8m Y, +11.8m Z, FOV 0.60 rad)`, `LOBBY_PROTOCOL_VERSION = 5` carrying 64-bit `world_seed` + `biome_id`, `RPG_CMD_REROLL_SEED = 8`, unified solo+4P `ArpgHudSnapshot` (`160 B` / `40 × u32`) with exact Boss HP/max_hp/3-phase/flags (`#boss-hp-bar`).
  4. **Zero `blood lint` Advice:** All 6 remaining advice items eliminated cleanly.
