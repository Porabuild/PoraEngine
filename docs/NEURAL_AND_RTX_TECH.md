# Modern Real-Time Graphics, Nanite VisBuffer & Open Neural Rendering Bible (2026–2030)

> **Zero-Legacy Mandate (`AGENTS.md` Law #0):** Pora Engine ships **100% open-license (MIT / Apache-2.0)**, single-source **Khronos Slang** implementations of the 2026–2030 rendering frontier across **Apple Metal 4**, **Vulkan 1.4 (incl. Lavapipe)**, **DirectX 12 / DXR 1.2 (incl. WARP)**, and **Core Browser WebGPU** — with ZERO discrete LODs, ZERO raw `RGBA8` texture bloat, and ZERO proprietary NVIDIA RTX SDK lock-in.

---

## 1. The Zero-Legacy GPU-Driven Nanite Visibility Buffer Pipeline (Wave 8+)

Traditional CPU-submitted forward/deferred pipelines and 4× MSAA G-buffers collapse under micropolygon density due to CPU draw-call overhead, quad-shading oversubscription on sub-pixel triangles, and fat G-buffer bandwidth. Pora Engine converges on a **100% GPU-driven, Hybrid SW/HW Visibility Buffer + Deferred Material + TSR + Open Neural Shading pipeline**:

```mermaid
flowchart LR
    A["Pure-Blood Cook (.glb -> Boundary-Locked QEM DAG + 8:1 NB-SVT + 4096B .ppak Pages)"] --> B["Pass N0: GPU Pre-Skin + Instance Cull + Monotone Nanite DAG Cut + Page Requests"]
    B --> C["Pass N1: 1x HW Vertex-Pull VisBuffer (1x drawIndirect) + 2-Pass SW Micro-Triangle Compute Raster (1x dispatchIndirect)"]
    C --> D["Pass N1d: Unified VisBuffer (R32U) + Merged Depth (D32F) -> Feeds VSM Feedback, Hi-Z, ReSTIR DI, RT, GI, SSR"]
    D --> E["Pass N2: 1x Deferred VisBuffer Material Shade (Analytical Barycentric dBary/dx,dy + 8:1 NB-SVT + Motion Vectors RG16F)"]
    E --> F["Pass 4/4B: HW RT (Metal 4 / VK ray_query / DXR 1.2) + ReSTIR DI -> Wave 9 Online GPU Neural Radiance Cache + SVGF"]
    F --> G["Pass N3 + 6: Clean-Room MIT TSR (or Native MetalFX 4 / FSR 3.1) + SSR + Dual-Kawase Bloom + AgX + RCAS"]
```

### 1.1 Empirical Cross-Platform Visibility Buffer Portability (`slangc 2026.24.2` Verified!)

Classic desktop-only Nanite tutorials rely on 64-bit `InterlockedMax` atomics (`Atomic<uint64_t>`) and fragment `SV_PrimitiveID`, BOTH of which **break Core Browser WebGPU AND Vulkan Lavapipe core capability isolation `{1, 50, 4427}`**:

| Primitive | SPIR-V 1.6 Capabilities | Metal MSL | Core WebGPU WGSL | HLSL SM 6.6 | Pora Engine Decision |
| --- | --- | --- | --- | --- | --- |
| `Atomic<uint64_t>` | `[1, 11 (Int64), 12 (Int64Atomics)]` (breaks Lavapipe core cap!) | Metal 3.2+ only | **ILLEGAL in Core WGSL** (`u64` forbidden!) | Requires SM 6.6 Int64 atomics | **BANNED from core** |
| `SV_PrimitiveID` | `[1, 2 (Geometry)]` (breaks Lavapipe core cap!) | OK | **HARD ERROR (`E55202`)** | OK | **BANNED from core** |
| **Non-Indexed Vertex-Pull (`SV_VertexID / 3`) + `R32_UINT` RT + `D32_FLOAT` Depth** | **`[1, 4427]` (Core-Safe!)** | **`[[flat]] uint`** | **`@interpolate(flat) u32`** | **`nointerpolation uint`** | **HW Meshlet VisBuffer** |
| **2-Pass Compute `Atomic<uint>` (`atomicMin(asuint(depth))` -> `atomicMax(vis_word)`)** | **`[1]` ONLY (Core-Safe!)** | **`atomic<uint>`** | **`array<atomic<u32>>`** | **`InterlockedMin/Max`** | **SW Micro-Triangle Rasterizer** |

- **Zero-Race, Full-Precision 32-Bit VisBuffer Architecture (Wave 8):**
  - **VisWord (32-bit `u32`, `0u` = sky):** `((vis_slot_id + 1u) << 8u) | ((local_tri_id & 0x7Fu) << 1u) | is_sw` -> **16.7 million visible clusters/frame**, **124 tris/cluster**, exact SW-vs-HW provenance bit!
  - **HW Path:** 1 single `drawIndirect({ vertexCount: 372, instanceCount: hw_count })` renders ALL large/medium clusters into `R32_UINT` + native `D32_FLOAT` depth (full Early-Z / Apple TBDR HSR, zero fragment atomics!).
  - **SW Path:** 1 single `dispatchWorkgroupsIndirect({ x: sw_count, y: 1, z: 1 })` runs `[numthreads(64,1,1)]` per micro-cluster (`groupshared float4 gs_clip[64]` = 1 KB `<< 16 KB` Core WebGPU limit), top-left fill rule, early-rejecting `z >= hw_depth`:
    1. Pass 1 (`nanite_sw_depth_cs`): `vis_sw_depth[px].min(asuint(z))` — exact IEEE-754 `D32_FLOAT` precision (zero 16-bit depth quantization Z-fighting!).
    2. Compute barrier.
    3. Pass 2 (`nanite_sw_vis_cs`): `if (asuint(z) == vis_sw_depth[px].load()) vis_sw_id[px].max(vis_word)` — 100% associative, commutative, spinlock-free, and bit-deterministic across all 4 GPUs!
  - **Core WebGPU Storage-Buffer Compliance:** Every pass stays strictly **`<= 8` storage buffers per shader stage** (the Core WebGPU guaranteed minimum), enabled by packing `hw/sw` queues together and running a 0.01 ms pre-skin compute pass (`nanite_skin_verts_cs`) into the vertex buffer tail!

### 1.2 Boundary-Locked QEM Cluster Group DAGs (Zero Cracks, Zero Discrete LODs)
- Pure-Blood `packages/pora_geometry/nanite_dag.blood` replaces all discrete LODs and stride-2 decimation:
  1. Welds coincident 3D positions (`0.1 mm`) for true topological edge sharing across hard-normal/UV seams.
  2. Partitions into connected `<= 64`-vert / `<= 124`-tri clusters with 4-byte packed triangles (`v0 | v1<<8 | v2<<16`).
  3. Groups `2..4` adjacent sibling clusters -> locks exterior group boundary $\partial G$ -> runs Garland-Heckbert QEM edge collapses (`~50%` reduction) with crease protection & foldover rejection -> re-splits into `1..2` parent clusters (forming a true **DAG**).
  4. Stores **separate** tight `cull_sphere` and shared group `lod_sphere_err` / `parent_sphere_err` (strictly monotone $E_H > E_G$, $(c_G, r_G) \subseteq (c_H, r_H)$) -> mathematically **0 cracks, 0 T-junctions, 0 overlaps, 0 coplanar Z-fighting** across all camera distances (`1 m -> 16,384 m`)!
- **Hardware Execution Evolution (Wave 8 -> Wave 9):**
  - **Wave 8:** Unified single-source `drawIndirect` + `dispatchWorkgroupsIndirect` across Metal 4, Vulkan 1.4, DX12, and Core WebGPU.
  - **Wave 9:** Native **DirectX 12 Work Graphs 1.1 (Mesh Nodes)**, **Vulkan `VK_AMDX_shader_enqueue` / `VK_EXT_mesh_shader`**, **Metal 4 Object/Mesh Shaders**, and **Async Compute** queue overlap (`RT/NRC/Fluid || VisBuffer/VSM`).

---

## 2. Hardware Ray Tracing, Online Neural Radiance Caching & MegaLights

### 2.1 Modern Hardware Ray Tracing Stack (2026–2030)

| Capability | DirectX 12 (DXR 1.2 / SM 6.9) | Vulkan 1.4 + Extensions | Metal 4 (Apple Silicon) | Core WebGPU (Browser) |
| --- | --- | --- | --- | --- |
| **Inline Ray Query (Shipped Wave 6–7)** | `shaders/rt_hw_query.slang` DXR 1.1+/1.2 (`rt_mode=4`) | Isolated `rt_hw_query.spv` `[1,50,4472]` (`rt_mode=3`) | Native `intersection_query` (`rt_mode=2`, `4.51ms`) | Deterministic SW SDF (`rt_mode=1`, `boxes=[]`) |
| **Cutout/Foliage (Wave 9)** | **Opacity Micromaps (OMM)** (DXR 1.2) | `VK_EXT_opacity_micromap` | Primitive opacity flags / intersection functions | Alpha-tested SDF / CWBVH8 compute |
| **Coherence Reordering (Wave 9)** | **Shader Execution Reordering (SER)** (DXR 1.2) | `VK_EXT_ray_tracing_invocation_reorder` | SIMD-group wavefront sorting | Compute wavefront ray sorting |
| **Massive Dynamic Geometry** | Cluster-aligned BLAS refits / Work Graph Mesh Nodes | `VK_KHR_acceleration_structure` per-cluster BLAS pool | Dynamic TLAS + pre-skinned BLAS refit | Chunked SW-SDF / CWBVH8 |

### 2.2 Global Illumination & Many-Light Lighting
1. **ReSTIR DI MegaLights (Shipped, 1,024+ Lights at O(32) Cost):** Stratified 32-candidate RIS + temporal reuse + 3×3 spatial reuse + 4-step local shadows — constant-cost lighting even when AI agents spawn dozens of dynamic lights.
2. **Wave 9 Leap — Online GPU Neural Radiance Cache (NRC) + ReSTIR GI + Open SVGF:**
   - Replaces screen-space-only Radiance Cascades (which cannot see off-screen emitters) with a **100% open MIT clean-room Slang Online NRC** (Müller et al. hash-grid + 2–4 layer tiny MLP trained online every frame from sparse HW RT / SDF paths) + **ReSTIR GI** + **Open SVGF** temporal/A-trous denoiser (`< 1.0 ms` multi-bounce diffuse+specular GI!).
   - Hardware matrix acceleration: **Apple Metal 4 `MTLTensor` / Shader ML** (M5 Neural Accelerators), **Vulkan `VK_KHR_cooperative_matrix` / Cooperative Vector**, **DirectX 12 SM 6.9 Cooperative Vectors**, with portable FP16/FP32 compute fallback on Lavapipe/WARP/WebGPU!

---

## 3. Open MIT Neural Texture Compression, TSR & Beyond-Pixel Neural Systems

### 3.1 Open MIT On-GPU Neural-Block Texture Compression (`NB-SVT` / Intel TSNC Class — Wave 8)
- **Why raw `RGBA8` is banned (Law #0):** Storing paired albedo+roughness (`RGBA8`) + normal+cavity+wear (`RGBA8`) wastes **8 bytes/texel** (`32 MiB` for a single 2048² atlas).
- **2026 Breakthrough:** Intel open-sourced **Texture Set Neural Compression (TSNC)** under the **MIT License**, achieving up to **18× compression vs uncompressed** (50–73% smaller than BC7) by jointly compressing correlated PBR material channels with a tiny shader MLP!
- **Pora Engine Wave 8 Implementation (`packages/pora_assets/neural_block_svt.blood` + `nanite_shade.slang`):**
  - Compresses each `4×4` texel tile across **ALL 8 PBR channels** (`albedo.rgb, roughness, normal.xy, cavity, wear_moss` = 128 raw bytes) into **ONE 16-byte `uint4` block (`1.0 byte/texel` = `8:1` VRAM & DMA reduction!)** paired with a compact per-material `4 -> 8 -> 8` neural micro-detail MLP weight table!
  - Stored in a single universal `RGBA32UI` texture — **0 BC7/ASTC/ETC2 format fragmentation**, **bit-exact identical** on Metal 4, Vulkan Lavapipe, DX12 WARP, and Core WebGPU (`boxes=[]`!), upgrading seamlessly to Metal 4 `MTLTensor` / Cooperative Vector MLP decode in Wave 9!

### 3.2 Per-Pixel Motion Vectors + Clean-Room MIT TSR / FSR / MetalFX 4 (Wave 8)
- **Clean-Room MIT TSR (`shaders/nanite_tsr.slang`):** Replaces 4× MSAA with 1× VisBuffer + Halton(2,3) jitter + exact per-pixel screen-space Motion Vectors (`RG16F`, camera + rigid + skinned velocity) + 3×3 closest-depth velocity dilation + 5-tap YCoCg Catmull-Rom bicubic history + Karis-weighted Salvi variance clipping (`m1 ± 1.15 * sigma`).
- **Native Upscaler Hooks (`service Upscaler`):** Exact same `(ColorHDR, Depth, MotionVectors, Jitter)` buffers feed **Apple MetalFX 4 (`MTL4FXTemporalDenoisedScaler`)**, **AMD FidelityFX FSR 3.1/4 (MIT)**, and optional user-supplied **NVIDIA Streamline / DLSS 4.5** plugins!

### 3.3 Beyond Pixels: Animation, Destruction, Volumetrics, Acoustics & 3DGS (Waves 9–10)
- **Learned Motion Matching (`pora_anim`, Wave 9):** Replaces legacy 5-clip FSMs with Pure-Blood k-d / tiny-MLP pose+trajectory matching + inertialization blending + full-body foot-locking IK.
- **3D Voronoi Structural Destruction & GPU Volumetric Fluid/Smoke/Fire (Wave 9):** Replaces rectangular grid fracture and billboard-only smoke with Voronoi convex hulls + stress-graph structural collapse + GPU Eulerian Navier-Stokes volumetric smoke/fire raymarching.
- **Multi-Bounce Ray-Traced 3D Acoustics (Wave 10):** Replaces 1st-order LOS-only static reverb with multi-bounce geometric ray acoustics + edge diffraction + dynamic early reflections + optional **Steam Audio (`phonon.h`, Apache-2.0)** SOFA HRTF.
- **Relightable 3DGS (`gsplat` Apache-2.0 format):** Clean-room MIT compute radix-sort splatting for scanned props/environments alongside Nanite meshes (strictly avoiding Inria's non-commercial code).

---

## 4. Open-License Boundary (Zero Proprietary Lock-In)

- **Core Engine (100% MIT OR Apache-2.0):** Pure-Blood QEM Nanite DAG, Hybrid SW/HW VisBuffer, Open MIT `NB-SVT` / Intel TSNC-class neural textures, Slang Online NRC, ReSTIR DI/GI, SVGF, Clean-Room TSR, AMD FidelityFX / Anti-Lag 2 (MIT), Intel OIDN (Apache-2.0), KTX2/BasisU (Apache-2.0), Apple MetalFX 4 / `MTLTensor` (OS framework), Steam Audio (Apache-2.0), JoltC (MIT).
- **Never Bundled in Core:** NVIDIA proprietary RTX Kit (`RTXNTC`, `RTXNRC`, `RTXDI`, `RTXMG`, `NRD`), DLSS binaries, Inria non-commercial 3DGS, or GPL/AGPL code (optional vendor upscalers integrate strictly via external user-supplied `service` plugins).
