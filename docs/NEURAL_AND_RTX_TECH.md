# Modern Real-Time Graphics, RTX & Neural Rendering Bible (2026)

> Technical research reference for building a next-generation, cross-platform (Windows, Linux, macOS, Browser/WebGPU) game engine in **Blood**. Every API, extension, benchmark figure, and licensing boundary reflects the 2025–2026 graphics ecosystem.

---

## 1. The Modern GPU-Driven Rendering Pipeline

Traditional CPU-submitted forward/deferred pipelines hit two walls simultaneously: CPU draw-call overhead and G-buffer memory bandwidth. Every top-tier 2026 engine converges on a **fully GPU-driven, bindless, visibility-buffered render graph**.

```mermaid
flowchart LR
    A["Asset Cook (glTF/USD -> meshoptimizer + clusterlod + KTX2/NTC)"] --> B["Bindless Global Heaps (VK_EXT_descriptor_heap / DX12 / Metal Residency)"]
    B --> C["GPU Culling & LOD DAG Traversal (Compute / Task Shaders / DX12 Work Graphs)"]
    C --> D["Visibility Buffer Pass (64-bit TriID + InstanceID, Mesh Shaders / Compute SW-Raster)"]
    D --> E["Material Shading Pass (OpenPBR / Neural Materials + NTC Decode)"]
    E --> F["Hybrid Lighting & GI (MegaLights / ReSTIR DI+GI+PT + Neural Radiance Cache)"]
    F --> G["Denoise + Neural Upscale + Frame Gen (DLSS 4.5 / FSR 4 / MetalFX 4 / NRD / SVGF)"]
    G --> H["Post-FX (AgX/ACES 2.0, Auto-Exposure, Volumetrics, Blood UI HUD)"]
```

### 1.1 Visibility Buffer (Decoupling Geometry from Shading)
- **Why classic G-buffers lose:** Storing albedo, world normals, roughness, metalness, motion vectors, and emissive across 4–6 fat render targets burns massive memory bandwidth and forces pixel shaders to execute on occluded/overdrawn fragments.
- **How a Visibility Buffer works:**
  1. Primary geometry pass writes a single compact **32–64 bit `uint`** per pixel (`InstanceID | MeshletID | TriangleID` + depth). No material math runs during rasterization.
  2. A tile-classified compute/fullscreen shading pass reads the winning pixel's IDs, pulls the 3 triangle vertices from global bindless storage buffers, computes screen-space barycentrics and analytic derivatives (`ddx`/`ddy` for mip selection), and evaluates each material **exactly once per visible pixel**—grouped by material ID to eliminate warp divergence.
- **Bonus for Neural Shading & WebGPU:** Grouping visible pixels by `MaterialID` in compute tiles creates coherent warps/subgroups—ideal for both **Cooperative Vector / `MTLTensor` neural material inference** and **WebGPU compute shading**!

### 1.2 Meshlets, Virtualized Geometry (Nanite-Style DAGs) & Work Graphs
- **Meshlets (`meshoptimizer` / `clusterlod`):** Raw triangle soups are partitioned offline into bounded clusters (typically `<= 64` vertices, `<= 124–128` triangles) with bounding spheres and backface normal cones.
- **Continuous LOD DAG:** Clusters are simplified bottom-up into a Directed Acyclic Graph (DAG) of cluster groups (optionally using METIS graph partitioning to minimize shared boundary edges). At runtime, a single GPU compute pass selects the exact cut of the DAG whose projected screen-space error is `< 1 px`, streams resident cluster pages on demand, and performs two-phase Hi-Z occlusion + frustum + normal-cone culling.
- **Hardware Execution Tiers:**
  - **DX12 (Windows):** Mesh Shaders + **Work Graphs with Mesh Nodes** (GPU shaders spawn other GPU shaders and dynamically switch mesh-shader PSOs with zero CPU involvement).
  - **Vulkan 1.4 (Linux/Windows):** `VK_EXT_mesh_shader` + indirect multi-draw (`vkCmdDrawMeshTasksIndirectCountEXT`).
  - **Metal 3/4 (macOS/iOS):** Native Object + Mesh Shaders with Metal compute culling.
  - **WebGPU (Browser):** No standardized browser mesh shaders yet—use a **WebGPU Compute Culling + Indirect Draw / Compute Software Rasterizer** (proven in open-source `nanite-webgpu` pipelines) for small sub-pixel triangles and hardware raster for larger triangles.
- **Foliage & Hair Breakthroughs (2025–2026):**
  - **Nanite Foliage / Voxelized Distant Aggregates (UE 5.7 paradigm):** Replaces alpha-tested billboard cards (which murder overdraw and ray traversal) with micro-instanced assemblies up close and voxelized representations at distance, plus GPU-driven wind skinning.
  - **Linear-Swept Spheres (LSS):** Hardware-accelerated sphere/curve primitives (NVIDIA Blackwell / RTX Kit) for strand hair, fur, and grass—up to **3× less geometric VRAM** and far faster ray traversal than triangle tubes.

### 1.3 Bindless Architecture & Render Graphs (Frame Graphs)
- **Bindless Convergence (2026):** All three native APIs have finally converged on descriptor-heap-style global indexing:
  - DX12: Descriptor Heaps + SM 6.6 `ResourceDescriptorHeap[]`
  - Vulkan 1.4 / Roadmap 2026: `VK_EXT_descriptor_heap` (plus `VK_EXT_descriptor_indexing` baseline)
  - Metal 4: Argument Buffers + **Residency Sets**
  - WebGPU: Large bind groups + texture arrays / storage buffer tables (W3C bindless proposal active, fallback cleanly via material-indexable storage buffers + texture atlases/2D arrays).
- **Render Graph (DAG Compiler):** Every frame is declared as a graph of passes reading/writing virtual handles. The graph compiler:
  1. Prunes dead passes whose outputs aren't consumed.
  2. Infers optimal pipeline barriers, layout transitions, and async-compute queue splits automatically.
  3. **Aliases transient VRAM** across non-overlapping render targets/buffers (often cutting render-target VRAM by 40–60%).

### 1.4 Killing Shader Compilation Stutter Permanently
- **Offline Multi-Target Precompilation (Slang):** Never ship raw uncompiled shader permutations to players.
- **API-Native Pipeline Pre-Caching:**
  - **Vulkan:** `VK_EXT_graphics_pipeline_library` (GPL) compiles shader stages independently + persistent `VkPipelineCache`.
  - **Metal:** Pre-baked **`MTLBinaryArchive`** + `.metallib` shipped in app bundle (0.0 ms runtime JIT).
  - **DX12:** Pre-compiled signed DXIL + driver PSO library caches + async background PSO warmup on loading screen.
  - **WebGPU:** Minimal uber-compute/visibility-buffer shader set (only ~12–20 core pipelines instead of 10,000 material permutations!) so browser cold-start stays under ~300 ms.

---

## 2. Hardware Ray Tracing, Path Tracing & Many-Light Systems

### 2.1 Modern Hardware Ray Tracing Stack (2025–2026)

| Capability | DirectX 12 (DXR 1.2 / SM 6.9) | Vulkan 1.4 + Extensions | Metal 4 (Apple Silicon) | WebGPU (Browser) |
|---|---|---|---|---|
| **Ray Tracing Core** | DXR 1.1/1.2 (`TraceRay`, Inline `RayQuery`) | `VK_KHR_ray_tracing_pipeline`, `VK_KHR_ray_query` | `MTLAccelerationStructure`, hardware intersector | **Software CWBVH8 / BVH4** in WGSL `@compute` |
| **Cutout/Foliage Acceleration** | **Opacity Micromaps (OMM)** (DXR 1.2) | `VK_EXT_opacity_micromap` (`VkMicromapEXT`) | Primitive opacity flags / intersection functions | Alpha-tested traversal or SDF proxy |
| **Coherence / Divergence Fix** | **Shader Execution Reordering (SER)** (DXR 1.2 / SM 6.9) | `VK_EXT_ray_tracing_invocation_reorder` (Khronos multi-vendor) | Compute wavefront sorting | Compute wavefront ray-sorting queues |
| **Massive Dynamic Geometry** | **RTX Mega Geometry** (CLAS) | `VK_NV_cluster_acceleration_structure` (CLAS) | Dynamic instance TLAS + compute BLAS refit | Chunked TLAS + static CWBVH8 BLAS |
| **Hair / Fur Primitives** | Linear-Swept Spheres (LSS) | LSS extension (Blackwell) | Native Curve primitives (`MTLAccelerationStructureCurveGeometryDescriptor`) | Ribbon/capsule compute fallback |

- **Why OMM + SER + Mega Geometry matter:**
  - **OMM** eliminates slow software any-hit shader invocations on alpha-cutout leaves/fences, accelerating foliage ray traversal massively.
  - **SER (`VK_EXT_ray_tracing_invocation_reorder`)** dynamically groups incoherent secondary bounce rays by material/hit before shading, routinely delivering **30–50%+ path-tracing speedups**.
  - **RTX Mega Geometry (`VK_NV_cluster_acceleration_structure`)** builds BVHs over **clusters (CLAS)** instead of raw triangles—enabling **up to 100× more ray-traced triangles** with streaming LODs matching virtualized raster geometry.

### 2.2 Real-Time Lighting & Global Illumination
1. **ReSTIR DI / GI / PT (Reservoir-based Spatiotemporal Importance Resampling):**
   - Makes **1 sample-per-pixel (spp)** path tracing converge cleanly by reusing good light/path reservoirs across neighboring pixels (spatial) and prior frames (temporal).
   - Enables **hundreds to millions of dynamic emissive/analytic lights** without shadow-map budgets (same core principle behind Unreal's **MegaLights** stochastic clustered direct lighting).
   - **Massive AI-agent win:** Agents famously ruin framerates by spawning 50 shadow-casting lights. Stochastic ReSTIR DI/MegaLights makes light count nearly constant-cost!
2. **Tiered GI Architecture (Same Scene, Scalable Cost):**
   - **Tier 4 (RTX / High-End):** Full Path Tracing with ReSTIR DI + ReSTIR GI + **Neural Radiance Cache (NRC)** + DLSS 4.5 Ray Reconstruction / FSR Ray Regeneration.
   - **Tier 3 (Apple Metal 4):** Hardware Ray-Traced GI + Inline `MTLTensor` Radiance Cache + `MTLFXTemporalDenoisedScaler`.
   - **Tier 2 (Mid-Range Native):** Screen-Space GI (SSGI) + Signed Distance Field GI / Cascade Radiance Probes (Lumen-style software fallback) + ReSTIR DI.
   - **Tier 1 (Browser WebGPU):** Screen-space + Radiance Cascades (2D/3D) or optional Software CWBVH8 Compute Path Tracer + ReSTIR DI/GI + SVGF denoiser.

---

## 3. Complete Neural Rendering & Neural Graphics Taxonomy (2026)

Modern "neural rendering" is **NOT** running a slow 20B diffusion video model per frame (that has awful latency, temporal hallucination, and zero gameplay determinism). Production 2026 neural graphics means **tiny, specialized neural networks (MLPs / Transformers / GATs) running inline inside shaders or dedicated GPU/NPU stages under sub-millisecond budgets**.

### 3.1 Hardware Tensor Primitives & Single-Source Shading (**Slang**)

| Platform / API | Native Tensor / Neural Primitive | How Our Engine Targets It |
|---|---|---|
| **Windows DX12** | **DirectX Cooperative Vectors** (SM 6.9 / Agility SDK) + DirectML | Slang compiles `CoopVec` -> DXIL SM 6.9; fallback DP4a/FP16 compute |
| **Linux / Win Vulkan 1.4** | **`VK_NV_cooperative_vector`** (per-thread small MLP) + **`VK_KHR_cooperative_matrix`** (+ `maintenance1` 2026) | Slang compiles `CoopVec` -> SPIR-V; fallback subgroup FP16/INT8 |
| **macOS / iOS Metal 4** | **`MTLTensor`** + inline **Metal Shader ML (`tensorOps`)** + ML Command Encoders + M5 Neural Accelerators (quantized tensors) | Slang -> MSL + Metal 4 `MTLTensor` binding shim |
| **Browser WebGPU** | `shader-f16` + `subgroups` (`subgroup-size-control`) + **WebNN / ONNX Runtime Web** zero-copy `MLTensor` / storage buffer sharing | Slang -> WGSL compute + optional WebNN worker |

- **Why Slang (Khronos-governed) is mandatory:**
  - Compiles **one modular shader codebase** to **SPIR-V 1.6, DXIL SM 6.9, Metal MSL, and WGSL**.
  - First-class support for **Cooperative Vectors**, ray tracing, mesh shaders, and **built-in Automatic Differentiation (`[Differentiable]`, `fwd_diff`, `bwd_diff`)** + **SlangPy** for PyTorch training of neural textures/materials/radiance caches using the **exact same shader code** that ships in the engine!
  - Solves Blood's empirical Naga limitation observed in `pkg/ui/build-shaders.sh` (where Naga couldn't single-source WGSL -> MSL + HLSL cleanly).

### 3.2 Neural Texture Compression (NTC)
- **What it is:** Compresses up to **16 correlated PBR material channels** (albedo, normal, roughness, metalness, AO, height, coat, fuzz) jointly into a compact multi-resolution latent feature grid + a tiny MLP decoder.
- **Measured Real-World Impact:**
  - **80–85%+ VRAM reduction** (e.g., **6.5 GB -> ~970 MB** in NVIDIA / independent benchmarks) while retaining higher micro-frequency fidelity than BC7 because cross-channel correlations (e.g., normal crevices aligned with albedo darkening) are encoded jointly.
- **Three Runtime Execution Modes (Crucial for Cross-Platform + Browser!):**
  1. **Inference on Sample (Inline Neural Shader):** Decodes texels on the fly in the visibility-buffer material pass.
     - With Hardware Cooperative Vectors (Blackwell / Metal 4 Neural Accelerators): **~0.5–0.8 ms/pass** (with stochastic filtering ~1.1–1.9 ms on RTX 4090).
     - Without Cooperative Vectors (DP4a compute fallback): **2.8 ms+** (too expensive per pixel).
  2. **Inference on Feedback:** Uses Sampler Feedback to decode only visible mip tiles into a resident cache.
  3. **Inference on Load (Universal Fallback — Linux low-end & Browser WebGPU!):** Ships the exact same tiny `.ntc` asset on disk/CDN (cutting web download sizes 5–8×!), then runs a one-time GPU compute pass on load to transcode into native **BC7 / ASTC / RGBA** textures with **0.0 ms runtime shading overhead**!

### 3.3 RTX Neural Materials
- **What it is:** Offline-trains a tiny MLP to approximate expensive multi-layered OpenPBR / MaterialX film shaders (layered lacquer, brushed anisotropic metal, woven fabric, iridescent clearcoat, complex procedural stacks).
- **Measured Impact:** Up to **~5× faster material evaluation** vs. evaluating deep analytical node graphs per pixel, turning complex procedural/cinematic materials into a single uniform Cooperative-Vector / `MTLTensor` shader pass (also eliminates PSO permutation explosion!).

### 3.4 Neural Radiance Cache (NRC)
- **What it is:** A tiny hash-grid + MLP (typically 2–4 hidden layers, 64 neurons) **trained online every frame** using a small budget of full multi-bounce path-traced training rays, then queried by all primary/secondary camera rays to terminate bounces early.
- **Measured Impact:** Adapts instantaneously to dynamic moving lights, animated geometry, and destructible walls (no baking!), accelerating complex multi-bounce path tracing by **6× to 100×** over brute-force Monte Carlo tracing.
- **Cross-Vendor Alignment:** NVIDIA RTXNRC, AMD FSR Redstone Radiance Caching, and open Slang/Cooperative-Vector/Metal 4 `MTLTensor` implementations all share the same core Müller et al. architecture.

### 3.5 Neural Upscaling, Denoising & Frame Generation (2026 Landscape)

| Vendor / Tech | Super Resolution | Ray Denoising | Frame Generation | Hardware / OS Scope |
|---|---|---|---|---|
| **NVIDIA DLSS 4.5** | 2nd-gen Transformer SR (FP8/Tensor) | **Ray Reconstruction (RR)** 2nd-gen Transformer | **Dynamic Multi-Frame Gen (MFG)** up to 6× | NVIDIA RTX (Win DX12/VK, Linux VK) |
| **AMD FSR Redstone (FSR 4)** | ML Upscaling (FP8 RDNA4, INT8 RDNA3/APU) | **FSR Ray Regeneration** + Radiance Caching | **ML Frame Generation** | AMD + cross-vendor fallback (Win/Linux) |
| **Intel XeSS 2 / 3** | XMX + DP4a ML Upscaling | NRD / custom | **XeSS Frame Gen / MFG** | Intel Arc + DP4a cross-vendor |
| **Apple MetalFX 4** | Temporal + Spatial MetalFX | **`MTLFXTemporalDenoisedScaler`** (unified denoise+upscale) | **MetalFX Frame Interpolation** | Apple Silicon M1–M5+ (macOS/iOS) |
| **Open / Browser Fallback** | Custom Temporal Anti-Aliasing/Upscaling (TAAU/TSR-lite) in Slang | **SVGF** / open ReBLUR-style A-trous / **OIDN** (Apache 2.0, runs on WebGPU/WebNN) | Optical-flow / motion-vector interp (optional) | Linux all GPUs, WebGPU browsers |

- **Integration Strategy:** Wrap **NVIDIA Streamline** (handles DLSS 4.5 + Reflex + multi-vendor plugins), **AMD FidelityFX SDK**, **Apple MetalFX 4**, and our **MIT-clean Slang TAAU+SVGF/ReBLUR** fallback behind a single Blood **`service Upscaler`** with clean `provide { ... }` layers! Every backend consumes the exact same standardized frame buffers: `ColorHDR`, `Depth`, `MotionVectors`, `DiffuseAlbedo`, `SpecularAlbedo`, `WorldNormal`, `Roughness`, `CameraJitter`.

### 3.6 3D & 4D Gaussian Splatting (3DGS / 4DGS / 3DGRUT / GHPT)
- **Why vanilla 3DGS failed in games:** Baked lighting (cannot relight), no collisions, pinhole-only rasterizer (no reflections/refractions), huge memory for 4D animations.
- **How 2025–2026 breakthroughs made it game-ready:**
  - **Hybrid 3D–4DGS:** Static world stays compact 3D Gaussians; only moving elements allocate 4D temporal parameters.
  - **3DGRUT (NVIDIA 3D Gaussian Unscented Transform):** Replaces EWA linearization with Unscented Transform sigma points, unlocking **secondary ray tracing (reflections/refractions)** and arbitrary camera lenses inside Gaussian scenes.
  - **GHPT + Inverse-Rendered Relightable 3DGS:** Decomposes splats into geometry + BRDF channels (albedo/normal/roughness) paired with a coarse proxy/LiDAR mesh underneath for Jolt physics collisions, shadow casting, and dynamic RTGI.
  - **WebGPU 3DGS:** Runs natively in browsers via WebGPU radix-sort compute + instanced splat shaders (plus ONNX Runtime Web dynamic Gaussian generators for avatars/effects).
- **Engine Role:** First-class `GaussianSplat` renderable component alongside `Mesh` and `SdfVolume`—ideal for photogrammetry backdrops, foliage clusters, scanned props, and TRELLIS.2 direct Gaussian outputs!

### 3.7 Neural Technologies Beyond Pixels (Geometry, Characters, Animation, Physics, Audio)
- **Neural Geometry & Displacement Maps (NDM):** Evaluates fine micro-surface depth, opacity, and normals on coarse base meshes without millions of triangles, decoupled from lighting so dynamic lights/shadows work cleanly.
- **RTX Neural Faces & RTX Skin:** Analytical subsurface scattering (SSS) + LSS strand hair + real-time Tensor-Core neural face synthesis turning lightweight animated rigs into film-grade expressive digital humans.
- **Neural Volumetrics:** Compact neural fields predicting cloud/fog/smoke density and multi-scattering transmittance without giant 3D voxel grids.
- **Learned Motion Matching (Neural Animation):** Compresses multi-gigabyte motion-capture databases into compact latent MLPs (~few MB) that predict responsive next-frame character poses from player trajectory + velocity—shrinking download/browser sizes by 50× while keeping AAA locomotion feel.
- **Neural Cloth & Neural Physics (NeDO / GATs):** Lightweight neural networks trained on offline FEM/PBD cloth & soft-body sims predict realistic garment wrinkles, cape billowing, and squishy soft bodies **up to 100× faster than classical PBD/FEM**, viable even on Apple Silicon and WebGPU!
- **Ray-Traced & Neural Acoustics:** **Steam Audio** (`phonon.h` C API) provides real-time ray-traced occlusion, reflections, diffraction, and SOFA HRTF binauralization across Windows/Linux/macOS/WASM; neural impulse-response predictors and neural audio codecs slash reverb compute and asset size.

---

## 4. Critical Licensing & Vendor-Lock Reality Check

> [!WARNING]
> **NVIDIA RTX Kit (`NVIDIA-RTX/RTXNTC`, `RTXNRC`, `RTXDI`, `RTXMG`, `RTXPT`) and NRD are NOT MIT/Apache open source.** They are *source-available* under NVIDIA proprietary SDK license agreements (restricting redistribution, non-competition, and training competing neural models). Similarly, DLSS binaries are proprietary, and MetalFX 4 / `MTLTensor` are Apple-platform-only.

**Our Architectural Defense (Zero Lock-In + Full Cutting-Edge Power):**
1. **MIT-Clean Core Engine (100% open & cross-platform):** Implement the *published algorithms* cleanly in **Slang + Blood**: Visibility Buffer, `meshoptimizer`/`clusterlod` Virtualized Geometry DAG, ReSTIR DI/GI/PT, open Slang NTC decoder (Vaidyanathan et al. 2023), open Slang NRC (Müller et al. 2021), open SVGF/A-trous temporal denoiser, TAAU, and WebGPU Software CWBVH8 ray tracer.
2. **Optional Pluggable IHV Backend `layer`s:** Load NVIDIA Streamline (DLSS 4.5 / Reflex), RTX Kit SDK bridges, AMD FidelityFX SDK (FSR 4), Intel XeSS 2/3, and Apple MetalFX 4 dynamically as optional Blood `service` layers when present on the host OS/GPU.
   - Result: Clean open-source core license, **works on macOS + Linux + Windows + Browser out of the box**, AND unlocks every single flagship NVIDIA Blackwell / AMD RDNA 4 / Apple M5 hardware feature at 100% native speed when running on that hardware!
