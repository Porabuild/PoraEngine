# Pora Engine — Zero-Stutter, Low-VRAM High-Res Texture & Agent-Native Architecture

> **Core Principle:** Pora Engine is built **exclusively for AI coding agents (Claude Code, Codex, Cursor, Antigravity), NOT for human GUI editors**. Every human-ergonomic compromise that causes shader stutter, traversal stutter, 12 GB texture bloat, or runtime overhead is permanently eliminated at the architectural level.

---

## 1. Why Agent-Only Design Unlocks Capabilities Human Engines Cannot Match

Human-facing engines (Unreal Engine 5, Unity, Godot) suffer from bloat, stutters, and VRAM explosions largely because humans demand visual node editors, dynamic runtime reflection, arbitrary runtime shader permutations, and massive hand-painted 4K texture sets.

Because **AI agents write code directly and recompile Blood in ~30 ms**:
- **Zero Visual Editor / Zero Dynamic Runtime Scripting Overhead:** No Blueprint VM, no GDScript interpreter, no Inspector reflection serialization, no arbitrary runtime shader graph compilers.
- **100% Ahead-of-Time Static Compilation:** Every entity archetype, material recipe, render pass, asset ID, and pipeline state is compiled statically into flat integer handles, `@derive(std.SoA)` tables, and pre-baked binary PSO archives.
- **Math-First & Procedural-First Worlds:** Agents author compact deterministic SDF/CSG geometry + OpenPBR procedural detail recipes instead of gigabytes of redundant bitmaps.
- **Machine-Readable Diagnostics Over Human GUIs:** Every subsystem emits compact JSON metrics, exact numeric `fix_hint`s, G-buffer diagnostic renders, and automated `uidiff` visual/motion verdicts.

---

## 2. High-Res Visuals at Minimal VRAM & Zero Texture Pop-In (100% Open License)

We solve the "12 GB VRAM + blurry mip pop-in" problem without proprietary NVIDIA NTC patent risk using a **4-layer open stack**:

| Layer | Technology (100% MIT / Apache-2.0) | VRAM / Disk Impact | Zero Pop-In Mechanism |
|---|---|---|---|
| **Layer 1: Infinite-Res Procedural Surfaces** | Blood `pkg/materials` + `pkg/noise` + Slang OpenPBR procedural detail shaders (stone, marble, wood, metal, fabrics, edge wear, decals) | **0 bytes VRAM** for infinite zoom detail | Evaluated mathematically per visible pixel in Visibility Buffer shading pass — never pops! |
| **Layer 2: Supercompressed Base Assets** | **Khronos KTX2 + Basis Universal** (Apache-2.0) transcoded to hardware **BC7 / ASTC / ETC2** | **5–10× smaller on disk & browser download** | Hardware block decode (`0.0 ms` shader cost) |
| **Layer 3: Sparse Virtual Texturing (SVT) + Predictive Lookahead** | `pora_rhi.VirtualTexturePager` — GPU sampler-feedback page requests + **velocity/frustum predictive prefetch** + hard per-frame DMA byte cap (`<= 2 MB/frame`) | **4–8× lower peak VRAM** (only visible screen texels resident!) | **Smooth 150 ms cross-fade (`mip_blend`)** as higher-res pages arrive — never snaps from blurry to sharp! |
| **Layer 4: On-GPU Detail Super-Resolution** | Open MIT Slang compute / Metal 4 `MTLTensor` / Vulkan Cooperative Matrix **2×–4× PBR micro-detail synthesizer** + **AMD FidelityFX / Intel OIDN / MetalFX 4** | Turns 512px–1K base tiles into crisp 4K perceived detail (**~8–16× VRAM reduction**) | Runs inline on GPU; zero NVIDIA NTC SDK lock-in |

---

## 3. Zero-Stutter Architecture — Eliminating Every Stutter Class by Law

Stutter is treated as a **compile-time / CI correctness failure**, not a late-stage optimization task:

### 3.1 Zero Shader Compilation Stutter
1. **Fixed Uber-Pipeline Visibility Buffer Architecture:** Because geometry rasterization writes only a 64-bit `(InstanceID, MeshletID, TriID)` visibility buffer and material evaluation runs in a small fixed set of material-class compute shaders, an entire game needs **~12–24 total PSOs** instead of 50,000 forward/deferred permutations.
2. **Offline Multi-Target Precompilation:** All shaders precompile offline to:
   - macOS/iOS: **`.metallib` + `MTLBinaryArchive`** (`0.0 ms` runtime JIT)
   - Linux/Windows Vulkan: **`VK_EXT_graphics_pipeline_library` + pre-baked `VkPipelineCache`**
   - Windows DX12: **Signed DXIL + PSO library cache**
   - Browser WebGPU: Pre-warmed minimal WGSL uber-pipeline set at boot
3. **Hard Runtime Guard (`FrameBudgetGuard`):** Any runtime PSO compilation during active gameplay triggers a CI test failure (`runtime_pso_compiles == 0` invariant!).

### 3.2 Zero Traversal & Asset Streaming Stutter
1. **Strict Thread & Queue Isolation:** Simulation and render threads **never** call blocking disk I/O, PNG/KTX2 decode, mesh decompression, or unbounded GPU uploads.
2. **Dedicated Async DMA Copy Queue + Hard Frame Byte Cap:** Streaming uploads run through a bounded ring buffer (`max_upload_bytes_per_frame = 2 MiB` native / `512 KiB` WebGPU). Remaining pages spill seamlessly to the next frame without ever spiking frame time.
3. **Predictive Velocity & Cell Lookahead:** The streaming scheduler prefetches meshlet DAG pages and SVT texture tiles along `camera_pos + velocity * 1.5s` well before the player reaches a zone boundary.

### 3.3 Zero Allocation, GC, Physics & Spawn Stutter
1. **Zero GC + `@budget(max_heap_allocs: 0)`:** Blood has no garbage collector, and every gameplay tick and GPU frame extraction is CI-verified at **0 heap allocations**.
2. **Pre-Allocated GPU Ring & Render Graph Transient Aliasing:** `pkg/gpu.FrameRing` and `pora_rhi.RenderGraph` reuse fixed VRAM heaps every frame with zero per-frame GPU allocation.
3. **Smooth Spawn & LOD Transitions:** Entities, meshlet LOD cuts, and texture mips cross-fade or scale smoothly over multiple frames—eliminating single-frame visual pops caught by `uidiff motion`.

### 3.4 Automated Stutter CI Gate
Every benchmark/playtest run validates:
- `runtime_pso_compiles == 0`
- `heap_allocs_per_tick == 0`
- `frame_budget_misses == 0` (no frame > `1.5×` target frame time, e.g., `12.5 ms` at 120 Hz / `25 ms` at 60 Hz)
- `dma_upload_bytes <= per_frame_cap`
- `uidiff motion` reports `stutter == 0`!
