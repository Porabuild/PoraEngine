# Master Blueprint: Pora Engine — Zero-Legacy, AI-Agent-First 2026–2030 Bleeding-Edge Game Engine in Blood

> **Vision & Law #0 (`AGENTS.md`):** Build a cross-platform (**macOS Metal 4, Linux Vulkan 1.4, Windows DX12 / DXR 1.2, Browser WebGPU + WASM32 SIMD128**) game engine in **Blood (`v0.0.25+`)** with **ZERO legacy and ZERO backwards compatibility** — where **Claude Code, Codex, Cursor, and Antigravity** autonomously ship games that outperform Unreal 5, Unity, Godot 4, Bevy, and Three.js using 2026–2030 SIGGRAPH-frontier systems (Nanite QEM Cluster Group DAGs + Hybrid SW/HW Visibility Buffer, Open MIT On-GPU Neural Block Texture Compression, Online GPU Neural Radiance Caching, Clean-Room TSR, Direct-Drive NVMe `.ppak` Nanite Page Streaming, Live Multi-Threaded `pora_jobs`, Learned Motion Matching, 3D Voronoi Structural Destruction, Multi-Bounce Ray-Traced Acoustics, WebTransport Server Meshing, and 1,000× Accelerated AI-Agent Simulation).

---

## Companion Deep-Dive Specifications

1. **[`BLEEDING_EDGE_2026_AUDIT.md`](BLEEDING_EDGE_2026_AUDIT.md)** — Ruthless 11-pillar frontier audit, honest current grades, exact legacy-deletion ledger, empirical Slang `2026.24.2` 4-target portability proofs, and concrete zero-collision **Wave 8–10 Blueprint**.
2. **[`NEURAL_AND_RTX_TECH.md`](NEURAL_AND_RTX_TECH.md)** — 2026–2030 GPU-driven Hybrid SW/HW Visibility Buffer, QEM Nanite DAGs, DX12 Work Graphs 1.1 / `VK_AMDX_shader_enqueue` / Metal 4 `MTLTensor`, DXR 1.2 (OMM+SER), Open MIT Neural Block Texture Compression (`NB-SVT` / Intel TSNC), Online GPU Neural Radiance Cache (NRC), ReSTIR DI/GI/PT, Clean-Room TSR / FSR / MetalFX 4, and Relightable 3DGS.
3. **[`ZERO_STUTTER_AND_TEXTURE_ARCHITECTURE.md`](ZERO_STUTTER_AND_TEXTURE_ARCHITECTURE.md)** — Zero-stutter law, banning raw `RGBA8` textures and discrete HLODs, Direct-Drive 4096B NVMe `.ppak` Nanite Cluster Page Streaming, `< 0.1 ms` `RespawnSnapshotRing`, and 500+ FPS `LowLatencyVrrPacer`.
4. **[`AGENT_FIRST_DESIGN.md`](AGENT_FIRST_DESIGN.md)** — Structurally eliminating all 5 AI-agent 3D failure modes via Semantic 3D Constraint Scene IR, `LevelSpec v1`, 17-tool native streaming MCP + in-process `uidiff` visual/motion QA, Nanite diagnostic buffers, Blood VM deterministic fuzzing, and 1,000× headless accelerated simulation.
5. **[`CORE_AND_CROSSPLATFORM_SPEC.md`](CORE_AND_CROSSPLATFORM_SPEC.md)** — Blood `0.0.25` Pure-Blood-First implementation spec for `@derive(std.SoA)` ECS, linear-handle RHI & Render Graph, `@derive(abi.*)` + Slang zero-drift shaders, live `pora_jobs`, `pora_io` / `pora_io_native`, `pora_world` `WorldPos64`, `joltc`, `miniaudio`/Steam Audio, WebTransport QUIC, and `<= 256 KB` WASM32 + WebGPU.
6. **[`LICENSING_AND_STACK.md`](LICENSING_AND_STACK.md)** — Strict 100% permissive **MIT OR Apache-2.0** legal clearance for every frontier system (zero proprietary NVIDIA RTX SDK lock-in, zero Inria non-commercial 3DGS, zero GPL/AGPL).

---

## 1. Why Pora Engine Beats Every Engine on the Market for AI Agents

| Dimension | Unreal Engine 5.8/5.9 | Unity 6 | Godot 4 | Bevy (Rust) | Three.js / Web | **Pora Engine (Blood)** |
| --- | --- | --- | --- | --- | --- | --- |
| **Legacy / Back-Compat Drag** | 25+ years C++ / UObject / Editor | 20+ years Mono / C# / Scenes | 15+ years Nodes / GDScript | Low (churny Rust macros) | WebGL legacy baggage | **ZERO legacy, ZERO back-compat shims (Law #0)** |
| **Opaque GUI / Binary State** | Severe (`.uasset`, Blueprints) | High (GUID YAML, Inspector) | Low (`.tscn`, ID fragility) | Zero | Zero | **Zero** (typed Blood + declarative `LevelSpec v1` JSON) |
| **Incremental Check Loop** | 30s–5m (C++ link) | 5–20s (domain reload) | ~1–2s (GDScript) | 140–240ms check / slow link | <1s (Vite HMR) | **~30ms `blood check`** + live `dylib` state hot-reload |
| **AI Coding Friction** | High (C++ macros + Blueprints) | Medium (API + Inspector drift) | Low-Med (dynamic typing) | High (lifetimes `'a`, churn) | Very Low (TS) | **Ultra-Low** (zero lifetimes, linear GPU safety, typed effects) |
| **Peak Graphics & Neural Tech** | Tier 4 AAA (Nanite, Lumen, MegaLights, TSR) | Tier 3 (HDRP, DLSS) | Tier 2 (Forward+) | Tier 2 (growing meshlets) | Tier 1–2 (WebGPU only) | **Tier 4 Native (Nanite Hybrid SW/HW VisBuf + HW RT + Open NB-SVT + Online NRC + TSR) -> Tier 1 Browser WebGPU (`boxes=[]`)** |
| **CPU Runtime Perf & Zero GC** | Native C++ (heavy runtime) | C# GC pauses | GDScript slow / C# GC | Native Rust | JS GC + single-thread | **Native LLVM + live `pora_jobs` fiber pool, zero GC, `@budget(max_heap_allocs: 0)`** |
| **Deterministic Replay & Fuzzing** | Hard / custom | Hard / custom | Manual | Partial | Manual | **Built-in Blood VM `std.Tape` fuzz/shrink/replay + 1,000× accelerated headless playtest** |
| **Automated Agent Visual QA** | External / slow | External / slow | External | External | Playwright pixel diff | **17-tool native MCP + `uidiff` OKLab / motion stutter & teleport / Nanite diagnostics** |
| **Browser Export** | Dropped / Cloud stream | Heavy WebGPU/WASM | Export friction | Medium WASM + WebGPU | Native | **First-class `<= 256 KB` `wasm32` SIMD128 + Core WebGPU (`boxes=[]` parity vs Metal 4!)** |

---

## 2. Full Layered Engine Architecture & Blood Workspace Topology

```mermaid
flowchart TB
    subgraph AgentLayer["AI Agent Control Plane (Zero-Friction Claude / Codex / Antigravity Interface)"]
        MCP["pora_cli (17-Tool Streaming MCP JSON-RPC 2.0 + Live Reload + Zoom Audit)"]
        QA["uidiff Visual/Motion QA (OKLab Parity, Stutter/Teleport=0, Nanite Diagnostics)"]
        IR["pora_scene (Declarative LevelSpec v1 + 3D Spatial Constraint Solver + Biomes)"]
    end

    subgraph FrontierCore["Pure-Blood-First Frontier Core (caps: [], VM-Fuzzable, Zero-Alloc, <=256KB WASM32)"]
        ECS["pora_ecs (Hybrid @derive(std.SoA) + Generational EntityId + FixedClock)"]
        NANITE["pora_geometry (Boundary-Locked QEM Cluster Group DAG + Zero-Crack Verifier)"]
        ASSETS["pora_assets (Pure-Blood .glb, KTX2/BasisU, Open MIT 8:1 Neural-Block SVT)"]
        WORLD["pora_world + pora_io (WorldPos64 16x16km + 4096B .ppak Nanite Page Pool + <0.1ms Respawn)"]
        ANIM["pora_anim (DualQuat GPU Skinning + Full-Body IK -> Wave 9 Motion Matching)"]
        PHYS["pora_physics (CCD, XPBD Cloth, Foliage -> Wave 9 3D Voronoi Structural Destruction)"]
        RG["pora_rhi (Linear Handles, @derive(abi.*), Render Graph DAG, LowLatencyVrrPacer)"]
    end

    subgraph NativeShims["Thin OS / Hardware Shims (STRICTLY Native-Only; Never Imported by pora_web)"]
        IO["pora_io_native (macOS MTLIO/F_NOCACHE, Linux O_DIRECT+io_uring, Win32 Overlapped/DirectStorage)"]
        JOBS["pora_jobs (Lock-Free Chase-Lev Work-Stealing Pool, min(cores,4), Bit-Exact Parallelism)"]
        JOLT["pora_physics_jolt (Jolt Physics joltc MIT) + pora_audio (miniaudio MIT-0 + Steam Audio Apache-2.0)"]
        NET["pora_net + pora_net_native (GGPO Rollback + WebRTC -> Wave 10 WebTransport QUIC Server Meshing)"]
    end

    subgraph Backends["Single-Source Khronos Slang 4-Target GPU Backends (boxes=[] Parity)"]
        M4["macOS Metal 4 (HW RT, Hybrid SW/HW VisBuf, MTLTensor, MetalFX 4, AppKit VRR)"]
        VK["Linux Vulkan 1.4 (VK_KHR_ray_query, Lavapipe Core {1,50,4427}, dlopen Wayland/X11)"]
        DX["Windows DX12 (DXR 1.2 OMM+SER, Work Graphs 1.1, WARP CI, Win32 DXGI ALLOW_TEARING)"]
        WEB["Browser Core WebGPU + <=256KB Blood WASM32 SIMD128 (Hybrid SW/HW VisBuf + TSR + NB-SVT)"]
    end

    AgentLayer --> FrontierCore --> NativeShims --> Backends
```

---

## 3. Pure-Blood-First vs. Thin-Hardware-Shim Strategic Matrix

Per **Law #0** and the **Pure-Blood-First Performance Law (`AGENTS.md`)**, implement every engine algorithm in Pure Blood (`caps: []`, LLVM LTO + `@derive(std.SoA)` + `std.simd` + VM-fuzzable + compact WASM32), reserving thin C23/ObjC/JS shims strictly for OS/GPU/NVMe/thread APIs and audited heavyweight libraries:

| Subsystem | Implementation Strategy | Exact Technology / Package | License | Why |
| --- | --- | --- | --- | --- |
| **ECS, Scene IR, Spatial Solver, `LevelSpec v1`** | **100% Pure Blood (`caps: []`)** | `pora_ecs`, `pora_scene` (`@derive(std.SoA)`) | Own (MIT/Apache-2.0) | Zero-copy SoA + LTO, VM-fuzzable, hot-reloadable, tiny token API |
| **Nanite QEM Cluster Group DAG & Culler** | **100% Pure Blood (`caps: []`) + Single-Source Slang** | `pora_geometry/nanite_dag.blood` + `shaders/nanite_*.slang` | Own (MIT/Apache-2.0) | True boundary-locked QEM DAG (zero cracks, zero C++ build deps, runs on native & WASM) |
| **glTF 2.0 `.glb`, KTX2, `.ppak`, 8:1 Neural-Block SVT** | **100% Pure Blood (`caps: []`) + Single-Source Slang** | `pora_assets`, `pora_io` (`neural_block_svt.blood`, `ppak.blood`, `lz4.blood`) | Own (MIT/Apache-2.0) | Eliminates `cgltf`/uncompressed `RGBA8` bloat; 8× lower VRAM & DMA |
| **64-Bit Open-World Nanite Page Streaming & `<0.1ms` Respawn** | **Pure Blood (`pora_world`, `pora_io`) + Thin OS NVMe Shim (`pora_io_native`)** | `WorldPos64`, `NanitePagePool`, `MTLIO`/`io_uring`/Win32 Overlapped | Own (MIT/Apache-2.0) | Zero discrete HLOD rings; zero-seek 4096B NVMe streaming + `< 0.1 ms` respawn |
| **Multi-Threaded Parallel Core** | **Thin MIT C23 Chase-Lev Pool (`pora_jobs`) + Pure-Blood Range Kernels** | `pora_jobs` (POSIX `pthread` / Win32 `SRWLOCK`, `min(cores, 4)`) | Own (MIT/Apache-2.0) | Drives live `ArenaGame` IK/extraction & world streaming with bit-exact determinism |
| **CPU-GPU ABI & Shaders** | **Blood `@derive(abi.*)` + Khronos Slang (`2026.24.2`)** | `pora_rhi` + `shaders/*.slang` -> SPIR-V 1.6, MSL, WGSL, HLSL/DXIL SM 6.6 | Apache-2.0 | Single source of truth; strict `smoothstep` & `{1,50,4427}` SPIR-V cap guard |
| **GPU Backends (RHI)** | **Thin C23 / ObjC-ARC / JS Shims** | Direct Metal 4, Vulkan 1.4, DX12 / DXR 1.2, Core WebGPU | OS / MIT | Full hardware RT, Work Graphs, `MTLTensor`, VRR, and zero-overhead indirect dispatch |
| **GI, Neural Shading & Upscaling** | **Clean-Room Open Slang + Optional User IHV Layers** | Slang NB-SVT (Intel TSNC MIT class), Online NRC, ReSTIR DI/GI, SVGF, TSR + AMD FidelityFX / MetalFX 4 | MIT / Apache-2.0 / OS | Zero NVIDIA proprietary SDK lock-in; identical core across all 4 platforms |
| **Physics & Destruction** | **Pure Blood (`pora_physics` CCD/XPBD/Voronoi) + Static `joltc` (MIT)** | `pora_physics` + `pora_physics_jolt` (`joltc` v5.7.0) | MIT | Pure Blood VM-fuzzes & ships in `<= 256 KB` WASM; JoltC powers complex native rigid/ragdoll |
| **Animation & Acoustics** | **Pure Blood SIMD (`pora_anim`, `pora_audio`) + `miniaudio` + optional Steam Audio** | DualQuat IK -> Wave 9 Motion Matching; `miniaudio` (MIT-0) + Wave 10 Ray Acoustics / Steam Audio (Apache-2.0) | MIT-0 / Apache-2.0 | Zero-copy SoA animation & multi-bounce ray-traced 3D acoustics |
| **Multiplayer & Server Meshing** | **Pure Blood (`pora_net`) + Audited Native QUIC / Browser `WebTransport`** | GGPO Rollback + Wave 10 WebTransport HTTP/3 (`msquic` MIT / `quiche` BSD-2) | MIT / BSD-2 | Never uses Blood's unaudited `pkg/tls` or `pkg/quic`; scales to open-world Server Meshing |

---

## 4. Shipped Progress (Waves 0–7) & Zero-Legacy Frontier Roadmap (Waves 8–10)

- **Waves 0–6 (Shipped):** Hybrid SoA ECS, Semantic Scene IR & Linter, 17 multi-part `.glb` meshes, Dual-Quaternion GPU skinning + 2-bone IK, Apple Silicon Hardware Metal RT (`rt_mode=2`) + cross-backend SW SDF parity (`boxes=[]`), ReSTIR DI (1,024 lights), 2048² Cached VSM PCSS, Radiance Cascades GI + GTAO, Hi-Z SSR, Dual-Kawase Bloom + AgX + RCAS, JoltC (MIT) + XPBD Cloth, GGPO Rollback Cross-Play (`120ms RTT / 15% loss`), `<= 256 KB` WASM32 + Browser WebGPU.
- **Wave 7 (Shipping):** Spec-clean `smoothstep(edge0 < edge1)` guard, Isolated Vulkan `VK_KHR_ray_query` (`rt_mode=3`) + DX12 DXR 1.2 (`rt_mode=4`), **`CompetitiveEsports <= 2.0 ms` (`647 FPS` on M5 Pro)**, Cross-OS Interactive Windowing (macOS AppKit, Linux `dlopen` Wayland/X11, Windows Win32/DXGI `ALLOW_TEARING`), `LevelSpec v1` + `SunkenCrypt` second biome, 17-tool streaming MCP, Direct-Drive 4096B NVMe `.ppak` (`pora_io`/`pora_io_native`), `< 0.1 ms` `RespawnSnapshotRing`, `16 km × 16 km` `WorldPos64` (`pora_world`), and Chase-Lev `pora_jobs`.
- **Wave 8 (Immediate Next — Full Blueprint in [`BLEEDING_EDGE_2026_AUDIT.md`](BLEEDING_EDGE_2026_AUDIT.md)):**
  - **True Nanite QEM Cluster Group DAG + Hybrid SW/HW Visibility Buffer + Deferred Material Shade** (deleting stride-2 decimation, whole-mesh LOD0 fallbacks, CPU world-cluster expansion, and 4× MSAA bloat).
  - **Unified `.ppak` NVMe Nanite Cluster Page Streaming** (deleting all 4 discrete HLOD rings in `pora_world`).
  - **Per-Pixel Motion Vectors (`RG16F`) + Clean-Room MIT TSR** + **Open MIT 8:1 On-GPU Neural-Block SVT (`NB-SVT`, deleting raw `RGBA8` atlases)**.
  - **Live Wired `pora_jobs` Multi-Threaded Frame Loop** driving real `ArenaGame` IK/extraction & streaming.
  - **Exit Gates:** `<= 5.5 ms` UltraAAA HW RT, `<= 2.0 ms` CompetitiveEsports, `web/pora_web.wasm <= 256 KB` (macOS & Linux), 4-backend `boxes=[]`, `0` cracks / `0` pop-in on `1m -> 500m` `zoom-audit`, `uidiff motion` `stutter=0, teleports=0`.
- **Wave 9 (Frontier GI, Work Graphs, Motion Matching, Voronoi & Fluid):**
  - **Online GPU Neural Radiance Cache (NRC)** + **ReSTIR GI** + **Open SVGF** (accelerated on Metal 4 `MTLTensor` / Vulkan Cooperative Matrix & Vector / DX12 SM 6.9 Cooperative Vectors).
  - **DXR 1.2 OMM & SER**, **Async Compute overlap**, and native **Mesh Shaders / Work Graphs (`D3D12 Work Graphs 1.1` / `VK_AMDX_shader_enqueue`)**.
  - **Learned Motion Matching + Full-Body Foot-Locking IK** (deleting 5-clip animation FSM) + **3D Voronoi Structural Destruction** (deleting grid box fracture) + **GPU Volumetric Smoke/Fire/Fluid**.
- **Wave 10 (Ray-Traced Acoustics, WebTransport Server Meshing & 1,000× AI-Agent Sim):**
  - **Multi-Bounce Ray-Traced 3D Acoustics + Corner Diffraction** (deleting 1st-order LOS-only static reverb; optional Steam Audio Apache-2.0 SOFA HRTF).
  - **WebTransport (HTTP/3 QUIC) + Open-World Spatial Server Meshing** across `WorldPos64` cells.
  - **1,000× Headless Accelerated AI-Agent Simulation & RL Harness** powered by `pora_jobs` + Blood VM fuzzing + in-process `uidiff`.

---

## 5. Proactive Critical Risks, Compiler Traps & Mitigations

| Risk / Gap | Severity | Concrete Mitigation |
| --- | --- | --- |
| **1. Slipping Back Into Legacy Shortcuts** | **Critical** | Enforced by **Law #0 (`AGENTS.md`)** + mandatory pre-wave audit against `BLEEDING_EDGE_2026_AUDIT.md` + CI exit gates requiring live `sw_clusters_drawn > 0`, `nb_svt` compression ratio `>= 7.5×`, and `zoom-audit` monotonic cluster reduction. |
| **2. NVIDIA Proprietary RTX Kit / Inria 3DGS License Traps** | **Critical** | 100% MIT/Apache-2.0 clean-room core (`NB-SVT`/Intel TSNC MIT, Slang Online NRC, ReSTIR DI/GI, SVGF, TSR, `gsplat`-compatible 3DGS); proprietary vendor upscalers isolated to external user-supplied plugins only. |
| **3. Core WebGPU & Lavapipe Atomic / Buffer Limits** | **Critical** | Empirically verified in `slangc 2026.24.2`: zero `u64` atomics, zero `SV_PrimitiveID`, deterministic 2-pass `Atomic<uint>` SW micro-triangle rasterizer + vertex-pull HW `R32_UINT` VisBuffer, `<= 8` storage buffers/stage, core `.spv <= {1, 50, 4427}`. |
| **4. WASM32 `<= 256 KB` Hard Ceiling (macOS & Linux CI)** | **High** | Never import native-FFI (`pora_io_native`, `pora_jobs`) or JSON parsers into `pora_web`; actively delete legacy dead paths every wave (`target <= 246 KB` macOS / `<= 254 KB` Linux CI). |
| **5. Blood `0.0.25` Compiler Hygiene & Unaudited Crypto** | **High** | Pin `toolchain: "0.0.25"`, keep `sim_fuzz/` gated via `--skip-tag vm_fuzz`, zero symlinks, `@budget(max_heap_allocs: 0)` on frame-tick wrappers, wrap audited OS/C crypto/QUIC only. |
