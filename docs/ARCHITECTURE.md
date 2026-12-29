# Master Blueprint: Building the World's Best AI-Agent-First Next-Gen Game Engine in Blood

> **Vision:** Build a cross-platform (**Windows, Linux, macOS, Browser/WebGPU**) game engine written in **Blood (`v0.0.25+`)** where **Claude Code, Codex, and frontier coding agents** can autonomously build **better-working, better-looking, higher-performance games faster than on Unreal 5, Unity, Godot 4, Bevy, or Three.js**—powered by 2026 cutting-edge graphics (GPU-driven Visibility Buffer, Meshlets/Virtualized Geometry, Hardware Ray Tracing, RTX/Metal 4 Neural Rendering, 3DGS, and Slang) and closed-loop deterministic + visual verification.

---

## Companion Deep-Dive Specifications

1. **[modern_rendering_and_neural_graphics_bible.md](file:///Users/svecherenko/.gemini/antigravity-acp/brain/16dbbe16-a648-45fc-bb6f-c36e4ab5f1c4/modern_rendering_and_neural_graphics_bible.md)** — Complete 2026 technical reference on GPU-driven Visibility Buffers, Meshlets, Virtualized Geometry DAGs, DXR 1.2 (OMM+SER), RTX Mega Geometry (CLAS), Linear-Swept Spheres, Cooperative Vectors, Metal 4 `MTLTensor`, Slang + Autodiff, Neural Texture Compression (NTC), Neural Materials, Neural Radiance Cache (NRC), DLSS 4.5 / FSR Redstone / MetalFX 4, Relightable 3D/4DGS (3DGRUT/GHPT), Neural Animation/Cloth/Physics/Audio, and NVIDIA RTX Kit licensing boundaries.
2. **[ai_agent_first_engine_design.md](file:///Users/svecherenko/.gemini/antigravity-acp/brain/16dbbe16-a648-45fc-bb6f-c36e4ab5f1c4/ai_agent_first_engine_design.md)** — How to structurally eliminate all 5 AI-agent 3D game-dev failure modes via Semantic 3D Constraint Scene IR, "AAA by Default" look-dev, Shape-as-Code SDF/CSG + AI 3D Asset Cooking, Surgical Native MCP + **In-Process Blood `uidiff`** Visual/Motion QA, and Blood VM deterministic fuzzing + live hot-reload.
3. **[blood_engine_core_and_crossplatform_spec.md](file:///Users/svecherenko/.gemini/antigravity-acp/brain/16dbbe16-a648-45fc-bb6f-c36e4ab5f1c4/blood_engine_core_and_crossplatform_spec.md)** — Concrete Blood 0.0.25 implementation spec for Hybrid `@derive(std.SoA)` ECS, extended `pkg/gpu` Linear-Handle RHI & Render Graph, `pkg/abi` + Slang zero-drift shaders, Jolt `joltc` deterministic physics, SIMD/GPU animation + Learned Motion Matching, `miniaudio` + Steam Audio + `AudioWorklet`, WebTransport/QUIC rollback netcode, Browser WASM+WebGPU pipeline, and exact Blood 0.0.25 compiler trap mitigations.

---

## 1. Why a Blood Engine Can Beat Every Engine on the Market for AI Agents

| Dimension | Unreal Engine 5.7 | Unity 6 | Godot 4 | Bevy (Rust) | Three.js / Web | **Our Blood Engine** |
|---|---|---|---|---|---|---|
| **Opaque GUI / Binary State** | Severe (`.uasset`, Blueprints) | High (GUID YAML, Inspector refs) | Low (`.tscn` text, ID fragility) | Zero (code + BSN) | Zero (pure TS) | **Zero** (typed Blood + Semantic Scene IR) |
| **Incremental Check / Iteration Loop** | 30s–5m (C++ link) | 5–20s (domain reload) | ~1–2s (GDScript) | 140–240ms check / slow link | <1s (Vite HMR) | **~30ms `blood check`** + live `dylib` state hot-reload |
| **AI Coding Friction** | High (C++ macros + Blueprints) | Medium (API + Inspector drift) | Low-Med (3 vs 4 drift, dynamic) | High (lifetimes `'a`, churn) | Very Low (TS) | **Ultra-Low** (zero lifetimes, linear GPU safety, typed effects, ~30 LOC AAA game) |
| **Peak Graphics & Neural Tech** | **Tier 4 AAA** (Nanite, Lumen, MegaLights, RTX) | Tier 3 (HDRP, DLSS) | Tier 2 (Forward+, no native PT/NTC) | Tier 2 (growing meshlets, no RTX Neural) | Tier 1–2 (WebGPU only) | **Tier 4 Native (DX12/VK1.4 RTX + Metal 4 `MTLTensor`) -> Tier 1 Browser WebGPU** |
| **CPU Runtime Perf & Zero GC** | Native C++ (heavy overhead) | C# GC pauses (unless DOTS) | GDScript slow; C# GC | Native Rust (fast) | JS GC + single-thread | **Native LLVM (`0.035ms` frame CPU proven), zero GC, `@derive(std.SoA)`, `@budget(0 alloc)`** |
| **Deterministic Replay & Fuzzing** | Hard / custom | Hard / custom | Manual | Partial | Manual | **Built-in Blood VM `std.Tape` fuzz/shrink/replay + `pkg/verify` proofs** |
| **Automated Agent Visual QA** | External / slow | External / slow | External | External | Playwright (slow pixel diff) | **In-process Blood `uidiff` (~10ms OKLab + teleport/stutter + G-buffer diagnostics over MCP)** |
| **Browser Export** | Dropped / Cloud pixel stream | Heavy Unity WebGL/WebGPU | Web export friction (threads/C#) | Good WASM + WebGPU | Native | **First-class `wasm32` SIMD128 + WebGPU + `AudioWorklet` + `WebTransport`** |

---

## 2. Full Layered Engine Architecture & Blood Workspace Topology

```mermaid
flowchart TB
    subgraph AgentLayer["AI Agent Control Plane (Zero-Friction Claude / Codex Interface)"]
        MCP["engine.mcp (stdio JSON-RPC 2.0, ~11 Surgical Tools)"]
        QA["engine.qa (In-Process Blood uidiff + G-Buffer Diagnostics + Scripted Playtest)"]
        IR["engine.scene (Declarative Blood Scene IR + 3D Spatial Constraint Solver)"]
    end

    subgraph Authoring["AAA-by-Default Look-Dev & Dual Asset Pipeline"]
        LOOK["engine.lookdev (Nishita Sky, AgX/ACES 2.0, Auto-Exposure, OpenPBR pkg/materials)"]
        GEOM["engine.geom (Shape-as-Code SDF/CSG, Parametric Kitbash, WFC, Dual Contouring)"]
        COOK["engine.cook (glTF/USD/TRELLIS.2/Hunyuan3D -> meshoptimizer DAG + KTX2/NTC + Colliders)"]
    end

    subgraph Core["Pure-Blood Deterministic Simulation Core (caps: [], VM-Fuzzable, Zero-Alloc)"]
        ECS["engine.ecs (Hybrid @derive(std.SoA) + SparseSet + Generational EntityId)"]
        SIM["engine.sim (Fixed-Timestep Loop, Rollback Snapshots, Character Controller, Spring Camera)"]
        ANIM["engine.anim (SIMD Skeletal/IK + GPU Skinning + Learned Motion Matching)"]
        RG["engine.rg (Render Graph DAG, Barrier Inference, Transient VRAM Aliasing)"]
        UI["engine.ui (pkg/ui + BloodHeroUI POD Display-List HUD & Inspector)"]
    end

    subgraph Services["Capability-Gated Hardware & Neural Service Layers (provide { ... })"]
        RHI["engine.rhi (Extended pkg/gpu Linear Handles + Slang + pkg/abi)"]
        NEURAL["engine.neural (NTC, Neural Materials, NRC, 3DGS/3DGRUT, Upscaler Service)"]
        PHYS["engine.physics (Jolt joltc C ABI + Deterministic WASM / Pure Fixed Fallback)"]
        AUDIO["engine.audio (miniaudio + Steam Audio phonon.h + pkg/audio + AudioWorklet)"]
        NET["engine.net (WebTransport HTTP/3 QUIC + Native QUIC/UDP Rollback/Snapshot)"]
    end

    subgraph Backends["Tiered Platform Backends"]
        T4["Tier 4: Win DX12 SM6.9/DXR1.2/WorkGraphs & Linux/Win Vulkan 1.4 RTX + Streamline/FSR4"]
        T3["Tier 3: macOS / iOS Metal 4 (MTLTensor Shader ML + MetalFX 4 + Binary Archives)"]
        T1["Tier 1: Browser Blood WASM32 SIMD128 + WebGPU + AudioWorklet + WebNN"]
        T0["Tier 0: Headless Gpu.Sim + Blood VM Deterministic Tape Fuzzer"]
    end

    AgentLayer --> Authoring --> Core --> Services --> Backends
```

---

## 3. Build-vs-Wrap Strategic Matrix (Max Velocity, Zero Reinvention)

To ship a market-beating engine at AI velocity, **write every agent-facing abstraction, deterministic core, and orchestration layer natively in Blood**, and **wrap proven MIT/Apache/OS-native C libraries via thin C23/ObjC-ARC shims** (`pkg/ui` & `Poracode/blood-helpers` pattern):

| Subsystem | Build in Pure Blood vs. Wrap via FFI | Exact Technology / Package | License | Why |
|---|---|---|---|---|
| **ECS, World, Scene IR, Spatial Solver** | **Build in Blood** | `@derive(std.SoA)` + SparseSet + `pkg/math` | Own (MIT) | Core differentiator; 0-alloc, VM-fuzzable, hot-reloadable, tiny token API for agents |
| **Render Graph & GPU Resource Lifetime** | **Build in Blood** | Extend Blood's **`pkg/gpu`** (`LeaseTracker`, `FrameRing`, `Gpu.Sim`) | Own (MIT) | Linear handles make GPU leaks/pass errors compile errors; pure Blood DAG |
| **CPU-GPU ABI & Shader Pipeline** | **Blood `pkg/abi` + Wrap Slang** | **`pkg/abi`** + **Khronos Slang** (`libslang`) | Apache-2.0 | Single-source `.slang` -> SPIR-V 1.6, DXIL SM6.9, Metal 4 MSL, WGSL + CoopVec + Autodiff |
| **Graphics Backends (RHI)** | **Thin C23/ObjC/JS Shims** | Direct **Vulkan 1.4**, **DX12 SM6.9**, **Metal 4**, **Browser WebGPU** | OS / MIT | Full access to RTX Mega Geometry, Cooperative Vectors, DXR 1.2, `MTLTensor` (which `wgpu` lacks) |
| **Meshlets & Virtualized Geometry** | **Wrap `meshoptimizer` + Blood DAG** | **`meshoptimizer` / `clusterlod`** (C API) + Slang GPU DAG | MIT | Battle-tested meshlet clustering, vertex cache opt, quantization, CLOD |
| **Core Neural Rendering (NTC, NRC, ReSTIR, 3DGS)** | **Build Open Core in Slang + Optional IHV Layers** | Open Slang (Vaidyanathan NTC, Müller NRC, ReSTIR DI/GI/PT, 3DGRUT) + optional **Streamline / DLSS 4.5 / FSR 4 / MetalFX 4** | MIT Core + Optional IHV | **Zero NVIDIA license lock-in** in core while unlocking 100% RTX 50-series / M5 / RDNA4 speed |
| **Physics & Collision** | **Wrap Jolt (`joltc`) + Pure-Blood VM Fallback** | **Jolt Physics (`joltc`)** (native + deterministic Emscripten WASM) | MIT | AAA multi-threaded 3D rigid/soft/ragdoll/character + cross-platform WASM determinism |
| **Skeletal Animation & IK** | **Build in Blood (SIMD) + Slang GPU Skinning** | Blood SoA SIMD kernel (`ozz`-style) + `pkg/gguf` MLP Learned Motion Matching | Own (MIT) | Trivial to keep deterministic, zero-alloc, and VM-testable in Blood |
| **Audio & Ray-Traced Acoustics** | **Wrap `miniaudio` + Steam Audio + Blood `pkg/audio`** | **`miniaudio`** (C) + **Steam Audio (`phonon.h`)** + Blood `pkg/audio` | MIT-0 / Apache-2.0 | One C audio graph across Win/Mac/Linux/WASM `AudioWorklet` + HRTF & ray-traced acoustics |
| **UI / HUD / Dev Inspector** | **Reuse Blood `pkg/ui` + `BloodHeroUI`** | Blood **`pkg/ui`** + `ui.web.Surface` POD planes | Own (MIT) | Already proven `2.25 µs/frame` and 120 Hz across macOS/Linux/Win/Web |
| **Visual / Motion QA & MCP Server** | **Embed Blood `uidiff` + `pkg/mcp` / `src/mcp.blood`** | User's own **`uidiff`** (in-process Blood dep!) | Own (MIT) | Sub-10ms OKLab diff, teleport/stutter detection, reference-free lint, Set-of-Mark crops |
| **Multiplayer Transport** | **Wrap Audited Native QUIC + Browser WebTransport** | Native C QUIC/TLS shim (e.g., `msquic`/`quiche`) + Browser `WebTransport` | MIT/Apache | Unified HTTP/3 QUIC datagrams+streams; avoids Blood's unaudited `pkg/tls` |
| **Asset Formats** | **Wrap `cgltf` + `ktx`/`BasisU` + Blood `engine.cook`** | `cgltf` (MIT), `KTX-Software` (Apache-2.0), optional TRELLIS.2 (MIT) CLI bridge | MIT/Apache | Fast universal glTF 2.0 + KTX2/NTC cooking pipeline |

---

## 4. High-Velocity AI-Driven Execution Roadmap (Starting Immediately)

> Grounded in observed AI coding velocity on this machine (`BloodHeroUI` + `uidiff` + 16-member `Poracode/blood-helpers` shipped in weeks, not years). Every wave ends with a full cross-platform verification gate & independent deep review.

### Wave 0 (Days 1–4): Workspace Foundation, Extended RHI & Cross-Platform Triangle + Browser Boot
- Scaffold Blood multi-package workspace (`toolchain: "0.0.25"`, separate `sim_fuzz/` for VM tape tests, CI checks).
- Define `@derive(abi.C, abi.Metal, abi.Wgsl, abi.Hlsl)` core GPU PODs + Slang offline shader compiler driver targeting SPIR-V, DXIL, MSL, WGSL.
- Extend `pkg/gpu` into `engine.rhi` + `engine.rg` (Render Graph DAG + `Gpu.Sim`) with first working triangle & compute pass on **macOS Metal 4**, **Linux Vulkan 1.4**, **Windows DX12**, and **Browser WebGPU (Blood WASM32)**.
- **Exit gate:** Identical golden screenshot verified by in-process `uidiff` across all 4 targets + `0` allocs per frame (`@budget(max_heap_allocs: 0)`).

### Wave 1 (Week 1–2): Hybrid ECS, Declarative Scene IR, Spatial Solver & Live MCP + `uidiff` Loop
- Build `engine.ecs` (`@derive(std.SoA)` + SparseSet + `EntityId`), `engine.sim` (fixed-timestep loop + `blood build --emit dylib --state-type World` hot-reload), and `engine.scene` (Semantic Spatial Constraints: `OnTopOf`, `Beside`, `Facing`, `Clearance`, AABB overlap & reachability lint).
- Build `engine.geom` (Shape-as-Code SDF/CSG + Dual Contouring + `meshoptimizer` meshlets) and `engine.mcp` (`engine_reload`, `engine_scene_lint`, `engine_playtest`, `engine_capture` with G-buffer diagnostic passes, and **in-process `uidiff`** `engine_visual_audit`).
- **Exit gate:** Claude/Codex builds a playable 3D scene from a single prompt using ONLY MCP tools, auto-fixes planted clipping/lighting/teleport bugs in <5 turns, and exports native + browser builds.

### Wave 2 (Week 2–4): "AAA by Default" GPU-Driven Visibility Buffer, Physics, Audio & UI HUD
- Visibility Buffer + `meshoptimizer`/`clusterlod` Virtualized Geometry DAG + Hi-Z GPU culling + Bindless Heaps + PSO precaching (`VK_EXT_graphics_pipeline_library`, `MTLBinaryArchive`, DX12 PSO cache).
- OpenPBR Look-Dev (`pkg/materials` + Nishita sky + AgX/ACES 2.0 + auto-exposure) + ReSTIR DI (MegaLights many-light stochastic direct lighting) + Tier 1–2 SDFGI/SSGI fallback.
- Integrate **Jolt Physics (`joltc`)** + Battle-tested Character Controller & Collision-Aware Spring Camera + **`miniaudio` + Steam Audio** (+ Browser `AudioWorklet`) + **`BloodHeroUI` HUD pass**.
- **Exit gate:** 120 FPS (p95 < 8.33 ms, 0 frame drops) on macOS M5 Pro & RTX 5080, 60 FPS in Chrome/Safari WebGPU on a 100-light, 10M-triangle courtyard showcase.

### Wave 3 (Week 4–6): Hardware Ray Tracing, Path Tracing, ReSTIR GI & Neural Rendering Core
- Hardware RT (`DXR 1.2` OMM+SER, Vulkan `VK_KHR_ray_tracing_pipeline` + `VK_EXT_opacity_micromap` + `VK_EXT_ray_tracing_invocation_reorder` + `VK_NV_cluster_acceleration_structure` Mega Geometry, Metal 4 RT) + WebGPU Software CWBVH8 compute path-tracing mode.
- **Open Slang Neural Rendering Core:**
  - **NTC** (Inference-on-Sample via Cooperative Vectors / Metal 4 `MTLTensor`; Inference-on-Load transcode -> BC7/ASTC/WebGPU).
  - **Neural Radiance Cache (NRC)** online self-training MLP in Slang + ReSTIR GI/PT.
  - **Pluggable Upscaler/Denoiser `service` layers:** NVIDIA Streamline (DLSS 4.5 SR/RR/MFG), AMD FSR 4, Apple MetalFX 4 (`MTLFXTemporalDenoisedScaler` + Frame Interpolation), and open Slang TAAU + SVGF/ReBLUR.
- **Exit gate:** Verified 80%+ texture VRAM reduction via NTC, clean 1-spp path-traced GI at 60–120+ FPS on RTX 5080 (Windows/Linux) & Metal 4 (macOS), seamless automatic tier downgrade in Browser WebGPU.

### Wave 4 (Week 6–8): 3D/4D Gaussian Splatting, Neural Animation/Cloth, AI Asset Cooker & Netcode
- Hybrid Relightable **3DGS / 3DGRUT** renderable + proxy collision mesh (native + WebGPU radix-sort compute splatting).
- Blood SIMD skeletal/IK animation + GPU compute skinning + **Learned Motion Matching** (`pkg/gguf` weights) + lightweight Neural Cloth deformer.
- `engine cook` automated glTF / OpenUSD / **TRELLIS.2 / Hunyuan3D** ingestion -> meshlet DAG + NTC/KTX2 + convex colliders + automated QA gate.
- **WebTransport (HTTP/3 QUIC) + Native QUIC** multiplayer layer + fixed-timestep incremental-snapshot rollback verified by Blood VM fuzzing (`pkg/verify`).
- **Exit gate:** Complete end-to-end benchmark suite: task Claude & Codex to build 3 complete multi-genre games (3D Action RPG slice, Stylized Physics Puzzle, Multiplayer Arena) on our Blood engine vs Godot 4, Unity, Bevy, and Three.js—measuring wall-clock time, defect rate, visual quality, FPS, and cross-platform + browser export parity!

---

## 5. Proactive Critical Risks, Compiler Traps & Architectural Gaps Audit

> [!CAUTION]
> Surfacing every major technical risk, Blood 0.0.25 limitation, and architectural trap up front so none derail execution mid-build.

| Risk / Gap | Severity | Root Cause | Concrete Mitigation |
|---|---|---|---|
| **1. NVIDIA RTX Kit Proprietary License Trap** | **Critical** | `NVIDIA-RTX/RTXNTC`, `RTXNRC`, `RTXMG`, `RTXDI`, `NRD` are source-available under proprietary NVIDIA clauses (non-compete, redistribution limits, no competing ML training)—NOT MIT. | Keep the engine core 100% MIT-clean (open Slang implementations of published ReSTIR, NTC, NRC, SVGF/ReBLUR algorithms); isolate Streamline/DLSS/RTX Kit/FSR/MetalFX into optional runtime-loaded IHV `layer` plugins. |
| **2. Blood `wasm32` Single-Threading & 32-bit Memory Cap** | **Critical** | Blood 0.0.25 `wasm32` runs `PoolTasks` inline (`width() == 1`) and is limited to 32-bit linear memory (`<4 GB`, practical browser cap ~1–2 GB). | Offload culling, skinning, particles, 3DGS sort, NTC load-decode, and SW-BVH RT to **WebGPU compute shaders**; stream assets straight into GPU buffers outside WASM heap (`<256 MB` WASM ceiling); run audio on `AudioWorklet`. |
| **3. Blood Pre-Alpha (`0.0.25`) Compiler Instability & Known Bugs `001–008`** | **High** | No back-compat before 1.0; `view_escapes` regression on indexed store (`001`); `std.Tape` VM tests incompatible with `--guard` (`002`); no Windows MSVC `staticlib`; C env scrubbing (`003/004`); symlink refusal (`005`); `str.clear()` taints pure test cache. | Pin `toolchain: "0.0.25"` in `workspace.blood`; keep `sim_fuzz/` in separate batch; vendor C deps physically (no symlinks); use `cdylib`/exe on Windows; wrap Clang with `-fuse-ld=lld`; track upstream compiler upgrades via `blood rewrite`. |
| **4. Blood Unaudited Crypto / TLS (`std.crypto`, `pkg/tls`, `pkg/quic`)** | **High** | Blood officially marks all its crypto/TLS packages pre-alpha and unaudited—unsafe for multiplayer auth, TLS, or QUIC servers. | Wrap audited native C/OS crypto & QUIC libs (`msquic`/`quiche`/OpenSSL/Apple Security/BCrypt) via thin C23 shims (exact `Poracode/blood-helpers` architecture). |
| **5. Cross-Vendor Neural Hardware Fragmentation** | **High** | RTX 5080 has Cooperative Vectors + DXR 1.2 + DLSS 4.5; Apple M5 has Metal 4 `MTLTensor` + MetalFX 4; Linux Intel/AMD varies; Browser WebGPU lacks native RT, Mesh Shaders, and Cooperative Vectors today. | Strict 5-tier capability-driven renderer (`Tier 0..4`) behind Blood `service Gpu` + `service Neural` + `service Upscaler`, single-source **Slang** shaders with compile-time capability specialization, and **NTC Inference-on-Load** fallback for low-tier & browser! |
| **6. No `dyn` Traits / No Capturing Stored Closures / No Operator Overloads** | **Medium-High** | Attempting to port a Bevy/Rust or Unity OOP design directly to Blood 0.0.25 will collide with compiler refusals (`second_class_closure`, missing `dyn`). | Design strictly Blood-idiomatic from Line 1: `service`/`layer` dispatch, flat tagged enums, `@derive(std.SoA)` columnar tables, plain `fn` systems, and ergonomic method-chained math (`a.add(b)`). |
| **7. Slang -> WGSL & Metal 4 `MTLTensor` Edge Cases** | **Medium-High** | Slang's SPIR-V and DXIL targets are battle-hardened, while bleeding-edge WGSL compute + Metal 4 `MTLTensor` intrinsics evolve rapidly and can emit driver bugs. | Gate every shader commit in CI with `engine_shader_check` compiling `.slang` across all 4 targets + headless pixel validation (`uidiff`) on real Apple Silicon Metal 4, RTX 5080 DX12/Vulkan, Linux Vulkan, and Chrome/Safari WebGPU. |
| **8. AI Agent "Over-Complication" of Engine API Surface** | **Medium** | Even the fastest engine fails AI agents if its API requires 400 lines of boilerplate to spawn a lit character or exposes 100 ambiguous MCP tools. | Enforce a strict **Token-Budget Benchmark** on the engine API itself: common game tasks (spawn lit world, character, enemy AI, HUD, sound, verify visually) must stay under ~30–50 LOC of idiomatic Blood, documented in a single machine-generated `SKILL.md` + `blood map --json` signature index! |
