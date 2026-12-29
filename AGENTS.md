# Pora Engine — Agent & Researcher Engineering Rules

This repository is built in **Blood (`v0.0.25`)** as an **AI-agent-first, cross-platform (macOS Metal 4, Linux Vulkan 1.4, Windows DirectX 12 / DXR 1.2, Browser WebGPU + WASM32 SIMD128) bleeding-edge game engine**.

---

## Law #0 — Zero-Legacy, Zero-Backwards-Compatibility, Pure Bleeding-Edge Frontier Law (NON-NEGOTIABLE)

> **"We have ZERO legacy and DO NOT keep backwards compatibility. Be open-minded and on the absolute bleeding edge of tech — what other engines only think or write SIGGRAPH papers about, Pora Engine ships."**

1. **ZERO Backwards Compatibility & ZERO Dead-Weight Shims:**
   - Never preserve legacy code paths, compatibility adapters, deprecated GPU struct fields, fallback 6-primitive static meshes, single-pass non-VisBuffer shortcuts, discrete mesh LOD switches, discrete open-world HLOD distance rings, raw uncompressed `RGBA8` final textures, or standalone un-wired benchmark-only packages.
   - Cleanly break, simplify, and modernize any Blood or GPU ABI (`FrameUniforms`, `VertexGpu`, `DrawInstance`, `GpuMeshPool`, `RenderStats`, `.ppak`, MCP schemas) whenever a bleeding-edge algorithm benefits. **Zero backwards-compatibility tax.**
2. **Fix the Mathematical Root Cause — NEVER Downgrade to Legacy:**
   - When a frontier algorithm hits a bug (e.g., coplanar Z-fighting on cluster cuts, seam cracks on LOD transitions, atomic race conditions on SW micro-triangles, shader divergence across backends), **solve the mathematical/algorithmic root cause**.
   - **FORBIDDEN:** Silently reverting to `lod == 0`, capping a subsystem behind a synthetic probe, or substituting a 2012-era shortcut (stride-2 triangle drops, discrete HLOD rings, uniform-grid box fracture, 5-clip crossfade FSMs, 1st-order LOS-only audio, raw `RGBA8` atlases) to make a test green.
3. **Every Subsystem Ships Live-Wired — ZERO Orphan/Probe-Only Packages:**
   - A subsystem (`pora_jobs`, `pora_world`, `pora_io`, `pora_geometry/nanite_dag`, neural texture decoding, TSR) is **NOT DONE** until it drives the real live simulation/render frame path (`ArenaGame`, `pora play`, `pora render`, `pora perf`, `web/pora_webgpu.js`) — NEVER merely a unit test or throwaway CLI probe.
4. **Mandatory Frontier Audit Before Every Wave Freeze (`Phase X.0`):**
   - Every architect, planner, researcher, and implementer MUST audit their plan against [`docs/BLEEDING_EDGE_2026_AUDIT.md`](docs/BLEEDING_EDGE_2026_AUDIT.md) before freezing `docs/WAVEX_ABI_CONTRACT.md`.
   - Default to **2026–2030 frontier techniques** (100% open MIT/Apache-2.0): continuous crack-free QEM Cluster Group DAGs + hybrid SW/HW Visibility Buffer, On-GPU Neural Block Texture Compression (NTC/TSNC-class), Online GPU Neural Radiance Caching (NRC) + ReSTIR GI + SVGF, Motion Vectors + Clean-Room TSR/FSR, GPU Work Graphs / Mesh Shaders / Async Compute, Direct-Drive NVMe-to-GPU `.ppak` streaming + `< 0.1 ms` instant respawn, live multi-threaded `pora_jobs` fiber core, Learned Motion Matching + full-body IK, Voronoi structural destruction + GPU volumetric fluid/smoke, multi-bounce ray-traced 3D acoustics + diffraction, WebTransport HTTP/3 + Server Meshing, and 1,000× headless AI-agent accelerated simulation.

---

## Core Architectural Invariants

1. **Agent-First, Zero-Human-Editor Compromise:** Optimize aggressively for AI coding agents (Claude Code, Codex, Cursor, Antigravity), not human GUI workflows. Keep every scene, constraint, render graph, material recipe, and GPU POD statically typed in Blood with compact machine-readable JSON diagnostics and zero opaque binary/GUI state.
2. **Pure-Blood-First Performance Law:** Implement engine algorithms (ECS, BVH, QEM Nanite cluster DAGs, skeletal/IK & Motion Matching animation, Voronoi destruction, glTF/KTX2/NB-SVT/PPAK codecs, audio DSP & ray acoustics, low-latency VRR pacing, SVT/cluster paging, core CCD/XPBD physics) in **Pure Blood** (`@derive(std.SoA)` + `std.simd` + LTO + VM-fuzzable + compact `<= 256 KB` WASM32) rather than wrapping external C/C++ libraries—reserving thin C23/ObjC/JS shims strictly for OS/GPU hardware APIs, NVMe/thread primitives, audited OS crypto/QUIC, and optional heavyweight plugins (`joltc`, AMD FidelityFX/Anti-Lag 2).
3. **Zero-Stutter & Ultra-Low Latency VRR Law:** Never allow runtime shader/PSO compilation on the frame thread (`runtime_pso_compiles == 0`), blocking asset I/O on sim/render threads, unbounded per-frame GPU uploads, or per-tick heap allocations (`@budget(max_heap_allocs: 0)` enforced in CI). Pace frames via `LowLatencyVrrPacer` (pre-input sleep + VRR ceiling headroom + AMD Anti-Lag 2 MIT / `CAMetalDisplayLink` / `VK_EXT_present_timing` / DXGI `ALLOW_TEARING`).
4. **High-Res / Low-VRAM / Zero-Pop Neural & Procedural Texture Law:** Ban uncompressed `RGBA8` final texture atlases. Combine zero-VRAM procedural OpenPBR/detail shaders + Khronos KTX2/BasisU (Apache-2.0) + **Open MIT On-GPU Neural Block Texture Compression (8:1–18:1 jointly encoded Albedo+Roughness+Normal+Cavity+Wear)** + GPU sampler-feedback Sparse Virtual Texturing with predictive lookahead, bounded DMA upload caps, and smooth `mip_blend` cross-fades.
5. **100% Permissive Open-License Core (`MIT OR Apache-2.0`):**
   - **Never vendor or bundle** proprietary NVIDIA RTX SDKs (`RTXNTC`, `RTXNRC`, `RTXMG`, `RTXDI`, `NRD`), Inria non-commercial 3DGS code, or GPL/AGPL dependencies into core packages.
   - Use **AMD GPUOpen FidelityFX (MIT)**, **Intel TSNC (MIT)** / **Intel OIDN (Apache-2.0)**, **Microsoft DirectX 12 / DXR 1.2 / Work Graphs**, **Khronos Vulkan 1.4 & Slang (Apache-2.0)**, **Apple Metal 4 / MetalFX 4 / `MTLTensor` (OS framework)**, **KTX2 + Basis Universal (Apache-2.0)**, **Jolt Physics (MIT)**, **`miniaudio` (MIT-0)**, **Steam Audio (Apache-2.0)**, and clean-room MIT/Apache-2.0 Blood/Slang algorithms (Nanite QEM DAG + Hybrid SW/HW VisBuffer, Neural Block SVT, Online NRC, Radiance Cascades, ReSTIR DI/GI/PT, SVGF, TSR, `gsplat`-compatible 3DGS, WebTransport).
   - Proprietary vendor upscalers/accelerators (e.g., NVIDIA Streamline/DLSS) may ONLY integrate through optional external runtime plugin traits supplied by end users.
6. **Blood `0.0.25` Hygiene:**
   - Pin `toolchain: "0.0.25"` in `workspace.blood`.
   - Keep `sim_fuzz/` (`@tag("vm_fuzz")` VM `std.Tape` fuzz/property tests) gated cleanly via `blood test --guard --skip-tag vm_fuzz` and `blood test --tag vm_fuzz --engine vm --fuzz 40`.
   - Never commit symlinks or parent-relative `../` C include paths inside any Blood package (`blood load` refuses them).
   - Never use Blood's unaudited `std.crypto` / `pkg/tls` / `pkg/quic` for production networking or auth.
   - Enforce `@budget(max_heap_allocs: 0)` on frame-tick test wrappers (never on tiny hot leaves, as `@budget` suppresses inlining).
   - Use `@derive(abi.C, abi.Metal, abi.Wgsl, abi.Hlsl)` as the single source of truth for every CPU-GPU struct, and enforce strict `smoothstep(edge0 < edge1)` + core SPIR-V capability isolation `{1, 50, 4427}` across all non-RT Slang modules.
   - Keep `web/pora_web.wasm <= 256 KB` (`<= 262,144 B`) on BOTH macOS and Linux CI by actively deleting legacy dead code whenever frontier replacements land.
7. **Coordinate & Lighting Convention (Global Invariant):**
   - Right-handed, **Y-up**, **-Z forward**, **1 unit = 1 meter**, 64-bit Large World Coordinates (`WorldPos64`) rebased to camera-relative `f32`, linear-light OpenPBR with Troy Sobotka AgX filmic tonemapping.
8. **Verification Gate Before Reporting Done:**
   - Run `bash scripts/verify_all.sh` (`build_joltc.sh`, `blood check --all-errors`, `blood lint`, `blood test --guard --skip-tag vm_fuzz`, `sim_fuzz` VM fuzzing, Khronos Slang 4-target compile + `smoothstep` & SPIR-V capability guards, `--export-rt` build + ABI header byte-parity, live state-preserving `pora reload`, macOS Metal 1080p renders + live window `pora play` + `uidiff` motion QA, MCP JSON-RPC smoke test, `wasm32 <= 256 KB` benchmark, and 4-backend Metal/Vulkan/DX12/WebGPU `uidiff` `boxes=[]` parity gate).
