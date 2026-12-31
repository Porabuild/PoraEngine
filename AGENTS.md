# Pora Engine — Agent & Researcher Engineering Rules

This repository is built in **Blood (`v0.0.28`)** as an **AI-agent-first, cross-platform (macOS Metal 4, Linux Vulkan 1.4, Windows DirectX 12 / DXR 1.2, Browser WebGPU + WASM32 SIMD128) bleeding-edge game engine**.

---

## Law #0 — Zero-Legacy, Zero-Backwards-Compatibility, Pure Bleeding-Edge Frontier Law (NON-NEGOTIABLE)

> **"We have ZERO legacy and DO NOT keep backwards compatibility. Be open-minded and on the absolute bleeding edge of tech — what other engines only think or write SIGGRAPH papers about, Pora Engine ships."**

1. **ZERO Backwards Compatibility & ZERO Dead-Weight Shims:**
   - Never preserve legacy code paths, compatibility adapters, deprecated GPU struct fields, fallback 6-primitive static meshes, single-pass non-VisBuffer shortcuts, discrete mesh LOD switches, discrete open-world HLOD distance rings, raw uncompressed `RGBA8` final textures, or standalone un-wired benchmark-only packages.
   - Cleanly break, simplify, and modernize any Blood or GPU ABI (`FrameUniforms`, `VertexGpu`, `DrawInstance`, `GpuMeshPool`, `RenderStats`, `.ppak`, MCP schemas) whenever a bleeding-edge algorithm benefits. **Zero backwards-compatibility tax.**
2. **Fix the Root Cause, and Scale by Designed Tiers:**
   - When a technique hits a bug (Z-fighting on cluster cuts, LOD seams, atomic races, cross-backend divergence), fix the root cause. Never hide it behind a silent shortcut to make a test green.
   - Hardware that cannot run a technique gets a **quality tier** (`T0` portable, `T1` GPU-driven, `T2` ray traced, `T3` frontier; see [`docs/TRAJECTORY.md`](docs/TRAJECTORY.md) section 5.3). Each tier is designed, tested and named in tool output. A tier is a choice the engine reports, never a hidden fallback.
3. **Every Subsystem Ships Live-Wired — ZERO Orphan/Probe-Only Packages:**
   - A subsystem (`pora_jobs`, `pora_world`, `pora_io`, `pora_geometry/nanite_dag`, neural texture decoding, TSR) is **NOT DONE** until it drives the real live simulation/render frame path (`ArenaGame`, `pora play`, `pora render`, `pora perf`, `web/pora_webgpu.js`) — NEVER merely a unit test or throwaway CLI probe.
4. **Plan Before Every Phase:**
   - [`docs/TRAJECTORY.md`](docs/TRAJECTORY.md) is the current plan and [`docs/audit-2026-12-30/`](docs/audit-2026-12-30/) is the evidence behind it. `docs/BLEEDING_EDGE_2026_AUDIT.md` is kept as research history only.
   - A feature may use an industry name (Nanite, neural, ReSTIR, virtual shadow maps, super resolution) only if it does what that name means.

---

## Core Architectural Invariants

1. **Agent-First, Zero-Human-Editor Compromise:** Optimize aggressively for AI coding agents (Claude Code, Codex, Cursor, Antigravity), not human GUI workflows. Keep every scene, constraint, render graph, material recipe, and GPU POD statically typed in Blood with compact machine-readable JSON diagnostics and zero opaque binary/GUI state.
2. **Blood First, Proven Libraries Where They Win:** Blood is the only language for engine, gameplay and tools (no TypeScript or other scripting layer). Write in Blood what makes Pora different. For solved problems, adopt a proven **MIT / Apache-2.0 / BSD / zlib / CC0** library behind a thin wrapper when it is better than ours on the same measured input (for example meshoptimizer, KTX2/Basis, ACL, ozz-animation, Box2D, Jolt, Recast/Detour). Record its licence in [`docs/LICENSING_AND_STACK.md`](docs/LICENSING_AND_STACK.md) before use. C/ObjC/JS stays limited to those wrappers and OS/GPU APIs.
3. **Zero-Stutter & Ultra-Low Latency VRR Law:** Never allow runtime shader/PSO compilation on the frame thread (`runtime_pso_compiles == 0`), blocking asset I/O on sim/render threads, unbounded per-frame GPU uploads, or per-tick heap allocations (`@budget(max_heap_allocs: 0)` enforced in CI). Pace frames via `LowLatencyVrrPacer` (pre-input sleep + VRR ceiling headroom + AMD Anti-Lag 2 MIT / `CAMetalDisplayLink` / `VK_EXT_present_timing` / DXGI `ALLOW_TEARING`).
4. **High-Res / Low-VRAM / Zero-Pop Neural & Procedural Texture Law:** Ban uncompressed `RGBA8` final texture atlases. Combine zero-VRAM procedural OpenPBR/detail shaders + Khronos KTX2/BasisU (Apache-2.0) + **Open MIT On-GPU Neural Block Texture Compression (8:1–18:1 jointly encoded Albedo+Roughness+Normal+Cavity+Wear)** + GPU sampler-feedback Sparse Virtual Texturing with predictive lookahead, bounded DMA upload caps, and smooth `mip_blend` cross-fades.
5. **100% Permissive Open-License Core (`MIT OR Apache-2.0`):**
   - **Never vendor or bundle** proprietary NVIDIA RTX SDKs (`RTXNTC`, `RTXNRC`, `RTXMG`, `RTXDI`, `NRD`), Inria non-commercial 3DGS code, or GPL/AGPL dependencies into core packages.
   - Use **AMD GPUOpen FidelityFX** (FSR 3.1 and older are MIT; FSR 4 comes only as AMD's signed libraries under AMD's own terms), **Intel TSNC (MIT)** / **Intel OIDN (Apache-2.0)**, **Microsoft DirectX 12 / DXR 1.2 / Work Graphs**, **Khronos Vulkan 1.4 & Slang (Apache-2.0)**, **Apple Metal 4 / MetalFX 4 / `MTLTensor` (OS framework)**, **KTX2 + Basis Universal (Apache-2.0)**, **Jolt Physics (MIT)**, **`miniaudio` (MIT-0)**, **Steam Audio (Apache-2.0)**, and clean-room MIT/Apache-2.0 Blood/Slang algorithms (Nanite QEM DAG + Hybrid SW/HW VisBuffer, Neural Block SVT, Online NRC, Radiance Cascades, ReSTIR DI/GI/PT, SVGF, TSR, `gsplat`-compatible 3DGS, WebTransport).
   - Proprietary vendor upscalers/accelerators (e.g., NVIDIA Streamline/DLSS) may ONLY integrate through optional external runtime plugin traits supplied by end users.
6. **Blood `0.0.28` Hygiene:**
   - Pin `toolchain: "0.0.28"` in `workspace.blood`.
   - Keep `sim_fuzz/` (`@tag("vm_fuzz")` VM `std.Tape` fuzz/property tests) gated cleanly via `blood test --guard --skip-tag vm_fuzz` and `blood test --tag vm_fuzz --engine vm --fuzz 40`.
   - Never commit symlinks or parent-relative `../` C include paths inside any Blood package (`blood load` refuses them).
   - Never use Blood's unaudited `std.crypto` / `pkg/tls` / `pkg/quic` for production networking or auth.
   - Enforce `@budget(max_heap_allocs: 0)` on frame-tick test wrappers (never on tiny hot leaves, as `@budget` suppresses inlining).
   - Use `@derive(abi.C, abi.Metal, abi.Wgsl, abi.Hlsl)` as the single source of truth for every CPU-GPU struct, and enforce strict `smoothstep(edge0 < edge1)` + core SPIR-V capability isolation `{1, 50, 4427}` across all non-RT Slang modules.
   - Keep `web/pora_web.wasm <= 256 KB` (`<= 262,144 B`) on BOTH macOS and Linux CI by actively deleting legacy dead code whenever frontier replacements land.
7. **Coordinate & Lighting Convention (Global Invariant):**
   - Right-handed, **Y-up**, **-Z forward**, **1 unit = 1 meter**, 64-bit Large World Coordinates (`WorldPos64`) rebased to camera-relative `f32`, linear-light OpenPBR with Troy Sobotka AgX filmic tonemapping.
8. **Verification Gate Before Reporting Done:**
   - Iterate with targeted tests, then run `bash scripts/verify_all.sh` once.
   - **Backends must match perceptually within a tier**, plus per-backend feature tests. Pixel-identical output is not required.
   - **A gate counts only if it has been seen to fail.** Every gate needs a deliberately broken build in `scripts/prove_gates.mjs` that it catches. Never gate on a constant the engine reports about itself.
   - Every bug fix starts with a test that fails on the unfixed code.
   - Look at the rendered result yourself. A passing number is not evidence that a game looks or plays right.
9. **Skills:** Read [`.agents/skills/blood-language/SKILL.md`](.agents/skills/blood-language/SKILL.md) before writing Blood and [`.agents/skills/pora-engine/SKILL.md`](.agents/skills/pora-engine/SKILL.md) before using the engine or its tools. When you hit a trap they don't mention, add it with a checked example.
10. **Characters and art are built in the engine:** no purchased models. Free licensed motion clips (CC0, CC BY with credit) are allowed. Agents generate characters, creatures, armour, props and materials with code (`docs/TRAJECTORY.md` section 7).
11. **Choose systems agents can drive:** when two approaches reach similar quality, take the one an AI agent can build, change and check without hand-tuning. Prefer data plus goals over hand-authored graphs, parameters over manual sculpting, text over binary, and results a test can measure. Example: motion matching over clips, not hand-keyed animation and transition graphs.
