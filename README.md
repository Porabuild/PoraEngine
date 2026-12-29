# Pora Engine

**The AI-agent-first, cross-platform next-generation game engine built in [Blood](https://github.com/anomalyco/blood).**

Dual-licensed under **MIT OR Apache-2.0** · Targets **macOS (Metal 4)**, **Linux (Vulkan 1.4)**, **Windows (DirectX 12 / DXR 1.2)**, and **Browser (WebAssembly SIMD128 + WebGPU)**.

---

## Why Pora Engine Exists

Existing engines were built for humans clicking visual editors (Unreal, Unity, Godot) or fighting borrow-checker lifetimes (Bevy) or compromising native GPU fidelity (Three.js). When **Claude Code**, **Codex**, or **Cursor** writes a game on them, it hits opaque binary scene state, slow compiles, coordinate blindness, broken lighting, and no automated way to *see* or *playtest* the result.

**Pora Engine** is designed from line 1 so AI coding agents produce **better-working, better-looking, faster-running games in less time than any engine on the market**:

- **Built Exclusively for AI Agents (Zero Human-Editor Bloat):** Zero visual node editors, zero dynamic scripting VMs, zero opaque binary state — 100% statically typed Blood + compact JSON diagnostics.
- **Modern AAA "Mega Geometry" & Rendering Core (`packages/pora_geometry`):** Pure-Blood 100% open-license virtualized meshlet partitioner (`<=64` verts / `<=124` tris), continuous crack-free Hierarchical Cluster LOD DAG (Nanite open analog), zero-alloc Frustum + Normal-Cone + Hi-Z occlusion cluster culler, Cluster-BLAS RT residence pool, **MegaLights ReSTIR DI** (512–10,000+ dynamic lights at constant O(M) cost), and cached **Virtual Shadow Maps (VSM)** with strict per-frame render caps.
- **Zero-Stutter Architecture by Law (`docs/ZERO_STUTTER_AND_TEXTURE_ARCHITECTURE.md`):** Fixed pre-compiled uber-PSO sets (0 runtime shader compiles), hard per-frame DMA streaming caps (`FrameBudgetGuard`), predictive lookahead paging, `LowLatencyVrrPacer` (Anti-Lag 2 / ProMotion VRR), zero GC, and `@budget(max_heap_allocs: 0)` per simulation tick.
- **High-Res / Low-VRAM / Zero-Pop Assets (`packages/pora_assets`):** Pure-Blood glTF 2.0 binary (`.glb`) loader + Khronos KTX2 / Basis Universal (ETC1S / UASTC) texture loader wired directly into `VirtualTexturePager` (bounded DMA uploads + tail-mip-first priority + smooth `fade_alpha` cross-fade).
- **Modern Open PhysX Analog & Spatial Audio:** Static cross-platform deterministic **Jolt Physics (`joltc` v5.7.0, MIT)** (`packages/pora_physics_jolt`) + pure-Blood zero-alloc CCD solver (`packages/pora_physics`) for Blood VM fuzzing & WASM32, plus lock-free **`miniaudio` (MIT-0)** (`packages/pora_audio`) native + WebAudio 3D spatial combat synth.
- **~30 ms incremental `blood check`** (4–6× faster than Rust/Cargo), zero GC pauses, zero lifetime syntax, and native LLVM performance.
- **Zero Opaque State:** Scenes, spatial constraints, render graphs, and GPU PODs live in strongly typed Blood code.
- **Semantic 3D Spatial Constraint Solver & Linter:** Agents write `.OnTopOf`, `.Beside`, `.OnRing`, `.Facing` instead of guessing world coordinates; the linter flags overlaps, floating geometry, and unreachable areas with exact numeric `fix_hint`s.
- **Zero-Drift Cross-Platform GPU ABI:** Every CPU-GPU struct uses Blood's `@derive(abi.C, abi.Metal, abi.Wgsl, abi.Hlsl)` to emit byte-verified C11, Metal, WGSL, and HLSL headers automatically.
- **"AAA by Default" Look-Dev:** Cook-Torrance GGX PBR, physical sky, dynamic point lights, AgX filmic tonemapping, and diagnostic render modes (`Beauty`, `Albedo`, `WorldNormals`, `Depth`, `LightHeatmap`) out of the box.
- **Closed-Loop Multimodal QA (`pora mcp` + `uidiff`):** Native stdio JSON-RPC 2.0 MCP server paired with [`uidiff`](https://github.com/Porabuild/uidiff) gives agents deterministic headless playtesting, 1080p renders, OKLab visual checks, and animation teleport/stutter detection.
- **100% Permissive Open-License Core:** Zero NVIDIA RTX proprietary SDK lock-in and zero Inria non-commercial 3DGS encumbrance — built on **AMD GPUOpen FidelityFX (MIT)**, **Khronos Vulkan 1.4 & Slang (Apache-2.0)**, **Microsoft DirectX 12 / DXR 1.2**, **Apple Metal 4**, **KTX2/Basis Universal (Apache-2.0)**, **Intel OIDN (Apache-2.0)**, **Jolt Physics (MIT)**, **`meshoptimizer` (MIT)**, **`miniaudio` (MIT-0)**, and **Steam Audio (Apache-2.0)**.

---

## Wave 0 Vertical Slice: **Pora Arena** (3D Survivors-Like Showcase)

Market research across 2025–2026 vibe-coded games (`docs/VIBE_CODER_MARKET_RESEARCH.md`) shows **Survivors-likes / 3D arena horde shooters**, **incremental/tycoon HUD games**, and **instant-share 3D browser sandboxes** are the #1 genres users ask AI agents to build.

Wave 0 ships **Pora Arena** (`packages/pora_game_survivors`) — 1,000+ `@derive(std.SoA)` enemies, swept-capsule player movement, glowing dynamic-light projectiles, and constraint-placed marble columns running identically on **macOS Metal (1080p)** and **Browser WebGPU (WASM32)** with **0 heap allocations per simulation tick**.

## Quickstart

Requires **Blood `0.0.25`**, Clang 16+, CMake 3.16+, Xcode Command Line Tools (macOS Metal), and [`uidiff`](https://github.com/Porabuild/uidiff) (for visual/motion & Metal-vs-WebGPU parity QA):

```sh
# 0. Build static deterministic Jolt Physics (joltc, MIT)
bash scripts/build_joltc.sh

# 1. Check, lint, and run all native guarded + 0-alloc + JoltC/Vulkan/DX12/VRR tests
blood check --all-errors
blood lint
blood test --guard --skip-tag vm_fuzz

# 2. Run deterministic Blood VM property/fuzz tests (pure-Blood solver)
blood test --tag vm_fuzz --engine vm --fuzz 40

# 3. Compile single-source Khronos Slang shader -> SPIR-V 1.6, Metal MSL, WGSL, HLSL SM 6.6
bash scripts/compile_shaders.sh

# 4. Build --export-rt unified CLI + native macOS Metal renderer & live hot-reload host
blood build pora_cli.main --export-rt --release -o out/pora
./out/pora lint
./out/pora playtest 300 260
./out/pora reload 30
./out/pora render out/arena_1080p.png 1920 1080 beauty 120
./out/pora play 1280 720

# 5. Build Browser WebAssembly + WebGPU target, run 1080p parity gate, or launch local server
blood build pora_web --target wasm32-unknown-unknown --emit cdylib --release -o web/pora_web.wasm
node scripts/verify_webgpu_parity.mjs
python3 web/serve.py

# 6. Start native MCP server for Claude Code / Codex / Cursor (incl. live `pora_reload`)
./out/pora mcp

# 7. Run complete Wave 1 verification suite (JoltC + tests + VM fuzz + Slang + hot-reload + Metal + WebGPU parity + MCP)
bash scripts/verify_all.sh
```

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Master engine architecture & roadmap
- [`docs/LICENSING_AND_STACK.md`](docs/LICENSING_AND_STACK.md) — Open-license strategy (zero proprietary/patent traps)
- [`docs/VIBE_CODER_MARKET_RESEARCH.md`](docs/VIBE_CODER_MARKET_RESEARCH.md) — What vibe coders actually build most & benchmark design
- [`docs/NEURAL_AND_RTX_TECH.md`](docs/NEURAL_AND_RTX_TECH.md) — 2026 GPU-driven, RTX, Metal 4 & Neural Rendering reference
- [`docs/AGENT_FIRST_DESIGN.md`](docs/AGENT_FIRST_DESIGN.md) — Eliminating the 5 AI-agent 3D failure modes

## License

Dual-licensed under either of:
- [MIT License](LICENSE-MIT)
- [Apache License, Version 2.0](LICENSE-APACHE)

at your option.
