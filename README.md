# Pora Engine

**The zero-legacy, AI-agent-first, bleeding-edge cross-platform game engine built in [Blood](https://github.com/anomalyco/blood).**

Dual-licensed under **MIT OR Apache-2.0** · Targets **macOS (Metal 4)**, **Linux (Vulkan 1.4)**, **Windows (DirectX 12 / DXR 1.2)**, and **Browser (WebAssembly SIMD128 `<= 256 KB` + Core WebGPU)**.

---

## Core Mission: Zero Legacy, Pure 2026–2030 Frontier

> **Law #0 (`AGENTS.md`):** Pora Engine has **ZERO legacy** and **DOES NOT keep backwards compatibility**. What other engines only write SIGGRAPH papers about, Pora Engine ships cleanly in 100% open MIT/Apache-2.0 Pure Blood + single-source Khronos Slang.

Existing engines were built for humans clicking visual editors (Unreal, Unity, Godot) or fighting borrow-checker lifetimes (Bevy) or compromising native GPU fidelity (Three.js), while carrying 15–25 years of legacy compatibility dead weight. **Pora Engine** is designed from line 1 for **Claude Code, Codex, Cursor, and Antigravity**:

- **Zero Human-Editor Bloat & Zero Opaque State:** 100% statically typed Blood + declarative `LevelSpec v1` JSON + compact machine-readable diagnostics (`~30 ms` incremental `blood check`, live state-preserving `dylib` hot-reload).
- **Pure-Blood-First + Single-Source Khronos Slang (4 Targets, `boxes=[]` Parity):** One `.slang` shader codebase compiles offline to **SPIR-V 1.6**, **Metal 4 MSL / `.metallib`**, **DX12 HLSL / DXIL SM 6.6**, and **Core WebGPU WGSL** with strict `smoothstep(edge0 < edge1)` linting, core Lavapipe SPIR-V capability isolation `{1, 50, 4427}`, and automated 4-backend `uidiff` `boxes=[]` pixel parity.
- **Zero-Stutter & 500+ FPS VRR Law:** Pre-compiled uber-PSO sets (`0` runtime PSO compiles), `@budget(max_heap_allocs: 0)` per tick, Direct-Drive 4096B NVMe `.ppak` streaming (`MTLIOCommandQueue` / Linux `io_uring` / Win32 overlapped), `< 0.1 ms` `RespawnSnapshotRing` instant respawn, `LowLatencyVrrPacer`, and **`CompetitiveEsports` (`<= 2.0 ms` / `647 FPS` 1080p on Apple M5 Pro)** alongside **`UltraAAA` Hardware RT (`4.51 ms` / `222 FPS` 1080p)**.
- **Semantic 3D Constraint Solver & 17-Tool Streaming MCP + `uidiff` Visual/Motion QA:** Agents place architecture semantically (`.OnTopOf`, `.Beside`, `.OnRing`, `.Facing`), author levels live via `pora_load_level` / `pora_spawn_prefab` / `pora_export_scene`, and verify every change via OKLab perceptual diff & `uidiff motion` (`stutter=0, teleports=0`).
- **100% Permissive Open-License Core (`MIT OR Apache-2.0`):** Zero NVIDIA proprietary RTX SDK lock-in, zero Inria non-commercial 3DGS encumbrance, zero GPL/AGPL — built on **Khronos Slang & Vulkan 1.4 (Apache-2.0)**, **Apple Metal 4 / MetalFX 4**, **DirectX 12 / DXR 1.2**, **AMD FidelityFX / Anti-Lag 2 (MIT)**, **Intel TSNC (MIT) / OIDN (Apache-2.0)**, **KTX2 + Basis Universal (Apache-2.0)**, **Jolt Physics `joltc` (MIT)**, **`miniaudio` (MIT-0)**, and **Steam Audio (Apache-2.0)**.

---

## Shipped Frontier Status (Wave 7) & Zero-Legacy Roadmap (Waves 8–10)

| Wave | Scope & Verified Milestones | Status |
| --- | --- | --- |
| **Waves 0–6** | Pure-Blood SoA ECS, Semantic Scene IR & Linter, 17 sculpted `.glb` meshes, 4-bone Dual-Quaternion GPU Skinning + 2-bone IK, Hardware Metal 4 RT (`rt_mode=2`) + cross-backend SW SDF parity (`boxes=[]`), ReSTIR DI MegaLights (1,024 lights), 2048² Cached VSM PCSS, Radiance Cascades GI + GTAO, Hi-Z SSR, Dual-Kawase Bloom + AgX + RCAS, JoltC (MIT) + XPBD Cloth, GGPO Rollback Cross-Play (`120ms RTT / 15% loss`), `<= 256 KB` WASM32 + WebGPU. | **Shipped** |
| **Wave 7** | Spec-clean `smoothstep` guard, Isolated Vulkan `VK_KHR_ray_query` (`rt_mode=3`) + DX12 DXR 1.2 (`rt_mode=4`), **`CompetitiveEsports <= 2.0 ms` (`647 FPS` on M5 Pro)**, Cross-OS Interactive Windowing (AppKit/Metal, Linux `dlopen` Wayland/X11 Vulkan, Win32/DXGI `ALLOW_TEARING` DX12), `LevelSpec v1` + `SunkenCrypt` second biome, 17-tool MCP, Direct-Drive 4096B NVMe `.ppak` (`pora_io`/`pora_io_native`), `< 0.1 ms` `RespawnSnapshotRing`, `16 km × 16 km` `WorldPos64` (`pora_world`), lock-free work-stealing `pora_jobs`. | **Shipping** |
| **Wave 8** | **Zero-Legacy Nanite Leap:** True crack-free boundary-locked **QEM Cluster Group DAG** (`nanite_dag.blood`) + **Hybrid GPU Software Micro-Triangle Compute Rasterizer & Hardware Vertex-Pull VisBuffer** (`<= 8` storage buffers/stage, zero 64-bit atomics, Core WebGPU & Lavapipe native!) + Deferred VisBuffer Material Pass + **Unified `.ppak` NVMe Nanite Cluster Page Streaming** (deleting all 4 discrete HLOD rings!) + **Per-Pixel Motion Vectors (`RG16F`) & Clean-Room MIT TSR** + **Open MIT 8:1 On-GPU Neural-Block SVT (`NB-SVT`, killing raw `RGBA8`)** + **Live Wired `pora_jobs` Multi-Threaded Engine Loop**. | **Next** |
| **Wave 9** | **Online GPU Neural Radiance Cache (NRC)** + **ReSTIR GI** + **Open SVGF** + **DXR 1.2 OMM/SER** + **Metal 4 `MTLTensor` / Cooperative Vector** + **Async Compute & Work Graphs / Mesh Shaders** + **Learned Motion Matching & Full-Body IK** + **3D Voronoi Structural Destruction & GPU Volumetric Smoke/Fire**. | **Planned** |
| **Wave 10** | **Multi-Bounce Ray-Traced 3D Acoustics + Edge Diffraction** (Steam Audio Apache-2.0 / Pure-Blood) + **WebTransport (HTTP/3 QUIC) & Open-World Server Meshing** + **1,000× Headless Accelerated AI-Agent Simulation & RL Harness**. | **Planned** |

See [`docs/BLEEDING_EDGE_2026_AUDIT.md`](docs/BLEEDING_EDGE_2026_AUDIT.md) for the ruthless pillar-by-pillar audit, exact legacy-deletion ledger, and Wave 8 zero-collision execution blueprint.

---

## Quickstart

Requires **Blood `0.0.25`**, **Khronos Slang `2026.24.2`** (`.tools/slang/bin/slangc`), Clang 16+, CMake 3.16+, Xcode Command Line Tools (macOS Metal), and [`uidiff`](https://github.com/Porabuild/uidiff):

```sh
# 0. Build static deterministic Jolt Physics (joltc, MIT) & fetch miniaudio (MIT-0)
bash scripts/build_joltc.sh
bash scripts/fetch_miniaudio.sh

# 1. Compile all single-source Khronos Slang shaders -> SPIR-V 1.6, Metal MSL, WGSL, HLSL/DXIL SM 6.6
bash scripts/compile_shaders.sh

# 2. Check, lint, guarded native tests, and Blood VM deterministic tape fuzzing
blood check --all-errors
blood lint
blood test --guard --skip-tag vm_fuzz
blood test --tag vm_fuzz --engine vm --fuzz 40

# 3. Build --export-rt unified CLI + render UltraAAA & CompetitiveEsports across biomes
blood build pora_cli.main --export-rt --release -o out/pora
./out/pora render out/arena_1080p.png 1920 1080 beauty 90 metal
./out/pora render out/crypt_1080p.png 1920 1080 beauty 90 metal --biome sunken_crypt
./out/pora play 960 540 60 beauty --quality competitive_esports

# 4. Build Browser WASM32 (<= 256 KB) & run 1080p Metal-vs-WebGPU zero-variance parity gate
blood build pora_web --target wasm32-unknown-unknown --emit cdylib --release --opt z --lto full -o web/pora_web.wasm
PORA_PARITY_ASSERT_ZERO_BOXES=1 PORA_PARITY_MIN_IOU=0.999 node scripts/verify_webgpu_parity.mjs

# 5. Start 17-tool native streaming MCP server for Claude Code / Codex / Cursor / Antigravity
./out/pora mcp

# 6. Run full cross-platform verification gate
bash scripts/verify_all.sh
```

## Documentation

- [`AGENTS.md`](AGENTS.md) — Canonical agent & researcher rules (**Law #0: Zero-Legacy Frontier Mandate**)
- [`docs/BLEEDING_EDGE_2026_AUDIT.md`](docs/BLEEDING_EDGE_2026_AUDIT.md) — Ruthless 2026–2030 frontier audit, legacy-deletion ledger & Wave 8–10 blueprint
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Master engine architecture & workspace topology
- [`docs/NEURAL_AND_RTX_TECH.md`](docs/NEURAL_AND_RTX_TECH.md) — 2026–2030 GPU-driven VisBuffer, Nanite, Neural Compression/GI & Slang reference
- [`docs/ZERO_STUTTER_AND_TEXTURE_ARCHITECTURE.md`](docs/ZERO_STUTTER_AND_TEXTURE_ARCHITECTURE.md) — Zero-stutter law, Open Neural-Block SVT, NVMe `.ppak` streaming & VRR pacing
- [`docs/CORE_AND_CROSSPLATFORM_SPEC.md`](docs/CORE_AND_CROSSPLATFORM_SPEC.md) — Blood `0.0.25` core subsystems, `pora_jobs`, `pora_io`, `pora_world` & Browser WASM/WebGPU spec
- [`docs/AGENT_FIRST_DESIGN.md`](docs/AGENT_FIRST_DESIGN.md) — Eliminating all 5 AI-agent 3D failure modes + 1,000× accelerated headless QA
- [`docs/LICENSING_AND_STACK.md`](docs/LICENSING_AND_STACK.md) — 100% permissive MIT/Apache-2.0 legal clearance for every frontier system
- [`docs/VIBE_CODER_MARKET_RESEARCH.md`](docs/VIBE_CODER_MARKET_RESEARCH.md) — Target genre research & benchmark design

## License

Dual-licensed under either of [MIT License](LICENSE-MIT) or [Apache License, Version 2.0](LICENSE-APACHE), at your option.
