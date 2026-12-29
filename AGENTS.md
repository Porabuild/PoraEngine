# Pora Engine — Agent Engineering Rules

This repository is built in **Blood (`v0.0.25`)** as an **AI-agent-first, cross-platform (macOS Metal, Linux Vulkan, Windows DX12, Browser WebGPU) game engine**.

## Core Architectural Invariants

1. **Agent-First, Zero-Human-Editor Compromise:** Optimize aggressively for AI coding agents (Claude Code, Codex, Antigravity), not human GUI workflows. Keep every scene, constraint, render graph, material recipe, and GPU POD statically typed in Blood with compact machine-readable JSON diagnostics and zero opaque binary/GUI state.
2. **Zero-Stutter Law:** Never allow runtime shader/PSO compilation on the frame thread, blocking asset I/O on sim/render threads, unbounded per-frame GPU uploads, or per-tick heap allocations (`@budget(max_heap_allocs: 0)` enforced in CI).
3. **High-Res / Low-VRAM / Zero-Pop Texture Law:** Prefer procedural OpenPBR/detail shaders (0 VRAM) + KTX2/BasisU (Apache-2.0) + Sparse Virtual Texturing with predictive lookahead, bounded DMA upload budgets, smooth mip cross-fade (`mip_blend`), and open on-GPU micro-detail super-resolution.
4. **100% Permissive Open-License Core (`MIT OR Apache-2.0`):**
   - **Never vendor or bundle** proprietary NVIDIA RTX SDKs (`RTXNTC`, `RTXNRC`, `RTXMG`, `RTXDI`, `NRD`), Inria non-commercial 3DGS code, or GPL/AGPL dependencies into core packages.
   - Use **AMD GPUOpen FidelityFX (MIT)**, **Microsoft DirectX / DXR 1.2**, **Khronos Vulkan 1.4 & Slang (Apache-2.0)**, **Apple Metal 4 / MetalFX (OS framework)**, **KTX2 + Basis Universal (Apache-2.0)**, **Intel OIDN (Apache-2.0)**, **Jolt Physics (MIT)**, **`meshoptimizer` (MIT)**, **`miniaudio` (MIT-0)**, **Steam Audio (Apache-2.0)**, and clean-room MIT/Apache-2.0 algorithms (`Radiance Cascades`, `ReSTIR`, `SVGF`, `gsplat`-compatible 3DGS).
   - Proprietary vendor upscalers/accelerators (e.g., NVIDIA Streamline/DLSS) may ONLY integrate through optional external runtime plugin traits supplied by end users.
3. **Blood `0.0.25` Hygiene:**
   - Pin `toolchain: "0.0.25"` in `workspace.blood`.
   - Keep `sim_fuzz/` (VM `std.Tape` fuzz/property tests) separate from native `blood test --guard` workspace packages.
   - Never commit symlinks inside any Blood package (`blood load` refuses them).
   - Never use Blood's unaudited `std.crypto` / `pkg/tls` / `pkg/quic` for production networking or auth.
   - Enforce `@budget(max_heap_allocs: 0)` on frame-tick test wrappers (never on tiny hot leaves, as `@budget` suppresses inlining).
   - Use `@derive(abi.C, abi.Metal, abi.Wgsl, abi.Hlsl)` as the single source of truth for every CPU-GPU struct.
4. **Coordinate & Lighting Convention (Global Invariant):**
   - Right-handed, **Y-up**, **-Z forward**, **1 unit = 1 meter**, linear-light PBR with **AgX** filmic tonemapping.
5. **Verification Gate Before Reporting Done:**
   - Run `bash scripts/verify_all.sh` (`blood check`, `blood lint`, `blood test --guard`, `sim_fuzz` VM fuzzing, ABI header parity, native Metal 1080p render + `uidiff` visual & motion audit, `wasm32` browser build + export verification, MCP JSON-RPC smoke test).
