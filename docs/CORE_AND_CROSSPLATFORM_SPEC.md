# Blood 0.0.25 Core Engine Subsystems & Cross-Platform Specification

> Every design choice in this specification is grounded in empirical verification of **`anomalyco/blood@v0.0.25`**, **Khronos Slang `2026.24.2`**, and **Law #0 (`AGENTS.md`: Zero-Legacy, Zero-Backwards-Compatibility, Pure-Blood-First Bleeding-Edge Frontier)**.

---

> The project moved to Blood `0.0.28` on 2026-12-30. The measurements below were made with `0.0.25` and were not repeated one by one.

## 1. Blood 0.0.25 Language Reality Check (Strengths & Constraints)

### Empirical Benchmarks Proven on Target Hardware
- **Compile speed (Apple M5 Pro, vs Rust ThinLTO):**
  - Warm incremental `blood check`: **27.8–40.1 ms** (4–6× faster than `cargo check`).
  - Clean release build: **2.06–3.84 s** (6–7× faster than Cargo).
- **Live Pora Engine GPU & WASM Performance (Wave 7 Measured):**
  - Apple M5 Pro 1080p Retina **`UltraAAA` HW Metal RT**: **`4.510 ms`** (`222 FPS`, `render_flags=8191`, `rt_mode=2`, `0` PSO compiles).
  - Apple M5 Pro 1080p Retina **`CompetitiveEsports`**: **`1.545 ms`** (`647 FPS`, `0` PSO compiles).
  - 4-Backend Pixel Parity (Metal 4 vs Vulkan 1.4 Lavapipe vs DX12 SM 6.6 WARP vs Browser WebGPU): **`fg_iou=1.0`**, **`boxes=[]`**.
  - Compact Browser WASM32 cdylib (`--release --opt z --lto full`): **`<= 256 KB`** (`<= 262,144 B` hard CI cap on macOS & Linux!).

### Blood 0.0.25 Rules That Shape Engine Architecture
1. **No `dyn` trait objects, no associated types, no stored capturing closures:** Use compile-time `service`/`layer` polymorphism (`NativeMetal`, `NativeVulkan`, `NativeDx12`, `NativeNvme`, `NativeJobs`, `NativeAudio`), flat tagged `enum`s, and plain `fn` systems.
2. **No lifetime annotations (`'a`), zero GC, `linear` handles:** Eliminates borrow-checker churn while turning unclosed GPU/NVMe/thread handles (`VulkanWindow`, `Dx12Window`, `NvmeFile`, `JobPool`) into compile-time errors.
3. **Zero-alloc hot paths (`@budget(max_heap_allocs: 0)`):** Use `v[i]` / `view_of()` / `slice_mut()` (avoiding silent-cloning `.get()`/`.slice()`); place `@budget` on test wrappers (never hot leaf helpers, as `@budget` suppresses inlining).
4. **No symlinks or `../` C include paths inside packages:** `blood load` rejects them. Keep `sim_fuzz/` (`@tag("vm_fuzz")`) gated cleanly via `--skip-tag vm_fuzz` and `--tag vm_fuzz --engine vm --fuzz 40`.
5. **Unaudited Blood crypto/TLS:** Never use `std.crypto`, `pkg/tls`, or `pkg/quic` in production networking; wrap audited OS/C crypto & QUIC libraries (`msquic` MIT / `quiche` BSD-2) via thin C23 shims.
6. **WASM32 Single-Threaded + `<= 256 KB` Hard Discipline:** Never import native-FFI packages (`pora_io_native`, `pora_jobs`, `pora_physics_jolt`, `pora_net_native`) or JSON parsers (`level_json.blood`) into `pora_web` or `pora_game_survivors`. Actively delete legacy dead weight on every wave so `web/pora_web.wasm` stays **`<= 246 KB` on macOS / `<= 254 KB` on Linux CI**.

---

## 2. Hybrid `@derive(std.SoA)` ECS & Live Multi-Threaded `pora_jobs` Core

- **Pure-Blood SoA ECS (`packages/pora_ecs`):** Generational `EntityId`, contiguous `@derive(std.SoA)` columnar tables (`Enemy`, `Bolt`, `Gem`, transforms, animation state) for LLVM SIMD auto-vectorization and zero-alloc `FixedClock` stepping.
- **Live Multi-Threaded Work-Stealing Core (`packages/pora_jobs`, Native-Only):**
  - Lock-free Chase-Lev work-stealing thread pool (`pthread` on macOS/Linux, Win32 `CreateThread`/`SRWLOCK` on Windows, 64-byte cache-line aligned `PoraJobPool`).
  - Defaults to **`min(hw_cores, 4)`** workers (`PORA_THREADS` override) so CI and side-by-side agent worktrees never saturate cores or trigger swap.
  - **Wave 8 Live Wiring Mandate (Law #0):** `pora_jobs` MUST power live per-frame `ArenaGame` skeletal IK/DualQuat bone palette baking, instance broadphase/frustum extraction, and open-world `.ppak` Nanite cluster page decoding in `pora_cli` (`pora play`, `pora render`, `pora perf`) — NOT a standalone probe!
  - **Bit-Exact Determinism:** Disjoint index-range partitioning guarantees `checksum(parallel_4_threads) == checksum(single_thread_pure_blood) == checksum(wasm32)` for multiplayer rollback parity!

---

## 3. Linear-Handle GPU RHI, Single-Source Khronos Slang & Zero-Legacy Nanite Pipeline

- **Zero-Drift GPU ABI (`packages/pora_rhi`):** Every CPU-GPU struct derives `@repr(C, nopad) @derive(abi.C, abi.Metal, abi.Wgsl, abi.Hlsl)` and passes `cmp -s` byte-parity checks in CI (`pora_abi_gen.h`, `.metal`, `.wgsl`, `.hlsl`). Under **Law #0**, cleanly modernize GPU structs (`NaniteClusterGpu`, `NaniteVisibleClusterGpu`, `FrameUniforms` with `prev_vp` & Halton jitter, `RenderStats` with SW/HW cluster & Nanite page counters) rather than packing legacy hacks.
- **Single-Source Khronos Slang (`2026.24.2`, `scripts/compile_shaders.sh`):**
  - Compiles all core modules to **SPIR-V 1.6**, **Metal 4 MSL / `.metallib`**, **Core WebGPU WGSL**, and **HLSL / DXIL SM 6.6**.
  - Enforces two static CI guards:
    1. **Strict `smoothstep(edge0 < edge1)` lint** (eliminating SPIR-V/MSL/WGSL undefined behavior on discrete GPUs).
    2. **Strict SPIR-V capability isolation:** Core modules strictly `<= {1 (Shader), 50 (StorageImageWriteWithoutFormat), 4427 (DrawParameters)}`; isolated Hardware RT (`shaders/rt_hw_query.slang`) strictly `[1, 50, 4472 (RayQueryKHR)]` (Lavapipe/WARP/WebGPU safe!).
- **Wave 8 Hybrid SW/HW Nanite VisBuffer + TSR + 8:1 NB-SVT Constraints:**
  - Zero `u64` atomics (uses deterministic 2-pass `Atomic<uint>` IEEE-754 `asuint(depth01)` min + `vis_word` max in SW compute rasterizer).
  - Zero `SV_PrimitiveID` (uses non-indexed vertex-pull `SV_VertexID / 3u` in HW `R32_UINT` VisBuffer pass).
  - Strictly `<= 8` storage buffers per shader stage (Core WebGPU minimum guaranteed limit!).
  - Wave 9 adds **Async Compute overlap**, **DXR 1.2 OMM/SER**, **Metal 4 `MTLTensor` / Cooperative Vector**, and native **Mesh Shaders / Work Graphs**.

### Native Platform Backends (Direct Hardware APIs — Zero `wgpu-native` Bottlenecks)

| Platform | Graphics Shim | Windowing & VRR | Direct NVMe I/O (`pora_io_native`) |
| --- | --- | --- | --- |
| **macOS arm64** | `packages/pora_metal/mac/pora_metal.m` (ObjC-ARC, Metal 4 HW RT, `MTLBinaryArchive`, Wave 9 `MTLTensor` / MetalFX 4) | AppKit + `CAMetalDisplayLink` (`displaySyncEnabled = NO` in Esports) | `MTLIOCommandQueue` + `fcntl(F_NOCACHE)` |
| **Linux x64 / arm64** | `packages/pora_vulkan/linux/pora_vulkan.c` (Vulkan 1.4, `VK_KHR_ray_query`, Lavapipe CI fallback) | Zero-extra-link-dep `dlopen` Wayland (`xdg-shell`) / X11 + `MAILBOX`/`IMMEDIATE` + headless CI fallback | Raw kernel **`io_uring`** syscalls + `O_DIRECT` (zero `liburing-dev` apt dep!) |
| **Windows x64** | `packages/pora_dx12/win/pora_dx12.c` (DX12 SM 6.6, DXR 1.2, WARP CI fallback, Wave 9 Work Graphs 1.1) | Win32 + DXGI 1.5 `FLIP_DISCARD` + `ALLOW_TEARING` VRR + headless CI fallback | `FILE_FLAG_NO_BUFFERING \| FILE_FLAG_OVERLAPPED` + optional runtime `dstorage.dll` |
| **Browser** | `web/pora_webgpu.js` (Core WebGPU + `web/pora_web.wasm` `<= 256 KB` SIMD128) | Canvas + PointerLock + `AudioWorklet` + COOP/COEP | In-memory / HTTP-ranged `.ppak` Nanite cluster pages |

---

## 4. Open-World Streaming, Physics, Animation, Acoustics & Multiplayer

1. **64-Bit Large Open Worlds (`packages/pora_world` + `packages/pora_io`, Pure Blood `caps: []`):**
   - `WorldPos64` (`sector_x/y/z: i32` × 64m + `local_x/y/z: f32`) + automatic `WorldOrigin` floating-origin rebasing keeps GPU `f32` precision `<= 3.8e-6 m` anywhere within ±137M km!
   - **Wave 8:** Deletes all 4 discrete `HlodRing` tiers from `partition.blood`, replacing them with ONE unified **4096B `.ppak` NVMe Nanite Cluster Page Pool** (`16 km × 16 km`, `100,000+` props, `< 0.5 ms` CPU, `@budget(max_heap_allocs: 0)`, zero pop-in) + live `< 0.1 ms` `RespawnSnapshotRing`.
2. **Physics & Destruction (`packages/pora_physics` + `packages/pora_physics_jolt`):**
   - Pure-Blood CCD, XPBD cloth, and wind foliage + static **Jolt Physics (`joltc` v5.7.0, MIT)**.
   - **Wave 9:** Deletes rectangular grid box fracture in `destruction.blood` in favor of **3D Voronoi Convex Fracture + Structural Stress-Graph Collapse** + **GPU Volumetric Smoke/Fire/Fluid**.
3. **Animation (`packages/pora_anim`):**
   - Pure-Blood 4-bone Dual-Quaternion GPU skinning + 2-bone IK (pre-skinned in GPU compute in Wave 8 for both HW & SW Nanite rasterizers!).
   - **Wave 9:** Deletes legacy 5-clip FSM (`clips.blood`) in favor of **Learned Motion Matching + Inertialization + Full-Body Foot-Locking IK**.
4. **Audio & Ray-Traced Acoustics (`packages/pora_audio`):**
   - Lock-free **`miniaudio` (MIT-0)** native + Browser `AudioWorklet`.
   - **Wave 10:** Deletes 1st-order LOS-only static reverb (`acoustics.blood`) in favor of **Multi-Bounce Ray-Traced 3D Acoustics + Edge Diffraction + Dynamic Early Reflections** (plus optional **Steam Audio `phonon.h`, Apache-2.0** SOFA HRTF).
5. **Multiplayer & Server Meshing (`packages/pora_net` + `pora_net_native`):**
   - Shipped zero-desync GGPO rollback + 8-tick redundant `<= 52B` inputs + adaptive jitter buffer verified at `120 ms RTT / 15% loss`.
   - **Wave 10:** Adds **WebTransport (HTTP/3 QUIC)** (`msquic`/`quiche` native + Browser `WebTransport`) and **Open-World Spatial Server Meshing** with authority handoff across `WorldPos64` cells.

---

## 5. Browser (`wasm32` `<= 256 KB` + Core WebGPU) Engineering Laws

1. **Flat Batched WASM -> WebGPU Ring Transfers:** Zero per-draw JS<->WASM calls; export compact typed views (`pora_web_copy_buf_f32` / `_u32`) in 1 step per frame.
2. **Core WebGPU Portability (`adapter.requestDevice()` Defaults):** Never require optional/experimental WebGPU extensions for core rendering (`<= 8` storage buffers/stage, `<= 16 KB` workgroup shared memory, `<= 128 MB` storage buffer binding, 32-bit `atomic<u32>` only, no `primitive_index`).
3. **Active Dead-Code Deletion for `<= 256 KB` WASM:** Every wave that introduces a frontier subsystem (e.g., `nanite_dag.blood`, `neural_block_svt.blood`) MUST delete the legacy code it supersedes (`build_meshlet_clusters_gpu`, raw `RGBA8` atlas builders, unused `Show` tables) so Linux CI `web/pora_web.wasm` maintains `>= 8 KB` headroom below `262,144 B`.
