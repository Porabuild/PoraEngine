# Blood 0.0.25 Core Engine Subsystems & Cross-Platform Specification

> Every design choice in this specification is grounded in empirical verification of **`anomalyco/blood@v0.0.25`** (including `pkg/gpu`, `pkg/abi`, `pkg/ui`, `pkg/ui.web`, `pkg/materials`, `pkg/audio`, `pkg/verify`, `BloodHeroUI`, `uidiff`, and `Poracode/blood-helpers`).

---

## 1. Blood 0.0.25 Language Reality Check (Strengths & Constraints)

### Empirical Benchmarks Already Proven on Target Hardware
- **Compile speed (Apple M5 Pro, vs Rust 1.101 ThinLTO):**
  - Warm incremental `blood check`: **27.8–40.1 ms** vs `cargo check` **140–240 ms** (**4–6× faster**).
  - Clean release build: **2.06–3.84 s** vs Cargo **3.36–24.09 s** (**6–7× faster**).
- **Runtime speed:**
  - `usage-scanner` parallel JSONL scan: **1,434.5 MiB/s** vs **399.2 MiB/s** Rust (**+259%**).
  - `BloodHeroUI` 120 Hz active GPU frames (**0 frame-budget misses** across 2,444 frames on all 3 OSes):
    - macOS Metal: CPU p50 **0.035 ms** / p95 **0.140 ms**; Combined p50 **0.344 ms** / p95 **0.728 ms**.
    - Windows D3D12 (RTX 5080): CPU p50 **0.056 ms** / p95 **0.223 ms**; Combined p50 **0.244 ms** / p95 **0.572 ms**.
    - Linux ARM64 Vulkan (llvmpipe): CPU p50 **0.040 ms** / p95 **0.173 ms**.
  - `uidiff` visual/structural/OKLab diff (native Blood): **9.5 ms** warm MCP (`726×420`), **113 ms** on `2880×1800` Retina (64 MiB RSS).

### Blood 0.0.25 Constraints That Shape Engine Architecture
1. **No `dyn` trait objects, no associated types, no generic trait methods, no stored capturing closures (`fn(T) -> R` cannot capture or declare `needs`/`fails`).**
   - *Design rule:* Use compile-time `service`/`layer` polymorphism for backends (`Gpu`, `Physics`, `Audio`, `Upscaler`, `Net`), flat tagged `enum`s for render commands/events/shapes, and plain `fn` systems for the ECS scheduler.
2. **No lifetime annotations (`'a`), zero-RC 24B buffers, `linear` types.**
   - *Design rule:* Eliminates Rust/Bevy's #1 AI-agent friction point while making GPU resource leaks, unclosed passes, and fence misuse **compile-time errors** (`linear_not_consumed`).
3. **No arithmetic operator overloading or `as` casts.**
   - *Design rule:* Vector/matrix math uses clean chained methods (`a.add(b)`, `m.mul_vec3(v)`) plus SIMD SoA batch kernels (`std.simd.f32x4` / `f32x8` / `f16x8`).
4. **Silent-clone footguns (`Vec.get`, `Map.get`, `Vec.slice`, `v[a..b]` without `: view str` clone).**
   - *Design rule:* Enforce `v[i]` / `get_view` / `view_of()` in hot paths and wrap every frame-tick test in `@budget(max_heap_allocs: 0)` (note: put `@budget` on test wrappers, NOT hot leaf functions, because `@budget` disables cross-unit inlining).
5. **Browser `wasm32` is single-threaded (`Tasks.width() == 1`, `PoolTasks` inline) and 32-bit (max 4 GB linear memory, target `< 256 MB` CPU heap).**
   - *Design rule:* Offload parallel rendering, culling, skinning, BVH ray traversal, and neural decoding to **WebGPU compute shaders**; keep CPU WASM loops SIMD128 + `@derive(std.SoA)` + zero-alloc; stream assets out-of-core.
6. **Tape fuzzing (`std.Tape` / `--fuzz`) requires `--engine vm`, which conflicts with native `blood test --guard`.**
   - *Design rule:* Keep VM fuzz/model-check suites in a dedicated `sim_fuzz/` package outside the default native `--guard` workspace batch.
7. **Windows MSVC has no `--emit staticlib` in 0.0.25** (Apple arm64 & Linux ELF only), and **crypto/TLS packages in Blood are unaudited**.
   - *Design rule:* Build executables or `cdylib`s on Windows; wrap audited native OS/C crypto/TLS/QUIC libs via thin C23 shims (exact `Poracode/blood-helpers` pattern).

---

## 2. Subsystem 1: Blood-Idiomatic Hybrid ECS (`@derive(std.SoA)`)

Traditional Bevy-style ECS relies heavily on Rust proc-macros, associated types, and tuple trait queries (`Query<(&mut Transform, &Velocity)>`), which do not map cleanly onto Blood 0.0.25. Instead, Blood gives us something **simpler, faster to compile, and easier for Claude/Codex to write**:

- **Generational `EntityId`** (`@derive(Copy, Eq, Hash, Show)`) packing `index: u32` + `gen: u32` (8 bytes, catches stale-entity bugs cleanly).
- **Hybrid Archetype + Sparse-Set Storage powered by `@derive(std.SoA)`:**
  - **Hot spatial/render/physics tables** use Blood's built-in `@derive(std.SoA)` columnar storage (each field in its own contiguous `Vec<F>`), maximizing CPU prefetching and SIMD vectorization (`f32x4`/`f32x8`) for transform hierarchy propagation, frustum culling, and animation blending.
  - **High-churn gameplay tags & sparse components** (status effects, AI targets, temporary timers, inventory links) live in $O(1)$ **Sparse Sets** (`dense_ids: Vec<u32>`, `dense_vals: Vec<T>`, `sparse: Vec<u32>`)—zero archetype-migration stalls!
- **Explicit Static Phase Schedule + `par_for_chunks_mut`:** Systems are plain `fn`s grouped into deterministic stages (`Input -> FixedSim -> Physics -> Constraints -> Animation -> TransformSync -> RenderExtract`), avoiding `dyn` and capturing closures, and 100% compatible with `blood build --emit dylib --state-type World` hot-reload!
- **Unwind-Safe Live World Handles (`std.hot`):** Across both hot-reload `dylib` boundaries and WASM/C-ABI exports, hold the live `World` behind Blood's typed `std.hot.BoxKey<World>` + linear `std.hot.BoxLease<World>` (`try_box_lease` / `box_restore`), ensuring traps unwind cleanly without corrupting or leaking engine state.

```blood
namespace engine.ecs

@derive(Copy, Eq, Hash, Show)
pub struct EntityId {
    pub index: u32
    pub gen: u32
}

@repr(C)
@derive(Copy, std.SoA)
pub struct Transform {
    pub px: f32 = 0.0f32
    pub py: f32 = 0.0f32
    pub pz: f32 = 0.0f32
    pub qx: f32 = 0.0f32
    pub qy: f32 = 0.0f32
    pub qz: f32 = 0.0f32
    pub qw: f32 = 1.0f32
    pub sx: f32 = 1.0f32
    pub sy: f32 = 1.0f32
    pub sz: f32 = 1.0f32
}

@repr(C)
@derive(Copy, std.SoA)
pub struct Velocity {
    pub vx: f32 = 0.0f32
    pub vy: f32 = 0.0f32
    pub vz: f32 = 0.0f32
}

// Parallel SIMD-friendly SoA integration (falls back inline cleanly on wasm32)
pub fn integrate_positions(
    mut px: [f32], mut py: [f32], mut pz: [f32],
    vx: [f32], vy: [f32], vz: [f32],
    dt: f32,
) needs { std.tasks.Tasks } {
    std.tasks.par_for_chunks_mut(mut px, 1024u64) { (chunk_ix, mut slice) =>
        let base = chunk_ix * 1024u64
        for i in 0..slice.len() {
            slice[i] = slice[i] + vx[base + i] * dt
        }
    }
    // Same tight stride for py/pz (or batched f32x8 SIMD lanes)
    for i in 0..py.len() { py[i] = py[i] + vy[i] * dt }
    for i in 0..pz.len() { pz[i] = pz[i] + vz[i] * dt }
}
```

---

## 3. Subsystem 2: Extended Linear-Handle GPU RHI, Render Graph & Zero-Drift Shaders

Blood's first-party `pkg/gpu` ALREADY proves the exact foundation we need: linear GPU handles (`Buffer`, `Texture`, `Shader`, `Pipeline`, `ComputePipeline`, `BindGroup`, `Encoder`, `ComputePass`, `RenderPass`, `CommandBuffer`), generational `LeaseTracker`, `FrameRing`, `LruIndex`, and `Gpu.Sim` deterministic simulator!

### 3.1 Extending `pkg/gpu` to Next-Gen `engine.rhi`
Build `engine.rhi` directly on `pkg/gpu`'s linear-typestate pattern and extend it with five modern GPU primitives:
1. **Capability Negotiation (`DeviceCaps`):** Reported once at device creation (never guess by OS version!):
   - `tier: RenderTier` (`Sim0`, `WebGpu1`, `RasterGi2`, `Metal4Neural3`, `RtxPathTraced4`)
   - Flags: `mesh_shaders`, `work_graphs`, `bindless_descriptor_heap`, `hw_ray_tracing`, `opacity_micromaps`, `shader_exec_reorder`, `cluster_accel_struct`, `linear_swept_spheres`, `cooperative_vectors`, `metal_tensor_ml`, `subgroups`, `shader_f16`.
2. **Next-Gen Linear Handles:**
   - `linear struct AccelStruct` (BLAS / TLAS / CLAS Mega Geometry cluster handles)
   - `linear struct Tensor` (`MTLTensor` / DX12 DirectML tensor / Vulkan storage buffer / WebGPU MLTensor)
   - `linear struct MeshPipeline` (Task/Object + Mesh + Fragment)
   - `linear struct RayTracingPipeline` (RayGen + Miss + ClosestHit + AnyHit + SBT)
   - `linear struct BindlessTable` (`VK_EXT_descriptor_heap` / DX12 SRV Heap / Metal Residency Set / WebGPU Array fallback)
3. **Declarative Render Graph (`engine.rg`):**
   - Pure Blood (`caps: []`, `@budget(max_heap_allocs: 0)` after frame-0 warmup), compiles pass DAGs into:
     - Culled pass execution order
     - Exact resource barrier & layout transition batches
     - Aliased transient texture/buffer pool allocations (using `pkg/gpu`'s `LeaseTracker` + `FrameRing`)
     - Per-pass GPU timestamp queries exported straight to `engine_perf_report` MCP tool!
4. **Zero-Drift CPU-GPU Struct ABI (`pkg/abi` + Slang):**
   ```blood
   @repr(C)
   @derive(Copy, abi.C, abi.Metal, abi.Wgsl, abi.Hlsl)
   pub struct FrameGlobals {
       pub view_proj: [simd<f32, 4>; 4]
       pub inv_view_proj: [simd<f32, 4>; 4]
       pub camera_pos_time: simd<f32, 4>
       pub sun_dir_intensity: simd<f32, 4>
       pub jitter_resolution: simd<f32, 4>
       pub frame_index: u32
       pub light_count: u32
       pub flags: u32
       pub pad0: u32
   }
   ```
   - `pkg/abi` emits byte-verified C11 (`_Static_assert` on `sizeof`/`offsetof`), MSL, WGSL, and HLSL headers automatically.
   - **Slang (`libslang` C API)** compiles every `.slang` shader offline (and on hot-reload) to **SPIR-V 1.6**, **DXIL SM 6.9**, **Metal 4 MSL -> `.metallib`**, and **WGSL**—with Cooperative Vectors, RayQuery/RT pipelines, Mesh Shaders, and Autodiff (`[Differentiable]`).

### 3.2 Native Backend Shims (Exact `pkg/ui` Proven Architecture)
Do NOT rely on `wgpu-native` for desktop native backends—`wgpu` omits Cooperative Vectors, RTX Mega Geometry (`VK_NV_cluster_acceleration_structure`), Work Graphs, Metal 4 `MTLTensor`, and Streamline/DLSS 4.5. Follow `pkg/ui`'s proven thin-C23/ObjC-ARC shim architecture compiled directly by `blood build`:

| Target Platform | Native Graphics Shim (`Ffi.Link`) | Windowing / Input / Audio | Upscaler / Neural Layer |
|---|---|---|---|
| **Windows x64** | `win/rhi_d3d12.c` (`-DCOBJMACROS`, DX12 Agility SDK SM 6.9, DXR 1.2 OMM+SER, Work Graphs, Cooperative Vectors) + optional `rhi_vulkan.c` | Win32 + DirectComposition / RawInput + `miniaudio` (WASAPI) + Steam Audio | **Streamline** (DLSS 4.5 SR/RR/MFG + Reflex) / AMD FSR 4 / Intel XeSS 2-3 / Open Slang fallback |
| **Linux x64 / arm64** | `linux/rhi_vulkan.c` (**Vulkan 1.4** + `VK_EXT_descriptor_heap`, `VK_EXT_mesh_shader`, `VK_KHR_ray_tracing_pipeline`, `VK_EXT_opacity_micromap`, `VK_EXT_ray_tracing_invocation_reorder`, `VK_NV_cluster_acceleration_structure`, `VK_NV_cooperative_vector`, `VK_EXT_graphics_pipeline_library`) | Wayland + XCB (`optional=` ELF `.deplibs`) + `xkbcommon` + `miniaudio` (ALSA/PipeWire/Pulse) + Steam Audio | NVIDIA NGX Vulkan (DLSS) / AMD FSR Redstone Vulkan / Open Slang TAAU + SVGF/ReBLUR |
| **macOS arm64 (+ iOS)** | `mac/rhi_metal4.m` (`-std=c23 -fobjc-arc`, **Metal 4**: Hardware RT, Object/Mesh Shaders, `MTLTensor` Shader ML, Residency Sets, `MTLBinaryArchive`) | AppKit / GameController + CoreAudio (`miniaudio`) + Steam Audio | **MetalFX 4** (`MTLFXTemporalDenoisedScaler` + MetalFX Frame Interpolation) + Open Slang fallback |
| **Browser (WebGPU + WASM)** | `blood build --target wasm32-unknown-unknown --emit cdylib --export-memory` + tiny JS WebGPU command-buffer bridge (`web/rhi_webgpu.js`) | Canvas + PointerLock/Gamepad API + **`AudioWorklet`** (`miniaudio`/WASM DSP) | WebGPU `shader-f16`/`subgroups` + Slang TAAU/SVGF + optional **WebNN / ONNX Runtime Web** zero-copy tensors |
| **Headless CI / VM** | Pure Blood **`Gpu.Sim`** (VM deterministic tests) + Vulkan Lavapipe / DX12 WARP / macOS headless `MTLTexture` readback (real pixel captures!) | `FakeInput` + `SimClock` + scripted replay | Deterministic software / headless PNG capture -> **in-process `uidiff`** |

---

## 4. Subsystems 3–6: Physics, Animation, Audio, Networking & UI

### 4.1 Physics: Jolt Physics (`joltc` C ABI) + Deterministic WASM & Rollback
- **Why Jolt Physics (MIT):** Proven AAA multi-threaded rigid-body, soft-body, vehicle, ragdoll, and swept-capsule character physics (*Horizon Forbidden West*, *Death Stranding 2*), exposes clean C ABI via **`joltc`**, AND supports **cross-platform deterministic Emscripten WASM + SIMD128** so browser and desktop match!
- **Engine integration:** Wrapped behind Blood `service engine.Physics` (`Physics.Jolt` for native/WASM, `Physics.PureFixed` optional pure-Blood 2D/simple-3D fixed-point solver for VM-level deterministic fuzzing without FFI!).
- **Agent-safety defaults:** Swept-capsule Continuous Collision Detection (CCD) ON by default for projectiles & fast characters; fixed timestep (`60 Hz` or `120 Hz`) strictly decoupled from render interpolation; broadphase layers pre-configured (`Static`, `Dynamic`, `Character`, `Trigger`, `Debris`).

### 4.2 Animation: Blood SIMD Skeletal Kernel + GPU Skinning + Learned Motion Matching
- **Core Math Runtime (Pure Blood, inspired by `ozz-animation`):**
  - Skeletons cooked offline from glTF into SoA joint hierarchies (`@derive(std.SoA)`).
  - CPU SIMD sampling, additive/cross-fade blending, root-motion extraction, and **Two-Bone / FABRIK / Look-At IK** run in parallel across characters via `std.tasks.par_for_chunks_mut` (inline on WASM).
  - Final `ModelSpace * InvBindPose` matrix palettes upload to a global bindless GPU storage buffer for **Compute Shader Skinning** (feeding both meshlet rasterization AND ray-tracing BLAS refits / CLAS updates!).
- **Neural Upgrades (2026 Tier):**
  - **Learned Motion Matching:** Compact `.gguf`/binary MLP weights (leveraging Blood's `pkg/gguf` tensor parser!) queried per frame via `blas` / SIMD / GPU tensor ops to select responsive locomotion poses from tiny `< 5 MB` compressed motion models.
  - **Neural Cloth & Secondary Motion:** Optional lightweight MLP/GAT garment deformer running in GPU compute shaders for capes/hair/foliage without heavy CPU PBD stalls.

### 4.3 Audio: `miniaudio` + Steam Audio (`phonon.h`) + `pkg/audio` + `AudioWorklet`
- **Native Playback & Graph:** Single-file **`miniaudio`** C library (Public Domain / MIT-0) across WASAPI (Win), CoreAudio (macOS), PipeWire/ALSA/Pulse (Linux), plus **`AudioWorklet`** on Browser WASM (requiring COOP/COEP headers for low-latency off-main-thread DSP).
- **Spatial & Ray-Traced Acoustics:** **Steam Audio (`phonon.h` C API, Apache 2.0)** integrated as a custom `miniaudio` node: SOFA HRTF binauralization, Ambisonics, geometry-aware occlusion, transmission, diffraction, and baked/real-time reverb synced from the engine's acoustic proxy mesh.
- **Procedural SFX (`pkg/audio` + `pkg/audio.sfx`):** Blood ALREADY ships procedural 48 kHz WAV synthesis & SFX generation! AI agents can synthesize deterministic impact/UI/ambient sounds directly in Blood code when no external `.wav`/`.flac` asset exists.

### 4.4 Cross-Platform Multiplayer Netcode: WebTransport (QUIC) + Deterministic Rollback
- **Transport Unification:**
  - **Browser:** Native **WebTransport** (HTTP/3 over QUIC—universal across Chrome, Firefox, Safari by 2026) providing unreliable low-latency **Datagrams** (transforms/inputs) + reliable multiplexed **Streams** (chat/inventory/RPC, zero head-of-line blocking). WebRTC DataChannels as optional P2P fallback.
  - **Native (Win/Linux/macOS):** Raw **QUIC/UDP** talking to the **exact same authoritative server endpoint** (using audited native C QUIC/TLS shim—NEVER Blood's unaudited `pkg/tls`!).
- **State Sync Modes:**
  - **Rollback Mode (fighting/action/esports):** Fixed-timestep Blood simulation + dirty-tracked incremental `@derive(bind.Pack)` state ring buffer (64–128 ticks) + input prediction/rewind.
  - **Authoritative Snapshot Mode (FPS/RPG/open-world):** Server-authoritative delta-compressed snapshots + client prediction + lag-compensated rewind raycasts.

### 4.5 In-Engine UI, Debug Overlay & Game HUD (`pkg/ui` + `BloodHeroUI`)
- Reuse **Blood's `pkg/ui`** and the user's own **`BloodHeroUI`** component ecosystem directly inside the engine!
- Render HUDs, menus, inventory screens, and developer inspectors via `ui.web.Surface`'s flat POD display-list planes (`Quad`, `Tri`, `Stroke`, `ClipRect`, `TextRun`, `A11yNode`) composited as the **final pass of the Engine Render Graph**—achieving **~2.25 µs/frame** UI overhead, native accessibility, and 100% pixel parity across macOS, Linux, Windows, and Browser!

---

## 5. Browser (`wasm32` + WebGPU) Architecture Deep Dive

Shipping the exact same game to the browser with zero install friction requires explicit engineering around WebAssembly & WebGPU realities:

```mermaid
flowchart LR
    subgraph Browser["Browser Tab (COOP + COEP Isolated)"]
        WASM["Blood WASM32 Module (SIMD128, Zero-Alloc SoA ECS, Fixed Sim, Render Graph)"]
        JS["Thin JS Host (~400 LOC): WebGPU Command Dispatch + Input + Asset Streaming"]
        GPU["WebGPU Device: Compute Culling + VisBuf / SW-CWBVH8 PT + ReSTIR + NTC Load-Transcode + TAAU/SVGF"]
        AW["AudioWorklet Thread (miniaudio/Steam Audio WASM DSP)"]
        WT["WebTransport (HTTP/3 QUIC Datagrams + Streams)"]
        WN["Optional Web Worker: WebNN / ONNX Runtime Web (Zero-Copy MLTensor)"]
    end
    WASM -->|"Flat Packed Command Ring (Shared View)"| JS
    JS --> GPU
    WASM <--> AW
    WASM <--> WT
    WN -.->|"Shared Storage Buffer"| GPU
```

### Browser Engineering Laws (Zero Surprises)
1. **Batched Flat Command Stream (Zero Per-Draw JS-WASM FFI Overhead):** Never call JS per draw call! Blood's Render Graph writes a flat binary command ring buffer into WASM linear memory (`blood_alloc`), and JS executes the entire frame's WebGPU passes in **1 JS->WASM call per frame** (exact pattern proven in `BloodHeroUI/gallery/web.blood`).
2. **Memory Budget (`< 256 MB` WASM Linear Heap):** Because Blood currently emits `wasm32` (32-bit, hard 4 GB cap, practical Safari/mobile cap ~1–2 GB), stream textures/meshlet pages directly from `fetch()` -> WebGPU `queue.writeTexture`/`writeBuffer` without keeping duplicate copies inside WASM linear memory. Watch Blood's future `wasm64` / `Memory64` support as an optional upgrade for massive scenes.
3. **Single-Threaded WASM CPU Mitigation:** Since Blood `wasm32` runs `PoolTasks` inline (`width() == 1`), push all heavy parallel math—frustum/Hi-Z culling, skinning, particles, grass/foliage, 3DGS radix sort, NTC decode-on-load, and optional SW-BVH ray tracing—into **WGSL Compute Shaders**. Keep `AudioWorklet` on its dedicated browser audio thread.
4. **Asset Download Speed:** Ship **`.ntc`** or **KTX2/BasisU** textures + **`meshopt`-quantized `.glb`** + **Learned Motion Matching** tiny MLPs so a rich 3D level downloads in **5–15 MB** instead of 200 MB!
5. **Cross-Origin Isolation Headers:** Serve builds with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` to unlock `AudioWorklet`, high-res timers, and `SharedArrayBuffer` for optional Jolt/WebNN worker threads.

---

## 6. Build System & Blood 0.0.25 Toolchain Hygiene

### Workspace Manifest Rules (Avoiding All 8 Documented Blood 0.0.25 Traps)
1. **Pin compiler version** in `workspace.blood`: `toolchain: "0.0.25"`.
2. **Keep stores outside checkout** (`BLOOD_DB`, `BLOOD_PKG_CACHE`) and **never put symlinks inside any package** (Trap `005`).
3. **Physical `vendor/` headers/libs** for C shims (`joltc`, `miniaudio`, `phonon.h`, Vulkan headers, Slang headers) with platform-gated `Ffi.{macos,linux,windows}` `Link` blocks in `package.blood` (mirroring `pkg/ui/package.blood`).
4. **Dedicated `sim_fuzz/` package** for `std.Tape` / `--engine vm --fuzz` tests so `blood test --guard` runs cleanly across all native engine packages (Trap `002`).
5. **Linux linker:** Use `-fuse-ld=lld` via wrapper (Trap `007`) and `optional=<lib>` + ELF `.blood.deplibs` for optional display libs (Wayland/XCB) so headless Linux CI builds with zero X11/Wayland packages installed.
6. **Windows builds:** Compile exe/`cdylib` (no `--emit staticlib` on MSVC yet), apply `EDITBIN /SUBSYSTEM:WINDOWS` post-link for GUI releases (Trap `006`), and maintain the `windows_clang.c` CRT shim if static CRT is needed (Trap `004`).
7. **macOS deployment floor:** Target macOS 15+ arm64 (Apple Silicon Metal 3/4, Trap `008`).
8. **CI Parity Gate (Exact `BloodHeroUI` Pattern):** Every PR verifies:
   - `blood check` + `blood lint`
   - `blood test --guard` (native + `@budget(max_heap_allocs: 0)` frame tests)
   - `blood test --engine vm --fuzz 5s` (in `sim_fuzz/`)
   - Cross-platform Slang shader compile check (SPIR-V + DXIL + MSL + WGSL) + `pkg/abi` `_Static_assert` verification
   - Headless GPU golden render capture -> **in-process `uidiff`** pixel/motion regression check + Browser WebGPU Playwright boot smoke test!
