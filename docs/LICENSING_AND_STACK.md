# Pora Engine — Permissive Open-License Frontier Technology Stack Policy (2026–2030)

> **Goal:** Ship the absolute **2026–2030 bleeding edge** ("what other engines only write SIGGRAPH papers about") while guaranteeing **100% commercial safety: zero vendor lock-in, zero non-commercial traps, zero copyleft viral obligations, and zero proprietary SDK redistribution landmines**.

Pora Engine itself is dual-licensed under **MIT OR Apache-2.0** (MIT simplicity + Apache-2.0 explicit patent grant).

---

## 1. Technologies Explicitly **EXCLUDED** From Pora Engine Core

| Excluded Technology | License / Legal Risk | 2026–2030 Open Replacement in Pora Engine |
| --- | --- | --- |
| **NVIDIA RTX Kit (`RTXNTC`, `RTXNRC`, `RTXDI`, `RTXMG`, `RTXPT`)** | Proprietary NVIDIA SDK license (non-compete, redistribution limits, no competing ML training) | **Open MIT On-GPU Neural-Block SVT (`NB-SVT`) / Intel TSNC (MIT)** for textures; **Clean-Room MIT Slang Online Neural Radiance Cache (NRC)** + **ReSTIR DI/GI** + **Radiance Cascades** + **AMD Brixelizer GI (MIT)** for lighting; **Pure-Blood QEM Nanite DAG + Hybrid SW/HW VisBuffer** for geometry; standard **Vulkan 1.4 / DXR 1.2 / Metal 4** RT |
| **NVIDIA NRD (`ReBLUR`/`ReLAX`)** | Proprietary NVIDIA SDK terms | **Clean-Room MIT Slang SVGF** + **AMD FidelityFX Denoisers (MIT)** + **Intel OIDN (Apache-2.0)** |
| **NVIDIA DLSS / Streamline binaries** | Proprietary redistribution / EULA | **Clean-Room MIT Slang TSR** + **AMD FidelityFX FSR 3.1 (MIT source)** + **Apple MetalFX 4 (OS framework)**; NVIDIA Streamline allowed ONLY as an external end-user-supplied plugin |
| **AMD FSR 4 and Ray Regeneration (SDK 2.x)** | Not MIT: AMD ships them only as signed DLLs. The SDK's default licence allows passing on binaries with AMD's notices and forbids reverse engineering. **Read `docs/license.md` of the SDK in full before a game ships them** | Our own denoiser and upscaler; the DLLs are optional, loaded at run time and never part of the engine. Source of FSR 4 that leaked in 2025 must not be used |
| **Original Inria 3D Gaussian Splatting (`graphdeco-inria`)** | **Non-commercial research license** (illegal in commercial games!) | Clean-room **MIT/Apache-2.0** compute splat renderer compatible with **`gsplat`** (Apache-2.0 with patent grant) `.ply`/`.splat` formats |
| **GPL / AGPL Libraries (`OpenSplat`, etc.)** | Viral copyleft incompatible with commercial closed-source games | Strictly permissive **MIT / Apache-2.0 / BSD-2 / BSD-3 / Zlib / MIT-0** only |
| **Unaudited Blood `std.crypto`, `pkg/tls`, `pkg/quic`** | Explicitly unaudited pre-alpha in Blood `0.0.28` | Wrap audited OS/C crypto & QUIC libraries (Apple Security / OpenSSL 3 / BCrypt / **`msquic` MIT** / **`quiche` BSD-2** / Browser **`WebTransport`**) |

---

## 2. Approved 2026–2030 Open-License Frontier Stack (Every Subsystem Audited)

| Engine Subsystem | Chosen Open Frontier Technology | License | Platforms Covered | Commercial & Patent Clearance |
| --- | --- | --- | --- | --- |
| **Core Language & Runtime** | **Blood `v0.0.28`** (`@derive(std.SoA)`, `@derive(abi.*)`, `linear`, VM `std.Tape`) | Permissive / Own | macOS, Linux, Windows, WASM32 | Native LLVM + `<= 256 KB` WASM32 |
| **Graphics APIs (Hardware + CI)** | **Apple Metal 4** (`MTLTensor`, MetalFX 4), **Khronos Vulkan 1.4** (`VK_KHR_ray_query`, `VK_EXT_mesh_shader`, `VK_AMDX_shader_enqueue`), **DirectX 12** (DXR 1.2 OMM+SER, Work Graphs 1.1), **W3C Core WebGPU** | OS Framework / Apache-2.0 / MS Redist / W3C | macOS, Linux, Windows, Browser | Zero vendor lock-in; Lavapipe + WARP + WebGPU CI |
| **Single-Source Shader Compiler** | **Khronos Slang (`2026.24.2+`)** | **Apache-2.0** (with LLVM Exception) | SPIR-V 1.6, MSL, WGSL, HLSL/DXIL SM 6.6–6.9 | Apache-2.0 explicit patent grant; CoopVec & Autodiff ready |
| **Virtualized Micropolygon Geometry (Wave 8)** | **Pure-Blood Boundary-Locked QEM Cluster Group DAG (`nanite_dag.blood`)** + **Single-Source Slang Hybrid SW/HW VisBuffer** (Garland-Heckbert 1997 + Karis SIGGRAPH 2021 published algorithms) | **Own (MIT OR Apache-2.0)** | Metal 4, Vulkan 1.4, DX12, Core WebGPU | 100% clean-room Pure Blood + Slang; zero external C++ build chain |
| **Neural Texture Compression & SVT (Wave 8)** | **Open MIT On-GPU Neural-Block SVT (`NB-SVT`, 8:1–18:1)** + **Intel TSNC (MIT)** architecture + **Khronos KTX2 / Basis Universal** | **MIT / Apache-2.0** | Metal 4, Vulkan 1.4, DX12, Core WebGPU | Intel TSNC is MIT-licensed; Pora's clean-room Slang decoder avoids all proprietary NVIDIA NTC SDK terms |
| **Temporal Upscaling & Denoising (Waves 8–9)** | **Clean-Room Slang TSR + SVGF**, **AMD FidelityFX SDK 1.x source (FSR 3.1, Denoisers)**, **Intel OIDN**, **Apple MetalFX 4** | **MIT / Apache-2.0 / OS Framework** | All native platforms + Browser WebGPU | 100% permissive; zero proprietary blobs bundled |
| **Global Illumination & Online NRC (Wave 9)** | **Clean-Room Slang Online GPU Neural Radiance Cache (NRC)** + **ReSTIR DI/GI** + **Radiance Cascades** + **AMD Brixelizer GI** | **Own (MIT/Apache-2.0) / MIT** | Metal 4 (`MTLTensor`), Vulkan 1.4 (CoopMat/Vec), DX12 (CoopVec), WebGPU | Clean-room implementations of published SIGGRAPH algorithms (Müller et al., Bitterli et al.) |
| **Direct-Drive NVMe Streaming & `.ppak` (Waves 7–8)** | **Pure-Blood 4096B `.ppak` + LZ4 (`pora_io`)** + OS-native **`MTLIOCommandQueue` / `F_NOCACHE`** (macOS), **Linux kernel `io_uring` raw UAPI syscalls + `O_DIRECT`** (zero `liburing` dep!), **Win32 `NO_BUFFERING\|OVERLAPPED`** (+ optional user runtime `dstorage.dll`) | **Own (MIT/Apache-2.0) / OS Syscalls** | macOS, Linux, Windows, WASM32 (in-memory/HTTP) | Zero third-party license risk; zero new `apt`/system package deps |
| **Parallel Job Fiber Core (Waves 7–8)** | **Clean-Room C23 Chase-Lev Work-Stealing Pool (`pora_jobs`)** (`pthread` / Win32 `SRWLOCK`) + Pure-Blood deterministic range kernels | **Own (MIT OR Apache-2.0)** | macOS, Linux, Windows (inline Pure Blood on WASM32) | Zero external dependencies; bit-exact deterministic |
| **Physics, Voronoi Destruction & Volumetric Fluid (Waves 4–9)** | **Pure-Blood CCD, XPBD Cloth, 3D Voronoi Structural Destruction, GPU Volumetric Fluid** + **Jolt Physics (`joltc` v5.7.0)** | **Own (MIT/Apache-2.0) / MIT** | Win, Mac, Linux, WASM32 | Jolt Physics is pure MIT; zero royalties |
| **Animation & Motion Matching (Waves 6–9)** | **Pure-Blood Dual-Quaternion GPU Skinning + Full-Body IK + Learned Motion Matching** | **Own (MIT OR Apache-2.0)** | All platforms + WASM32 | Zero C++ animation SDK lock-in |
| **Motion recordings in `pora_actor`** | 42 clips cooked from **Universal Animation Library 1 and 2 Standard** (Quaternius) and the **100STYLE Dataset** (Mason, Starke, Komura) | **CC0 1.0** / **CC BY 4.0** | All platforms | Commercial use allowed. 100STYLE needs the credit line in `packages/pora_actor/MOTION_CREDITS.md`, also in published games |
| **Tone Mapping for New Games** | Own Slang code after the published **Khronos PBR Neutral** formula | **Own** (reference is Apache-2.0) | All backends | No code copied |
| **Audio & Ray-Traced 3D Acoustics (Waves 4–10)** | **`miniaudio`** + **Pure-Blood Multi-Bounce Ray Acoustics** + optional **Valve Steam Audio (`phonon.h`)** + Browser **`AudioWorklet`** | **MIT-0 / Own / Apache-2.0** | Win, Mac, Linux, Browser | Full ray-traced acoustics + SOFA HRTF under permissive licenses |
| **Materials, Interchange & 3DGS** | **ASWF OpenPBR**, **glTF 2.0 (Pure-Blood `.glb`)**, **Clean-Room `gsplat`-compatible 3DGS** (TRELLIS.2 is **not** cleared: its default pipeline includes non-commercial parts) | **Apache-2.0 / MIT** | Universal | Open standards; zero Inria non-commercial code |
| **Multiplayer & Server Meshing (Waves 5–10)** | **Pure-Blood GGPO Rollback + Server Meshing (`pora_net`)** + Browser **`WebTransport`** + Audited Native **`msquic` (MIT) / `quiche` (BSD-2)** | **Own / W3C / MIT / BSD-2** | Native + Browser unified HTTP/3 QUIC | Audited production crypto/QUIC; zero unaudited Blood TLS |
| **UI / HUD & Visual QA** | **Blood `pkg/ui` / `BloodHeroUI`** + **`uidiff`** | **MIT** | All platforms | 100% owned Blood ecosystem |

---

## 3. External User-Supplied Plugin Boundary for Proprietary Vendor SDKs

End-user commercial studios wishing to ship proprietary vendor accelerators (e.g., **NVIDIA Streamline / DLSS 4.5 / Reflex**, **Intel XeSS**, or **Microsoft DirectStorage** redistributables) may load them strictly via Pora Engine's pure-MIT **`service Upscaler`**, **`service NeuralAccel`**, or runtime `LoadLibrary` plugin boundaries under their own vendor agreements. **Pora Engine's repository and standard builds NEVER bundle proprietary vendor SDKs or non-commercial code.**
