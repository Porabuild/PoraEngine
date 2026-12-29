# Pora Engine — Permissive Open-License Technology Stack Policy

> **Goal:** Guarantee that Pora Engine—and every commercial or indie game built on it by humans or AI agents—faces **zero vendor lock-in, zero non-commercial traps, zero copyleft viral obligations, and zero proprietary SDK redistribution landmines**.

Pora Engine itself is dual-licensed under **MIT OR Apache-2.0** (matching Rust/Bevy best practice: MIT simplicity + Apache-2.0 explicit patent grant).

---

## 1. Technologies Explicitly **EXCLUDED** From Pora Engine Core

| Excluded Technology | License / Legal Risk | Open Replacement in Pora Engine |
|---|---|---|
| **NVIDIA RTX Kit (`RTXNTC`, `RTXNRC`, `RTXDI`, `RTXMG`, `RTXPT`)** | Proprietary NVIDIA SDK license (non-compete, redistribution restrictions, no training competing ML models) + patent-protected NTC hardware tether | **KTX2 + Basis Universal** (Apache-2.0) for textures; **AMD Brixelizer GI** (MIT) + **Radiance Cascades** (MIT) + clean-room Slang **ReSTIR DI/GI** for lighting; **Khronos Vulkan 1.4 / DXR 1.2 / Metal 4** standard ray tracing |
| **NVIDIA NRD (`ReBLUR`/`ReLAX`)** | Source-available under NVIDIA proprietary SDK terms | **AMD FidelityFX Denoisers** (MIT) + **Intel Open Image Denoise (OIDN)** (Apache-2.0) + clean-room Slang **SVGF** (MIT) |
| **NVIDIA DLSS / Streamline binaries** | Proprietary redistribution / EULA | **Optional external user-supplied plugin trait (`service Upscaler`)** — Pora Engine ships zero proprietary NVIDIA blobs; core ships **AMD FidelityFX SDK (MIT)**, **Apple MetalFX 4** (OS framework), and open **Slang TAAU** (MIT) |
| **Original Inria 3D Gaussian Splatting (`graphdeco-inria/gaussian-splatting`)** | **Non-commercial research license** (illegal in commercial games without paid Inria license!) | Clean-room **MIT/Apache-2.0** splat renderer compatible with **`gsplat`** (Nerfstudio, Apache-2.0 with patent grant) `.ply`/`.splat` formats |
| **OpenSplat / GPL/AGPL libs** | Viral AGPL/GPL copyleft incompatible with commercial closed-source games | Strictly permissive MIT / Apache-2.0 / BSD-3 / Zlib / MIT-0 dependencies only |
| **Leaked/Pulled Unofficial FSR 4 Drops** | Legal ambiguity around accidentally published repo snapshots | Use ONLY **official AMD GPUOpen FidelityFX SDK** MIT-licensed releases and documented signed runtime APIs |
| **Blood's `std.crypto`, `pkg/tls`, `pkg/quic`** | Explicitly unaudited pre-alpha in Blood 0.0.25 | Wrap audited native OS/C libraries (Apple Security / OpenSSL 3 / BCrypt / `msquic` MIT / Browser `WebTransport`) |

---

## 2. Approved Core Open-License Stack (Every Layer Audited)

| Engine Subsystem | Chosen Open Technology | License | Platforms Covered | Patent / Commercial Safety |
|---|---|---|---|---|
| **Core Language & Runtime** | **Blood `v0.0.25`** (`pkg/gpu`, `pkg/abi`, `pkg/ui`, `pkg/materials`, `pkg/audio`) | Permissive / Own | macOS, Linux, Windows, WASM32 | Clean LLVM/WASM native output |
| **Desktop & Mobile Graphics APIs** | **Apple Metal 4** (macOS/iOS), **Khronos Vulkan 1.4** (Linux/Win/Android), **Microsoft DirectX 12 + DXR 1.2 + Agility SDK** (Windows) | OS Framework / Apache-2.0 / MS Redistributable | Native all platforms | Industry standards; zero vendor lock-in |
| **Browser Graphics API** | **W3C WebGPU** + **WASM32 SIMD128** | W3C Open Web Standard | Chrome, Safari, Firefox, Edge | Zero install, zero licensing fees |
| **Single-Source Shader Compiler** | **Khronos Slang** (`shader-slang`) | **Apache-2.0** (with LLVM Exception) | Compiles to SPIR-V, DXIL, MSL, WGSL | Built-in Cooperative Matrix/Vector + Autodiff; Apache-2.0 patent grant |
| **Global Illumination (GI)** | **AMD GPUOpen FidelityFX Brixelizer GI** + **Radiance Cascades** + Clean-room Slang **ReSTIR DI/GI** + Hardware RT (`DXR 1.2` / `VK_KHR_ray_tracing` / Metal 4 RT) | **MIT** / Open Standards | All native tiers + Browser (Radiance Cascades / SW-BVH) | 100% open MIT GI scaling from WebGPU to RTX 50-series & Apple M5 |
| **Denoising & Upscaling** | **AMD FidelityFX SDK** (FSR / Denoisers / CACAO / SPD) + **Intel OIDN** + **Apple MetalFX 4** + Open **Slang TAAU & SVGF** | **MIT** / **Apache-2.0** / OS Framework | All platforms + WebGPU/WebNN | Commercial-safe, zero proprietary blobs bundled |
| **Texture Compression** | **Khronos KTX 2.0 + Basis Universal** -> GPU-native **BC7 / ASTC / ETC2** | **Apache-2.0** | Desktop, Mobile, WebGPU | Standard hardware block decode (`0.0 ms` shader cost, zero NTC patent risk) |
| **Meshlets & Virtualized Geometry** | **`meshoptimizer`** (`clusterlod` meshlets, vertex cache, quantization, simplification) | **MIT** | Native + WASM | Industry-standard MIT library |
| **3D Gaussian Splatting** | Clean-room **MIT/Apache-2.0** compute splat renderer (`gsplat` Apache-2.0 ecosystem format) | **MIT / Apache-2.0** | Metal, Vulkan, DX12, WebGPU | Strictly clean-room; avoids Inria non-commercial license |
| **Materials & Scene Interchange** | **ASWF OpenPBR / MaterialX** + **glTF 2.0 (`cgltf`)** + **OpenUSD** (authoring) | **Apache-2.0 / MIT** | Universal | Open industry standards |
| **Physics & Collision** | **Jolt Physics** + **`joltc`** C ABI (native + deterministic Emscripten WASM SIMD) | **MIT** | Win, Mac, Linux, WASM | AAA-proven, zero royalties |
| **Audio & Spatial Acoustics** | **`miniaudio`** + **Valve Steam Audio (`phonon.h`)** + Blood `pkg/audio` + Browser `AudioWorklet` | **MIT-0** + **Apache-2.0** | Win, Mac, Linux, WASM | Full ray-traced acoustics & HRTF, completely permissive |
| **AI 3D Asset Generation (Optional CLI)** | **Microsoft TRELLIS.2** (open weights) + Procedural **Blood SDF/CSG** | **MIT** | Local GPU / Build-time | Permissive MIT weights; zero runtime dependency |
| **UI / HUD & Visual QA** | **Blood `pkg/ui` / `BloodHeroUI`** + **`uidiff`** | **MIT** | Win, Mac, Linux, Browser | 100% owned open Blood ecosystem |
| **Multiplayer Transport** | **Browser `WebTransport` (HTTP/3 QUIC)** + Audited native **MsQuic** (MIT) / **quiche** (BSD-2) | **MIT / BSD-2** | Native + Browser unified server | Audited production crypto/QUIC |

---

## 3. Clean External Plugin Boundary for Optional Vendor Accelerators

If an end-user game studio chooses to integrate proprietary vendor accelerators (such as **NVIDIA Streamline / DLSS 4.5 / Reflex** or **Intel XeSS**) for their own commercial game release:
- Pora Engine provides a pure-MIT Blood **`service Upscaler`** and **`service NeuralAccel`** interface.
- End users drop the vendor SDK plugin into their own game project's `plugins/` folder under their own direct vendor agreement.
- **Pora Engine's repository and standard distribution never contain proprietary vendor code, SDKs, or restricted binaries.**
