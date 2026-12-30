# Rendering and engine technology research: validation of prior claims and technology bets

Research date: 2026-12-29/30. Scope: public web sources, plus read-only inspection of the three named docs, `LICENSING_AND_STACK.md` and backend file sizes. No engine code was run and no benchmark was reproduced.

**How to read the evidence labels**

- **[P]** primary source opened by me (vendor page, spec, repository file, release API).
- **[S]** seen only through search results or press coverage; the page itself was not opened.
- **[J]** my engineering judgement, not a sourced fact.
- **Unverified** means I looked and could not confirm it.

Performance figures from vendors are vendor claims unless stated otherwise.

---

## 1. Conclusions

1. **Keep the visibility-buffer direction, but replace the hand-written geometry cooker with meshoptimizer.** Its `clusterlod.h` (MIT) already builds the cluster LOD hierarchy the audit specifies from scratch.
2. **WebGPU has moved.** Chrome shipped 64-bit atomic min/max aimed at software rasterisation in December 2026, and bindless is in experimental preview. The audit's ban on 64-bit atomics should become a capability tier, with the 32-bit two-pass path as fallback.
3. **"NB-SVT / Intel TSNC class" is a mislabel.** TSNC is real, MIT and at 1.0, but it is Windows/D3D12-only, stores latents as BC1, and is a different algorithm. Its 18x figure is the low setting against uncompressed data.
4. **Do not make neural features the foundation.** Matrix acceleration is weeks old in retail DX12 and in the Vulkan multi-vendor extension. Use it for optional tiers.
5. **Use one RHI with capability tiers.** Keep the four platform targets, but do not allow renderer logic in four backends.
6. **The agent-first position is no longer unique.** UE 5.9 shipped on 10 December 2026 with MCP on by default, external coding agents, experimental web export, and an EULA that permits public source distribution.

---

## 2. Prior claims: corrections

| # | Claim in the docs | Finding | Status |
|---|---|---|---|
| 1 | UE 5.9 cited as the frontier | UE 5.9 did ship on 2026-12-10 [P1]. UE 5.8 (2026-06-17) [P2] was described as the last planned major UE5 release [S], so 5.9 is a change of plan. | Correct, needs dating |
| 2 | `Atomic<uint64_t>` "ILLEGAL in Core WGSL", "BANNED from core" | True for the core feature set. Outdated as a design rule: optional feature `atomic-vec2u-min-max` is in the spec and shipped in the Chrome 157-160 window, with visibility buffers named as the use case [P3][P4]. | Outdated |
| 3 | `SV_PrimitiveID` is a hard error on WebGPU | The optional `primitive-index` feature shipped in Chrome 142 [P3]. MDN data lists no Firefox or Safari support [P5]. The Slang error may still occur in the project's configuration; I did not test it. | Overstated |
| 4 | Two-pass 32-bit rasteriser is "bit-deterministic across all 4 GPUs" | The min/max operations are order-independent. That does not make interpolated depth identical across compilers and GPUs: floating-point contraction and hardware raster rules differ. Pass 2 also relies on recomputing exactly the same depth as pass 1. | Unsupported [J] |
| 5 | Intel TSNC: MIT, up to 18x, 50-73% smaller than BC7 | Licence correct (v1.0.0, 2026-12-03) [P6]. The baseline is a BC7+BC5+BC1 set, not BC7. High setting: 9.6x vs uncompressed, 2x vs BCn. Low: 18.06x and 3.76x. Intel states the comparison "does not establish equal visual quality" [P7]. | Misleading |
| 6 | NB-SVT is "Intel TSNC class" and upgrades seamlessly to matrix hardware | TSNC uses up to 4 latent textures, typically BC1, plus a three-layer MLP [P8]. NB-SVT packs a 4x4 tile into 16 bytes in `RGBA32UI`, which has no hardware filtering, so each filtered lookup needs several decodes. 8:1 is against RGBA8; against a typical 24-bit-per-texel BCn set it is about 3:1 [J]. | Wrong comparison |
| 7 | FSR 3.1/4 is MIT, "zero proprietary blobs" | Partly right. AMD's licence file lists both the FSR3 source and the signed DLLs under MIT terms. But FSR 4 requires "the signed binary distribution", and the repository contains no ML upscaler source [P9][P10]. It is an MIT-licensed blob, not open source. | Half right |
| 8 | "AMD FidelityFX Denoisers (MIT)" as an NRD replacement | The current ML denoiser is also a DLL, and it and Radiance Caching do not support Vulkan [P10]. SDK 1.1.4 (MIT, source) still contains the older denoiser and Brixelizer [P11]. Pin that version. | Needs a version pin |
| 9 | DX12 "Cooperative Vectors" in SM 6.9 | That preview API was superseded. The retail API is LinAlg Matrix in SM 6.10, Agility SDK 1.621, 2026-12-02 [P12][P13]. SM 6.9 retail (2026-02-26) carries SER, opacity micromaps and long vectors. | Wrong API and version |
| 10 | Vulkan cooperative vector available | `VK_NV_cooperative_vector` is vendor-only. `VK_EXT_cooperative_vector` appeared in Vulkan 1.4.370 on 2026-12-04 [P14]. Driver coverage unverified. | Newer than implied |
| 11 | DX12 "Work Graphs 1.1 Mesh Nodes" and `VK_AMDX_shader_enqueue` as a Wave 9 tier | Work graphs are retail since 1.613 (2024). Mesh nodes are listed only under a 2024 preview [P13]. The AMDX extension lives in Vulkan's beta header [P15]. I found no shipping game using mesh nodes. | Not a sound base |
| 12 | "MetalFX 4" | Apple's framework is called MetalFX; `MTL4FX` classes are its Metal 4 variants. In 2026 Apple redesigned the temporal upscaler to use the Neural Engine and M5 Pro/Max Neural Accelerators [P16]. | Wrong name |
| 13 | Screen-space radiance cascades "cannot see off-screen emitters", so replace with an online neural cache | The limitation is real. The conclusion does not follow: world-space, non-neural caches are proven in production-style code (Solari, GI-1.2), and a 2026 paper gives sparse world-space cascades [P17][P18][P19]. | Wrong conclusion [J] |
| 14 | `<= 64 KB/frame` geometry streaming with a 16 MiB pool and "0 pop-in" | At 60 fps the cap is about 3.9 MB/s, so filling the 16 MiB pool takes 256 frames, over 4 seconds. Ancestor fallback prevents holes, not visible loss of detail. | Contradictory [J] |
| 15 | About 16-24 PSOs for an entire game | Plausible for one material model. It conflicts with "agents can build any game" unless custom materials are data-driven or compiled into a declared, enumerable set. | Unrealistic as a law [J] |
| 16 | "Zero stutter" through offline shader compilation | Offline DXIL or SPIR-V still needs driver compilation. The Windows answer is Advanced Shader Delivery, which the docs do not mention. | Material omission |
| 17 | DXR massive geometry through "cluster-aligned BLAS refits" | DirectX now has clustered geometry and partitioned TLAS in preview (1.722, 2026-10-28). Clusters are capped at 256 triangles and 256 vertices, with no position-only refit [P20][S]. | Outdated |
| 18 | 8 storage buffers per stage as a design rule | Correct as the guaranteed minimum [P4]. Adapters can expose more, so tie this to the baseline tier. | Correct, too rigid |

Claims I checked and found correct: Slang, Jolt, joltc, meshoptimizer and Steam Audio licences; the NVIDIA RTX kits being under a proprietary licence; `VK_EXT_present_timing` existing.

---

## 3. Unreal Engine and target games

### 3.1 Unreal status

| Item | Status | Source |
|---|---|---|
| UE 5.9 | Released 2026-12-10 | [P1] |
| UE 5.8 | Released 2026-06-17 | [P2] |
| UE 6 | Early access targeted for about end of 2027; full release 12-18 months later | [S] [Epic](https://www.unrealengine.com/en-US/news/state-of-unreal-2026-top-news-from-the-show), [Lowyat](https://www.lowyat.net/2026/396170/unreal-engine-6-early-access-release-end-2027-full-release-by-mid-2029/) |
| UE 6 without Blueprints and the Actor framework | November 2026 report, contradicting June coverage | [S] [report](https://godisageek.com/2026/11/unreal-engine-6-blueprints-ai/) |
| Licence | From 5.9, source and modified versions may be distributed publicly under the EULA. Royalty still reported as 5% above $1M. Not a permissive licence. | [P1], [S] [Epic](https://www.unrealengine.com/news/whats-changing-in-the-unreal-engine-eula-with-5-9) |

**Rendering systems now**

- **MegaLights:** production-ready in 5.8, aimed at 60 fps on current consoles [P2]. In 5.9, sampling is about 10-15% faster and Global SDF tracing was removed because it "doesn't have enough resolution to cast proper shadows" [P21]. That is a warning for this project's SDF fallback.
- **Lumen:** Lumen Lite (5.8) is claimed to be up to twice as fast as Lumen High [P2]. 5.9 adds `LumenWorldCache`, fully GPU-driven, and removes an older GPU-driven path because of readback delay [P21]. Press describes it as experimental [S].
- **Nanite:** 5.9 splits culling into multiple passes and adapts traversal fan-out for large scenes [P21].
- **Virtual shadow maps:** 5.9 adds a cheaper filter, reduced-resolution projection and optional async projection [P21]. Continued tuning suggests cost is still a concern [J].
- **Substrate:** still has active compatibility paths in 5.9. I did not confirm its exact status label.
- **Foliage:** 5.8 adds a procedural vegetation editor with Nanite-ready output [P2]; 5.9 adds force-based physics for foliage [P21].
- **Gaussian splats:** experimental in 5.9, with PLY/SPZ import, cluster culling and dynamic LOD [P1].
- **Web:** experimental in 5.9. "Nanite, virtual shadow maps and hardware ray tracing aren't supported"; the heap is capped at 4 GB by default [P21]. This is the clearest opening for a web-capable competitor.
- **PSO precaching:** reported gaps are global graphics shaders (as of 5.5), some light-function materials, and some geometry types [S] ([Epic docs](https://dev.epicgames.com/documentation/en-us/unreal-engine/pso-precaching-for-unreal-engine), [forum](https://forums.unrealengine.com/t/pso-precaching-hitches/2674115)). A UE 5.7.3 developer reported 200-300 ms late-PSO hitches [S] ([thread](https://forums.unrealengine.com/t/ue-5-7-3-d3d12-sm6-pso-cache-pipeline-compute-pso-bundling-and-late-pso-hitches-on-pc/2745197)).

### 3.2 Gears of War: E-Day

- First shipping title with MegaLights, plus optional NVIDIA RTX Mega Geometry. Mega Geometry cost about 10% in Tom's Hardware testing and is offered only on cards with 12 GB or more [P22].
- Series X runs at roughly 900-1000p internal in its 60 fps mode, using TSR [S] ([report](https://twistedvoxel.com/gears-of-war-e-day-60-fps/)). The target look is therefore a reconstructed image, not native 4K.
- It is unusually CPU-heavy: 80-90% utilisation, with a plateau around 150 fps. Reviewers suspect asset streaming [P23].
- Shaders precompile at first launch. One tester saw no compilation stutter but a few traversal stutters [S] ([DSOGaming](https://dsogaming.com/pc-performance-analyses/gears-of-war-e-day-benchmarks-pc-performance-analysis)). Compilation can be solved by process; streaming remains the harder problem [J].

### 3.3 Path of Exile 2 and Diablo IV

- **PoE2:** Alexander Sannikov of Grinding Gear Games introduced Radiance Cascades. Secondary sources say PoE2 uses a screen-space form, which suits its fixed top-down camera [S] ([80.lv](https://80.lv/articles/radiance-cascades-new-approach-to-calculating-global-illumination)). I found no official written confirmation of the shipped implementation. The paper repository is MIT ([repo](https://github.com/Raikiri/RadianceCascadesPaper)) [P].
- PoE2 was still fixing shader load time and driver crashes in July 2026 [S] ([PCGamesN](https://www.pcgamesn.com/path-of-exile-2/patch-shader-cache-device-removed-bug-fixed)).
- **Diablo IV:** Blizzard describes physically based materials, lit volumetric air, and custom shadows [S] ([Blizzard](https://news.blizzard.com/en-us/article/23964183/iv)). Ray-traced shadows and reflections arrived in March 2024 [S] ([Blizzard](https://news.blizzard.com/en-us/article/24077218/)). I found no conference talk detailing the renderer.
- **Implication [J]:** the isometric targets need art direction, lighting, volumetrics and effects much more than virtualised geometry. They are the realistic first visual target. E-Day parity is not a small-team outcome in 3-12 months, mainly because of content.

---

## 4. Frontier techniques

"Fit" is my judgement for a small team using agents over 3-12 months.

| Technique | State and date | Licence | Fit |
|---|---|---|---|
| **Intel TSNC** | v1.0.0, 2026-12-03. D3D12; builds only on Windows. LinAlg or plain-arithmetic decode [P6][P7]. | MIT | Good for install/load-time transcode to BCn; experimental for per-sample decode |
| **NVIDIA RTXNTC** | v0.10.1 beta, 2026-11-04. Reports about 5 bits/texel for sets at 40-50 dB [P24]. | NVIDIA RTX SDKs | Do not adopt in core |
| **DX12 LinAlg** | Retail 2026-12-02. RTX, RX 9000, Arc B and recent Core; NVIDIA and Intel need developer or beta drivers [P12]. | OS API | Optional tier |
| **Vulkan cooperative vector** | EXT, 2026-12-04 [P14]. | Khronos | Optional; drivers unverified |
| **Metal tensors** | Quantised formats added in 2026; M5 Neural Accelerators [P16]. | OS API | Optional tier |
| **WebGPU subgroup matrix** | Draft proposal only [P25]. | W3C | Not yet |
| **Neural materials** | NVIDIA RTXNS v1.6.0 has examples, but still uses preview DX12 and the NV Vulkan extension [P26]. | NVIDIA RTX SDKs | Learn from it; write own small networks |
| **Neural radiance cache** | AMD's is a technical preview, DX12-only DLL [P10]. | MIT binary | Research only |
| **ReSTIR PT Enhanced** | May 2026, best paper at I3D; authors report 2-3x faster [P27]. No code linked. | Paper only | High-end tier later |
| **World-space cache GI** | Bevy Solari, runs on Metal since 0.20 [P17][P28]. GI-1.2 in Capsaicin v1.3, DX12 only [P18]. | MIT/Apache-2.0; MIT | **Best GI bet** |
| **Split Radiance Cascades** | arXiv, July 2026: sparse world-space probes in a hash map [P19]. | Paper only | Prototype as a noise-free diffuse tier |
| **Mesh shaders** | Mature on DX12, Vulkan and Metal. No WebGPU proposal in the spec repository [P25]. | API | Adopt where profiling shows a gain |
| **Work graphs** | Base retail; mesh nodes preview [P13]. | API | Defer |
| **Clustered geometry, PTLAS** | DX12 preview 2026-10-28; Qualcomm in 2027 [P20]. Vulkan has only NV versions [P15]. No Metal equivalent found. | API | Prepare the data format now, implement later |
| **RTX hair** | RTXCR v1.4.1. Swept spheres exist in Vulkan only as an NV extension [P15]. Metal has curve primitives [S]. | NVIDIA RTX SDKs | Use cards or compute strands |
| **Gaussian splats** | `KHR_gaussian_splatting` is listed as ratified [P29]. gsplat is Apache-2.0; Spark and SuperSplat are MIT [P]. | Permissive | Backgrounds and capture; not the core asset type |
| **Relightable splats** | Active 2026 research. I found no mature permissive library. | Mixed | Research only |
| **DLSS 5** | Real. Launched with NBA 2K27 on RTX 50 in September 2026. One test measured a 65% performance drop on an RTX 5080 at 4K [S] ([TweakTown](https://www.tweaktown.com/rss/click/articles/11596/?c=reviews), [Tom's Hardware](https://www.tomshardware.com/video-games/pc-gaming/we-tested-dlss-5-in-nba-2k27-with-every-rtx-50-series-gpu-first-official-release-comes-with-a-big-performance-hit-but-almost-every-blackwell-card-can-run-it-at-1080p)). | Proprietary | User plug-in only |
| **FSR "Redstone" 2.4** | 2026-10-28. ML upscaling 4.1.2 and frame generation on DX12 and Vulkan [P10]. | MIT text; ML parts binary-only | Optional plug-in; port FSR3 source for the open path |
| **MetalFX** | Neural temporal upscaler, 2026 [P16]. | OS framework | Adopt on Mac |
| **Arm NSS** | Weights published under Arm's own community licence [S] ([model card](https://huggingface.co/Arm/neural-super-sampling)). | Not OSI | Avoid in core; training tool is Apache-2.0 |

Two further points:

- **ORCA**, an online radiance cache from EA SEED, was presented at SIGGRAPH 2026 [P30]. It is another sign that caches are the practical route to affordable path tracing.
- **Frame generation** raises presented frame rate without lowering input latency [J]. It must not count towards CPU or latency targets.

---

## 5. WebGPU, December 2026

### 5.1 Availability

| Browser | Status |
|---|---|
| Chrome and Edge | Windows, macOS and ChromeOS since 113. Android 12+ on Arm, Qualcomm and Intel since 121. Linux on Intel Gen12+ since 144 and NVIDIA/Wayland since 147. Windows on Arm64 behind a flag [P31]. |
| Safari | On by default in the 26 releases of macOS, iOS, iPadOS and visionOS [P31]. |
| Firefox | Windows 141; Apple silicon Macs 145/147. Not Linux, Intel Mac or stable Android, per MDN data [P5][P31]. |

### 5.2 Features

| Feature | Chrome | Safari | Firefox |
|---|---|---|---|
| Subgroups | Yes | 27.3 (2026-12-14) [P32] | Not listed |
| Timestamp queries | Yes | 26 | Not listed |
| 16-bit floats | Yes | 26 | Not listed |
| BC textures | Yes | Not listed | Not listed |
| 64-bit atomic min/max | 157-160 window | Not found | Not found |
| Bindless | Experimental, textures first [P33] | Not found | Not found |
| Mesh shaders, ray queries | No proposal in the spec repository | Same | Same |

"Not listed" means MDN compatibility data records no support [P5]. Test on real devices, because that data can lag.

**Guaranteed minimum limits [P4]:** 256 MiB buffer, 128 MiB storage binding, 8 storage buffers and 16 sampled textures per stage, 16 KiB workgroup memory, 256 array layers. The portable WebAssembly heap is 4 GB; Memory64 support in stable Safari is unverified.

### 5.3 Realistic ceiling [J]

- **Achievable:** Diablo IV or PoE2-style isometric scenes with clustered lighting, screen-space cascades, temporal upscaling, compute particles, volumetrics and moderate cluster LOD. Excellent 2D and pixel art.
- **Possible on desktop Chrome:** a compute-rasterised visibility buffer. An MIT demo exists, though it lacks streaming and compression [S] ([repo](https://github.com/Scthe/nanite-webgpu)).
- **Not realistic:** E-Day-class ray-traced lighting, because there is no hardware ray tracing.
- **Texture rule:** ship KTX2/Basis and transcode per device. A BC-only or `RGBA32UI`-only format is a poor web baseline.

---

## 6. Stutter, loading and CPU limits

### 6.1 Pipelines

| Platform | Recommendation | Evidence |
|---|---|---|
| Windows | Produce a state object database at build time and integrate Advanced Shader Delivery. | Since 2026-10-21 it covers AMD, Intel, NVIDIA and Qualcomm on Windows 11 24H2+. Microsoft Store and Xbox app only so far; Steam and Epic are announced as "soon" [P34]. |
| Windows, other stores | Compile the full declared set at first launch and cache it. | Needed until Steam delivery is live. |
| Vulkan | Pipeline binaries and caches first; shader objects as an option. Move to descriptor heaps when coverage allows. | `VK_KHR_pipeline_binary`, `VK_EXT_shader_object` and `VK_EXT_descriptor_heap` exist [P15]. A KHR descriptor heap was targeted for end of 2026 and is not in the current headers. |
| Metal | Harvest pipelines, build archives offline and look them up at run time, with a compile fallback. | `MTL4Archive` stores IR, GPU-specific binaries, or both [S] ([Apple](https://developer.apple.com/documentation/metal/mtl4archive.md)). GPU-specific binaries can be invalidated by OS or GPU changes [J]. |
| WebGPU | Few pipelines, async creation, warm-up behind loading. | No portable binary cache in the spec that I know of [J]. |

**The rule should be "every pipeline is enumerable at build time", not "about 20 pipelines" [J].** Agents may add materials, but the build must list every resulting permutation. A runtime miss should use a fallback material and fail CI.

### 6.2 CPU and streaming

- Drive culling, LOD and draw generation on the GPU. Keep per-object CPU work proportional to changes, not object count.
- E-Day shows that decompression and streaming can saturate a modern CPU even with GPU-driven geometry. Budget CPU time for streaming, not only bytes.
- DirectStorage 1.4 adds Zstandard with CPU or GPU decompression, and left preview on 2026-12-01 [S] ([Microsoft, March](https://devblogs.microsoft.com/directx/directstorage-1-4-release-adds-support-for-zstandard/), [press, December](https://hwbusters.com/news/directstorage-1-4-leaves-preview-with-zstd-and-gacl-can-cut-texture-size-by-up-to-half/)). The Microsoft repository is samples under MIT [P]; I did not check the runtime's redistribution terms.
- Prefer Zstandard as the single pack codec, with LZ4 for hot data. Metal's IO queue does not decode Zstandard as far as I know (unverified), so Mac may need CPU decoding.
- Replace the fixed 64 KB per frame with a measured time budget, and size the pool per tier.

### 6.3 Frame pacing [J]

Gate CI on frame-time percentiles, worst frame, pipeline misses, late pages and input latency, with a cold cache and a fast camera path. Average fps hides all of these.

---

## 7. Building blocks

Repository data read through the GitHub API on 2026-12-29/30 [P]. "Saves" is judgement.

| Component | Version, date | Licence | Verdict and what it saves |
|---|---|---|---|
| [meshoptimizer](https://github.com/zeux/meshoptimizer) | v1.3, 2026-09-25 | MIT | **Adopt.** Cluster LOD, partitioning, simplification, compression, opacity maps, experimental voxel remeshing for foliage and proxies |
| [Slang](https://github.com/shader-slang/slang) | v2026.24.2, 2026-12-18 | Apache-2.0 + LLVM exception | **Keep.** One shader source |
| [slang-rhi](https://github.com/shader-slang/slang-rhi) | No releases | Apache-2.0 + LLVM exception | **Evaluate.** API "free to change" [P35] |
| [NVRHI](https://github.com/NVIDIA-RTX/NVRHI) | No releases | MIT | Reference. DX12 and Vulkan only |
| [wgpu](https://github.com/gfx-rs/wgpu) | v31.0.1, 2026-12-05 | MIT/Apache-2.0 | Fallback option. Native mesh shaders; experimental ray-tracing pipelines [P36] |
| [Dawn](https://github.com/google/dawn) | Rolling | BSD-3 style | Use for native WebGPU testing |
| [SDL3](https://github.com/libsdl-org/SDL) | 3.4.22, 2026-12-01 | Zlib | **Adopt** for windows, input and gamepads. SDL_GPU has a WebGPU backend in its main branch, but is not a frontier renderer base |
| [Jolt](https://github.com/jrouwe/JoltPhysics) | v5.7.0, 2026-11-14 | MIT | **Keep** |
| [Box2D](https://github.com/erincatto/box2d) | v3.2.0, 2026-10-19 | MIT | **Adopt** for 2D |
| [Box3D](https://github.com/erincatto/box3d) | v0.1.0, 2026-06-30 | MIT | Watch. C17 and cross-platform determinism fit well, but it is young |
| [Recast/Detour](https://github.com/recastnavigation/recastnavigation) | v1.6.0, 2023; active | Zlib | **Adopt** |
| [miniaudio](https://github.com/mackron/miniaudio) | 0.11.26, 2026-10-31 | Public domain or MIT-0 | **Keep** |
| [Steam Audio](https://github.com/ValveSoftware/steam-audio) | v4.8.1, 2026-02-11 | Apache-2.0 | **Adopt** instead of writing ray acoustics |
| [ozz-animation](https://github.com/guillaumeblanc/ozz-animation) | 0.17.0, 2026-08-01 | MIT | **Adopt or mine** for sampling, blending and IK |
| [ACL](https://github.com/nfrechette/acl) | v2.2.0, 2026-12-10 | MIT | **Adopt** for animation compression |
| [KTX-Software](https://github.com/KhronosGroup/KTX-Software) | v4.4.2, 2025-10-04 | Mostly Apache-2.0; audit files | **Adopt** as offline tool |
| [Basis Universal](https://github.com/BinomialLLC/basis_universal) | v2_50, 2026-08-03 | Apache-2.0 | **Adopt** for the universal texture path |
| [Capsaicin](https://github.com/GPUOpen-LibrariesAndSDKs/Capsaicin) | v1.3, 2025-11-20 | MIT | Port ideas from GI-1.2 |
| [FidelityFX SDK 1.1.4](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/tree/v1.1.4) | 1.1.4 | MIT | Port FSR3, SPD, denoiser; Brixelizer only if SDF is needed |
| [Bevy](https://github.com/bevyengine/bevy) | v0.20.1, 2026-10-28 | MIT/Apache-2.0 | Study Solari and the meshlet renderer |
| [OIDN](https://github.com/RenderKit/oidn) | v2.5.1, 2026-08-18 | Apache-2.0 | Offline reference images |

- **WARP is now redistributable** with Windows applications ([Microsoft](https://devblogs.microsoft.com/directx/warp-is-now-redistributable-with-your-windows-applications), title only) [P].
- **spark.js is not permissive:** its shaders are free only below $100,000 lifetime revenue [P].
- **kajiya** is archived.
- **C++ dependencies** need C shims for Blood. meshoptimizer, Box2D and miniaudio already expose C-friendly APIs, and Jolt is used through joltc.

---

## 8. Four backends or one RHI?

**Judgement: hand-writing four thin backends is defensible. Hand-writing four renderers is not.**

The four backend files total about 18,100 lines (`pora_metal.m` 4,064; `pora_vulkan.c` 5,232; `pora_dx12.c` 4,128; `pora_webgpu.js` 4,688). The audit itself describes the same culling and draw logic repeated in each. Every feature then costs four implementations and four debugging passes.

| Option | For | Against |
|---|---|---|
| **Own thin RHI, four implementations** | Reaches LinAlg, clustered geometry, MetalFX and shader delivery without waiting | Requires discipline and conformance tests |
| slang-rhi | Covers all four targets; clusters and coopvec on DX12 and Vulkan | On Metal: no mesh draws, ray-tracing pipelines, descriptor handles or placement heaps. Unstable API [P35] |
| wgpu | Broadest maintained cross-platform base | Rust boundary; lags vendor features |
| Dawn everywhere | One API | Caps native at WebGPU level |
| Vulkan on Mac through KosmicKrisp | Vulkan 1.4 conformant; Khronos recommends it on macOS 26+ [P37] | The driver source I inspected advertises no mesh-shader or ray-query support, and reports 64-bit buffer atomics as false. MetalFX would need interop |

**Recommended shape**

1. One RHI contract, one render graph and one Slang shader set. Backends contain no pass logic.
2. A conformance suite per RHI feature on every backend.
3. A time-boxed trial of slang-rhi for DX12 and Vulkan. Keep the custom Metal path either way.
4. Capability tiers, not platform branches:

| Tier | Requires | Renderer |
|---|---|---|
| **T0 Portable** | Core WebGPU limits | Forward+ or simple visibility buffer, screen-space cascades, own TSR, Basis textures, all 2D |
| **T1 GPU-driven** | Bindless, subgroups, 64-bit min/max or two-pass fallback | Cluster LOD, page streaming, virtual shadows |
| **T2 Ray traced** | Ray queries | Many-light sampling, world-space cache GI, vendor upscaler |
| **T3 Frontier** | LinAlg/tensors, clustered geometry, SER | Neural textures and materials, ReSTIR PT |

Exact visual parity should be required only within a tier, using a perceptual tolerance. Demanding `boxes=[]` across all backends pushes every platform down to T0 [J].

---

## 9. Ranked technology bets

Ranked by impact, risk and licence together [J].

| # | Bet | Impact | Risk | Licence |
|---|---|---|---|---|
| 1 | meshoptimizer cluster LOD feeding one visibility-buffer renderer, with 64-bit atomics where present | Very high | Low-medium | MIT |
| 2 | One RHI with tiers, bindless and a render graph | Very high | Medium | Own |
| 3 | Enumerable pipelines, Advanced Shader Delivery, Metal archives and CI frame-time gates | High | Low | OS APIs |
| 4 | World-space radiance cache GI, using Solari and GI-1.2 as references | Very high | Medium | MIT/Apache-2.0 |
| 5 | Stochastic many-light direct lighting with ray-traced visibility, extending the existing ReSTIR DI | High | Medium | Own; avoid RTXDI code |
| 6 | Upscaler service: MetalFX, ported FSR3 source, own TSR for web, optional FSR 4 and DLSS plug-ins | High | Low-medium | OS/MIT/proprietary plug-ins |
| 7 | KTX2/Basis baseline plus TSNC transcode at install or load | Medium-high | Low-medium | Apache-2.0/MIT |
| 8 | Clustered ray-tracing geometry and small neural materials as T3 experiments | High later | High | OS APIs/own |

### Adopt, build, drop

- **Adopt:** meshoptimizer, Basis/KTX2, ACL, ozz-animation, Box2D, Recast, SDL3 (platform layer), Steam Audio, FSR3 source, MetalFX, TSNC (offline). Keep Slang, Jolt and miniaudio.
- **Build:** the RHI contract and tiers, render graph, GPU-driven renderer, streaming scheduler, GI cache in Slang, web renderer, and agent-facing tooling and frame-time gates. The last two are where a small engine can differ.
- **Drop:** the from-scratch QEM cooker, NB-SVT as the only final format, the fixed 64 KB/frame budget, cross-GPU bit-exact claims, and in-house ray acoustics.
- **Defer:** work graphs, AMDX enqueue, online neural radiance cache, relightable splats, strand hair, and generative enhancement.

### Suggested order

1. Consolidate the RHI, make pipelines enumerable, and gate frame times.
2. Switch the cooker to meshoptimizer; compare against the existing cooker on crack tests and error before deleting it.
3. Ship one polished isometric scene on T0 and T1. This tests the web story against UE 5.9's gaps.
4. Add T2 lighting.
5. Start T3 only when T2 holds its frame-time budget.

---

## 10. Risks to raise now

- **Policy conflict:** the "never fall back" rule contradicts shipping on browsers and older GPUs. Tiers are not legacy shims; the rule should say so.
- **Licence:** optional DLLs, including MIT-licensed AMD ones, conflict with the "zero proprietary blobs" wording. Decide whether binary-only MIT components are allowed. Do not copy code from the RTX repositories.
- **Patents:** a permissive or clean-room licence does not clear patents. At least one US patent covers real-time neural radiance caching for path tracing ([US 11610360](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11610360), seen in search only). The docs' "commercial and patent clearance" column needs legal review.
- **API age:** LinAlg, the EXT cooperative vector and clustered geometry are weeks old or in preview.

---

## 11. Not verified

- Epic's news, EULA and tech-blog pages returned 403. Those facts come from forum posts, release notes or search results.
- UE 5.8's full release notes did not load, so I give no complete list of feature status labels.
- Digital Foundry's E-Day analysis was read only through secondary reports.
- Metal support for clustered or partitioned acceleration structures: none found, which is not proof of absence.
- Driver coverage for `VK_EXT_cooperative_vector`; Safari and Firefox plans for bindless and 64-bit atomics.
- Steam support for Advanced Shader Delivery is announced, not confirmed live.
- DLSS 5's current game count.
- The project's own performance figures (for example 647 fps) were not checked.

---

## 12. Primary sources opened

- [P1] [UE 5.9 release post](https://forums.unrealengine.com/t/unreal-engine-5-9-released/2880274), 2026-12-10
- [P2] [UE 5.8 release post](https://forums.unrealengine.com/t/unreal-engine-5-8-released/2729274), 2026-06-17
- [P3] [New in WebGPU, Chrome 157-160](https://developer.chrome.com/blog/new-in-webgpu-157-160), 2026-12-15
- [P4] [WebGPU specification](https://gpuweb.github.io/gpuweb/), editor's draft
- [P5] [MDN compatibility data](https://github.com/mdn/browser-compat-data/blob/main/api/GPUSupportedFeatures.json)
- [P6] [intel/tsnc](https://github.com/intel/tsnc); [Intel TSNC page](https://www.intel.com/content/www/us/en/developer/topic-technology/gamedev/tsnc.html)
- [P7] [TSNC performance notes](https://github.com/intel/tsnc/blob/main/docs/programming_guide/what/performance.md)
- [P8] [TSNC asset integration](https://github.com/intel/tsnc/blob/main/docs/programming_guide/asset_integration.md)
- [P9] [AMD FSR SDK licence file](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/main/Kits/FidelityFX/docs/license.md)
- [P10] [AMD FSR SDK 2.4.0](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/releases/tag/v2.4.0), 2026-10-28
- [P11] [FidelityFX SDK 1.1.4](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/tree/v1.1.4)
- [P12] [Agility SDK 1.621 and SM 6.10](https://devblogs.microsoft.com/directx/agility-sdk-1-621-retail-and-shader-model-6-10), 2026-12-02
- [P13] [Agility SDK version list](https://devblogs.microsoft.com/directx/directx12agility)
- [P14] [Vulkan change log](https://github.com/KhronosGroup/Vulkan-Docs/blob/main/ChangeLog.adoc)
- [P15] [Vulkan headers](https://github.com/KhronosGroup/Vulkan-Headers/tree/main/include/vulkan)
- [P16] [WWDC26 Metal guide](https://developer.apple.com/wwdc26/guides/metal/)
- [P17] [Solari in Bevy 0.19](https://jms55.github.io/posts/2026-04-12-solari-bevy-0-19), 2026-04-12
- [P18] [Capsaicin](https://github.com/GPUOpen-LibrariesAndSDKs/Capsaicin)
- [P19] [Split Radiance Cascades](https://arxiv.org/abs/2607.20384)
- [P20] [DXR clustered geometry and PTLAS preview](https://devblogs.microsoft.com/directx/clas-ptlas-preview/), 2026-10-28
- [P21] [UE 5.9 release notes](https://dev.epicgames.com/documentation/en-us/unreal-engine/unreal-engine-5-9-release-notes)
- [P22] [E-Day GPU test](https://www.tomshardware.com/video-games/pc-gaming/gears-of-war-e-day-pc-graphics-performance-tested-43-gpus-take-us-back-to-the-start-of-an-iconic-saga)
- [P23] [E-Day CPU test](https://www.tomshardware.com/pc-components/cpus/gears-of-war-e-day-is-an-uncharacteristically-cpu-heavy-unreal-engine-5-game-benchmarking-25-cpus-from-intel-and-amd-and-investigating-low-core-mode)
- [P24] [RTXNTC](https://github.com/NVIDIA-RTX/RTXNTC)
- [P25] [WebGPU proposals](https://github.com/gpuweb/gpuweb/tree/main/proposals)
- [P26] [RTXNS](https://github.com/NVIDIA-RTX/RTXNS)
- [P27] [ReSTIR PT Enhanced](https://research.nvidia.com/labs/rtr/publication/lin2026restirptenhanced/)
- [P28] [Bevy 0.20](https://bevy.org/news/bevy-0-20/)
- [P29] [glTF extension registry](https://github.com/KhronosGroup/glTF/blob/main/extensions/README.md)
- [P30] [SIGGRAPH 2026 Advances course](https://advances.realtimerendering.com/s2026/index.html)
- [P31] [WebGPU implementation status](https://github.com/gpuweb/gpuweb/wiki/Implementation-Status)
- [P32] [Safari 27.3 release notes](https://developer.apple.com/documentation/safari-release-notes/safari-27_3-release-notes)
- [P33] [Bindless textures in WebGPU](https://toji.dev/2026/10/06/webgpu-bindless.html), 2026-10-06
- [P34] [Advanced Shader Delivery availability](https://devblogs.microsoft.com/directx/advanced-shader-delivery-is-available-now-across-hardware), 2026-10-21
- [P35] [slang-rhi API status](https://github.com/shader-slang/slang-rhi/blob/main/docs/api.md)
- [P36] [wgpu change log](https://github.com/gfx-rs/wgpu/blob/trunk/CHANGELOG.md)
- [P37] [Khronos on KosmicKrisp](https://khronos.org/blog/from-portability-to-conformance-a-new-chapter-for-layered-vulkan-on-apple)
