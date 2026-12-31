# Pora Engine: renderer and asset pipeline audit

Clone audited: `clone-render`. Paths below are relative to it.
Machine: Apple M5 Pro, Metal backend, prebuilt `out/pora`. No source files were changed.

Every statement is tagged by section: **RAN** (measured or seen in a render) or **READ** (from code only).
Vulkan, DX12 and WebGPU were only read, never run. The live window (`pora play`) was not run, because foreground windows were not allowed.

## 1. Verdict

A real GPU-driven visibility-buffer renderer with a real QEM cluster DAG, wrapped around one fixed ARPG scene.
Several headline features are something simpler under a bigger name, and ReSTIR does not run in the shipping path.
The largest obstacle to "any game" is not a missing effect. It is that meshes, materials, biomes and shading rules are hardcoded in engine shaders, and imported content cannot get through intact.

## 2. RAN

### 2.1 GPU time, and the 12 ms vs 4 ms discrepancy (resolved)

`pora perf 30 1920 1080 beauty metal`, same binary, same scene:

| Condition | GPU p50 | avg | PBR | GI/AO | RT |
|---|---|---|---|---|---|
| Baseline (3 runs) | 11.83-11.91 ms | 11.2-12.2 | 6.2-6.9 ms | 1.55-1.62 | 1.15-1.60 |
| Tiny keep-alive compute, 64 threads, GPU 34% busy | **4.17 ms** | 4.53 | 2.06 | 0.48 | 0.31 |
| Keep-alive 2,048 threads | 6.18 ms | 6.79 | 3.61 | 0.55 | 0.46 |
| Keep-alive 16,384 threads | 6.16 ms | 6.83 | 3.61 | 0.43 | 0.42 |
| Two `perf` processes at once | 16.1-16.5 ms | 16.1 | 7.3-8.4 | 1.9-2.4 | 1.5 |

Adding work made the frame almost 3x faster. The offscreen path submits one frame, waits, then spends about 80 ms on the CPU, so the GPU is mostly idle and appears to drop its clock. That explanation is inferred from the timings; GPU frequency was not read directly.
- About 4 ms is the fair figure for continuous rendering. It agrees with the gate, which reads `avg_gpu_us` from the live window (`scripts/verify_all.sh:200`, 960x540 points, 1080p on Retina).
- About 12 ms is a measurement artefact of `render`, `perf` and `sequence`. Those commands should not be used for performance claims as they stand.
- All other GPU times in this report are offscreen, so treat them as inflated by up to about 3x. Compare them with each other only roughly.
- The 78-89 ms "CPU p50" from `perf` includes PNG readback and encoding (`pora_metal.m`, `pora_metal_render_png`). It is not engine CPU cost.

4K `perf`: 22.5 ms p50, 29.1 p99 (cold-clock figure; no keep-alive run was done at 4K). Reported VRAM 344.7 MB, against 113.8 MB at 1080p.

### 2.2 How small the test scene is

Single 1080p frames, 90 ticks:

| Biome | Instances + PCG | Lights | Triangles drawn | Visible clusters | GPU (cold) |
|---|---|---|---|---|---|
| ashen_highlands | 259 + 242 | 17 | 42,064 | 932 | 51.8 ms (first frame) |
| sunken_mire | 235 + 265 | 39 | 35,723 | 768 | 17.3 ms |
| obsidian_catacombs | 168 + 159 | 45 | 48,440 | 986 | 16.1 ms |

All material textures together: 513 KiB. The 4 ms figure is therefore for about 40k triangles and half a megabyte of textures. It says little about AAA content.

### 2.3 glTF import (files generated for this audit)

| Input | Import | Clusters | Render with `--asset-pack` |
|---|---|---|---|
| 3 meshes, 3 materials, 1024px texture, skin, animation | 1.3 s, ok; `mesh_count:1` | 327 | Works, content mangled (below) |
| 100,352 tris | 1.85 s, 7.5 MB | 3,645 | 140,766 tris drawn |
| 1,008,200 tris | 10.3 s, 862 MB RSS, 81.6 MB | 39,805 | 26.3 ms cold, 9,243 visible clusters, 516,802 tris; **shadow pass 12.7 ms** against 0.8-1.3 |
| 4,032,800 tris | ok:true, no warning, 330 MB | 165,070 | **Fails**: exceeds 256 MiB per-entry cap |

Seen in the renders (`scratchpad/r/p_multi.png`, `p_big1m.png`):
- The import replaces the scene's shrine pillar. My spheres became stretched ellipsoids.
- The imported checker texture also **repainted the boulders**, and subtly changed enemy heads, because they share material slot 4.
- Three materials became one. The skin and animation had no visible effect.
- The texture shows heavy moire, consistent with no mipmaps.

### 2.4 False-success bug in `pora perf`

`pora perf ... --asset-pack /nope.ppak` returns `ok:true` and echoes the path. Results match the run with no pack (689 clusters).
`run_perf_report_json_v10` (`packages/pora_cli/agent_tools.blood:629`) only prints the argument and never loads the pack. Any performance claim for imported assets made with this command is invalid.
`vram_used_kb` also stayed at 113,814 for every pack, so it does not count geometry.

### 2.5 Not tested by running

Thousands of instances, exceeding any instance/light cap, and non-Metal backends.

## 3. READ: feature by feature

| Claim | Verdict | What the code does | Generalises? |
|---|---|---|---|
| Nanite-class geometry | REAL core, SIMPLIFIED system | QEM DAG with grouped, locked-edge simplification (`packages/pora_assets/nanite_qem.blood`); monotone error cut, SW/HW raster. Flat loop over instances x max clusters of any mesh (`shaders/nanite_cull.slang`), no hierarchy | Partly |
| Nanite streaming/pages | MISLABELLED | Whole DAG uploaded (`pora_metal.m:3416`). "Page pool" is RNG-placed prop data (`packages/pora_world/nanite_page_pool.blood:314-378`) | No |
| NB-SVT neural textures | MISLABELLED | BC1-like: two RGB565 endpoints and 2-bit weights per 4x4 (`shaders/pora_common.slang:686`). The "MLP" is a clamped sine, and its weights are zero for imports (`nb_svt.blood:1348`). 16 materials of 256x128 | No |
| Texture filtering | ABSENT in main path | Nearest texel; no bilinear, mips or anisotropy (`shaders/nanite_shade.slang:142`) | Blocks any textured game |
| Virtual texturing feedback | ABSENT in main path | Legacy forward path only | No |
| ReSTIR DI | STUB in shipping path | Runs only if `!is_esports && !use_nanite` (`pora_metal.m:2611`). Flag still reports on; measured pass time is 0 | No |
| 1024 MegaLights | MISLABELLED | Shades every Nth light, about 12 of them, brightened N times (`nanite_shade.slang:1217-1220`). Same subset for all pixels, no tile culling, no local shadows | No |
| Radiance Cascades GI | MISLABELLED | Half-res screen-space taps plus analytic sun/sky terms and unshadowed lights (`shaders/radiance_cascades_gi.slang`). No cascades or world probes | Weak |
| NRC, SVGF | ABSENT | Only a 3x3 bilateral blur | n/a |
| Hardware RT | REAL, SIMPLIFIED | Real BLAS/TLAS and ray queries. Half-res, one hard sun shadow ray and one mirror ray; hits use flat instance colour, not textures. Skinned meshes appear to trace in bind pose | Partly |
| VSM | MISLABELLED | One 2048 orthographic sun map with static caching (`pora_metal.m:2320-2434`). No virtual pages, clipmaps or cascades. I found no consumer for its feedback flags | Small arenas only |
| TSR | MISLABELLED, good TAA | Solid temporal resolve, but input and output are both native size. No per-bone motion vectors | Yes, as TAA |
| Volumetrics | SIMPLIFIED | 8-step height fog; no froxels or local-light scattering | Partly |
| SSR | REAL, limited | Half-res, up to 16 steps, only on upward-facing flat surfaces | Floors only |
| Bloom, AgX, sharpening | REAL | Conventional and sound | Yes |
| Particles | REAL, limited | GPU sim, 4,096 additive billboards, 16 emitters. No lit or alpha smoke | Partly |
| Water | SIMPLIFIED | Opaque plane with sine ripples, tied to mesh id 3 | No |
| Transparency, hair, decals | ABSENT | No general sorted/OIT pass; no dedicated hair or decal pass seen | n/a |
| Skin, foliage | SIMPLIFIED | Wrap/backlight terms chosen by slot and mesh id | No |
| Terrain | HARDCODED | Shader branches on mesh ids 0-2 (`nanite_shade.slang:510-710`) | No |
| Render graph | STUB | `packages/pora_rhi/render_graph.blood` is used only by its tests | n/a |

### 3.1 Fixed limits
Metal, `packages/pora_metal/mac/pora_metal.m:35-90`:
- 64 mesh slots, 4,096 instances (excess silently clamped), 1,024 lights, 16,384 visible clusters (excess silently dropped).
- 4,096 bones total, 64 per skeleton in the RHI, 16 joints in the engine's own rig (`packages/pora_anim/skeleton.blood:12`).
- 576 PCG instances, 128 SDF occluders, 128 cloth vertices, 16 materials.

**Silent corruption risk:** first cluster and cluster count are packed into 16 bits each (`packages/pora_rhi/rhi.blood:414`) with no overflow check. One 4M-triangle asset (165,070 clusters) or two 1M-triangle assets exceed 65,535. The 256 MiB cap happened to stop my 4M case first.

Other structural limits: instances store position, **yaw only**, scale and tint, so objects cannot pitch or roll. PCG culling assumes at most 80 clusters per mesh. Shadows and RT use full LOD0 meshes, which fits the 12.7 ms shadow pass measured above. Occlusion is single-phase, covers small footprints only, and is disabled during larger camera moves (`pora_metal.m` ~2066).

### 3.2 Hardcoding
- `shaders/pora_common.slang:207-251` freezes 27 mesh ids and 16 material slots, named after this game's hero, enemies and boss.
- `nanite_shade.slang:845-1036` overrides albedo, metalness and roughness by slot and mesh id. An imported PBR material therefore does not shade as authored.
- `nanite_shade.slang:1177` paints a moonlight patch at a fixed world position (-4.5, -5.0).
- `nanite_shade.slang:1222` draws lava cracks on terrain when a light is orange and brighter than 22.
- `shaders/pcg_scatter.slang:222-290` duplicates terrain height for exactly three biomes.
- **A user cannot add a material or shader without editing engine shaders and recompiling for four targets.** I found no material graph or custom shader hook.

### 3.3 Four backends
Metal 4,064 lines, Vulkan 5,232, DX12 4,128, WebGPU 4,688: about 18,100 hand-written lines. Each encodes passes, barriers and bindings itself, and each carries both a Nanite and a legacy path.
A new pass needs one Slang shader plus four integrations, ABI structs, stats and gate updates.

Cost of the portability rules:
- At most 8 storage buffers, with no bindless, f16, 64-bit atomics or mesh shaders. `nanite_shade` already uses 8 of 8.
- Textures therefore live in a storage buffer with manual decoding, which is why hardware filtering is missing.
- The pixel-parity gate encourages choices that are easy to match, such as SSR normals snapped to straight up.
- A capability tier per backend, with perceptual tolerance instead of pixel identity, would remove this ceiling.

### 3.4 Asset pipeline
- `packages/pora_assets/glb.blood` is a decent parser: node transforms, PNG/JPEG/KTX2, PBR texture kinds, skins, tangents, second UV.
- Animations are not parsed; the key `animations` appears nowhere in `packages`. Triangles only.
- `packages/pora_cook/glb_cooker.blood` merges the scene into one mesh, wraps material slots with `& 15` (:282, so material 17 aliases material 1) and caps tiles at 512 (:273).
- `packages/pora_game_survivors/arena.blood:1805-1860` puts packs with fewer than 27 meshes into the pillar slot and uses only mesh 0 and texture tile 0, downsampled to 256x128.
- `packages/pora_rhi/gpu_mesh_pool.blood:268-416` scales each axis separately to a unit cube, forces one material and strips skinning.
- Audio (`packages/pora_audio`) is a synthesiser with 9 fixed effects (`audio.blood:8`). I found no path that loads audio files.

## 4. Visual critique (RAN: images viewed)

Images: `scratchpad/r/grid.png`, `crop_hero.png`, `crop_floor.png`, `p_multi.png`, `p_big1m.png` and three biome shots. Comparison with Diablo IV, Path of Exile 2 and Gears of War: E-Day is from general knowledge, not side-by-side captures.

**Content problems**
1. Tube-limbed characters with ball heads; no readable armour, faces or silhouettes.
2. Empty ground. Grass is a few dark slivers that look detached from the surface.
3. Smooth blob rocks and pillars; no architecture, props or set dressing.
4. The same flagstone pattern in all biomes, so they read as recolours.
5. Thin light beams, sparks and vein decals stand in for layered effects.

**Renderer problems**
1. Blocky nearest-filtered texels and plastic-looking embossed normals.
2. Local lights cast no shadows, so fires and spells do not ground objects.
3. GI is blurred light blobs that pass through objects.
4. Reflections are blocky and stretched; character highlights sparkle.
5. No alpha smoke, soft particles or decals.
6. A strong green fog tint flattens the terrain.

Good art alone would not fix this: it would be cut to 256x128, unfiltered, un-animated and re-coloured by slot. A better renderer alone would still show tubes on bare ground.

## 5. Structural problems, ranked by impact on "any game, up to AAA look"

1. **No path for user content.** Import loses meshes, materials, proportions, skins and animation.
2. **Game baked into engine shaders.** No material system.
3. **Texture system.** 16 low-resolution slots without filtering or mips.
4. **Lighting.** No light culling, no local shadows, no working ReSTIR, one sun map.
5. **No streaming, and silent hard caps**, including the 16-bit cluster overflow.
6. **Four hand-written backends without a render graph**, held to the weakest one.
7. **Transforms and motion.** Yaw-only instances, no per-bone motion vectors.
8. **Missing passes.** Transparency, decals, hair, alpha VFX, real water.
9. **Telemetry that misleads.** ReSTIR flagged on at 0 us, `perf` ignoring the asset pack, VRAM excluding geometry, cold-clock timings.

## 6. Worth keeping

- QEM cluster DAG builder, which handled 1M triangles in 10 s.
- Visibility buffer with software/hardware raster split.
- Temporal resolve (rename to TAA until it upscales), AgX, bloom, sharpening.
- Hardware RT acceleration-structure plumbing.
- Slang as a single shader source, and the GLB parser.
- Offscreen CLI with JSON, diagnostic modes and per-pass timestamps, once frames are submitted continuously for timing.
- Static shadow caching.

## 7. Suggested order of work

1. Generic scene model: arbitrary meshes, full transforms, many materials, no game ids in engine shaders.
2. Real textures: hardware-sampled BC7/ASTC with mips, bindless on native backends.
3. Complete glTF import, including skins and animation clips. Fail loudly on every cap.
4. Clustered lights with local shadows, and cascaded or clipmapped sun shadows using cluster LOD.
5. Put the render graph into use, then port backends onto it.
6. Then streaming, GI, ReSTIR and upscaling.
