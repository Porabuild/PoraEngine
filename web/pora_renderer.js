// The browser renderer: draws meshes, lights and a camera described by the engine's `FrameUniforms`, whatever the game.
// `pora_webgpu.js` uses it for the bundled ARPG and `pora_game.js` for any `pora_game.Game`.
import { FIXED_DT } from "./fixed_step.js";

export const MAX_MESH_ASSETS = 256;
const W10_PCG_GRID_DIM = 24;
const W10_PCG_MAX_INSTANCES = W10_PCG_GRID_DIM * W10_PCG_GRID_DIM; // 576 fixed slots
export const MAX_INSTANCES = 4096 + W10_PCG_MAX_INSTANCES;
export const MAX_LIGHTS = 1024;
export const UNIFORM_FLOATS = 100;
const UNIFORM_BYTES = 400;
const PORA_FLAG_MEGA_GEOM = 1;
const PORA_FLAG_VSM = 2;
const PORA_FLAG_RESTIR = 4;
const PORA_FLAG_RC_GI_AO = 8;
const PORA_FLAG_HDR_POST = 16;
const PORA_FLAG_SVT_ATLAS = 32;
const PORA_FLAG_SVT_NORMAL = 64;
const PORA_FLAG_GPU_PARTICLES = 128;
const PORA_FLAG_SSR = 256;
const PORA_FLAG_GPU_SKINNING = 1024;
const PORA_FLAG_RT_SHADOWS_REFL = 2048;
const PORA_FLAG_COMPETITIVE_ESPORTS = 8192;
const PORA_FLAG_NANITE_VISBUF = 16384;
const PORA_FLAG_NB_SVT = 32768;
const PORA_FLAG_TSR_MOTION = 65536;
const PORA_FLAG_GPU_PCG = 131072;
const MAX_GPU_PARTICLES = 4096;
export const MAX_PARTICLE_EMITTERS = 16;
export const MAX_SKIN_BONES = 4096;
export const MAX_SDF_OCCLUDERS = 128;
const MAX_NANITE_VIS_CLUSTERS = 16384;
const NANITE_COUNTERS_UINTS = 16384;
const RESTIR_COLS = 120;
const RESTIR_ROWS = 68;
const RESTIR_TILES = RESTIR_COLS * RESTIR_ROWS;
const BLOOM_MIPS = 5;
const NANITE_SKIN_SCRATCH_VERTS = 8192 * 64;

async function fetchTextIfOk(url) {
  try {
    const r = await fetch(url);
    if (!r.ok) return null;
    const text = await r.text();
    return text.length > 64 ? text : null;
  } catch {
    return null;
  }
}

// =============================================================================
// WebGPU v4/v5 Full 7/8-Pass Pipeline (1:1 Slang WGSL Parity with Metal 4 / Vulkan / DX12)
// =============================================================================
/** Which compiled shaders the server has; the ARPG page asks its own server. */
export async function askServerForShaders() {
  try {
    const probe = await fetch("/api/shaders");
    if (probe.ok) return await probe.json();
  } catch {}
  return {};
}

/** Sprites, panels and text over the finished picture; the same shader and data as `pora_metal_set_flat_layer`. */
function createFlatLayer(device, format, code, uniformBuf) {
  const module = device.createShaderModule({ code });
  const both = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
  const layout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: both, buffer: { type: "uniform" } },
    { binding: 1, visibility: both, buffer: { type: "read-only-storage" } },
    { binding: 2, visibility: both, buffer: { type: "read-only-storage" } },
    { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float" } },
  ] });
  const over = { srcFactor: "one", dstFactor: "one-minus-src-alpha" };
  const [pipeline, brightPipeline] = [format, "rgba16float"].map((target) => device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    vertex: { module, entryPoint: "flat_vs" },
    fragment: { module, entryPoint: "flat_fs", targets: [{ format: target, blend: { color: over, alpha: over } }] },
  }));
  let quads = null, art = null, group = null, groupDepth = null, count = 0, effects = 0;
  const storage = (size) => device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  return {
    /** @param {Uint32Array | null} newArt all art pixels when they changed, else null */
    set(words, newArt) {
      count = words.length / 16;
      // They come first, see `Scene.finish_effects`
      effects = 0;
      while (effects < count && (words[effects * 16 + 15] & 2) !== 0) effects++;
      if (newArt) { art?.destroy(); art = storage(newArt.byteLength); device.queue.writeBuffer(art, 0, newArt); group = null; }
      if (count === 0) return;
      if (!quads || quads.size < words.byteLength) { quads?.destroy(); quads = storage(words.byteLength * 2); group = null; }
      device.queue.writeBuffer(quads, 0, words);
    },
    /** Whether the depth of the scene must be drawn before `draw`. */
    needsDepth: () => effects > 0,
    /** Draws into the bright picture before its tone mapping, or over the finished one. `part`: "effects", "rest" or "all". */
    draw(enc, view, depth, part = "all") {
      const first = part === "rest" ? effects : 0, end = part === "effects" ? effects : count;
      if (first >= end) return;
      if (groupDepth !== depth) { group = null; groupDepth = depth; }
      group ??= device.createBindGroup({ layout, entries: [...[uniformBuf, quads, art].map((buffer, binding) => ({ binding, resource: { buffer } })), { binding: 3, resource: depth.createView() }] });
      const pass = enc.beginRenderPass({ colorAttachments: [{ view, loadOp: "load", storeOp: "store" }] });
      pass.setPipeline(part === "effects" ? brightPipeline : pipeline);
      pass.setBindGroup(0, group);
      pass.draw(6, end - first, 0, first);
      pass.end();
    },
  };
}

// Shadows of lamps, the numbers of `shaders/pora_common.slang`
const SUN_SHADOW_PX = 2048, LAMP_TILE_PX = 512, LAMP_COLS = 4, LAMP_ROWS = 6;
// The tiles of lamps and those of the sun, `SUN_TILES` in `scene_rich.slang`
const BOUNCE_TILES = LAMP_COLS * LAMP_ROWS + 32;

/** Rich lighting of new games, as in `pora_metal.m`: shadow pictures of lamps and the darkness in corners. */
function createRichLight(device, code, { uniformBuf, lightBuf, bonePaletteBuf, meshPool, vtxBufLayout }) {
  const module = device.createShaderModule({ code });
  const lampPso = device.createRenderPipeline({
    layout: "auto",
    vertex: { module, entryPoint: "lamp_vs", buffers: vtxBufLayout },
    primitive: { topology: "triangle-list", cullMode: "none" },
    depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less-equal" },
  });
  const [bouncePso, openPso, blurPso] = ["bounce_points_cs", "occlusion_cs", "occlusion_blur_cs"].map((entryPoint) => device.createComputePipeline({ layout: "auto", compute: { module, entryPoint } }));
  let instances = null, lampGroup = null, draws = new Uint32Array(0), bounceGroup = null, openGroup = null, blurGroup = null, size = [0, 0];
  // 16 points for each tile that shine back, `BouncePoint` in `scene_rich.slang`
  const bounceBuf = device.createBuffer({ size: BOUNCE_TILES * 16 * 48, usage: GPUBufferUsage.STORAGE });
  const buffers = (list) => list.map(([binding, buffer]) => ({ binding, resource: { buffer } }));
  return {
    /** `lamp_draws` and `lamp_instances` of a `pora_game.Scene` */
    setLamps(newDraws, words) {
      draws = newDraws;
      if (words.length === 0) return;
      if (!instances || instances.size < words.byteLength) {
        instances?.destroy();
        instances = device.createBuffer({ size: words.byteLength * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        lampGroup = device.createBindGroup({ layout: lampPso.getBindGroupLayout(0), entries: buffers([[1, instances], [2, lightBuf], [11, meshPool.skinWeightBuf], [12, bonePaletteBuf]]) });
      }
      device.queue.writeBuffer(instances, 0, words);
    },
    /** Goes on in the pass that has drawn the sun's shadows. */
    drawLamps(pass) {
      if (draws.length === 0) return;
      pass.setPipeline(lampPso);
      pass.setBindGroup(0, lampGroup);
      for (let i = 0; i < draws.length; i += 4) {
        const [tile, mesh, first, count] = draws.subarray(i, i + 4), range = meshPool.ranges[mesh];
        if (!range) continue;
        if (i === 0 || draws[i - 4] !== tile) {
          pass.setViewport((tile % LAMP_COLS) * LAMP_TILE_PX, SUN_SHADOW_PX + Math.floor(tile / LAMP_COLS) * LAMP_TILE_PX, LAMP_TILE_PX, LAMP_TILE_PX, 0, 1);
        }
        pass.drawIndexed(range.count, count, range.first, 0, first);
      }
    },
    resize(depth, raw, out, shadows) {
      size = [Math.ceil(raw.width / 8), Math.ceil(raw.height / 8)];
      const views = (pso, list) => device.createBindGroup({ layout: pso.getBindGroupLayout(0), entries: list.map(([binding, t]) => ({ binding, resource: t === uniformBuf || t === lightBuf || t === bounceBuf ? { buffer: t } : t.createView() })) });
      bounceGroup = views(bouncePso, [[0, uniformBuf], [2, lightBuf], [6, shadows], [7, bounceBuf]]);
      openGroup = views(openPso, [[0, uniformBuf], [3, depth], [5, raw], [8, bounceBuf]]);
      blurGroup = views(blurPso, [[4, raw], [5, out]]);
    },
    findOpen(enc) {
      const pass = enc.beginComputePass();
      pass.setPipeline(bouncePso);
      pass.setBindGroup(0, bounceGroup);
      pass.dispatchWorkgroups(1, BOUNCE_TILES, 1);
      for (const [pso, group] of [[openPso, openGroup], [blurPso, blurGroup]]) {
        pass.setPipeline(pso);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(...size, 1);
      }
      pass.end();
    },
  };
}

/**
 * `shaders` lists what may be loaded from `shaderDir` (`v4Ready`, `hasParticles`, `hasRtSdf`, `v8Ready`, `hasPcgScatter`);
 * null picks the single-file `shaders/arena_pbr.wgsl` path.
 */
export async function createRenderBackend(device, canvasFormat, meshPool, svtAtlas, shaders, shaderDir = "../out/shaders") {
  const align = Math.max(256, device.limits?.minStorageBufferOffsetAlignment || 256);
  const instSliceBytes = MAX_INSTANCES * 64;
  // Sized for dynamic-offset alignment headroom + trailing instSliceBytes binding window (#43 fix)
  const instBufBytes = instSliceBytes * 2 + MAX_MESH_ASSETS * align;
  const uniformBuf = device.createBuffer({ size: UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const instBuf = device.createBuffer({ size: instBufBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const lightBuf = device.createBuffer({ size: MAX_LIGHTS * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });

  let v4Shaders = null;
  if (shaders) {
    const v4Ready = Boolean(shaders.v4Ready);
    const hasParticlesShader = Boolean(shaders.hasParticles);
    const hasRtSdfShader = Boolean(shaders.hasRtSdf);
    const v8Ready = Boolean(shaders.v8Ready);
    const hasPcgScatter = Boolean(shaders.hasPcgScatter);
    if (v4Ready) {
      const [
        megaWgsl, vsmWgsl, hizWgsl, arenaWgsl, giWgsl, postWgsl, particleWgsl, rtSdfWgsl,
        naniteCullWgsl, naniteRasterWgsl, naniteShadeWgsl, naniteTsrWgsl, pcgScatterWgsl, flatWgsl, richWgsl,
      ] = await Promise.all([
        fetchTextIfOk(`${shaderDir}/mega_geometry.slang.wgsl`),
        fetchTextIfOk(`${shaderDir}/vsm_shadow.slang.wgsl`),
        fetchTextIfOk(`${shaderDir}/hiz_downsample.slang.wgsl`),
        fetchTextIfOk(`${shaderDir}/arena_pbr.slang.wgsl`),
        fetchTextIfOk(`${shaderDir}/radiance_cascades_gi.slang.wgsl`),
        fetchTextIfOk(`${shaderDir}/post_agx_bloom.slang.wgsl`),
        hasParticlesShader ? fetchTextIfOk(`${shaderDir}/gpu_particles.slang.wgsl`) : Promise.resolve(null),
        hasRtSdfShader ? fetchTextIfOk(`${shaderDir}/rt_sdf_trace.slang.wgsl`) : Promise.resolve(null),
        v8Ready ? fetchTextIfOk(`${shaderDir}/nanite_cull.slang.wgsl`) : Promise.resolve(null),
        v8Ready ? fetchTextIfOk(`${shaderDir}/nanite_raster.slang.wgsl`) : Promise.resolve(null),
        v8Ready ? fetchTextIfOk(`${shaderDir}/nanite_shade.slang.wgsl`) : Promise.resolve(null),
        v8Ready ? fetchTextIfOk(`${shaderDir}/nanite_tsr.slang.wgsl`) : Promise.resolve(null),
        hasPcgScatter ? fetchTextIfOk(`${shaderDir}/pcg_scatter.slang.wgsl`) : Promise.resolve(null),
        shaders.flatLayer ? fetchTextIfOk(`${shaderDir}/flat_layer.slang.wgsl`) : Promise.resolve(null),
        shaders.flatLayer ? fetchTextIfOk(`${shaderDir}/scene_rich.slang.wgsl`) : Promise.resolve(null),
      ]);
      if (megaWgsl && vsmWgsl && hizWgsl && arenaWgsl && giWgsl && postWgsl) {
        v4Shaders = {
          megaWgsl, vsmWgsl, hizWgsl, arenaWgsl, giWgsl, postWgsl, particleWgsl, rtSdfWgsl,
          naniteCullWgsl, naniteRasterWgsl, naniteShadeWgsl, naniteTsrWgsl, pcgScatterWgsl, flatWgsl, richWgsl,
        };
      }
    }
  }

  const linearClamp = device.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" });
  const make1x1Rgba16f = (r = 0, g = 0, b = 0, a = 0) => {
    const t = device.createTexture({
      size: [1, 1],
      format: "rgba16float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: t }, new Uint16Array([r, g, b, a]), { bytesPerRow: 256 }, [1, 1]);
    return t;
  };
  const make1x1Rgba8 = (r, g, b, a) => {
    const t = device.createTexture({ size: [1, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    device.queue.writeTexture({ texture: t }, new Uint8Array([r, g, b, a]), { bytesPerRow: 256 }, [1, 1]);
    return t;
  };
  const fallbackBlack16f = make1x1Rgba16f(0, 0, 0, 0);
  // Locked Wave 6 t10 neutral RT fallback: RGBA16F(0.0, 0.0, 0.0, 1.0) -> 0x3C00 = f16(1.0)
  const fallbackRt16f = make1x1Rgba16f(0, 0, 0, 0x3C00);
  const activeSvtAtlasTex = svtAtlas?.atlasTex ? svtAtlas.atlasTex : make1x1Rgba8(200, 200, 200, 255);
  const activeSvtIndirTex = svtAtlas?.indirTex ? svtAtlas.indirTex : make1x1Rgba8(0, 0, 0, 0);
  // Locked neutral fallback: RGBA8(128, 128, 255, 128) -> N=(0,0,1), cavity=1.0, wear=0.0
  const activeSvtNormalTex = svtAtlas?.normalTex ? svtAtlas.normalTex : make1x1Rgba8(128, 128, 255, 128);

  if (v4Shaders) {
    try {
      const megaMod = device.createShaderModule({ code: v4Shaders.megaWgsl });
      const vsmMod = device.createShaderModule({ code: v4Shaders.vsmWgsl });
      const hizMod = device.createShaderModule({ code: v4Shaders.hizWgsl });
      const arenaMod = device.createShaderModule({ code: v4Shaders.arenaWgsl });
      const giMod = device.createShaderModule({ code: v4Shaders.giWgsl });
      const postMod = device.createShaderModule({ code: v4Shaders.postWgsl });
      const hasSvtNormalSlot = v4Shaders.arenaWgsl.includes("svt_normal_atlas");
      const hasSsrPass = v4Shaders.postWgsl.includes("fn ssr_trace_cs");
      const hasParticlesPass = Boolean(v4Shaders.particleWgsl);
      const partMod = hasParticlesPass ? device.createShaderModule({ code: v4Shaders.particleWgsl }) : null;

      // Wave 6 GPU Skinning (`t11` skin_weights, `t12` bone_palettes) & Pass 4B SW SDF RT (`t10`)
      const hasVsmSkinSlots = v4Shaders.vsmWgsl.includes("skin_weights") && v4Shaders.vsmWgsl.includes("bone_palettes");
      const hasArenaSkinSlots = v4Shaders.arenaWgsl.includes("skin_weights") && v4Shaders.arenaWgsl.includes("bone_palettes");
      const hasArenaRtSlot = v4Shaders.arenaWgsl.includes("rt_shadow_refl_tex");
      const hasRtSdfPass = Boolean(v4Shaders.rtSdfWgsl) && v4Shaders.rtSdfWgsl.includes("fn rt_sdf_trace_cs") && hasArenaRtSlot;
      const rtSdfMod = hasRtSdfPass ? device.createShaderModule({ code: v4Shaders.rtSdfWgsl }) : null;

      const bonePaletteBuf = device.createBuffer({
        size: MAX_SKIN_BONES * 48,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      const initBones = new Float32Array(MAX_SKIN_BONES * 12);
      for (let bi = 0; bi < MAX_SKIN_BONES; bi++) {
        initBones[bi * 12 + 0] = 1.0;
        initBones[bi * 12 + 5] = 1.0;
        initBones[bi * 12 + 10] = 1.0;
      }
      device.queue.writeBuffer(bonePaletteBuf, 0, initBones);

      const sdfOccluderBuf = device.createBuffer({
        size: MAX_SDF_OCCLUDERS * 32,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });

      // Wave 5 GPU Particle System buffers (4,096 x 48B particles + 16 x 32B emitters + 32B sim uniform)
      const partSimUniformBuf = hasParticlesPass ? device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }) : null;
      const partEmitterBuf = hasParticlesPass ? device.createBuffer({ size: MAX_PARTICLE_EMITTERS * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }) : null;
      const particlesBuf = hasParticlesPass ? device.createBuffer({ size: MAX_GPU_PARTICLES * 48, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }) : null;
      const partAliveBuf = hasParticlesPass ? device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }) : null;
      const zeroPartAlive = new Uint32Array(4);

      // Shared GPU buffers for Mega Geometry Cull, Hi-Z, VSM Feedback, & 2-Pass ReSTIR DI
      const cullUniformBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const restirUniformA = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const restirUniformB = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const hizBuf = device.createBuffer({ size: RESTIR_TILES * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      const prevHizBuf = device.createBuffer({ size: RESTIR_TILES * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const tileDepthBuf = device.createBuffer({ size: RESTIR_TILES * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const indirectClusterBuf = device.createBuffer({ size: 4096 * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const drawCounterBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const vsmPageFlagsBuf = device.createBuffer({ size: 256 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const restirPrevBuf = device.createBuffer({ size: RESTIR_TILES * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const restirTmpBuf = device.createBuffer({ size: RESTIR_TILES * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const restirCurBuf = device.createBuffer({ size: RESTIR_TILES * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      const zero64 = new Uint32Array(16);
      const zero256 = new Uint32Array(256);
      device.queue.writeBuffer(hizBuf, 0, new Float32Array(RESTIR_TILES).fill(1.0));
      device.queue.writeBuffer(prevHizBuf, 0, new Float32Array(RESTIR_TILES).fill(1.0));

      const vsmAtlasTex = device.createTexture({
        size: [SUN_SHADOW_PX, SUN_SHADOW_PX + (v4Shaders.richWgsl ? LAMP_ROWS * LAMP_TILE_PX : 0)],
        format: "depth32float",
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });

      const vtxBufLayout = [{
        arrayStride: 32,
        attributes: [
          { shaderLocation: 0, offset: 0, format: "float32x4" },
          { shaderLocation: 1, offset: 16, format: "float32x4" },
        ],
      }];

      // Pass 0: Mega Geometry Compute Culling
      const megaCullBgl = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
          { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        ],
      });
      const megaCullPso = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [megaCullBgl] }),
        compute: { module: megaMod, entryPoint: "mega_cull_cs" },
      });
      const megaCullBg = device.createBindGroup({
        layout: megaCullBgl,
        entries: [
          { binding: 0, resource: { buffer: uniformBuf } },
          { binding: 1, resource: { buffer: cullUniformBuf } },
          { binding: 2, resource: { buffer: meshPool.clusterBuf } },
          { binding: 3, resource: { buffer: prevHizBuf } },
          { binding: 4, resource: { buffer: indirectClusterBuf } },
          { binding: 5, resource: { buffer: drawCounterBuf } },
        ],
      });

      // Pass 1: 2048^2 VSM Depth Atlas (dynamic offset on binding 1; optional Wave 6 t11/t12 skinning)
      const vsmBglEntries = [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage", hasDynamicOffset: true } },
      ];
      const vsmBgEntries = [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: { buffer: instBuf, offset: 0, size: instSliceBytes } },
      ];
      if (hasVsmSkinSlots) {
        vsmBglEntries.push(
          { binding: 11, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
          { binding: 12, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
        );
        vsmBgEntries.push(
          { binding: 11, resource: { buffer: meshPool.skinWeightBuf } },
          { binding: 12, resource: { buffer: bonePaletteBuf } },
        );
      }
      const vsmBgl = device.createBindGroupLayout({ entries: vsmBglEntries });
      const vsmBg = device.createBindGroup({ layout: vsmBgl, entries: vsmBgEntries });
      const vsmPso = device.createRenderPipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [vsmBgl] }),
        vertex: { module: vsmMod, entryPoint: "vsm_depth_vs", buffers: vtxBufLayout },
        primitive: { topology: "triangle-list", cullMode: "back", frontFace: "ccw" },
        depthStencil: {
          format: "depth32float",
          depthWriteEnabled: true,
          depthCompare: "less-equal",
          depthBias: 1,
          depthBiasSlopeScale: 1.75,
          depthBiasClamp: 0.01,
        },
      });

      // Pass 2: 1x D32F Depth Prepass (reusing arena_vs with fragment omitted!) + Hi-Z + VSM Feedback
      const dpBglEntries = [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage", hasDynamicOffset: true } },
      ];
      const dpBgEntries = [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: { buffer: instBuf, offset: 0, size: instSliceBytes } },
      ];
      if (hasArenaSkinSlots) {
        dpBglEntries.push(
          { binding: 11, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
          { binding: 12, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
        );
        dpBgEntries.push(
          { binding: 11, resource: { buffer: meshPool.skinWeightBuf } },
          { binding: 12, resource: { buffer: bonePaletteBuf } },
        );
      }
      const dpBgl = device.createBindGroupLayout({ entries: dpBglEntries });
      const dpBg = device.createBindGroup({ layout: dpBgl, entries: dpBgEntries });
      const dpPso = device.createRenderPipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [dpBgl] }),
        vertex: { module: arenaMod, entryPoint: "arena_vs", buffers: vtxBufLayout },
        primitive: { topology: "triangle-list", cullMode: "back", frontFace: "ccw" },
        depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less-equal" },
      });

      const hizBgl = device.createBindGroupLayout({
        entries: [
          { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float" } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        ],
      });
      const hizPso = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [hizBgl] }),
        compute: { module: hizMod, entryPoint: "hiz_downsample_cs" },
      });

      const vsmFbBgl = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float" } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        ],
      });
      const vsmFbPso = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [vsmFbBgl] }),
        compute: { module: vsmMod, entryPoint: "vsm_feedback_cs" },
      });

      // Pass 3: 2-Pass GPU ReSTIR DI MegaLights (Pass A RIS+Temporal -> Pass B 5-Tap Spatial Reuse)
      const restirBgl = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
          { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
          { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
          { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        ],
      });
      const restirPso = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [restirBgl] }),
        compute: { module: megaMod, entryPoint: "megalights_restir_cs" },
      });
      const restirBgA = device.createBindGroup({
        layout: restirBgl,
        entries: [
          { binding: 0, resource: { buffer: uniformBuf } },
          { binding: 1, resource: { buffer: restirUniformA } },
          { binding: 3, resource: { buffer: tileDepthBuf } },
          { binding: 6, resource: { buffer: lightBuf } },
          { binding: 7, resource: { buffer: restirPrevBuf } },
          { binding: 8, resource: { buffer: restirTmpBuf } },
        ],
      });
      const restirBgB = device.createBindGroup({
        layout: restirBgl,
        entries: [
          { binding: 0, resource: { buffer: uniformBuf } },
          { binding: 1, resource: { buffer: restirUniformB } },
          { binding: 3, resource: { buffer: tileDepthBuf } },
          { binding: 6, resource: { buffer: lightBuf } },
          { binding: 7, resource: { buffer: restirTmpBuf } },
          { binding: 8, resource: { buffer: restirCurBuf } },
        ],
      });

      // Pass 4: 4-Cascade Radiance Cascades GI + 4-Dir Screen-Space GTAO (half-res RGBA16F)
      const rcGtaoBgl = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float" } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "float" } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: "rgba16float" } },
        ],
      });
      const rcGtaoPso = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [rcGtaoBgl] }),
        compute: { module: giMod, entryPoint: "rc_gtao_cs" },
      });
      const rcMergeBgl = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float" } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "float" } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: "rgba16float" } },
        ],
      });
      const rcMergePso = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [rcMergeBgl] }),
        compute: { module: giMod, entryPoint: "rc_cascade_merge_cs" },
      });

      // Pass 4B (Wave 6): Deterministic Software SDF RT Shadows & Glossy Reflections (half-res RGBA16F)
      let rtSdfBgl = null, rtSdfPso = null;
      if (hasRtSdfPass && rtSdfMod) {
        rtSdfBgl = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
            { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float" } },
            { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "float" } },
            { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
            { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
            { binding: 5, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: "rgba16float" } },
          ],
        });
        rtSdfPso = device.createComputePipeline({
          layout: device.createPipelineLayout({ bindGroupLayouts: [rtSdfBgl] }),
          compute: { module: rtSdfMod, entryPoint: "rt_sdf_trace_cs" },
        });
      }

      // Pass 5: 4x MSAA FP16 HDR Primary PBR Shading Pass (VSM + ReSTIR + GI + GTAO + SVT Albedo & t9 Normal + W6 t10 RT + t11/t12 Skinning)
      const pbrEntries = [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage", hasDynamicOffset: true } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float" } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 8, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
      ];
      if (hasSvtNormalSlot) {
        pbrEntries.push({ binding: 9, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } });
      }
      if (hasArenaRtSlot) {
        pbrEntries.push({ binding: 10, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } });
      }
      if (hasArenaSkinSlots) {
        pbrEntries.push(
          { binding: 11, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
          { binding: 12, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
        );
      }
      const pbrBgl = device.createBindGroupLayout({ entries: pbrEntries });
      const pbrPl = device.createPipelineLayout({ bindGroupLayouts: [pbrBgl] });
      const hdrFormat = "rgba16float";
      const skyPso = device.createRenderPipeline({
        layout: pbrPl,
        vertex: { module: arenaMod, entryPoint: "sky_vs" },
        fragment: { module: arenaMod, entryPoint: "sky_fs", targets: [{ format: hdrFormat }] },
        depthStencil: { format: "depth32float", depthWriteEnabled: false, depthCompare: "always" },
        multisample: { count: 4 },
      });
      const meshPso = device.createRenderPipeline({
        layout: pbrPl,
        vertex: { module: arenaMod, entryPoint: "arena_vs", buffers: vtxBufLayout },
        fragment: { module: arenaMod, entryPoint: "arena_fs", targets: [{ format: hdrFormat }] },
        primitive: { topology: "triangle-list", cullMode: "back", frontFace: "ccw" },
        depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less-equal" },
        multisample: { count: 4 },
      });

      // Pass 5B (Wave 5): GPU Compute Particles + Additive Soft-Depth HDR Billboards
      let partSimBgl = null, partSimPso = null, partDrawBgl = null, partDrawPso = null;
      if (hasParticlesPass && partMod) {
        partSimBgl = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
            { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
            { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
            { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float" } },
            { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
            { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
          ],
        });
        partSimPso = device.createComputePipeline({
          layout: device.createPipelineLayout({ bindGroupLayouts: [partSimBgl] }),
          compute: { module: partMod, entryPoint: "particle_sim_cs" },
        });
        partDrawBgl = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
            { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float" } },
            { binding: 6, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
          ],
        });
        partDrawPso = device.createRenderPipeline({
          layout: device.createPipelineLayout({ bindGroupLayouts: [partDrawBgl] }),
          vertex: { module: partMod, entryPoint: "particle_vs" },
          fragment: {
            module: partMod,
            entryPoint: "particle_fs",
            targets: [{
              format: hdrFormat,
              blend: {
                color: { srcFactor: "one", dstFactor: "one", operation: "add" },
                alpha: { srcFactor: "zero", dstFactor: "one", operation: "add" },
              },
            }],
          },
          primitive: { topology: "triangle-list", cullMode: "none" },
        });
      }

      // Pass 6: Half-Res SSR (Wave 5) + 5-Mip Dual-Kawase Bloom + Volumetric God-Rays + AgX + RCAS
      let ssrBgl = null, ssrPso = null;
      if (hasSsrPass) {
        ssrBgl = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
            { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "float" } },
            { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float" } },
            { binding: 4, visibility: GPUShaderStage.COMPUTE, sampler: { type: "filtering" } },
            { binding: 6, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: "rgba16float" } },
          ],
        });
        ssrPso = device.createComputePipeline({
          layout: device.createPipelineLayout({ bindGroupLayouts: [ssrBgl] }),
          compute: { module: postMod, entryPoint: "ssr_trace_cs" },
        });
      }

      const bloomDownBgl = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "float" } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, sampler: { type: "filtering" } },
          { binding: 6, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: "rgba16float" } },
        ],
      });
      const bloomDownPso = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [bloomDownBgl] }),
        compute: { module: postMod, entryPoint: "bloom_downsample_cs" },
      });
      const bloomUpBgl = device.createBindGroupLayout({
        entries: [
          { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "float" } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "float" } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, sampler: { type: "filtering" } },
          { binding: 6, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: "rgba16float" } },
        ],
      });
      const bloomUpPso = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [bloomUpBgl] }),
        compute: { module: postMod, entryPoint: "bloom_upsample_cs" },
      });

      const postEntries = [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float" } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float" } },
      ];
      if (hasSsrPass) {
        postEntries.push({ binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } });
      }
      const postBgl = device.createBindGroupLayout({ entries: postEntries });
      const postPso = device.createRenderPipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [postBgl] }),
        vertex: { module: postMod, entryPoint: "post_agx_vs" },
        fragment: { module: postMod, entryPoint: "post_agx_fs", targets: [{ format: canvasFormat }] },
      });

      const flatLayer = v4Shaders.flatWgsl ? createFlatLayer(device, canvasFormat, v4Shaders.flatWgsl, uniformBuf) : null;
      const rich = v4Shaders.richWgsl ? createRichLight(device, v4Shaders.richWgsl, { uniformBuf, lightBuf, bonePaletteBuf, meshPool, vtxBufLayout }) : null;

      // =========================================================================
      // Wave 8 Nanite SW+HW VisBuffer + 8:1 NB-SVT + Clean-Room TSR Pipelines
      // Strictly <= 8 storage buffers/stage matching `@nanite-gpu` WGSL contract!
      // =========================================================================
      const hasWave8Shaders = Boolean(
        v4Shaders.naniteCullWgsl
        && v4Shaders.naniteRasterWgsl
        && v4Shaders.naniteShadeWgsl
        && v4Shaders.naniteTsrWgsl
      );
      let hasWave8Pipeline = false;
      let naniteCullUniformBuf = null, naniteInstBuf = null, nanitePrevInstBuf = null;
      let visTasksBuf = null, queuesPackedBuf = null, countersAndArgsBuf = null, naniteIndirectArgsBuf = null;
      let naniteCullBgl = null, naniteCullPso = null;
      let naniteSkinBgl = null, naniteSkinPso = null, naniteSkinBg = null;
      let naniteSwClearBgl = null, naniteSwClearPso = null;
      let naniteHwVisBgl = null, naniteHwVisPso = null, naniteHwVisBg = null;
      let naniteSwDepthBgl = null, naniteSwDepthPso = null;
      let naniteSwVisBgl = null, naniteSwVisPso = null;
      let naniteVisMergeBgl = null, naniteVisMergePso = null;
      let naniteShadeBgl = null, naniteShadePso = null;
      let naniteTsrBgl = null, naniteTsrPso = null;
      let pcgScatterUniformBuf = null, pcgScatterBgl = null, pcgScatterPso = null, pcgScatterBg = null;
      let nanitePcgCullUniformBuf = null, nanitePcgCullBg = null;
      let hasPcgScatterPipeline = false;
      let lastPcgActive = false;
      let fallbackNbBlocksBuf = null, fallbackNbWeightsUboBuf = null;
      const prevInstScratch = new Float32Array(MAX_INSTANCES * 8);
      let hasPrevInst = false;

      if (hasWave8Shaders) {
        try {
          const nCullMod = device.createShaderModule({ code: v4Shaders.naniteCullWgsl });
          const nRastMod = device.createShaderModule({ code: v4Shaders.naniteRasterWgsl });
          const nShadeMod = device.createShaderModule({ code: v4Shaders.naniteShadeWgsl });
          const nTsrMod = device.createShaderModule({ code: v4Shaders.naniteTsrWgsl });

          naniteCullUniformBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          naniteInstBuf = device.createBuffer({ size: MAX_INSTANCES * 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
          nanitePrevInstBuf = device.createBuffer({ size: MAX_INSTANCES * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
          visTasksBuf = device.createBuffer({ size: MAX_NANITE_VIS_CLUSTERS * 16, usage: GPUBufferUsage.STORAGE });
          queuesPackedBuf = device.createBuffer({ size: MAX_NANITE_VIS_CLUSTERS * 2 * 4, usage: GPUBufferUsage.STORAGE });
          countersAndArgsBuf = device.createBuffer({
            size: NANITE_COUNTERS_UINTS * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
          });
          // Dedicated indirect-args staging buffer (40 B = u32[5..14]: Skin @0, HW @12, SW @28)
          // avoids WebGPU §22.2 read/write usage conflict with `countersAndArgsBuf` in `nanite_skin_verts_cs`.
          naniteIndirectArgsBuf = device.createBuffer({
            size: 40,
            usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
          });
          if (!svtAtlas?.nbSvtBlocksBuf) {
            fallbackNbBlocksBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
            fallbackNbWeightsUboBuf = device.createBuffer({ size: 1040, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          }

          // Pass N0a: nanite_cull_cs (6/8 storage buffers)
          naniteCullBgl = device.createBindGroupLayout({
            entries: [
              { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
              { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
              { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float" } },
              { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
              { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
              { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
            ],
          });
          naniteCullPso = device.createComputePipeline({
            layout: device.createPipelineLayout({ bindGroupLayouts: [naniteCullBgl] }),
            compute: { module: nCullMod, entryPoint: "nanite_cull_cs" },
          });

          // Pass N-1: Wave 10 GPU-driven procedural scatter (3/8 storage buffers, fixed 24x24 = 576 slots)
          // Matches emitted `out/shaders/pcg_scatter.slang.wgsl` exactly: 0=uniform, 1=inst_rw, 2=prev_inst_rw, 3=counters_rw
          if (v4Shaders.pcgScatterWgsl) {
            try {
              const pcgMod = device.createShaderModule({ code: v4Shaders.pcgScatterWgsl });
              pcgScatterUniformBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
              nanitePcgCullUniformBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
              pcgScatterBgl = device.createBindGroupLayout({
                entries: [
                  { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
                  { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
                  { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
                  { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
                ],
              });
              pcgScatterPso = device.createComputePipeline({
                layout: device.createPipelineLayout({ bindGroupLayouts: [pcgScatterBgl] }),
                compute: { module: pcgMod, entryPoint: "pcg_scatter_cs" },
              });
              pcgScatterBg = device.createBindGroup({
                layout: pcgScatterBgl,
                entries: [
                  { binding: 0, resource: { buffer: pcgScatterUniformBuf } },
                  { binding: 1, resource: { buffer: naniteInstBuf } },
                  { binding: 2, resource: { buffer: nanitePrevInstBuf } },
                  { binding: 3, resource: { buffer: countersAndArgsBuf } },
                ],
              });
              hasPcgScatterPipeline = true;
            } catch (pcgErr) {
              console.warn("Wave 10 pcg_scatter pipeline disabled:", pcgErr);
            }
          }

          // Pass N0b: nanite_skin_verts_cs (7/8 storage buffers; dispatchIndirect @ offset 20)
          naniteSkinBgl = device.createBindGroupLayout({
            entries: [
              { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
              { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
              { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
              { binding: 9, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 10, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 11, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
            ],
          });
          naniteSkinPso = device.createComputePipeline({
            layout: device.createPipelineLayout({ bindGroupLayouts: [naniteSkinBgl] }),
            compute: { module: nCullMod, entryPoint: "nanite_skin_verts_cs" },
          });
          naniteSkinBg = device.createBindGroup({
            layout: naniteSkinBgl,
            entries: [
              { binding: 1, resource: { buffer: naniteCullUniformBuf } },
              { binding: 3, resource: { buffer: naniteInstBuf } },
              { binding: 5, resource: { buffer: meshPool.naniteClusterBuf } },
              { binding: 6, resource: { buffer: visTasksBuf } },
              { binding: 8, resource: { buffer: countersAndArgsBuf } },
              { binding: 9, resource: { buffer: meshPool.skinWeightBuf } },
              { binding: 10, resource: { buffer: bonePaletteBuf } },
              { binding: 11, resource: { buffer: meshPool.vBuf } },
            ],
          });

          // Pass N1a: nanite_sw_clear_cs (2/8 storage buffers)
          naniteSwClearBgl = device.createBindGroupLayout({
            entries: [
              { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
              { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
              { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
            ],
          });
          naniteSwClearPso = device.createComputePipeline({
            layout: device.createPipelineLayout({ bindGroupLayouts: [naniteSwClearBgl] }),
            compute: { module: nRastMod, entryPoint: "nanite_sw_clear_cs" },
          });

          // Pass N1b: nanite_hw_vis_vs + nanite_hw_vis_fs (6/8 storage buffers; drawIndirect @ offset 32)
          naniteHwVisBgl = device.createBindGroupLayout({
            entries: [
              { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } },
              { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
              { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
              { binding: 3, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
              { binding: 4, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
              { binding: 5, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
              { binding: 6, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
            ],
          });
          naniteHwVisPso = device.createRenderPipeline({
            layout: device.createPipelineLayout({ bindGroupLayouts: [naniteHwVisBgl] }),
            vertex: { module: nRastMod, entryPoint: "nanite_hw_vis_vs" },
            fragment: { module: nRastMod, entryPoint: "nanite_hw_vis_fs", targets: [{ format: "r32uint" }] },
            primitive: { topology: "triangle-list", cullMode: "back", frontFace: "ccw" },
            depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less-equal" },
          });
          naniteHwVisBg = device.createBindGroup({
            layout: naniteHwVisBgl,
            entries: [
              { binding: 0, resource: { buffer: uniformBuf } },
              { binding: 1, resource: { buffer: naniteInstBuf } },
              { binding: 2, resource: { buffer: meshPool.naniteClusterBuf } },
              { binding: 3, resource: { buffer: visTasksBuf } },
              { binding: 4, resource: { buffer: queuesPackedBuf } },
              { binding: 5, resource: { buffer: meshPool.vBuf } },
              { binding: 6, resource: { buffer: meshPool.nanitePackedTriBuf } },
            ],
          });

          // Pass N1c: nanite_sw_depth_cs (7/8 storage buffers; dispatchIndirect @ offset 48)
          naniteSwDepthBgl = device.createBindGroupLayout({
            entries: [
              { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
              { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
            ],
          });
          naniteSwDepthPso = device.createComputePipeline({
            layout: device.createPipelineLayout({ bindGroupLayouts: [naniteSwDepthBgl] }),
            compute: { module: nRastMod, entryPoint: "nanite_sw_depth_cs" },
          });

          // Pass N1d: nanite_sw_vis_cs (8/8 storage buffers; dispatchIndirect @ offset 48)
          naniteSwVisBgl = device.createBindGroupLayout({
            entries: [
              { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
              { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
              { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
            ],
          });
          naniteSwVisPso = device.createComputePipeline({
            layout: device.createPipelineLayout({ bindGroupLayouts: [naniteSwVisBgl] }),
            compute: { module: nRastMod, entryPoint: "nanite_sw_vis_cs" },
          });

          // Pass N1e: nanite_vis_merge_cs (2/8 storage buffers — MUST be `"storage"` for atomic<u32>!)
          naniteVisMergeBgl = device.createBindGroupLayout({
            entries: [
              { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
              { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
              { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
              { binding: 9, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "uint" } },
              { binding: 10, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float" } },
              { binding: 11, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: "r32uint" } },
              { binding: 12, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: "r32float" } },
            ],
          });
          naniteVisMergePso = device.createComputePipeline({
            layout: device.createPipelineLayout({ bindGroupLayouts: [naniteVisMergeBgl] }),
            compute: { module: nRastMod, entryPoint: "nanite_vis_merge_cs" },
          });

          // Pass N2: nanite_material_shade_cs (8/8 storage buffers, 0 samplers, NB-SVT + motion vectors)
          naniteShadeBgl = device.createBindGroupLayout({
            entries: [
              { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
              { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
              { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "uint" } },
              { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float" } },
              { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "float" } },
              { binding: 5, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "float" } },
              { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 9, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 10, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 11, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 12, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 13, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 14, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: "rgba16float" } },
              { binding: 15, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: "rgba16float" } },
            ],
          });
          naniteShadePso = device.createComputePipeline({
            layout: device.createPipelineLayout({ bindGroupLayouts: [naniteShadeBgl] }),
            compute: { module: nShadeMod, entryPoint: "nanite_material_shade_cs" },
          });

          // Pass N3: nanite_tsr_resolve_cs (0/8 storage buffers, 1 filtering sampler, Catmull-Rom + YCoCg Salvi)
          naniteTsrBgl = device.createBindGroupLayout({
            entries: [
              { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
              { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "float" } },
              { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "float" } },
              { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float" } },
              { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "float" } },
              { binding: 5, visibility: GPUShaderStage.COMPUTE, sampler: { type: "filtering" } },
              { binding: 6, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: "rgba16float" } },
            ],
          });
          naniteTsrPso = device.createComputePipeline({
            layout: device.createPipelineLayout({ bindGroupLayouts: [naniteTsrBgl] }),
            compute: { module: nTsrMod, entryPoint: "nanite_tsr_resolve_cs" },
          });

          hasWave8Pipeline = true;
        } catch (v8Err) {
          console.warn("WebGPU v8 Nanite pipeline unavailable, falling back to Wave 6/7:", v8Err);
          hasWave8Pipeline = false;
        }
      }

      let rtW = 0, rtH = 0;
      let hdrMsaaTex = null, depthMsaaTex = null, sceneDepthTex = null;
      let hdrTex = [null, null];
      let giAoRawTex = null, giAoMergedTex = null, rtShadowReflTex = null, ssrTex = null;
      let hwVisTex = null, hwDepthTex = null, mergedVisTex = null, mergedDepthTex = null;
      let motionTex = null, naniteRawHdrTex = null;
      let visSwDepthBuf = null, visSwIdBuf = null;
      let bloomDown = [], bloomUp = [];
      let hizBg = null, vsmFbBg = null, partSimBg = null, partDrawBg = null;
      let rcGtaoBg = [null, null, null], rcMergeBg = null, rtSdfBg = [null, null, null], pbrBg = null;
      let ssrBgs = [null, null], bloomDownBgs = [[], []], bloomUpBgs = [], postBgs = [null, null], postCompBgs = [null, null];
      let naniteCullBg = null, naniteSwClearBg = null, naniteSwDepthBg = null, naniteSwVisBg = null;
      let naniteVisMergeBg = null, naniteShadeBg = null, naniteTsrBgs = [[null, null], [null, null]];
      let rcGtaoNaniteBg = [null, null, null], rcMergeNaniteBg = null, rtSdfNaniteBg = [null, null, null];
      let partSimNaniteBg = null, partDrawNaniteBg = null, ssrNaniteBgs = [null, null], postNaniteBgs = [null, null];
      let hdrSlot = 0, hasPrevFrame = false, frameSeq = 0;
      let lastCompetitiveMode = false, lastRenderFlags = 0, lastNaniteActive = false;

      const bucketByteOffsets = new Uint32Array(MAX_MESH_ASSETS);
      const bucketedInstBuf = new Float32Array(instBufBytes / 4);

      const destroySized = () => {
        hdrMsaaTex?.destroy(); depthMsaaTex?.destroy(); sceneDepthTex?.destroy();
        hdrTex[0]?.destroy(); hdrTex[1]?.destroy();
        giAoRawTex?.destroy(); giAoMergedTex?.destroy(); rtShadowReflTex?.destroy(); ssrTex?.destroy();
        hwVisTex?.destroy(); hwDepthTex?.destroy(); mergedVisTex?.destroy(); mergedDepthTex?.destroy();
        motionTex?.destroy(); naniteRawHdrTex?.destroy();
        visSwDepthBuf?.destroy(); visSwIdBuf?.destroy();
        for (const t of bloomDown) t?.destroy();
        for (const t of bloomUp) t?.destroy();
        bloomDown = []; bloomUp = [];
      };

      return {
        isV4: true,
        flatLayer,
        rich,
        isV5: hasSvtNormalSlot || hasParticlesPass || hasSsrPass,
        isV6: hasArenaSkinSlots && hasRtSdfPass,
        isV8: hasWave8Pipeline,
        hasGpuSkinning: hasArenaSkinSlots,
        hasRtSdfPass,
        hasNaniteVisbuf: hasWave8Pipeline,
        hasNbSvt: Boolean(svtAtlas?.nbSvtBlocksBuf),
        hasTsrMotion: hasWave8Pipeline,
        hasGpuPcg: hasPcgScatterPipeline,
        nbSvtVramKb: svtAtlas?.nbSvtVramKb || 0,
        rtMode: hasRtSdfPass ? 1 : 0,
        get lastCompetitiveMode() { return lastCompetitiveMode; },
        get lastRenderFlags() { return lastRenderFlags; },
        get lastNaniteActive() { return lastNaniteActive; },
        get lastPcgActive() { return lastPcgActive; },
        uniformBuf,
        instBuf,
        lightBuf,
        resetHistory(seq = 0) {
          hdrSlot = 0;
          hasPrevFrame = false;
          hasPrevInst = false;
          frameSeq = seq >>> 0;
          if (particlesBuf) {
            device.queue.writeBuffer(particlesBuf, 0, new Uint8Array(MAX_GPU_PARTICLES * 48));
          }
          if (partAliveBuf) {
            device.queue.writeBuffer(partAliveBuf, 0, zeroPartAlive);
          }
        },
        resize(w, h) {
          destroySized();
          rtW = w; rtH = h;
          hdrSlot = 0; hasPrevFrame = false; hasPrevInst = false; frameSeq = 0;
          const hw = Math.max(1, w >> 1);
          const hh = Math.max(1, h >> 1);

          hdrMsaaTex = device.createTexture({
            size: [w, h], sampleCount: 4, format: hdrFormat,
            usage: GPUTextureUsage.RENDER_ATTACHMENT,
          });
          depthMsaaTex = device.createTexture({
            size: [w, h], sampleCount: 4, format: "depth32float",
            usage: GPUTextureUsage.RENDER_ATTACHMENT,
          });
          sceneDepthTex = device.createTexture({
            size: [w, h], format: "depth32float",
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
          });
          for (let s = 0; s < 2; s++) {
            hdrTex[s] = device.createTexture({
              size: [w, h], format: hdrFormat,
              usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
            });
          }
          giAoRawTex = device.createTexture({
            size: [hw, hh], format: hdrFormat,
            usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
          });
          giAoMergedTex = device.createTexture({
            size: [hw, hh], format: hdrFormat,
            usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
          });
          rich?.resize(sceneDepthTex, giAoRawTex, giAoMergedTex, vsmAtlasTex);
          if (hasRtSdfPass) {
            rtShadowReflTex = device.createTexture({
              size: [Math.max(1, (w + 1) >> 1), Math.max(1, (h + 1) >> 1)],
              format: hdrFormat,
              usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
            });
          }
          if (hasSsrPass) {
            ssrTex = device.createTexture({
              size: [hw, hh], format: hdrFormat,
              usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
            });
          }

          let mw = hw, mh = hh;
          for (let m = 0; m < BLOOM_MIPS; m++) {
            bloomDown.push(device.createTexture({
              size: [mw, mh], format: hdrFormat,
              usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
            }));
            if (m < BLOOM_MIPS - 1) {
              bloomUp.push(device.createTexture({
                size: [mw, mh], format: hdrFormat,
                usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
              }));
            }
            mw = Math.max(1, mw >> 1);
            mh = Math.max(1, mh >> 1);
          }

          hizBg = device.createBindGroup({
            layout: hizBgl,
            entries: [
              { binding: 1, resource: sceneDepthTex.createView() },
              { binding: 2, resource: { buffer: hizBuf } },
              { binding: 3, resource: { buffer: tileDepthBuf } },
            ],
          });
          vsmFbBg = device.createBindGroup({
            layout: vsmFbBgl,
            entries: [
              { binding: 0, resource: { buffer: uniformBuf } },
              { binding: 3, resource: sceneDepthTex.createView() },
              { binding: 4, resource: { buffer: vsmPageFlagsBuf } },
            ],
          });
          // rcGtaoBg[0] = first frame (fallbackBlack16f), [1] = prev hdrTex[0], [2] = prev hdrTex[1]
          rcGtaoBg = [
            device.createBindGroup({
              layout: rcGtaoBgl,
              entries: [
                { binding: 0, resource: { buffer: uniformBuf } },
                { binding: 1, resource: sceneDepthTex.createView() },
                { binding: 2, resource: fallbackBlack16f.createView() },
                { binding: 3, resource: { buffer: lightBuf } },
                { binding: 4, resource: giAoRawTex.createView() },
              ],
            }),
            device.createBindGroup({
              layout: rcGtaoBgl,
              entries: [
                { binding: 0, resource: { buffer: uniformBuf } },
                { binding: 1, resource: sceneDepthTex.createView() },
                { binding: 2, resource: hdrTex[0].createView() },
                { binding: 3, resource: { buffer: lightBuf } },
                { binding: 4, resource: giAoRawTex.createView() },
              ],
            }),
            device.createBindGroup({
              layout: rcGtaoBgl,
              entries: [
                { binding: 0, resource: { buffer: uniformBuf } },
                { binding: 1, resource: sceneDepthTex.createView() },
                { binding: 2, resource: hdrTex[1].createView() },
                { binding: 3, resource: { buffer: lightBuf } },
                { binding: 4, resource: giAoRawTex.createView() },
              ],
            }),
          ];
          rcMergeBg = device.createBindGroup({
            layout: rcMergeBgl,
            entries: [
              { binding: 0, resource: { buffer: uniformBuf } },
              { binding: 1, resource: sceneDepthTex.createView() },
              { binding: 2, resource: giAoRawTex.createView() },
              { binding: 4, resource: giAoMergedTex.createView() },
            ],
          });
          if (hasRtSdfPass && rtSdfBgl && rtShadowReflTex) {
            rtSdfBg = [fallbackBlack16f, hdrTex[0], hdrTex[1]].map((prevT) => device.createBindGroup({
              layout: rtSdfBgl,
              entries: [
                { binding: 0, resource: { buffer: uniformBuf } },
                { binding: 1, resource: sceneDepthTex.createView() },
                { binding: 2, resource: prevT.createView() },
                { binding: 3, resource: { buffer: sdfOccluderBuf } },
                { binding: 4, resource: { buffer: lightBuf } },
                { binding: 5, resource: rtShadowReflTex.createView() },
              ],
            }));
          }
          const pbrBgEntries = [
            { binding: 0, resource: { buffer: uniformBuf } },
            { binding: 1, resource: { buffer: instBuf, offset: 0, size: instSliceBytes } },
            { binding: 2, resource: { buffer: lightBuf } },
            { binding: 3, resource: vsmAtlasTex.createView() },
            { binding: 4, resource: linearClamp },
            { binding: 5, resource: giAoMergedTex.createView() },
            { binding: 6, resource: activeSvtAtlasTex.createView() },
            { binding: 7, resource: activeSvtIndirTex.createView() },
            { binding: 8, resource: { buffer: restirCurBuf } },
          ];
          if (hasSvtNormalSlot) {
            pbrBgEntries.push({ binding: 9, resource: activeSvtNormalTex.createView() });
          }
          if (hasArenaRtSlot) {
            pbrBgEntries.push({ binding: 10, resource: (rtShadowReflTex || fallbackRt16f).createView() });
          }
          if (hasArenaSkinSlots) {
            pbrBgEntries.push(
              { binding: 11, resource: { buffer: meshPool.skinWeightBuf } },
              { binding: 12, resource: { buffer: bonePaletteBuf } },
            );
          }
          pbrBg = device.createBindGroup({ layout: pbrBgl, entries: pbrBgEntries });

          if (hasParticlesPass && partSimBgl && partDrawBgl) {
            partSimBg = device.createBindGroup({
              layout: partSimBgl,
              entries: [
                { binding: 0, resource: { buffer: uniformBuf } },
                { binding: 1, resource: { buffer: partSimUniformBuf } },
                { binding: 2, resource: { buffer: partEmitterBuf } },
                { binding: 3, resource: sceneDepthTex.createView() },
                { binding: 4, resource: { buffer: particlesBuf } },
                { binding: 5, resource: { buffer: partAliveBuf } },
              ],
            });
            partDrawBg = device.createBindGroup({
              layout: partDrawBgl,
              entries: [
                { binding: 0, resource: { buffer: uniformBuf } },
                { binding: 3, resource: sceneDepthTex.createView() },
                { binding: 6, resource: { buffer: particlesBuf } },
              ],
            });
          }

          if (hasSsrPass && ssrBgl && ssrTex) {
            for (let s = 0; s < 2; s++) {
              ssrBgs[s] = device.createBindGroup({
                layout: ssrBgl,
                entries: [
                  { binding: 0, resource: { buffer: uniformBuf } },
                  { binding: 1, resource: hdrTex[s].createView() },
                  { binding: 2, resource: sceneDepthTex.createView() },
                  { binding: 4, resource: linearClamp },
                  { binding: 6, resource: ssrTex.createView() },
                ],
              });
            }
          }

          bloomDownBgs = [[], []];
          for (let s = 0; s < 2; s++) {
            for (let m = 0; m < BLOOM_MIPS; m++) {
              const srcTex = m === 0 ? hdrTex[s] : bloomDown[m - 1];
              bloomDownBgs[s].push(device.createBindGroup({
                layout: bloomDownBgl,
                entries: [
                  { binding: 0, resource: { buffer: uniformBuf } },
                  { binding: 1, resource: srcTex.createView() },
                  { binding: 4, resource: linearClamp },
                  { binding: 6, resource: bloomDown[m].createView() },
                ],
              }));
            }
          }
          bloomUpBgs = [];
          for (let m = 0; m < BLOOM_MIPS - 1; m++) {
            const lowerTex = m === BLOOM_MIPS - 2 ? bloomDown[m + 1] : bloomUp[m + 1];
            bloomUpBgs.push(device.createBindGroup({
              layout: bloomUpBgl,
              entries: [
                { binding: 1, resource: bloomDown[m].createView() },
                { binding: 3, resource: lowerTex.createView() },
                { binding: 4, resource: linearClamp },
                { binding: 6, resource: bloomUp[m].createView() },
              ],
            }));
          }
          for (let s = 0; s < 2; s++) {
            const pEntries = [
              { binding: 0, resource: { buffer: uniformBuf } },
              { binding: 1, resource: hdrTex[s].createView() },
              { binding: 2, resource: sceneDepthTex.createView() },
              { binding: 3, resource: bloomUp[0].createView() },
              { binding: 4, resource: linearClamp },
              { binding: 5, resource: vsmAtlasTex.createView() },
            ];
            if (hasSsrPass) {
              pEntries.push({ binding: 7, resource: (ssrTex || fallbackBlack16f).createView() });
            }
            postBgs[s] = device.createBindGroup({ layout: postBgl, entries: pEntries });

            // CompetitiveEsports fast-path post bind group: neutral black bloom & SSR (0 bloom/SSR compute passes!)
            const cEntries = [
              { binding: 0, resource: { buffer: uniformBuf } },
              { binding: 1, resource: hdrTex[s].createView() },
              { binding: 2, resource: sceneDepthTex.createView() },
              { binding: 3, resource: fallbackBlack16f.createView() },
              { binding: 4, resource: linearClamp },
              { binding: 5, resource: vsmAtlasTex.createView() },
            ];
            if (hasSsrPass) {
              cEntries.push({ binding: 7, resource: fallbackBlack16f.createView() });
            }
            postCompBgs[s] = device.createBindGroup({ layout: postBgl, entries: cEntries });
          }

          // Wave 8 Nanite VisBuffer + Motion + TSR resolution-dependent resources & bind groups
          if (hasWave8Pipeline) {
            hwVisTex = device.createTexture({
              size: [w, h], format: "r32uint",
              usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
            });
            hwDepthTex = device.createTexture({
              size: [w, h], format: "depth32float",
              usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
            });
            mergedVisTex = device.createTexture({
              size: [w, h], format: "r32uint",
              usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
            });
            mergedDepthTex = device.createTexture({
              size: [w, h], format: "r32float",
              usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
            });
            motionTex = device.createTexture({
              size: [w, h], format: hdrFormat,
              usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
            });
            naniteRawHdrTex = device.createTexture({
              size: [w, h], format: hdrFormat,
              usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
            });
            const visPxBytes = Math.max(4, w * h * 4);
            visSwDepthBuf = device.createBuffer({ size: visPxBytes, usage: GPUBufferUsage.STORAGE });
            visSwIdBuf = device.createBuffer({ size: visPxBytes, usage: GPUBufferUsage.STORAGE });

            naniteCullBg = device.createBindGroup({
              layout: naniteCullBgl,
              entries: [
                { binding: 0, resource: { buffer: uniformBuf } },
                { binding: 1, resource: { buffer: naniteCullUniformBuf } },
                { binding: 2, resource: mergedDepthTex.createView() },
                { binding: 3, resource: { buffer: naniteInstBuf } },
                { binding: 4, resource: { buffer: meshPool.meshDescBuf } },
                { binding: 5, resource: { buffer: meshPool.naniteClusterBuf } },
                { binding: 6, resource: { buffer: visTasksBuf } },
                { binding: 7, resource: { buffer: queuesPackedBuf } },
                { binding: 8, resource: { buffer: countersAndArgsBuf } },
              ],
            });
            if (hasPcgScatterPipeline && nanitePcgCullUniformBuf) {
              nanitePcgCullBg = device.createBindGroup({
                layout: naniteCullBgl,
                entries: [
                  { binding: 0, resource: { buffer: uniformBuf } },
                  { binding: 1, resource: { buffer: nanitePcgCullUniformBuf } },
                  { binding: 2, resource: mergedDepthTex.createView() },
                  { binding: 3, resource: { buffer: naniteInstBuf } },
                  { binding: 4, resource: { buffer: meshPool.meshDescBuf } },
                  { binding: 5, resource: { buffer: meshPool.naniteClusterBuf } },
                  { binding: 6, resource: { buffer: visTasksBuf } },
                  { binding: 7, resource: { buffer: queuesPackedBuf } },
                  { binding: 8, resource: { buffer: countersAndArgsBuf } },
                ],
              });
            }
            naniteSwClearBg = device.createBindGroup({
              layout: naniteSwClearBgl,
              entries: [
                { binding: 0, resource: { buffer: uniformBuf } },
                { binding: 7, resource: { buffer: visSwDepthBuf } },
                { binding: 8, resource: { buffer: visSwIdBuf } },
              ],
            });
            naniteSwDepthBg = device.createBindGroup({
              layout: naniteSwDepthBgl,
              entries: [
                { binding: 0, resource: { buffer: uniformBuf } },
                { binding: 1, resource: { buffer: naniteInstBuf } },
                { binding: 2, resource: { buffer: meshPool.naniteClusterBuf } },
                { binding: 3, resource: { buffer: visTasksBuf } },
                { binding: 4, resource: { buffer: queuesPackedBuf } },
                { binding: 5, resource: { buffer: meshPool.vBuf } },
                { binding: 6, resource: { buffer: meshPool.nanitePackedTriBuf } },
                { binding: 7, resource: { buffer: visSwDepthBuf } },
              ],
            });
            naniteSwVisBg = device.createBindGroup({
              layout: naniteSwVisBgl,
              entries: [
                { binding: 0, resource: { buffer: uniformBuf } },
                { binding: 1, resource: { buffer: naniteInstBuf } },
                { binding: 2, resource: { buffer: meshPool.naniteClusterBuf } },
                { binding: 3, resource: { buffer: visTasksBuf } },
                { binding: 4, resource: { buffer: queuesPackedBuf } },
                { binding: 5, resource: { buffer: meshPool.vBuf } },
                { binding: 6, resource: { buffer: meshPool.nanitePackedTriBuf } },
                { binding: 7, resource: { buffer: visSwDepthBuf } },
                { binding: 8, resource: { buffer: visSwIdBuf } },
              ],
            });
            naniteVisMergeBg = device.createBindGroup({
              layout: naniteVisMergeBgl,
              entries: [
                { binding: 0, resource: { buffer: uniformBuf } },
                { binding: 7, resource: { buffer: visSwDepthBuf } },
                { binding: 8, resource: { buffer: visSwIdBuf } },
                { binding: 9, resource: hwVisTex.createView() },
                { binding: 10, resource: hwDepthTex.createView() },
                { binding: 11, resource: mergedVisTex.createView() },
                { binding: 12, resource: mergedDepthTex.createView() },
              ],
            });
            naniteShadeBg = device.createBindGroup({
              layout: naniteShadeBgl,
              entries: [
                { binding: 0, resource: { buffer: uniformBuf } },
                { binding: 1, resource: { buffer: svtAtlas?.nbSvtWeightsUboBuf || fallbackNbWeightsUboBuf } },
                { binding: 2, resource: mergedVisTex.createView() },
                { binding: 3, resource: vsmAtlasTex.createView() },
                { binding: 4, resource: giAoMergedTex.createView() },
                { binding: 5, resource: (rtShadowReflTex || fallbackRt16f).createView() },
                { binding: 6, resource: { buffer: naniteInstBuf } },
                { binding: 7, resource: { buffer: nanitePrevInstBuf } },
                { binding: 8, resource: { buffer: visTasksBuf } },
                { binding: 9, resource: { buffer: meshPool.naniteClusterBuf } },
                { binding: 10, resource: { buffer: meshPool.vBuf } },
                { binding: 11, resource: { buffer: meshPool.nanitePackedTriBuf } },
                { binding: 12, resource: { buffer: svtAtlas?.nbSvtBlocksBuf || fallbackNbBlocksBuf } },
                { binding: 13, resource: { buffer: lightBuf } },
                { binding: 14, resource: naniteRawHdrTex.createView() },
                { binding: 15, resource: motionTex.createView() },
              ],
            });
            // naniteTsrBgs[outSlot][hasHistory ? 1 : 0]
            naniteTsrBgs = [0, 1].map((outS) => [fallbackBlack16f, hdrTex[1 - outS]].map((histT) => device.createBindGroup({
              layout: naniteTsrBgl,
              entries: [
                { binding: 0, resource: { buffer: uniformBuf } },
                { binding: 1, resource: naniteRawHdrTex.createView() },
                { binding: 2, resource: motionTex.createView() },
                { binding: 3, resource: mergedDepthTex.createView() },
                { binding: 4, resource: histT.createView() },
                { binding: 5, resource: linearClamp },
                { binding: 6, resource: hdrTex[outS].createView() },
              ],
            })));
            // Parallel GI/RT/Particle/SSR/Post bind groups reading `mergedDepthTex` (`r32float` unfilterable-float)
            rcGtaoNaniteBg = [fallbackBlack16f, hdrTex[0], hdrTex[1]].map((prevT) => device.createBindGroup({
              layout: rcGtaoBgl,
              entries: [
                { binding: 0, resource: { buffer: uniformBuf } },
                { binding: 1, resource: mergedDepthTex.createView() },
                { binding: 2, resource: prevT.createView() },
                { binding: 3, resource: { buffer: lightBuf } },
                { binding: 4, resource: giAoRawTex.createView() },
              ],
            }));
            rcMergeNaniteBg = device.createBindGroup({
              layout: rcMergeBgl,
              entries: [
                { binding: 0, resource: { buffer: uniformBuf } },
                { binding: 1, resource: mergedDepthTex.createView() },
                { binding: 2, resource: giAoRawTex.createView() },
                { binding: 4, resource: giAoMergedTex.createView() },
              ],
            });
            if (hasRtSdfPass && rtSdfBgl && rtShadowReflTex) {
              rtSdfNaniteBg = [fallbackBlack16f, hdrTex[0], hdrTex[1]].map((prevT) => device.createBindGroup({
                layout: rtSdfBgl,
                entries: [
                  { binding: 0, resource: { buffer: uniformBuf } },
                  { binding: 1, resource: mergedDepthTex.createView() },
                  { binding: 2, resource: prevT.createView() },
                  { binding: 3, resource: { buffer: sdfOccluderBuf } },
                  { binding: 4, resource: { buffer: lightBuf } },
                  { binding: 5, resource: rtShadowReflTex.createView() },
                ],
              }));
            }
            if (hasParticlesPass && partSimBgl && partDrawBgl) {
              partSimNaniteBg = device.createBindGroup({
                layout: partSimBgl,
                entries: [
                  { binding: 0, resource: { buffer: uniformBuf } },
                  { binding: 1, resource: { buffer: partSimUniformBuf } },
                  { binding: 2, resource: { buffer: partEmitterBuf } },
                  { binding: 3, resource: mergedDepthTex.createView() },
                  { binding: 4, resource: { buffer: particlesBuf } },
                  { binding: 5, resource: { buffer: partAliveBuf } },
                ],
              });
              partDrawNaniteBg = device.createBindGroup({
                layout: partDrawBgl,
                entries: [
                  { binding: 0, resource: { buffer: uniformBuf } },
                  { binding: 3, resource: mergedDepthTex.createView() },
                  { binding: 6, resource: { buffer: particlesBuf } },
                ],
              });
            }
            if (hasSsrPass && ssrBgl && ssrTex) {
              for (let s = 0; s < 2; s++) {
                ssrNaniteBgs[s] = device.createBindGroup({
                  layout: ssrBgl,
                  entries: [
                    { binding: 0, resource: { buffer: uniformBuf } },
                    { binding: 1, resource: hdrTex[s].createView() },
                    { binding: 2, resource: mergedDepthTex.createView() },
                    { binding: 4, resource: linearClamp },
                    { binding: 6, resource: ssrTex.createView() },
                  ],
                });
              }
            }
            for (let s = 0; s < 2; s++) {
              const nPostEntries = [
                { binding: 0, resource: { buffer: uniformBuf } },
                { binding: 1, resource: hdrTex[s].createView() },
                { binding: 2, resource: mergedDepthTex.createView() },
                { binding: 3, resource: bloomUp[0].createView() },
                { binding: 4, resource: linearClamp },
                { binding: 5, resource: vsmAtlasTex.createView() },
              ];
              if (hasSsrPass) {
                nPostEntries.push({ binding: 7, resource: (ssrTex || fallbackBlack16f).createView() });
              }
              postNaniteBgs[s] = device.createBindGroup({ layout: postBgl, entries: nPostEntries });
            }
          }
        },
        render(ctx, uView, sortedScratch, copiedInst, lView, counts, offsets, emitterView = null, emitterCount = 0, boneView = null, boneCount = 0, sdfView = null, sdfCount = 0, rawInstView = null) {
          // Wave 7: unpack bit-2 CompetitiveEsports from FrameUniforms.reserved0.z (uView[78])
          const zInt = uView[78] >= 0 ? Math.floor(uView[78]) : 0;
          const isCompetitive = ((zInt >>> 2) & 1) !== 0;
          // Rich lighting of new games: lamp shadows, dark corners and shine
          const isRich = isCompetitive && Boolean(rich) && (zInt & 24) === 24;
          const useNaniteV8 = hasWave8Pipeline && !isCompetitive
            && meshPool.naniteClusterCount > 0 && Boolean(svtAtlas?.nbSvtBlocksBuf);
          const useGpuPcg = useNaniteV8 && hasPcgScatterPipeline;
          lastPcgActive = useGpuPcg;

          // Stamp exact active Wave 4..10 render_flags matching Metal 4 / Vulkan 1.4 / DX12
          // (253855 HW / 249759 SW when GPU PCG is active; 122783 / 118687 before pcg_scatter.slang.wgsl is emitted).
          const activeFlags = isCompetitive
            ? (PORA_FLAG_MEGA_GEOM | PORA_FLAG_VSM | PORA_FLAG_HDR_POST
              | (svtAtlas?.atlasTex ? PORA_FLAG_SVT_ATLAS : 0)
              | (hasSvtNormalSlot && svtAtlas?.normalTex ? PORA_FLAG_SVT_NORMAL : 0)
              | (hasArenaSkinSlots ? PORA_FLAG_GPU_SKINNING : 0)
              | (isRich ? PORA_FLAG_RC_GI_AO : 0)
              | PORA_FLAG_COMPETITIVE_ESPORTS)
            : (PORA_FLAG_MEGA_GEOM | PORA_FLAG_VSM | PORA_FLAG_RESTIR
              | PORA_FLAG_RC_GI_AO | PORA_FLAG_HDR_POST
              | (svtAtlas?.atlasTex ? PORA_FLAG_SVT_ATLAS : 0)
              | (hasSvtNormalSlot && svtAtlas?.normalTex ? PORA_FLAG_SVT_NORMAL : 0)
              | (hasParticlesPass ? PORA_FLAG_GPU_PARTICLES : 0)
              | (hasSsrPass ? PORA_FLAG_SSR : 0)
              | (hasArenaSkinSlots ? PORA_FLAG_GPU_SKINNING : 0)
              | (hasRtSdfPass ? PORA_FLAG_RT_SHADOWS_REFL : 0)
              | (useNaniteV8 ? (PORA_FLAG_NANITE_VISBUF | PORA_FLAG_NB_SVT | PORA_FLAG_TSR_MOTION) : 0)
              | (useGpuPcg ? PORA_FLAG_GPU_PCG : 0));
          lastCompetitiveMode = isCompetitive;
          lastRenderFlags = activeFlags;
          lastNaniteActive = useNaniteV8;

          const clampedBones = Math.min(boneCount, MAX_SKIN_BONES);
          if (boneView && clampedBones > 0) {
            device.queue.writeBuffer(bonePaletteBuf, 0, boneView, 0, clampedBones * 12);
          }
          const clampedSdf = isCompetitive ? 0 : Math.min(sdfCount, MAX_SDF_OCCLUDERS);
          if (!isCompetitive && sdfView && clampedSdf > 0) {
            device.queue.writeBuffer(sdfOccluderBuf, 0, sdfView, 0, clampedSdf * 8);
          }

          const uCopy = new Float32Array(uView);
          uCopy[56] = rtW;
          uCopy[57] = rtH;
          if (svtAtlas) {
            uCopy[72] = 1.0; // steady-state avg_mip_blend matching ArenaGame.new
            uCopy[73] = svtAtlas.tilePx;
          }
          uCopy[75] = activeFlags;
          if (isCompetitive) {
            // In new games (bit 3) this says how wet the ground is
            if ((zInt & 8) === 0) uCopy[66] = 0.0;  // bloom_intensity = 0
            uCopy[76] = 0.0;  // ssr_strength = 0
            uCopy[77] = 0.38; // godray_strength = 0, crisp RCAS sharpen = 0.38
            uCopy[79] = meshPool.meshCount;
          } else if (hasRtSdfPass) {
            const origR0w = uCopy[79] >= 0 ? (Math.round(uCopy[79]) >>> 0) : 0;
            const reflQIn = (origR0w >>> 16) & 0xFF;
            const rtReflQ = reflQIn > 0 ? reflQIn : (Math.round(0.72 * 255) & 0xFF);
            uCopy[79] = (meshPool.meshCount & 0xFF) | ((clampedSdf & 0xFF) << 8) | (rtReflQ << 16);
          } else {
            uCopy[79] = meshPool.meshCount;
          }
          device.queue.writeBuffer(uniformBuf, 0, uCopy);

          const clampedEmitters = Math.min(emitterCount, MAX_PARTICLE_EMITTERS);
          const activeParticles = clampedEmitters > 6 ? MAX_GPU_PARTICLES : 2048;
          if (!isCompetitive && hasParticlesPass && partEmitterBuf && partSimUniformBuf && partAliveBuf) {
            if (emitterView && clampedEmitters > 0) {
              device.queue.writeBuffer(partEmitterBuf, 0, emitterView, 0, clampedEmitters * 8);
            }
            const dtRaw = uCopy[78] - Math.floor(Math.max(uCopy[78], 0));
            const dtPart = dtRaw > 0.0005 ? dtRaw : FIXED_DT;
            const simU = new Float32Array([
              0.85, 0.12, 0.35, dtPart,
              clampedEmitters, activeParticles, 0.0, frameSeq & 0xFFFF,
            ]);
            device.queue.writeBuffer(partSimUniformBuf, 0, simU);
            device.queue.writeBuffer(partAliveBuf, 0, zeroPartAlive);
          }

          // Pack aligned per-mesh instance buckets (dynamic offset -> iid starts at 0 per mesh, matching Metal/Vulkan!)
          let bytePos = 0;
          for (let m = 0; m < meshPool.meshCount; m++) {
            bucketByteOffsets[m] = bytePos;
            const cnt = counts[m];
            if (cnt > 0) {
              const srcOff = offsets[m] * 16;
              bucketedInstBuf.set(sortedScratch.subarray(srcOff, srcOff + cnt * 16), bytePos / 4);
            }
            const bsz = Math.max(1, cnt) * 64;
            bytePos += Math.ceil(bsz / align) * align;
          }
          if (bytePos > 0) {
            device.queue.writeBuffer(instBuf, 0, bucketedInstBuf, 0, bytePos / 4);
          }
          device.queue.writeBuffer(lightBuf, 0, lView);
          device.queue.writeBuffer(drawCounterBuf, 0, zero64);
          device.queue.writeBuffer(vsmPageFlagsBuf, 0, zero256);

          const lightCount = Math.min(Math.round(uCopy[58]), MAX_LIGHTS);
          const cu = new Float32Array([
            uCopy[32], uCopy[33], uCopy[34], rtH * 0.85,
            1.0, meshPool.clusterCount, 4096, frameSeq & 0xFFFF,
            RESTIR_COLS, RESTIR_ROWS, 0.0, 1.0 / 60.0,
            0.0, 0.0, 0.0, 0.0,
          ]);
          device.queue.writeBuffer(cullUniformBuf, 0, cu);

          const ruA = new Float32Array([
            uCopy[32], uCopy[33], uCopy[34], 0.0018,
            0.0, meshPool.clusterCount, lightCount, frameSeq & 0xFFFF,
            RESTIR_COLS, RESTIR_ROWS, hasPrevFrame ? 1.0 : 0.0, 1.0 / 60.0,
            0.0, 0.0, 0.0, 0.0,
          ]);
          const ruB = new Float32Array(ruA);
          ruB[4] = 1.0;
          device.queue.writeBuffer(restirUniformA, 0, ruA);
          device.queue.writeBuffer(restirUniformB, 0, ruB);

          const enc = device.createCommandEncoder();

          if (useNaniteV8) {
            // =================================================================
            // Wave 8 Full Nanite SW+HW VisBuffer + 8:1 NB-SVT + Clean-Room TSR
            // =================================================================
            const flatInst = rawInstView || sortedScratch;
            const nInst = Math.min(copiedInst, MAX_INSTANCES);
            if (nInst > 0) {
              device.queue.writeBuffer(naniteInstBuf, 0, flatInst, 0, nInst * 16);
              if (!hasPrevInst) {
                for (let ii = 0; ii < nInst; ii++) {
                  const s = ii * 16, d = ii * 8;
                  prevInstScratch[d + 0] = flatInst[s + 0];
                  prevInstScratch[d + 1] = flatInst[s + 1];
                  prevInstScratch[d + 2] = flatInst[s + 2];
                  prevInstScratch[d + 3] = flatInst[s + 3];
                  prevInstScratch[d + 4] = flatInst[s + 4];
                  prevInstScratch[d + 5] = flatInst[s + 5];
                  prevInstScratch[d + 6] = flatInst[s + 6];
                  prevInstScratch[d + 7] = 0.0;
                }
              }
              device.queue.writeBuffer(nanitePrevInstBuf, 0, prevInstScratch, 0, nInst * 8);
              for (let ii = 0; ii < nInst; ii++) {
                const s = ii * 16, d = ii * 8;
                prevInstScratch[d + 0] = flatInst[s + 0];
                prevInstScratch[d + 1] = flatInst[s + 1];
                prevInstScratch[d + 2] = flatInst[s + 2];
                prevInstScratch[d + 3] = flatInst[s + 3];
                prevInstScratch[d + 4] = flatInst[s + 4];
                prevInstScratch[d + 5] = flatInst[s + 5];
                prevInstScratch[d + 6] = flatInst[s + 6];
                prevInstScratch[d + 7] = 0.0;
              }
              hasPrevInst = true;
            }

            const clStride = Math.max(1, meshPool.naniteClusterStride);
            const totalPairs = nInst * clStride;
            // Exact focal projection factor `proj_y = 0.5 * H * ||row1(VP)||` (bit-identical to Metal/Vulkan/DX12)
            const row1N = Math.hypot(uCopy[1], uCopy[5], uCopy[9]);
            const projY = row1N > 0.1 ? 0.5 * rtH * row1N : 1.09 * rtH;
            let vpDiff = 0.0;
            if (hasPrevFrame) {
              for (let k = 0; k < 16; k++) {
                vpDiff += Math.abs(uCopy[k] - uCopy[80 + k]);
              }
            }
            const enableHiz = hasPrevFrame && vpDiff <= 0.08;
            const cullBufData = new ArrayBuffer(64);
            const cullF32 = new Float32Array(cullBufData);
            const cullU32 = new Uint32Array(cullBufData);
            cullF32[0] = projY;
            cullF32[1] = 1.0;
            cullF32[2] = 32.0;
            cullF32[3] = totalPairs;
            cullU32[4] = rtW;
            cullU32[5] = rtH;
            cullU32[6] = MAX_NANITE_VIS_CLUSTERS;
            cullU32[7] = meshPool.vertexCount;
            cullU32[8] = nInst;
            cullU32[9] = meshPool.meshCount;
            cullU32[10] = meshPool.naniteClusterCount;
            cullU32[11] = enableHiz ? 1 : 0;
            device.queue.writeBuffer(naniteCullUniformBuf, 0, cullBufData);

            // Clear indirect counters & args buffer to zero
            enc.clearBuffer(countersAndArgsBuf, 0, NANITE_COUNTERS_UINTS * 4);
            enc.clearBuffer(naniteIndirectArgsBuf, 0, 40);

            // Pass N-1 (Wave 10): Fixed-slot 24x24 GPU PCG scatter (writes [nInst..nInst+576))
            // Params match `packages/pora_metal/mac/pora_metal.m:fill_pcg_scatter_params` bit-for-bit!
            if (useGpuPcg && pcgScatterPso && pcgScatterBg && pcgScatterUniformBuf) {
              const cellSize = 4.5;
              let pcgCx = uCopy[60];
              let pcgCz = uCopy[62];
              if (Math.abs(pcgCx) + Math.abs(pcgCz) < 1e-4) {
                pcgCx = uCopy[32];
                pcgCz = uCopy[34];
              }
              const snapX = Math.floor(pcgCx / cellSize) * cellSize;
              const snapZ = Math.floor(pcgCz / cellSize) * cellSize;
              const pcgBiome = Number(globalThis.__PORA_ACTIVE_BIOME_ID || 0);
              const pcgSeedLo = (globalThis.__PORA_ACTIVE_SEED_LO || 2026) >>> 0;
              const pcgWater = pcgBiome === 1 ? 0.0 : pcgBiome === 2 ? -0.35 : -1.65;
              const pcgDensity = pcgBiome === 1 ? 0.46 : pcgBiome === 2 ? 0.34 : 0.44;
              const pcgMaxSlopeNy = pcgBiome === 1 ? 0.74 : pcgBiome === 2 ? 0.78 : 0.72;
              const pcgBuf = new ArrayBuffer(64);
              const pf = new Float32Array(pcgBuf);
              const pu = new Uint32Array(pcgBuf);
              pf[0] = snapX; pf[1] = snapZ; pf[2] = cellSize; pf[3] = pcgSeedLo & 0xFFFF;
              pf[4] = pcgBiome; pf[5] = pcgWater; pf[6] = pcgDensity; pf[7] = pcgMaxSlopeNy;
              pu[8] = W10_PCG_GRID_DIM; pu[9] = nInst; pu[10] = pcgSeedLo; pu[11] = 0;
              pu[12] = 20; pu[13] = 17; pu[14] = 22; pu[15] = 1;
              device.queue.writeBuffer(pcgScatterUniformBuf, 0, pcgBuf);

              const cPcg = enc.beginComputePass();
              cPcg.setPipeline(pcgScatterPso);
              cPcg.setBindGroup(0, pcgScatterBg);
              cPcg.dispatchWorkgroups(Math.ceil(W10_PCG_MAX_INSTANCES / 64), 1, 1);
              cPcg.end();

              if (nanitePcgCullUniformBuf && nanitePcgCullBg) {
                const pcgClStride = Math.max(1, Math.min(80, meshPool.naniteClusterStride));
                const pcgPairs = W10_PCG_MAX_INSTANCES * pcgClStride;
                const pcgCullData = new ArrayBuffer(64);
                const pcf = new Float32Array(pcgCullData);
                const pcu = new Uint32Array(pcgCullData);
                pcf[0] = projY; pcf[1] = 1.0; pcf[2] = 32.0; pcf[3] = pcgPairs;
                pcu[4] = rtW; pcu[5] = rtH; pcu[6] = MAX_NANITE_VIS_CLUSTERS; pcu[7] = meshPool.vertexCount;
                pcu[8] = W10_PCG_MAX_INSTANCES; pcu[9] = meshPool.meshCount; pcu[10] = meshPool.naniteClusterCount; pcu[11] = enableHiz ? 1 : 0;
                // reserved_pad = (inst_offset_f, cl_stride_override_f, 0.0, 0.0)
                pcf[12] = nInst; pcf[13] = pcgClStride; pcf[14] = 0.0; pcf[15] = 0.0;
                device.queue.writeBuffer(nanitePcgCullUniformBuf, 0, pcgCullData);
              }
            }

            // Pass N0a: Nanite Continuous DAG Cut Cull (base + PCG slots) -> copy indirect args [5..14] -> Pass N0b: Pre-Skinning
            if (totalPairs > 0) {
              const cn0 = enc.beginComputePass();
              cn0.setPipeline(naniteCullPso);
              cn0.setBindGroup(0, naniteCullBg);
              cn0.dispatchWorkgroups(Math.ceil(totalPairs / 64), 1, 1);
              if (useGpuPcg && nanitePcgCullBg) {
                const pcgClStride = Math.max(1, Math.min(80, meshPool.naniteClusterStride));
                cn0.setBindGroup(0, nanitePcgCullBg);
                cn0.dispatchWorkgroups(Math.ceil((W10_PCG_MAX_INSTANCES * pcgClStride) / 64), 1, 1);
              }
              cn0.end();

              enc.copyBufferToBuffer(countersAndArgsBuf, 20, naniteIndirectArgsBuf, 0, 40);

              const cn0b = enc.beginComputePass();
              cn0b.setPipeline(naniteSkinPso);
              cn0b.setBindGroup(0, naniteSkinBg);
              cn0b.dispatchWorkgroupsIndirect(naniteIndirectArgsBuf, 0);
              cn0b.end();
            }

            // Pass 1: 2048^2 VSM Depth Atlas (skip floor mesh ID 5)
            const vsmPass = enc.beginRenderPass({
              colorAttachments: [],
              depthStencilAttachment: {
                view: vsmAtlasTex.createView(),
                depthLoadOp: "clear",
                depthStoreOp: "store",
                depthClearValue: 1.0,
              },
            });
            vsmPass.setPipeline(vsmPso);
            vsmPass.setVertexBuffer(0, meshPool.vBuf);
            vsmPass.setIndexBuffer(meshPool.idxBuf, "uint32");
            for (let m = 0; m < meshPool.meshCount; m++) {
              const skip = m === 3 || m === 11 || m === 25 || m === 26;
              if (counts[m] === 0 || skip) continue;
              vsmPass.setBindGroup(0, vsmBg, [bucketByteOffsets[m]]);
              vsmPass.drawIndexed(meshPool.ranges[m].count, counts[m], meshPool.ranges[m].first, 0, 0);
            }
          vsmPass.end();

            // Pass N1a: Clear SW VisBuffer + Pass N1b: HW VisBuffer Indirect Draw
            const cClear = enc.beginComputePass();
            cClear.setPipeline(naniteSwClearPso);
            cClear.setBindGroup(0, naniteSwClearBg);
            cClear.dispatchWorkgroups(Math.ceil(rtW / 8), Math.ceil(rtH / 8), 1);
            cClear.end();

            const hwVisPass = enc.beginRenderPass({
              colorAttachments: [{
                view: hwVisTex.createView(),
                loadOp: "clear",
                storeOp: "store",
                clearValue: { r: 0, g: 0, b: 0, a: 0 },
              }],
              depthStencilAttachment: {
                view: hwDepthTex.createView(),
                depthLoadOp: "clear",
                depthStoreOp: "store",
                depthClearValue: 1.0,
              },
            });
            hwVisPass.setPipeline(naniteHwVisPso);
            hwVisPass.setBindGroup(0, naniteHwVisBg);
            hwVisPass.drawIndirect(naniteIndirectArgsBuf, 12);
            hwVisPass.end();

            // Pass N1c..N1e: 2-Pass SW Compute Rasterizer + SW/HW Depth-Winning VisBuffer Merge
            const cRast = enc.beginComputePass();
            cRast.setPipeline(naniteSwDepthPso);
            cRast.setBindGroup(0, naniteSwDepthBg);
            cRast.dispatchWorkgroupsIndirect(naniteIndirectArgsBuf, 28);
            cRast.setPipeline(naniteSwVisPso);
            cRast.setBindGroup(0, naniteSwVisBg);
            cRast.dispatchWorkgroupsIndirect(naniteIndirectArgsBuf, 28);
            cRast.setPipeline(naniteVisMergePso);
            cRast.setBindGroup(0, naniteVisMergeBg);
            cRast.dispatchWorkgroups(Math.ceil(rtW / 8), Math.ceil(rtH / 8), 1);
            cRast.end();

            // Pass 4 + 4B: Radiance Cascades GI / GTAO + SW SDF RT (reading mergedDepthTex)
            const cGi = enc.beginComputePass();
            const gw = Math.ceil(Math.max(1, rtW >> 1) / 8);
            const gh = Math.ceil(Math.max(1, rtH >> 1) / 8);
            const prevHdrIdx = hasPrevFrame ? (1 - hdrSlot) + 1 : 0;
            cGi.setPipeline(rcGtaoPso);
            cGi.setBindGroup(0, rcGtaoNaniteBg[prevHdrIdx]);
            cGi.dispatchWorkgroups(gw, gh, 1);
            cGi.setPipeline(rcMergePso);
            cGi.setBindGroup(0, rcMergeNaniteBg);
            cGi.dispatchWorkgroups(gw, gh, 1);
            if (hasRtSdfPass && rtSdfPso && rtSdfNaniteBg[prevHdrIdx] && rtShadowReflTex) {
              cGi.setPipeline(rtSdfPso);
              cGi.setBindGroup(0, rtSdfNaniteBg[prevHdrIdx]);
              cGi.dispatchWorkgroups(Math.ceil(rtShadowReflTex.width / 8), Math.ceil(rtShadowReflTex.height / 8), 1);
            }
            cGi.end();

            // Pass N2: Deferred Nanite VisBuffer PBR + 8:1 NB-SVT Micro-MLP + RGBA16F Motion Vectors
            const cShade = enc.beginComputePass();
            cShade.setPipeline(naniteShadePso);
            cShade.setBindGroup(0, naniteShadeBg);
            cShade.dispatchWorkgroups(Math.ceil(rtW / 8), Math.ceil(rtH / 8), 1);
            cShade.end();

            // Pass N3: Clean-Room TSR (Catmull-Rom + Karis YCoCg Salvi) -> hdrTex[hdrSlot]
            const cTsr = enc.beginComputePass();
            cTsr.setPipeline(naniteTsrPso);
            cTsr.setBindGroup(0, naniteTsrBgs[hdrSlot][hasPrevFrame ? 1 : 0]);
            cTsr.dispatchWorkgroups(Math.ceil(rtW / 8), Math.ceil(rtH / 8), 1);
            cTsr.end();

            // Pass 5B: GPU Particles (Beauty only)
            const diagMode = uCopy[55];
            if (hasParticlesPass && partSimPso && partDrawPso && diagMode <= 0.5) {
              const cp = enc.beginComputePass();
              cp.setPipeline(partSimPso);
              cp.setBindGroup(0, partSimNaniteBg);
              cp.dispatchWorkgroups(Math.ceil(activeParticles / 64), 1, 1);
              cp.end();
              const pp = enc.beginRenderPass({
                colorAttachments: [{ view: hdrTex[hdrSlot].createView(), loadOp: "load", storeOp: "store" }],
              });
              pp.setPipeline(partDrawPso);
              pp.setBindGroup(0, partDrawNaniteBg);
              pp.draw(activeParticles * 6, 1, 0, 0);
              pp.end();
            }

            // Pass 6: Half-Res SSR + 5-Mip Dual-Kawase Bloom + AgX + RCAS
            if (diagMode <= 0.5) {
              const c6 = enc.beginComputePass();
              if (hasSsrPass && ssrPso && ssrNaniteBgs[hdrSlot]) {
                c6.setPipeline(ssrPso);
                c6.setBindGroup(0, ssrNaniteBgs[hdrSlot]);
                c6.dispatchWorkgroups(Math.ceil(Math.max(1, rtW >> 1) / 8), Math.ceil(Math.max(1, rtH >> 1) / 8), 1);
              }
              c6.setPipeline(bloomDownPso);
              for (let m = 0; m < BLOOM_MIPS; m++) {
                const dst = bloomDown[m];
                c6.setBindGroup(0, bloomDownBgs[hdrSlot][m]);
                c6.dispatchWorkgroups(Math.ceil(dst.width / 8), Math.ceil(dst.height / 8), 1);
              }
              c6.setPipeline(bloomUpPso);
              for (let m = BLOOM_MIPS - 2; m >= 0; m--) {
                const dst = bloomUp[m];
                c6.setBindGroup(0, bloomUpBgs[m]);
                c6.dispatchWorkgroups(Math.ceil(dst.width / 8), Math.ceil(dst.height / 8), 1);
              }
              c6.end();
            }

            const postPass = enc.beginRenderPass({
              colorAttachments: [{
                view: ctx.getCurrentTexture().createView(),
                loadOp: "clear",
                storeOp: "store",
                clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 1.0 },
              }],
            });
            postPass.setPipeline(postPso);
            postPass.setBindGroup(0, postNaniteBgs[hdrSlot]);
            postPass.draw(3, 1, 0, 0);
            postPass.end();

            device.queue.submit([enc.finish()]);
            hdrSlot = 1 - hdrSlot;
            hasPrevFrame = true;
            frameSeq++;
            return;
          }

          // Pass 0: GPU Mega Geometry Compute Culling
          if (meshPool.clusterCount > 0) {
            const c0 = enc.beginComputePass();
            c0.setPipeline(megaCullPso);
            c0.setBindGroup(0, megaCullBg);
            c0.dispatchWorkgroups(Math.ceil(meshPool.clusterCount / 64), 1, 1);
            c0.end();
          }

          // Pass 1: 2048^2 VSM Depth Atlas (skip floor mesh ID 5 identically to Metal/Vulkan/DX12)
          const vsmPass = enc.beginRenderPass({
            colorAttachments: [],
            depthStencilAttachment: {
              view: vsmAtlasTex.createView(),
              depthLoadOp: "clear",
              depthStoreOp: "store",
              depthClearValue: 1.0,
            },
          });
          vsmPass.setViewport(0, 0, SUN_SHADOW_PX, SUN_SHADOW_PX, 0, 1);
          vsmPass.setPipeline(vsmPso);
          vsmPass.setVertexBuffer(0, meshPool.vBuf);
          vsmPass.setIndexBuffer(meshPool.idxBuf, "uint32");
          for (let m = 0; m < meshPool.meshCount; m++) {
            const skip = m === 3 || m === 11 || m === 25 || m === 26;
            if (counts[m] === 0 || skip) continue;
            vsmPass.setBindGroup(0, vsmBg, [bucketByteOffsets[m]]);
            vsmPass.drawIndexed(meshPool.ranges[m].count, counts[m], meshPool.ranges[m].first, 0, 0);
          }
          // The lamps go below it
          if (isRich) rich.drawLamps(vsmPass);
          vsmPass.end();

          // Pass 2..4B: Depth Prepass + Hi-Z + VSM Feedback + ReSTIR DI + RC GI/GTAO + SW SDF RT
          // In CompetitiveEsports mode, skip heavy GI/ReSTIR/Hi-Z/RT compute passes entirely (0 draw clear on sceneDepthTex).
          const dpPass = enc.beginRenderPass({
            colorAttachments: [],
            depthStencilAttachment: {
              view: sceneDepthTex.createView(),
              depthLoadOp: "clear",
              depthStoreOp: "store",
              depthClearValue: 1.0,
            },
          });
          if (!isCompetitive || isRich || flatLayer?.needsDepth()) {
            dpPass.setPipeline(dpPso);
            dpPass.setVertexBuffer(0, meshPool.vBuf);
            dpPass.setIndexBuffer(meshPool.idxBuf, "uint32");
            for (let m = 0; m < meshPool.meshCount; m++) {
              if (counts[m] === 0) continue;
              dpPass.setBindGroup(0, dpBg, [bucketByteOffsets[m]]);
              dpPass.drawIndexed(meshPool.ranges[m].count, counts[m], meshPool.ranges[m].first, 0, 0);
            }
          }
          dpPass.end();
          if (isRich) rich.findOpen(enc);

          if (!isCompetitive) {
            const c2 = enc.beginComputePass();
            c2.setPipeline(hizPso);
            c2.setBindGroup(0, hizBg);
            c2.dispatchWorkgroups(Math.ceil(RESTIR_COLS / 8), Math.ceil(RESTIR_ROWS / 8), 1);

            c2.setPipeline(vsmFbPso);
            c2.setBindGroup(0, vsmFbBg);
            c2.dispatchWorkgroups(Math.ceil(Math.ceil(rtW / 4) / 8), Math.ceil(Math.ceil(rtH / 4) / 8), 1);

            // Pass 3: 2-Pass GPU ReSTIR DI MegaLights
            c2.setPipeline(restirPso);
            c2.setBindGroup(0, restirBgA);
            c2.dispatchWorkgroups(Math.ceil(RESTIR_COLS / 8), Math.ceil(RESTIR_ROWS / 8), 1);
            c2.setBindGroup(0, restirBgB);
            c2.dispatchWorkgroups(Math.ceil(RESTIR_COLS / 8), Math.ceil(RESTIR_ROWS / 8), 1);

            // Pass 4: 4-Cascade Radiance Cascades GI + 4-Dir Screen-Space GTAO
            const gw = Math.ceil(Math.max(1, rtW >> 1) / 8);
            const gh = Math.ceil(Math.max(1, rtH >> 1) / 8);
            const prevHdrIdx = hasPrevFrame ? (1 - hdrSlot) + 1 : 0;
            c2.setPipeline(rcGtaoPso);
            c2.setBindGroup(0, rcGtaoBg[prevHdrIdx]);
            c2.dispatchWorkgroups(gw, gh, 1);

            c2.setPipeline(rcMergePso);
            c2.setBindGroup(0, rcMergeBg);
            c2.dispatchWorkgroups(gw, gh, 1);

            // Pass 4B (Wave 6): Deterministic Software SDF RT Shadows & Glossy Reflections (half-res)
            if (hasRtSdfPass && rtSdfPso && rtSdfBg[prevHdrIdx] && rtShadowReflTex) {
              c2.setPipeline(rtSdfPso);
              c2.setBindGroup(0, rtSdfBg[prevHdrIdx]);
              c2.dispatchWorkgroups(
                Math.ceil(rtShadowReflTex.width / 8),
                Math.ceil(rtShadowReflTex.height / 8),
                1,
              );
            }
            c2.end();
          }

          // Pass 5: 4x MSAA FP16 HDR Primary PBR Pass
          const pbrPass = enc.beginRenderPass({
            colorAttachments: [{
              view: hdrMsaaTex.createView(),
              resolveTarget: hdrTex[hdrSlot].createView(),
              loadOp: "clear",
              storeOp: "discard",
              clearValue: { r: 0.02, g: 0.03, b: 0.06, a: 1.0 },
            }],
            depthStencilAttachment: {
              view: depthMsaaTex.createView(),
              depthLoadOp: "clear",
              depthStoreOp: "discard",
              depthClearValue: 1.0,
            },
          });
          pbrPass.setPipeline(skyPso);
          pbrPass.setBindGroup(0, pbrBg, [0]);
          pbrPass.draw(3, 1, 0, 0);

          pbrPass.setPipeline(meshPso);
          pbrPass.setVertexBuffer(0, meshPool.vBuf);
          pbrPass.setIndexBuffer(meshPool.idxBuf, "uint32");
          for (let m = 0; m < meshPool.meshCount; m++) {
            if (counts[m] === 0) continue;
            pbrPass.setBindGroup(0, pbrBg, [bucketByteOffsets[m]]);
            pbrPass.drawIndexed(meshPool.ranges[m].count, counts[m], meshPool.ranges[m].first, 0, 0);
          }
          pbrPass.end();

          // Pass 5B (Wave 5): GPU Compute Particles + Soft-Depth Additive HDR Billboards (Beauty UltraAAA only)
          const diagMode = uCopy[55];
          if (!isCompetitive && hasParticlesPass && partSimPso && partDrawPso && diagMode <= 0.5) {
            const cp = enc.beginComputePass();
            cp.setPipeline(partSimPso);
            cp.setBindGroup(0, partSimBg);
            cp.dispatchWorkgroups(Math.ceil(activeParticles / 64), 1, 1);
            cp.end();

            const pp = enc.beginRenderPass({
              colorAttachments: [{
                view: hdrTex[hdrSlot].createView(),
                loadOp: "load",
                storeOp: "store",
              }],
            });
            pp.setPipeline(partDrawPso);
            pp.setBindGroup(0, partDrawBg);
            pp.draw(activeParticles * 6, 1, 0, 0);
            pp.end();
          }

          // The effects of rich lighting go into the bright picture, so flames shine over their edges
          if (isRich) flatLayer.draw(enc, hdrTex[hdrSlot].createView(), sceneDepthTex, "effects");

          // Pass 6: Half-Res Hi-Z SSR + 5-Mip Dual-Kawase Bloom (UltraAAA Beauty only) + Direct AgX + RCAS
          if ((!isCompetitive || isRich) && diagMode <= 0.5) {
            const c6 = enc.beginComputePass();
            if (!isRich && hasSsrPass && ssrPso && ssrBgs[hdrSlot]) {
              c6.setPipeline(ssrPso);
              c6.setBindGroup(0, ssrBgs[hdrSlot]);
              c6.dispatchWorkgroups(Math.ceil(Math.max(1, rtW >> 1) / 8), Math.ceil(Math.max(1, rtH >> 1) / 8), 1);
            }
            c6.setPipeline(bloomDownPso);
            for (let m = 0; m < BLOOM_MIPS; m++) {
              const dst = bloomDown[m];
              c6.setBindGroup(0, bloomDownBgs[hdrSlot][m]);
              c6.dispatchWorkgroups(Math.ceil(dst.width / 8), Math.ceil(dst.height / 8), 1);
            }
            c6.setPipeline(bloomUpPso);
            for (let m = BLOOM_MIPS - 2; m >= 0; m--) {
              const dst = bloomUp[m];
              c6.setBindGroup(0, bloomUpBgs[m]);
              c6.dispatchWorkgroups(Math.ceil(dst.width / 8), Math.ceil(dst.height / 8), 1);
            }
            c6.end();
          }

          const postPass = enc.beginRenderPass({
            colorAttachments: [{
              view: ctx.getCurrentTexture().createView(),
              loadOp: "clear",
              storeOp: "store",
              clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 1.0 },
            }],
          });
          postPass.setPipeline(postPso);
          postPass.setBindGroup(0, isCompetitive && !isRich ? postCompBgs[hdrSlot] : postBgs[hdrSlot]);
          postPass.draw(3, 1, 0, 0);
          postPass.end();

          flatLayer?.draw(enc, ctx.getCurrentTexture().createView(), sceneDepthTex, isRich ? "rest" : "all");

          // Preserve temporal history buffers for live next frame (UltraAAA only)
          if (!isCompetitive) {
            enc.copyBufferToBuffer(hizBuf, 0, prevHizBuf, 0, RESTIR_TILES * 4);
            enc.copyBufferToBuffer(restirCurBuf, 0, restirPrevBuf, 0, RESTIR_TILES * 32);
          }

          device.queue.submit([enc.finish()]);
          hdrSlot = 1 - hdrSlot;
          hasPrevFrame = true;
          frameSeq++;
        },
      };
    } catch (v4Err) {
      console.warn("WebGPU v4 pipeline unavailable, falling back to arena_pbr.wgsl:", v4Err);
    }
  }

  // Compatible Wave 3/4 parity path using `../shaders/arena_pbr.wgsl` + unified 32B `GpuMeshPool` vertex buffer!
  const wgslSrc = await fetch("../shaders/arena_pbr.wgsl").then((r) => r.text());
  const shaderMod = device.createShaderModule({ code: wgslSrc });
  const bindGroupLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
    ],
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
  const bindGroup = device.createBindGroup({
    layout: bindGroupLayout,
    entries: [
      { binding: 0, resource: { buffer: uniformBuf } },
      { binding: 1, resource: { buffer: instBuf } },
      { binding: 2, resource: { buffer: lightBuf } },
    ],
  });

  const skyPso = device.createRenderPipeline({
    layout: pipelineLayout,
    vertex: { module: shaderMod, entryPoint: "sky_vs" },
    fragment: { module: shaderMod, entryPoint: "sky_fs", targets: [{ format: canvasFormat }] },
    depthStencil: { format: "depth32float", depthWriteEnabled: false, depthCompare: "always" },
    multisample: { count: 4 },
  });

  // Zero-copy 32B `VertexGpu` stride: reads `pos_u.xyz` @ 0 and `norm_v.xyz` @ 16!
  const meshPso = device.createRenderPipeline({
    layout: pipelineLayout,
    vertex: {
      module: shaderMod,
      entryPoint: "arena_vs",
      buffers: [{
        arrayStride: 32,
        attributes: [
          { shaderLocation: 0, offset: 0, format: "float32x3" },
          { shaderLocation: 1, offset: 16, format: "float32x3" },
        ],
      }],
    },
    fragment: { module: shaderMod, entryPoint: "arena_fs", targets: [{ format: canvasFormat }] },
    primitive: { topology: "triangle-list", cullMode: "back", frontFace: "ccw" },
    depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less-equal" },
    multisample: { count: 4 },
  });

  let msaaTex = null, depthTex = null;
  return {
    isV4: false,
    uniformBuf,
    instBuf,
    lightBuf,
    resize(w, h) {
      msaaTex?.destroy();
      depthTex?.destroy();
      msaaTex = device.createTexture({ size: [w, h], sampleCount: 4, format: canvasFormat, usage: GPUTextureUsage.RENDER_ATTACHMENT });
      depthTex = device.createTexture({ size: [w, h], sampleCount: 4, format: "depth32float", usage: GPUTextureUsage.RENDER_ATTACHMENT });
    },
    render(ctx, uView, sortedScratch, copiedInst, lView, counts, offsets) {
      device.queue.writeBuffer(uniformBuf, 0, uView);
      if (copiedInst > 0) device.queue.writeBuffer(instBuf, 0, sortedScratch, 0, copiedInst * 16);
      device.queue.writeBuffer(lightBuf, 0, lView);

      const enc = device.createCommandEncoder();
      const pass = enc.beginRenderPass({
        colorAttachments: [{
          view: msaaTex.createView(),
          resolveTarget: ctx.getCurrentTexture().createView(),
          loadOp: "clear",
          storeOp: "discard",
          clearValue: { r: 0.04, g: 0.05, b: 0.09, a: 1.0 },
        }],
        depthStencilAttachment: {
          view: depthTex.createView(),
          depthLoadOp: "clear",
          depthStoreOp: "discard",
          depthClearValue: 1.0,
        },
      });
      pass.setBindGroup(0, bindGroup);
      pass.setPipeline(skyPso);
      pass.draw(3, 1, 0, 0);

      pass.setPipeline(meshPso);
      pass.setVertexBuffer(0, meshPool.vBuf);
      pass.setIndexBuffer(meshPool.idxBuf, "uint32");
      for (let m = 0; m < meshPool.meshCount; m++) {
        if (counts[m] === 0) continue;
        pass.drawIndexed(meshPool.ranges[m].count, counts[m], meshPool.ranges[m].first, 0, offsets[m]);
      }
      pass.end();
      device.queue.submit([enc.finish()]);
    },
  };
}

/** Uploads meshes. Every argument is bytes laid out like the engine's GPU structs; the last three may be empty. */
export function createMeshPool(device, { vertsBytes, idxsBytes, descsBytes, clustersBytes, skinWeightsBytes, naniteClustersBytes, naniteTrisBytes }) {
  const nVerts = vertsBytes.byteLength / 32, nIdxs = idxsBytes.byteLength / 4, nClusters = clustersBytes.byteLength / 64;
  const nMeshes = Math.min(descsBytes.byteLength / 32, MAX_MESH_ASSETS);
  const nNaniteClusters = naniteClustersBytes.byteLength / 96, nNaniteTris = naniteTrisBytes.byteLength / 4;

  const staticVertBase64 = (nVerts + 63) & ~63;
  const totalVBufBytes = Math.max(vertsBytes.byteLength, (staticVertBase64 + NANITE_SKIN_SCRATCH_VERTS) * 32);
  const vBuf = device.createBuffer({
    size: totalVBufBytes,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  if (vertsBytes.byteLength > 0) device.queue.writeBuffer(vBuf, 0, vertsBytes);

  const idxBuf = device.createBuffer({
    size: Math.max(4, idxsBytes.byteLength),
    usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
  });
  if (idxsBytes.byteLength > 0) device.queue.writeBuffer(idxBuf, 0, idxsBytes);

  const meshDescBuf = device.createBuffer({
    size: Math.max(32, MAX_MESH_ASSETS * 32),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  if (nMeshes > 0) device.queue.writeBuffer(meshDescBuf, 0, descsBytes.subarray(0, nMeshes * 32));

  const clusterBuf = device.createBuffer({
    size: Math.max(64, clustersBytes.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  if (clustersBytes.byteLength > 0) device.queue.writeBuffer(clusterBuf, 0, clustersBytes);

  const naniteClusterBuf = device.createBuffer({
    size: Math.max(96, naniteClustersBytes.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  if (naniteClustersBytes.byteLength > 0) device.queue.writeBuffer(naniteClusterBuf, 0, naniteClustersBytes);

  const nanitePackedTriBuf = device.createBuffer({
    size: Math.max(4, naniteTrisBytes.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  if (naniteTrisBytes.byteLength > 0) device.queue.writeBuffer(nanitePackedTriBuf, 0, naniteTrisBytes);

  const skinWeightBuf = device.createBuffer({
    size: Math.max(32, nVerts * 32),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  if (skinWeightsBytes.byteLength > 0) device.queue.writeBuffer(skinWeightBuf, 0, skinWeightsBytes);

  const descsU32 = new Uint32Array(descsBytes.buffer, descsBytes.byteOffset, nMeshes * 8);
  const ranges = [];
  let maxNaniteClPerMesh = 0;
  let allMeshesHaveNanitePad0 = nNaniteClusters > 0;
  for (let m = 0; m < nMeshes; m++) {
    const pad0 = descsU32[m * 8 + 7];
    const naniteClCount = (pad0 >>> 16) & 0xFFFF;
    if (naniteClCount > maxNaniteClPerMesh) maxNaniteClPerMesh = naniteClCount;
    if (naniteClCount === 0) allMeshesHaveNanitePad0 = false;
    ranges.push({
      firstVertex: descsU32[m * 8 + 0],
      vertexCount: descsU32[m * 8 + 1],
      first: descsU32[m * 8 + 2],
      count: descsU32[m * 8 + 3],
      firstCluster: descsU32[m * 8 + 4],
      clusterCount: descsU32[m * 8 + 5],
      materialFlags: descsU32[m * 8 + 6],
      naniteFirstCluster: pad0 & 0xFFFF,
      naniteClusterCount: naniteClCount,
    });
  }
  const naniteClusterStride = allMeshesHaveNanitePad0 && maxNaniteClPerMesh > 0
    ? maxNaniteClPerMesh
    : nNaniteClusters;
  return {
    vBuf, idxBuf, meshDescBuf, clusterBuf, skinWeightBuf, skinWeightCount: nVerts,
    naniteClusterBuf, nanitePackedTriBuf,
    naniteClusterCount: nNaniteClusters, naniteTriCount: nNaniteTris, naniteClusterStride,
    ranges, meshCount: nMeshes, vertexCount: nVerts, indexCount: nIdxs, clusterCount: nClusters,
  };
}
