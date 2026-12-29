// Pora Engine — Browser WebGPU v8 + Blood WASM32 + Nanite SW/HW VisBuffer + 8:1 NB-SVT + TSR + Co-Op Host
// Aligned to `docs/WAVE8_ABI_CONTRACT.md` (400B FrameUniforms, 1024 MegaLights, DiagnosticMode 0..13,
// unified GpuMeshPool 32B VertexGpu + Nanite Cluster DAG + 8:1 NB-SVT + Core WebGPU <=8 storage bufs/stage).

import {
  PoraNetClient,
  TRANSPORT_WEBRTC,
  TRANSPORT_WS_RELAY,
} from "./net_client.js";

const MAX_MESH_ASSETS = 64;
const MAX_INSTANCES = 4096;
const MAX_LIGHTS = 1024;
const UNIFORM_FLOATS = 100;
const UNIFORM_BYTES = 400;
const FIXED_DT = 1.0 / 60.0;
const PORA_FLAG_MEGA_GEOM = 1;
const PORA_FLAG_VSM = 2;
const PORA_FLAG_RESTIR = 4;
const PORA_FLAG_RC_GI_AO = 8;
const PORA_FLAG_HDR_POST = 16;
const PORA_FLAG_SVT_ATLAS = 32;
const PORA_FLAG_SVT_NORMAL = 64;
const PORA_FLAG_GPU_PARTICLES = 128;
const PORA_FLAG_SSR = 256;
const PORA_FLAG_CLUSTER_INDIRECT = 512;
const PORA_FLAG_GPU_SKINNING = 1024;
const PORA_FLAG_RT_SHADOWS_REFL = 2048;
const PORA_FLAG_HW_RT_ACTIVE = 4096;
const PORA_FLAG_COMPETITIVE_ESPORTS = 8192;
const PORA_FLAG_NANITE_VISBUF = 16384;
const PORA_FLAG_NB_SVT = 32768;
const PORA_FLAG_TSR_MOTION = 65536;
const MAX_GPU_PARTICLES = 4096;
const MAX_PARTICLE_EMITTERS = 16;
const MAX_SKIN_BONES = 4096;
const MAX_SDF_OCCLUDERS = 128;
const MAX_NANITE_VIS_CLUSTERS = 16384;
const NANITE_COUNTERS_UINTS = 16384;
const NANITE_SKIN_SCRATCH_VERTS = 8192 * 64;
const RESTIR_COLS = 120;
const RESTIR_ROWS = 68;
const RESTIR_TILES = RESTIR_COLS * RESTIR_ROWS;
const BLOOM_MIPS = 5;
const DYN_MESH_START = 17;
const DYN_MESH_VERTS = 752;

function showError(msg) {
  const el = document.getElementById("error");
  if (!el) return;
  el.style.display = "flex";
  el.innerHTML = `<div><h2>Pora Engine WebGPU</h2><p style="margin-top:8px;color:#f87171">${msg}</p></div>`;
}

function formatHex64(lo, hi) {
  const h = (hi >>> 0).toString(16).padStart(8, "0");
  const l = (lo >>> 0).toString(16).padStart(8, "0");
  return `0x${h}${l}`;
}

const HUD_ROOT_IDS = [
  "hud-top-left", "hud-top-right", "arpg-bottom-bar", "arpg-drawer",
  "arpg-tooltip", "hud", "diag", "scene-controls", "weapon-toggle",
  "telemetry-strip", "controls", "coop-panel",
];

function setOverlayVisible(visible) {
  document.documentElement.classList.toggle("hud-hidden", !visible);
  for (const id of HUD_ROOT_IDS) {
    const el = document.getElementById(id);
    if (el) el.style.display = visible ? "" : "none";
  }
  document.querySelectorAll(".pora-hud-root").forEach((el) => {
    el.style.display = visible ? "" : "none";
  });
}

// =============================================================================
// Dark-Fantasy Action-RPG Catalog & Display Strings (strictly JS — 0B in WASM32!)
// =============================================================================
const ARPG_SLOT_NAMES = ["Weapon", "Helm", "Chest", "Gauntlets", "Greaves", "Amulet"];
const ARPG_RARITY_NAMES = ["Common", "Rare", "Epic", "Legendary"];
const ARPG_RARITY_COLORS = ["#cbd5e1", "#60a5fa", "#c084fc", "#fbbf24"];
const ARPG_WEAPON_NAMES = ["Greatsword", "Twin Daggers", "Arcane Staff", "War Hammer"];
const ARPG_AFFIX_NAMES = [
  "Strength", "Dexterity", "Intelligence", "Vitality",
  "Crit Chance", "Haste", "Armor", "Arcane Might",
];
const ARPG_ITEM_PREFIX = [
  ["Iron", "Worn", "Ash", "Tempered"],
  ["Frostbound", "Vanguard", "Runed", "Shadow"],
  ["Obsidian", "Brimstone", "Abyssal", "Voidforged"],
  ["Sovereign", "Eternal", "Cataclysm", "Oathbreaker"],
];
const ARPG_ITEM_BASE = {
  0: ["Greatsword", "Twin Daggers", "Arcane Staff", "War Hammer"],
  1: ["Greathelm", "Visage", "Crown", "Barbute"],
  2: ["Cuirass", "Brigandine", "Vestment", "Plate"],
  3: ["Gauntlets", "Vambraces", "Grips", "Handwraps"],
  4: ["Greaves", "Sabatons", "Striders", "Treads"],
  5: ["Amulet", "Talisman", "Signet", "Reliquary"],
};
const ARPG_STAT_META = [
  { id: 0, label: "STR", tip: "Melee damage & armor" },
  { id: 1, label: "DEX", tip: "Attack speed & crit" },
  { id: 2, label: "INT", tip: "Spell power & max mana" },
  { id: 3, label: "VIT", tip: "Max vitality & shield" },
];
const ARPG_SKILL_DEFS = [
  { key: "LMB", slot: 0, btn: 1, name: "Strike", mana: 0, cdMax: 0.45, icon: '<path d="M19 3l-8 8-2-2-2 2 2 2-5 5 2 2 5-5 2 2 2-2-2-2 8-8z" fill="currentColor"/>' },
  { key: "RMB", slot: 1, btn: 2, name: "Heavy", mana: 14, cdMax: 1.4, icon: '<path d="M12 2l3 6 6 1-4.5 4.2 1.2 6.8L12 16.5 6.3 20l1.2-6.8L3 9l6-1z" fill="currentColor"/>' },
  { key: "1/Q", slot: 2, btn: 4, name: "Dash", mana: 12, cdMax: 3.0, icon: '<path d="M4 17l7-5-4-4 13-3-3 13-4-4-5 7z" fill="currentColor"/>' },
  { key: "2/W", slot: 3, btn: 8, name: "Frost", mana: 22, cdMax: 5.0, icon: '<path d="M12 2v20M2 12h20M5 5l14 14M19 5L5 19" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/>' },
  { key: "3/E", slot: 4, btn: 16, name: "Meteor", mana: 30, cdMax: 7.0, icon: '<path d="M15 3c4 0 6 2 6 6 0 5-7 12-12 12-3 0-6-2-6-5 0-4 6-13 12-13zm-2 7a3 3 0 100 6 3 3 0 000-6z" fill="currentColor"/>' },
  { key: "4/R", slot: 5, btn: 32, name: "Aegis", mana: 20, cdMax: 9.0, icon: '<path d="M12 2l8 4v6c0 5-3.5 8.5-8 10-4.5-1.5-8-5-8-10V6l8-4z" fill="currentColor"/>' },
];
const ARPG_WEAPON_ICONS = [
  '<path d="M19 3l-8 8-2-2-2 2 2 2-5 5 2 2 5-5 2 2 2-2-2-2 8-8z" fill="currentColor"/>',
  '<path d="M5 4l9 9-2 2L3 6zm14 0l-9 9 2 2 9-9zM7 18l-2 2m12-2l2 2" stroke="currentColor" stroke-width="1.6" fill="currentColor"/>',
  '<path d="M12 2l3 5-3 5-3-5zm0 10v10" stroke="currentColor" stroke-width="2.2" fill="currentColor"/>',
  '<path d="M5 5h14v6H5zm7 6v10" stroke="currentColor" stroke-width="2.4" fill="currentColor"/>',
];
const ARPG_SKILL_TREE = [
  { id: 0, col: 0, tier: 0, prereq: -1, name: "Iron Edge", sub: "+12% Melee Dmg" },
  { id: 1, col: 0, tier: 1, prereq: 0, name: "Rend Armor", sub: "+15% Heavy Crit" },
  { id: 2, col: 0, tier: 2, prereq: 1, name: "Bulwark Cry", sub: "+35% Aegis Shield" },
  { id: 3, col: 0, tier: 3, prereq: 2, name: "Titan Cleave", sub: "Shockwave Finisher" },
  { id: 4, col: 1, tier: 0, prereq: -1, name: "Nightstep", sub: "-20% Dash CD" },
  { id: 5, col: 1, tier: 1, prereq: 4, name: "Quickblades", sub: "+15% Attack Speed" },
  { id: 6, col: 1, tier: 2, prereq: 5, name: "Umbral Echo", sub: "Dash Shadow Clone" },
  { id: 7, col: 1, tier: 3, prereq: 6, name: "Reaper's Mark", sub: "+40% Exec Dmg" },
  { id: 8, col: 2, tier: 0, prereq: -1, name: "Rime Shard", sub: "+20% Frost Radius" },
  { id: 9, col: 2, tier: 1, prereq: 8, name: "Ley Conduit", sub: "+25% Mana Regen" },
  { id: 10, col: 2, tier: 2, prereq: 9, name: "Cinder Fall", sub: "Meteor Burn Zone" },
  { id: 11, col: 2, tier: 3, prereq: 10, name: "Archon Focus", sub: "-20% Spell Cost" },
];

function decodeArpgItem(u32, base) {
  const w0 = u32[base];
  const id = w0 & 0xFFFF;
  if (id === 0) return null;
  const power = (w0 >>> 16) & 0xFFFF;
  const w1 = u32[base + 1];
  const slot = w1 & 0xFF;
  const weaponKind = (w1 >>> 8) & 0xFF;
  const rarity = Math.min(3, (w1 >>> 16) & 0xFF);
  const itemLevel = (w1 >>> 24) & 0xFF;
  const w2 = u32[base + 2];
  const affixA = w2 & 0xFF;
  const valA = (w2 >>> 8) & 0xFF;
  const affixB = (w2 >>> 16) & 0xFF;
  const valB = (w2 >>> 24) & 0xFF;
  const w3 = u32[base + 3];
  const visualTier = w3 & 0xFF;
  const prefixes = ARPG_ITEM_PREFIX[rarity] || ARPG_ITEM_PREFIX[0];
  const bases = ARPG_ITEM_BASE[slot] || ARPG_ITEM_BASE[0];
  const baseIdx = slot === 0 ? (weaponKind & 3) : (id % bases.length);
  const name = `${prefixes[id % prefixes.length]} ${bases[baseIdx]}`;
  return { id, power, slot, weaponKind, rarity, itemLevel, affixA, valA, affixB, valB, visualTier, name };
}

function invertMat4(m, out) {
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
  const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];
  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  const det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) < 1e-10) return false;
  const inv = 1.0 / det;
  out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * inv;
  out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * inv;
  out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * inv;
  out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * inv;
  out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * inv;
  out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * inv;
  out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * inv;
  out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * inv;
  out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * inv;
  out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * inv;
  out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * inv;
  out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * inv;
  out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * inv;
  out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * inv;
  out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * inv;
  out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * inv;
  return true;
}

// =============================================================================
// Glitch-Free Spatial AudioWorklet Controller (with clean suspended fallback)
// =============================================================================
class PoraSpatialAudio {
  constructor(disabled) {
    this.disabled = disabled;
    this.ctx = null;
    this.workletNode = null;
    this.workletLoading = false;
    this.workletReady = false;
    this.useFallbackOsc = false;
  }

  unlock() {
    if (this.disabled) return;
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;
    if (!this.ctx) {
      try {
        this.ctx = new AC({ latencyHint: "interactive" });
      } catch {
        return;
      }
    }
    if (this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => {});
    }
    if (!this.workletReady && !this.workletLoading && !this.useFallbackOsc) {
      if (this.ctx.audioWorklet && typeof AudioWorkletNode === "function") {
        this.workletLoading = true;
        this.ctx.audioWorklet
          .addModule("./pora_audioworklet.js")
          .then(() => {
            if (!this.ctx) return;
            this.workletNode = new AudioWorkletNode(this.ctx, "pora-spatial-synth", {
              numberOfInputs: 0,
              numberOfOutputs: 1,
              outputChannelCount: [2],
            });
            this.workletNode.connect(this.ctx.destination);
            this.workletReady = true;
          })
          .catch(() => {
            this.useFallbackOsc = true;
          })
          .finally(() => {
            this.workletLoading = false;
          });
      } else {
        this.useFallbackOsc = true;
      }
    }
  }

  dispatchEvents(aView, count) {
    if (this.disabled || !this.ctx || this.ctx.state !== "running" || count <= 0) return;
    const n = Math.min(count, 8);
    if (this.workletReady && this.workletNode) {
      const batch = [];
      for (let i = 0; i < n; i++) {
        batch.push({
          kind: Math.round(aView[i * 4]),
          dx: aView[i * 4 + 1],
          dz: aView[i * 4 + 2],
          pitch: aView[i * 4 + 3],
          gain: 0.72,
        });
      }
      this.workletNode.port.postMessage(batch);
      return;
    }
    if (!this.useFallbackOsc) return;
    for (let i = 0; i < n; i++) {
      this._fallbackOsc(
        Math.round(aView[i * 4]),
        aView[i * 4 + 1],
        aView[i * 4 + 2],
        aView[i * 4 + 3]
      );
    }
  }

  _fallbackOsc(kind, dx, dz, pitch) {
    const dist = Math.hypot(dx, dz);
    const atten = 1.0 / (1.0 + 0.085 * dist * dist);
    if (atten < 0.03) return;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    const pan = this.ctx.createStereoPanner ? this.ctx.createStereoPanner() : null;
    const p = Math.min(2.2, Math.max(0.5, pitch || 1.0));
    const dur = kind === 3 ? 0.15 : kind === 5 || kind === 6 ? 0.13 : kind === 4 ? 0.10 : 0.07;
    if (kind === 1) { osc.type = "triangle"; osc.frequency.setValueAtTime(880 * p, now); osc.frequency.exponentialRampToValueAtTime(220 * p, now + dur); }
    else if (kind === 2) { osc.type = "square"; osc.frequency.setValueAtTime(240 * p, now); osc.frequency.exponentialRampToValueAtTime(90 * p, now + dur); }
    else if (kind === 3) { osc.type = "sine"; osc.frequency.setValueAtTime(145 * p, now); osc.frequency.exponentialRampToValueAtTime(55 * p, now + dur); }
    else if (kind === 4) { osc.type = "sine"; osc.frequency.setValueAtTime(587 * p, now); osc.frequency.setValueAtTime(880 * p, now + dur * 0.45); }
    else if (kind === 5) { osc.type = "triangle"; osc.frequency.setValueAtTime(180 * p, now); osc.frequency.exponentialRampToValueAtTime(60 * p, now + dur); }
    else { osc.type = "sawtooth"; osc.frequency.setValueAtTime(130 * p, now); osc.frequency.exponentialRampToValueAtTime(55 * p, now + dur); }
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.18 * atten, now + 0.006);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur);
    osc.connect(gain);
    if (pan) {
      pan.pan.value = Math.max(-1, Math.min(1, dx / (dist + 1.5)));
      gain.connect(pan);
      pan.connect(this.ctx.destination);
    } else {
      gain.connect(this.ctx.destination);
    }
    osc.start(now);
    osc.stop(now + dur + 0.01);
  }
}

// =============================================================================
// Unified GpuMeshPool + Wave 8 Nanite Cluster DAG Upload from Blood WASM32
// =============================================================================
function uploadWasmMeshPool(device, ex) {
  const poolH = ex.pora_web_mesh_pool_create();
  if (poolH === 0n) throw new Error("pora_web_mesh_pool_create failed");
  const allocs = [];
  const allocTmp = (bytes) => {
    const ptr = ex.blood_alloc(bytes, 16) >>> 0;
    if (ptr) allocs.push([ptr, bytes]);
    return ptr;
  };
  try {
    const cntPtr = allocTmp(6 * 4);
    const cntGot = ex.pora_web_mesh_pool_counts(poolH, cntPtr, 6) >>> 0;
    const cnts = new Uint32Array(ex.memory.buffer, cntPtr, 6);
    const nVerts = cnts[0];
    const nIdxs = cnts[1];
    const nClusters = cnts[2];
    const nMeshes = Math.min(cnts[3], MAX_MESH_ASSETS);
    const nNaniteClusters = cntGot >= 6 ? cnts[4] : 0;
    const nNaniteTris = cntGot >= 6 ? cnts[5] : 0;

    const vPtr = allocTmp(Math.max(1, nVerts) * 8 * 4);
    const ixPtr = allocTmp(Math.max(1, nIdxs) * 4);
    const dPtr = allocTmp(Math.max(1, nMeshes) * 8 * 4);
    const cPtr = allocTmp(Math.max(1, nClusters) * 16 * 4);
    const swPtr = typeof ex.pora_web_copy_skin_weights === "function"
      ? allocTmp(Math.max(1, nVerts) * 8 * 4)
      : 0;
    const ncPtr = nNaniteClusters > 0 && typeof ex.pora_web_copy_nanite_clusters === "function"
      ? allocTmp(nNaniteClusters * 24 * 4)
      : 0;
    const ntPtr = nNaniteTris > 0 && typeof ex.pora_web_copy_nanite_tris === "function"
      ? allocTmp(nNaniteTris * 4)
      : 0;

    ex.pora_web_copy_mesh_pool_vertices(poolH, vPtr, nVerts * 8);
    ex.pora_web_copy_mesh_pool_indices(poolH, ixPtr, nIdxs);
    ex.pora_web_copy_mesh_pool_descriptors(poolH, dPtr, nMeshes * 8);
    ex.pora_web_copy_mesh_pool_clusters(poolH, cPtr, nClusters * 16);
    const skinWeightCount = swPtr !== 0
      ? (ex.pora_web_copy_skin_weights(poolH, swPtr, nVerts * 8) >>> 0)
      : 0;
    const naniteClusterCopied = ncPtr !== 0
      ? (ex.pora_web_copy_nanite_clusters(poolH, ncPtr, nNaniteClusters * 24) >>> 0)
      : 0;
    const naniteTriCopied = ntPtr !== 0
      ? (ex.pora_web_copy_nanite_tris(poolH, ntPtr, nNaniteTris) >>> 0)
      : 0;

    const mem = ex.memory.buffer;
    const vertsF32 = new Float32Array(mem, vPtr, nVerts * 8);
    const idxsU32 = new Uint32Array(mem, ixPtr, nIdxs);
    const descsU32 = new Uint32Array(mem, dPtr, nMeshes * 8);
    const clustersF32 = new Float32Array(mem, cPtr, Math.max(1, nClusters) * 16);

    const staticVertBase64 = ((nVerts + 63) & ~63);
    const totalVBufBytes = Math.max(vertsF32.byteLength, (staticVertBase64 + NANITE_SKIN_SCRATCH_VERTS) * 32);
    const vBuf = device.createBuffer({
      size: totalVBufBytes,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(vBuf, 0, vertsF32);

    const idxBuf = device.createBuffer({
      size: idxsU32.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(idxBuf, 0, idxsU32);

    const meshDescBuf = device.createBuffer({
      size: Math.max(32, MAX_MESH_ASSETS * 32),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(meshDescBuf, 0, descsU32);

    const clusterBuf = device.createBuffer({
      size: Math.max(64, clustersF32.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(clusterBuf, 0, clustersF32);

    const naniteClusterBuf = device.createBuffer({
      size: Math.max(96, Math.max(1, naniteClusterCopied) * 96),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    if (naniteClusterCopied > 0) {
      device.queue.writeBuffer(naniteClusterBuf, 0, new Uint32Array(mem, ncPtr, naniteClusterCopied * 24));
    }

    const nanitePackedTriBuf = device.createBuffer({
      size: Math.max(4, Math.max(1, naniteTriCopied) * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    if (naniteTriCopied > 0) {
      device.queue.writeBuffer(nanitePackedTriBuf, 0, new Uint32Array(mem, ntPtr, naniteTriCopied));
    }

    const skinWeightBuf = device.createBuffer({
      size: Math.max(32, nVerts * 32),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    if (skinWeightCount > 0) {
      const swU32 = new Uint32Array(mem, swPtr, skinWeightCount * 8);
      device.queue.writeBuffer(skinWeightBuf, 0, swU32);
    }

    const ranges = [];
    let maxNaniteClPerMesh = 0;
    let allMeshesHaveNanitePad0 = naniteClusterCopied > 0;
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
      : naniteClusterCopied;

    return {
      vBuf, idxBuf, meshDescBuf, clusterBuf, skinWeightBuf, skinWeightCount,
      naniteClusterBuf, nanitePackedTriBuf,
      naniteClusterCount: naniteClusterCopied,
      naniteTriCount: naniteTriCopied,
      naniteClusterStride,
      ranges, meshCount: nMeshes, vertexCount: nVerts, indexCount: nIdxs, clusterCount: nClusters,
    };
  } finally {
    if (typeof ex.blood_free === "function") {
      for (let i = allocs.length - 1; i >= 0; i--) {
        ex.blood_free(allocs[i][0], allocs[i][1]);
      }
    }
    ex.pora_web_mesh_pool_destroy(poolH);
  }
}

// =============================================================================
// Unified GPU KTX2 SvtGpuAtlas + 8:1 NB-SVT Neural-Block Upload (<= 514 KB)
// =============================================================================
function uploadWasmSvtAtlas(device, ex) {
  if (typeof ex.pora_web_svt_create !== "function") return null;
  const svtH = ex.pora_web_svt_create();
  if (svtH === 0n) return null;
  const allocs = [];
  const allocTmp = (bytes) => {
    const ptr = ex.blood_alloc(bytes, 16) >>> 0;
    if (ptr) allocs.push([ptr, bytes]);
    return ptr;
  };
  try {
    const infoPtr = allocTmp(7 * 4);
    const infoGot = ex.pora_web_svt_info(svtH, infoPtr, 7) >>> 0;
    const info = new Uint32Array(ex.memory.buffer, infoPtr, 7);
    const atlasW = info[0];
    const atlasH = info[1];
    const tilePx = info[2];
    const indW = info[3];
    const indH = info[4];
    const nbBlocksW = infoGot >= 7 ? info[5] : (atlasW >>> 2);
    const nbBlocksH = infoGot >= 7 ? info[6] : (atlasH >>> 2);

    const physBytes = atlasW * atlasH * 4;
    const indBytes = indW * indH * 4;
    const physPtr = allocTmp(physBytes);
    const indPtr = allocTmp(indBytes);
    ex.pora_web_svt_copy_physical(svtH, physPtr, physBytes);
    ex.pora_web_svt_copy_indirection(svtH, indPtr, indBytes);

    const mem = ex.memory.buffer;
    const physData = new Uint8Array(mem, physPtr, physBytes).slice();
    const indData = new Uint8Array(mem, indPtr, indBytes).slice();

    let normalData = null;
    if (typeof ex.pora_web_svt_copy_normal === "function") {
      const normPtr = allocTmp(physBytes);
      const normBytes = ex.pora_web_svt_copy_normal(svtH, normPtr, physBytes) >>> 0;
      if (normBytes === physBytes) {
        normalData = new Uint8Array(ex.memory.buffer, normPtr, physBytes).slice();
      }
    }

    let nbSvtBlocksBuf = null;
    let nbSvtWeightsUboBuf = null;
    let nbSvtVramKb = 0;
    const nbTotalBlocks = nbBlocksW * nbBlocksH;
    const nbBlockBytes = nbTotalBlocks * 16;
    if (nbTotalBlocks > 0 && nbBlockBytes <= 514 * 1024 && typeof ex.pora_web_svt_copy_nb_blocks === "function" && typeof ex.pora_web_svt_copy_nb_weights === "function") {
      const blkU32Count = nbTotalBlocks * 4;
      const blkPtr = allocTmp(blkU32Count * 4);
      const wPtr = allocTmp(260 * 4);
      const gotBlocks = ex.pora_web_svt_copy_nb_blocks(svtH, blkPtr, blkU32Count) >>> 0;
      const gotWeights = ex.pora_web_svt_copy_nb_weights(svtH, wPtr, 260) >>> 0;
      if (gotBlocks === nbTotalBlocks && gotWeights >= 16) {
        const nbMem = ex.memory.buffer;
        const blkData = new Uint32Array(nbMem, blkPtr, blkU32Count).slice();
        const wtData = new Uint32Array(nbMem, wPtr, 260).slice();
        nbSvtBlocksBuf = device.createBuffer({
          size: blkData.byteLength,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(nbSvtBlocksBuf, 0, blkData);
        nbSvtWeightsUboBuf = device.createBuffer({
          size: 1040,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(nbSvtWeightsUboBuf, 0, wtData);
        nbSvtVramKb = Math.ceil((blkData.byteLength + 1024) / 1024);
      }
    }

    const atlasTex = device.createTexture({
      size: [atlasW, atlasH],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: atlasTex }, physData, { bytesPerRow: atlasW * 4 }, [atlasW, atlasH]);

    const indirTex = device.createTexture({
      size: [indW, indH],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: indirTex }, indData, { bytesPerRow: indW * 4 }, [indW, indH]);

    let normalTex = null;
    if (normalData) {
      normalTex = device.createTexture({
        size: [atlasW, atlasH],
        format: "rgba8unorm",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      device.queue.writeTexture({ texture: normalTex }, normalData, { bytesPerRow: atlasW * 4 }, [atlasW, atlasH]);
    }

    return {
      atlasTex, indirTex, normalTex, atlasW, atlasH, tilePx, indW, indH,
      nbSvtBlocksBuf, nbSvtWeightsUboBuf, nbBlocksW, nbBlocksH, nbSvtVramKb,
    };
  } finally {
    if (typeof ex.blood_free === "function") {
      for (let i = allocs.length - 1; i >= 0; i--) {
        ex.blood_free(allocs[i][0], allocs[i][1]);
      }
    }
    ex.pora_web_svt_destroy(svtH);
  }
}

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
async function createRenderBackend(device, canvasFormat, meshPool, svtAtlas, wantV4) {
  const align = Math.max(256, device.limits?.minStorageBufferOffsetAlignment || 256);
  const instSliceBytes = MAX_INSTANCES * 64;
  // Sized for full 64-mesh dynamic-offset alignment headroom + trailing instSliceBytes binding window (#43 fix)
  const instBufBytes = instSliceBytes * 2 + MAX_MESH_ASSETS * align;
  const uniformBuf = device.createBuffer({ size: UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const instBuf = device.createBuffer({ size: instBufBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const lightBuf = device.createBuffer({ size: MAX_LIGHTS * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });

  // Check `/api/shaders` (200 JSON, zero 404 console noise) to detect Wave 4..8 Slang WGSL
  let v4Shaders = null;
  if (wantV4) {
    let v4Ready = false;
    let hasParticlesShader = false;
    let hasRtSdfShader = false;
    let v8Ready = false;
    try {
      const probe = await fetch("/api/shaders");
      if (probe.ok) {
        const info = await probe.json();
        v4Ready = Boolean(info && info.v4Ready);
        hasParticlesShader = Boolean(info && info.hasParticles);
        hasRtSdfShader = Boolean(info && info.hasRtSdf);
        v8Ready = Boolean(info && info.v8Ready);
      }
    } catch {}
    if (v4Ready) {
      const [
        megaWgsl, vsmWgsl, hizWgsl, arenaWgsl, giWgsl, postWgsl, particleWgsl, rtSdfWgsl,
        naniteCullWgsl, naniteRasterWgsl, naniteShadeWgsl, naniteTsrWgsl,
      ] = await Promise.all([
        fetchTextIfOk("../out/shaders/mega_geometry.slang.wgsl"),
        fetchTextIfOk("../out/shaders/vsm_shadow.slang.wgsl"),
        fetchTextIfOk("../out/shaders/hiz_downsample.slang.wgsl"),
        fetchTextIfOk("../out/shaders/arena_pbr.slang.wgsl"),
        fetchTextIfOk("../out/shaders/radiance_cascades_gi.slang.wgsl"),
        fetchTextIfOk("../out/shaders/post_agx_bloom.slang.wgsl"),
        hasParticlesShader ? fetchTextIfOk("../out/shaders/gpu_particles.slang.wgsl") : Promise.resolve(null),
        hasRtSdfShader ? fetchTextIfOk("../out/shaders/rt_sdf_trace.slang.wgsl") : Promise.resolve(null),
        v8Ready ? fetchTextIfOk("../out/shaders/nanite_cull.slang.wgsl") : Promise.resolve(null),
        v8Ready ? fetchTextIfOk("../out/shaders/nanite_raster.slang.wgsl") : Promise.resolve(null),
        v8Ready ? fetchTextIfOk("../out/shaders/nanite_shade.slang.wgsl") : Promise.resolve(null),
        v8Ready ? fetchTextIfOk("../out/shaders/nanite_tsr.slang.wgsl") : Promise.resolve(null),
      ]);
      if (megaWgsl && vsmWgsl && hizWgsl && arenaWgsl && giWgsl && postWgsl) {
        v4Shaders = {
          megaWgsl, vsmWgsl, hizWgsl, arenaWgsl, giWgsl, postWgsl, particleWgsl, rtSdfWgsl,
          naniteCullWgsl, naniteRasterWgsl, naniteShadeWgsl, naniteTsrWgsl,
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
  const activeSvtAtlasTex = svtAtlas ? svtAtlas.atlasTex : make1x1Rgba8(200, 200, 200, 255);
  const activeSvtIndirTex = svtAtlas ? svtAtlas.indirTex : make1x1Rgba8(0, 0, 0, 0);
  // Locked Wave 5 t9 neutral fallback: RGBA8(128, 128, 255, 128) -> N=(0,0,1), cavity=1.0, wear=0.0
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
        size: [2048, 2048],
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
        isV5: hasSvtNormalSlot || hasParticlesPass || hasSsrPass,
        isV6: hasArenaSkinSlots && hasRtSdfPass,
        isV8: hasWave8Pipeline,
        hasGpuSkinning: hasArenaSkinSlots,
        hasRtSdfPass,
        hasNaniteVisbuf: hasWave8Pipeline,
        hasNbSvt: Boolean(svtAtlas?.nbSvtBlocksBuf),
        hasTsrMotion: hasWave8Pipeline,
        nbSvtVramKb: svtAtlas?.nbSvtVramKb || 0,
        rtMode: hasRtSdfPass ? 1 : 0,
        get lastCompetitiveMode() { return lastCompetitiveMode; },
        get lastRenderFlags() { return lastRenderFlags; },
        get lastNaniteActive() { return lastNaniteActive; },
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
          const useNaniteV8 = hasWave8Pipeline && !isCompetitive
            && meshPool.naniteClusterCount > 0 && Boolean(svtAtlas?.nbSvtBlocksBuf);

          // Stamp exact active Wave 4..8 render_flags matching Metal 4 / Vulkan 1.4 / DX12
          // UltraAAA without cooked Nanite DAG remains 100% bit-identical to Wave 6 (preserving boxes=[] parity!).
          const activeFlags = isCompetitive
            ? (PORA_FLAG_MEGA_GEOM | PORA_FLAG_VSM | PORA_FLAG_HDR_POST
              | (svtAtlas ? PORA_FLAG_SVT_ATLAS : 0)
              | (hasSvtNormalSlot && svtAtlas?.normalTex ? PORA_FLAG_SVT_NORMAL : 0)
              | (hasArenaSkinSlots ? PORA_FLAG_GPU_SKINNING : 0)
              | PORA_FLAG_COMPETITIVE_ESPORTS)
            : (PORA_FLAG_MEGA_GEOM | PORA_FLAG_VSM | PORA_FLAG_RESTIR
              | PORA_FLAG_RC_GI_AO | PORA_FLAG_HDR_POST
              | (svtAtlas ? PORA_FLAG_SVT_ATLAS : 0)
              | (hasSvtNormalSlot && svtAtlas?.normalTex ? PORA_FLAG_SVT_NORMAL : 0)
              | (hasParticlesPass ? PORA_FLAG_GPU_PARTICLES : 0)
              | (hasSsrPass ? PORA_FLAG_SSR : 0)
              | (hasArenaSkinSlots ? PORA_FLAG_GPU_SKINNING : 0)
              | (hasRtSdfPass ? PORA_FLAG_RT_SHADOWS_REFL : 0)
              | (useNaniteV8 ? (PORA_FLAG_NANITE_VISBUF | PORA_FLAG_NB_SVT | PORA_FLAG_TSR_MOTION) : 0));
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
            uCopy[66] = 0.0;  // bloom_intensity = 0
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
            const projY = (0.5 * rtH) / Math.tan(0.86 * 0.5);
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
            cullU32[11] = hasPrevFrame ? 1 : 0;
            device.queue.writeBuffer(naniteCullUniformBuf, 0, cullBufData);

            // Clear indirect counters & args buffer to zero
            enc.clearBuffer(countersAndArgsBuf, 0, NANITE_COUNTERS_UINTS * 4);
            enc.clearBuffer(naniteIndirectArgsBuf, 0, 40);

            // Pass N0a: Nanite Continuous DAG Cut Cull -> copy indirect args [5..14] -> Pass N0b: Pre-Skinning
            if (totalPairs > 0) {
              const cn0 = enc.beginComputePass();
              cn0.setPipeline(naniteCullPso);
              cn0.setBindGroup(0, naniteCullBg);
              cn0.dispatchWorkgroups(Math.ceil(totalPairs / 64), 1, 1);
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
              const skip = meshPool.meshCount >= 27 ? (m === 3 || m === 11 || m === 25 || m === 26) : (m === 5);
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
          vsmPass.setPipeline(vsmPso);
          vsmPass.setVertexBuffer(0, meshPool.vBuf);
          vsmPass.setIndexBuffer(meshPool.idxBuf, "uint32");
          for (let m = 0; m < meshPool.meshCount; m++) {
            const skip = meshPool.meshCount >= 27 ? (m === 3 || m === 11 || m === 25 || m === 26) : (m === 5);
            if (counts[m] === 0 || skip) continue;
            vsmPass.setBindGroup(0, vsmBg, [bucketByteOffsets[m]]);
            vsmPass.drawIndexed(meshPool.ranges[m].count, counts[m], meshPool.ranges[m].first, 0, 0);
          }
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
          if (!isCompetitive) {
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

          // Pass 6: Half-Res Hi-Z SSR + 5-Mip Dual-Kawase Bloom (UltraAAA Beauty only) + Direct AgX + RCAS
          if (!isCompetitive && diagMode <= 0.5) {
            const c6 = enc.beginComputePass();
            if (hasSsrPass && ssrPso && ssrBgs[hdrSlot]) {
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
          postPass.setBindGroup(0, isCompetitive ? postCompBgs[hdrSlot] : postBgs[hdrSlot]);
          postPass.draw(3, 1, 0, 0);
          postPass.end();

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

// =============================================================================
// Main Boot Sequence
// =============================================================================
async function boot() {
  const params = new URLSearchParams(window.location.search);
  const captureMode = params.get("capture") === "1";
  const hideHudParam = params.get("hud") === "0";
  const roomParam = params.get("room");
  const lobbyParam = params.get("lobby") || "";
  const transportPref = params.get("transport") || "auto";
  const coopScriptParam = (params.get("coopScript") || params.get("coop_script") || "").trim().toLowerCase();
  const scriptTicksParam = Math.max(
    0,
    Number(params.get("coopTicks") ?? params.get("coop_ticks") ?? params.get("script_ticks") ?? 0) | 0,
  );
  const COOP_SCRIPT_IDS = { none: 0, soak_v1: 1, soak: 1, combat: 1, circle: 2 };
  const resolvedCoopScriptId = coopScriptParam
    ? (COOP_SCRIPT_IDS[coopScriptParam] ?? 0)
    : (scriptTicksParam > 0 ? 1 : 0);
  const resolvedCoopScriptName = resolvedCoopScriptId === 1 ? "soak_v1" : resolvedCoopScriptId === 2 ? "circle" : "none";
  const wantV4 = params.get("v4") !== "0";
  const seed = Number(params.get("seed") ?? 2026);
  const initialEnemies = Number(params.get("enemies") ?? 260);
  const captureTicks = Number(params.get("ticks") ?? 90);
  const modeParam = params.get("mode") ?? "0";
  const MODE_NAMES = {
    beauty: 0, albedo: 1, normals: 2, depth: 3, lights: 4,
    clusters: 5, vsm: 6, shadow: 6, shadows: 6, gi: 7, ao: 8, svt: 9, rt: 10,
    tris: 11, nanite_tris: 11, triangles: 11,
    nanite_rast: 12, sw_hw: 12, nanite_sw_hw: 12,
    motion: 13, velocity: 13, mv: 13, tsr_motion: 13,
  };
  const initialDiagMode = Number.isNaN(Number(modeParam))
    ? (MODE_NAMES[modeParam.toLowerCase()] ?? 0)
    : Number(modeParam);
  const biomeParam = (params.get("location") || params.get("biome") || "ashen_highlands").trim().toLowerCase();
  const initialBiomeId = (biomeParam === "sunken_mire" || biomeParam === "mire" || biomeParam === "obsidian_mire" || biomeParam === "sunken_crypt" || biomeParam === "sunken" || biomeParam === "crypt" || biomeParam === "catacombs" || biomeParam === "1") ? 1 : 0;
  const weaponParam = (params.get("weapon") || "greatsword").trim().toLowerCase();
  const WEAPON_IDS = { greatsword: 0, sword: 0, daggers: 1, twin_daggers: 1, staff: 2, arcane_staff: 2, hammer: 3, war_hammer: 3, "0": 0, "1": 1, "2": 2, "3": 3 };
  const initialWeaponKind = WEAPON_IDS[weaponParam] ?? 0;
  const presetParam = (params.get("preset") || params.get("quality") || "ultra").trim().toLowerCase();
  const initialQualityPreset = (presetParam === "competitive" || presetParam === "competitive_esports" || presetParam === "esports" || presetParam === "fast" || presetParam === "1") ? 1 : 0;
  const forcedW = Number(params.get("w") ?? 0);
  const forcedH = Number(params.get("h") ?? 0);

  if (captureMode || hideHudParam) {
    setOverlayVisible(false);
  }

  if (!navigator.gpu) {
    showError("WebGPU is not available in this browser. Use Chrome 113+, Safari 26+, or Firefox with WebGPU enabled.");
    window.__PORA_CAPTURE_ERROR = "navigator.gpu unavailable";
    return;
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    showError("Failed to acquire a WebGPU adapter.");
    window.__PORA_CAPTURE_ERROR = "no WebGPU adapter";
    return;
  }
  const device = await adapter.requestDevice();
  device.addEventListener("uncapturederror", (ev) => {
    const msg = ev?.error?.message || String(ev?.error || ev);
    console.error("WEBGPU_UNCAPTURED_ERROR:", msg);
    if (!window.__PORA_CAPTURE_ERROR) window.__PORA_CAPTURE_ERROR = msg;
  });

  const canvas = document.getElementById("viewport");
  const ctx = canvas.getContext("webgpu");
  const format = navigator.gpu.getPreferredCanvasFormat();

  const wasmRes = await fetch("./pora_web.wasm");
  const { instance } = await WebAssembly.instantiate(await wasmRes.arrayBuffer(), {});
  const rawEx = instance.exports;
  if (typeof rawEx.__wasm_call_ctors === "function") rawEx.__wasm_call_ctors();
  const ex = {
    ...rawEx,
    pora_web_copy_uniforms: rawEx.pora_web_copy_uniforms || ((h, p, n) => rawEx.pora_web_copy_buf_f32(h, 0, 0, p, n)),
    pora_web_copy_instances: rawEx.pora_web_copy_instances || ((h, p, n) => rawEx.pora_web_copy_buf_f32(h, 0, 1, p, n)),
    pora_web_copy_lights: rawEx.pora_web_copy_lights || ((h, p, n) => rawEx.pora_web_copy_buf_f32(h, 0, 2, p, n)),
    pora_web_destroy: rawEx.pora_web_destroy || ((h) => rawEx.pora_web_free(h, 0)),
    pora_web_mesh_pool_create: rawEx.pora_web_mesh_pool_create || (() => rawEx.pora_web_asset_create(0)),
    pora_web_svt_create: rawEx.pora_web_svt_create || (() => rawEx.pora_web_asset_create(1)),
    pora_web_hud_stats: rawEx.pora_web_hud_stats || ((h, p, n) => rawEx.pora_web_copy_buf_u32(h, 3, 0, p, n)),
    pora_web_svt_info: rawEx.pora_web_svt_info || ((h, p, n) => rawEx.pora_web_copy_buf_u32(h, 1, 0, p, n)),
    pora_web_coop_checksum: rawEx.pora_web_coop_checksum || ((h, uc, p, n) => rawEx.pora_web_copy_buf_u32(h, 2, uc, p, n)),
    pora_web_coop_can_predict: rawEx.pora_web_coop_can_predict || ((h) => rawEx.pora_web_free(h, 4)),
    pora_web_arpg_create: (seedVal, bId, pCnt) => rawEx.pora_web_create(seedVal >>> 0, (0x40000000 | (bId & 1) | (((Math.max(1, Math.min(4, pCnt || 2)) - 1) & 3) << 1)) >>> 0),
    pora_web_arpg_free: (h) => rawEx.pora_web_free(h, 5),
    pora_web_arpg_step: (h, mx, mz, btns, op, arg, pid, aimYawRad, aimDistM, steps, pMode) => {
      const yawQ = Math.max(-127, Math.min(127, Math.round((aimYawRad / Math.PI) * 127)));
      const distQ = Math.max(0, Math.min(255, Math.round((aimDistM / 16.0) * 255)));
      const cmdBtns = ((btns & 0xFFF) | ((op & 0xF) << 12) | ((arg & 0xFF) << 16) | ((pid & 3) << 24)) >>> 0;
      const aimPk = ((yawQ + 128) & 0xFF) | ((distQ & 0xFF) << 8);
      return rawEx.pora_web_step(h, -3.0, mx, mz, cmdBtns, aimPk, steps >>> 0, pMode >>> 0) >>> 0;
    },
    pora_web_arpg_hud: (h, pid, p, n) => rawEx.pora_web_copy_buf_u32(h, 4, pid & 3, p, n),
    pora_web_arpg_gear: (h, pid, p, n) => rawEx.pora_web_copy_buf_u32(h, 4, 4 + (pid & 3), p, n),
    pora_web_arpg_loot_items: (h, p, n) => rawEx.pora_web_copy_buf_u32(h, 4, 8, p, n),
    pora_web_arpg_loot_pos: (h, p, n) => rawEx.pora_web_copy_buf_f32(h, 4, 0, p, n),
    pora_web_arpg_heroes: (h, p, n) => rawEx.pora_web_copy_buf_f32(h, 4, 1, p, n),
    pora_web_coop_script_input: rawEx.pora_web_coop_script_input || ((sid, slot, tick, p, n) => rawEx.pora_web_copy_buf_f32(BigInt(slot & 3), 3, (((sid & 0xFF) << 24) | (tick & 0xFFFFFF)) >>> 0, p, n)),
    pora_web_copy_audio_events: rawEx.pora_web_copy_audio_events || ((h, p, n) => rawEx.pora_web_copy_buf_f32(h, 0, 3, p, n)),
    pora_web_copy_dynamic_meshes: rawEx.pora_web_copy_dynamic_meshes || ((h, p, n) => rawEx.pora_web_copy_buf_f32(h, 0, 4, p, n)),
    pora_web_copy_particle_emitters: rawEx.pora_web_copy_particle_emitters || ((h, p, n) => rawEx.pora_web_copy_buf_f32(h, 0, 5, p, n)),
    pora_web_copy_bone_palettes: rawEx.pora_web_copy_bone_palettes || ((h, p, n) => rawEx.pora_web_copy_buf_f32(h, 0, 6, p, n)),
    pora_web_copy_sdf_occluders: rawEx.pora_web_copy_sdf_occluders || ((h, p, n) => rawEx.pora_web_copy_buf_f32(h, 0, 7, p, n)),
    pora_web_coop_copy_uniforms: rawEx.pora_web_coop_copy_uniforms || ((h, p, n) => rawEx.pora_web_copy_buf_f32(h, 1, 0, p, n)),
    pora_web_coop_copy_instances: rawEx.pora_web_coop_copy_instances || ((h, p, n) => rawEx.pora_web_copy_buf_f32(h, 1, 1, p, n)),
    pora_web_coop_copy_lights: rawEx.pora_web_coop_copy_lights || ((h, p, n) => rawEx.pora_web_copy_buf_f32(h, 1, 2, p, n)),
    pora_web_coop_copy_audio_events: rawEx.pora_web_coop_copy_audio_events || ((h, p, n) => rawEx.pora_web_copy_buf_f32(h, 1, 3, p, n)),
    pora_web_coop_copy_dynamic_meshes: rawEx.pora_web_coop_copy_dynamic_meshes || ((h, p, n) => rawEx.pora_web_copy_buf_f32(h, 1, 4, p, n)),
    pora_web_coop_copy_particle_emitters: rawEx.pora_web_coop_copy_particle_emitters || ((h, p, n) => rawEx.pora_web_copy_buf_f32(h, 1, 5, p, n)),
    pora_web_coop_copy_bone_palettes: rawEx.pora_web_coop_copy_bone_palettes || ((h, p, n) => rawEx.pora_web_copy_buf_f32(h, 1, 6, p, n)),
    pora_web_coop_copy_sdf_occluders: rawEx.pora_web_coop_copy_sdf_occluders || ((h, p, n) => rawEx.pora_web_copy_buf_f32(h, 1, 7, p, n)),
    pora_web_coop_destroy: rawEx.pora_web_coop_destroy || ((h) => rawEx.pora_web_free(h, 1)),
    pora_web_mesh_pool_destroy: rawEx.pora_web_mesh_pool_destroy || ((h) => rawEx.pora_web_free(h, 2)),
    pora_web_svt_destroy: rawEx.pora_web_svt_destroy || ((h) => rawEx.pora_web_free(h, 3)),
    pora_web_mesh_pool_counts: rawEx.pora_web_mesh_pool_counts || ((h, p, n) => rawEx.pora_web_copy_buf_u32(h, 0, 0, p, n)),
    pora_web_copy_mesh_pool_indices: rawEx.pora_web_copy_mesh_pool_indices || ((h, p, n) => rawEx.pora_web_copy_buf_u32(h, 0, 1, p, n)),
    pora_web_copy_mesh_pool_descriptors: rawEx.pora_web_copy_mesh_pool_descriptors || ((h, p, n) => rawEx.pora_web_copy_buf_u32(h, 0, 2, p, n)),
    pora_web_copy_skin_weights: rawEx.pora_web_copy_skin_weights || ((h, p, n) => rawEx.pora_web_copy_buf_u32(h, 0, 3, p, n)),
    pora_web_copy_nanite_clusters: rawEx.pora_web_copy_nanite_clusters || ((h, p, n) => rawEx.pora_web_copy_buf_u32(h, 0, 4, p, n)),
    pora_web_copy_nanite_tris: rawEx.pora_web_copy_nanite_tris || ((h, p, n) => rawEx.pora_web_copy_buf_u32(h, 0, 5, p, n)),
    pora_web_svt_copy_nb_blocks: rawEx.pora_web_svt_copy_nb_blocks || ((h, p, n) => rawEx.pora_web_copy_buf_u32(h, 1, 1, p, n)),
    pora_web_svt_copy_nb_weights: rawEx.pora_web_svt_copy_nb_weights || ((h, p, n) => rawEx.pora_web_copy_buf_u32(h, 1, 2, p, n)),
    pora_web_copy_mesh_pool_vertices: rawEx.pora_web_copy_mesh_pool_vertices || ((h, p, n) => rawEx.pora_web_copy_buf_f32(h, 2, 0, p, n)),
    pora_web_copy_mesh_pool_clusters: rawEx.pora_web_copy_mesh_pool_clusters || ((h, p, n) => rawEx.pora_web_copy_buf_f32(h, 2, 1, p, n)),
    pora_web_svt_copy_physical: rawEx.pora_web_svt_copy_physical || ((h, p, n) => rawEx.pora_web_svt_copy_u8(h, 0, p, n)),
    pora_web_svt_copy_indirection: rawEx.pora_web_svt_copy_indirection || ((h, p, n) => rawEx.pora_web_svt_copy_u8(h, 1, p, n)),
    pora_web_svt_copy_normal: rawEx.pora_web_svt_copy_normal || ((h, p, n) => rawEx.pora_web_svt_copy_u8(h, 2, p, n)),
    pora_web_coop_create: rawEx.pora_web_coop_create || ((seedVal, slotVal) => rawEx.pora_web_create(seedVal >>> 0, (0x80000000 | (slotVal & 1)) >>> 0)),
    pora_web_coop_extract_frame: rawEx.pora_web_coop_extract_frame || ((h, w, hh, m, uc) => rawEx.pora_web_step(h, uc ? -2.0 : -1.0, 0, 0, 0, w, hh, m)),
    pora_web_coop_metrics: rawEx.pora_web_coop_metrics || ((h, _r, _j, _l, _p, _t, ptr, n) => rawEx.pora_web_copy_buf_f32(h, 1, 8, ptr, n)),
    pora_web_coop_pack_latest: rawEx.pora_web_coop_pack_latest || ((h, p, n) => rawEx.pora_web_coop_pack_u8 ? rawEx.pora_web_coop_pack_u8(h, 0, 0, p, n) : rawEx.pora_web_svt_copy_u8(h, 3, p, n)),
    pora_web_coop_make_ping: rawEx.pora_web_coop_make_ping || ((h, t, p, n) => rawEx.pora_web_coop_pack_u8 ? rawEx.pora_web_coop_pack_u8(h, 1, t, p, n) : rawEx.pora_web_svt_copy_u8(h, (((t << 3) | 5) >>> 0), p, n)),
    pora_web_coop_make_audit: rawEx.pora_web_coop_make_audit || ((h, p, n) => rawEx.pora_web_coop_pack_u8 ? rawEx.pora_web_coop_pack_u8(h, 2, 0, p, n) : rawEx.pora_web_svt_copy_u8(h, 4, p, n)),
  };

  const game = ex.pora_web_create(seed, initialEnemies);
  if (game === 0n) {
    showError("Failed to initialize Blood ArenaGame in WASM.");
    window.__PORA_CAPTURE_ERROR = "pora_web_create failed";
    return;
  }
  const arpgHandle = ex.pora_web_arpg_create(seed, initialBiomeId, 2);
  if (arpgHandle !== 0n && initialWeaponKind > 0) {
    ex.pora_web_arpg_step(arpgHandle, 0, 0, 0, 7, initialWeaponKind, 0, 0, 6.0, 1, 0);
  }

  // Persistent WASM scratch transfer buffers (zero per-frame allocs!)
  const uPtr = ex.blood_alloc(UNIFORM_FLOATS * 4, 16) >>> 0;
  const iPtr = ex.blood_alloc(MAX_INSTANCES * 16 * 4, 16) >>> 0;
  const lPtr = ex.blood_alloc(MAX_LIGHTS * 8 * 4, 16) >>> 0;
  const sPtr = ex.blood_alloc(8 * 4, 16) >>> 0;
  const aPtr = ex.blood_alloc(64 * 4 * 4, 16) >>> 0;
  const pktOutPtr = ex.blood_alloc(96, 16) >>> 0;
  const pktInPtr = ex.blood_alloc(128, 16) >>> 0;
  const pktReplyPtr = ex.blood_alloc(96, 16) >>> 0;
  const mPtr = ex.blood_alloc(20 * 4, 16) >>> 0;
  const csPtr = ex.blood_alloc(4 * 4, 16) >>> 0;
  const emPtr = ex.blood_alloc(MAX_PARTICLE_EMITTERS * 8 * 4, 16) >>> 0;
  const bonePtr = ex.blood_alloc(MAX_SKIN_BONES * 12 * 4, 16) >>> 0;
  const sdfPtr = ex.blood_alloc(MAX_SDF_OCCLUDERS * 8 * 4, 16) >>> 0;
  const scriptInPtr = ex.blood_alloc(4 * 4, 16) >>> 0;
  const arpgHudPtr = ex.blood_alloc(35 * 4, 16) >>> 0;
  const arpgGearPtr = ex.blood_alloc(88 * 4, 16) >>> 0;
  const arpgLootPosPtr = ex.blood_alloc(32 * 4 * 4, 16) >>> 0;
  const arpgHeroesPtr = ex.blood_alloc(4 * 8 * 4, 16) >>> 0;

  const meshPool = uploadWasmMeshPool(device, ex);
  const dynMaxVerts = Math.max(
    DYN_MESH_VERTS,
    meshPool.meshCount >= 27 ? (meshPool.ranges[5].vertexCount + meshPool.ranges[20].vertexCount) : DYN_MESH_VERTS
  );
  const dynVPtr = ex.blood_alloc(dynMaxVerts * 8 * 4, 16) >>> 0;
  const svtAtlas = uploadWasmSvtAtlas(device, ex);
  const backend = await createRenderBackend(device, format, meshPool, svtAtlas, wantV4);
  const audio = new PoraSpatialAudio(captureMode);

  let curW = 0, curH = 0;
  const ensureSize = () => {
    const dpr = captureMode || forcedW > 0 ? 1 : Math.min(window.devicePixelRatio || 1, 2);
    const w = forcedW > 0 ? forcedW : Math.max(1, Math.floor(window.innerWidth * dpr));
    const h = forcedH > 0 ? forcedH : Math.max(1, Math.floor(window.innerHeight * dpr));
    if (w !== curW || h !== curH) {
      curW = w; curH = h;
      canvas.width = w; canvas.height = h;
      if (captureMode || forcedW > 0) {
        canvas.style.width = `${w}px`;
        canvas.style.height = `${h}px`;
      }
      ctx.configure({ device, format, alphaMode: "opaque" });
      backend.resize(w, h);
    }
  };

  const keys = new Set();
  const mouseState = { ndcX: 0, ndcY: 0, lmb: false, rmb: false, aimYaw: 0, aimDist: 6.0 };
  const invVpScratch = new Float32Array(16);
  const lastVpMat = new Float32Array(16);
  const lastHeroPos = new Float32Array([0, 0, 0]);
  const pendingRpgCmds = [];
  const queueRpgCmd = (op, arg) => {
    pendingRpgCmds.push({ op: op & 0xF, arg: arg & 0xFF });
    audio.unlock();
  };
  let drawerOpen = false;
  let diagMode = initialDiagMode;
  let biomeId = initialBiomeId;
  let weaponKind = initialWeaponKind;
  let qualityPreset = initialQualityPreset;
  const packedDiagMode = () => ((diagMode & 0xF) | ((qualityPreset & 1) << 4) | ((biomeId & 1) << 5)) >>> 0;
  const setDiag = (m) => {
    diagMode = m;
    document.querySelectorAll("#diag button").forEach((b) => b.classList.toggle("active", Number(b.dataset.mode) === m));
  };
  const setBiome = (bId) => {
    biomeId = bId ? 1 : 0;
    document.querySelectorAll("#biome-toggle button").forEach((b) => b.classList.toggle("active", Number(b.dataset.biome) === biomeId));
    queueRpgCmd(6, biomeId);
  };
  const setWeapon = (wk) => {
    weaponKind = wk & 3;
    document.querySelectorAll("#weapon-toggle button").forEach((b) => b.classList.toggle("active", Number(b.dataset.weapon) === weaponKind));
    queueRpgCmd(7, weaponKind);
  };
  const setPreset = (qId) => {
    qualityPreset = qId ? 1 : 0;
    document.querySelectorAll("#preset-toggle button").forEach((b) => b.classList.toggle("active", Number(b.dataset.preset) === qualityPreset));
  };
  const setDrawerOpen = (open) => {
    drawerOpen = Boolean(open);
    const el = document.getElementById("arpg-drawer");
    if (el) el.classList.toggle("open", drawerOpen);
    if (!drawerOpen) {
      const tt = document.getElementById("arpg-tooltip");
      if (tt) tt.style.display = "none";
    }
  };

  // Mouse ray-terrain ground-plane aiming (`pointer NDC -> inverse VP -> y = heroY`)
  const updateAimFromPointer = () => {
    if (!invertMat4(lastVpMat, invVpScratch)) {
      mouseState.aimYaw = Math.atan2(mouseState.ndcX, -mouseState.ndcY);
      mouseState.aimDist = Math.min(16, Math.hypot(mouseState.ndcX, mouseState.ndcY) * 10);
      return;
    }
    const nx = mouseState.ndcX, ny = mouseState.ndcY;
    const unproj = (nz) => {
      const x = invVpScratch[0] * nx + invVpScratch[4] * ny + invVpScratch[8] * nz + invVpScratch[12];
      const y = invVpScratch[1] * nx + invVpScratch[5] * ny + invVpScratch[9] * nz + invVpScratch[13];
      const z = invVpScratch[2] * nx + invVpScratch[6] * ny + invVpScratch[10] * nz + invVpScratch[14];
      const w = invVpScratch[3] * nx + invVpScratch[7] * ny + invVpScratch[11] * nz + invVpScratch[15];
      const iw = Math.abs(w) > 1e-6 ? 1.0 / w : 1.0;
      return [x * iw, y * iw, z * iw];
    };
    const [ox, oy, oz] = unproj(0.0);
    const [fx, fy, fz] = unproj(1.0);
    const dx = fx - ox, dy = fy - oy, dz = fz - oz;
    const hx = lastHeroPos[0], hy = lastHeroPos[1], hz = lastHeroPos[2];
    if (Math.abs(dy) > 1e-4) {
      const t = (hy - oy) / dy;
      if (t > 0 && t < 500) {
        const hitX = ox + dx * t;
        const hitZ = oz + dz * t;
        const vx = hitX - hx, vz = hitZ - hz;
        mouseState.aimYaw = Math.atan2(vx, vz);
        mouseState.aimDist = Math.max(0, Math.min(16, Math.hypot(vx, vz)));
        return;
      }
    }
    mouseState.aimYaw = Math.atan2(dx, dz);
    mouseState.aimDist = 6.0;
  };

  setDiag(initialDiagMode);
  setBiome(initialBiomeId);
  setWeapon(initialWeaponKind);
  pendingRpgCmds.length = 0; // initial biome/weapon already applied on spawn
  setPreset(initialQualityPreset);
  document.querySelectorAll("#diag button").forEach((b) => b.addEventListener("click", () => setDiag(Number(b.dataset.mode))));
  document.querySelectorAll("#biome-toggle button").forEach((b) => b.addEventListener("click", () => setBiome(Number(b.dataset.biome))));
  document.querySelectorAll("#weapon-toggle button").forEach((b) => b.addEventListener("click", () => setWeapon(Number(b.dataset.weapon))));
  document.querySelectorAll("#preset-toggle button").forEach((b) => b.addEventListener("click", () => setPreset(Number(b.dataset.preset))));
  document.getElementById("diag-toggle-btn")?.addEventListener("click", () => document.getElementById("diag")?.classList.toggle("collapsed"));
  document.getElementById("btn-drawer")?.addEventListener("click", () => setDrawerOpen(!drawerOpen));
  document.getElementById("lvl-badge")?.addEventListener("click", () => setDrawerOpen(!drawerOpen));
  document.getElementById("btn-drawer-close")?.addEventListener("click", () => setDrawerOpen(false));

  // Build static hotbar DOM & drawer widgets once (zero GC per frame)
  const elHotbar = document.getElementById("skill-hotbar");
  const hotbarRefs = [];
  const manualBtnMask = { mask: 0 };
  if (elHotbar) {
    elHotbar.innerHTML = ARPG_SKILL_DEFS.map((sk) => `
      <button type="button" class="skill-slot" data-slot="${sk.slot}" data-btn="${sk.btn}" title="${sk.name} [${sk.key}]">
        <span class="skill-key">${sk.key}</span>
        ${sk.mana > 0 ? `<span class="skill-mana">${sk.mana}</span>` : ""}
        <svg viewBox="0 0 24 24" class="skill-svg">${sk.icon}</svg>
        <span class="skill-slot-name">${sk.name}</span>
        <div class="skill-cd-sweep"></div>
        <span class="skill-cd-txt"></span>
      </button>
    `).join("");
    elHotbar.querySelectorAll(".skill-slot").forEach((btn) => {
      const bit = Number(btn.dataset.btn) | 0;
      const press = () => {
        audio.unlock();
        manualBtnMask.mask |= bit;
        btn.classList.add("pressed");
        setTimeout(() => { manualBtnMask.mask &= ~bit; btn.classList.remove("pressed"); }, 140);
      };
      btn.addEventListener("pointerdown", press);
      hotbarRefs.push({
        el: btn,
        svg: btn.querySelector(".skill-svg"),
        name: btn.querySelector(".skill-slot-name"),
        sweep: btn.querySelector(".skill-cd-sweep"),
        cdTxt: btn.querySelector(".skill-cd-txt"),
        def: ARPG_SKILL_DEFS[Number(btn.dataset.slot)],
      });
    });
  }
  document.getElementById("flask-btn")?.addEventListener("click", () => {
    audio.unlock();
    manualBtnMask.mask |= 64;
    setTimeout(() => { manualBtnMask.mask &= ~64; }, 140);
  });

  const elTooltip = document.getElementById("arpg-tooltip");
  const showTooltip = (ev, title, color, meta, stats) => {
    if (!elTooltip || captureMode || hideHudParam) return;
    document.getElementById("tt-name").textContent = title;
    document.getElementById("tt-name").style.color = color;
    document.getElementById("tt-meta").textContent = meta;
    document.getElementById("tt-stats").textContent = stats;
    elTooltip.style.display = "block";
    elTooltip.style.left = `${Math.min(window.innerWidth - 245, ev.clientX + 14)}px`;
    elTooltip.style.top = `${Math.min(window.innerHeight - 130, ev.clientY + 14)}px`;
  };
  const hideTooltip = () => { if (elTooltip) elTooltip.style.display = "none"; };

  const elEquipGrid = document.getElementById("equip-grid");
  const equipSlotEls = [];
  if (elEquipGrid) {
    for (let s = 0; s < 6; s++) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "item-slot";
      b.innerHTML = `<span class="slot-k">${ARPG_SLOT_NAMES[s]}</span><span class="slot-v">Empty</span><span class="slot-pwr"></span>`;
      b.addEventListener("click", () => queueRpgCmd(4, s)); // RPG_CMD_UNEQUIP_GEAR_SLOT
      b.addEventListener("pointerleave", hideTooltip);
      elEquipGrid.appendChild(b);
      equipSlotEls.push(b);
    }
  }
  const elInvGrid = document.getElementById("inv-grid");
  const invSlotEls = [];
  if (elInvGrid) {
    for (let i = 0; i < 16; i++) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "item-slot";
      b.innerHTML = `<span class="slot-v" style="color:#635c54">&mdash;</span><span class="slot-pwr"></span>`;
      b.addEventListener("click", (ev) => queueRpgCmd(ev.shiftKey ? 5 : 3, i)); // SALVAGE or EQUIP
      b.addEventListener("pointerleave", hideTooltip);
      elInvGrid.appendChild(b);
      invSlotEls.push(b);
    }
  }
  const elStatList = document.getElementById("stat-list");
  const statRowEls = [];
  if (elStatList) {
    for (const sm of ARPG_STAT_META) {
      const row = document.createElement("div");
      row.className = "stat-row";
      row.title = sm.tip;
      row.innerHTML = `<span class="stat-lbl">${sm.label}</span><span class="stat-right"><strong class="stat-v">10</strong><button type="button" class="stat-plus" aria-label="Add ${sm.label}">+</button></span>`;
      const plusBtn = row.querySelector(".stat-plus");
      plusBtn.addEventListener("click", () => queueRpgCmd(1, sm.id)); // RPG_CMD_ALLOC_STAT
      elStatList.appendChild(row);
      statRowEls.push({ valEl: row.querySelector(".stat-v"), plusBtn });
    }
  }
  const elTreeCols = document.getElementById("skill-tree-cols");
  const elTreeSvg = document.getElementById("skill-tree-svg");
  const treeNodeEls = [];
  if (elTreeCols) {
    const pathNames = ["Vanguard", "Shadow", "Arcanist"];
    const cols = pathNames.map((pn) => {
      const c = document.createElement("div");
      c.className = "tree-col";
      c.innerHTML = `<div class="tree-col-hdr">${pn}</div>`;
      elTreeCols.appendChild(c);
      return c;
    });
    for (const nd of ARPG_SKILL_TREE) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "tree-node";
      b.innerHTML = `<div class="tree-node-name">${nd.name}</div><div class="tree-node-sub">${nd.sub}</div>`;
      b.addEventListener("click", () => queueRpgCmd(2, nd.id)); // RPG_CMD_UNLOCK_SKILL_NODE
      b.addEventListener("pointerenter", (ev) => showTooltip(ev, nd.name, "#fbbf24", `${pathNames[nd.col]} · Tier ${nd.tier + 1}`, nd.sub));
      b.addEventListener("pointerleave", hideTooltip);
      cols[nd.col].appendChild(b);
      treeNodeEls.push(b);
    }
    if (elTreeSvg) {
      elTreeSvg.innerHTML = [0, 1, 2].map((ci) => {
        const cx = 63 + ci * 127;
        return `<line x1="${cx}" y1="42" x2="${cx}" y2="256" stroke="rgba(139,106,59,0.55)" stroke-width="2.5" stroke-dasharray="4 3"/>`;
      }).join("");
    }
  }

  let lastGearSig = "";
  let prevArpgLevel = 1;
  let prevArpgLoot = 0;
  const syncArpgHud = (snapGpuMs = 0) => {
    if (arpgHandle === 0n || captureMode || hideHudParam) return null;
    ex.pora_web_arpg_hud(arpgHandle, 0, arpgHudPtr, 35);
    const hu = new Uint32Array(ex.memory.buffer, arpgHudPtr, 35);
    const hf = new Float32Array(ex.memory.buffer, arpgHudPtr, 35);
    const lvl = hu[3], xp = hu[4], xpNext = Math.max(1, hu[5]);
    const hp = hf[6], maxHp = Math.max(1, hf[7]);
    const mana = hf[8], maxMana = Math.max(1, hf[9]), shield = hf[10];
    const flasks = hu[11], statPts = hu[12], skillPts = hu[13];
    const mask = hu[18], wk = hu[19] & 3;
    const lootCnt = hu[30], allyHpPct = hu[31], allyDowned = hu[32] !== 0;

    if (lvl > prevArpgLevel) audio.dispatchEvents(new Float32Array([18, 0, 0, 1.0]), 1);
    if (lootCnt > prevArpgLoot) audio.dispatchEvents(new Float32Array([19, 0, 0, 1.0]), 1);
    prevArpgLevel = lvl; prevArpgLoot = lootCnt;

    const hpPct = Math.max(0, Math.min(100, (hp / maxHp) * 100));
    const mpPct = Math.max(0, Math.min(100, (mana / maxMana) * 100));
    const xpPct = Math.max(0, Math.min(100, (xp / xpNext) * 100));
    const elHpL = document.getElementById("hp-liquid"); if (elHpL) elHpL.style.height = `${hpPct.toFixed(1)}%`;
    const elMpL = document.getElementById("mana-liquid"); if (elMpL) elMpL.style.height = `${mpPct.toFixed(1)}%`;
    const elHpT = document.getElementById("h-hp-txt"); if (elHpT) elHpT.textContent = `${Math.round(hp)}/${Math.round(maxHp)}`;
    const elMpT = document.getElementById("h-mana-txt"); if (elMpT) elMpT.textContent = `${Math.round(mana)}/${Math.round(maxMana)}`;
    const elRim = document.getElementById("shield-rim"); if (elRim) elRim.classList.toggle("active", shield > 0.5);
    const elShV = document.getElementById("shield-val"); if (elShV) elShV.textContent = shield > 0.5 ? `AEGIS ${Math.round(shield)}` : "";
    const elLv = document.getElementById("h-level"); if (elLv) elLv.textContent = `Lv. ${lvl}`;
    const elXp = document.getElementById("xp-bar-fill"); if (elXp) elXp.style.width = `${xpPct.toFixed(1)}%`;
    const unspent = statPts + skillPts;
    const elUnsp = document.getElementById("unspent-badge");
    if (elUnsp) {
      elUnsp.style.display = unspent > 0 ? "inline-block" : "none";
      elUnsp.textContent = `+${unspent}`;
    }
    const elPips = document.getElementById("flask-pips");
    if (elPips) {
      elPips.querySelectorAll(".flask-pip").forEach((p, idx) => p.classList.toggle("filled", idx < flasks));
    }
    document.getElementById("flask-btn")?.classList.toggle("empty", flasks === 0);
    const elAllyF = document.getElementById("h-ally-fill"); if (elAllyF) elAllyF.style.width = `${allyHpPct}%`;
    const elAllyH = document.getElementById("h-ally-hp"); if (elAllyH) elAllyH.textContent = `${allyHpPct}%`;
    const elAllyA = document.getElementById("ally-downed-alert"); if (elAllyA) elAllyA.style.display = allyDowned ? "block" : "none";
    const elLoot = document.getElementById("h-loot"); if (elLoot) elLoot.textContent = String(lootCnt);
    const elGpu = document.getElementById("h-gpu-ms"); if (elGpu && snapGpuMs > 0) elGpu.textContent = `${snapGpuMs.toFixed(1)} ms`;

    const cds = [hf[21], hf[22], hf[23], hf[24], hf[25], hf[26]];
    for (let i = 0; i < hotbarRefs.length; i++) {
      const hr = hotbarRefs[i];
      const cd = Math.max(0, cds[i] || 0);
      const frac = Math.min(1, cd / hr.def.cdMax);
      hr.el.classList.toggle("oom", mana < hr.def.mana);
      hr.sweep.style.opacity = cd > 0.01 ? "1" : "0";
      hr.sweep.style.background = `conic-gradient(rgba(0,0,0,0.78) ${(frac * 360).toFixed(1)}deg, transparent 0deg)`;
      hr.cdTxt.textContent = cd > 0.05 ? cd.toFixed(cd < 1 ? 1 : 0) : "";
      if (i === 0) {
        hr.svg.innerHTML = ARPG_WEAPON_ICONS[wk] || ARPG_WEAPON_ICONS[0];
        hr.name.textContent = ARPG_WEAPON_NAMES[wk] || "Strike";
      }
    }

    if (drawerOpen) {
      const elSP = document.getElementById("d-stat-pts"); if (elSP) elSP.textContent = String(statPts);
      const elKP = document.getElementById("d-skill-pts"); if (elKP) elKP.textContent = String(skillPts);
      for (let i = 0; i < 4; i++) {
        statRowEls[i].valEl.textContent = String(hu[14 + i]);
        statRowEls[i].plusBtn.disabled = statPts === 0;
      }
      for (let i = 0; i < 12; i++) {
        const nd = ARPG_SKILL_TREE[i];
        const unlocked = ((mask >>> i) & 1) !== 0;
        const prereqOk = nd.prereq < 0 || (((mask >>> nd.prereq) & 1) !== 0);
        const avail = !unlocked && prereqOk && skillPts > 0;
        treeNodeEls[i].className = `tree-node${unlocked ? " unlocked" : avail ? " available" : ""}`;
      }
      ex.pora_web_arpg_gear(arpgHandle, 0, arpgGearPtr, 88);
      const gBuf = new Uint32Array(ex.memory.buffer, arpgGearPtr, 88);
      let sig = `${hu[0]}:${wk}`;
      for (let k = 0; k < 88; k += 4) sig += `:${gBuf[k]}`;
      if (sig !== lastGearSig) {
        lastGearSig = sig;
        for (let s = 0; s < 6; s++) {
          const it = decodeArpgItem(gBuf, s * 4);
          const el = equipSlotEls[s];
          el.className = `item-slot${it ? ` rarity-${it.rarity}` : ""}`;
          el.querySelector(".slot-v").textContent = it ? it.name : "Empty";
          el.querySelector(".slot-pwr").textContent = it ? `Pwr ${it.power}` : "";
          el.onpointerenter = it
            ? (ev) => showTooltip(ev, it.name, ARPG_RARITY_COLORS[it.rarity], `${ARPG_RARITY_NAMES[it.rarity]} ${ARPG_SLOT_NAMES[it.slot]} · iLvl ${it.itemLevel}`, `Power ${it.power} · +${it.valA} ${ARPG_AFFIX_NAMES[it.affixA & 7]}${it.valB ? ` · +${it.valB} ${ARPG_AFFIX_NAMES[it.affixB & 7]}` : ""}`)
            : null;
        }
        for (let i = 0; i < 16; i++) {
          const it = decodeArpgItem(gBuf, (6 + i) * 4);
          const el = invSlotEls[i];
          el.className = `item-slot${it ? ` rarity-${it.rarity}` : ""}`;
          el.querySelector(".slot-v").textContent = it ? it.name.split(" ")[1] || it.name : "—";
          el.querySelector(".slot-v").style.color = it ? ARPG_RARITY_COLORS[it.rarity] : "#5e574f";
          el.querySelector(".slot-pwr").textContent = it ? `${it.power}` : "";
          el.onpointerenter = it
            ? (ev) => showTooltip(ev, it.name, ARPG_RARITY_COLORS[it.rarity], `${ARPG_RARITY_NAMES[it.rarity]} ${ARPG_SLOT_NAMES[it.slot]} · iLvl ${it.itemLevel}`, `Power ${it.power} · +${it.valA} ${ARPG_AFFIX_NAMES[it.affixA & 7]}${it.valB ? ` · +${it.valB} ${ARPG_AFFIX_NAMES[it.affixB & 7]}` : ""}`)
            : null;
        }
      }
    }
    return { tick: hu[0], biomeId: hu[1], level: lvl, hp, mana, shield, weaponKind: wk, lootCnt, skillMask: mask };
  };

  canvas.addEventListener("pointermove", (e) => {
    const rect = canvas.getBoundingClientRect();
    mouseState.ndcX = ((e.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
    mouseState.ndcY = 1 - ((e.clientY - rect.top) / Math.max(1, rect.height)) * 2;
    updateAimFromPointer();
  });
  canvas.addEventListener("pointerdown", (e) => {
    audio.unlock();
    if (e.button === 0) mouseState.lmb = true;
    else if (e.button === 2) mouseState.rmb = true;
  });
  window.addEventListener("pointerup", (e) => {
    if (e.button === 0) mouseState.lmb = false;
    else if (e.button === 2) mouseState.rmb = false;
  });
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  const collectArpgButtons = () => {
    let b = manualBtnMask.mask;
    if (mouseState.lmb) b |= 1;
    if (mouseState.rmb) b |= 2;
    if (keys.has("Digit1") || keys.has("KeyQ")) b |= 4;
    if (keys.has("Digit2") || (keys.has("KeyW") && keys.has("ShiftLeft"))) b |= 8;
    if (keys.has("Digit3") || keys.has("KeyE")) b |= 16;
    if (keys.has("Digit4") || keys.has("KeyR")) b |= 32;
    if (keys.has("KeyF")) b |= 64;
    if (keys.has("Space") || keys.has("KeyG")) b |= 128;
    return b;
  };

  window.addEventListener("keydown", (e) => {
    if (document.activeElement && document.activeElement.tagName === "INPUT") return;
    audio.unlock();
    keys.add(e.code);
    if (e.code === "KeyI" || e.code === "KeyC" || e.code === "KeyK") {
      setDrawerOpen(!drawerOpen);
      return;
    }
    if (e.code === "Escape" && drawerOpen) {
      setDrawerOpen(false);
      return;
    }
    if (e.key === "5") setDiag(4);
    else if (e.key === "6") setDiag(5);
    else if (e.key === "7") setDiag(6);
    else if (e.key === "8") setDiag(7);
    else if (e.key === "9") setDiag(8);
    else if (e.key === "0") setDiag(9);
    else if (e.key === "-") setDiag(10);
    else if (e.key === "=") setDiag(11);
    else if (e.key === "[") setDiag(12);
    else if (e.key === "]") setDiag(13);
  });
  window.addEventListener("pointerdown", () => audio.unlock());
  window.addEventListener("keyup", (e) => keys.delete(e.code));

  const sortedScratch = new Float32Array(MAX_INSTANCES * 16);
  const counts = new Uint32Array(MAX_MESH_ASSETS);
  const offsets = new Uint32Array(MAX_MESH_ASSETS);
  const cursor = new Uint32Array(MAX_MESH_ASSETS);

  const renderCopiedBuffers = (copiedInst, copiedLights, copiedEmitters = 0, copiedBones = 0, copiedSdfs = 0) => {
    const memBuf = ex.memory.buffer;
    const uView = new Float32Array(memBuf, uPtr, UNIFORM_FLOATS);
    lastVpMat.set(uView.subarray(0, 16));
    lastHeroPos[0] = uView[60]; lastHeroPos[1] = uView[61]; lastHeroPos[2] = uView[62];
    const iView = new Float32Array(memBuf, iPtr, copiedInst * 16);
    const lView = new Float32Array(memBuf, lPtr, Math.max(1, copiedLights) * 8);
    const emView = copiedEmitters > 0 ? new Float32Array(memBuf, emPtr, copiedEmitters * 8) : null;
    const boneView = copiedBones > 0 ? new Float32Array(memBuf, bonePtr, copiedBones * 12) : null;
    const sdfView = copiedSdfs > 0 ? new Float32Array(memBuf, sdfPtr, copiedSdfs * 8) : null;

    counts.fill(0, 0, meshPool.meshCount);
    for (let i = 0; i < copiedInst; i++) {
      let mk = Math.round(iView[i * 16 + 7]);
      if (mk < 0 || mk >= meshPool.meshCount) mk = 0;
      counts[mk]++;
    }
    let run = 0;
    for (let m = 0; m < meshPool.meshCount; m++) {
      offsets[m] = run;
      cursor[m] = run;
      run += counts[m];
    }
    for (let i = 0; i < copiedInst; i++) {
      let mk = Math.round(iView[i * 16 + 7]);
      if (mk < 0 || mk >= meshPool.meshCount) mk = 0;
      const dst = cursor[mk]++ * 16;
      sortedScratch.set(iView.subarray(i * 16, i * 16 + 16), dst);
    }

    backend.render(
      ctx, uView, sortedScratch, copiedInst, lView, counts, offsets,
      emView, copiedEmitters, boneView, copiedBones, sdfView, copiedSdfs, iView,
    );
  };

  const syncDynamicMeshes = (gameHandle, isCoop = false) => {
    const fn = isCoop ? ex.pora_web_coop_copy_dynamic_meshes : ex.pora_web_copy_dynamic_meshes;
    if (typeof fn !== "function") return;
    if (meshPool.meshCount >= 27) {
      // Wave 9 non-contiguous dynamic vertex updates: HERO_CAPE_XPBD (5) + SWAYING_GRASS_REEDS (20)
      const cape = meshPool.ranges[5];
      const grass = meshPool.ranges[20];
      const totalReq = cape.vertexCount + grass.vertexCount;
      if (totalReq === 0 || totalReq > dynMaxVerts) return;
      const nVerts = fn(gameHandle, dynVPtr, totalReq * 8) >>> 0;
      if (nVerts > 0) {
        const dynView = new Float32Array(ex.memory.buffer, dynVPtr, nVerts * 8);
        const capeN = Math.min(cape.vertexCount, nVerts);
        if (capeN > 0) {
          device.queue.writeBuffer(meshPool.vBuf, cape.firstVertex * 32, dynView.subarray(0, capeN * 8));
        }
        const grassN = Math.min(grass.vertexCount, Math.max(0, nVerts - capeN));
        if (grassN > 0) {
          device.queue.writeBuffer(meshPool.vBuf, grass.firstVertex * 32, dynView.subarray(capeN * 8, (capeN + grassN) * 8));
        }
      }
      return;
    }
    if (meshPool.meshCount <= DYN_MESH_START) return;
    const nVerts = fn(gameHandle, dynVPtr, DYN_MESH_VERTS * 8) >>> 0;
    if (nVerts > 0) {
      const byteOffset = meshPool.ranges[DYN_MESH_START].firstVertex * 32;
      const dynView = new Float32Array(ex.memory.buffer, dynVPtr, nVerts * 8);
      device.queue.writeBuffer(meshPool.vBuf, byteOffset, dynView);
    }
  };

  const renderSoloState = () => {
    syncDynamicMeshes(game, false);
    ex.pora_web_copy_uniforms(game, uPtr, UNIFORM_FLOATS);
    const copiedInst = ex.pora_web_copy_instances(game, iPtr, MAX_INSTANCES * 16) >>> 0;
    const copiedLights = ex.pora_web_copy_lights(game, lPtr, MAX_LIGHTS * 8) >>> 0;
    const copiedEmitters = typeof ex.pora_web_copy_particle_emitters === "function"
      ? (ex.pora_web_copy_particle_emitters(game, emPtr, MAX_PARTICLE_EMITTERS * 8) >>> 0)
      : 0;
    const copiedBones = typeof ex.pora_web_copy_bone_palettes === "function"
      ? (ex.pora_web_copy_bone_palettes(game, bonePtr, MAX_SKIN_BONES * 12) >>> 0)
      : 0;
    const copiedSdfs = typeof ex.pora_web_copy_sdf_occluders === "function"
      ? (ex.pora_web_copy_sdf_occluders(game, sdfPtr, MAX_SDF_OCCLUDERS * 8) >>> 0)
      : 0;
    ex.pora_web_hud_stats(game, sPtr, 8);
    renderCopiedBuffers(copiedInst, copiedLights, copiedEmitters, copiedBones, copiedSdfs);
    const sView = new Uint32Array(ex.memory.buffer, sPtr, 8);
    return { copiedInst, copiedLights, sView };
  };

  if (captureMode) {
    ensureSize();
    const dt = Math.fround(1.0 / 60.0);
    const pMode = packedDiagMode();
    for (let t = 0; t < captureTicks; t++) {
      const angle = Math.fround(t * 0.055);
      const sn = Math.fround(Math.sin(angle));
      const cs = Math.fround(Math.cos(angle));
      ex.pora_web_step(game, dt, cs, sn, 0, curW, curH, pMode);
    }
    if (captureTicks === 0) {
      ex.pora_web_step(game, 0.0, 0.0, 0.0, 0, curW, curH, pMode);
    }
    const { copiedInst, copiedLights, sView } = renderSoloState();
    await device.queue.onSubmittedWorkDone();
    window.__PORA_CAPTURE_READY = {
      ok: true,
      width: curW,
      height: curH,
      ticks: captureTicks,
      mode: diagMode,
      biome: biomeId === 1 ? "sunken_crypt" : "eday_courtyard",
      location: biomeId === 1 ? "sunken_mire" : "ashen_highlands",
      weapon: ARPG_WEAPON_NAMES[weaponKind] || "Greatsword",
      biomeId,
      preset: qualityPreset === 1 ? "competitive_esports" : "ultra_aaa",
      qualityId: qualityPreset,
      competitiveMode: Boolean(backend.lastCompetitiveMode),
      activeRenderFlags: backend.lastRenderFlags || 0,
      instances: copiedInst,
      lights: copiedLights,
      score: sView[0],
      kills: sView[1],
      enemies: sView[4],
      format,
      meshPoolVerts: meshPool.vertexCount,
      meshPoolMeshes: meshPool.meshCount,
      v4Pipeline: backend.isV4,
      v5Pipeline: Boolean(backend.isV5),
      v6Pipeline: Boolean(backend.isV6),
      v8Pipeline: Boolean(backend.isV8),
      naniteActive: Boolean(backend.lastNaniteActive),
      hasNaniteVisbuf: Boolean(backend.hasNaniteVisbuf),
      hasNbSvt: Boolean(backend.hasNbSvt),
      hasTsrMotion: Boolean(backend.hasTsrMotion),
      naniteClusterCount: meshPool.naniteClusterCount || 0,
      nbSvtVramKb: backend.nbSvtVramKb || 0,
      hasGpuSkinning: Boolean(backend.hasGpuSkinning),
      hasRtSdfPass: Boolean(backend.hasRtSdfPass),
      rtMode: backend.lastCompetitiveMode ? 0 : (backend.rtMode || 0),
    };
    return;
  }

  // ===========================================================================
  // Live Zero-Desync Co-Op Multiplayer Session Controller
  // ===========================================================================
  let coopHandle = 0n;
  let coopActive = false;
  let coopMatchRunning = false;
  let coopTargetTicks = scriptTicksParam; // 0 = unlimited live play; >0 = scripted deterministic test run
  let coopScriptMode = resolvedCoopScriptId > 0 || scriptTicksParam > 0;
  let coopScriptId = resolvedCoopScriptId > 0 ? resolvedCoopScriptId : 1;
  let coopAccum = 0;
  let coopLastPingMs = 0;
  let coopLastAuditTick = 0;
  let coopRenderConfirmed = false;
  let coopFinalAckBursts = 0;
  let netState = null;

  const elIdle = document.getElementById("coop-idle");
  const elActive = document.getElementById("coop-active");
  const elMsg = document.getElementById("coop-msg");
  const elCode = document.getElementById("coop-room-code");
  const elDot = document.getElementById("coop-dot");
  const elStatus = document.getElementById("coop-status");
  const elInputCode = document.getElementById("input-room-code");

  const setCoopMsg = (text) => {
    if (elMsg) elMsg.textContent = text || "";
  };

  const destroyCoopHandle = () => {
    if (coopHandle !== 0n) {
      ex.pora_web_coop_destroy(coopHandle);
      coopHandle = 0n;
    }
    coopActive = false;
    coopMatchRunning = false;
    coopAccum = 0;
    coopLastAuditTick = 0;
    coopRenderConfirmed = false;
  };

  const initCoopSession = (sessionSeed, slot) => {
    destroyCoopHandle();
    coopHandle = ex.pora_web_coop_create(sessionSeed >>> 0, slot >>> 0);
    coopActive = coopHandle !== 0n;
    coopMatchRunning = true;
    coopAccum = 0;
    coopLastAuditTick = 0;
    coopLastPingMs = performance.now();
    coopRenderConfirmed = false;
    coopFinalAckBursts = 0;
  };

  const sendWasmPacket = (ptr, byteLen) => {
    if (byteLen <= 0) return;
    const view = new Uint8Array(ex.memory.buffer, ptr, byteLen);
    // Copy slice so WebSocket / RTCDataChannel never holds a detached WASM buffer view
    netClient.sendBinary(view.slice());
  };

  const netClient = new PoraNetClient({
    wsUrl: lobbyParam || undefined,
    transportPref,
    onStateChange: (st) => {
      netState = st;
      if (st.roomCode) {
        if (elIdle) elIdle.style.display = "none";
        if (elActive) elActive.style.display = "block";
        if (elCode) elCode.textContent = st.roomCode;
        if (elStatus) {
          elStatus.textContent = st.peers >= 2 ? `P${st.slot + 1} SYNCED` : `P${st.slot + 1} WAITING FOR FRIEND`;
        }
        if (elDot) {
          elDot.className = `dot ${st.peers >= 2 ? "synced" : "syncing"}`;
        }
        const mTrans = document.getElementById("m-transport");
        if (mTrans) mTrans.textContent = `${st.peers}/2 · ${st.transportName}`;
      } else {
        if (elIdle) elIdle.style.display = "block";
        if (elActive) elActive.style.display = "none";
        destroyCoopHandle();
      }
    },
    onMatchStart: ({ seed: matchSeed, slot }) => {
      initCoopSession(matchSeed, slot);
      setCoopMsg(`Live co-op active (Slot P${slot + 1}, seed ${matchSeed})`);
    },
    onBinaryPacket: (bytes) => {
      if (!coopActive || coopHandle === 0n || bytes.byteLength > 128) return;
      new Uint8Array(ex.memory.buffer, pktInPtr, bytes.byteLength).set(bytes);
      const nowMs = Math.floor(performance.now()) >>> 0;
      const res = ex.pora_web_coop_recv(coopHandle, pktInPtr, bytes.byteLength, nowMs, pktReplyPtr, 96) >>> 0;
      const replyLen = res >>> 8;
      if (replyLen > 0) {
        sendWasmPacket(pktReplyPtr, replyLen);
      }
    },
    onError: (msg) => {
      setCoopMsg(`Net: ${msg}`);
      if (elDot) elDot.className = "dot error";
    },
  });

  window.addEventListener("beforeunload", () => netClient.leaveRoom());

  document.getElementById("btn-create-room")?.addEventListener("click", () => {
    audio.unlock();
    setCoopMsg("Creating room...");
    netClient.createRoom(null, seed).catch((e) => setCoopMsg(String(e)));
  });

  document.getElementById("btn-join-room")?.addEventListener("click", () => {
    audio.unlock();
    const code = (elInputCode?.value || "").trim().toUpperCase();
    if (!code) {
      setCoopMsg("Enter a room code (XXXX-XXXX)");
      return;
    }
    setCoopMsg(`Joining ${code}...`);
    netClient.joinRoom(code, seed).catch((e) => setCoopMsg(String(e)));
  });

  document.getElementById("btn-copy-invite")?.addEventListener("click", () => {
    if (!netClient.roomCode) return;
    const u = new URL(window.location.href);
    u.searchParams.set("room", netClient.roomCode);
    const link = u.toString();
    if (navigator.clipboard?.writeText) {
      navigator.clipboard.writeText(link).then(() => setCoopMsg(`Invite copied: ?room=${netClient.roomCode}`)).catch(() => setCoopMsg(link));
    } else {
      setCoopMsg(link);
    }
  });

  document.getElementById("btn-leave-room")?.addEventListener("click", () => {
    netClient.leaveRoom();
    setCoopMsg("Returned to solo mode");
  });

  if (roomParam) {
    netClient.joinRoom(roomParam, seed).catch((e) => setCoopMsg(String(e)));
  }

  // Deterministic scripted input generator (shares exact Pure-Blood `pora_net.coop_script_analog` with Native `pora play`!)
  const getScriptedInput = (slot, tick) => {
    if (typeof ex.pora_web_coop_script_input === "function") {
      ex.pora_web_coop_script_input(coopScriptId, slot >>> 0, tick >>> 0, scriptInPtr, 3);
      const v = new Float32Array(ex.memory.buffer, scriptInPtr, 3);
      return { mx: v[0], mz: v[1], buttons: Math.round(v[2]) };
    }
    if (coopScriptId === 2) {
      const a = tick * 0.06 + (slot === 0 ? 0 : Math.PI);
      return { mx: Math.cos(a), mz: Math.sin(a), buttons: 1 };
    }
    if (slot === 0) {
      const a = tick * 0.08;
      const dash = (tick % 40) === 10 ? 4 : 0;
      return { mx: Math.cos(a), mz: Math.sin(a), buttons: 1 | dash };
    }
    const a = tick * 0.11 + 1.2;
    const dash = (tick % 55) === 20 ? 4 : 0;
    return { mx: -Math.sin(a), mz: Math.cos(a), buttons: 1 | dash };
  };

  const getCoopSnapshot = () => {
    if (!coopActive || coopHandle === 0n) {
      return { active: false, netState };
    }
    const imp = netState?.impairment || {};
    const transId = netClient.activeTransport;
    ex.pora_web_coop_metrics(
      coopHandle,
      -1.0,
      -1.0,
      -1.0,
      netState?.peers || 1,
      transId,
      mPtr,
      16
    );
    ex.pora_web_coop_checksum(coopHandle, 1, csPtr, 4);
    const m = new Float32Array(ex.memory.buffer, mPtr, 16);
    const c = new Uint32Array(ex.memory.buffer, csPtr, 4);
    return {
      active: true,
      matchRunning: coopMatchRunning,
      roomCode: netClient.roomCode,
      slot: netClient.slot,
      peers: netState?.peers || 1,
      transport: transId,
      transportName: netClient.transportName(),
      dcOpen: netClient.dcOpen,
      localTick: Math.round(m[0]),
      tick: c[0],
      confirmedTick: Math.round(m[1]),
      rollbacks: Math.round(m[2]),
      maxRollbackDepth: Math.round(m[3]),
      rttMs: Number(m[4].toFixed(1)),
      jitterMs: Number(m[5].toFixed(1)),
      lossPct: Number(m[6].toFixed(1)),
      smoothOffsetM: Number(m[7].toFixed(3)),
      clockRateScale: Number(m[8].toFixed(4)),
      score: Math.round(m[9]),
      kills: Math.round(m[10]),
      p0Hp: Math.round(m[11]),
      p1Hp: Math.round(m[12]),
      verifiedAudits: Math.round(m[13]),
      desyncCount: c[3],
      checksumTick: c[0],
      checksumLo: c[1],
      checksumHi: c[2],
      checksum: formatHex64(c[1], c[2]),
      checksumHex: formatHex64(c[1], c[2]),
      packetsSent: netClient.packetsSent,
      packetsReceived: netClient.packetsReceived,
      txPackets: netClient.packetsSent,
      rxPackets: netClient.packetsReceived,
      disconnectCount: netClient.disconnectCount,
      impairment: imp,
      coopScript: resolvedCoopScriptName,
      v4Pipeline: backend.isV4,
      v5Pipeline: Boolean(backend.isV5),
      v6Pipeline: Boolean(backend.isV6),
      v8Pipeline: Boolean(backend.isV8),
      hasNaniteVisbuf: Boolean(backend.hasNaniteVisbuf),
      hasNbSvt: Boolean(backend.hasNbSvt),
      hasTsrMotion: Boolean(backend.hasTsrMotion),
      naniteClusterCount: meshPool.naniteClusterCount || 0,
      nbSvtVramKb: backend.nbSvtVramKb || 0,
      hasGpuSkinning: Boolean(backend.hasGpuSkinning),
      hasRtSdfPass: Boolean(backend.hasRtSdfPass),
      rtMode: backend.rtMode || 0,
      meshPoolMeshes: meshPool.meshCount,
      instanceCount: lastCoopInstanceCount,
    };
  };

  let lastCoopInstanceCount = 0;
  const renderCoopNow = (useConfirmed = false) => {
    if (!coopActive || coopHandle === 0n) return;
    ensureSize();
    ex.pora_web_coop_extract_frame(coopHandle, curW, curH, packedDiagMode(), useConfirmed ? 1 : 0);
    syncDynamicMeshes(coopHandle, true);
    ex.pora_web_coop_copy_uniforms(coopHandle, uPtr, UNIFORM_FLOATS);
    const copiedInst = ex.pora_web_coop_copy_instances(coopHandle, iPtr, MAX_INSTANCES * 16) >>> 0;
    lastCoopInstanceCount = copiedInst;
    const copiedLights = ex.pora_web_coop_copy_lights(coopHandle, lPtr, MAX_LIGHTS * 8) >>> 0;
    const copiedEmitters = typeof ex.pora_web_coop_copy_particle_emitters === "function"
      ? (ex.pora_web_coop_copy_particle_emitters(coopHandle, emPtr, MAX_PARTICLE_EMITTERS * 8) >>> 0)
      : 0;
    const copiedBones = typeof ex.pora_web_coop_copy_bone_palettes === "function"
      ? (ex.pora_web_coop_copy_bone_palettes(coopHandle, bonePtr, MAX_SKIN_BONES * 12) >>> 0)
      : (typeof ex.pora_web_copy_bone_palettes === "function"
        ? (ex.pora_web_copy_bone_palettes(game, bonePtr, MAX_SKIN_BONES * 12) >>> 0)
        : 0);
    const copiedSdfs = typeof ex.pora_web_coop_copy_sdf_occluders === "function"
      ? (ex.pora_web_coop_copy_sdf_occluders(coopHandle, sdfPtr, MAX_SDF_OCCLUDERS * 8) >>> 0)
      : 0;
    renderCopiedBuffers(copiedInst, copiedLights, copiedEmitters, copiedBones, copiedSdfs);
  };

  const updateCoopHud = () => {
    const snap = getCoopSnapshot();
    if (!snap.active) return snap;
    const setText = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    setText("h-score", String(snap.score));
    setText("h-kills", String(snap.kills));
    setText("h-enemies", "16");
    setText("h-lights", String(Math.round(new Float32Array(ex.memory.buffer, mPtr, 16)[15])));
    setText("h-hp", String(snap.slot === 0 ? snap.p0Hp : snap.p1Hp));
    setText("m-transport", `${snap.peers}/2 · ${snap.transportName}`);
    setText("m-rtt", `${snap.rttMs.toFixed(0)} ms / ${snap.jitterMs.toFixed(0)} ms`);
    setText("m-rollbacks", `${snap.rollbacks} · ${snap.lossPct.toFixed(1)}%`);
    setText("m-tick", `${snap.localTick} (${snap.confirmedTick})`);
    setText("m-smooth", `${snap.smoothOffsetM.toFixed(2)}m · ${snap.clockRateScale.toFixed(3)}x`);
    setText("m-checksum", snap.checksumHex);
    if (elDot) {
      elDot.className = `dot ${snap.desyncCount > 0 ? "error" : snap.peers >= 2 ? "synced" : "syncing"}`;
    }
    if (elStatus) {
      elStatus.textContent = snap.desyncCount > 0
        ? `DESYNC (${snap.desyncCount})`
        : `P${snap.slot + 1} · ZERO-DESYNC`;
    }
    syncArpgHud(0);
    return snap;
  };

  // Expose deterministic test/inspection bridges for Playwright verification
  window.__PORA_ARPG = {
    getHud: () => syncArpgHud(0),
    sendCommand: (op, arg) => queueRpgCmd(op, arg),
    setDrawerOpen: (v) => setDrawerOpen(v),
    setLocation: (id) => setBiome(id),
    setWeapon: (wk) => setWeapon(wk),
  };
  window.__PORA_COOP = {
    getSnapshot: () => getCoopSnapshot(),
    getNetState: () => netState,
    setHudVisible: (v) => setOverlayVisible(Boolean(v)),
    startScriptedRun: (targetTicks) => {
      coopScriptMode = true;
      coopTargetTicks = targetTicks | 0;
      coopRenderConfirmed = false;
    },
    renderConfirmedFrame: async () => {
      coopRenderConfirmed = true;
      updateCoopHud();
      backend.resetHistory?.(0);
      renderCoopNow(true);
      await device.queue.onSubmittedWorkDone();
      return getCoopSnapshot();
    },
    sendTailPacket: () => {
      if (!coopActive || coopHandle === 0n) return;
      const n = ex.pora_web_coop_pack_latest(coopHandle, pktOutPtr, 96) >>> 0;
      sendWasmPacket(pktOutPtr, n);
    },
    leave: () => netClient.leaveRoom(),
  };

  // ===========================================================================
  // Main 60 Hz Fixed-Timestep Co-Op / Solo Render Loop
  // ===========================================================================
  let lastT = performance.now(), fpsFrames = 0, fpsLast = lastT;

  let coopTailRetryTick = 0;
  const stepCoopTick = () => {
    if (!coopActive || !coopMatchRunning || coopHandle === 0n) return;

    const snap = getCoopSnapshot();
    const reachedTarget = coopTargetTicks > 0 && snap.localTick >= coopTargetTicks;
    if (reachedTarget) {
      // Keep retransmitting redundant tail / recovery bundle (~20 Hz) until confirmed_tick reaches target,
      // then send a short 3-packet ACK + final checksum audit burst so remote peers converge cleanly under 15% loss!
      if (snap.confirmedTick < coopTargetTicks) {
        coopTailRetryTick++;
        if (coopTailRetryTick === 1 || (coopTailRetryTick % 3) === 0) {
          const n = ex.pora_web_coop_pack_latest(coopHandle, pktOutPtr, 96) >>> 0;
          sendWasmPacket(pktOutPtr, n);
        }
      } else if (coopFinalAckBursts < 3) {
        coopTailRetryTick++;
        if (coopFinalAckBursts === 0 || (coopTailRetryTick % 3) === 0) {
          const n = ex.pora_web_coop_pack_latest(coopHandle, pktOutPtr, 96) >>> 0;
          sendWasmPacket(pktOutPtr, n);
          const an = ex.pora_web_coop_make_audit(coopHandle, pktOutPtr, 96) >>> 0;
          sendWasmPacket(pktOutPtr, an);
          coopFinalAckBursts++;
        }
      }
      return;
    }

    // Respect GGPO 48-tick prediction cap: if stalled by extreme blackout, resend recovery packet
    if (ex.pora_web_coop_can_predict(coopHandle) === 0) {
      const n = ex.pora_web_coop_pack_latest(coopHandle, pktOutPtr, 96) >>> 0;
      sendWasmPacket(pktOutPtr, n);
      return;
    }

    let mx = 0, mz = 0, buttons = 1;
    if (coopScriptMode) {
      const sc = getScriptedInput(netClient.slot, snap.localTick);
      mx = sc.mx; mz = sc.mz; buttons = sc.buttons;
    } else {
      mx = (keys.has("KeyD") || keys.has("ArrowRight") ? 1 : 0) - (keys.has("KeyA") || keys.has("ArrowLeft") ? 1 : 0);
      mz = (keys.has("KeyS") || keys.has("ArrowDown") ? 1 : 0) - (keys.has("KeyW") || keys.has("ArrowUp") ? 1 : 0);
      const dash = keys.has("Space") ? 4 : 0;
      const fire = keys.has("KeyF") ? 1 : 0;
      buttons = dash | fire;
    }

    let pktLen = ex.pora_web_coop_step(coopHandle, mx, mz, buttons, pktOutPtr, 96) >>> 0;
    sendWasmPacket(pktOutPtr, pktLen);
    if (arpgHandle !== 0n && !coopScriptMode) {
      const nextCmd = pendingRpgCmds.length > 0 ? pendingRpgCmds.shift() : { op: 0, arg: 0 };
      ex.pora_web_arpg_step(arpgHandle, mx, mz, collectArpgButtons(), nextCmd.op, nextCmd.arg, netClient.slot & 3, mouseState.aimYaw, mouseState.aimDist, 1, packedDiagMode());
    }

    const nEv = ex.pora_web_coop_copy_audio_events(coopHandle, aPtr, 64 * 4) >>> 0;
    if (nEv > 0) {
      audio.dispatchEvents(new Float32Array(ex.memory.buffer, aPtr, nEv * 4), nEv);
    }

    // Periodic checksum audit every 30 confirmed ticks
    const post = getCoopSnapshot();
    if (post.confirmedTick >= coopLastAuditTick + 30) {
      coopLastAuditTick = post.confirmedTick;
      const an = ex.pora_web_coop_make_audit(coopHandle, pktOutPtr, 96) >>> 0;
      sendWasmPacket(pktOutPtr, an);
    }
  };

  const frame = (now) => {
    ensureSize();
    const dt = Math.min(0.05, Math.max(0.001, (now - lastT) / 1000));
    lastT = now;

    if (coopActive && coopHandle !== 0n) {
      // Smooth clock-dilation pacing from WASM AdaptiveJitterPacer ([0.98, 1.02])
      ex.pora_web_coop_metrics(coopHandle, -1.0, -1.0, -1.0, netState?.peers || 1, netClient.activeTransport, mPtr, 16);
      const pace = new Float32Array(ex.memory.buffer, mPtr, 16)[8] || 1.0;
      coopAccum += dt * pace;
      let substeps = 0;
      while (coopAccum >= FIXED_DT && substeps < 3) {
        stepCoopTick();
        coopAccum -= FIXED_DT;
        substeps++;
      }

      // Periodic clock-sync ping every 250ms (stop spamming pings once confirmed parity snapshot is frozen)
      if (!coopRenderConfirmed && now - coopLastPingMs >= 250) {
        coopLastPingMs = now;
        const pn = ex.pora_web_coop_make_ping(coopHandle, Math.floor(now) >>> 0, pktOutPtr, 96) >>> 0;
        sendWasmPacket(pktOutPtr, pn);
      }

      if (!coopRenderConfirmed) {
        renderCoopNow(false);
      }

      fpsFrames++;
      if (now - fpsLast >= 200) {
        const elFps = document.getElementById("h-fps");
        if (elFps) elFps.textContent = String(Math.round((fpsFrames * 1000) / (now - fpsLast)));
        updateCoopHud();
        fpsFrames = 0;
        fpsLast = now;
      }
    } else {
      const mx = (keys.has("KeyD") || keys.has("ArrowRight") ? 1 : 0) - (keys.has("KeyA") || keys.has("ArrowLeft") ? 1 : 0);
      const mz = (keys.has("KeyS") || keys.has("ArrowDown") ? 1 : 0) - (keys.has("KeyW") || keys.has("ArrowUp") ? 1 : 0);
      const dash = keys.has("Space") ? 1 : 0;
      if (arpgHandle !== 0n) {
        const nextCmd = pendingRpgCmds.length > 0 ? pendingRpgCmds.shift() : { op: 0, arg: 0 };
        const arpgBtns = collectArpgButtons();
        ex.pora_web_arpg_step(arpgHandle, mx, mz, arpgBtns, nextCmd.op, nextCmd.arg, 0, mouseState.aimYaw, mouseState.aimDist, 1, packedDiagMode());
      }

      ex.pora_web_step(game, dt, mx, mz, dash, curW, curH, packedDiagMode());
      if (typeof ex.pora_web_copy_audio_events === "function") {
        const nEv = ex.pora_web_copy_audio_events(game, aPtr, 64 * 4) >>> 0;
        if (nEv > 0) {
          audio.dispatchEvents(new Float32Array(ex.memory.buffer, aPtr, nEv * 4), nEv);
        }
      }
      const { sView } = renderSoloState();

      fpsFrames++;
      if (now - fpsLast >= 250) {
        const setText = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
        const fpsVal = Math.round((fpsFrames * 1000) / (now - fpsLast));
        setText("h-fps", String(fpsVal));
        setText("h-score", String(sView[0]));
        setText("h-kills", String(sView[1]));
        setText("h-wave", String(sView[3]));
        setText("h-enemies", String(sView[4]));
        setText("h-lights", String(sView[6]));
        setText("h-hp", String(sView[7]));
        syncArpgHud(fpsVal > 0 ? (1000 / fpsVal) : 0);
        fpsFrames = 0;
        fpsLast = now;
      }
    }

    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

boot().catch((e) => {
  window.__PORA_CAPTURE_ERROR = String(e);
  showError(String(e));
});
