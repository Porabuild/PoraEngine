// Pora Engine — Browser WebGPU v8 + Blood WASM32 + Nanite SW/HW VisBuffer + 8:1 NB-SVT + TSR + Co-Op Host
// Aligned to `docs/WAVE8_ABI_CONTRACT.md` (400B FrameUniforms, 1024 MegaLights, DiagnosticMode 0..13,
// unified GpuMeshPool 32B VertexGpu + Nanite Cluster DAG + 8:1 NB-SVT + Core WebGPU <=8 storage bufs/stage).

import {
  PoraNetClient,
  TRANSPORT_WEBRTC,
  TRANSPORT_WS_RELAY,
} from "./net_client.js";

const MAX_MESH_ASSETS = 64;
const W10_PCG_GRID_DIM = 24;
const W10_PCG_MAX_INSTANCES = W10_PCG_GRID_DIM * W10_PCG_GRID_DIM; // 576 fixed slots
const MAX_INSTANCES = 4096 + W10_PCG_MAX_INSTANCES;
const MAX_LIGHTS = 1024;
const UNIFORM_FLOATS = 100;
const UNIFORM_BYTES = 400;
const FIXED_DT = 1.0 / 60.0;
// PoE2-style ~55° top-down isometric camera constants (mirrored from packages/pora_rhi/rhi.blood)
const W10_CAM_OFFSET_Y = 16.8;
const W10_CAM_OFFSET_Z = 11.8;
const W10_CAM_TARGET_Y = 0.85;
const W10_CAM_FOV_RAD = 0.60;
const W10_VSM_ORTHO_HALF = 20.0;
const RPG_CMD_REROLL_SEED = 8;
const W10_BIOME_NAMES = ["ashen_highlands", "sunken_mire", "obsidian_catacombs"];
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
const PORA_FLAG_GPU_PCG = 131072;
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
const W9_MESH_CAPE_ID = 5;
const W9_MESH_GRASS_ID = 20;
const W9_CAPE_VERTS = 96;
const W9_FOLIAGE_VERTS = 448;
const W9_DYNAMIC_TOTAL_VERTS = W9_CAPE_VERTS + W9_FOLIAGE_VERTS;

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
  "hud-top-left", "party-frames", "hud-top-right", "boss-hp-bar", "minimap-wrap", "engine-lab-panel",
  "arpg-bottom-bar", "arpg-drawer", "arpg-tooltip", "hud", "diag", "scene-controls",
  "weapon-toggle", "telemetry-strip", "controls", "coop-panel",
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
  // LMB: Blazing Greatsword Slash
  { key: "LMB", slot: 0, btn: 1, name: "Strike", mana: 0, cdMax: 0.45, icon: '<path d="M5 24 C10 10 22 4 29 5 C22 10 15 16 11 26 Z" fill="#f97316" opacity="0.65"/><path d="M25.5 5.5 L12.5 18.5 L10 16 L8.5 17.5 L11.5 20.5 L6.5 25.5 L8 27 L13 22 L16 25 L17.5 23.5 L15 21 L28 8 Z" fill="#fde68a" stroke="#451a03" stroke-width="0.9"/><path d="M13 18 L24 7" stroke="#fff7ed" stroke-width="1.2" opacity="0.9"/>' },
  // RMB: Heavy Cleave
  { key: "RMB", slot: 1, btn: 2, name: "Heavy", mana: 14, cdMax: 1.4, icon: '<path d="M4 21 C8 9 20 3 28 7 C20 11 13 17 11 26 Z" fill="#ef4444" opacity="0.72"/><path d="M6 25 C12 16 21 12 28 14 C21 18 16 22 14 28 Z" fill="#f59e0b" opacity="0.88"/><path d="M18 4 L22 12 L29 14 L22 18 L19 26 L14 19 L6 20 L13 14 Z" fill="#fff1cf" stroke="#7c2d12" stroke-width="0.9"/>' },
  // 1/Q: Shadow Dash
  { key: "1/Q", slot: 2, btn: 4, name: "Dash", mana: 12, cdMax: 3.0, icon: '<path d="M3 22 L15 14 M5 16 L18 9 M8 27 L21 19" stroke="#818cf8" stroke-width="1.8" stroke-linecap="round" opacity="0.78"/><path d="M19 6 C23 6 25 9 23 12 L28 14 L20 20 L18 27 L14 20 L10 21 L16 14 L14 10 Z" fill="#e0e7ff" stroke="#1e1b4b" stroke-width="0.9"/><circle cx="20.5" cy="10" r="1.4" fill="#38bdf8"/>' },
  // 2/W: Frost Nova
  { key: "2/W", slot: 3, btn: 8, name: "Frost", mana: 22, cdMax: 5.0, icon: '<circle cx="16" cy="16" r="10.5" fill="none" stroke="#38bdf8" stroke-width="1.2" opacity="0.6"/><polygon points="16,2 18.2,11.8 27.8,6.2 20.5,14.2 30,16 20.5,17.8 27.8,25.8 18.2,20.2 16,30 13.8,20.2 4.2,25.8 11.5,17.8 2,16 11.5,14.2 4.2,6.2 13.8,11.8" fill="#bae6fd" stroke="#0c4a6e" stroke-width="0.8"/><circle cx="16" cy="16" r="3.4" fill="#f0f9ff" stroke="#0284c7" stroke-width="0.9"/>' },
  // 3/E: Meteor Call
  { key: "3/E", slot: 4, btn: 16, name: "Meteor", mana: 30, cdMax: 7.0, icon: '<path d="M27 3 C23 9 21 12 18 14 L25 9 C22 14 19 18 16 21 L29 12 C24 19 20 25 14 27 C7 29 3 24 5 18 C7 11 16 7 27 3 Z" fill="#f97316"/><path d="M12.5 14.5 C16.5 14.5 19 17.5 18.5 21.5 C18 24.8 14.8 26.8 11.5 26 C8.2 25.2 6.8 22 7.8 18.8 C8.5 16.2 10.2 14.5 12.5 14.5 Z" fill="#fef08a" stroke="#9a3412" stroke-width="1"/><path d="M9.5 19.5 L12.5 17.5 L14.5 20.5 L11.5 23 Z" fill="#7c2d12" opacity="0.55"/>' },
  // 4/R: Warcry Aegis
  { key: "4/R", slot: 5, btn: 32, name: "Aegis", mana: 20, cdMax: 9.0, icon: '<path d="M16 3 L26 7 V15 C26 21.5 21.5 26.5 16 29 C10.5 26.5 6 21.5 6 15 V7 Z" fill="#1e293b" stroke="#f2d28b" stroke-width="1.6"/><path d="M16 6.2 L23 9.2 V15 C23 19.8 19.8 23.6 16 25.6 C12.2 23.6 9 19.8 9 15 V9.2 Z" fill="#0ea5e9" opacity="0.48"/><path d="M16 8 L17.8 13.8 L23 16 L17.8 18.2 L16 24 L14.2 18.2 L9 16 L14.2 13.8 Z" fill="#fef3c7" stroke="#0c4a6e" stroke-width="0.6"/><path d="M2.5 12 C4.5 8 7.5 5 11 4 M29.5 12 C27.5 8 24.5 5 21 4" stroke="#7dd3fc" stroke-width="1.2" stroke-linecap="round" fill="none" opacity="0.8"/>' },
];
const ARPG_WEAPON_ICONS = [
  '<path d="M5 24 C10 10 22 4 29 5 C22 10 15 16 11 26 Z" fill="#f97316" opacity="0.65"/><path d="M25.5 5.5 L12.5 18.5 L10 16 L8.5 17.5 L11.5 20.5 L6.5 25.5 L8 27 L13 22 L16 25 L17.5 23.5 L15 21 L28 8 Z" fill="#fde68a" stroke="#451a03" stroke-width="0.9"/><path d="M13 18 L24 7" stroke="#fff7ed" stroke-width="1.2" opacity="0.9"/>',
  '<path d="M7 5 L18 16 L15 19 L4 8 Z M25 5 L14 16 L17 19 L28 8 Z" fill="#cbd5e1" stroke="#0f172a" stroke-width="0.9"/><path d="M17 18 L24 25 M15 18 L8 25" stroke="#c39146" stroke-width="2.2" stroke-linecap="round"/>',
  '<path d="M16 3 L20.5 10 L16 17 L11.5 10 Z" fill="#38bdf8" stroke="#e0f2fe" stroke-width="1"/><path d="M16 17 V29" stroke="#d4a75c" stroke-width="2.4" stroke-linecap="round"/><circle cx="16" cy="10" r="2.2" fill="#f0f9ff"/>',
  '<path d="M6 7 H26 V16 H6 Z" fill="#94a3b8" stroke="#f2d28b" stroke-width="1.2"/><path d="M16 16 V29" stroke="#8b6a3b" stroke-width="3" stroke-linecap="round"/><path d="M9 11.5 H23" stroke="#f97316" stroke-width="1.6" stroke-linecap="round"/>',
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
// Direct-Drive `.ppak` + Pure-JS LZ4 + 64-Bit FNV-1a Asset Streaming (1:1 `pora_io`)
// =============================================================================
const PPAK_MAGIC = 0x4B415050;
const PPAK_VERSION = 1;
const PPAK_PAGE_SIZE = 4096;
const PPAK_HEADER_BYTES = 64;
const PPAK_ENTRY_BYTES = 64;
const PPAK_MAX_DIR_SLOTS = 65536;
const PPAK_CODEC_RAW = 0;
const PPAK_CODEC_LZ4 = 1;
const PPAK_ENTRY_FLAG_OCCUPIED = 1;
const FNV1A_OFFSET_BASIS = 0xCBF29CE484222325n;
const FNV1A_PRIME = 0x00000100000001B3n;
const FNV1A_BYTES_BIGINT = Array.from({ length: 256 }, (_, i) => BigInt(i));
const PPAK_UTF8_ENC = new TextEncoder();

function fnv1aBytes(bytes, start = 0, end = bytes.length) {
  let h = FNV1A_OFFSET_BASIS;
  for (let i = start; i < end; i++) {
    h = BigInt.asUintN(64, (h ^ FNV1A_BYTES_BIGINT[bytes[i]]) * FNV1A_PRIME);
  }
  return h;
}

function assetIdFromName(name) {
  const h = fnv1aBytes(PPAK_UTF8_ENC.encode(name));
  return h === 0n ? 1n : h;
}

function readU64Le(view, off) {
  return view.getBigUint64(off, true);
}

function parsePpakArchive(arrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);
  if (bytes.byteLength < PPAK_HEADER_BYTES) throw new Error("PPAK truncated header");
  const view = new DataView(arrayBuffer, 0, arrayBuffer.byteLength);

  const magic = view.getUint32(0, true);
  if (magic !== PPAK_MAGIC) throw new Error(`PPAK bad magic: 0x${magic.toString(16)}`);
  const version = view.getUint32(4, true);
  if (version !== PPAK_VERSION) throw new Error(`PPAK unsupported version: ${version}`);
  const pageSize = view.getUint32(8, true);
  if (pageSize !== PPAK_PAGE_SIZE) throw new Error(`PPAK bad page size: ${pageSize}`);

  const entryCount = view.getUint32(12, true);
  const dirOffset = readU64Le(view, 16);
  const dataOffset = readU64Le(view, 24);
  const tocFnv64 = readU64Le(view, 32);
  const dirSlots = view.getUint32(40, true);
  const flags = view.getUint32(44, true);
  const totalBytes = readU64Le(view, 48);
  const headerFnv64 = readU64Le(view, 56);

  if (fnv1aBytes(bytes, 0, 56) !== headerFnv64) {
    throw new Error("PPAK header checksum mismatch");
  }
  if (dirSlots === 0 || dirSlots > PPAK_MAX_DIR_SLOTS || (dirSlots & (dirSlots - 1)) !== 0) {
    throw new Error(`PPAK invalid dir_slots: ${dirSlots}`);
  }
  if (entryCount > dirSlots) throw new Error("PPAK entry_count exceeds dir_slots");

  const dirBytes = BigInt(dirSlots) * BigInt(PPAK_ENTRY_BYTES);
  const pageBig = BigInt(PPAK_PAGE_SIZE);
  if (dirOffset < BigInt(PPAK_HEADER_BYTES) || (dirOffset & 63n) !== 0n) {
    throw new Error("PPAK dir_offset out of bounds");
  }
  if (totalBytes < pageBig || (totalBytes & (pageBig - 1n)) !== 0n) {
    throw new Error("PPAK total_bytes invalid alignment");
  }
  if (dirOffset > totalBytes || dirBytes > totalBytes - dirOffset) {
    throw new Error("PPAK directory out of bounds");
  }
  if (dataOffset < dirOffset + dirBytes || dataOffset > totalBytes || (dataOffset & (pageBig - 1n)) !== 0n) {
    throw new Error("PPAK data_offset out of bounds");
  }
  if (BigInt(bytes.byteLength) < totalBytes) {
    throw new Error(`PPAK truncated archive: got ${bytes.byteLength}, expected ${totalBytes}`);
  }

  const dirStart = Number(dirOffset);
  const dirEnd = Number(dirOffset + dirBytes);
  if (fnv1aBytes(bytes, dirStart, dirEnd) !== tocFnv64) {
    throw new Error("PPAK directory checksum mismatch");
  }

  return {
    bytes,
    view,
    header: {
      magic,
      version,
      pageSize,
      entryCount,
      dirOffset: dirStart,
      dataOffset: Number(dataOffset),
      tocFnv64,
      dirSlots,
      flags,
      totalBytes: Number(totalBytes),
      headerFnv64,
    },
  };
}

function lz4Decompress(src, expectedLen) {
  if (expectedLen === 0) {
    if (src.length === 0) return new Uint8Array(0);
    throw new Error("LZ4 length mismatch for empty output");
  }
  if (src.length === 0) throw new Error("LZ4 corrupt empty stream");

  const dst = new Uint8Array(expectedLen);
  let ip = 0;
  let op = 0;
  const srcLen = src.length;

  while (ip < srcLen) {
    const token = src[ip++];

    let litLen = token >>> 4;
    if (litLen === 15) {
      while (true) {
        if (ip >= srcLen) throw new Error("LZ4 corrupt literal length");
        const ext = src[ip++];
        if (ext > expectedLen || litLen > expectedLen - ext) {
          throw new Error("LZ4 literal length overflow");
        }
        litLen += ext;
        if (ext < 255) break;
      }
    }

    if (litLen > srcLen - ip) throw new Error("LZ4 truncated literal run");
    if (litLen > expectedLen - op) throw new Error("LZ4 literal output overflow");
    dst.set(src.subarray(ip, ip + litLen), op);
    ip += litLen;
    op += litLen;

    if (ip === srcLen) break;

    if (srcLen - ip < 2) throw new Error("LZ4 truncated match offset");
    const offset = src[ip] | (src[ip + 1] << 8);
    ip += 2;
    if (offset === 0 || offset > op) throw new Error(`LZ4 match offset out of range: ${offset}`);

    let matchLen = (token & 0x0F) + 4;
    if ((token & 0x0F) === 15) {
      while (true) {
        if (ip >= srcLen) throw new Error("LZ4 corrupt match length");
        const ext = src[ip++];
        if (ext > expectedLen || matchLen > expectedLen - ext) {
          throw new Error("LZ4 match length overflow");
        }
        matchLen += ext;
        if (ext < 255) break;
      }
    }

    if (matchLen > expectedLen - op) throw new Error("LZ4 match output overflow");
    const matchSrc = op - offset;
    for (let k = 0; k < matchLen; k++) {
      dst[op + k] = dst[matchSrc + k];
    }
    op += matchLen;
  }

  if (op !== expectedLen) {
    throw new Error(`LZ4 length mismatch: decoded ${op}, expected ${expectedLen}`);
  }
  return dst;
}

function readPpakEntry(archive, name) {
  const { bytes, view, header } = archive;
  const assetId = assetIdFromName(name);
  const mask = BigInt(header.dirSlots - 1);
  const start = assetId & mask;

  let entry = null;
  for (let probe = 0; probe < header.dirSlots; probe++) {
    const idx = Number((start + BigInt(probe)) & mask);
    const off = header.dirOffset + idx * PPAK_ENTRY_BYTES;
    const assetHash = readU64Le(view, off);
    const flags = view.getUint16(off + 26, true);
    if (assetHash === 0n && (flags & PPAK_ENTRY_FLAG_OCCUPIED) === 0) {
      break;
    }
    if (assetHash === assetId && (flags & PPAK_ENTRY_FLAG_OCCUPIED) !== 0) {
      const alignedOffset = Number(readU64Le(view, off + 8));
      const storedBytes = view.getUint32(off + 16, true);
      const rawBytes = view.getUint32(off + 20, true);
      const codec = view.getUint16(off + 24, true);
      const alignedDiskBytes = view.getUint32(off + 28, true);
      const payloadFnv64 = readU64Le(view, off + 32);
      const storedFnv64 = readU64Le(view, off + 40);

      if (codec !== PPAK_CODEC_RAW && codec !== PPAK_CODEC_LZ4) {
        throw new Error(`PPAK unsupported codec ${codec} for "${name}"`);
      }
      if ((alignedOffset & (PPAK_PAGE_SIZE - 1)) !== 0 || alignedOffset < header.dataOffset || alignedOffset > header.totalBytes) {
        throw new Error(`PPAK invalid offset for "${name}"`);
      }
      if (storedBytes > header.totalBytes - alignedOffset) {
        throw new Error(`PPAK stored bytes out of bounds for "${name}"`);
      }
      if (alignedDiskBytes < storedBytes || (alignedDiskBytes & (PPAK_PAGE_SIZE - 1)) !== 0 || alignedDiskBytes > header.totalBytes - alignedOffset) {
        throw new Error(`PPAK aligned_disk_bytes invalid for "${name}"`);
      }
      if (codec === PPAK_CODEC_RAW && storedBytes !== rawBytes) {
        throw new Error(`PPAK raw entry size mismatch for "${name}"`);
      }
      entry = { alignedOffset, storedBytes, rawBytes, codec, payloadFnv64, storedFnv64 };
      break;
    }
  }
  if (!entry) throw new Error(`PPAK asset not found: "${name}"`);

  const stored = bytes.subarray(entry.alignedOffset, entry.alignedOffset + entry.storedBytes);
  if (fnv1aBytes(stored) !== entry.storedFnv64) {
    throw new Error(`PPAK stored checksum mismatch for "${name}"`);
  }
  const raw = entry.codec === PPAK_CODEC_RAW
    ? stored.slice()
    : lz4Decompress(stored, entry.rawBytes);
  if (fnv1aBytes(raw) !== entry.payloadFnv64) {
    throw new Error(`PPAK payload checksum mismatch for "${name}"`);
  }
  return raw;
}

// =============================================================================
// Direct-Drive Wave 9 GpuMeshPool + Nanite DAG + 8:1 NB-SVT Upload from `.ppak`
// =============================================================================
function uploadPpakAssets(device, ppakBuf) {
  const archive = parsePpakArchive(ppakBuf);

  const meshHdrBytes = readPpakEntry(archive, "w9_mesh_header");
  if (meshHdrBytes.byteLength !== 24) {
    throw new Error(`Expected w9_mesh_header = 24 B, got ${meshHdrBytes.byteLength} B`);
  }
  const cnts = new Uint32Array(meshHdrBytes.buffer, 0, 6);
  const nVerts = cnts[0];
  const nIdxs = cnts[1];
  const nClusters = cnts[2];
  const rawMeshes = cnts[3];
  const nMeshes = Math.min(rawMeshes, MAX_MESH_ASSETS);
  const nNaniteClusters = cnts[4];
  const nNaniteTris = cnts[5];

  const vertsBytes = readPpakEntry(archive, "w9_vertices");
  const idxsBytes = readPpakEntry(archive, "w9_indices");
  const descsBytes = readPpakEntry(archive, "w9_descriptors");
  const clustersBytes = readPpakEntry(archive, "w9_clusters");
  const skinWeightsBytes = readPpakEntry(archive, "w9_skin_weights");
  const naniteClustersBytes = readPpakEntry(archive, "w9_nanite_clusters");
  const naniteTrisBytes = readPpakEntry(archive, "w9_nanite_tris");

  if (vertsBytes.byteLength !== nVerts * 32) {
    throw new Error(`Expected w9_vertices = ${nVerts * 32} B, got ${vertsBytes.byteLength} B`);
  }
  if (idxsBytes.byteLength !== nIdxs * 4) {
    throw new Error(`Expected w9_indices = ${nIdxs * 4} B, got ${idxsBytes.byteLength} B`);
  }
  if (descsBytes.byteLength !== rawMeshes * 32) {
    throw new Error(`Expected w9_descriptors = ${rawMeshes * 32} B (MeshDescriptorGpu = 8 x u32), got ${descsBytes.byteLength} B`);
  }
  if (clustersBytes.byteLength !== nClusters * 64) {
    throw new Error(`Expected w9_clusters = ${nClusters * 64} B, got ${clustersBytes.byteLength} B`);
  }
  if (skinWeightsBytes.byteLength !== nVerts * 32) {
    throw new Error(`Expected w9_skin_weights = ${nVerts * 32} B, got ${skinWeightsBytes.byteLength} B`);
  }
  if (naniteClustersBytes.byteLength !== nNaniteClusters * 96) {
    throw new Error(`Expected w9_nanite_clusters = ${nNaniteClusters * 96} B, got ${naniteClustersBytes.byteLength} B`);
  }
  if (naniteTrisBytes.byteLength !== nNaniteTris * 4) {
    throw new Error(`Expected w9_nanite_tris = ${nNaniteTris * 4} B, got ${naniteTrisBytes.byteLength} B`);
  }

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

  const descsU32 = new Uint32Array(descsBytes.buffer, 0, nMeshes * 8);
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
  const capeVertOff = nMeshes > W9_MESH_CAPE_ID ? descsU32[W9_MESH_CAPE_ID * 8] : 0;
  const folVertOff = nMeshes > W9_MESH_GRASS_ID ? descsU32[W9_MESH_GRASS_ID * 8] : 0;

  const naniteClustersOrigU32 = new Uint32Array(naniteClustersBytes.slice().buffer);
  const naniteClustersU32 = new Uint32Array(naniteClustersBytes.slice().buffer);
  const naniteClustersF32 = new Float32Array(naniteClustersU32.buffer);
  const terrainReheightMeshes = [];
  for (const m of [0, 2]) {
    if (m >= nMeshes) continue;
    const r = ranges[m];
    const baseByteStart = r.firstVertex * 32;
    const baseByteLen = r.vertexCount * 32;
    let vMin = nVerts;
    let vMax = 0;
    const clEnd = Math.min(nNaniteClusters, r.naniteFirstCluster + r.naniteClusterCount);
    for (let ci = r.naniteFirstCluster; ci < clEnd; ci++) {
      const b = ci * 24;
      const fv = naniteClustersOrigU32[b + 16];
      const vc = (naniteClustersOrigU32[b + 18] >>> 8) & 0xFF;
      if (fv < vMin) vMin = fv;
      if (fv + vc > vMax) vMax = fv + vc;
    }
    if (vMax > nVerts) vMax = nVerts;
    const dagVerts = vMax > vMin ? (vMax - vMin) : 0;
    terrainReheightMeshes.push({
      meshId: m,
      naniteFirstCluster: r.naniteFirstCluster,
      naniteClusterCount: r.naniteClusterCount,
      base: {
        byteStart: baseByteStart,
        vertexCount: r.vertexCount,
        floats: new Float32Array(vertsBytes.slice(baseByteStart, baseByteStart + baseByteLen).buffer),
      },
      dag: dagVerts > 0 ? {
        firstVertex: vMin,
        byteStart: vMin * 32,
        vertexCount: dagVerts,
        floats: new Float32Array(vertsBytes.slice(vMin * 32, vMax * 32).buffer),
      } : null,
    });
  }

  const meshPool = {
    vBuf, idxBuf, meshDescBuf, clusterBuf, skinWeightBuf, skinWeightCount: nVerts,
    naniteClusterBuf, nanitePackedTriBuf,
    naniteClustersOrigU32,
    naniteClustersU32,
    naniteClustersF32,
    naniteClusterCount: nNaniteClusters,
    naniteTriCount: nNaniteTris,
    naniteClusterStride,
    capeVertOff,
    folVertOff,
    terrainReheightMeshes,
    ranges, meshCount: nMeshes, vertexCount: nVerts, indexCount: nIdxs, clusterCount: nClusters,
  };

  // Wave 9 16-Material 8:1 NB-SVT Atlas (1024x512 = 513 KiB, zero raw RGBA8!)
  const svtHdrBytes = readPpakEntry(archive, "w9_nb_svt_header");
  if (svtHdrBytes.byteLength !== 16) {
    throw new Error(`Expected w9_nb_svt_header = 16 B, got ${svtHdrBytes.byteLength} B`);
  }
  const svtHdr = new Uint32Array(svtHdrBytes.buffer, 0, 4);
  const atlasW = svtHdr[0];
  const atlasH = svtHdr[1];
  const nbBlocksW = svtHdr[2];
  const nbBlocksH = svtHdr[3];
  const tilePx = 128;
  const indW = Math.max(1, Math.floor(atlasW / tilePx));
  const indH = Math.max(1, Math.floor(atlasH / tilePx));
  const nbTotalBlocks = nbBlocksW * nbBlocksH;

  const nbBlocksBytes = readPpakEntry(archive, "w9_nb_svt_blocks");
  if (nbBlocksBytes.byteLength !== nbTotalBlocks * 16) {
    throw new Error(`Expected w9_nb_svt_blocks = ${nbTotalBlocks * 16} B, got ${nbBlocksBytes.byteLength} B`);
  }
  const nbWeightsBytes = readPpakEntry(archive, "w9_nb_svt_weights");
  if (nbWeightsBytes.byteLength !== 1040) {
    throw new Error(`Expected w9_nb_svt_weights = 1040 B, got ${nbWeightsBytes.byteLength} B`);
  }
  const wtData = new Uint32Array(nbWeightsBytes.buffer, 0, 260);
  const nbMatCount = wtData[258] || 16;

  const nbSvtBlocksBuf = device.createBuffer({
    size: Math.max(16, nbBlocksBytes.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(nbSvtBlocksBuf, 0, nbBlocksBytes);

  const nbSvtWeightsUboBuf = device.createBuffer({
    size: 1040,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(nbSvtWeightsUboBuf, 0, nbWeightsBytes);

  const nbSvtVramKb = Math.ceil((nbBlocksBytes.byteLength + 1024) / 1024);
  const svtAtlas = {
    atlasTex: null, indirTex: null, normalTex: null,
    atlasW, atlasH, tilePx, indW, indH,
    nbSvtBlocksBuf, nbSvtWeightsUboBuf, nbBlocksW, nbBlocksH, nbTotalBlocks, nbMatCount, nbSvtVramKb,
  };

  return { meshPool, svtAtlas };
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
    let hasPcgScatter = false;
    try {
      const probe = await fetch("/api/shaders");
      if (probe.ok) {
        const info = await probe.json();
        v4Ready = Boolean(info && info.v4Ready);
        hasParticlesShader = Boolean(info && info.hasParticles);
        hasRtSdfShader = Boolean(info && info.hasRtSdf);
        v8Ready = Boolean(info && info.v8Ready);
        hasPcgScatter = Boolean(info && info.hasPcgScatter);
      }
    } catch {}
    if (v4Ready) {
      const [
        megaWgsl, vsmWgsl, hizWgsl, arenaWgsl, giWgsl, postWgsl, particleWgsl, rtSdfWgsl,
        naniteCullWgsl, naniteRasterWgsl, naniteShadeWgsl, naniteTsrWgsl, pcgScatterWgsl,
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
        hasPcgScatter ? fetchTextIfOk("../out/shaders/pcg_scatter.slang.wgsl") : Promise.resolve(null),
      ]);
      if (megaWgsl && vsmWgsl && hizWgsl && arenaWgsl && giWgsl && postWgsl) {
        v4Shaders = {
          megaWgsl, vsmWgsl, hizWgsl, arenaWgsl, giWgsl, postWgsl, particleWgsl, rtSdfWgsl,
          naniteCullWgsl, naniteRasterWgsl, naniteShadeWgsl, naniteTsrWgsl, pcgScatterWgsl,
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
  const initialBiomeId = (biomeParam === "obsidian_catacombs" || biomeParam === "catacombs" || biomeParam === "dungeon" || biomeParam === "2")
    ? 2
    : (biomeParam === "sunken_mire" || biomeParam === "mire" || biomeParam === "obsidian_mire" || biomeParam === "sunken_crypt" || biomeParam === "sunken" || biomeParam === "crypt" || biomeParam === "1")
      ? 1
      : 0;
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

  const [wasmRes, ppakRes] = await Promise.all([
    fetch("./pora_web.wasm"),
    fetch("./wave9_assets.ppak"),
  ]);
  if (!wasmRes.ok) throw new Error(`Failed to fetch ./pora_web.wasm (HTTP ${wasmRes.status})`);
  if (!ppakRes.ok) throw new Error(`Failed to fetch ./wave9_assets.ppak (HTTP ${ppakRes.status})`);
  const [wasmBuf, ppakBuf] = await Promise.all([
    wasmRes.arrayBuffer(),
    ppakRes.arrayBuffer(),
  ]);
  const { instance } = await WebAssembly.instantiate(wasmBuf, {});
  const rawEx = instance.exports;
  if (typeof rawEx.__wasm_call_ctors === "function") rawEx.__wasm_call_ctors();
  const ex = {
    ...rawEx,
    pora_web_copy_uniforms: rawEx.pora_web_copy_uniforms || ((h, p, n) => rawEx.pora_web_copy_buf_f32(h, 0, 0, p, n)),
    pora_web_copy_instances: rawEx.pora_web_copy_instances || ((h, p, n) => rawEx.pora_web_copy_buf_f32(h, 0, 1, p, n)),
    pora_web_copy_lights: rawEx.pora_web_copy_lights || ((h, p, n) => rawEx.pora_web_copy_buf_f32(h, 0, 2, p, n)),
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
    pora_web_destroy: rawEx.pora_web_destroy || ((h) => rawEx.pora_web_free(h, 0)),
    pora_web_hud_stats: rawEx.pora_web_hud_stats || ((h, p, n) => rawEx.pora_web_copy_buf_u32(h, 3, 0, p, n)),
    pora_web_coop_checksum: rawEx.pora_web_coop_checksum || ((h, uc, p, n) => rawEx.pora_web_copy_buf_u32(h, 2, uc, p, n)),
    pora_web_coop_can_predict: rawEx.pora_web_coop_can_predict || ((h) => rawEx.pora_web_free(h, 4)),
    pora_web_coop_destroy: rawEx.pora_web_coop_destroy || ((h) => rawEx.pora_web_free(h, 1)),
    pora_web_coop_create: rawEx.pora_web_coop_create || ((seedVal, slotVal, pCnt = 2, bId = 0) => {
      const packed = ((slotVal & 3) | ((Math.max(1, Math.min(4, pCnt || 2)) & 7) << 2) | ((bId & 3) << 5)) >>> 0;
      return rawEx.pora_web_create(seedVal >>> 0, (0x80000000 | packed) >>> 0);
    }),
    pora_web_coop_extract_frame: rawEx.pora_web_coop_extract_frame || ((h, w, hh, m, uc) => rawEx.pora_web_step(h, uc ? -2.0 : -1.0, 0, 0, 0, w, hh, m)),
    pora_web_coop_metrics: rawEx.pora_web_coop_metrics || ((h, _r, _j, _l, _p, _t, ptr, n) => rawEx.pora_web_copy_buf_f32(h, 1, 8, ptr, n)),
    pora_web_coop_pack_latest: rawEx.pora_web_coop_pack_latest || ((h, p, n) => rawEx.pora_web_coop_pack_u8(h, 0, 0, p, n)),
    pora_web_coop_make_ping: rawEx.pora_web_coop_make_ping || ((h, t, p, n) => rawEx.pora_web_coop_pack_u8(h, 1, t, p, n)),
    pora_web_coop_make_audit: rawEx.pora_web_coop_make_audit || ((h, p, n) => rawEx.pora_web_coop_pack_u8(h, 2, 0, p, n)),
    pora_web_reheight_terrain_verts: rawEx.pora_web_reheight_terrain_verts || null,
  };

  const game = ex.pora_web_create(seed, initialEnemies);
  if (game === 0n) {
    showError("Failed to initialize Blood ArenaGame in WASM.");
    window.__PORA_CAPTURE_ERROR = "pora_web_create failed";
    return;
  }
  const packSoloArpgStep = (btns, op, arg, labBits) => (
    0x80000000 | (btns & 0x0FFF) | ((op & 0x0F) << 12) | ((arg & 0xFF) << 16) | (((labBits & 2) ? 0x01000000 : 0) | ((labBits & 4) ? 0x02000000 : 0))
  ) >>> 0;
  const packAimU16 = (aimYawRad, aimDistM) => {
    const yawQ = Math.max(-127, Math.min(127, Math.round((aimYawRad / Math.PI) * 127)));
    const distQ = Math.max(0, Math.min(255, Math.round((aimDistM / 16.0) * 255)));
    return (((yawQ + 128) & 0xFF) | ((distQ & 0xFF) << 8)) >>> 0;
  };
  if (initialWeaponKind > 0) {
    const pInitMode = ((initialDiagMode & 0xF) | ((initialQualityPreset & 1) << 4) | ((initialBiomeId & 3) << 5) | (packAimU16(0, 6.0) << 8)) >>> 0;
    ex.pora_web_step(game, FIXED_DT, 0, 0, packSoloArpgStep(0, 7, initialWeaponKind, 0), 1, 1, pInitMode);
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
  const arpgHudPtr = ex.blood_alloc(40 * 4, 16) >>> 0;
  const arpgGearPtr = ex.blood_alloc(88 * 4, 16) >>> 0;
  const engineTelPtr = ex.blood_alloc(8 * 4, 16) >>> 0;

  const { meshPool, svtAtlas } = uploadPpakAssets(device, ppakBuf);
  const packF16CeilScratch = new Float32Array(1);
  const packF16CeilU32 = new Uint32Array(packF16CeilScratch.buffer);
  const packF16CeilU16 = (val) => {
    if (val <= 0.0) return 0;
    if (val >= 65504.0) return 0x7BFF;
    packF16CeilScratch[0] = val;
    const bits = packF16CeilU32[0];
    const exp = ((bits >>> 23) & 0xFF) - 127;
    const mant = bits & 0x007FFFFF;
    if (exp < -24) return 1;
    if (exp < -14) {
      const shift = -14 - exp;
      const full = 0x00800000 | mant;
      const totalShift = shift + 13;
      const mask = (1 << totalShift) - 1;
      return ((full >>> totalShift) + ((full & mask) !== 0 ? 1 : 0)) & 0x7FFF;
    }
    let hExp = exp + 15;
    let hMant = mant >>> 13;
    if ((mant & 0x1FFF) !== 0) {
      hMant += 1;
      if (hMant >= 1024) {
        hMant = 0;
        hExp += 1;
        if (hExp >= 31) return 0x7BFF;
      }
    }
    return ((hExp << 10) | hMant) & 0x7FFF;
  };
  const unpackF16U16 = (hIn) => {
    const h = hIn & 0xFFFF;
    const sign = (h & 0x8000) << 16;
    const exp = (h >>> 10) & 0x1F;
    const mant = h & 0x03FF;
    if (exp === 0) {
      if (mant === 0) { packF16CeilU32[0] = sign >>> 0; return packF16CeilScratch[0]; }
      let e = 127 - 14;
      let m = mant;
      while ((m & 0x0400) === 0) { m <<= 1; e -= 1; }
      packF16CeilU32[0] = (sign | (e << 23) | ((m & 0x03FF) << 13)) >>> 0;
      return packF16CeilScratch[0];
    }
    if (exp === 31) {
      packF16CeilU32[0] = (sign | 0x7F800000 | (mant << 13)) >>> 0;
      return packF16CeilScratch[0];
    }
    packF16CeilU32[0] = (sign | ((exp + 112) << 23) | (mant << 13)) >>> 0;
    return packF16CeilScratch[0];
  };

  const TERRAIN_CHUNK_VERTS = 16384;
  const maxTerrainChunk = meshPool.terrainReheightMeshes.reduce(
    (acc, tm) => Math.max(acc, Math.min(TERRAIN_CHUNK_VERTS, tm.base.vertexCount), tm.dag ? Math.min(TERRAIN_CHUNK_VERTS, tm.dag.vertexCount) : 0),
    0
  );
  const terrainReheightPtr = maxTerrainChunk > 0 ? (ex.blood_alloc(maxTerrainChunk * 8 * 4, 16) >>> 0) : 0;
  let lastTerrainSeedLo = seed >>> 0;
  let lastTerrainBiomeId = initialBiomeId;
  const reheightSlice = (meshBiome, seedLo, seedHi, srcFloats, dstByteStart, keepOut) => {
    const totalV = (srcFloats.length / 8) | 0;
    const out = keepOut ? new Float32Array(srcFloats.length) : null;
    for (let vOff = 0; vOff < totalV; vOff += TERRAIN_CHUNK_VERTS) {
      const cnt = Math.min(TERRAIN_CHUNK_VERTS, totalV - vOff);
      const fOff = vOff * 8;
      const fLen = cnt * 8;
      const dst = new Float32Array(ex.memory.buffer, terrainReheightPtr, fLen);
      dst.set(srcFloats.subarray(fOff, fOff + fLen));
      ex.pora_web_reheight_terrain_verts(meshBiome & 3, seedLo >>> 0, seedHi >>> 0, terrainReheightPtr, fLen);
      const updated = new Float32Array(ex.memory.buffer, terrainReheightPtr, fLen);
      device.queue.writeBuffer(meshPool.vBuf, dstByteStart + vOff * 32, updated);
      if (out) out.set(updated, fOff);
    }
    return out;
  };
  const reheightTerrainInPlace = (targetBiomeId, seedLo, seedHi = 0) => {
    if (!ex.pora_web_reheight_terrain_verts || terrainReheightPtr === 0 || !meshPool.terrainReheightMeshes.length) return;
    const origU32 = meshPool.naniteClustersOrigU32;
    const origF32 = new Float32Array(origU32.buffer);
    const curU32 = meshPool.naniteClustersU32;
    const curF32 = meshPool.naniteClustersF32;
    for (const tm of meshPool.terrainReheightMeshes) {
      const meshBiome = tm.meshId === 2 ? ((targetBiomeId & 3) === 2 ? 2 : 1) : 0;
      const matTag = tm.meshId === 2 ? ((targetBiomeId & 3) === 2 ? 12 : 2) : null;
      reheightSlice(meshBiome, seedLo, seedHi, tm.base.floats, tm.base.byteStart, false);
      if (tm.dag && tm.naniteClusterCount > 0) {
        const dagUp = reheightSlice(meshBiome, seedLo, seedHi, tm.dag.floats, tm.dag.byteStart, true);
        const clFirst = tm.naniteFirstCluster;
        const clCnt = tm.naniteClusterCount;
        // Reset target cluster range from clean original snapshot so repeated re-seeding stays exact
        curU32.set(origU32.subarray(clFirst * 24, (clFirst + clCnt) * 24), clFirst * 24);
        let maxLod = 0;
        for (let i = 0; i < clCnt; i++) {
          const b = (clFirst + i) * 24;
          const fv = origU32[b + 16];
          const vc = (origU32[b + 18] >>> 8) & 0xFF;
          const lod = (origU32[b + 18] >>> 16) & 0xF;
          if (lod > maxLod) maxLod = lod;
          let sx = 0, sy = 0, sz = 0;
          const vBaseF = (fv - tm.dag.firstVertex) * 8;
          for (let k = 0; k < vc; k++) {
            const p = vBaseF + k * 8;
            sx += dagUp[p]; sy += dagUp[p + 1]; sz += dagUp[p + 2];
          }
          const invVc = vc > 0 ? (1.0 / vc) : 0.0;
          const ccx = sx * invVc, ccy = sy * invVc, ccz = sz * invVc;
          let rSq = 0;
          for (let k = 0; k < vc; k++) {
            const p = vBaseF + k * 8;
            const dx = dagUp[p] - ccx, dy = dagUp[p + 1] - ccy, dz = dagUp[p + 2] - ccz;
            const d2 = dx * dx + dy * dy + dz * dz;
            if (d2 > rSq) rSq = d2;
          }
          const cullR = Math.max(1e-4, Math.sqrt(rSq));
          curF32[b + 0] = ccx; curF32[b + 1] = ccy; curF32[b + 2] = ccz; curF32[b + 3] = cullR;
          if (lod === 0) {
            curF32[b + 8] = ccx; curF32[b + 9] = ccy; curF32[b + 10] = ccz; curF32[b + 11] = 0.0;
            const lodRF16 = packF16CeilU16(cullR);
            curU32[b + 19] = (curU32[b + 19] & 0xFFFF0000) | lodRF16;
          }
          if (matTag !== null) curU32[b + 21] = matTag;
        }
        // Bottom-up strictly monotone shared-group LOD & parent sphere propagation (matching `organic_sculptor.blood`)
        for (let lvl = 1; lvl <= maxLod; lvl++) {
          const gIds = new Set();
          for (let i = 0; i < clCnt; i++) {
            const b = (clFirst + i) * 24;
            if (((origU32[b + 18] >>> 16) & 0xF) === lvl) gIds.add(origU32[b + 20]);
          }
          for (const gid of gIds) {
            let refIdx = -1;
            let oldErr = 0.0;
            for (let i = 0; i < clCnt; i++) {
              const b = (clFirst + i) * 24;
              if (((origU32[b + 18] >>> 16) & 0xF) === lvl && origU32[b + 20] === gid) {
                if (refIdx < 0) refIdx = b;
                if (origF32[b + 11] > oldErr) oldErr = origF32[b + 11];
              }
            }
            if (refIdx < 0) continue;
            const rxBits = origU32[refIdx + 8], ryBits = origU32[refIdx + 9], rzBits = origU32[refIdx + 10];
            let sumX = 0, sumY = 0, sumZ = 0, chCnt = 0, maxChErr = 0.0;
            for (let i = 0; i < clCnt; i++) {
              const b = (clFirst + i) * 24;
              if (((origU32[b + 18] >>> 16) & 0xF) === lvl - 1
                && origU32[b + 12] === rxBits && origU32[b + 13] === ryBits && origU32[b + 14] === rzBits) {
                sumX += curF32[b + 8]; sumY += curF32[b + 9]; sumZ += curF32[b + 10];
                if (curF32[b + 11] > maxChErr) maxChErr = curF32[b + 11];
                chCnt++;
              }
            }
            let gcx = 0, gcy = 0, gcz = 0;
            if (chCnt > 0) {
              gcx = sumX / chCnt; gcy = sumY / chCnt; gcz = sumZ / chCnt;
            } else {
              let pCnt = 0;
              for (let i = 0; i < clCnt; i++) {
                const b = (clFirst + i) * 24;
                if (((origU32[b + 18] >>> 16) & 0xF) === lvl && origU32[b + 20] === gid) {
                  gcx += curF32[b + 0]; gcy += curF32[b + 1]; gcz += curF32[b + 2]; pCnt++;
                }
              }
              if (pCnt > 0) { gcx /= pCnt; gcy /= pCnt; gcz /= pCnt; }
            }
            let gRad = 1e-4;
            for (let i = 0; i < clCnt; i++) {
              const b = (clFirst + i) * 24;
              const clLvl = (origU32[b + 18] >>> 16) & 0xF;
              if (clLvl === lvl - 1 && origU32[b + 12] === rxBits && origU32[b + 13] === ryBits && origU32[b + 14] === rzBits) {
                const d = Math.hypot(curF32[b + 8] - gcx, curF32[b + 9] - gcy, curF32[b + 10] - gcz) + unpackF16U16(curU32[b + 19] & 0xFFFF);
                if (d > gRad) gRad = d;
              } else if (clLvl === lvl && origU32[b + 20] === gid) {
                const d = Math.hypot(curF32[b + 0] - gcx, curF32[b + 1] - gcy, curF32[b + 2] - gcz) + curF32[b + 3];
                if (d > gRad) gRad = d;
              }
            }
            const gRadF16 = packF16CeilU16(gRad);
            const gRadExact = unpackF16U16(gRadF16);
            const monoEps = Math.max(1e-4, 0.002 * gRadExact);
            const gErr = Math.max(maxChErr + monoEps, oldErr);
            for (let i = 0; i < clCnt; i++) {
              const b = (clFirst + i) * 24;
              const clLvl = (origU32[b + 18] >>> 16) & 0xF;
              if (clLvl === lvl - 1 && origU32[b + 12] === rxBits && origU32[b + 13] === ryBits && origU32[b + 14] === rzBits) {
                curF32[b + 12] = gcx; curF32[b + 13] = gcy; curF32[b + 14] = gcz; curF32[b + 15] = gErr;
                curU32[b + 19] = (curU32[b + 19] & 0x0000FFFF) | (gRadF16 << 16);
              } else if (clLvl === lvl && origU32[b + 20] === gid) {
                curF32[b + 8] = gcx; curF32[b + 9] = gcy; curF32[b + 10] = gcz; curF32[b + 11] = gErr;
                curU32[b + 19] = (curU32[b + 19] & 0xFFFF0000) | gRadF16;
              }
            }
          }
        }
        // Keep root cluster sentinel (`parent_sphere_err.w = 1e9`)
        for (let i = 0; i < clCnt; i++) {
          const b = (clFirst + i) * 24;
          if ((origU32[b + 23] & 2) !== 0) {
            curF32[b + 12] = curF32[b + 8];
            curF32[b + 13] = curF32[b + 9];
            curF32[b + 14] = curF32[b + 10];
            curF32[b + 15] = 1e9;
          }
        }
        device.queue.writeBuffer(meshPool.naniteClusterBuf, clFirst * 96, curU32.subarray(clFirst * 24, (clFirst + clCnt) * 24));
      }
    }
    lastTerrainSeedLo = seedLo >>> 0;
    lastTerrainBiomeId = targetBiomeId & 3;
  };
  if ((seed >>> 0) !== 2026 || initialBiomeId === 2) {
    reheightTerrainInPlace(initialBiomeId, seed >>> 0, 0);
  }
  const dynMaxVerts = meshPool.meshCount > W9_MESH_GRASS_ID
    ? (meshPool.ranges[W9_MESH_CAPE_ID].vertexCount + meshPool.ranges[W9_MESH_GRASS_ID].vertexCount)
    : W9_DYNAMIC_TOTAL_VERTS;
  const dynVPtr = ex.blood_alloc(dynMaxVerts * 8 * 4, 16) >>> 0;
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
  const ARPG_ACTION_TAG_NAMES = [
    "LOCOMOTION", "DODGE", "COMBO_1", "COMBO_2", "COMBO_3", "HEAVY_RMB",
    "DASH", "FROST_NOVA", "METEOR", "WARCRY", "HIT_FLINCH", "REVIVE", "DEATH",
  ];
  let labOpen = false;
  let pendingEngineLabBits = 0;
  let drawerOpen = false;
  let diagMode = initialDiagMode;
  let biomeId = initialBiomeId;
  let weaponKind = initialWeaponKind;
  let qualityPreset = initialQualityPreset;
  globalThis.__PORA_ACTIVE_BIOME_ID = biomeId;
  globalThis.__PORA_ACTIVE_SEED_LO = seed >>> 0;
  const packedDiagMode = (aimPacked = 0) => (
    (diagMode & 0xF) | ((qualityPreset & 1) << 4) | ((biomeId & 3) << 5) | ((aimPacked & 0xFFFF) << 8)
  ) >>> 0;
  const syncLabControls = () => {
    document.querySelectorAll("[data-lab-preset]").forEach((b) => b.classList.toggle("active", Number(b.dataset.labPreset) === qualityPreset));
    document.querySelectorAll("[data-lab-mode]").forEach((b) => b.classList.toggle("active", Number(b.dataset.labMode) === diagMode));
    const elTier = document.getElementById("lab-tier-pill");
    if (elTier) {
      elTier.textContent = qualityPreset === 1 ? "ESPORTS" : "ULTRA";
      elTier.classList.toggle("off", qualityPreset === 1);
    }
  };
  const setLabOpen = (open) => {
    if (captureMode || hideHudParam) return;
    labOpen = Boolean(open);
    const el = document.getElementById("engine-lab-panel");
    if (el) el.classList.toggle("open", labOpen);
    if (labOpen) syncEngineLabTelemetry();
  };
  const setDiag = (m) => {
    diagMode = m;
    document.querySelectorAll("#diag button").forEach((b) => b.classList.toggle("active", Number(b.dataset.mode) === m));
    syncLabControls();
  };
  const setBiome = (bId) => {
    const nb = (bId | 0);
    biomeId = nb >= 0 && nb <= 2 ? nb : 0;
    globalThis.__PORA_ACTIVE_BIOME_ID = biomeId;
    document.querySelectorAll("#biome-toggle button").forEach((b) => b.classList.toggle("active", Number(b.dataset.biome) === biomeId));
    queueRpgCmd(6, biomeId);
    reheightTerrainInPlace(biomeId, lastTerrainSeedLo, 0);
  };
  const rerollWorldSeed = () => {
    queueRpgCmd(RPG_CMD_REROLL_SEED, 255);
  };
  const setWeapon = (wk) => {
    weaponKind = wk & 3;
    document.querySelectorAll("#weapon-toggle button").forEach((b) => b.classList.toggle("active", Number(b.dataset.weapon) === weaponKind));
    queueRpgCmd(7, weaponKind);
  };
  const setPreset = (qId) => {
    qualityPreset = qId ? 1 : 0;
    document.querySelectorAll("#preset-toggle button").forEach((b) => b.classList.toggle("active", Number(b.dataset.preset) === qualityPreset));
    syncLabControls();
  };
  const readEngineLabTelemetry = () => {
    ex.pora_web_copy_buf_u32(game, 3, 1, engineTelPtr, 8);
    const tu = new Uint32Array(ex.memory.buffer, engineTelPtr, 8);
    const tf = new Float32Array(ex.memory.buffer, engineTelPtr, 8);
    const ti = new Int32Array(ex.memory.buffer, engineTelPtr, 8);
    return {
      actionTag: tu[0],
      actionTagName: ARPG_ACTION_TAG_NAMES[tu[0]] || `TAG_${tu[0]}`,
      footIkErrM: tf[1],
      residentPages: tu[2],
      sectorX: ti[3],
      sectorZ: ti[4],
      intactProps: tu[5],
      respawnCount: tu[6],
      swapCount: tu[7],
    };
  };
  const syncEngineLabTelemetry = () => {
    if (captureMode || hideHudParam || !labOpen) return;
    const t = readEngineLabTelemetry();
    const setText = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    setText("lab-nanite-val", `${meshPool.meshCount} meshes · ${meshPool.naniteClusterCount} cl · ${meshPool.naniteTriCount} tris`);
    const elNanPill = document.getElementById("lab-nanite-pill");
    if (elNanPill) {
      elNanPill.textContent = backend.lastNaniteActive ? "SW+HW" : (qualityPreset === 1 ? "FAST" : "READY");
      elNanPill.classList.toggle("off", !backend.lastNaniteActive);
    }
    if (svtAtlas) {
      setText("lab-nbsvt-pill", `${svtAtlas.nbSvtVramKb || 513} KiB`);
      setText("lab-nbsvt-val", `${svtAtlas.atlasW}×${svtAtlas.atlasH} · ${svtAtlas.nbMatCount || 16} mats · ${(svtAtlas.nbTotalBlocks || 32768).toLocaleString()} blks`);
    }
    setText("lab-mm-pill", t.actionTagName);
    setText("lab-ik-val", `foot_ik_err_m: ${t.footIkErrM.toFixed(4)} m`);
    setText("lab-dyn-val", `${W9_CAPE_VERTS}v Cape (s${W9_MESH_CAPE_ID}) + ${W9_FOLIAGE_VERTS}v Reeds (s${W9_MESH_GRASS_ID}) = ${W9_DYNAMIC_TOTAL_VERTS}v`);
    setText("lab-world-pill", `${t.residentPages} PAGES`);
    setText("lab-world-val", `sector (${t.sectorX}, ${t.sectorZ}) · intact: ${t.intactProps} · respawns: ${t.respawnCount}`);
    syncLabControls();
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

  // PoE2-style ~55° top-down isometric mouse ray-terrain picking (`pointer NDC -> inverse VP -> y = heroY`)
  const updateAimFromPointer = () => {
    const hx = lastHeroPos[0], hy = lastHeroPos[1], hz = lastHeroPos[2];
    if (!invertMat4(lastVpMat, invVpScratch)) {
      const eyeY = Math.max(hy + W10_CAM_OFFSET_Y, 4.0);
      const eyeZ = hz + W10_CAM_OFFSET_Z;
      const tY = hy + W10_CAM_TARGET_Y;
      const halfTan = Math.tan(W10_CAM_FOV_RAD * 0.5);
      const aspect = Math.max(0.5, curW / Math.max(1, curH));
      const fLen = Math.hypot(tY - eyeY, -W10_CAM_OFFSET_Z);
      const fwdY = (tY - eyeY) / fLen, fwdZ = -W10_CAM_OFFSET_Z / fLen;
      const rightX = 1.0;
      const upY = -fwdZ, upZ = fwdY;
      const rayX = mouseState.ndcX * halfTan * aspect * rightX;
      const rayY = fwdY + mouseState.ndcY * halfTan * upY;
      const rayZ = fwdZ + mouseState.ndcY * halfTan * upZ;
      if (Math.abs(rayY) > 1e-4) {
        const hitT = (hy - eyeY) / rayY;
        if (hitT > 0 && hitT < 500) {
          const hitX = hx + rayX * hitT;
          const hitZ = eyeZ + rayZ * hitT;
          mouseState.aimYaw = Math.atan2(hitX - hx, hitZ - hz);
          mouseState.aimDist = Math.max(0, Math.min(16, Math.hypot(hitX - hx, hitZ - hz)));
          return;
        }
      }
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
  document.getElementById("btn-reroll-seed")?.addEventListener("click", () => rerollWorldSeed());
  document.getElementById("diag-toggle-btn")?.addEventListener("click", () => document.getElementById("diag")?.classList.toggle("collapsed"));
  document.getElementById("lab-toggle-btn")?.addEventListener("click", () => setLabOpen(!labOpen));
  document.getElementById("lab-close-btn")?.addEventListener("click", () => setLabOpen(false));
  document.querySelectorAll("[data-lab-mode]").forEach((b) => b.addEventListener("click", () => setDiag(Number(b.dataset.labMode))));
  document.querySelectorAll("[data-lab-preset]").forEach((b) => b.addEventListener("click", () => setPreset(Number(b.dataset.labPreset))));
  document.getElementById("btn-lab-blast")?.addEventListener("click", () => {
    audio.unlock();
    pendingEngineLabBits |= 2;
  });
  document.getElementById("btn-lab-respawn")?.addEventListener("click", () => {
    audio.unlock();
    pendingEngineLabBits |= 4;
    backend.resetHistory?.(0);
  });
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
        <svg viewBox="0 0 32 32" class="skill-svg">${sk.icon}</svg>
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
  let lastBossKills = 0;
  let lastBossBarKey = "";
  let lastMinimapMs = 0;
  const elBossBar = document.getElementById("boss-hp-bar");
  const elBossSub = document.getElementById("boss-sub");
  const elBossFill = document.getElementById("boss-hp-fill");
  const elBossTxt = document.getElementById("boss-hp-txt");
  const elBossPhase = document.getElementById("boss-phase-badge");
  const elMinimap = document.getElementById("minimap-canvas");
  const minimapCtx = elMinimap ? elMinimap.getContext("2d") : null;
  const MINIMAP_SIZE = 140;
  const MINIMAP_HALF = 70;
  const MINIMAP_RANGE_M = 48.0;
  const MINIMAP_COURTYARD_R = 24.0;
  const MINIMAP_SCALE = 64.0 / MINIMAP_RANGE_M;

  // Minimap strictly from live `DrawInstance[]` (Boss HP bar is driven authoritatively by ArpgHudSnapshot[35..38]!)
  const updateBossAndMinimap = (iView, copiedInst) => {
    if (captureMode || hideHudParam || !iView || copiedInst <= 0) return;
    const nowMs = performance.now();
    if (nowMs - lastMinimapMs < 33) return;
    lastMinimapMs = nowMs;

    const hxRef = lastHeroPos[0];
    const hzRef = lastHeroPos[2];
    let localHeroIdx = -1;
    let bestHeroD2 = Infinity;
    let bossCount = 0;
    let bossX = 0, bossZ = 0, bossFlash = 0;
    let bossBestD2 = Infinity;

    for (let i = 0; i < copiedInst; i++) {
      const b = i * 16;
      const mid = Math.round(iView[b + 7]);
      if (mid === 4) {
        const dx = iView[b] - hxRef;
        const dz = iView[b + 2] - hzRef;
        const d2 = dx * dx + dz * dz;
        if (d2 < bestHeroD2) {
          bestHeroD2 = d2;
          localHeroIdx = i;
        }
      } else if (mid === 14) {
        bossCount++;
        const dx = iView[b] - hxRef;
        const dz = iView[b + 2] - hzRef;
        const d2 = dx * dx + dz * dz;
        if (d2 < bossBestD2) {
          bossBestD2 = d2;
          bossX = iView[b];
          bossZ = iView[b + 2];
        }
        if (iView[b + 14] > bossFlash) bossFlash = iView[b + 14];
      }
    }

    const heroX = localHeroIdx >= 0 ? iView[localHeroIdx * 16] : hxRef;
    const heroZ = localHeroIdx >= 0 ? iView[localHeroIdx * 16 + 2] : hzRef;
    const heroYaw = localHeroIdx >= 0 ? iView[localHeroIdx * 16 + 3] : mouseState.aimYaw;

    // 1. Distance & hit-flash hint on Boss header (visibility + HP + phase owned by syncArpgHud)
    if (elBossBar && bossCount > 0) {
      const distM = Math.round(Math.hypot(bossX - heroX, bossZ - heroZ));
      elBossBar.classList.toggle("hit", bossFlash > 0.05);
      if (elBossSub) {
        elBossSub.textContent = `WORLD BOSS · ${distM}M${lastBossKills > 0 ? ` · SLAIN ${lastBossKills}` : ""}`;
      }
    }

    // 2. Circular Translucent Dark-Gothic Minimap
    if (!minimapCtx) return;
    const ctx2 = minimapCtx;
    ctx2.clearRect(0, 0, MINIMAP_SIZE, MINIMAP_SIZE);
    ctx2.save();
    ctx2.beginPath();
    ctx2.arc(MINIMAP_HALF, MINIMAP_HALF, 68, 0, Math.PI * 2);
    ctx2.clip();

    // Faint slate-obsidian radar backdrop & cardinal crosshairs
    ctx2.fillStyle = "rgba(8, 7, 12, 0.72)";
    ctx2.fillRect(0, 0, MINIMAP_SIZE, MINIMAP_SIZE);
    ctx2.strokeStyle = "rgba(180, 140, 82, 0.14)";
    ctx2.lineWidth = 1;
    ctx2.beginPath();
    ctx2.moveTo(MINIMAP_HALF, 4); ctx2.lineTo(MINIMAP_HALF, MINIMAP_SIZE - 4);
    ctx2.moveTo(4, MINIMAP_HALF); ctx2.lineTo(MINIMAP_SIZE - 4, MINIMAP_HALF);
    ctx2.stroke();

    // Courtyard perimeter ring anchored around world (0, 0)
    const originX = MINIMAP_HALF + (0 - heroX) * MINIMAP_SCALE;
    const originY = MINIMAP_HALF + (0 - heroZ) * MINIMAP_SCALE;
    const cyR = MINIMAP_COURTYARD_R * MINIMAP_SCALE;
    ctx2.strokeStyle = "rgba(212, 167, 92, 0.34)";
    ctx2.lineWidth = 1.4;
    ctx2.beginPath();
    ctx2.arc(originX, originY, cyR, 0, Math.PI * 2);
    ctx2.stroke();
    ctx2.strokeStyle = "rgba(139, 106, 59, 0.16)";
    ctx2.lineWidth = 1;
    ctx2.setLineDash([3, 4]);
    ctx2.beginPath();
    ctx2.arc(originX, originY, cyR * 2, 0, Math.PI * 2);
    ctx2.stroke();
    ctx2.setLineDash([]);
    // Courtyard center rune mark
    ctx2.fillStyle = "rgba(212, 167, 92, 0.35)";
    ctx2.fillRect(originX - 1.5, originY - 1.5, 3, 3);

    // Draw live DrawInstance layers back-to-front
    const bossesToDraw = [];
    const lootToDraw = [];
    const alliesToDraw = [];
    const foesToDraw = [];

    for (let i = 0; i < copiedInst; i++) {
      const b = i * 16;
      const mid = Math.round(iView[b + 7]);
      const wx = iView[b];
      const wz = iView[b + 2];
      const sx = MINIMAP_HALF + (wx - heroX) * MINIMAP_SCALE;
      const sy = MINIMAP_HALF + (wz - heroZ) * MINIMAP_SCALE;
      const rFromC = Math.hypot(sx - MINIMAP_HALF, sy - MINIMAP_HALF);

      if (mid === 14) {
        bossesToDraw.push([sx, sy, rFromC, iView[b + 14]]);
        continue;
      }
      if (rFromC > 67) continue;

      if (mid === 22 || mid === 21) {
        // Subtle stone pillars & arches for spatial grounding
        ctx2.fillStyle = mid === 21 ? "rgba(120, 114, 108, 0.36)" : "rgba(148, 140, 130, 0.40)";
        const sz = mid === 21 ? 4 : 2.5;
        ctx2.fillRect(sx - sz * 0.5, sy - sz * 0.5, sz, sz);
      } else if (mid === 23) {
        // Brazier / Campfire Hearth (warm ember diamond)
        ctx2.fillStyle = "rgba(251, 146, 60, 0.42)";
        ctx2.beginPath(); ctx2.arc(sx, sy, 5.2, 0, Math.PI * 2); ctx2.fill();
        ctx2.fillStyle = "#fdba74";
        ctx2.beginPath();
        ctx2.moveTo(sx, sy - 3.2); ctx2.lineTo(sx + 2.8, sy);
        ctx2.lineTo(sx, sy + 3.2); ctx2.lineTo(sx - 2.8, sy);
        ctx2.closePath(); ctx2.fill();
      } else if (mid === 24) {
        // Bioluminescent Monolith (cyan rune diamond)
        ctx2.fillStyle = "rgba(56, 189, 248, 0.32)";
        ctx2.beginPath(); ctx2.arc(sx, sy, 4.8, 0, Math.PI * 2); ctx2.fill();
        ctx2.fillStyle = "#7dd3fc";
        ctx2.beginPath();
        ctx2.moveTo(sx, sy - 3); ctx2.lineTo(sx + 2.6, sy);
        ctx2.lineTo(sx, sy + 3); ctx2.lineTo(sx - 2.6, sy);
        ctx2.closePath(); ctx2.fill();
      } else if (mid === 25) {
        lootToDraw.push([sx, sy, iView[b + 8], iView[b + 9], iView[b + 10]]);
      } else if (mid === 12 || mid === 13 || mid === 15) {
        foesToDraw.push([sx, sy, mid]);
      } else if (mid === 4 && i !== localHeroIdx) {
        alliesToDraw.push([sx, sy]);
      }
    }

    // Enemies
    for (let i = 0; i < foesToDraw.length; i++) {
      const [sx, sy, mid] = foesToDraw[i];
      if (mid === 13) {
        ctx2.fillStyle = "#ef4444";
        ctx2.strokeStyle = "#2b060a";
        ctx2.lineWidth = 0.8;
        ctx2.beginPath(); ctx2.arc(sx, sy, 2.8, 0, Math.PI * 2); ctx2.fill(); ctx2.stroke();
      } else if (mid === 15) {
        ctx2.fillStyle = "#c084fc";
        ctx2.beginPath(); ctx2.arc(sx, sy, 2.2, 0, Math.PI * 2); ctx2.fill();
      } else {
        ctx2.fillStyle = "#f97316";
        ctx2.beginPath(); ctx2.arc(sx, sy, 2.0, 0, Math.PI * 2); ctx2.fill();
      }
    }

    // Loot stars (gold / blue derived from instance albedo RGB)
    for (let i = 0; i < lootToDraw.length; i++) {
      const [sx, sy, r, g, bl] = lootToDraw[i];
      const isBlue = bl > r * 1.15 && bl > g * 0.9;
      ctx2.fillStyle = isBlue ? "#60a5fa" : "#fbbf24";
      ctx2.beginPath();
      ctx2.moveTo(sx, sy - 4); ctx2.lineTo(sx + 1.3, sy - 1.3);
      ctx2.lineTo(sx + 4, sy); ctx2.lineTo(sx + 1.3, sy + 1.3);
      ctx2.lineTo(sx, sy + 4); ctx2.lineTo(sx - 1.3, sy + 1.3);
      ctx2.lineTo(sx - 4, sy); ctx2.lineTo(sx - 1.3, sy - 1.3);
      ctx2.closePath(); ctx2.fill();
    }

    // Allies
    for (let i = 0; i < alliesToDraw.length; i++) {
      const [sx, sy] = alliesToDraw[i];
      ctx2.fillStyle = "#34d399";
      ctx2.strokeStyle = "#064e3b";
      ctx2.lineWidth = 1;
      ctx2.beginPath();
      ctx2.moveTo(sx, sy - 4.2); ctx2.lineTo(sx + 3.6, sy);
      ctx2.lineTo(sx, sy + 4.2); ctx2.lineTo(sx - 3.6, sy);
      ctx2.closePath(); ctx2.fill(); ctx2.stroke();
    }

    // World Boss crimson horned diamond (edge-clamped at 59px if out of radar radius)
    const pulse = 0.78 + 0.22 * Math.sin(nowMs * 0.008);
    for (let i = 0; i < bossesToDraw.length; i++) {
      let [sx, sy, rFromC, flash] = bossesToDraw[i];
      if (rFromC > 59) {
        const ang = Math.atan2(sy - MINIMAP_HALF, sx - MINIMAP_HALF);
        sx = MINIMAP_HALF + Math.cos(ang) * 59;
        sy = MINIMAP_HALF + Math.sin(ang) * 59;
      }
      ctx2.fillStyle = `rgba(220, 38, 38, ${(0.34 * pulse).toFixed(2)})`;
      ctx2.beginPath(); ctx2.arc(sx, sy, 8.5, 0, Math.PI * 2); ctx2.fill();
      ctx2.fillStyle = flash > 0.05 ? "#fef08a" : "#dc2626";
      ctx2.strokeStyle = "#fde68a";
      ctx2.lineWidth = 1.2;
      ctx2.beginPath();
      ctx2.moveTo(sx, sy - 6.2); ctx2.lineTo(sx + 5.2, sy);
      ctx2.lineTo(sx, sy + 6.2); ctx2.lineTo(sx - 5.2, sy);
      ctx2.closePath(); ctx2.fill(); ctx2.stroke();
    }

    // Hero directional arrow centered in minimap (yaw = atan2(vx, vz))
    ctx2.save();
    ctx2.translate(MINIMAP_HALF, MINIMAP_HALF);
    ctx2.rotate(Math.atan2(Math.sin(heroYaw), Math.cos(heroYaw)) * -1 + Math.PI);
    ctx2.fillStyle = "#fff8e1";
    ctx2.strokeStyle = "#291807";
    ctx2.lineWidth = 1.1;
    ctx2.beginPath();
    ctx2.moveTo(0, -6.4);
    ctx2.lineTo(4.6, 5.2);
    ctx2.lineTo(0, 2.5);
    ctx2.lineTo(-4.6, 5.2);
    ctx2.closePath();
    ctx2.fill();
    ctx2.stroke();
    ctx2.restore();

    ctx2.restore();
  };

  const BOSS_PHASE_LABELS = ["DEFEATED", "PHASE I", "PHASE II", "PHASE III"];
  const syncArpgHud = (snapGpuMs = 0) => {
    if (captureMode || hideHudParam) return null;
    const isCoop = coopActive && coopHandle !== 0n;
    const activeSlot = isCoop ? (netClient.slot & 3) : 0;
    const hudCopied = isCoop
      ? (ex.pora_web_copy_buf_u32(coopHandle, 2, 10 + activeSlot, arpgHudPtr, 40) >>> 0)
      : (ex.pora_web_copy_buf_u32(game, 3, 2, arpgHudPtr, 40) >>> 0);
    if (hudCopied < 40) return null;
    const hu = new Uint32Array(ex.memory.buffer, arpgHudPtr, 40);
    const hf = new Float32Array(ex.memory.buffer, arpgHudPtr, 40);
    const lvl = hu[3], xp = hu[4], xpNext = Math.max(1, hu[5]);
    const hp = hf[6], maxHp = Math.max(1, hf[7]);
    const mana = hf[8], maxMana = Math.max(1, hf[9]), shield = hf[10];
    const flasks = hu[11], statPts = hu[12], skillPts = hu[13];
    const mask = hu[18], wk = hu[19] & 3;
    lastBossKills = hu[28] >>> 0;
    const lootCnt = hu[30], allyHpPct = hu[31], allyDowned = hu[32] !== 0;
    const bossHp = hf[35];
    const bossMaxHp = Math.max(1, hf[36] || 1200);
    const bossPhase = hu[37] >>> 0;
    const bossFlags = hu[38] >>> 0;
    const worldSeedLo = hu[39] >>> 0;

    if (worldSeedLo !== lastTerrainSeedLo || (hu[1] & 3) !== lastTerrainBiomeId) {
      globalThis.__PORA_ACTIVE_SEED_LO = worldSeedLo;
      globalThis.__PORA_ACTIVE_BIOME_ID = hu[1] & 3;
      reheightTerrainInPlace(hu[1] & 3, worldSeedLo, 0);
    }

    if (lvl > prevArpgLevel) audio.dispatchEvents(new Float32Array([18, 0, 0, 1.0]), 1);
    if (lootCnt > prevArpgLoot) audio.dispatchEvents(new Float32Array([19, 0, 0, 1.0]), 1);
    prevArpgLevel = lvl; prevArpgLoot = lootCnt;

    // Authoritative Boss HP Bar driven strictly by ArpgHudSnapshot[35..38]
    const showBoss = bossHp > 0 && (bossFlags & 1) !== 0;
    const bossEnraged = (bossFlags & 2) !== 0;
    const bossCataclysm = (bossFlags & 4) !== 0;
    const bossSlamWarn = (bossFlags & 8) !== 0;
    if (elBossBar) {
      elBossBar.classList.toggle("active", showBoss);
      elBossBar.classList.toggle("enraged", showBoss && bossEnraged);
      elBossBar.classList.toggle("cataclysm", showBoss && bossCataclysm);
      elBossBar.classList.toggle("slam-warn", showBoss && bossSlamWarn);
      if (showBoss) {
        const bPct = Math.max(0, Math.min(100, (bossHp / bossMaxHp) * 100));
        if (elBossFill) elBossFill.style.width = `${bPct.toFixed(1)}%`;
        if (elBossTxt) elBossTxt.textContent = `${Math.ceil(bossHp)} / ${Math.round(bossMaxHp)}`;
        if (elBossPhase) elBossPhase.textContent = BOSS_PHASE_LABELS[Math.min(3, bossPhase)] || "PHASE I";
      }
    }

    const elSeed = document.getElementById("h-seed");
    if (elSeed) elSeed.textContent = worldSeedLo === 2026 ? "2026" : `0x${worldSeedLo.toString(16).padStart(8, "0")}`;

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

    // 4-Player Party Frames (P1..P4)
    const activePeerCount = isCoop ? Math.max(1, Math.min(4, netState?.peers || 1)) : 1;
    let anyDowned = allyDowned;
    for (let s = 0; s < 4; s++) {
      const card = document.querySelector(`.party-card[data-slot="${s}"]`);
      const fill = document.getElementById(`p${s}-hp-fill`);
      const txt = document.getElementById(`p${s}-hp-txt`);
      let pPct = 0, pActive = false, pDowned = false;
      if (s === activeSlot) {
        pActive = true;
        pPct = Math.round(hpPct);
        pDowned = hp <= 0.1;
      } else if (isCoop && s < activePeerCount) {
        const pn = ex.pora_web_copy_buf_u32(coopHandle, 2, 10 + s, arpgHudPtr, 40) >>> 0;
        if (pn >= 40) {
          const phf = new Float32Array(ex.memory.buffer, arpgHudPtr, 40);
          pActive = true;
          pPct = Math.max(0, Math.min(100, Math.round((phf[6] / Math.max(1, phf[7])) * 100)));
          pDowned = phf[6] <= 0.1;
        }
      } else if (!isCoop && s === 1 && allyHpPct > 0) {
        pActive = false;
      }
      if (pDowned && s !== activeSlot) anyDowned = true;
      if (card) {
        card.classList.toggle("active", pActive);
        card.classList.toggle("local", s === activeSlot);
        card.classList.toggle("downed", pActive && pDowned);
      }
      if (fill) fill.style.width = pActive ? `${pPct}%` : "0%";
      if (txt) txt.textContent = pActive ? (pDowned ? "DOWN" : `${pPct}%`) : "—";
    }
    const elAllyA = document.getElementById("ally-downed-alert"); if (elAllyA) elAllyA.style.display = anyDowned ? "block" : "none";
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
      if (isCoop) {
        ex.pora_web_copy_buf_u32(coopHandle, 2, 14 + activeSlot, arpgGearPtr, 88);
      } else {
        ex.pora_web_copy_buf_u32(game, 3, 3, arpgGearPtr, 88);
      }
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
    return {
      tick: hu[0], biomeId: hu[1], level: lvl, hp, mana, shield, weaponKind: wk, lootCnt, skillMask: mask,
      bossHp, bossMaxHp, bossPhase, bossFlags, worldSeedLo,
    };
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
    if (e.code === "F1") {
      e.preventDefault();
      setLabOpen(!labOpen);
      return;
    }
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
    updateBossAndMinimap(iView, copiedInst);
  };

  const syncDynamicMeshes = (gameHandle, isCoop = false) => {
    const fn = isCoop ? ex.pora_web_coop_copy_dynamic_meshes : ex.pora_web_copy_dynamic_meshes;
    if (typeof fn !== "function" || meshPool.meshCount <= W9_MESH_GRASS_ID) return;
    // Wave 9 non-contiguous dynamic vertex patching: HERO_CAPE_XPBD (5, 96v) + SWAYING_GRASS_REEDS (20, 448v)
    const cape = meshPool.ranges[W9_MESH_CAPE_ID];
    const grass = meshPool.ranges[W9_MESH_GRASS_ID];
    const totalReq = cape.vertexCount + grass.vertexCount;
    if (totalReq === 0 || totalReq > dynMaxVerts) return;
    const nVerts = fn(gameHandle, dynVPtr, totalReq * 8) >>> 0;
    if (nVerts > 0) {
      const dynView = new Float32Array(ex.memory.buffer, dynVPtr, nVerts * 8);
      const capeN = Math.min(cape.vertexCount, nVerts);
      if (capeN > 0) {
        device.queue.writeBuffer(meshPool.vBuf, meshPool.capeVertOff * 32, dynView.subarray(0, capeN * 8));
      }
      const grassN = Math.min(grass.vertexCount, Math.max(0, nVerts - capeN));
      if (grassN > 0) {
        device.queue.writeBuffer(meshPool.vBuf, meshPool.folVertOff * 32, dynView.subarray(capeN * 8, (capeN + grassN) * 8));
      }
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
      location: W10_BIOME_NAMES[biomeId] || "ashen_highlands",
      weapon: ARPG_WEAPON_NAMES[weaponKind] || "Greatsword",
      biomeId,
      seed: lastTerrainSeedLo,
      preset: qualityPreset === 1 ? "competitive_esports" : "ultra_aaa",
      qualityId: qualityPreset,
      competitiveMode: Boolean(backend.lastCompetitiveMode),
      activeRenderFlags: backend.lastRenderFlags || 0,
      hasGpuPcg: Boolean(backend.hasGpuPcg),
      pcgActive: Boolean(backend.lastPcgActive),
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
      nbSvtMaterials: svtAtlas?.nbMatCount || 16,
      hasGpuSkinning: Boolean(backend.hasGpuSkinning),
      hasRtSdfPass: Boolean(backend.hasRtSdfPass),
      rtMode: backend.lastCompetitiveMode ? 0 : (backend.rtMode || 0),
      ...readEngineLabTelemetry(),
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

  const initCoopSession = (sessionSeed, slot, pCount = 2, roomBiome = biomeId) => {
    destroyCoopHandle();
    const usePCnt = Math.max(1, Math.min(4, pCount | 0));
    const useBiome = Math.max(0, Math.min(2, roomBiome | 0));
    biomeId = useBiome;
    globalThis.__PORA_ACTIVE_BIOME_ID = biomeId;
    globalThis.__PORA_ACTIVE_SEED_LO = sessionSeed >>> 0;
    document.querySelectorAll("#biome-toggle button").forEach((b) => b.classList.toggle("active", Number(b.dataset.biome) === biomeId));
    coopHandle = ex.pora_web_coop_create(sessionSeed >>> 0, slot >>> 0, usePCnt, useBiome);
    reheightTerrainInPlace(useBiome, sessionSeed >>> 0, 0);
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
        if (mTrans) mTrans.textContent = `${st.peers}/4 · ${st.transportName}`;
      } else {
        if (elIdle) elIdle.style.display = "block";
        if (elActive) elActive.style.display = "none";
        destroyCoopHandle();
      }
    },
    onMatchStart: ({ seed: matchSeed, slot, peers, biome: roomBiome }) => {
      initCoopSession(matchSeed, slot, peers || 2, roomBiome ?? biomeId);
      setCoopMsg(`Live co-op active (Slot P${slot + 1}/${peers || 2}, seed ${matchSeed})`);
    },
    onWorldUpdate: ({ seed: nextSeed, biome: nextBiome }) => {
      biomeId = Math.max(0, Math.min(2, nextBiome | 0));
      globalThis.__PORA_ACTIVE_BIOME_ID = biomeId;
      globalThis.__PORA_ACTIVE_SEED_LO = nextSeed >>> 0;
      reheightTerrainInPlace(biomeId, nextSeed >>> 0, 0);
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
    netClient.createRoom(null, seed, biomeId).catch((e) => setCoopMsg(String(e)));
  });

  document.getElementById("btn-join-room")?.addEventListener("click", () => {
    audio.unlock();
    const code = (elInputCode?.value || "").trim().toUpperCase();
    if (!code) {
      setCoopMsg("Enter a room code (XXXX-XXXX)");
      return;
    }
    setCoopMsg(`Joining ${code}...`);
    netClient.joinRoom(code, seed, biomeId).catch((e) => setCoopMsg(String(e)));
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
    setText("m-transport", `${snap.peers}/4 · ${snap.transportName}`);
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
    rerollSeed: () => rerollWorldSeed(),
    cameraSpec: () => ({
      offsetY: W10_CAM_OFFSET_Y,
      offsetZ: W10_CAM_OFFSET_Z,
      targetY: W10_CAM_TARGET_Y,
      fovRad: W10_CAM_FOV_RAD,
      vsmOrthoHalf: W10_VSM_ORTHO_HALF,
    }),
  };
  window.__PORA_ENGINE_LAB = {
    setOpen: (v) => setLabOpen(v),
    blastPillar: () => { pendingEngineLabBits |= 2; },
    respawnCamp: () => { pendingEngineLabBits |= 4; backend.resetHistory?.(0); },
    getTelemetry: () => readEngineLabTelemetry(),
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

    let mx = 0, mz = 0, cmdBtns = 1, aimPk = packAimU16(0, 6.0);
    if (coopScriptMode) {
      const sc = getScriptedInput(netClient.slot, snap.localTick);
      mx = sc.mx; mz = sc.mz; cmdBtns = sc.buttons & 0x0FFF;
    } else {
      mx = (keys.has("KeyD") || keys.has("ArrowRight") ? 1 : 0) - (keys.has("KeyA") || keys.has("ArrowLeft") ? 1 : 0);
      mz = (keys.has("KeyS") || keys.has("ArrowDown") ? 1 : 0) - (keys.has("KeyW") || keys.has("ArrowUp") ? 1 : 0);
      const nextCmd = pendingRpgCmds.length > 0 ? pendingRpgCmds.shift() : { op: 0, arg: 0 };
      const arpgBtns = collectArpgButtons();
      cmdBtns = ((arpgBtns & 0x0FFF) | ((nextCmd.op & 0x0F) << 12) | ((nextCmd.arg & 0xFF) << 16)) >>> 0;
      aimPk = packAimU16(mouseState.aimYaw, mouseState.aimDist);
    }

    let pktLen = ex.pora_web_coop_step(coopHandle, mx, mz, cmdBtns, aimPk, pktOutPtr, 96) >>> 0;
    sendWasmPacket(pktOutPtr, pktLen);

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
      const labBits = pendingEngineLabBits;
      pendingEngineLabBits = 0;
      const nextCmd = pendingRpgCmds.length > 0 ? pendingRpgCmds.shift() : { op: 0, arg: 0 };
      const soloBtns = packSoloArpgStep(collectArpgButtons(), nextCmd.op, nextCmd.arg, labBits);
      const soloMode = packedDiagMode(packAimU16(mouseState.aimYaw, mouseState.aimDist));

      ex.pora_web_step(game, dt, mx, mz, soloBtns, curW, curH, soloMode);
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
        syncEngineLabTelemetry();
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
