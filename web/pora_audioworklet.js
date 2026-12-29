// Pora Engine — Glitch-Free Off-Main-Thread Dark-Fantasy Spatial AudioWorkletProcessor
// Zero heap allocations inside `process()`!
//   - 32 pre-allocated voices with quietest/oldest voice stealing
//   - Constant-power stereo spatial pan + inverse-square distance attenuation
//   - Cross-fed stone-cathedral / canyon early-reflection diffuser + tanh master limiter
//   - Procedural dark-fantasy ARPG SFX voices (cleave, dagger slice, arcane bolt, war hammer,
//     frost nova shatter, meteor impact rumble, warcry brass horn, flask gulp, level-up fanfare,
//     Epic/Legendary loot beam chime) alongside core combat cues (1..9).

const MAX_VOICES = 32;
const TAU = 6.283185307179586;

// Legacy core cue IDs (1..9)
const SFX_PLASMA_SHOT = 1;
const SFX_ENEMY_HIT = 2;
const SFX_ENEMY_KILL = 3;
const SFX_XP_PICKUP = 4;
const SFX_HERO_DASH = 5;
const SFX_HERO_DAMAGE = 6;
const SFX_MASONRY_SHATTER = 7;
const SFX_AMBIENT_RUMBLE = 8;
const SFX_BASS_IMPACT = 9;

// Wave 9 dark-fantasy Action-RPG SFX IDs (10..19)
const SFX_STEEL_CLEAVE = 10;
const SFX_DAGGER_SLICE = 11;
const SFX_ARCANE_BOLT = 12;
const SFX_HAMMER_CRUNCH = 13;
const SFX_FROST_NOVA = 14;
const SFX_METEOR_IMPACT = 15;
const SFX_WARCRY_HORN = 16;
const SFX_FLASK_GULP = 17;
const SFX_LEVEL_UP = 18;
const SFX_LOOT_CHIME = 19;

class PoraSpatialSynthProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.voices = new Array(MAX_VOICES);
    for (let i = 0; i < MAX_VOICES; i++) {
      this.voices[i] = {
        active: false,
        kind: 0,
        timeS: 0,
        durationS: 0.08,
        phase: 0,
        phase2: 0,
        phase3: 0,
        gainL: 0,
        gainR: 0,
        energy: 0,
        pitch: 1.0,
        lp: 0,
        rng: (0x9e3779b9 ^ (i * 2654435761)) >>> 0,
      };
    }

    // Pre-allocated stereo early-reflection delay ring (~31ms / ~47ms)
    const maxDelay = 4096;
    this.delayMask = maxDelay - 1;
    this.delayL = new Float32Array(maxDelay);
    this.delayR = new Float32Array(maxDelay);
    this.delayWr = 0;
    this.tapL = Math.min(maxDelay - 1, Math.floor(sampleRate * 0.031));
    this.tapR = Math.min(maxDelay - 1, Math.floor(sampleRate * 0.047));

    this.port.onmessage = (ev) => {
      const msg = ev.data;
      if (!msg) return;
      if (Array.isArray(msg)) {
        for (let i = 0; i < msg.length; i++) this._spawnVoice(msg[i]);
      } else if (msg.kind) {
        this._spawnVoice(msg);
      }
    };
  }

  _durationFor(kind) {
    switch (kind) {
      case SFX_STEEL_CLEAVE: return 0.24;
      case SFX_DAGGER_SLICE: return 0.11;
      case SFX_ARCANE_BOLT: return 0.22;
      case SFX_HAMMER_CRUNCH: return 0.30;
      case SFX_FROST_NOVA: return 0.42;
      case SFX_METEOR_IMPACT: return 0.65;
      case SFX_WARCRY_HORN: return 0.58;
      case SFX_FLASK_GULP: return 0.28;
      case SFX_LEVEL_UP: return 0.90;
      case SFX_LOOT_CHIME: return 0.72;
      case SFX_ENEMY_KILL: return 0.16;
      case SFX_HERO_DASH:
      case SFX_HERO_DAMAGE: return 0.14;
      case SFX_XP_PICKUP: return 0.11;
      case SFX_MASONRY_SHATTER:
      case SFX_BASS_IMPACT: return 0.26;
      case SFX_AMBIENT_RUMBLE: return 0.45;
      default: return 0.08;
    }
  }

  _spawnVoice(ev) {
    const kind = ev.kind | 0;
    if (kind <= 0) return;
    const dx = Number(ev.dx) || 0;
    const dz = Number(ev.dz) || 0;
    const dist = Math.hypot(dx, dz);
    const atten = 1.0 / (1.0 + 0.075 * dist * dist);
    if (atten < 0.025) return;

    const gain = (ev.gain > 0 ? ev.gain : 0.72) * atten;
    const pan = dist > 0.25 ? Math.max(-1, Math.min(1, dx / (dist + 1.5))) : 0;
    const theta = (pan * 0.5 + 0.5) * 1.57079632679;
    const pitch = Math.min(2.5, Math.max(0.4, Number(ev.pitch) || 1.0));

    let victim = -1;
    let lowestScore = 1e9;
    for (let i = 0; i < MAX_VOICES; i++) {
      const v = this.voices[i];
      if (!v.active) {
        victim = i;
        break;
      }
      const rem = 1.0 - v.timeS / v.durationS;
      const score = v.energy * Math.max(0.01, rem * rem);
      if (score < lowestScore) {
        lowestScore = score;
        victim = i;
      }
    }
    if (victim < 0) return;

    const v = this.voices[victim];
    v.active = true;
    v.kind = kind;
    v.timeS = 0;
    v.durationS = this._durationFor(kind);
    v.phase = 0;
    v.phase2 = 0;
    v.phase3 = 0;
    v.lp = 0;
    v.gainL = gain * Math.cos(theta);
    v.gainR = gain * Math.sin(theta);
    v.energy = gain;
    v.pitch = pitch;
    v.rng = ((0x9e3779b9 ^ (victim * 2654435761) ^ (kind * 747796405)) >>> 0) || 1;
  }

  _noise(v) {
    let x = v.rng;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    v.rng = x >>> 0;
    return ((v.rng & 0xffff) / 32767.5) - 1.0;
  }

  _synthSample(v, u, dt) {
    const k = v.kind;
    const p = v.pitch;
    const nz = this._noise(v);

    if (k === SFX_STEEL_CLEAVE) {
      // Heavy metallic arc whoosh + resonant steel ring
      const env = Math.min(1, u / 0.05) * Math.pow(1 - u, 1.55);
      const sw = (260 - 155 * u) * p;
      const ring = (1180 - 240 * u) * p;
      v.phase += TAU * sw * dt;
      v.phase2 += TAU * ring * dt;
      v.lp += (nz - v.lp) * (0.28 - 0.18 * u);
      return (v.lp * 0.62 + Math.sin(v.phase) * 0.34 + Math.sin(v.phase2) * 0.22 * (1 - u)) * env * 0.52;
    }
    if (k === SFX_DAGGER_SLICE) {
      // Crisp razor swish + high twin-blade tick
      const env = Math.min(1, u / 0.04) * (1 - u) * (1 - u);
      const f = (2400 - 1500 * u) * p;
      v.phase += TAU * f * dt;
      const hp = nz - v.lp;
      v.lp += (nz - v.lp) * 0.45;
      return (hp * 0.58 + Math.sin(v.phase) * 0.24) * env * 0.44;
    }
    if (k === SFX_ARCANE_BOLT) {
      // Crystalline humming plasma pulse with subtle detuned fifth
      const env = Math.min(1, u / 0.07) * (1 - u) * (1 - u * 0.6);
      const f = (410 - 130 * u + Math.sin(u * 30) * 18) * p;
      v.phase += TAU * f * dt;
      v.phase2 += TAU * (f * 1.498) * dt;
      return (Math.sin(v.phase) * 0.55 + Math.sin(v.phase2) * 0.30 + nz * 0.08) * env * 0.42;
    }
    if (k === SFX_HAMMER_CRUNCH) {
      // Sub-bass iron thud + bone/stone crunch transient
      const env = Math.min(1, u / 0.015) * Math.pow(1 - u, 1.8);
      const sub = (118 - 74 * u) * p;
      const mid = (290 - 200 * u) * p;
      v.phase += TAU * sub * dt;
      v.phase2 += TAU * mid * dt;
      v.lp += (nz - v.lp) * (0.55 * (1 - u) + 0.06);
      return (Math.sin(v.phase) * 0.72 + Math.sin(v.phase2) * 0.28 + v.lp * 0.55 * (1 - u)) * env * 0.62;
    }
    if (k === SFX_FROST_NOVA) {
      // Expanding icy wind sweep + sparkling crystalline shards
      const env = Math.min(1, u / 0.025) * Math.pow(1 - u, 1.4);
      const c1 = (1760 + 620 * Math.sin(u * 19)) * p;
      const c2 = (2637 - 480 * u) * p;
      const sub = (140 - 90 * u) * p;
      v.phase += TAU * c1 * dt;
      v.phase2 += TAU * c2 * dt;
      v.phase3 += TAU * sub * dt;
      const spark = nz * (0.35 + 0.45 * Math.sin(u * 52) * Math.sin(u * 52));
      return (Math.sin(v.phase3) * 0.42 + (Math.sin(v.phase) * 0.26 + Math.sin(v.phase2) * 0.24) * (1 - u * 0.4) + spark * 0.28) * env * 0.50;
    }
    if (k === SFX_METEOR_IMPACT) {
      // Falling whistle -> cataclysmic seismic boom + ember crackle
      const boom = Math.min(1, u / 0.02) * Math.pow(1 - u, 1.35);
      const subF = (88 - 52 * Math.min(1, u * 1.4)) * p;
      const crackF = (210 - 140 * u) * p;
      v.phase += TAU * subF * dt;
      v.phase2 += TAU * crackF * dt;
      v.lp += (nz - v.lp) * (0.14 + 0.22 * (1 - u));
      const crackle = nz > 0.78 ? nz * 0.35 * (1 - u) : 0;
      return (Math.sin(v.phase) * 0.78 + Math.sin(v.phase2) * 0.22 + v.lp * 0.65 + crackle) * boom * 0.66;
    }
    if (k === SFX_WARCRY_HORN) {
      // Deep dark-fantasy brass warhorn chord (root + fifth + octave)
      const atk = Math.min(1, u / 0.14);
      const rel = u > 0.72 ? (1 - u) / 0.28 : 1.0;
      const env = atk * rel;
      const root = 110.0 * (1.0 - 0.02 * u) * p;
      v.phase += TAU * root * dt;
      v.phase2 += TAU * (root * 1.498) * dt;
      v.phase3 += TAU * (root * 2.0) * dt;
      const saw1 = 2 * ((v.phase / TAU) - Math.floor(v.phase / TAU + 0.5));
      const saw2 = 2 * ((v.phase2 / TAU) - Math.floor(v.phase2 / TAU + 0.5));
      const raw = saw1 * 0.48 + saw2 * 0.28 + Math.sin(v.phase3) * 0.24;
      v.lp += (raw - v.lp) * (0.12 + 0.18 * atk);
      return v.lp * env * 0.58;
    }
    if (k === SFX_FLASK_GULP) {
      // Rising bubbly potion gulp + warm vitality shimmer
      const env = Math.min(1, u / 0.04) * (1 - u);
      const bubble = Math.sin(u * 26.0) * 0.5 + 0.5;
      const f = (240 + 360 * u + bubble * 150) * p;
      v.phase += TAU * f * dt;
      v.phase2 += TAU * (660 + 220 * u) * p * dt;
      return (Math.sin(v.phase) * 0.52 * bubble + Math.sin(v.phase2) * 0.22 * u) * env * 0.46;
    }
    if (k === SFX_LEVEL_UP) {
      // Heroic ascending D-minor -> D-major golden bell fanfare
      const env = Math.min(1, u / 0.03) * Math.pow(1 - u, 1.15);
      const stepFreq = u < 0.20 ? 293.66 : u < 0.40 ? 369.99 : u < 0.60 ? 440.0 : 587.33;
      v.phase += TAU * stepFreq * p * dt;
      v.phase2 += TAU * 293.66 * p * dt;
      v.phase3 += TAU * 880.0 * p * dt;
      return (Math.sin(v.phase) * 0.46 + Math.sin(v.phase2) * 0.28 + Math.sin(v.phase3) * 0.20 * (1 - u * 0.5)) * env * 0.52;
    }
    if (k === SFX_LOOT_CHIME) {
      // Ethereal Epic/Legendary loot beam harmonic chime (high bell partials + fifth)
      const env = Math.min(1, u / 0.015) * Math.pow(1 - u, 1.6);
      const base = 1046.5 * p;
      v.phase += TAU * base * dt;
      v.phase2 += TAU * (base * 1.5) * dt;
      v.phase3 += TAU * (base * 2.756) * dt;
      return (Math.sin(v.phase) * 0.45 + Math.sin(v.phase2) * 0.30 + Math.sin(v.phase3) * 0.16 * (1 - u)) * env * 0.48;
    }

    // Core combat SFX (1..9)
    const env = (u < 0.06 ? u / 0.06 : 1.0) * (1.0 - u) * (1.0 - u);
    if (k === SFX_PLASMA_SHOT) {
      v.phase += TAU * 880.0 * (1.0 - u * 0.75) * p * dt;
      const s = Math.sin(v.phase);
      return (s * 0.7 + (s >= 0 ? 0.3 : -0.3)) * env * 0.38;
    }
    if (k === SFX_ENEMY_HIT) {
      v.phase += TAU * 240.0 * (1.0 - u * 0.62) * p * dt;
      return (Math.sin(v.phase) * 0.65 + nz * (1.0 - u) * 0.35) * env * 0.42;
    }
    if (k === SFX_ENEMY_KILL) {
      v.phase += TAU * 145.0 * (1.0 - u * 0.65) * p * dt;
      v.phase2 += TAU * 660.0 * (1.0 + u * 0.15) * p * dt;
      return (Math.sin(v.phase) * 0.65 + Math.sin(v.phase2) * 0.35 * (1.0 - u)) * env * 0.50;
    }
    if (k === SFX_XP_PICKUP) {
      v.phase += TAU * (u < 0.45 ? 587.33 : 880.0) * p * dt;
      return Math.sin(v.phase) * env * 0.36;
    }
    if (k === SFX_HERO_DASH) {
      v.phase += TAU * 180.0 * (1.0 - u * 0.68) * p * dt;
      return (Math.sin(v.phase) * 0.5 + nz * 0.35 * Math.sin(u * Math.PI)) * env * 0.48;
    }
    if (k === SFX_MASONRY_SHATTER) {
      v.phase += TAU * (190.0 - 110.0 * u) * p * dt;
      v.lp += (nz - v.lp) * 0.32;
      return (Math.sin(v.phase) * 0.42 + v.lp * 0.58) * env * 0.52;
    }
    if (k === SFX_AMBIENT_RUMBLE || k === SFX_BASS_IMPACT) {
      v.phase += TAU * (k === SFX_BASS_IMPACT ? 96.0 - 48.0 * u : 58.0) * p * dt;
      return (Math.sin(v.phase) * 0.72 + nz * 0.18) * env * 0.54;
    }
    // SFX_HERO_DAMAGE
    v.phase += TAU * 130.0 * (1.0 - u * 0.58) * p * dt;
    const cyc = v.phase / TAU;
    const saw = 2.0 * (cyc - Math.floor(cyc + 0.5));
    return (saw * 0.6 + Math.sin(v.phase) * 0.4) * env * 0.55;
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    if (!out || out.length === 0) return true;
    const outL = out[0];
    const outR = out.length > 1 ? out[1] : out[0];
    const frames = outL.length;
    const dt = 1.0 / sampleRate;

    outL.fill(0);
    if (outR !== outL) outR.fill(0);

    for (let vi = 0; vi < MAX_VOICES; vi++) {
      const v = this.voices[vi];
      if (!v.active) continue;

      for (let f = 0; f < frames; f++) {
        const t = v.timeS;
        if (t >= v.durationS) {
          v.active = false;
          break;
        }
        const sample = this._synthSample(v, t / v.durationS, dt);
        outL[f] += sample * v.gainL;
        if (outR !== outL) outR[f] += sample * v.gainR;
        v.timeS = t + dt;
      }
    }

    // Subtle stone-cathedral / highland early reflections + tanh limiter (zero allocs)
    const mask = this.delayMask;
    let wr = this.delayWr;
    for (let f = 0; f < frames; f++) {
      const dryL = outL[f];
      const dryR = outR !== outL ? outR[f] : dryL;
      const wetL = this.delayR[(wr - this.tapL) & mask] * 0.20;
      const wetR = this.delayL[(wr - this.tapR) & mask] * 0.20;
      this.delayL[wr] = dryL + wetL * 0.36;
      this.delayR[wr] = dryR + wetR * 0.36;
      wr = (wr + 1) & mask;
      outL[f] = Math.tanh(dryL + wetL);
      if (outR !== outL) outR[f] = Math.tanh(dryR + wetR);
    }
    this.delayWr = wr;
    return true;
  }
}

registerProcessor("pora-spatial-synth", PoraSpatialSynthProcessor);
