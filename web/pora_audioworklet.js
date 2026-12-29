// Pora Engine — Glitch-Free Off-Main-Thread Spatial Combat AudioWorkletProcessor
// Matches native `packages/pora_audio/c/pora_audio.c` (miniaudio) synthesis 1:1 with:
//   - 32 pre-allocated voices (zero allocations inside `process()`!)
//   - Quietest/oldest voice stealing (never drops loud combat attacks)
//   - Constant-power stereo spatial pan + inverse-square distance attenuation
//   - Zero-alloc stone courtyard stereo early-reflection diffuser + tanh master limiter

const MAX_VOICES = 32;
const TAU = 6.283185307179586;

const SFX_PLASMA_SHOT = 1;
const SFX_ENEMY_HIT = 2;
const SFX_ENEMY_KILL = 3;
const SFX_XP_PICKUP = 4;
const SFX_HERO_DASH = 5;
const SFX_HERO_DAMAGE = 6;

class PoraSpatialSynthProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.voices = new Array(MAX_VOICES);
    for (let i = 0; i < MAX_VOICES; i++) {
      this.voices[i] = {
        active: false,
        kind: 0,
        timeS: 0,
        durationS: 0.075,
        phase: 0,
        phase2: 0,
        gainL: 0,
        gainR: 0,
        energy: 0,
        pitch: 1.0,
        rng: (0x9e3779b9 ^ (i * 2654435761)) >>> 0,
      };
    }

    // Pre-allocated stereo courtyard early-reflection delay ring (~42ms / ~58ms at 48 kHz)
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

  _spawnVoice(ev) {
    const kind = ev.kind | 0;
    if (kind <= 0) return;
    const dx = Number(ev.dx) || 0;
    const dz = Number(ev.dz) || 0;
    const dist = Math.hypot(dx, dz);
    const atten = 1.0 / (1.0 + 0.085 * dist * dist);
    if (atten < 0.025) return;

    const gain = (ev.gain > 0 ? ev.gain : 0.72) * atten;
    const pan = dist > 0.25 ? Math.max(-1, Math.min(1, dx / (dist + 1.5))) : 0;
    const theta = (pan * 0.5 + 0.5) * 1.57079632679;
    const pitch = Math.min(2.5, Math.max(0.4, Number(ev.pitch) || 1.0));

    // Prefer free voice; otherwise steal the quietest/most-decayed victim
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
    v.durationS =
      kind === SFX_ENEMY_KILL ? 0.16
      : kind === SFX_HERO_DASH || kind === SFX_HERO_DAMAGE ? 0.14
      : kind === SFX_XP_PICKUP ? 0.11
      : 0.075;
    v.phase = 0;
    v.phase2 = 0;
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
        const u = t / v.durationS;
        const env = (u < 0.06 ? u / 0.06 : 1.0) * (1.0 - u) * (1.0 - u);
        let sample = 0;

        if (v.kind === SFX_PLASMA_SHOT) {
          const freq = 880.0 * (1.0 - u * 0.75) * v.pitch;
          v.phase += TAU * freq * dt;
          const s = Math.sin(v.phase);
          sample = (s * 0.7 + (s >= 0 ? 0.3 : -0.3)) * env * 0.38;
        } else if (v.kind === SFX_ENEMY_HIT) {
          const freq = 240.0 * (1.0 - u * 0.62) * v.pitch;
          v.phase += TAU * freq * dt;
          const nz = this._noise(v) * (1.0 - u) * 0.35;
          sample = (Math.sin(v.phase) * 0.65 + nz) * env * 0.42;
        } else if (v.kind === SFX_ENEMY_KILL) {
          const f1 = 145.0 * (1.0 - u * 0.65) * v.pitch;
          const f2 = 660.0 * (1.0 + u * 0.15) * v.pitch;
          v.phase += TAU * f1 * dt;
          v.phase2 += TAU * f2 * dt;
          sample = (Math.sin(v.phase) * 0.65 + Math.sin(v.phase2) * 0.35 * (1.0 - u)) * env * 0.50;
        } else if (v.kind === SFX_XP_PICKUP) {
          const freq = (u < 0.45 ? 587.33 : 880.0) * v.pitch;
          v.phase += TAU * freq * dt;
          sample = Math.sin(v.phase) * env * 0.36;
        } else if (v.kind === SFX_HERO_DASH) {
          const freq = 180.0 * (1.0 - u * 0.68) * v.pitch;
          v.phase += TAU * freq * dt;
          const whoosh = this._noise(v) * 0.35 * Math.sin(u * Math.PI);
          sample = (Math.sin(v.phase) * 0.5 + whoosh) * env * 0.48;
        } else {
          const freq = 130.0 * (1.0 - u * 0.58) * v.pitch;
          v.phase += TAU * freq * dt;
          const cyc = v.phase / TAU;
          const saw = 2.0 * (cyc - Math.floor(cyc + 0.5));
          sample = (saw * 0.6 + Math.sin(v.phase) * 0.4) * env * 0.55;
        }

        outL[f] += sample * v.gainL;
        if (outR !== outL) outR[f] += sample * v.gainR;
        v.timeS = t + dt;
      }
    }

    // Subtle stone-courtyard cross-fed early reflections + tanh soft limiter (zero allocs)
    const mask = this.delayMask;
    let wr = this.delayWr;
    for (let f = 0; f < frames; f++) {
      const dryL = outL[f];
      const dryR = outR !== outL ? outR[f] : dryL;
      const wetL = this.delayR[(wr - this.tapL) & mask] * 0.18;
      const wetR = this.delayL[(wr - this.tapR) & mask] * 0.18;
      this.delayL[wr] = dryL + wetL * 0.35;
      this.delayR[wr] = dryR + wetR * 0.35;
      wr = (wr + 1) & mask;
      outL[f] = Math.tanh(dryL + wetL);
      if (outR !== outL) outR[f] = Math.tanh(dryR + wetR);
    }
    this.delayWr = wr;
    return true;
  }
}

registerProcessor("pora-spatial-synth", PoraSpatialSynthProcessor);
