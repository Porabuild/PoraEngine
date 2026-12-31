// Plays the clips a game made: many short sounds and one looping tune, mixed as in `packages/pora_audio/c/pora_clips.c`.
const CLIP_RATE = 44100, MAX_VOICES = 48, NO_CLIP = 0xffffffff;
const READ_HEARD = 9, READ_CLIP_LENGTHS = 10, READ_CLIP = 1024;

/** Full level up to 0.7, then squeezed, so many sounds at once never crackle. Takes input up to 4 times full level. */
function limiterCurve() {
  const curve = new Float32Array(8193);
  for (let i = 0; i < curve.length; i++) {
    const x = (i / 4096 - 1) * 4, a = Math.abs(x);
    curve[i] = a > 0.7 ? Math.sign(x) * (0.7 + 0.3 * Math.tanh((a - 0.7) / 0.3)) : x;
  }
  return curve;
}

/** Silent until the first key or click, because browsers allow sound only then. */
export function createSound(game) {
  let ctx = null, out = null, meter = null, music = null, musicClip = NO_CLIP, musicVolume = 0, voices = 0, started = 0;
  const clips = [];

  function wake() {
    if (!ctx) {
      ctx = new AudioContext();
      out = new GainNode(ctx, { gain: 0.25 });
      meter = new AnalyserNode(ctx, { fftSize: 32768 });
      out.connect(new WaveShaperNode(ctx, { curve: limiterCurve() })).connect(meter).connect(ctx.destination);
    }
    if (ctx.state !== "running" && !document.hidden) ctx.resume().catch(() => {});
  }
  addEventListener("keydown", wake);
  addEventListener("mousedown", wake);
  document.addEventListener("visibilitychange", () => { if (ctx) (document.hidden ? ctx.suspend() : ctx.resume()).catch(() => {}); });

  function buffer(clip) {
    if (!clips[clip]) {
      const length = game.read(READ_CLIP_LENGTHS, 256)[clip];
      if (!length) return null;
      clips[clip] = new AudioBuffer({ length, numberOfChannels: 1, sampleRate: CLIP_RATE });
      clips[clip].copyToChannel(new Float32Array(game.read(READ_CLIP + clip, length).buffer), 0);
    }
    return clips[clip];
  }

  function start(clip, volume, pan) {
    const b = voices < MAX_VOICES && buffer(clip);
    if (!b) return;
    const source = new AudioBufferSourceNode(ctx, { buffer: b });
    // The panner plays the middle at 0.71 of the level; the game's volumes mean full level there
    source.connect(new GainNode(ctx, { gain: volume * Math.SQRT2 })).connect(new StereoPannerNode(ctx, { pan })).connect(out);
    voices++;
    source.onended = () => { voices--; };
    source.start();
    started++;
  }

  function playMusic(clip, volume) {
    const now = ctx.currentTime;
    if (clip !== musicClip) {
      if (music) { music.gain.gain.setTargetAtTime(0, now, 0.02); music.source.stop(now + 0.15); music = null; }
      musicClip = clip;
      const b = clip === NO_CLIP ? null : buffer(clip);
      if (b) {
        const source = new AudioBufferSourceNode(ctx, { buffer: b, loop: true }), gain = new GainNode(ctx, { gain: 0 });
        source.connect(gain).connect(out);
        source.start(now + (musicVolume > 0 ? 0.1 : 0));
        music = { source, gain };
        musicVolume = 0;
      }
    }
    if (music && volume !== musicVolume) { music.gain.gain.setTargetAtTime(volume, now, 0.02); musicVolume = volume; }
  }

  return {
    /** Call once after each frame of the game. */
    frame() {
      if (ctx?.state !== "running") return;
      const words = game.read(READ_HEARD, 4096), f = new Float32Array(words.buffer);
      if (words.length < 3) return;
      playMusic(words[1], f[2]);
      for (let i = 3; i < words.length; i += 3) start(words[i], f[i + 1], f[i + 2]);
    },
    /** For tests: sounds started so far, whether a tune plays and the peak of the last 0.7 seconds. */
    status() {
      if (!meter) return { started, music: false, peak: 0 };
      const wave = new Float32Array(meter.fftSize);
      meter.getFloatTimeDomainData(wave);
      return { started, music: music !== null, peak: wave.reduce((m, v) => Math.max(m, Math.abs(v)), 0) };
    },
  };
}
