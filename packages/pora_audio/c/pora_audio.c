// Pora Engine — `miniaudio` (MIT-0) Native Lock-Free Procedural & Spatial 3D Audio Engine
// Zero heap allocations on the real-time audio callback; constant-power stereo spatialization;
// free-slot-first + quietest/oldest voice stealing (zero horde dropouts); per-voice occlusion LPF;
// 4-line Hadamard FDN stone courtyard reverb; masonry shatter & dark industrial ambient rumble cues.
#define MINIAUDIO_IMPLEMENTATION
#define MA_NO_DECODING
#define MA_NO_ENCODING
#define MA_NO_GENERATION
#define MA_NO_ENGINE
#define MA_NO_NODE_GRAPH
#define MA_NO_RESOURCE_MANAGER
#if defined(__clang__) || defined(__GNUC__)
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wunused-function"
#  pragma GCC diagnostic ignored "-Wunused-parameter"
#  pragma GCC diagnostic ignored "-Wsign-compare"
#endif
#include "miniaudio.h"
#if defined(__clang__) || defined(__GNUC__)
#  pragma GCC diagnostic pop
#endif

#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PORA_MAX_VOICES 32u
#define PORA_FDN_LINES  4u
#define PORA_FDN_MAX_DELAY 4096u

enum {
    PORA_SFX_PLASMA_SHOT     = 1u,
    PORA_SFX_ENEMY_HIT       = 2u,
    PORA_SFX_ENEMY_KILL      = 3u,
    PORA_SFX_XP_PICKUP       = 4u,
    PORA_SFX_HERO_DASH       = 5u,
    PORA_SFX_HERO_DAMAGE     = 6u,
    PORA_SFX_MASONRY_SHATTER = 7u,
    PORA_SFX_AMBIENT_RUMBLE  = 8u,
    PORA_SFX_BASS_IMPACT     = 9u,
};

// Lock-free voice slot state machine:
// 0 = FREE, 1 = ACTIVE (ready for mix), 2 = CLAIMED (writer filling), 3 = MIXING (callback reading)
enum {
    PORA_VOICE_FREE    = 0u,
    PORA_VOICE_ACTIVE  = 1u,
    PORA_VOICE_CLAIMED = 2u,
    PORA_VOICE_MIXING  = 3u,
};

typedef struct {
    _Atomic uint32_t state;
    uint32_t kind;
    uint32_t priority;
    uint64_t spawn_seq;
    float time_s;
    float duration_s;
    float phase;
    float phase2;
    float phase3;
    float gain_l;
    float gain_r;
    float base_gain;
    float pitch;
    float lp_alpha;
    float lp_state;
    float reverb_send;
    uint32_t rng;
} PoraVoice;

typedef struct {
    ma_device device;
    uint32_t device_started;
    uint32_t sample_rate;
    float listener_x;
    float listener_y;
    float listener_z;
    float listener_yaw;
    PoraVoice voices[PORA_MAX_VOICES];
    _Atomic uint32_t next_slot;
    _Atomic uint64_t spawn_counter;
    _Atomic uint32_t voices_stolen;

    // 4-line Hadamard FDN stone courtyard reverb (zero allocations on audio callback)
    float reverb_wet;
    float reverb_decay;
    float reverb_damping;
    uint32_t fdn_len[PORA_FDN_LINES];
    uint32_t fdn_pos[PORA_FDN_LINES];
    float fdn_lp[PORA_FDN_LINES];
    float fdn_buf[PORA_FDN_LINES][PORA_FDN_MAX_DELAY];
} PoraAudioCtx;

static float voice_noise(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return ((float)(x & 0xFFFFu) / 32767.5f) - 1.0f;
}

static float clampf_audio(float v, float lo, float hi) {
    if (!isfinite(v)) return lo;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static void configure_fdn_reverb(
    PoraAudioCtx *ctx,
    float wet_mix,
    float decay,
    float damping,
    float room_scale
) {
    static const float base_ms[PORA_FDN_LINES] = { 19.35f, 27.10f, 35.90f, 47.27f };
    float sr_ms = (float)(ctx->sample_rate > 0u ? ctx->sample_rate : 48000u) * 0.001f;
    float scale = clampf_audio(room_scale, 0.5f, 1.8f);
    ctx->reverb_wet = clampf_audio(wet_mix, 0.0f, 0.85f);
    ctx->reverb_decay = clampf_audio(decay, 0.0f, 0.90f);
    ctx->reverb_damping = clampf_audio(damping, 0.05f, 0.85f);
    for (uint32_t i = 0u; i < PORA_FDN_LINES; i++) {
        uint32_t len = (uint32_t)(base_ms[i] * scale * sr_ms);
        if (len < 64u) len = 64u;
        if (len >= PORA_FDN_MAX_DELAY) len = PORA_FDN_MAX_DELAY - 1u;
        ctx->fdn_len[i] = len;
        if (ctx->fdn_pos[i] >= len) ctx->fdn_pos[i] = 0u;
    }
}

static void mix_frames(PoraAudioCtx *ctx, float *out_stereo, uint32_t frame_count) {
    memset(out_stereo, 0, (size_t)frame_count * 2u * sizeof(float));
    float dt = 1.0f / (float)(ctx->sample_rate > 0u ? ctx->sample_rate : 48000u);
    const float tau = 6.283185307f;
    const float pi = 3.141592654f;

    // Small stack send buffer for FDN stone courtyard reverb (chunked for arbitrary frame_count, zero malloc!)
    uint32_t offset = 0u;
    while (offset < frame_count) {
        uint32_t chunk = frame_count - offset;
        if (chunk > 256u) chunk = 256u;
        float rev_send[256];
        memset(rev_send, 0, (size_t)chunk * sizeof(float));

        for (uint32_t v = 0u; v < PORA_MAX_VOICES; v++) {
            PoraVoice *vc = &ctx->voices[v];
            uint32_t expected = PORA_VOICE_ACTIVE;
            if (!atomic_compare_exchange_strong_explicit(
                    &vc->state, &expected, PORA_VOICE_MIXING,
                    memory_order_acquire, memory_order_relaxed)) {
                continue;
            }

            uint32_t finished = 0u;
            for (uint32_t f = 0u; f < chunk; f++) {
                float t = vc->time_s;
                if (t >= vc->duration_s) {
                    finished = 1u;
                    break;
                }
                float u = t / vc->duration_s;
                float env = (u < 0.06f ? (u / 0.06f) : 1.0f) * (1.0f - u) * (1.0f - u);
                float sample = 0.0f;

                switch (vc->kind) {
                    case PORA_SFX_PLASMA_SHOT: {
                        float freq = (880.0f * (1.0f - u * 0.75f)) * vc->pitch;
                        vc->phase += tau * freq * dt;
                        float s = sinf(vc->phase);
                        sample = (s * 0.7f + (s >= 0.0f ? 0.3f : -0.3f)) * env * 0.38f;
                        break;
                    }
                    case PORA_SFX_ENEMY_HIT: {
                        float freq = (240.0f * (1.0f - u * 0.62f)) * vc->pitch;
                        vc->phase += tau * freq * dt;
                        float nz = voice_noise(&vc->rng) * (1.0f - u) * 0.35f;
                        sample = (sinf(vc->phase) * 0.65f + nz) * env * 0.42f;
                        break;
                    }
                    case PORA_SFX_ENEMY_KILL: {
                        float f1 = (145.0f * (1.0f - u * 0.65f)) * vc->pitch;
                        float f2 = (660.0f * (1.0f + u * 0.15f)) * vc->pitch;
                        vc->phase += tau * f1 * dt;
                        vc->phase2 += tau * f2 * dt;
                        sample = (sinf(vc->phase) * 0.65f + sinf(vc->phase2) * 0.35f * (1.0f - u)) * env * 0.50f;
                        break;
                    }
                    case PORA_SFX_XP_PICKUP: {
                        float freq = (u < 0.45f ? 587.33f : 880.0f) * vc->pitch;
                        vc->phase += tau * freq * dt;
                        sample = sinf(vc->phase) * env * 0.36f;
                        break;
                    }
                    case PORA_SFX_HERO_DASH: {
                        float freq = (180.0f * (1.0f - u * 0.68f)) * vc->pitch;
                        vc->phase += tau * freq * dt;
                        float whoosh = voice_noise(&vc->rng) * 0.35f * sinf(u * pi);
                        sample = (sinf(vc->phase) * 0.5f + whoosh) * env * 0.48f;
                        break;
                    }
                    case PORA_SFX_MASONRY_SHATTER: {
                        // Crisp stone fracture crack + deep boulder impact thump + cascading rubble clatter
                        float f_thump = (108.0f * (1.0f - u * 0.62f)) * vc->pitch;
                        float f_stone = (310.0f * (1.0f - u * 0.45f)) * vc->pitch;
                        vc->phase += tau * f_thump * dt;
                        vc->phase2 += tau * f_stone * dt;
                        float nz = voice_noise(&vc->rng);
                        float crack = nz * expf(-u * 14.0f) * 0.85f;
                        float rubble_mod = 0.5f + 0.5f * sinf(u * 28.0f + sinf(u * 13.0f) * 2.0f);
                        float rubble = nz * rubble_mod * (1.0f - u) * (1.0f - u) * 0.42f;
                        float thump = sinf(vc->phase) * expf(-u * 6.5f) * 0.62f
                                    + sinf(vc->phase2) * expf(-u * 11.0f) * 0.28f;
                        sample = (crack + thump + rubble) * 0.65f;
                        break;
                    }
                    case PORA_SFX_AMBIENT_RUMBLE: {
                        // Dark industrial courtyard sub-drone + wind/forge harmonics + slow swell
                        float f1 = 48.0f * vc->pitch;
                        float f2 = 72.4f * vc->pitch;
                        float f3 = 96.3f * vc->pitch;
                        vc->phase  += tau * f1 * dt;
                        vc->phase2 += tau * f2 * dt;
                        vc->phase3 += tau * f3 * dt;
                        float swell = sinf(u * pi) * (0.72f + 0.28f * sinf(t * 2.15f));
                        float drone = sinf(vc->phase) * 0.52f
                                    + sinf(vc->phase2) * 0.28f
                                    + sinf(vc->phase3) * 0.16f;
                        float wind = voice_noise(&vc->rng) * 0.12f;
                        sample = (drone + wind) * swell * 0.42f;
                        break;
                    }
                    case PORA_SFX_BASS_IMPACT: {
                        // Cinematic shockwave sub-bass punch (82Hz -> 28Hz drop) + chest thump + air burst
                        float f_sub = (28.0f + 54.0f * expf(-u * 9.0f)) * vc->pitch;
                        float f_harm = (64.0f + 80.0f * expf(-u * 12.0f)) * vc->pitch;
                        vc->phase  += tau * f_sub * dt;
                        vc->phase2 += tau * f_harm * dt;
                        float sub_env = (u < 0.025f ? (u / 0.025f) : 1.0f) * expf(-u * 4.8f);
                        float air = voice_noise(&vc->rng) * expf(-u * 16.0f) * 0.35f;
                        sample = (sinf(vc->phase) * 0.78f + sinf(vc->phase2) * 0.28f + air) * sub_env * 0.72f;
                        break;
                    }
                    default: { // PORA_SFX_HERO_DAMAGE
                        float freq = (130.0f * (1.0f - u * 0.58f)) * vc->pitch;
                        vc->phase += tau * freq * dt;
                        float saw = 2.0f * (vc->phase / tau - floorf(vc->phase / tau + 0.5f));
                        sample = (saw * 0.6f + sinf(vc->phase) * 0.4f) * env * 0.55f;
                        break;
                    }
                }

                // Per-voice 1-pole acoustic occlusion low-pass damping
                if (vc->lp_alpha < 0.999f) {
                    vc->lp_state += vc->lp_alpha * (sample - vc->lp_state);
                    sample = vc->lp_state;
                }

                float sl = sample * vc->gain_l;
                float sr = sample * vc->gain_r;
                uint32_t out_i = (offset + f) * 2u;
                out_stereo[out_i + 0u] += sl;
                out_stereo[out_i + 1u] += sr;
                rev_send[f] += (sl + sr) * 0.5f * vc->reverb_send;
                vc->time_s = t + dt;
            }

            atomic_store_explicit(
                &vc->state,
                finished ? PORA_VOICE_FREE : PORA_VOICE_ACTIVE,
                memory_order_release);
        }

        // 4-line Hadamard FDN stone courtyard reverb + master soft limiter
        float g = ctx->reverb_decay;
        float damp = ctx->reverb_damping;
        float keep = 1.0f - damp;
        float wet = ctx->reverb_wet;

        for (uint32_t f = 0u; f < chunk; f++) {
            float dry_l = out_stereo[(offset + f) * 2u + 0u];
            float dry_r = out_stereo[(offset + f) * 2u + 1u];

            if (wet > 0.001f) {
                float s[PORA_FDN_LINES];
                for (uint32_t l = 0u; l < PORA_FDN_LINES; l++) {
                    uint32_t pos = ctx->fdn_pos[l];
                    float d = ctx->fdn_buf[l][pos];
                    ctx->fdn_lp[l] = d * keep + ctx->fdn_lp[l] * damp;
                    s[l] = ctx->fdn_lp[l];
                }
                float h0 = 0.5f * (s[0] + s[1] + s[2] + s[3]);
                float h1 = 0.5f * (s[0] - s[1] + s[2] - s[3]);
                float h2 = 0.5f * (s[0] + s[1] - s[2] - s[3]);
                float h3 = 0.5f * (s[0] - s[1] - s[2] + s[3]);
                float fb[PORA_FDN_LINES] = { h0, h1, h2, h3 };
                float feed = rev_send[f] * 0.35f;

                for (uint32_t l = 0u; l < PORA_FDN_LINES; l++) {
                    uint32_t pos = ctx->fdn_pos[l];
                    ctx->fdn_buf[l][pos] = feed + fb[l] * g;
                    pos++;
                    if (pos >= ctx->fdn_len[l]) pos = 0u;
                    ctx->fdn_pos[l] = pos;
                }

                float wet_l = (s[0] - s[1] + s[2] - s[3]) * 0.35f * wet;
                float wet_r = (s[0] + s[1] - s[2] - s[3]) * 0.35f * wet;
                dry_l += wet_l;
                dry_r += wet_r;
            }

            // Master soft limiter: guaranteed finite [-1, +1] stereo output
            out_stereo[(offset + f) * 2u + 0u] = tanhf(dry_l);
            out_stereo[(offset + f) * 2u + 1u] = tanhf(dry_r);
        }
        offset += chunk;
    }
}

static void pora_ma_data_callback(ma_device *pDevice, void *pOutput, const void *pInput, ma_uint32 frameCount) {
    (void)pInput;
    PoraAudioCtx *ctx = (PoraAudioCtx *)pDevice->pUserData;
    if (!ctx || !pOutput) return;
    mix_frames(ctx, (float *)pOutput, (uint32_t)frameCount);
}

uint64_t pora_audio_create(uint32_t sample_rate, uint32_t headless) {
    PoraAudioCtx *ctx = (PoraAudioCtx *)calloc(1, sizeof(PoraAudioCtx));
    if (!ctx) return 0;
    ctx->sample_rate = sample_rate >= 16000u ? sample_rate : 48000u;
    configure_fdn_reverb(ctx, 0.24f, 0.62f, 0.42f, 1.0f);

    if (headless == 0u) {
        ma_device_config cfg = ma_device_config_init(ma_device_type_playback);
        cfg.playback.format = ma_format_f32;
        cfg.playback.channels = 2;
        cfg.sampleRate = ctx->sample_rate;
        cfg.dataCallback = pora_ma_data_callback;
        cfg.pUserData = ctx;
        if (ma_device_init(NULL, &cfg, &ctx->device) == MA_SUCCESS) {
            if (ma_device_start(&ctx->device) == MA_SUCCESS) {
                ctx->device_started = 1u;
            } else {
                ma_device_uninit(&ctx->device);
            }
        }
    }
    return (uint64_t)(uintptr_t)ctx;
}

void pora_audio_destroy(uint64_t handle) {
    if (handle == 0) return;
    PoraAudioCtx *ctx = (PoraAudioCtx *)(uintptr_t)handle;
    if (ctx->device_started) {
        ma_device_uninit(&ctx->device);
        ctx->device_started = 0u;
    }
    free(ctx);
}

void pora_audio_set_listener(uint64_t handle, float x, float y, float z, float yaw) {
    if (handle == 0) return;
    PoraAudioCtx *ctx = (PoraAudioCtx *)(uintptr_t)handle;
    ctx->listener_x = x;
    ctx->listener_y = y;
    ctx->listener_z = z;
    ctx->listener_yaw = yaw;
}

void pora_audio_set_reverb(
    uint64_t handle,
    float wet_mix,
    float decay,
    float damping,
    float room_scale
) {
    if (handle == 0) return;
    PoraAudioCtx *ctx = (PoraAudioCtx *)(uintptr_t)handle;
    configure_fdn_reverb(ctx, wet_mix, decay, damping, room_scale);
}

static uint32_t sfx_priority(uint32_t kind) {
    switch (kind) {
        case PORA_SFX_HERO_DAMAGE:
        case PORA_SFX_MASONRY_SHATTER:
        case PORA_SFX_AMBIENT_RUMBLE:
        case PORA_SFX_BASS_IMPACT:
            return 2u;
        case PORA_SFX_ENEMY_KILL:
        case PORA_SFX_HERO_DASH:
        case PORA_SFX_PLASMA_SHOT:
            return 1u;
        default:
            return 0u;
    }
}

static float sfx_duration(uint32_t kind) {
    switch (kind) {
        case PORA_SFX_AMBIENT_RUMBLE:  return 2.20f;
        case PORA_SFX_BASS_IMPACT:     return 0.52f;
        case PORA_SFX_MASONRY_SHATTER: return 0.42f;
        case PORA_SFX_ENEMY_KILL:      return 0.16f;
        case PORA_SFX_HERO_DASH:
        case PORA_SFX_HERO_DAMAGE:     return 0.14f;
        case PORA_SFX_XP_PICKUP:       return 0.11f;
        default:                       return 0.075f;
    }
}

// Selects a free voice slot first; only when all 32 voices are active steals the quietest / oldest victim.
static uint32_t acquire_voice_slot(PoraAudioCtx *ctx, float incoming_gain, uint32_t incoming_prio) {
    uint32_t start = atomic_fetch_add_explicit(&ctx->next_slot, 1u, memory_order_relaxed) % PORA_MAX_VOICES;

    // Pass 1: Find any FREE slot first (zero unnecessary stealing!)
    for (uint32_t i = 0u; i < PORA_MAX_VOICES; i++) {
        uint32_t idx = (start + i) % PORA_MAX_VOICES;
        uint32_t expected = PORA_VOICE_FREE;
        if (atomic_compare_exchange_strong_explicit(
                &ctx->voices[idx].state, &expected, PORA_VOICE_CLAIMED,
                memory_order_acq_rel, memory_order_relaxed)) {
            return idx;
        }
    }

    // Pass 2: All voices busy — pick the quietest & oldest active voice as victim
    for (uint32_t attempt = 0u; attempt < 2u; attempt++) {
        uint32_t victim = PORA_MAX_VOICES;
        float worst_score = 1.0e30f;
        uint64_t oldest_seq = UINT64_MAX;

        for (uint32_t i = 0u; i < PORA_MAX_VOICES; i++) {
            uint32_t st = atomic_load_explicit(&ctx->voices[i].state, memory_order_acquire);
            if (st == PORA_VOICE_FREE) {
                uint32_t expected = PORA_VOICE_FREE;
                if (atomic_compare_exchange_strong_explicit(
                        &ctx->voices[i].state, &expected, PORA_VOICE_CLAIMED,
                        memory_order_acq_rel, memory_order_relaxed)) {
                    return i;
                }
                continue;
            }
            if (st != PORA_VOICE_ACTIVE) continue;

            PoraVoice *vc = &ctx->voices[i];
            float dur = vc->duration_s > 1.0e-4f ? vc->duration_s : 0.1f;
            float prog = clampf_audio(vc->time_s / dur, 0.0f, 1.0f);
            float rem = 1.0f - prog;
            // Audibility score: remaining envelope energy + small priority bonus; older voices decay toward 0
            float score = vc->base_gain * (rem * rem) + (float)vc->priority * 0.08f;

            if (score < worst_score - 1.0e-5f ||
                (fabsf(score - worst_score) <= 1.0e-5f && vc->spawn_seq < oldest_seq)) {
                worst_score = score;
                oldest_seq = vc->spawn_seq;
                victim = i;
            }
        }

        if (victim < PORA_MAX_VOICES) {
            // Do not let a whisper-quiet low-priority cue drop a fresh high-energy hero/explosion cue
            float incoming_score = incoming_gain + (float)incoming_prio * 0.08f;
            if (incoming_score + 0.02f < worst_score && incoming_prio == 0u) {
                return PORA_MAX_VOICES;
            }
            uint32_t expected = PORA_VOICE_ACTIVE;
            if (atomic_compare_exchange_strong_explicit(
                    &ctx->voices[victim].state, &expected, PORA_VOICE_CLAIMED,
                    memory_order_acq_rel, memory_order_relaxed)) {
                atomic_fetch_add_explicit(&ctx->voices_stolen, 1u, memory_order_relaxed);
                return victim;
            }
        }
    }

    return PORA_MAX_VOICES;
}

void pora_audio_play_spatial_ex(
    uint64_t handle,
    uint32_t kind,
    float x,
    float y,
    float z,
    float gain,
    float pitch,
    float occlusion,
    float lowpass_hz,
    float reverb_send
) {
    if (handle == 0 || kind == 0u) return;
    PoraAudioCtx *ctx = (PoraAudioCtx *)(uintptr_t)handle;

    // 3D spatial attenuation + constant-power stereo pan relative to listener yaw
    float dx = x - ctx->listener_x;
    float dy = y - ctx->listener_y;
    float dz = z - ctx->listener_z;
    float dist = sqrtf(dx * dx + dy * dy + dz * dz);
    float atten = 1.0f / (1.0f + 0.085f * dist * dist);
    if (kind == PORA_SFX_AMBIENT_RUMBLE) {
        // Courtyard ambient rumble stays audible across the arena with gentle rolloff
        atten = 1.0f / (1.0f + 0.008f * dist * dist);
    }
    if (atten < 0.02f) return;

    float occ = clampf_audio(occlusion, 0.0f, 1.0f);
    float occ_gain = 1.0f - 0.74f * occ;

    float cy = cosf(ctx->listener_yaw);
    float sy = sinf(ctx->listener_yaw);
    // Right vector for right-handed Y-up (-Z forward, yaw=0 -> right=+X)
    float local_x = dx * cy + dz * sy;
    float pan = (dist > 0.25f) ? (local_x / (dist + 1.5f)) : 0.0f;
    pan = clampf_audio(pan, -1.0f, 1.0f);
    float theta = (pan * 0.5f + 0.5f) * 1.57079632f; // [0, pi/2]
    float g = (gain > 0.0f ? gain : 1.0f) * atten * occ_gain;

    uint32_t prio = sfx_priority(kind);
    uint32_t slot = acquire_voice_slot(ctx, g, prio);
    if (slot >= PORA_MAX_VOICES) return;

    float dt = 1.0f / (float)(ctx->sample_rate > 0u ? ctx->sample_rate : 48000u);
    float cutoff = clampf_audio(lowpass_hz, 180.0f, 20000.0f);
    float lp_alpha = 1.0f;
    if (cutoff < 16500.0f) {
        float rc = 1.0f / (6.283185307f * cutoff);
        lp_alpha = clampf_audio(dt / (rc + dt), 0.01f, 1.0f);
    }

    PoraVoice *vc = &ctx->voices[slot];
    vc->kind = kind;
    vc->priority = prio;
    vc->spawn_seq = atomic_fetch_add_explicit(&ctx->spawn_counter, 1u, memory_order_relaxed) + 1u;
    vc->time_s = 0.0f;
    vc->duration_s = sfx_duration(kind);
    vc->phase = 0.0f;
    vc->phase2 = 0.0f;
    vc->phase3 = 0.0f;
    vc->gain_l = g * cosf(theta);
    vc->gain_r = g * sinf(theta);
    vc->base_gain = g;
    vc->pitch = (pitch >= 0.4f && pitch <= 2.5f) ? pitch : 1.0f;
    vc->lp_alpha = lp_alpha;
    vc->lp_state = 0.0f;
    vc->reverb_send = clampf_audio(reverb_send, 0.0f, 1.0f);
    vc->rng = 0x9E3779B9u ^ (slot * 2654435761u) ^ (kind * 747796405u) ^ (uint32_t)vc->spawn_seq;
    atomic_store_explicit(&vc->state, PORA_VOICE_ACTIVE, memory_order_release);
}

void pora_audio_play_spatial(
    uint64_t handle,
    uint32_t kind,
    float x,
    float y,
    float z,
    float gain,
    float pitch
) {
    pora_audio_play_spatial_ex(handle, kind, x, y, z, gain, pitch, 0.0f, 18000.0f, 0.24f);
}

uint32_t pora_audio_render_pcm(uint64_t handle, float *out_stereo, size_t float_count) {
    if (handle == 0 || !out_stereo || float_count < 2u) return 0u;
    PoraAudioCtx *ctx = (PoraAudioCtx *)(uintptr_t)handle;
    uint32_t frames = (uint32_t)(float_count / 2u);
    mix_frames(ctx, out_stereo, frames);
    return frames;
}

uint32_t pora_audio_active_voices(uint64_t handle) {
    if (handle == 0) return 0u;
    PoraAudioCtx *ctx = (PoraAudioCtx *)(uintptr_t)handle;
    uint32_t cnt = 0u;
    for (uint32_t v = 0u; v < PORA_MAX_VOICES; v++) {
        uint32_t st = atomic_load_explicit(&ctx->voices[v].state, memory_order_acquire);
        if (st == PORA_VOICE_ACTIVE || st == PORA_VOICE_MIXING) cnt++;
    }
    return cnt;
}

uint32_t pora_audio_voices_stolen(uint64_t handle) {
    if (handle == 0) return 0u;
    PoraAudioCtx *ctx = (PoraAudioCtx *)(uintptr_t)handle;
    return atomic_load_explicit(&ctx->voices_stolen, memory_order_relaxed);
}

uint32_t pora_audio_has_hardware_device(uint64_t handle) {
    if (handle == 0) return 0u;
    PoraAudioCtx *ctx = (PoraAudioCtx *)(uintptr_t)handle;
    return ctx->device_started;
}
