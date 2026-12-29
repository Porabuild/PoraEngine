// Pora Engine — `miniaudio` (MIT-0) Native Lock-Free Procedural & Spatial 3D Audio Engine
// Zero heap allocations on the real-time audio callback; constant-power stereo spatialization;
// supports both live CoreAudio/ALSA/WASAPI hardware output and deterministic headless PCM tests.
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
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PORA_MAX_VOICES 32

enum {
    PORA_SFX_PLASMA_SHOT = 1,
    PORA_SFX_ENEMY_HIT   = 2,
    PORA_SFX_ENEMY_KILL  = 3,
    PORA_SFX_XP_PICKUP   = 4,
    PORA_SFX_HERO_DASH   = 5,
    PORA_SFX_HERO_DAMAGE = 6,
};

typedef struct {
    _Atomic uint32_t active;
    uint32_t kind;
    float time_s;
    float duration_s;
    float phase;
    float phase2;
    float gain_l;
    float gain_r;
    float pitch;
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
} PoraAudioCtx;

static float voice_noise(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return ((float)(x & 0xFFFFu) / 32767.5f) - 1.0f;
}

static void mix_frames(PoraAudioCtx *ctx, float *out_stereo, uint32_t frame_count) {
    memset(out_stereo, 0, (size_t)frame_count * 2u * sizeof(float));
    float dt = 1.0f / (float)(ctx->sample_rate > 0 ? ctx->sample_rate : 48000u);
    const float tau = 6.283185307f;

    for (uint32_t v = 0; v < PORA_MAX_VOICES; v++) {
        if (atomic_load_explicit(&ctx->voices[v].active, memory_order_acquire) != 1u) {
            continue;
        }
        PoraVoice *vc = &ctx->voices[v];
        for (uint32_t f = 0; f < frame_count; f++) {
            float t = vc->time_s;
            if (t >= vc->duration_s) {
                atomic_store_explicit(&vc->active, 0u, memory_order_release);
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
                    float whoosh = voice_noise(&vc->rng) * 0.35f * sinf(u * 3.14159265f);
                    sample = (sinf(vc->phase) * 0.5f + whoosh) * env * 0.48f;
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

            out_stereo[f * 2u + 0u] += sample * vc->gain_l;
            out_stereo[f * 2u + 1u] += sample * vc->gain_r;
            vc->time_s = t + dt;
        }
    }

    // Master soft limiter: guaranteed [-1, +1] finite stereo output
    for (uint32_t i = 0; i < frame_count * 2u; i++) {
        out_stereo[i] = tanhf(out_stereo[i]);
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

void pora_audio_play_spatial(
    uint64_t handle,
    uint32_t kind,
    float x,
    float y,
    float z,
    float gain,
    float pitch
) {
    if (handle == 0 || kind == 0u) return;
    PoraAudioCtx *ctx = (PoraAudioCtx *)(uintptr_t)handle;

    // 3D spatial attenuation + constant-power stereo pan relative to listener yaw
    float dx = x - ctx->listener_x;
    float dy = y - ctx->listener_y;
    float dz = z - ctx->listener_z;
    float dist = sqrtf(dx * dx + dy * dy + dz * dz);
    float atten = 1.0f / (1.0f + 0.085f * dist * dist);
    if (atten < 0.02f) return;

    float cy = cosf(ctx->listener_yaw);
    float sy = sinf(ctx->listener_yaw);
    // Right vector for right-handed Y-up (-Z forward, yaw=0 -> right=+X)
    float local_x = dx * cy + dz * sy;
    float pan = (dist > 0.25f) ? (local_x / (dist + 1.5f)) : 0.0f;
    if (pan < -1.0f) pan = -1.0f;
    if (pan >  1.0f) pan =  1.0f;
    float theta = (pan * 0.5f + 0.5f) * 1.57079632f; // [0, pi/2]
    float g = (gain > 0.0f ? gain : 1.0f) * atten;

    uint32_t slot = atomic_fetch_add_explicit(&ctx->next_slot, 1u, memory_order_relaxed) % PORA_MAX_VOICES;
    // Mark inactive while filling fields, then release-store active=1
    atomic_store_explicit(&ctx->voices[slot].active, 2u, memory_order_release);
    PoraVoice *vc = &ctx->voices[slot];
    vc->kind = kind;
    vc->time_s = 0.0f;
    vc->duration_s = (kind == PORA_SFX_ENEMY_KILL) ? 0.16f
                   : (kind == PORA_SFX_HERO_DASH || kind == PORA_SFX_HERO_DAMAGE) ? 0.14f
                   : (kind == PORA_SFX_XP_PICKUP) ? 0.11f : 0.075f;
    vc->phase = 0.0f;
    vc->phase2 = 0.0f;
    vc->gain_l = g * cosf(theta);
    vc->gain_r = g * sinf(theta);
    vc->pitch = (pitch >= 0.4f && pitch <= 2.5f) ? pitch : 1.0f;
    vc->rng = 0x9E3779B9u ^ (slot * 2654435761u) ^ (kind * 747796405u);
    atomic_store_explicit(&vc->active, 1u, memory_order_release);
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
    for (uint32_t v = 0; v < PORA_MAX_VOICES; v++) {
        if (atomic_load_explicit(&ctx->voices[v].active, memory_order_acquire) == 1u) cnt++;
    }
    return cnt;
}

uint32_t pora_audio_has_hardware_device(uint64_t handle) {
    if (handle == 0) return 0u;
    PoraAudioCtx *ctx = (PoraAudioCtx *)(uintptr_t)handle;
    return ctx->device_started;
}
