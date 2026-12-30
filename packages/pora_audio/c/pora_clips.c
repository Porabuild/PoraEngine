// Plays clips of samples that a game made itself: many short sounds and one looping tune. The game thread hands over
// clips and starts voices; the audio thread mixes and never waits or allocates.
#define MA_NO_DECODING
#define MA_NO_ENCODING
#define MA_NO_GENERATION
#define MA_NO_ENGINE
#define MA_NO_NODE_GRAPH
#define MA_NO_RESOURCE_MANAGER
#include "miniaudio.h"

#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CLIP_RATE 44100u
#define MAX_CLIPS 1024u
#define MAX_VOICES 48u
#define NO_CLIP UINT32_MAX

typedef struct { float *pcm; size_t len; } Clip;
// The game thread fills a free voice and sets `busy`; the audio thread clears it at the end of the clip
typedef struct { _Atomic bool busy; const Clip *clip; size_t at; float left, right; } Voice;

typedef struct {
    ma_device device;
    bool has_device;
    Clip clips[MAX_CLIPS];
    uint32_t clip_count;
    Voice voices[MAX_VOICES];
    _Atomic uint32_t music;
    _Atomic float music_volume;
    // Audio thread only
    uint32_t music_now;
    size_t music_at;
    float music_level;
} Player;

// Equal power, so a sound is as loud at the side as in the middle; the middle keeps full level
static void sides(float volume, float pan, float *left, float *right) {
    float a = (pan + 1.0f) * 0.78539816f;
    *left = volume * cosf(a) * 1.41421356f;
    *right = volume * sinf(a) * 1.41421356f;
}

static void mix(Player *p, float *out, uint32_t frames) {
    memset(out, 0, (size_t)frames * 2u * sizeof(float));
    for (uint32_t v = 0; v < MAX_VOICES; v++) {
        Voice *o = &p->voices[v];
        if (!atomic_load_explicit(&o->busy, memory_order_acquire)) continue;
        size_t left = o->clip->len - o->at, n = left < frames ? left : frames;
        const float *src = o->clip->pcm + o->at;
        for (size_t i = 0; i < n; i++) { out[i * 2u] += src[i] * o->left; out[i * 2u + 1u] += src[i] * o->right; }
        o->at += n;
        if (o->at >= o->clip->len) atomic_store_explicit(&o->busy, false, memory_order_release);
    }

    uint32_t want = atomic_load_explicit(&p->music, memory_order_acquire);
    float volume = atomic_load_explicit(&p->music_volume, memory_order_relaxed);
    const float glide = 1.0f / (0.05f * (float)CLIP_RATE);
    for (uint32_t i = 0; i < frames; i++) {
        // A tune fades out before another one starts
        float goal = want == p->music_now && want != NO_CLIP ? volume : 0.0f;
        if (p->music_level < goal) p->music_level = fminf(goal, p->music_level + glide);
        else if (p->music_level > goal) p->music_level = fmaxf(goal, p->music_level - glide);
        if (want != p->music_now && p->music_level <= 0.0f) { p->music_now = want; p->music_at = 0u; }
        if (p->music_now == NO_CLIP) continue;
        const Clip *c = &p->clips[p->music_now];
        if (c->len == 0u) continue;
        float s = c->pcm[p->music_at] * p->music_level;
        out[i * 2u] += s; out[i * 2u + 1u] += s;
        if (++p->music_at >= c->len) p->music_at = 0u;
    }
    // Many sounds at once get squeezed instead of cut off
    for (size_t i = 0; i < (size_t)frames * 2u; i++) {
        float a = fabsf(out[i]);
        if (a > 0.7f) out[i] = copysignf(0.7f + 0.3f * tanhf((a - 0.7f) / 0.3f), out[i]);
    }
}

static void on_audio(ma_device *device, void *out, const void *in, ma_uint32 frames) {
    (void)in;
    mix((Player *)device->pUserData, (float *)out, frames);
}

// Returns 0 when there is no memory. Without a sound card the player still works, silently.
uint64_t pora_audio_clips_open(uint32_t with_device) {
    Player *p = calloc(1, sizeof(Player));
    if (!p) return 0u;
    atomic_store(&p->music, NO_CLIP);
    p->music_now = NO_CLIP;
    if (with_device) {
        ma_device_config cfg = ma_device_config_init(ma_device_type_playback);
        cfg.playback.format = ma_format_f32;
        cfg.playback.channels = 2;
        cfg.sampleRate = CLIP_RATE;
        cfg.dataCallback = on_audio;
        cfg.pUserData = p;
        if (ma_device_init(NULL, &cfg, &p->device) == MA_SUCCESS) {
            if (ma_device_start(&p->device) == MA_SUCCESS) p->has_device = true;
            else ma_device_uninit(&p->device);
        }
    }
    return (uint64_t)(uintptr_t)p;
}

void pora_audio_clips_close(uint64_t handle) {
    Player *p = (Player *)(uintptr_t)handle;
    if (!p) return;
    if (p->has_device) ma_device_uninit(&p->device);
    for (uint32_t i = 0; i < p->clip_count; i++) free(p->clips[i].pcm);
    free(p);
}

uint32_t pora_audio_clips_has_device(uint64_t handle) { return handle && ((Player *)(uintptr_t)handle)->has_device ? 1u : 0u; }

// Clips are numbered in the order they are added and live as long as the player.
int32_t pora_audio_clips_add(uint64_t handle, const float *pcm, size_t len) {
    Player *p = (Player *)(uintptr_t)handle;
    if (!p || p->clip_count >= MAX_CLIPS || (len > 0u && !pcm)) return -1;
    Clip c = { malloc((len > 0u ? len : 1u) * sizeof(float)), len };
    if (!c.pcm) return -1;
    if (len > 0u) memcpy(c.pcm, pcm, len * sizeof(float));
    p->clips[p->clip_count] = c;
    return (int32_t)p->clip_count++;
}

// Returns 1 when the sound started, 0 when all voices are busy.
uint32_t pora_audio_clips_play(uint64_t handle, uint32_t clip, float volume, float pan) {
    Player *p = (Player *)(uintptr_t)handle;
    if (!p || clip >= p->clip_count || p->clips[clip].len == 0u) return 0u;
    for (uint32_t v = 0; v < MAX_VOICES; v++) {
        Voice *o = &p->voices[v];
        if (atomic_load_explicit(&o->busy, memory_order_acquire)) continue;
        o->clip = &p->clips[clip];
        o->at = 0u;
        sides(volume, pan, &o->left, &o->right);
        atomic_store_explicit(&o->busy, true, memory_order_release);
        return 1u;
    }
    return 0u;
}

// `clip` out of range stops the tune.
void pora_audio_clips_music(uint64_t handle, uint32_t clip, float volume) {
    Player *p = (Player *)(uintptr_t)handle;
    if (!p) return;
    atomic_store_explicit(&p->music_volume, volume, memory_order_relaxed);
    atomic_store_explicit(&p->music, clip < p->clip_count ? clip : NO_CLIP, memory_order_release);
}

// Mixes the next stereo frames into `out`. Only for a player without a device.
uint32_t pora_audio_clips_render(uint64_t handle, float *out, size_t len) {
    Player *p = (Player *)(uintptr_t)handle;
    if (!p || p->has_device || !out) return 0u;
    mix(p, out, (uint32_t)(len / 2u));
    return (uint32_t)(len / 2u);
}
