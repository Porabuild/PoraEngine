// Ray traced lighting of new games (`shaders/scene_traced.slang`): the numbers, the data that its programs read and which
// glowing things rays aim at, the same on every system. A copy lies in `pora_metal/mac` and in `pora_dx12/win`;
// `scripts/verify_all.sh` compares them. `PoraRayThing` is the instance type of the renderer that includes this.
#ifndef PORA_RAYS_H
#define PORA_RAYS_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>

#define PORA_RAY_PROBES        (2u * 32u * 12u * 32u) // both grids of `PROBES` in the shader
#define PORA_RAY_RENEWALS      16u               // `RENEWALS` in the shader
#define PORA_RAY_PROBE_BYTES   96u
#define PORA_RAY_NOISE         64u               // `NOISE_BAKED` in the shader
#define PORA_RAY_EMITTERS      16u
#define PORA_RAY_ACTORS        64u
// What the first picture collects before it is shown, so that a single picture is as smooth as a running game
#define PORA_RAY_FIRST_ROUNDS  48u
// The same after a window changed its size, while a hand may still be pulling at it
#define PORA_RAY_RESIZE_ROUNDS 4u
#define PORA_RAY_FIRST_PROBES  24u
// A posed character gets a new tree instead of an adjusted one this often, one character in a picture
#define PORA_RAY_REBUILD_EVERY 32u
// Each step looks twice as far as the one before; an even number, so that the result ends in the second picture
#define PORA_RAY_SMOOTH_STEPS  2u

typedef struct { uint32_t turn[4]; int32_t corner[2][4]; } PoraRayParams;
typedef struct { float pos_radius[4], light[4]; } PoraRayEmitter;
typedef struct { uint32_t instance, add, kind, first_index; } PoraRayInstance;

static inline bool pora_ray_skinned(const PoraRayThing *i) {
    return i->metal_emit_flash[3] >= 4096.0f && (((uint32_t)llroundf(i->metal_emit_flash[3]) >> 12u) & 0xFFFu) != 0u;
}
static inline bool pora_ray_shines(const PoraRayThing *i) { return i->metal_emit_flash[1] > 0.0f && i->albedo_rough[3] < 15.0f && !pora_ray_skinned(i); }

// Glowing things that rays aim at: the ones that give most light to what is looked at. Returns how many.
static inline uint32_t pora_ray_choose_emitters(const PoraRayThing *things, uint32_t total, const float middle[4], uint32_t chosen[PORA_RAY_EMITTERS], PoraRayEmitter out[PORA_RAY_EMITTERS]) {
    float weight[PORA_RAY_EMITTERS] = { 0.0f };
    uint32_t count = 0u;
    for (uint32_t i = 0; i < total; i++) {
        const PoraRayThing *n = &things[i];
        if (!pora_ray_shines(n)) continue;
        float dx = n->pos_yaw[0] - middle[0], dy = n->pos_yaw[1] - middle[1], dz = n->pos_yaw[2] - middle[2];
        float s = n->scale_mesh[0] + n->scale_mesh[1] + n->scale_mesh[2], c = n->albedo_rough[0] + n->albedo_rough[1] + n->albedo_rough[2];
        float w = c * n->metal_emit_flash[1] * s * s / (4.0f + dx * dx + dy * dy + dz * dz);
        uint32_t at = count;
        if (count == PORA_RAY_EMITTERS) {
            if (w <= weight[count - 1u]) continue;
            at = count - 1u;
        } else count++;
        while (at > 0u && weight[at - 1u] < w) { weight[at] = weight[at - 1u]; chosen[at] = chosen[at - 1u]; at--; }
        weight[at] = w;
        chosen[at] = i;
    }
    for (uint32_t k = 0; k < count; k++) {
        const PoraRayThing *i = &things[chosen[k]];
        float x = i->scale_mesh[0], y = i->scale_mesh[1], z = i->scale_mesh[2], glow = i->metal_emit_flash[1];
        // `emitter_radius` in the shader
        float radius = fabsf(i->scale_mesh[3] - 40.0f) < 0.5f ? sqrtf((x * y + y * z + z * x) * 0.5f / 3.14159265f) : (x + y + z) / 6.0f;
        out[k] = (PoraRayEmitter){ { i->pos_yaw[0], i->pos_yaw[1], i->pos_yaw[2], radius }, { i->albedo_rough[0] * glow, i->albedo_rough[1] * glow, i->albedo_rough[2] * glow, 0.0f } };
    }
    return count;
}

#endif
