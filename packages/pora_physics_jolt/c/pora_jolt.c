// Pora Engine — Jolt Physics (`joltc`, MIT) C23 Native Backend Shim
// Compiled with CROSS_PLATFORM_DETERMINISTIC=ON for bit-consistent rigid-body, CCD,
// destructible masonry fracture chunks, radial explosion impulses, and settled-debris sleep.
#include "joltc.h"
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(JPH_BodyID) == sizeof(uint32_t), "JPH_BodyID must be 32-bit");

enum {
    PORA_LAYER_STATIC = 0,
    PORA_LAYER_MOVING = 1,
    PORA_NUM_LAYERS = 2,
};

typedef struct {
    float x;
    float y;
    float z;
    float pad;
} PoraJoltVec3;

typedef struct {
    float x;
    float y;
    float z;
    float w;
} PoraJoltQuat;

typedef struct {
    float px;
    float py;
    float pz;
    float qx;
    float qy;
    float qz;
    float qw;
    uint32_t active;
} PoraJoltBodyState;

typedef struct {
    uint32_t hit;
    uint32_t body_id;
    float distance;
    float px;
    float py;
    float pz;
    float nx;
    float ny;
    float nz;
    float pad;
} PoraJoltRayHit;

typedef struct {
    JPH_TempAllocator *temp_alloc;
    JPH_JobSystem *job_system;
    JPH_ObjectLayerPairFilter *obj_filter;
    JPH_BroadPhaseLayerInterface *bp_interface;
    JPH_ObjectVsBroadPhaseLayerFilter *obj_vs_bp;
    JPH_PhysicsSystem *system;
    JPH_BodyInterface *body_if;
    JPH_BodyID floor_id;
    float floor_y;
    uint32_t has_floor;
    uint32_t dirty_broadphase;
} PoraJoltWorld;

static _Atomic int32_t g_jolt_init_state = 0;

static void pora_jolt_ensure_init(void) {
    int32_t expected = 0;
    if (atomic_compare_exchange_strong(&g_jolt_init_state, &expected, 1)) {
        JPH_RegisterDefaultAllocator();
        JPH_CreateFactory();
        JPH_RegisterTypes();
        atomic_store(&g_jolt_init_state, 2);
    } else {
        while (atomic_load(&g_jolt_init_state) != 2) {
        }
    }
}

static uint64_t pora_splitmix64(uint64_t *state) {
    *state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = *state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float pora_rng_range(uint64_t *state, float lo, float hi) {
    uint32_t bits = (uint32_t)(pora_splitmix64(state) >> 40);
    float u = (float)bits * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

static float pora_clampf(float v, float lo, float hi) {
    if (!isfinite(v)) return lo;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

uint64_t pora_jolt_world_create(float gravity_y, float floor_y, uint32_t max_bodies) {
    pora_jolt_ensure_init();
    PoraJoltWorld *w = (PoraJoltWorld *)calloc(1, sizeof(PoraJoltWorld));
    if (!w) return 0;

    w->temp_alloc = JPH_TempAllocator_CreateDefault();
    JobSystemThreadPoolConfig job_cfg = {
        .maxJobs = 1024,
        .maxBarriers = 8,
        .numThreads = 2,
    };
    w->job_system = JPH_JobSystemThreadPool_Create(&job_cfg);

    w->obj_filter = JPH_ObjectLayerPairFilterTable_Create(PORA_NUM_LAYERS);
    JPH_ObjectLayerPairFilterTable_EnableCollision(w->obj_filter, PORA_LAYER_STATIC, PORA_LAYER_MOVING);
    JPH_ObjectLayerPairFilterTable_EnableCollision(w->obj_filter, PORA_LAYER_MOVING, PORA_LAYER_STATIC);
    JPH_ObjectLayerPairFilterTable_EnableCollision(w->obj_filter, PORA_LAYER_MOVING, PORA_LAYER_MOVING);

    w->bp_interface = JPH_BroadPhaseLayerInterfaceTable_Create(PORA_NUM_LAYERS, PORA_NUM_LAYERS);
    JPH_BroadPhaseLayerInterfaceTable_MapObjectToBroadPhaseLayer(w->bp_interface, PORA_LAYER_STATIC, 0);
    JPH_BroadPhaseLayerInterfaceTable_MapObjectToBroadPhaseLayer(w->bp_interface, PORA_LAYER_MOVING, 1);

    w->obj_vs_bp = JPH_ObjectVsBroadPhaseLayerFilterTable_Create(
        w->bp_interface, PORA_NUM_LAYERS, w->obj_filter, PORA_NUM_LAYERS);

    uint32_t mb = max_bodies < 256u ? 256u : max_bodies;
    JPH_PhysicsSystemSettings settings;
    memset(&settings, 0, sizeof(settings));
    settings.maxBodies = mb;
    settings.numBodyMutexes = 0;
    settings.maxBodyPairs = mb * 4u;
    settings.maxContactConstraints = mb * 2u;
    settings.broadPhaseLayerInterface = w->bp_interface;
    settings.objectLayerPairFilter = w->obj_filter;
    settings.objectVsBroadPhaseLayerFilter = w->obj_vs_bp;

    w->system = JPH_PhysicsSystem_Create(&settings);
    if (!w->system) {
        JPH_ObjectVsBroadPhaseLayerFilter_Destroy(w->obj_vs_bp);
        JPH_BroadPhaseLayerInterface_Destroy(w->bp_interface);
        JPH_ObjectLayerPairFilter_Destroy(w->obj_filter);
        JPH_JobSystem_Destroy(w->job_system);
        JPH_TempAllocator_Destroy(w->temp_alloc);
        free(w);
        return 0;
    }
    w->body_if = JPH_PhysicsSystem_GetBodyInterface(w->system);

    JPH_Vec3 grav = { 0.0f, gravity_y, 0.0f };
    JPH_PhysicsSystem_SetGravity(w->system, &grav);

    // Infinite-like arena ground slab centered at y = floor_y - 1.0 (top surface at y = floor_y)
    JPH_Vec3 floor_half = { 250.0f, 1.0f, 250.0f };
    JPH_BoxShape *floor_shape = JPH_BoxShape_Create(&floor_half, JPH_DEFAULT_CONVEX_RADIUS);
    JPH_RVec3 floor_pos = { 0.0f, floor_y - 1.0f, 0.0f };
    JPH_BodyCreationSettings *floor_cfg = JPH_BodyCreationSettings_Create3(
        (const JPH_Shape *)floor_shape,
        &floor_pos,
        NULL,
        JPH_MotionType_Static,
        PORA_LAYER_STATIC);
    JPH_BodyCreationSettings_SetFriction(floor_cfg, 0.60f);
    JPH_BodyCreationSettings_SetRestitution(floor_cfg, 0.40f);
    w->floor_id = JPH_BodyInterface_CreateAndAddBody(w->body_if, floor_cfg, JPH_Activation_DontActivate);
    JPH_BodyCreationSettings_Destroy(floor_cfg);
    JPH_Shape_Destroy((JPH_Shape *)floor_shape);
    w->floor_y = floor_y;
    w->has_floor = 1;
    w->dirty_broadphase = 1;

    return (uint64_t)(uintptr_t)w;
}

void pora_jolt_world_destroy(uint64_t handle) {
    if (handle == 0) return;
    PoraJoltWorld *w = (PoraJoltWorld *)(uintptr_t)handle;

    uint32_t n = JPH_PhysicsSystem_GetNumBodies(w->system);
    if (n > 0) {
        JPH_BodyID *ids = (JPH_BodyID *)malloc((size_t)n * sizeof(JPH_BodyID));
        if (ids) {
            JPH_PhysicsSystem_GetBodies(w->system, ids, n);
            for (uint32_t i = 0; i < n; i++) {
                JPH_BodyInterface_RemoveAndDestroyBody(w->body_if, ids[i]);
            }
            free(ids);
        }
    }

    JPH_PhysicsSystem_Destroy(w->system);
    JPH_ObjectVsBroadPhaseLayerFilter_Destroy(w->obj_vs_bp);
    JPH_BroadPhaseLayerInterface_Destroy(w->bp_interface);
    JPH_ObjectLayerPairFilter_Destroy(w->obj_filter);
    JPH_JobSystem_Destroy(w->job_system);
    JPH_TempAllocator_Destroy(w->temp_alloc);
    free(w);
}

uint32_t pora_jolt_add_body(
    uint64_t handle,
    uint32_t kind,       // 0=Static, 1=Dynamic, 2=Kinematic
    uint32_t shape_kind, // 0=Sphere(p0=r), 1=Capsule(p0=r,p1=hh), 2=Box(p0=hx,p1=hy,p2=hz)
    float p0,
    float p1,
    float p2,
    float x,
    float y,
    float z,
    float mass,
    float restitution,
    uint32_t ccd_enabled
) {
    if (handle == 0) return 0xFFFFFFFFu;
    PoraJoltWorld *w = (PoraJoltWorld *)(uintptr_t)handle;

    JPH_Shape *shape = NULL;
    if (shape_kind == 0u) {
        float r = p0 < 0.02f ? 0.02f : p0;
        shape = (JPH_Shape *)JPH_SphereShape_Create(r);
    } else if (shape_kind == 1u) {
        float r = p0 < 0.02f ? 0.02f : p0;
        float hh = p1 < 0.02f ? 0.02f : p1;
        shape = (JPH_Shape *)JPH_CapsuleShape_Create(hh, r);
    } else {
        JPH_Vec3 he = {
            p0 < 0.02f ? 0.02f : p0,
            p1 < 0.02f ? 0.02f : p1,
            p2 < 0.02f ? 0.02f : p2,
        };
        float min_e = he.x < he.y ? he.x : he.y;
        if (he.z < min_e) min_e = he.z;
        float convex_r = min_e < JPH_DEFAULT_CONVEX_RADIUS ? min_e * 0.25f : JPH_DEFAULT_CONVEX_RADIUS;
        shape = (JPH_Shape *)JPH_BoxShape_Create(&he, convex_r);
    }
    if (!shape) return 0xFFFFFFFFu;

    JPH_MotionType mt = JPH_MotionType_Static;
    JPH_ObjectLayer layer = PORA_LAYER_STATIC;
    JPH_Activation act = JPH_Activation_DontActivate;
    if (kind == 1u) {
        mt = JPH_MotionType_Dynamic;
        layer = PORA_LAYER_MOVING;
        act = JPH_Activation_Activate;
    } else if (kind == 2u) {
        mt = JPH_MotionType_Kinematic;
        layer = PORA_LAYER_MOVING;
        act = JPH_Activation_Activate;
    }

    JPH_RVec3 pos = { x, y, z };
    JPH_BodyCreationSettings *cfg = JPH_BodyCreationSettings_Create3(shape, &pos, NULL, mt, layer);
    JPH_BodyCreationSettings_SetFriction(cfg, 0.45f);
    JPH_BodyCreationSettings_SetRestitution(cfg, restitution);
    if (ccd_enabled != 0u && kind == 1u) {
        JPH_BodyCreationSettings_SetMotionQuality(cfg, JPH_MotionQuality_LinearCast);
    }
    if (kind == 1u && mass > 1.0e-5f) {
        JPH_MassProperties mp;
        memset(&mp, 0, sizeof(mp));
        mp.mass = mass;
        JPH_BodyCreationSettings_SetOverrideMassProperties(cfg, JPH_OverrideMassProperties_CalculateInertia);
        JPH_BodyCreationSettings_SetMassPropertiesOverride(cfg, &mp);
    }

    JPH_BodyID id = JPH_BodyInterface_CreateAndAddBody(w->body_if, cfg, act);
    JPH_BodyCreationSettings_Destroy(cfg);
    JPH_Shape_Destroy(shape);
    w->dirty_broadphase = 1;
    return (uint32_t)id;
}

void pora_jolt_remove_body(uint64_t handle, uint32_t body_id) {
    if (handle == 0 || body_id == 0xFFFFFFFFu) return;
    PoraJoltWorld *w = (PoraJoltWorld *)(uintptr_t)handle;
    JPH_BodyID bid = (JPH_BodyID)body_id;
    if (JPH_BodyInterface_IsAdded(w->body_if, bid)) {
        JPH_BodyInterface_RemoveAndDestroyBody(w->body_if, bid);
        w->dirty_broadphase = 1;
    }
}

uint32_t pora_jolt_add_debris_chunk(
    uint64_t handle,
    float hx,
    float hy,
    float hz,
    float x,
    float y,
    float z,
    float mass,
    float friction,
    float restitution,
    float lin_damp,
    float ang_damp
) {
    if (handle == 0) return 0xFFFFFFFFu;
    PoraJoltWorld *w = (PoraJoltWorld *)(uintptr_t)handle;

    JPH_Vec3 he = {
        pora_clampf(hx, 0.04f, 4.0f),
        pora_clampf(hy, 0.04f, 4.0f),
        pora_clampf(hz, 0.04f, 4.0f),
    };
    float min_e = he.x < he.y ? he.x : he.y;
    if (he.z < min_e) min_e = he.z;
    float convex_r = min_e < JPH_DEFAULT_CONVEX_RADIUS ? min_e * 0.25f : JPH_DEFAULT_CONVEX_RADIUS;
    JPH_Shape *shape = (JPH_Shape *)JPH_BoxShape_Create(&he, convex_r);
    if (!shape) return 0xFFFFFFFFu;

    JPH_RVec3 pos = { x, y, z };
    JPH_BodyCreationSettings *cfg = JPH_BodyCreationSettings_Create3(
        shape, &pos, NULL, JPH_MotionType_Dynamic, PORA_LAYER_MOVING);
    JPH_BodyCreationSettings_SetFriction(cfg, pora_clampf(friction, 0.05f, 1.5f));
    JPH_BodyCreationSettings_SetRestitution(cfg, pora_clampf(restitution, 0.0f, 0.9f));
    JPH_BodyCreationSettings_SetLinearDamping(cfg, pora_clampf(lin_damp, 0.0f, 2.0f));
    JPH_BodyCreationSettings_SetAngularDamping(cfg, pora_clampf(ang_damp, 0.0f, 3.0f));
    JPH_BodyCreationSettings_SetAllowSleeping(cfg, true);
    JPH_BodyCreationSettings_SetMaxLinearVelocity(cfg, 40.0f);
    JPH_BodyCreationSettings_SetMaxAngularVelocity(cfg, 20.0f);

    float m = pora_clampf(mass, 0.25f, 50.0f);
    JPH_MassProperties mp;
    memset(&mp, 0, sizeof(mp));
    mp.mass = m;
    JPH_BodyCreationSettings_SetOverrideMassProperties(cfg, JPH_OverrideMassProperties_CalculateInertia);
    JPH_BodyCreationSettings_SetMassPropertiesOverride(cfg, &mp);

    JPH_BodyID id = JPH_BodyInterface_CreateAndAddBody(w->body_if, cfg, JPH_Activation_Activate);
    JPH_BodyCreationSettings_Destroy(cfg);
    JPH_Shape_Destroy(shape);
    w->dirty_broadphase = 1;
    return (uint32_t)id;
}

uint32_t pora_jolt_fracture_box(
    uint64_t handle,
    uint32_t source_body_id,
    float cx,
    float cy,
    float cz,
    float hx,
    float hy,
    float hz,
    uint32_t nx,
    uint32_t ny,
    uint32_t nz,
    float blast_ox,
    float blast_oy,
    float blast_oz,
    float blast_impulse,
    float upward_bias,
    uint64_t seed,
    uint32_t *out_ids,
    size_t out_cap
) {
    if (handle == 0 || !out_ids || out_cap == 0u) return 0u;
    PoraJoltWorld *w = (PoraJoltWorld *)(uintptr_t)handle;

    if (source_body_id != 0xFFFFFFFFu && JPH_BodyInterface_IsAdded(w->body_if, (JPH_BodyID)source_body_id)) {
        JPH_BodyInterface_RemoveAndDestroyBody(w->body_if, (JPH_BodyID)source_body_id);
        w->dirty_broadphase = 1;
    }

    uint32_t gx = nx < 1u ? 1u : (nx > 4u ? 4u : nx);
    uint32_t gy = ny < 1u ? 1u : (ny > 4u ? 4u : ny);
    uint32_t gz = nz < 1u ? 1u : (nz > 4u ? 4u : nz);
    float safe_hx = pora_clampf(hx, 0.1f, 10.0f);
    float safe_hy = pora_clampf(hy, 0.1f, 10.0f);
    float safe_hz = pora_clampf(hz, 0.1f, 10.0f);
    float safe_imp = pora_clampf(blast_impulse, 0.0f, 80.0f);
    float safe_up = pora_clampf(upward_bias, 0.0f, 16.0f);

    float cell_hx = safe_hx / (float)gx;
    float cell_hy = safe_hy / (float)gy;
    float cell_hz = safe_hz / (float)gz;
    uint64_t rng = seed == 0ULL ? 0x9E3779B97F4A7C15ULL : seed;
    uint32_t spawned = 0u;

    for (uint32_t iy = 0; iy < gy; iy++) {
        for (uint32_t ix = 0; ix < gx; ix++) {
            for (uint32_t iz = 0; iz < gz; iz++) {
                if ((size_t)spawned >= out_cap) break;

                float fx = (((float)ix + 0.5f) / (float)gx) * 2.0f - 1.0f;
                float fy = (((float)iy + 0.5f) / (float)gy) * 2.0f - 1.0f;
                float fz = (((float)iz + 0.5f) / (float)gz) * 2.0f - 1.0f;

                float jx = pora_rng_range(&rng, -0.14f, 0.14f) * cell_hx;
                float jy = pora_rng_range(&rng, -0.10f, 0.10f) * cell_hy;
                float jz = pora_rng_range(&rng, -0.14f, 0.14f) * cell_hz;

                float chx = pora_clampf(cell_hx * pora_rng_range(&rng, 0.76f, 0.94f), 0.06f, 4.0f);
                float chy = pora_clampf(cell_hy * pora_rng_range(&rng, 0.76f, 0.94f), 0.06f, 4.0f);
                float chz = pora_clampf(cell_hz * pora_rng_range(&rng, 0.76f, 0.94f), 0.06f, 4.0f);

                float px = cx + fx * (safe_hx - cell_hx) + jx;
                float py = cy + fy * (safe_hy - cell_hy) + jy;
                float min_py = w->floor_y + chy + 0.02f;
                if (py < min_py) py = min_py;
                float pz = cz + fz * (safe_hz - cell_hz) + jz;

                float vol = (chx * 2.0f) * (chy * 2.0f) * (chz * 2.0f);
                float mass = pora_clampf(vol * 18.0f, 0.6f, 16.0f);

                uint32_t bid = pora_jolt_add_debris_chunk(
                    handle, chx, chy, chz, px, py, pz,
                    mass, 0.68f, 0.26f, 0.22f, 0.35f);
                if (bid == 0xFFFFFFFFu) continue;

                float dx = px - blast_ox;
                float dy = py - blast_oy;
                float dz = pz - blast_oz;
                float dist = sqrtf(dx * dx + dy * dy + dz * dz);
                float dir_x = 0.0f, dir_y = 1.0f, dir_z = 0.0f;
                if (dist > 1.0e-3f) {
                    dir_x = dx / dist;
                    dir_y = dy / dist;
                    dir_z = dz / dist;
                } else {
                    float ox = px - cx;
                    float oy = py - cy;
                    float oz = pz - cz;
                    float ol = sqrtf(ox * ox + oy * oy + oz * oz);
                    if (ol > 1.0e-3f) {
                        dir_x = ox / ol;
                        dir_y = oy / ol;
                        dir_z = oz / ol;
                    }
                }
                float falloff = 1.0f / (1.0f + 0.25f * dist);
                float inv_m = 1.0f / mass;
                JPH_Vec3 v = {
                    dir_x * safe_imp * inv_m * falloff + pora_rng_range(&rng, -1.4f, 1.4f),
                    dir_y * safe_imp * inv_m * falloff + safe_up * falloff + pora_rng_range(&rng, 0.4f, 2.0f),
                    dir_z * safe_imp * inv_m * falloff + pora_rng_range(&rng, -1.4f, 1.4f),
                };
                JPH_BodyInterface_SetLinearVelocity(w->body_if, (JPH_BodyID)bid, &v);

                JPH_Vec3 av = {
                    pora_rng_range(&rng, -7.0f, 7.0f),
                    pora_rng_range(&rng, -6.0f, 6.0f),
                    pora_rng_range(&rng, -7.0f, 7.0f),
                };
                JPH_BodyInterface_SetAngularVelocity(w->body_if, (JPH_BodyID)bid, &av);

                out_ids[spawned++] = bid;
            }
        }
    }
    return spawned;
}

uint32_t pora_jolt_apply_radial_explosion(
    uint64_t handle,
    const uint32_t *body_ids,
    size_t body_count,
    float ox,
    float oy,
    float oz,
    float radius,
    float impulse,
    float upward_bias
) {
    if (handle == 0 || !isfinite(radius) || radius <= 0.05f) return 0u;
    PoraJoltWorld *w = (PoraJoltWorld *)(uintptr_t)handle;

    float safe_imp = pora_clampf(impulse, 0.0f, 120.0f);
    float safe_up = pora_clampf(upward_bias, 0.0f, 40.0f);

    JPH_BodyID *all_ids = NULL;
    const uint32_t *ids_ptr = body_ids;
    size_t count = body_count;

    if (!ids_ptr || count == 0u) {
        uint32_t n = JPH_PhysicsSystem_GetNumBodies(w->system);
        if (n == 0u) return 0u;
        all_ids = (JPH_BodyID *)malloc((size_t)n * sizeof(JPH_BodyID));
        if (!all_ids) return 0u;
        JPH_PhysicsSystem_GetBodies(w->system, all_ids, n);
        ids_ptr = (const uint32_t *)all_ids;
        count = (size_t)n;
    }

    uint32_t affected = 0u;
    for (size_t i = 0; i < count; i++) {
        JPH_BodyID bid = (JPH_BodyID)ids_ptr[i];
        if (!JPH_BodyInterface_IsAdded(w->body_if, bid)) continue;
        if (JPH_BodyInterface_GetMotionType(w->body_if, bid) != JPH_MotionType_Dynamic) continue;

        JPH_RVec3 p = { 0.0f, 0.0f, 0.0f };
        JPH_BodyInterface_GetCenterOfMassPosition(w->body_if, bid, &p);
        float dx = p.x - ox;
        float dy = p.y - oy;
        float dz = p.z - oz;
        float dist = sqrtf(dx * dx + dy * dy + dz * dz);
        if (dist >= radius) continue;

        float atten = 1.0f - (dist / radius);
        float falloff = atten * atten;
        float dir_x = 0.0f, dir_y = 1.0f, dir_z = 0.0f;
        if (dist > 1.0e-3f) {
            dir_x = dx / dist;
            dir_y = dy / dist;
            dir_z = dz / dist;
        }

        JPH_BodyInterface_ActivateBody(w->body_if, bid);
        JPH_Vec3 imp = {
            dir_x * safe_imp * falloff,
            dir_y * safe_imp * falloff + safe_up * falloff,
            dir_z * safe_imp * falloff,
        };
        JPH_BodyInterface_AddImpulse(w->body_if, bid, &imp);

        // Cross(UP, dir) = (dir_z, 0, -dir_x) produces natural outward tumble spin
        JPH_Vec3 ang_imp = {
            dir_z * safe_imp * 0.14f * falloff,
            0.0f,
            -dir_x * safe_imp * 0.14f * falloff,
        };
        JPH_BodyInterface_AddAngularImpulse(w->body_if, bid, &ang_imp);
        affected++;
    }

    if (all_ids) free(all_ids);
    return affected;
}

uint32_t pora_jolt_apply_knockback_tumble(
    uint64_t handle,
    uint32_t body_id,
    float ox,
    float oy,
    float oz,
    float radius,
    float impulse,
    float upward_bias,
    float torque_scale
) {
    if (handle == 0 || body_id == 0xFFFFFFFFu || !isfinite(radius) || radius <= 0.05f) return 0u;
    PoraJoltWorld *w = (PoraJoltWorld *)(uintptr_t)handle;
    JPH_BodyID bid = (JPH_BodyID)body_id;
    if (!JPH_BodyInterface_IsAdded(w->body_if, bid)) return 0u;
    if (JPH_BodyInterface_GetMotionType(w->body_if, bid) != JPH_MotionType_Dynamic) return 0u;

    JPH_RVec3 p = { 0.0f, 0.0f, 0.0f };
    JPH_BodyInterface_GetCenterOfMassPosition(w->body_if, bid, &p);
    float dx = p.x - ox;
    float dy = p.y - oy;
    float dz = p.z - oz;
    float dist = sqrtf(dx * dx + dy * dy + dz * dz);
    if (!isfinite(dist) || dist >= radius) return 0u;

    float safe_imp = pora_clampf(impulse, 0.0f, 120.0f);
    float safe_up = pora_clampf(upward_bias, 0.0f, 40.0f);
    float safe_tq = pora_clampf(torque_scale, 0.0f, 2.0f);
    float atten = 1.0f - (dist / radius);
    float falloff = atten * atten;

    float dir_x = 0.0f, dir_y = 0.35f, dir_z = -0.936f;
    if (dist > 1.0e-3f) {
        dir_x = dx / dist;
        dir_y = dy / dist;
        dir_z = dz / dist;
    }

    JPH_BodyInterface_ActivateBody(w->body_if, bid);
    JPH_Vec3 lin = {
        dir_x * safe_imp * falloff,
        dir_y * safe_imp * falloff + safe_up * falloff,
        dir_z * safe_imp * falloff,
    };
    JPH_BodyInterface_AddImpulse(w->body_if, bid, &lin);

    JPH_Vec3 ang = {
        dir_z * safe_imp * safe_tq * falloff,
        0.0f,
        -dir_x * safe_imp * safe_tq * falloff,
    };
    JPH_BodyInterface_AddAngularImpulse(w->body_if, bid, &ang);
    return 1u;
}

uint32_t pora_jolt_detonate_cover(
    uint64_t handle,
    uint32_t cover_body_id,
    float cx,
    float cy,
    float cz,
    float hx,
    float hy,
    float hz,
    float blast_ox,
    float blast_oy,
    float blast_oz,
    float blast_radius,
    float blast_impulse,
    float upward_bias,
    uint64_t seed,
    uint32_t *out_chunk_ids,
    size_t out_cap,
    const uint32_t *knockback_ids,
    size_t knockback_count,
    uint32_t *out_knocked_count
) {
    if (out_knocked_count) *out_knocked_count = 0u;
    if (handle == 0) return 0u;

    uint32_t nx = hx >= hy ? 3u : 2u;
    uint32_t ny = hy > hx ? 3u : 2u;
    uint32_t nz = 2u;
    uint32_t spawned = pora_jolt_fracture_box(
        handle, cover_body_id,
        cx, cy, cz, hx, hy, hz,
        nx, ny, nz,
        blast_ox, blast_oy, blast_oz,
        blast_impulse, upward_bias, seed,
        out_chunk_ids, out_cap);

    uint32_t knocked = 0u;
    if (knockback_ids && knockback_count > 0u) {
        for (size_t i = 0u; i < knockback_count; i++) {
            knocked += pora_jolt_apply_knockback_tumble(
                handle, knockback_ids[i],
                blast_ox, blast_oy, blast_oz,
                blast_radius, blast_impulse, upward_bias, 0.22f);
        }
    }
    if (out_knocked_count) *out_knocked_count = knocked;
    return spawned;
}

void pora_jolt_set_velocity(uint64_t handle, uint32_t body_id, float vx, float vy, float vz) {
    if (handle == 0) return;
    PoraJoltWorld *w = (PoraJoltWorld *)(uintptr_t)handle;
    JPH_Vec3 v = { vx, vy, vz };
    JPH_BodyInterface_SetLinearVelocity(w->body_if, (JPH_BodyID)body_id, &v);
}

void pora_jolt_apply_impulse(uint64_t handle, uint32_t body_id, float ix, float iy, float iz) {
    if (handle == 0) return;
    PoraJoltWorld *w = (PoraJoltWorld *)(uintptr_t)handle;
    JPH_Vec3 imp = { ix, iy, iz };
    JPH_BodyInterface_AddImpulse(w->body_if, (JPH_BodyID)body_id, &imp);
}

void pora_jolt_get_pos(uint64_t handle, uint32_t body_id, PoraJoltVec3 *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (handle == 0) return;
    PoraJoltWorld *w = (PoraJoltWorld *)(uintptr_t)handle;
    JPH_RVec3 p = { 0.0f, 0.0f, 0.0f };
    JPH_BodyInterface_GetCenterOfMassPosition(w->body_if, (JPH_BodyID)body_id, &p);
    out->x = p.x;
    out->y = p.y;
    out->z = p.z;
}

void pora_jolt_get_vel(uint64_t handle, uint32_t body_id, PoraJoltVec3 *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (handle == 0) return;
    PoraJoltWorld *w = (PoraJoltWorld *)(uintptr_t)handle;
    JPH_Vec3 v = { 0.0f, 0.0f, 0.0f };
    JPH_BodyInterface_GetLinearVelocity(w->body_if, (JPH_BodyID)body_id, &v);
    out->x = v.x;
    out->y = v.y;
    out->z = v.z;
}

void pora_jolt_get_rot(uint64_t handle, uint32_t body_id, PoraJoltQuat *out) {
    if (!out) return;
    out->x = 0.0f;
    out->y = 0.0f;
    out->z = 0.0f;
    out->w = 1.0f;
    if (handle == 0) return;
    PoraJoltWorld *w = (PoraJoltWorld *)(uintptr_t)handle;
    JPH_BodyID bid = (JPH_BodyID)body_id;
    if (!JPH_BodyInterface_IsAdded(w->body_if, bid)) return;
    JPH_Quat q = { 0.0f, 0.0f, 0.0f, 1.0f };
    JPH_BodyInterface_GetRotation(w->body_if, bid, &q);
    out->x = q.x;
    out->y = q.y;
    out->z = q.z;
    out->w = q.w;
}

uint32_t pora_jolt_is_active(uint64_t handle, uint32_t body_id) {
    if (handle == 0 || body_id == 0xFFFFFFFFu) return 0u;
    PoraJoltWorld *w = (PoraJoltWorld *)(uintptr_t)handle;
    JPH_BodyID bid = (JPH_BodyID)body_id;
    if (!JPH_BodyInterface_IsAdded(w->body_if, bid)) return 0u;
    return JPH_BodyInterface_IsActive(w->body_if, bid) ? 1u : 0u;
}

uint32_t pora_jolt_settle_debris(
    uint64_t handle,
    const uint32_t *body_ids,
    size_t body_count,
    float lin_thresh,
    float ang_thresh
) {
    if (handle == 0 || !body_ids || body_count == 0u) return 0u;
    PoraJoltWorld *w = (PoraJoltWorld *)(uintptr_t)handle;
    float l2_max = lin_thresh * lin_thresh;
    float a2_max = ang_thresh * ang_thresh;
    uint32_t sleeping = 0u;

    for (size_t i = 0; i < body_count; i++) {
        JPH_BodyID bid = (JPH_BodyID)body_ids[i];
        if (!JPH_BodyInterface_IsAdded(w->body_if, bid)) continue;
        if (!JPH_BodyInterface_IsActive(w->body_if, bid)) {
            sleeping++;
            continue;
        }
        JPH_Vec3 v = { 0.0f, 0.0f, 0.0f };
        JPH_Vec3 av = { 0.0f, 0.0f, 0.0f };
        JPH_BodyInterface_GetLinearVelocity(w->body_if, bid, &v);
        JPH_BodyInterface_GetAngularVelocity(w->body_if, bid, &av);
        float l2 = v.x * v.x + v.y * v.y + v.z * v.z;
        float a2 = av.x * av.x + av.y * av.y + av.z * av.z;
        if (l2 <= l2_max && a2 <= a2_max) {
            JPH_Vec3 zero = { 0.0f, 0.0f, 0.0f };
            JPH_BodyInterface_SetLinearVelocity(w->body_if, bid, &zero);
            JPH_BodyInterface_SetAngularVelocity(w->body_if, bid, &zero);
            JPH_BodyInterface_DeactivateBody(w->body_if, bid);
            sleeping++;
        }
    }
    return sleeping;
}

uint32_t pora_jolt_get_chunk_states(
    uint64_t handle,
    const uint32_t *body_ids,
    size_t body_count,
    PoraJoltBodyState *out_states,
    size_t out_cap
) {
    if (handle == 0 || !body_ids || !out_states) return 0u;
    PoraJoltWorld *w = (PoraJoltWorld *)(uintptr_t)handle;
    size_t n = body_count < out_cap ? body_count : out_cap;
    uint32_t written = 0u;

    for (size_t i = 0; i < n; i++) {
        JPH_BodyID bid = (JPH_BodyID)body_ids[i];
        PoraJoltBodyState st;
        memset(&st, 0, sizeof(st));
        st.qw = 1.0f;
        if (JPH_BodyInterface_IsAdded(w->body_if, bid)) {
            JPH_RVec3 p = { 0.0f, 0.0f, 0.0f };
            JPH_Quat q = { 0.0f, 0.0f, 0.0f, 1.0f };
            JPH_BodyInterface_GetCenterOfMassPosition(w->body_if, bid, &p);
            JPH_BodyInterface_GetRotation(w->body_if, bid, &q);
            st.px = p.x;
            st.py = p.y;
            st.pz = p.z;
            st.qx = q.x;
            st.qy = q.y;
            st.qz = q.z;
            st.qw = q.w;
            st.active = JPH_BodyInterface_IsActive(w->body_if, bid) ? 1u : 0u;
        }
        out_states[written++] = st;
    }
    return written;
}

int32_t pora_jolt_step(uint64_t handle, float dt, uint32_t collision_steps) {
    if (handle == 0) return -1;
    PoraJoltWorld *w = (PoraJoltWorld *)(uintptr_t)handle;
    if (w->dirty_broadphase) {
        JPH_PhysicsSystem_OptimizeBroadPhase(w->system);
        w->dirty_broadphase = 0;
    }
    int steps = collision_steps == 0u ? 1 : (int)collision_steps;
    JPH_PhysicsUpdateError err = JPH_PhysicsSystem_Update(w->system, dt, steps, w->temp_alloc, w->job_system);
    return (int32_t)err;
}

uint32_t pora_jolt_raycast(
    uint64_t handle,
    float ox,
    float oy,
    float oz,
    float dx,
    float dy,
    float dz,
    float max_dist,
    PoraJoltRayHit *out
) {
    if (!out) return 0u;
    memset(out, 0, sizeof(*out));
    if (handle == 0 || max_dist <= 0.0f) return 0u;
    PoraJoltWorld *w = (PoraJoltWorld *)(uintptr_t)handle;
    if (w->dirty_broadphase) {
        JPH_PhysicsSystem_OptimizeBroadPhase(w->system);
        w->dirty_broadphase = 0;
    }

    float dlen = sqrtf(dx * dx + dy * dy + dz * dz);
    if (dlen < 1.0e-6f) return 0u;
    float inv = max_dist / dlen;
    JPH_RVec3 origin = { ox, oy, oz };
    JPH_Vec3 dir_scaled = { dx * inv, dy * inv, dz * inv };
    JPH_RayCastResult res;
    memset(&res, 0, sizeof(res));
    res.fraction = 1.0f;

    const JPH_NarrowPhaseQuery *npq = JPH_PhysicsSystem_GetNarrowPhaseQuery(w->system);
    bool hit = JPH_NarrowPhaseQuery_CastRay(npq, &origin, &dir_scaled, &res, NULL, NULL, NULL);
    if (!hit) return 0u;

    out->hit = 1u;
    out->body_id = (uint32_t)res.bodyID;
    out->distance = res.fraction * max_dist;
    out->px = ox + dir_scaled.x * res.fraction;
    out->py = oy + dir_scaled.y * res.fraction;
    out->pz = oz + dir_scaled.z * res.fraction;

    const JPH_BodyLockInterface *bli = JPH_PhysicsSystem_GetBodyLockInterface(w->system);
    JPH_BodyLockRead lock;
    memset(&lock, 0, sizeof(lock));
    JPH_BodyLockInterface_LockRead(bli, res.bodyID, &lock);
    if (lock.body) {
        JPH_RVec3 hit_pt = { out->px, out->py, out->pz };
        JPH_Vec3 norm = { 0.0f, 1.0f, 0.0f };
        JPH_Body_GetWorldSpaceSurfaceNormal(lock.body, res.subShapeID2, &hit_pt, &norm);
        out->nx = norm.x;
        out->ny = norm.y;
        out->nz = norm.z;
    }
    JPH_BodyLockInterface_UnlockRead(bli, &lock);
    return 1u;
}

uint32_t pora_jolt_body_count(uint64_t handle) {
    if (handle == 0) return 0u;
    PoraJoltWorld *w = (PoraJoltWorld *)(uintptr_t)handle;
    return JPH_PhysicsSystem_GetNumBodies(w->system);
}
