// Pora Engine — Jolt Physics (`joltc`, MIT) C23 Native Backend Shim
// Compiled with CROSS_PLATFORM_DETERMINISTIC=ON for bit-consistent rigid-body + CCD simulation.
#include "joltc.h"
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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
    JPH_BodyCreationSettings_SetFriction(floor_cfg, 0.45f);
    JPH_BodyCreationSettings_SetRestitution(floor_cfg, 0.5f);
    w->floor_id = JPH_BodyInterface_CreateAndAddBody(w->body_if, floor_cfg, JPH_Activation_DontActivate);
    JPH_BodyCreationSettings_Destroy(floor_cfg);
    JPH_Shape_Destroy((JPH_Shape *)floor_shape);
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
