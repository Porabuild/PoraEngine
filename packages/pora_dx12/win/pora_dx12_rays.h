// Ray traced lighting of new games (`shaders/scene_traced.slang`): what `pora_dx12_trace.h` keeps between pictures.
// The numbers are those of `pora_traced.h` on the Mac, which explains them. Part of `pora_dx12_game.c`.
#ifndef PORA_DX12_RAYS_H
#define PORA_DX12_RAYS_H

#define RAY_PROBES        (2u * 32u * 12u * 32u)
#define RAY_RENEWALS      16u
#define RAY_PROBE_BYTES   96u
#define RAY_NOISE         64u
#define RAY_EMITTERS      16u
#define RAY_ACTORS        64u
#define RAY_FIRST_ROUNDS  48u
#define RAY_RESIZE_ROUNDS 4u
#define RAY_FIRST_PROBES  24u
#define RAY_REBUILD_EVERY 32u
#define RAY_SMOOTH_STEPS  2u
#define RAY_POINT_BYTES   32u // `Posed` in the shader

typedef struct { uint32_t turn[4]; int32_t corner[2][4]; } RayParams;
typedef struct { float pos_radius[4], light[4]; } RayEmitter;
typedef struct { uint32_t instance, add, kind, first_index; } RayInstance;
typedef struct { Res tree; uint32_t mesh, add, age; uint64_t build_scratch, refit_scratch; } RayActor;

typedef struct {
    bool able, new_meshes;
    // A window that already showed a picture: the probes know the place, only the memory of the picture is new
    bool going_on;
    uint64_t mesh_hash[PORA_MAX_MESH_SLOTS], tree_hash[PORA_MAX_MESH_SLOTS];
    Res noise, trees[PORA_MAX_MESH_SLOTS], posed, scratch, probes[2], world, world_scratch;
    RayActor actors[RAY_ACTORS];
    uint32_t probe_side, probe_turn;
} Rays;

// Half the size of the picture: what the rays found | two pictures of memory | two steps of smoothing
typedef struct {
    Res raw[5], old[2][5], smooth[2][4];
    uint32_t side, count;
    bool ready, collected;
} RayTargets;

#endif
