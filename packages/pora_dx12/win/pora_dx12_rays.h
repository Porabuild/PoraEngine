// Ray traced lighting of new games (`shaders/scene_traced.slang`): what `pora_dx12_trace.h` keeps between pictures.
// Part of `pora_dx12_game.c`.
#ifndef PORA_DX12_RAYS_H
#define PORA_DX12_RAYS_H

typedef DrawInstance PoraRayThing;
#include "pora_rays.h"
#define RAY_POINT_BYTES 32u // `Posed` in the shader

typedef struct { Res tree; uint32_t mesh, add, age; uint64_t build_scratch, refit_scratch; } RayActor;

typedef struct {
    bool able, new_meshes;
    // A window that already showed a picture: the probes know the place, only the memory of the picture is new
    bool going_on;
    uint64_t mesh_hash[PORA_MAX_MESH_SLOTS], tree_hash[PORA_MAX_MESH_SLOTS];
    Res noise, trees[PORA_MAX_MESH_SLOTS], posed, scratch, probes[2], world, world_scratch;
    RayActor actors[PORA_RAY_ACTORS];
    uint32_t probe_side, probe_turn;
} Rays;

// Half the size of the picture: what the rays found | two pictures of memory | two steps of smoothing
typedef struct {
    Res raw[5], old[2][5], smooth[2][4];
    uint32_t side, count;
    bool ready, collected;
} RayTargets;

#endif
