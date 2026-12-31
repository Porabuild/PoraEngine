// Ray traced lighting of new games (`shaders/scene_traced.slang`). Part of `pora_metal.m`, which includes it once.
#ifndef PORA_TRACED_H
#define PORA_TRACED_H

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

typedef struct {
    id<MTLAccelerationStructure> tree;
    MTLPrimitiveAccelerationStructureDescriptor *desc;
    uint32_t mesh, add, age;
    NSUInteger build_scratch, refit_scratch;
} PoraRayActor;

typedef struct {
    // The meshes that the trees were made for
    uint64_t mesh_gen;
    // Noise of the surfaces, baked by `noise_cs` before the first picture
    id<MTLTexture> noise;
    id<MTLSamplerState> noise_sampler;
    id<MTLComputePipelineState> noise_pso, pose_pso, probe_pso, trace_pso, around_pso, mirror_pso, remember_pso, smooth_pso;
    id<MTLRenderPipelineState> seen_pso, effects_pso, small_pso, small_sky_pso;
    // One tree for each mesh that stands still, kept as long as the mesh stays the same
    id<MTLAccelerationStructure> trees[PORA_MAX_MESH_SLOTS];
    uint64_t tree_hash[PORA_MAX_MESH_SLOTS];
    PoraRayActor actors[PORA_RAY_ACTORS];
    id<MTLBuffer> posed, scratch, probes[2];
    uint32_t probe_side, probe_turn;
    // The game asked for the denoiser of `pora_denoise.h`
    bool want_small;
    // Set by a window that already showed a picture: the probes know the place, only the memory of the picture is new
    bool going_on;
    id<MTLEvent> turn;
    uint64_t turns_done;
    id<MTLBuffer> map[PORA_FRAME_RING_SLOTS], emitters[PORA_FRAME_RING_SLOTS];
    // The things and joints of the last picture, for `pora_denoise.h`: as they came, and in the order of this picture
    PoraDrawInstance *was;
    PoraBoneMatGpu *was_bones;
    uint32_t was_count, was_bone_count;
    id<MTLBuffer> old_instances[PORA_FRAME_RING_SLOTS], old_bones[PORA_FRAME_RING_SLOTS], full_uniforms[PORA_FRAME_RING_SLOTS];
} PoraRays;

// Half the size of the picture: what the rays found | two pictures of memory | two steps of smoothing
typedef struct {
    id<MTLTexture> raw[5], old[2][5], smooth[2][4];
    uint32_t side, count;
    // Whether there is a memory, and whether the last picture collected one
    bool ready, collected;
} PoraRayTargets;

// The smaller picture that the denoiser enlarges (`pora_denoise.h`): color, motion, soft color, shine, side, roughness
#define PORA_SMALL_PICTURES 6u
#define PORA_SMALL_JOINTS 64u
typedef struct {
    uint32_t w, h, count;
    bool tried;
    id<MTLTexture> pic[PORA_SMALL_PICTURES], depth;
    id scaler; // MTLFXTemporalDenoisedScaler, which SDKs before macOS 26 do not know
    float eye[3], ahead[3];
} PoraSmall;

#endif
