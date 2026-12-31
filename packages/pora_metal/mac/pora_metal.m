// Pora Engine — Wave 5 Native macOS Metal 4 GPU-Driven Renderer (`packages/pora_metal/mac/pora_metal.m`)
// Architecture:
//   - Unified GpuMeshPool (up to 256 meshes, 32B VertexGpu + MeshletClusterGpu) + SVT Albedo (`t6`) & Normal (`t9`)
//   - Pass 0: World-Space GPU Mega Geometry Culling (`mega_cull_cs`, `clusters_culled > 0`) + GPU `xpbd_cloth_cs` +
//             Per-Cluster Indirect Draw Builder (`build_indirect_args_cs`, `PORA_FLAG_CLUSTER_INDIRECT`)
//   - Pass 1: Static-vs-Dynamic Cached 2048x2048 D32F VSM Atlas (`vsm_static_depth_tex` -> `vsm_depth_tex`)
//   - Pass 2: 1x D32F Depth Prepass (per-cluster indirect) + Single-Source `hiz_downsample_cs` + `vsm_feedback_cs`
//   - Pass 3: 2-Pass GPU ReSTIR DI MegaLights (32-cand RIS+Temporal -> 3x3 Spatial + 4-Step Local Shadows)
//   - Pass 4: 4-Cascade Radiance Cascades GI + 4-Dir Screen-Space GTAO (`rc_gtao_cs` -> `rc_cascade_merge_cs`)
//   - Pass 5: 4x MSAA FP16 HDR Primary PBR (`arena_pbr.slang`, `t9` SVT normal detail + Specular IBL)
//   - Pass 5B: GPU Particle Compute Sim + Soft-Depth Additive HDR Emissive Billboards (`gpu_particles.slang`)
//   - Pass 6: Half-Res Hi-Z SSR Puddles (`ssr_trace_cs`) + 5-Mip Dual-Kawase Bloom + Arched God-Rays + AgX + RCAS
//   - Zero-Stutter: 2-slot FrameRing, async 2-in-flight semaphore pacing, MTLBinaryArchive + MTLCounterSampleBuffer
//     hardware per-pass GPU timestamps (`pass_cull_us` .. `pass_post_us`).
#if !__has_feature(objc_arc)
#error "pora_metal.m requires -fobjc-arc"
#endif

#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>
#import <QuartzCore/CAMetalLayer.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <simd/simd.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#import <GameController/GameController.h>
#include <dispatch/dispatch.h>
#include <mach/mach_time.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include "pora_metal.h"
#include "arena_shader_msl.h"
#include "pora_shader_dir.h"
#include "pora_turn.h"

#define PORA_BUILTIN_MESH_COUNT  6u
#define PORA_MAX_MESH_SLOTS      256u
#define PORA_MAX_POOL_CLUSTERS   8192u
#define PORA_MAX_INSTANCES       4096u
#define PORA_MAX_LIGHTS          1024u
#define PORA_MAX_INDIRECT_CMDS   4096u
#define PORA_MAX_PARTICLES       4096u
#define PORA_MAX_EMITTERS        16u
#define PORA_MAX_SKIN_BONES      4096u
#define PORA_MAX_SDF_OCCLUDERS   128u
#define PORA_GPU_CLOTH_VERTS     128u
#define PORA_FRAME_RING_SLOTS    2u
#define PORA_VSM_DIM             2048u
#define PORA_VSM_ESPORTS_DIM     1024u
// Shadows of lamps, the numbers of `shaders/pora_common.slang`
#define PORA_LAMP_TILES          24u
#define PORA_BOUNCE_TILES        (PORA_LAMP_TILES + 32u) // and the sun's, `SUN_TILES` in `scene_rich.slang`
#define PORA_LAMP_TILE_PX        512u
#define PORA_LAMP_COLS           4u
#define PORA_LAMP_ROWS           6u
#define PORA_VSM_PAGES           256u
#define PORA_RESTIR_COLS         120u
#define PORA_RESTIR_ROWS         68u
#define PORA_RESTIR_TILES        (PORA_RESTIR_COLS * PORA_RESTIR_ROWS)
#define PORA_BLOOM_MIPS              5u
#define PORA_MAX_NANITE_VIS_CLUSTERS 16384u
#define PORA_NANITE_COUNTERS_UINTS   16384u
#define PORA_NANITE_SKIN_SCRATCH_V   (8192u * 64u)
#define PORA_TS_SAMPLE_COUNT         24u

#define PORA_RT_MODE_OFF         0u
#define PORA_RT_MODE_SW_SDF      1u
#define PORA_RT_MODE_HW_METAL    2u

#define PORA_RT_POLICY_AUTO          0u
#define PORA_RT_POLICY_FORCE_SW_SDF  1u
#define PORA_RT_POLICY_FORCE_HW_RT   2u
#define PORA_RT_POLICY_OFF           3u

#define PORA_FLAG_MEGA_GEOM        1u
#define PORA_FLAG_VSM              2u
#define PORA_FLAG_RESTIR           4u
#define PORA_FLAG_RC_GI_AO         8u
#define PORA_FLAG_HDR_POST         16u
#define PORA_FLAG_SVT_ATLAS        32u
#define PORA_FLAG_SVT_NORMAL       64u
#define PORA_FLAG_GPU_PARTICLES    128u
#define PORA_FLAG_SSR              256u
#define PORA_FLAG_CLUSTER_INDIRECT 512u
#define PORA_FLAG_GPU_SKINNING     1024u
#define PORA_FLAG_RT_SHADOWS_REFL  2048u
#define PORA_FLAG_HW_RT_ACTIVE     4096u
#define PORA_FLAG_COMPETITIVE_ESPORTS 8192u
#define PORA_FLAG_NANITE_VISBUF       16384u
#define PORA_FLAG_NB_SVT              32768u
#define PORA_FLAG_TSR_MOTION          65536u
#define PORA_FLAG_GPU_PCG             131072u
#define PORA_PCG_GRID_DIM             24u
#define PORA_PCG_MAX_INSTANCES        (PORA_PCG_GRID_DIM * PORA_PCG_GRID_DIM)
#define PORA_PCG_COUNTER_SLOT         144u
#define PORA_NANITE_INST_CAP          (PORA_MAX_INSTANCES + PORA_PCG_MAX_INSTANCES)
#define PORA_MAX_NB_SVT_MATERIALS     16u

typedef struct {
    float cam_pos_proj_scale[4];
    float error_thresh_counts[4];
    float hiz_dims_cloth[4];
    float world_offset_inst[4];
} PoraMegaCullUniforms;

typedef struct {
    float wind_dt[4];
    float counts_seed[4];
} PoraParticleSimUniforms;

typedef struct {
    float pos_inv_mass[4];
    float prev_pos_pad[4];
} PoraClothParticleGpu;

typedef struct {
    uint32_t cluster_id;
    uint32_t instance_id;
    uint32_t first_index;
    uint32_t index_count;
} PoraIndirectClusterCmd;

typedef struct {
    uint32_t light_id;
    uint32_t sample_count;
    float weight_sum;
    float target_pdf;
    float final_weight;
    float hit_x;
    float hit_y;
    float hit_z;
} PoraLightReservoirGpu;

typedef struct {
    uint32_t first_index;
    uint32_t index_count;
    uint32_t instance_count;
    uint32_t base_instance;
} PoraMeshBucketInfo;

typedef struct {
    uint32_t max_cmds;
    uint32_t bucket_count;
    uint32_t use_cluster_cmds;
    uint32_t pool_cluster_count;
} PoraIndirectBuildParams;

typedef struct {
    float proj_err_sw_total[4];
    uint32_t dims_limits[4];
    uint32_t counts_flags[4];
    float reserved_pad[4];
} PoraNaniteCullParams;

typedef struct {
    PoraNbSvtWeightsGpu mats[PORA_MAX_NB_SVT_MATERIALS];
    uint32_t atlas_dims[4];
} PoraNbSvtWeightsUbo;

typedef struct {
    pora_f32x4 origin_cell_seed;
    pora_f32x4 biome_water_density;
    uint32_t grid_dim;
    uint32_t base_inst_count;
    uint32_t world_seed_lo;
    uint32_t world_seed_hi;
    uint32_t reeds_mesh_id;
    uint32_t boulder_mesh_id;
    uint32_t pillar_mesh_id;
    uint32_t pcg_flags;
} PoraPcgScatterParams;

_Static_assert(sizeof(PoraMegaCullUniforms) == 64, "MegaCullUniforms must be 64B");
_Static_assert(sizeof(PoraParticleSimUniforms) == 32, "ParticleSimUniforms must be 32B");
_Static_assert(sizeof(PoraClothParticleGpu) == 32, "ClothParticleGpu must be 32B");
_Static_assert(sizeof(PoraIndirectClusterCmd) == 16, "IndirectClusterCmd must be 16B");
_Static_assert(sizeof(PoraLightReservoirGpu) == 32, "LightReservoirGpu must be 32B");
_Static_assert(sizeof(PoraNaniteCullParams) == 64, "NaniteCullParams must be 64B");
_Static_assert(sizeof(PoraNbSvtWeightsUbo) == 1040, "NbSvtWeightsUbo must be 1040B");
_Static_assert(sizeof(PoraPcgScatterParams) == 64, "PcgScatterParams must be 64B");

static uint32_t g_pcg_world_seed_lo = 2026u;
static uint32_t g_pcg_world_seed_hi = 0u;

void pora_metal_set_world_seed(uint32_t seed_lo, uint32_t seed_hi) {
    g_pcg_world_seed_lo = (seed_lo == 0u && seed_hi == 0u) ? 2026u : seed_lo;
    g_pcg_world_seed_hi = seed_hi;
}

static void fill_pcg_scatter_params(
    PoraPcgScatterParams *out,
    const PoraFrameUniforms *u,
    const PoraDrawInstance *instances,
    size_t inst_count,
    uint32_t mesh_count,
    uint32_t mesh2_mat_slot
) {
    memset(out, 0, sizeof(*out));
    float cell_m = 4.5f;
    float cx = u->player_pos_aura[0];
    float cz = u->player_pos_aura[2];
    if (fabsf(cx) + fabsf(cz) < 1e-4f) {
        cx = u->camera_pos_time[0];
        cz = u->camera_pos_time[2];
    }
    float snap_x = floorf(cx / cell_m) * cell_m;
    float snap_z = floorf(cz / cell_m) * cell_m;

    uint32_t biome_id = 0u;
    float water_y = -1.65f;
    float density = 0.44f;
    float max_slope_ny = 0.72f;
    if (mesh_count >= 27u && instances) {
        bool has_mire = false;
        bool is_catacombs = (mesh2_mat_slot == 12u);
        for (size_t i = 0; i < inst_count; i++) {
            uint32_t mid = (uint32_t)lroundf(fmaxf(instances[i].scale_mesh[3], 0.0f));
            if (mid == 2u) {
                has_mire = true;
                uint32_t tag12 = (instances[i].metal_emit_flash[3] >= 0.0f)
                    ? (((uint32_t)llroundf(instances[i].metal_emit_flash[3])) & 0xFFFu)
                    : 0u;
                if (tag12 == 12u) is_catacombs = true;
            }
        }
        if (has_mire) {
            if (is_catacombs) {
                biome_id = 2u; water_y = -0.35f; density = 0.34f; max_slope_ny = 0.78f;
            } else {
                biome_id = 1u; water_y = 0.0f; density = 0.46f; max_slope_ny = 0.74f;
            }
        }
    }

    uint32_t reeds_id = (mesh_count >= 27u) ? 20u : (mesh_count > 2u ? 2u : 0u);
    uint32_t boulder_id = (mesh_count >= 27u) ? 17u : 0u;
    uint32_t pillar_id = (mesh_count >= 27u) ? 22u : (mesh_count > 1u ? 1u : 0u);

    out->origin_cell_seed = (pora_f32x4){ snap_x, snap_z, cell_m, (float)(g_pcg_world_seed_lo & 0xFFFFu) };
    out->biome_water_density = (pora_f32x4){ (float)biome_id, water_y, density, max_slope_ny };
    out->grid_dim = PORA_PCG_GRID_DIM;
    out->base_inst_count = (uint32_t)inst_count;
    out->world_seed_lo = g_pcg_world_seed_lo;
    out->world_seed_hi = g_pcg_world_seed_hi;
    out->reeds_mesh_id = reeds_id;
    out->boulder_mesh_id = boulder_id;
    out->pillar_mesh_id = pillar_id;
    out->pcg_flags = 1u;
}

static uint32_t pora_detect_mt_workers(void) {
    const char *env_t = getenv("PORA_THREADS");
    if (env_t && env_t[0] != '\0') {
        long v = strtol(env_t, NULL, 10);
        if (v >= 1 && v <= 64) return (uint32_t)v;
    }
    return 1u;
}

static uint64_t now_us(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    uint64_t t = mach_absolute_time();
    return (t * (uint64_t)tb.numer) / ((uint64_t)tb.denom * 1000ull);
}

static uint64_t fnv1a_bytes(uint64_t h, const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static inline bool is_dynamic_mesh_id(uint32_t m) {
    // Wave 9 dynamic meshes: Hero/Cape/Weapons/Overlay/Aura (4..11), Enemies/Boss (12..15), Grass (20), Loot/Orb (25..26)
    return (m >= 4u && m <= 15u) || m == 20u || m == 25u || m == 26u;
}

static inline bool is_vsm_skip_mesh_id(uint32_t m) {
    // Skip Water plane (3), Aura rune ring (11), Loot relic beam (25), and Spell orb (26); Hero Cape (5) casts shadows!
    return (m == 3u || m == 11u || m == 25u || m == 26u);
}

// =============================================================================
// Procedural 32B VertexGpu + MeshletClusterGpu Built-in Pool (6 meshes fallback)
// =============================================================================
typedef struct {
    PoraVertexGpu *verts;
    uint32_t v_count, v_cap;
    uint32_t *indices;
    uint32_t i_count, i_cap;
    PoraMeshletClusterGpu *clusters;
    uint32_t c_count, c_cap;
    PoraMeshDescriptorGpu meshes[PORA_BUILTIN_MESH_COUNT];
} BuiltinPoolBuilder;

static void bpb_push_v(BuiltinPoolBuilder *b, float px, float py, float pz, float u, float nx, float ny, float nz, float v) {
    if (b->v_count >= b->v_cap) {
        b->v_cap = b->v_cap ? b->v_cap * 2u : 2048u;
        b->verts = (PoraVertexGpu *)realloc(b->verts, (size_t)b->v_cap * sizeof(PoraVertexGpu));
    }
    b->verts[b->v_count++] = (PoraVertexGpu){
        .pos_u = {px, py, pz, u},
        .norm_v = {nx, ny, nz, v},
    };
}

static void bpb_push_tri(BuiltinPoolBuilder *b, uint32_t a, uint32_t b_i, uint32_t c) {
    if (b->i_count + 3u > b->i_cap) {
        b->i_cap = b->i_cap ? b->i_cap * 2u : 4096u;
        b->indices = (uint32_t *)realloc(b->indices, (size_t)b->i_cap * sizeof(uint32_t));
    }
    b->indices[b->i_count++] = a;
    b->indices[b->i_count++] = b_i;
    b->indices[b->i_count++] = c;
}

static void bpb_push_cluster(BuiltinPoolBuilder *b, uint32_t first_idx, uint32_t idx_cnt) {
    if (idx_cnt < 3u) return;
    if (b->c_count >= b->c_cap) {
        b->c_cap = b->c_cap ? b->c_cap * 2u : 64u;
        b->clusters = (PoraMeshletClusterGpu *)realloc(b->clusters, (size_t)b->c_cap * sizeof(PoraMeshletClusterGpu));
    }
    float minx = 1e9f, miny = 1e9f, minz = 1e9f;
    float maxx = -1e9f, maxy = -1e9f, maxz = -1e9f;
    float nx_sum = 0.0f, ny_sum = 0.0f, nz_sum = 0.0f;
    for (uint32_t i = 0; i < idx_cnt; i++) {
        PoraVertexGpu v = b->verts[b->indices[first_idx + i]];
        if (v.pos_u[0] < minx) minx = v.pos_u[0];
        if (v.pos_u[1] < miny) miny = v.pos_u[1];
        if (v.pos_u[2] < minz) minz = v.pos_u[2];
        if (v.pos_u[0] > maxx) maxx = v.pos_u[0];
        if (v.pos_u[1] > maxy) maxy = v.pos_u[1];
        if (v.pos_u[2] > maxz) maxz = v.pos_u[2];
        nx_sum += v.norm_v[0]; ny_sum += v.norm_v[1]; nz_sum += v.norm_v[2];
    }
    float cx = 0.5f * (minx + maxx), cy = 0.5f * (miny + maxy), cz = 0.5f * (minz + maxz);
    float rad = 0.01f;
    for (uint32_t i = 0; i < idx_cnt; i++) {
        PoraVertexGpu v = b->verts[b->indices[first_idx + i]];
        float dx = v.pos_u[0] - cx, dy = v.pos_u[1] - cy, dz = v.pos_u[2] - cz;
        float d = sqrtf(dx * dx + dy * dy + dz * dz);
        if (d > rad) rad = d;
    }
    // Compute conservative outward normal-cone axis & sin(half_angle) cutoff
    float ax = 0.0f, ay = 1.0f, az = 0.0f, cutoff = 1.0f;
    float nlen = sqrtf(nx_sum * nx_sum + ny_sum * ny_sum + nz_sum * nz_sum);
    if (nlen > 1e-4f) {
        ax = nx_sum / nlen; ay = ny_sum / nlen; az = nz_sum / nlen;
        float min_dot = 1.0f;
        for (uint32_t i = 0; i < idx_cnt; i++) {
            PoraVertexGpu v = b->verts[b->indices[first_idx + i]];
            float vl = sqrtf(v.norm_v[0]*v.norm_v[0] + v.norm_v[1]*v.norm_v[1] + v.norm_v[2]*v.norm_v[2]);
            if (vl > 1e-4f) {
                float dp = (v.norm_v[0]*ax + v.norm_v[1]*ay + v.norm_v[2]*az) / vl;
                if (dp < min_dot) min_dot = dp;
            }
        }
        if (min_dot > 0.15f) {
            cutoff = sqrtf(fmaxf(0.0f, 1.0f - min_dot * min_dot));
            if (cutoff > 0.98f) cutoff = 1.0f;
        }
    }
    rad = ceilf(rad * 256.0f) / 256.0f;
    float packed_lod_pr = floorf(rad * 256.0f + 0.5f) * 8.0f;
    b->clusters[b->c_count++] = (PoraMeshletClusterGpu){
        .bound_sphere = {cx, cy, cz, rad},
        .cone_axis_cutoff = {ax, ay, az, cutoff},
        .lod_parent_sphere = {cx, cy, cz, 1.0e9f},
        .index_lod_err = {(float)first_idx, (float)idx_cnt, packed_lod_pr, 0.0f},
    };
}

static void bpb_quad(BuiltinPoolBuilder *b,
                     float x0, float y0, float z0, float x1, float y1, float z1,
                     float x2, float y2, float z2, float x3, float y3, float z3,
                     float nx, float ny, float nz) {
    uint32_t base = b->v_count;
    bpb_push_v(b, x0, y0, z0, 0.0f, nx, ny, nz, 0.0f);
    bpb_push_v(b, x1, y1, z1, 1.0f, nx, ny, nz, 0.0f);
    bpb_push_v(b, x2, y2, z2, 1.0f, nx, ny, nz, 1.0f);
    bpb_push_v(b, x3, y3, z3, 0.0f, nx, ny, nz, 1.0f);
    bpb_push_tri(b, base, base + 1u, base + 2u);
    bpb_push_tri(b, base, base + 2u, base + 3u);
}

static void bpb_partition_mesh_clusters(BuiltinPoolBuilder *b, uint32_t mesh_idx, uint32_t fv, uint32_t fi) {
    uint32_t ic = b->i_count - fi;
    uint32_t fc = b->c_count;
    const uint32_t max_cluster_indices = 96u * 3u;
    uint32_t pos = 0;
    while (pos < ic) {
        uint32_t chunk = ic - pos;
        if (chunk > max_cluster_indices) chunk = max_cluster_indices;
        chunk = (chunk / 3u) * 3u;
        bpb_push_cluster(b, fi + pos, chunk);
        pos += chunk;
    }
    b->meshes[mesh_idx] = (PoraMeshDescriptorGpu){
        .first_vertex = fv,
        .vertex_count = b->v_count - fv,
        .first_index = fi,
        .index_count = ic,
        .first_cluster = fc,
        .cluster_count = b->c_count - fc,
        .material_flags = 0u,
        .pad0 = 0u,
    };
}

static void bpb_build_box(BuiltinPoolBuilder *b, uint32_t mesh_idx) {
    uint32_t fv = b->v_count, fi = b->i_count;
    float h = 0.5f;
    bpb_quad(b, -h,-h, h,  h,-h, h,  h, h, h, -h, h, h,  0, 0, 1);
    bpb_quad(b,  h,-h,-h, -h,-h,-h, -h, h,-h,  h, h,-h,  0, 0,-1);
    bpb_quad(b,  h,-h, h,  h,-h,-h,  h, h,-h,  h, h, h,  1, 0, 0);
    bpb_quad(b, -h,-h,-h, -h,-h, h, -h, h, h, -h, h,-h, -1, 0, 0);
    bpb_quad(b, -h, h, h,  h, h, h,  h, h,-h, -h, h,-h,  0, 1, 0);
    bpb_quad(b, -h,-h,-h,  h,-h,-h,  h,-h, h, -h,-h, h,  0,-1, 0);
    bpb_partition_mesh_clusters(b, mesh_idx, fv, fi);
}

static void bpb_build_ground_grid(BuiltinPoolBuilder *b, uint32_t mesh_idx) {
    uint32_t fv = b->v_count, fi = b->i_count;
    const uint32_t N = 8u;
    float h = 0.5f;
    for (uint32_t gz = 0; gz < N; gz++) {
        for (uint32_t gx = 0; gx < N; gx++) {
            float x0 = -h + ((float)gx / (float)N);
            float x1 = -h + ((float)(gx + 1u) / (float)N);
            float z0 = -h + ((float)gz / (float)N);
            float z1 = -h + ((float)(gz + 1u) / (float)N);
            uint32_t base = b->v_count;
            bpb_push_v(b, x0, h, z1, x0 + 0.5f, 0, 1, 0, z1 + 0.5f);
            bpb_push_v(b, x1, h, z1, x1 + 0.5f, 0, 1, 0, z1 + 0.5f);
            bpb_push_v(b, x1, h, z0, x1 + 0.5f, 0, 1, 0, z0 + 0.5f);
            bpb_push_v(b, x0, h, z0, x0 + 0.5f, 0, 1, 0, z0 + 0.5f);
            bpb_push_tri(b, base, base + 1u, base + 2u);
            bpb_push_tri(b, base, base + 2u, base + 3u);
        }
    }
    bpb_quad(b, -h,-h, h,  h,-h, h,  h, h, h, -h, h, h,  0, 0, 1);
    bpb_quad(b,  h,-h,-h, -h,-h,-h, -h, h,-h,  h, h,-h,  0, 0,-1);
    bpb_quad(b,  h,-h, h,  h,-h,-h,  h, h,-h,  h, h, h,  1, 0, 0);
    bpb_quad(b, -h,-h,-h, -h,-h, h, -h, h, h, -h, h,-h, -1, 0, 0);
    bpb_quad(b, -h,-h,-h,  h,-h,-h,  h,-h, h, -h,-h, h,  0,-1, 0);
    bpb_partition_mesh_clusters(b, mesh_idx, fv, fi);
}

static void bpb_build_fluted_column(BuiltinPoolBuilder *b, uint32_t mesh_idx) {
    uint32_t fv = b->v_count, fi = b->i_count;
    const uint32_t segs = 24u;
    const float pi2 = 6.283185307f;
    uint32_t base = b->v_count;
    for (uint32_t i = 0; i <= segs; i++) {
        float u = (float)i / (float)segs;
        float a = pi2 * u;
        float flute = 1.0f - 0.055f * (0.5f + 0.5f * cosf(a * 12.0f));
        float r = 0.44f * flute;
        float ca = cosf(a), sa = sinf(a);
        bpb_push_v(b, ca * r, -0.5f, sa * r, u, ca, 0.0f, sa, 0.0f);
        bpb_push_v(b, ca * r * 0.94f, 0.5f, sa * r * 0.94f, u, ca, 0.0f, sa, 1.0f);
    }
    for (uint32_t i = 0; i < segs; i++) {
        uint32_t k = base + i * 2u;
        bpb_push_tri(b, k, k + 1u, k + 2u);
        bpb_push_tri(b, k + 1u, k + 3u, k + 2u);
    }
    uint32_t top_c = b->v_count;
    bpb_push_v(b, 0.0f, 0.5f, 0.0f, 0.5f, 0.0f, 1.0f, 0.0f, 0.5f);
    for (uint32_t i = 0; i <= segs; i++) {
        float a = pi2 * ((float)i / (float)segs);
        bpb_push_v(b, cosf(a) * 0.48f, 0.5f, sinf(a) * 0.48f, 0.5f + 0.5f * cosf(a), 0.0f, 1.0f, 0.0f, 0.5f + 0.5f * sinf(a));
    }
    for (uint32_t i = 0; i < segs; i++) {
        bpb_push_tri(b, top_c, top_c + 1u + i + 1u, top_c + 1u + i);
    }
    bpb_partition_mesh_clusters(b, mesh_idx, fv, fi);
}

static void bpb_build_sphere(BuiltinPoolBuilder *b, uint32_t mesh_idx, uint32_t rings, uint32_t sectors, int capsule) {
    uint32_t fv = b->v_count, fi = b->i_count;
    uint32_t base = b->v_count;
    const float pi = 3.14159265f;
    for (uint32_t r = 0; r <= rings; r++) {
        float v = (float)r / (float)rings;
        float phi = v * pi;
        float sp = sinf(phi), cp = cosf(phi);
        for (uint32_t s = 0; s <= sectors; s++) {
            float u = (float)s / (float)sectors;
            float theta = u * 2.0f * pi;
            float nx = sp * cosf(theta), ny = cp, nz = sp * sinf(theta);
            float y = capsule ? (ny * 0.30f + (ny >= 0.0f ? 0.20f : -0.20f)) : (ny * 0.5f);
            bpb_push_v(b, nx * 0.5f, y, nz * 0.5f, u, nx, ny, nz, v);
        }
    }
    uint32_t stride = sectors + 1u;
    for (uint32_t r = 0; r < rings; r++) {
        for (uint32_t s = 0; s < sectors; s++) {
            uint32_t a = base + r * stride + s;
            uint32_t bn = a + stride;
            bpb_push_tri(b, a, a + 1u, bn);
            bpb_push_tri(b, bn, a + 1u, bn + 1u);
        }
    }
    bpb_partition_mesh_clusters(b, mesh_idx, fv, fi);
}

static void bpb_build_crystal(BuiltinPoolBuilder *b, uint32_t mesh_idx) {
    uint32_t fv = b->v_count, fi = b->i_count;
    const uint32_t sides = 8u;
    const float pi2 = 6.283185307f;
    for (uint32_t i = 0; i < sides; i++) {
        float u0 = (float)i / (float)sides;
        float u1 = (float)(i + 1u) / (float)sides;
        float a0 = pi2 * u0, a1 = pi2 * u1, mid = 0.5f * (a0 + a1);
        float c0 = cosf(a0) * 0.5f, s0 = sinf(a0) * 0.5f;
        float c1 = cosf(a1) * 0.5f, s1 = sinf(a1) * 0.5f;
        float nx = cosf(mid) * 0.85f, nz = sinf(mid) * 0.85f;
        uint32_t bt = b->v_count;
        bpb_push_v(b, 0.0f, 0.5f, 0.0f, 0.5f, nx, 0.52f, nz, 1.0f);
        bpb_push_v(b, c1, 0.0f, s1, u1, nx, 0.52f, nz, 0.5f);
        bpb_push_v(b, c0, 0.0f, s0, u0, nx, 0.52f, nz, 0.5f);
        bpb_push_tri(b, bt, bt + 1u, bt + 2u);

        uint32_t bb = b->v_count;
        bpb_push_v(b, 0.0f, -0.5f, 0.0f, 0.5f, nx, -0.52f, nz, 0.0f);
        bpb_push_v(b, c0, 0.0f, s0, u0, nx, -0.52f, nz, 0.5f);
        bpb_push_v(b, c1, 0.0f, s1, u1, nx, -0.52f, nz, 0.5f);
        bpb_push_tri(b, bb, bb + 1u, bb + 2u);
    }
    bpb_partition_mesh_clusters(b, mesh_idx, fv, fi);
}

// =============================================================================
// Pre-Allocated 2-Slot FrameRing + Persistent Multi-Pass Render Targets
// =============================================================================
#include "pora_traced.h"

typedef struct {
    id<MTLBuffer> uniform_buf;
    id<MTLBuffer> instance_buf;
    id<MTLBuffer> light_buf;
    id<MTLBuffer> cull_uniform_buf;
    id<MTLBuffer> restir_uniform_buf;
    id<MTLBuffer> restir_spatial_uniform_buf;
    id<MTLBuffer> world_clusters_buf;
    id<MTLBuffer> world_to_pool_buf;
    id<MTLBuffer> pool_to_mesh_buf;
    id<MTLBuffer> indirect_cluster_buf;
    id<MTLBuffer> draw_counter_buf;
    id<MTLBuffer> bucket_info_buf;
    id<MTLBuffer> indirect_draw_args_buf;
    id<MTLBuffer> cluster_indirect_args_buf;
    id<MTLBuffer> vsm_page_flags_buf;
    id<MTLBuffer> restir_tmp_buf;
    id<MTLBuffer> restir_buf;
    id<MTLBuffer> hiz_buf;
    id<MTLBuffer> tile_depth_buf;
    id<MTLBuffer> particle_sim_ubuf;
    id<MTLBuffer> emitter_buf;
    id<MTLBuffer> particle_alive_buf;
    id<MTLBuffer> bone_palettes_buf;
    id<MTLBuffer> sdf_occluders_buf;
    id<MTLBuffer> flat_quads_buf; // grows on demand
    id<MTLBuffer> lamp_inst_buf;  // grows on demand
    id<MTLBuffer> tlas_inst_desc_buf;
    id<MTLBuffer> tlas_inst_map_buf;
    id<MTLAccelerationStructure> tlas;
    id<MTLBuffer> tlas_scratch_buf;
    // Wave 8 Nanite GPU Visibility Buffer + 8:1 NB-SVT + Motion/TSR per-frame buffers
    id<MTLBuffer> nanite_cull_ubuf;
    id<MTLBuffer> nanite_cull_pcg_ubuf;
    id<MTLBuffer> pcg_scatter_ubuf;
    id<MTLBuffer> nanite_inst_buf;
    id<MTLBuffer> nanite_prev_inst_buf;
    id<MTLBuffer> nanite_vis_tasks_buf;
    id<MTLBuffer> nanite_queues_buf;
    id<MTLBuffer> nanite_counters_buf;
    id<MTLBuffer> nb_svt_weights_ubuf;
    id<MTLCounterSampleBuffer> ts_sample_buf;
    uint32_t last_pass_us[12];
    uint32_t last_rt_mode;
    uint32_t last_rt_blas_count;
    uint32_t last_rt_tlas_instances;
    uint32_t last_nanite_sw_clusters;
    uint32_t last_nanite_hw_clusters;
    uint32_t last_nanite_tris_drawn;
    uint32_t last_pcg_instances_emitted;
    uint32_t sampled_pass_mask;
    bool rt_pass_sampled;
    bool vsm_was_cached;
    bool nanite_active_this_frame;
    bool pcg_active_this_frame;
} PoraFrameRingSlot;

typedef struct {
    uint32_t width;
    uint32_t height;
    id<MTLTexture> scene_depth_tex;    // 1x D32F
    id<MTLTexture> depth_1x_tex;       // 1x D32F memoryless (CompetitiveEsports zero-store-bandwidth depth)
    id<MTLTexture> hdr_msaa_tex;       // 4x MSAA RGBA16F (memoryless on TBDR)
    id<MTLTexture> depth_msaa_tex;     // 4x MSAA D32F (memoryless on TBDR)
    id<MTLTexture> smooth_msaa_tex;    // 4x MSAA in the format of the picture, made on first use (memoryless on TBDR)
    id<MTLTexture> hdr_tex[2];         // 1x RGBA16F ping-pong (TSR resolved HDR history)
    id<MTLTexture> gi_ao_raw_tex;      // 1/2-res RGBA16F
    id<MTLTexture> gi_ao_merged_tex;   // 1/2-res RGBA16F
    id<MTLTexture> rt_shadow_refl_tex; // 1/2-res RGBA16F (Wave 6 HW RT ray_query / SW SDF shadows + reflections)
    id<MTLTexture> ssr_tex;            // 1/2-res RGBA16F (Wave 5 Hi-Z SSR reflections)
    // Wave 8 Hybrid SW/HW Visibility Buffer + Deferred HDR Raw + RGBA16F Motion Targets
    id<MTLTexture> nanite_hw_vis_tex;       // 1x R32Uint HW VisBuffer RT
    id<MTLTexture> nanite_hw_depth_tex;     // 1x D32Float HW VisBuffer Depth
    id<MTLBuffer>  nanite_sw_depth_buf;     // W*H u32 atomic SW depth
    id<MTLBuffer>  nanite_sw_id_buf;        // W*H u32 atomic SW vis_word
    id<MTLTexture> nanite_merged_vis_tex;   // 1x R32Uint canonical merged VisBuffer
    id<MTLTexture> nanite_merged_depth_tex; // 1x R32Float canonical merged depth
    id<MTLTexture> nanite_hdr_raw_tex;      // 1x RGBA16F pre-TSR deferred shaded HDR + particles
    id<MTLTexture> nanite_motion_tex;       // 1x RGBA16F (mv_u, mv_v, reactive, disocclusion)
    id<MTLTexture> bloom_down[PORA_BLOOM_MIPS];
    id<MTLTexture> bloom_up[PORA_BLOOM_MIPS - 1u];
    id<MTLTexture> png_out_tex;        // 1x RGBA8Unorm Shared (PNG readback only)
    uint32_t hdr_slot;
    bool has_prev_frame;
    bool has_nanite_prev_depth;
    bool has_tsr_history;
    PoraRayTargets rays; // made on first use
    PoraSmall small;      // the same
} PoraTargetSet;

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLBinaryArchive> bin_archive;
    NSString *archive_path;
    bool archive_loaded; // read from the file: Metal crashes when more pipelines are added to it and it is saved again
    bool archive_misses; // the file lacks a pipeline this engine needs, for example after an engine update
    bool hw_rt_supported;
    bool has_gpu_timestamps;
    uint32_t init_pso_compiles;
    bool reported_init_compiles;

    // Graphics PSOs
    id<MTLRenderPipelineState> vsm_pso;
    id<MTLRenderPipelineState> depth_prepass_pso;
    id<MTLRenderPipelineState> sky_hdr_pso;
    id<MTLRenderPipelineState> mesh_hdr_pso;
    id<MTLRenderPipelineState> sky_esports_rgba_pso;
    id<MTLRenderPipelineState> mesh_esports_rgba_pso;
    id<MTLRenderPipelineState> sky_esports_bgra_pso;
    id<MTLRenderPipelineState> mesh_esports_bgra_pso;
    // The same with 4 samples a pixel, for games made with `pora new`: [0] RGBA, [1] BGRA
    id<MTLRenderPipelineState> sky_smooth_pso[2];
    id<MTLRenderPipelineState> mesh_smooth_pso[2];
    // Rich lighting of new games: into the HDR picture
    id<MTLRenderPipelineState> mesh_rich_pso, flat_hdr_pso, lamp_pso;
    id<MTLComputePipelineState> bounce_pso, occlusion_pso, occlusion_blur_pso;
    id<MTLRenderPipelineState> particle_hdr_pso;
    id<MTLRenderPipelineState> post_rgba_pso;
    id<MTLRenderPipelineState> post_bgra_pso;
    id<MTLRenderPipelineState> nanite_hw_vis_pso;

    // Compute PSOs
    id<MTLComputePipelineState> mega_cull_pso;
    id<MTLComputePipelineState> megalights_restir_pso;
    id<MTLComputePipelineState> xpbd_cloth_pso;
    id<MTLComputePipelineState> vsm_feedback_pso;
    id<MTLComputePipelineState> rc_gtao_pso;
    id<MTLComputePipelineState> rc_merge_pso;
    id<MTLComputePipelineState> rt_sdf_pso;
    id<MTLComputePipelineState> rt_hw_pso;
    id<MTLComputePipelineState> particle_sim_pso;
    id<MTLComputePipelineState> ssr_trace_pso;
    id<MTLComputePipelineState> bloom_down_pso;
    id<MTLComputePipelineState> bloom_up_pso;
    id<MTLComputePipelineState> hiz_down_pso;
    id<MTLComputePipelineState> build_indirect_pso;
    id<MTLComputePipelineState> nanite_cull_pso;
    id<MTLComputePipelineState> pcg_scatter_pso;
    id<MTLComputePipelineState> nanite_skin_pso;
    id<MTLComputePipelineState> nanite_sw_clear_pso;
    id<MTLComputePipelineState> nanite_sw_depth_pso;
    id<MTLComputePipelineState> nanite_sw_vis_pso;
    id<MTLComputePipelineState> nanite_vis_merge_pso;
    id<MTLComputePipelineState> nanite_shade_pso;
    id<MTLComputePipelineState> nanite_tsr_pso;

    id<MTLDepthStencilState> depth_write_state;
    id<MTLDepthStencilState> depth_readonly_state;
    id<MTLSamplerState> linear_clamp_sampler;

    // Persistent 2048x2048 UltraAAA + 1024x1024 CompetitiveEsports VSM Atlases + 1x1 fallback textures
    id<MTLTexture> vsm_static_depth_tex;
    id<MTLTexture> vsm_depth_tex;
    id<MTLTexture> vsm_esports_static_tex;
    id<MTLTexture> vsm_esports_depth_tex;
    uint64_t cached_esports_vsm_hash;
    bool has_cached_esports_vsm;
    id<MTLTexture> fallback_white_tex;
    id<MTLTexture> fallback_black_tex;
    id<MTLTexture> fallback_normal_tex; // Neutral RGBA8(128,128,255,128)
    id<MTLTexture> fallback_rt_tex;     // Neutral RGBA8(0,0,0,255) -> (0,0,0,1.0)

    // Built-in 6-mesh pool (always resident)
    id<MTLBuffer> builtin_vbuf;
    id<MTLBuffer> builtin_ibuf;
    id<MTLBuffer> builtin_cbuf;
    id<MTLBuffer> builtin_mbuf;
    PoraMeshDescriptorGpu builtin_meshes[PORA_BUILTIN_MESH_COUNT];
    PoraMeshletClusterGpu *builtin_clusters_cpu;
    uint32_t builtin_cluster_count;
    uint32_t builtin_vertex_count;

    // Uploaded GpuMeshPool (up to 256 meshes, 3-slot zero-realloc vertex ring — zero CPU/GPU overlap!)
    id<MTLBuffer> pool_vbuf;
    id<MTLBuffer> pool_vbuf_ring[3];
    size_t pool_vbuf_ring_cap[3];
    uint32_t pool_vbuf_ring_idx;
    id<MTLBuffer> pool_ibuf;
    size_t pool_ibuf_count;
    id<MTLBuffer> pool_cbuf;
    id<MTLBuffer> pool_mbuf;
    PoraMeshDescriptorGpu pool_meshes[PORA_MAX_MESH_SLOTS];
    PoraMeshletClusterGpu *pool_clusters_cpu;
    uint32_t pool_mesh_count;
    uint32_t pool_cluster_count;
    uint32_t pool_vertex_count;
    uint64_t pool_static_vhash;
    uint64_t pool_gen;
    uint32_t ray_meshes[PORA_MAX_MESH_SLOTS], ray_mesh_count;

    // Uploaded SVT Physical Albedo + Indirection + Wave 5 Normal/Cavity/Soot/Moss Atlas
    id<MTLTexture> svt_atlas_tex;
    id<MTLTexture> svt_indirection_tex;
    id<MTLTexture> svt_normal_tex;
    uint32_t svt_atlas_w;
    uint32_t svt_atlas_h;
    uint32_t svt_normal_w;
    uint32_t svt_normal_h;
    uint32_t svt_resident_pages;
    bool svt_uploaded;
    bool svt_normal_uploaded;

    // Persistent GPU Particles & GPU XPBD Cloth Buffers
    id<MTLBuffer> particles_buf;
    id<MTLBuffer> cloth_particles_buf;
    PoraParticleEmitterGpu emitters[PORA_MAX_EMITTERS];
    uint32_t emitter_count;

    // Wave 6 GPU Skinning & SDF Occluder Staged + Dummy Fallback Buffers
    id<MTLBuffer> skin_weights_buf;
    uint32_t skin_weight_count;
    id<MTLBuffer> dummy_skin_weights_buf;
    PoraBoneMatGpu bone_palettes[PORA_MAX_SKIN_BONES];
    uint32_t bone_palette_count;
    id<MTLBuffer> dummy_bone_palettes_buf;
    PoraSdfOccluderGpu sdf_occluders[PORA_MAX_SDF_OCCLUDERS];
    uint32_t sdf_occluder_count;
    id<MTLBuffer> dummy_sdf_occluders_buf;

    // Sprites, panels and text (`pora_metal_set_flat_layer`)
    PoraFlatQuadGpu *flat_quads;
    size_t flat_quad_count, flat_quad_cap;
    size_t flat_effect_count; // they come first, are in the world and need its depth
    // What lamps see (`pora_metal_set_lamp_shadows`)
    PoraLampDrawGpu *lamp_draws;
    PoraDrawInstance *lamp_insts;
    size_t lamp_draw_count, lamp_draw_cap, lamp_inst_count, lamp_inst_cap;
    id<MTLBuffer> bounce_buf;       // 16 points for each tile of the lamps and the sun that shine back, `BouncePoint` in `scene_rich.slang`
    PoraRays rays; // without `trace_pso` this GPU has no ray tracing hardware
    id<MTLTexture> rich_shadow_tex; // the sun's shadows and below them those of lamps, made on first use
    id<MTLBuffer> flat_art_buf;
    size_t flat_art_count;
    id<MTLRenderPipelineState> flat_rgba_pso, flat_bgra_pso;

    // Wave 8 Nanite Cluster DAG & Open MIT 8:1 Neural-Block SVT (`NB-SVT`) Staged GPU Buffers
    id<MTLBuffer> nanite_clusters_buf;
    uint32_t nanite_cluster_count;
    id<MTLBuffer> nanite_packed_tris_buf;
    uint32_t nanite_tri_count;
    id<MTLBuffer> nanite_prev_inst_buf;
    uint32_t nanite_prev_inst_count;
    uint32_t nanite_mesh2_mat_slot;
    id<MTLBuffer> nb_svt_blocks_buf;
    uint32_t nb_svt_block_count;
    uint32_t nb_svt_blocks_w;
    uint32_t nb_svt_blocks_h;
    id<MTLBuffer> nb_svt_weights_buf;
    PoraNbSvtWeightsGpu nb_svt_weights_cpu[PORA_MAX_NB_SVT_MATERIALS];
    uint32_t nb_svt_weight_count;
    uint32_t nb_svt_vram_kb;
    id<MTLBuffer> dummy_nb_svt_blocks_buf;
    PoraNanitePrevInstanceGpu auto_prev_insts[PORA_MAX_INSTANCES];
    uint32_t auto_prev_inst_count;
    bool has_auto_prev;

    // Wave 6 Cached Apple Silicon Hardware Metal RT BLAS Pool (1 BLAS per mesh, 0 rebuilds on steady-state frames!)
    id<MTLAccelerationStructure> rt_blas[PORA_MAX_MESH_SLOTS];
    uint32_t rt_blas_mesh_to_idx[PORA_MAX_MESH_SLOTS];
    NSArray<id<MTLAccelerationStructure>> *rt_blas_array;
    uint32_t rt_blas_count;
    uint64_t rt_blas_built_gen;
    bool rt_blas_built_for_uploaded;
    id<MTLBuffer> rt_blas_scratch_buf;
    size_t rt_blas_scratch_cap;

    // Pre-allocated 2-slot FrameRing
    PoraFrameRingSlot ring[PORA_FRAME_RING_SLOTS];
    uint64_t frame_seq;

    // Headless PNG target cache
    PoraTargetSet headless_targets;

    // Static VSM cache & page hit tracking
    uint64_t cached_vsm_hash;
    bool has_cached_vsm;
    uint32_t prev_vsm_flags[PORA_VSM_PAGES];
    float prev_sun_dir[3];
    bool has_prev_vsm;

    // Last readback telemetry
    uint32_t last_clusters_drawn;
    uint32_t last_clusters_culled;
    uint32_t last_vsm_hit_pct;
    uint32_t last_pass_us[12];
    uint32_t last_rt_mode;
    uint32_t last_rt_blas_count;
    uint32_t last_rt_tlas_instances;
    uint32_t last_nanite_sw_clusters;
    uint32_t last_nanite_hw_clusters;
    uint32_t last_nanite_tris_drawn;
    uint32_t last_pcg_instances_emitted;
    uint32_t vram_used_kb;
    bool ready;
} PoraMetalCtx;

static void init_cloth_particles(PoraClothParticleGpu *dst, uint32_t count) {
    for (uint32_t i = 0; i < count; i++) {
        uint32_t row = i / 8u;
        uint32_t col = i % 8u;
        float x = ((float)col - 3.5f) * 0.22f;
        float y = 3.85f - (float)row * 0.22f;
        float z = -0.68f;
        float inv_m = (row == 0u) ? 0.0f : 1.0f;
        dst[i] = (PoraClothParticleGpu){
            .pos_inv_mass = {x, y, z, inv_m},
            .prev_pos_pad = {x, y, z, (float)col * 0.7f + (float)row * 0.35f},
        };
    }
}

// Loads one required Slang module from `dir` (precompiled `.metallib` when present, else the `.slang.metal` source).
// Every failure names the file: a missing module must stop the frame, never thin it out.
static id<MTLLibrary> load_slang_metal_library(id<MTLDevice> dev, NSString *dir, const char *stem, uint32_t *compile_counter) {
    NSFileManager *fm = [NSFileManager defaultManager];
    NSError *err = nil;
    NSString *mlib = [NSString stringWithFormat:@"%@/%s.metallib", dir, stem];
    if ([fm fileExistsAtPath:mlib]) {
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:mlib] error:&err];
        if (!lib) {
            pora_gpu_error_set("shader failed to load: %s: %s", mlib.UTF8String,
                               err ? err.localizedDescription.UTF8String : "unknown error");
        }
        return lib;
    }
    NSString *msl = [NSString stringWithFormat:@"%@/%s.slang.metal", dir, stem];
    if (![fm fileExistsAtPath:msl]) {
        pora_gpu_error_set("shader missing: %s", msl.UTF8String);
        return nil;
    }
    NSString *src = [NSString stringWithContentsOfFile:msl encoding:NSUTF8StringEncoding error:&err];
    if (!src) {
        pora_gpu_error_set("shader unreadable: %s: %s", msl.UTF8String,
                           err ? err.localizedDescription.UTF8String : "unknown error");
        return nil;
    }
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) {
        pora_gpu_error_set("shader failed to compile: %s: %.900s", msl.UTF8String,
                           err ? err.localizedDescription.UTF8String : "unknown error");
        return nil;
    }
    if (compile_counter) (*compile_counter)++;
    return lib;
}

#define PORA_SHADER_LIB_COUNT 15
static const char *const kPoraShaderStems[PORA_SHADER_LIB_COUNT] = {
    "mega_geometry", "vsm_shadow", "hiz_downsample", "arena_pbr", "radiance_cascades_gi", "rt_sdf_trace",
    "gpu_particles", "post_agx_bloom", "nanite_cull", "nanite_raster", "nanite_shade", "nanite_tsr", "pcg_scatter",
    "flat_layer", "scene_rich"
};

static bool load_required_shader_libraries(
    id<MTLDevice> dev, NSString *dir, id<MTLLibrary> __strong libs[PORA_SHADER_LIB_COUNT], uint32_t *compile_counter
) {
    for (int i = 0; i < PORA_SHADER_LIB_COUNT; i++) {
        libs[i] = load_slang_metal_library(dev, dir, kPoraShaderStems[i], compile_counter);
        if (!libs[i]) return false;
    }
    return true;
}

static id<MTLRenderPipelineState> build_render_pso(PoraMetalCtx *ctx, MTLRenderPipelineDescriptor *desc, bool *archive_dirty) {
    NSError *err = nil;
    if (!desc.vertexFunction) {
        pora_gpu_error_set("render pipeline failed: a shader library lacks its vertex function");
        return nil;
    }
    desc.binaryArchives = ctx->bin_archive ? @[ctx->bin_archive] : nil;
    if (ctx->archive_loaded && archive_dirty) {
        id<MTLRenderPipelineState> cached = [ctx->device newRenderPipelineStateWithDescriptor:desc options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
        if (cached) return cached;
        ctx->archive_misses = true;
    }
    id<MTLRenderPipelineState> pso = [ctx->device newRenderPipelineStateWithDescriptor:desc error:&err];
    if (!pso) {
        pora_gpu_error_set("render pipeline %s/%s failed: %.900s",
                           desc.vertexFunction ? desc.vertexFunction.name.UTF8String : "(missing vertex function)",
                           desc.fragmentFunction ? desc.fragmentFunction.name.UTF8String : "(no fragment function)",
                           err ? err.localizedDescription.UTF8String : "unknown error");
        return nil;
    }
    if (ctx->bin_archive && !ctx->archive_loaded && archive_dirty) {
        if ([ctx->bin_archive addRenderPipelineFunctionsWithDescriptor:desc error:nil]) *archive_dirty = true;
    }
    return pso;
}

static id<MTLComputePipelineState> build_compute_pso(PoraMetalCtx *ctx, id<MTLLibrary> lib, NSString *fn_name, bool *archive_dirty) {
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (!fn) {
        pora_gpu_error_set("shader function missing: %s", fn_name.UTF8String);
        return nil;
    }
    MTLComputePipelineDescriptor *desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = fn;
    desc.binaryArchives = ctx->bin_archive ? @[ctx->bin_archive] : nil;
    if (ctx->archive_loaded && archive_dirty) {
        id<MTLComputePipelineState> cached = [ctx->device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
        if (cached) return cached;
        ctx->archive_misses = true;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [ctx->device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&err];
    if (!pso) {
        pora_gpu_error_set("compute pipeline %s failed: %.900s", fn_name.UTF8String, err ? err.localizedDescription.UTF8String : "unknown error");
        return nil;
    }
    if (ctx->bin_archive && !ctx->archive_loaded && archive_dirty) {
        if ([ctx->bin_archive addComputePipelineFunctionsWithDescriptor:desc error:nil]) *archive_dirty = true;
    }
    return pso;
}

static id<MTLTexture> make_1x1_rgba8(id<MTLDevice> dev, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:1 height:1 mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    uint8_t px[4] = {r, g, b, a};
    [tex replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:px bytesPerRow:4];
    return tex;
}

static void attach_compute_ts(PoraMetalCtx *ctx, MTLComputePassDescriptor *cpd, PoraFrameRingSlot *slot, NSUInteger s_idx, NSUInteger e_idx) {
    if (!ctx->has_gpu_timestamps || !slot->ts_sample_buf) return;
    cpd.sampleBufferAttachments[0].sampleBuffer = slot->ts_sample_buf;
    cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = s_idx;
    cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = e_idx;
}

static void attach_render_ts(PoraMetalCtx *ctx, MTLRenderPassDescriptor *rpd, PoraFrameRingSlot *slot, NSUInteger s_idx, NSUInteger e_idx) {
    if (!ctx->has_gpu_timestamps || !slot->ts_sample_buf) return;
    rpd.sampleBufferAttachments[0].sampleBuffer = slot->ts_sample_buf;
    rpd.sampleBufferAttachments[0].startOfVertexSampleIndex = s_idx;
    rpd.sampleBufferAttachments[0].endOfVertexSampleIndex = MTLCounterDontSample;
    rpd.sampleBufferAttachments[0].startOfFragmentSampleIndex = MTLCounterDontSample;
    rpd.sampleBufferAttachments[0].endOfFragmentSampleIndex = e_idx;
}

static void attach_render_frag_ts(PoraMetalCtx *ctx, MTLRenderPassDescriptor *rpd, PoraFrameRingSlot *slot, NSUInteger s_idx, NSUInteger e_idx) {
    if (!ctx->has_gpu_timestamps || !slot->ts_sample_buf) return;
    rpd.sampleBufferAttachments[0].sampleBuffer = slot->ts_sample_buf;
    rpd.sampleBufferAttachments[0].startOfVertexSampleIndex = MTLCounterDontSample;
    rpd.sampleBufferAttachments[0].endOfVertexSampleIndex = MTLCounterDontSample;
    rpd.sampleBufferAttachments[0].startOfFragmentSampleIndex = s_idx;
    rpd.sampleBufferAttachments[0].endOfFragmentSampleIndex = e_idx;
}

static void resolve_slot_timestamps(PoraMetalCtx *ctx, PoraFrameRingSlot *slot, uint64_t total_gpu_us) {
    memset(slot->last_pass_us, 0, sizeof(slot->last_pass_us));
    if (!ctx->has_gpu_timestamps || !slot->ts_sample_buf) return;
    NSData *data = [slot->ts_sample_buf resolveCounterRange:NSMakeRange(0, PORA_TS_SAMPLE_COUNT)];
    if (!data || data.length < PORA_TS_SAMPLE_COUNT * sizeof(MTLCounterResultTimestamp)) return;
    const MTLCounterResultTimestamp *ts = (const MTLCounterResultTimestamp *)data.bytes;

    uint64_t deltas[12] = {0};
    uint64_t min_t = UINT64_MAX, max_t = 0;
    for (int i = 0; i < 12; i++) {
        if ((slot->sampled_pass_mask & (1u << (uint32_t)i)) == 0u) {
            continue;
        }
        if (i == 8 && (!slot->rt_pass_sampled || slot->last_rt_mode == PORA_RT_MODE_OFF)) {
            continue;
        }
        uint64_t t0 = ts[i * 2].timestamp;
        uint64_t t1 = ts[i * 2 + 1].timestamp;
        if (t0 != MTLCounterErrorValue && t1 != MTLCounterErrorValue && t1 > t0) {
            deltas[i] = t1 - t0;
            if (t0 < min_t) min_t = t0;
            if (t1 > max_t) max_t = t1;
        }
    }
    uint64_t wall_span = (max_t > min_t) ? (max_t - min_t) : 0;
    if (wall_span > 0 && total_gpu_us > 0) {
        double scale = (double)total_gpu_us / (double)wall_span;
        for (int i = 0; i < 12; i++) {
            uint64_t us = (uint64_t)llround((double)deltas[i] * scale);
            if (deltas[i] > 0 && us == 0) us = 1;
            slot->last_pass_us[i] = (uint32_t)(us > UINT32_MAX ? UINT32_MAX : us);
        }
    }
    memcpy(ctx->last_pass_us, slot->last_pass_us, sizeof(ctx->last_pass_us));
}

static void ensure_target_set(PoraMetalCtx *ctx, PoraTargetSet *ts, uint32_t w, uint32_t h, bool need_png_out) {
    if (ts->width == w && ts->height == h && ts->scene_depth_tex && ts->depth_1x_tex && ts->ssr_tex && ts->rt_shadow_refl_tex && ts->nanite_merged_vis_tex && ts->nanite_motion_tex && (!need_png_out || ts->png_out_tex)) {
        return;
    }
    ts->width = w;
    ts->height = h;
    ts->hdr_slot = 0u;
    ts->has_prev_frame = false;
    ts->has_nanite_prev_depth = false;
    ts->has_tsr_history = false;
    ts->rays = (PoraRayTargets){0};
    ts->small = (PoraSmall){0};

    MTLTextureDescriptor *d1 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:w height:h mipmapped:NO];
    d1.storageMode = MTLStorageModePrivate;
    d1.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    ts->scene_depth_tex = [ctx->device newTextureWithDescriptor:d1];

    MTLTextureDescriptor *d1m = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:w height:h mipmapped:NO];
    d1m.storageMode = MTLStorageModeMemoryless;
    d1m.usage = MTLTextureUsageRenderTarget;
    ts->depth_1x_tex = [ctx->device newTextureWithDescriptor:d1m];

    MTLTextureDescriptor *hm = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:w height:h mipmapped:NO];
    hm.textureType = MTLTextureType2DMultisample;
    hm.sampleCount = 4;
    hm.storageMode = MTLStorageModeMemoryless;
    hm.usage = MTLTextureUsageRenderTarget;
    ts->hdr_msaa_tex = [ctx->device newTextureWithDescriptor:hm];
    ts->smooth_msaa_tex = nil;

    MTLTextureDescriptor *dm = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:w height:h mipmapped:NO];
    dm.textureType = MTLTextureType2DMultisample;
    dm.sampleCount = 4;
    dm.storageMode = MTLStorageModeMemoryless;
    dm.usage = MTLTextureUsageRenderTarget;
    ts->depth_msaa_tex = [ctx->device newTextureWithDescriptor:dm];

    MTLTextureDescriptor *hdr = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:w height:h mipmapped:NO];
    hdr.storageMode = MTLStorageModePrivate;
    hdr.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    ts->hdr_tex[0] = [ctx->device newTextureWithDescriptor:hdr];
    ts->hdr_tex[1] = [ctx->device newTextureWithDescriptor:hdr];
    ts->nanite_hdr_raw_tex = [ctx->device newTextureWithDescriptor:hdr];
    ts->nanite_motion_tex = [ctx->device newTextureWithDescriptor:hdr];

    MTLTextureDescriptor *v_hw = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:w height:h mipmapped:NO];
    v_hw.storageMode = MTLStorageModePrivate;
    v_hw.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    ts->nanite_hw_vis_tex = [ctx->device newTextureWithDescriptor:v_hw];

    MTLTextureDescriptor *d_hw = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:w height:h mipmapped:NO];
    d_hw.storageMode = MTLStorageModePrivate;
    d_hw.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    ts->nanite_hw_depth_tex = [ctx->device newTextureWithDescriptor:d_hw];

    MTLTextureDescriptor *v_mrg = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:w height:h mipmapped:NO];
    v_mrg.storageMode = MTLStorageModePrivate;
    v_mrg.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    ts->nanite_merged_vis_tex = [ctx->device newTextureWithDescriptor:v_mrg];

    MTLTextureDescriptor *d_mrg = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float width:w height:h mipmapped:NO];
    d_mrg.storageMode = MTLStorageModePrivate;
    d_mrg.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    ts->nanite_merged_depth_tex = [ctx->device newTextureWithDescriptor:d_mrg];

    size_t sw_px_bytes = (size_t)w * (size_t)h * sizeof(uint32_t);
    ts->nanite_sw_depth_buf = [ctx->device newBufferWithLength:sw_px_bytes options:MTLResourceStorageModePrivate];
    ts->nanite_sw_id_buf = [ctx->device newBufferWithLength:sw_px_bytes options:MTLResourceStorageModePrivate];

    uint32_t hw = (w + 1u) / 2u; if (hw < 1u) hw = 1u;
    uint32_t hh = (h + 1u) / 2u; if (hh < 1u) hh = 1u;
    MTLTextureDescriptor *half_d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:hw height:hh mipmapped:NO];
    half_d.storageMode = MTLStorageModePrivate;
    half_d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    ts->gi_ao_raw_tex = [ctx->device newTextureWithDescriptor:half_d];
    ts->gi_ao_merged_tex = [ctx->device newTextureWithDescriptor:half_d];
    ts->rt_shadow_refl_tex = [ctx->device newTextureWithDescriptor:half_d];
    ts->ssr_tex = [ctx->device newTextureWithDescriptor:half_d];

    uint32_t mw = hw, mh = hh;
    for (uint32_t m = 0; m < PORA_BLOOM_MIPS; m++) {
        MTLTextureDescriptor *bd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:mw height:mh mipmapped:NO];
        bd.storageMode = MTLStorageModePrivate;
        bd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        ts->bloom_down[m] = [ctx->device newTextureWithDescriptor:bd];
        if (m < PORA_BLOOM_MIPS - 1u) {
            ts->bloom_up[m] = [ctx->device newTextureWithDescriptor:bd];
        }
        mw = (mw > 1u) ? (mw / 2u) : 1u;
        mh = (mh > 1u) ? (mh / 2u) : 1u;
    }

    if (need_png_out) {
        MTLTextureDescriptor *po = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w height:h mipmapped:NO];
        po.storageMode = MTLStorageModeShared;
        po.usage = MTLTextureUsageRenderTarget;
        ts->png_out_tex = [ctx->device newTextureWithDescriptor:po];
    }

    uint64_t bytes = (uint64_t)PORA_VSM_DIM * PORA_VSM_DIM * 8ull // Static + Active VSM D32F
        + (uint64_t)w * h * (4ull + 8ull * 2ull)                 // scene depth + 2x HDR
        + (uint64_t)hw * hh * (8ull * 4ull + 8ull * 3ull)        // GI/AO + RT + SSR + bloom chain
        + (need_png_out ? (uint64_t)w * h * 4ull : 0ull)
        + (uint64_t)ctx->svt_atlas_w * ctx->svt_atlas_h * 4ull
        + (uint64_t)ctx->svt_normal_w * ctx->svt_normal_h * 4ull
        + 4ull * 1024ull * 1024ull;                              // FrameRing + particles + RT AS + geometry buffers
    ctx->vram_used_kb = (uint32_t)(bytes / 1024ull);
}

static PoraMetalCtx *get_ctx(void) {
    static PoraMetalCtx ctx;
    if (ctx.ready) return &ctx;
    pora_gpu_error_clear();

    ctx.device = MTLCreateSystemDefaultDevice();
    if (!ctx.device) { pora_gpu_error_set("no Metal device on this machine"); return NULL; }
    ctx.queue = [ctx.device newCommandQueue];
    if (!ctx.queue) { pora_gpu_error_set("Metal command queue creation failed"); return NULL; }
    char shader_dir_c[PORA_SHADER_PATH_CAP];
    if (!pora_resolve_shader_dir("out/shaders", shader_dir_c, sizeof(shader_dir_c))) return NULL;
    NSString *shader_dir = [NSString stringWithUTF8String:shader_dir_c];

    // 1. Persistent MTLBinaryArchive PSO cache next to the shaders (auto-invalidates if any Slang module is newer)
    NSFileManager *fm = [NSFileManager defaultManager];
    ctx.archive_path = [shader_dir stringByAppendingPathComponent:@"pora_metal_pso_cache.bin"];
    MTLBinaryArchiveDescriptor *bad = [[MTLBinaryArchiveDescriptor alloc] init];
    bool archive_existed = [fm fileExistsAtPath:ctx.archive_path];
    if (archive_existed) {
        NSDate *cache_mtime = [[fm attributesOfItemAtPath:ctx.archive_path error:nil] fileModificationDate];
        bool stale = (cache_mtime == nil);
        for (int si = 0; si < PORA_SHADER_LIB_COUNT && !stale; si++) {
            NSString *mp = [NSString stringWithFormat:@"%@/%s.slang.metal", shader_dir, kPoraShaderStems[si]];
            NSDate *sm = [[fm attributesOfItemAtPath:mp error:nil] fileModificationDate];
            if (sm && [sm compare:cache_mtime] == NSOrderedDescending) stale = true;
            NSString *lp = [NSString stringWithFormat:@"%@/%s.metallib", shader_dir, kPoraShaderStems[si]];
            NSDate *lm = [[fm attributesOfItemAtPath:lp error:nil] fileModificationDate];
            if (lm && [lm compare:cache_mtime] == NSOrderedDescending) stale = true;
        }
        if (stale) {
            [fm removeItemAtPath:ctx.archive_path error:nil];
            archive_existed = false;
        } else {
            bad.url = [NSURL fileURLWithPath:ctx.archive_path];
        }
    }
    ctx.bin_archive = [ctx.device newBinaryArchiveWithDescriptor:bad error:nil];
    if (!ctx.bin_archive && archive_existed) {
        bad.url = nil;
        ctx.bin_archive = [ctx.device newBinaryArchiveWithDescriptor:bad error:nil];
        archive_existed = false;
    }
    ctx.archive_loaded = (ctx.bin_archive != nil && archive_existed);

    // 2. Load all required Slang-compiled Metal shader libraries + util library (+ optional Apple Silicon HW RT ray_query)
    uint32_t lib_compiles = 0u;
    id<MTLLibrary> libs[PORA_SHADER_LIB_COUNT];
    if (!load_required_shader_libraries(ctx.device, shader_dir, libs, &lib_compiles)) return NULL;
    id<MTLLibrary> lib_mega = libs[0], lib_vsm = libs[1], lib_hiz = libs[2], lib_pbr = libs[3], lib_gi = libs[4];
    id<MTLLibrary> lib_rt = libs[5], lib_part = libs[6], lib_post = libs[7], lib_ncull = libs[8], lib_nrast = libs[9];
    id<MTLLibrary> lib_nshd = libs[10], lib_ntsr = libs[11], lib_pcg = libs[12], lib_flat = libs[13], lib_rich = libs[14];

    NSError *err = nil;
    id<MTLLibrary> lib_util = [ctx.device newLibraryWithSource:[NSString stringWithUTF8String:kPoraMetalUtilShaderCStr]
                                                       options:nil
                                                         error:&err];
    if (!lib_util) {
        pora_gpu_error_set("embedded utility shader failed to compile: %.900s", err ? err.localizedDescription.UTF8String : "unknown error");
        return NULL;
    }

    if ([ctx.device supportsRaytracing]) {
        MTLCompileOptions *rt_opt = [[MTLCompileOptions alloc] init];
        rt_opt.languageVersion = MTLLanguageVersion3_0;
        id<MTLLibrary> lib_hw_rt = [ctx.device newLibraryWithSource:[NSString stringWithUTF8String:kPoraMetalHwRtShaderCStr]
                                                            options:rt_opt
                                                              error:&err];
        if (!lib_hw_rt) {
            pora_gpu_error_set("embedded hardware ray tracing shader failed to compile: %.900s",
                               err ? err.localizedDescription.UTF8String : "unknown error");
            return NULL;
        }
        ctx.rt_hw_pso = build_compute_pso(&ctx, lib_hw_rt, @"rt_hw_trace_cs", NULL);
        if (!ctx.rt_hw_pso) return NULL;
        ctx.hw_rt_supported = true;
    }

    MTLVertexDescriptor *vd = [[MTLVertexDescriptor alloc] init];
    vd.attributes[0].format = MTLVertexFormatFloat4;
    vd.attributes[0].offset = 0;
    vd.attributes[0].bufferIndex = 10;
    vd.attributes[1].format = MTLVertexFormatFloat4;
    vd.attributes[1].offset = 16;
    vd.attributes[1].bufferIndex = 10;
    vd.layouts[10].stride = sizeof(PoraVertexGpu);
    vd.layouts[10].stepFunction = MTLVertexStepFunctionPerVertex;

    bool archive_dirty = false;
    MTLRenderPipelineDescriptor *vsmDesc = [[MTLRenderPipelineDescriptor alloc] init];
    vsmDesc.vertexFunction = [lib_vsm newFunctionWithName:@"vsm_depth_vs"];
    vsmDesc.vertexDescriptor = vd;
    vsmDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    ctx.vsm_pso = build_render_pso(&ctx, vsmDesc, &archive_dirty);

    // Wave 6: Position-only skinned `depth_prepass_vs` (16B vs 112B VSOut = 7x lower Apple TBDR tiler traffic,
    // exact `apply_skin_4bones` lockstep with Slang `vsm_depth_vs` & `arena_vs`!)
    MTLRenderPipelineDescriptor *dpDesc = [[MTLRenderPipelineDescriptor alloc] init];
    dpDesc.vertexFunction = [lib_util newFunctionWithName:@"depth_prepass_vs"];
    dpDesc.vertexDescriptor = vd;
    dpDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    ctx.depth_prepass_pso = build_render_pso(&ctx, dpDesc, &archive_dirty);

    MTLRenderPipelineDescriptor *skyDesc = [[MTLRenderPipelineDescriptor alloc] init];
    skyDesc.vertexFunction = [lib_pbr newFunctionWithName:@"sky_vs"];
    skyDesc.fragmentFunction = [lib_pbr newFunctionWithName:@"sky_fs"];
    skyDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    skyDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    skyDesc.rasterSampleCount = 4;
    ctx.sky_hdr_pso = build_render_pso(&ctx, skyDesc, &archive_dirty);
    skyDesc.rasterSampleCount = 1;
    skyDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    ctx.sky_esports_rgba_pso = build_render_pso(&ctx, skyDesc, &archive_dirty);
    skyDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    ctx.sky_esports_bgra_pso = build_render_pso(&ctx, skyDesc, &archive_dirty);
    skyDesc.rasterSampleCount = 4;
    ctx.sky_smooth_pso[1] = build_render_pso(&ctx, skyDesc, &archive_dirty);
    skyDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    ctx.sky_smooth_pso[0] = build_render_pso(&ctx, skyDesc, &archive_dirty);

    MTLRenderPipelineDescriptor *meshDesc = [[MTLRenderPipelineDescriptor alloc] init];
    meshDesc.vertexFunction = [lib_pbr newFunctionWithName:@"arena_vs"];
    meshDesc.fragmentFunction = [lib_pbr newFunctionWithName:@"arena_fs"];
    meshDesc.vertexDescriptor = vd;
    meshDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    meshDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    meshDesc.rasterSampleCount = 4;
    ctx.mesh_hdr_pso = build_render_pso(&ctx, meshDesc, &archive_dirty);
    meshDesc.fragmentFunction = [lib_pbr newFunctionWithName:@"arena_esports_fs"];
    if (!meshDesc.fragmentFunction) {
        pora_gpu_error_set("shader function missing: arena_esports_fs (%s/arena_pbr)", shader_dir_c);
        return NULL;
    }
    meshDesc.rasterSampleCount = 1;
    meshDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    ctx.mesh_esports_rgba_pso = build_render_pso(&ctx, meshDesc, &archive_dirty);
    meshDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    ctx.mesh_esports_bgra_pso = build_render_pso(&ctx, meshDesc, &archive_dirty);
    meshDesc.rasterSampleCount = 4;
    ctx.mesh_smooth_pso[1] = build_render_pso(&ctx, meshDesc, &archive_dirty);
    meshDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    ctx.mesh_smooth_pso[0] = build_render_pso(&ctx, meshDesc, &archive_dirty);

    meshDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    ctx.mesh_rich_pso = build_render_pso(&ctx, meshDesc, &archive_dirty);

    // Pass 5B Additive HDR Emissive Billboards (preserves hdr_scene.a SSR mask!)
    MTLRenderPipelineDescriptor *partDesc = [[MTLRenderPipelineDescriptor alloc] init];
    partDesc.vertexFunction = [lib_part newFunctionWithName:@"particle_vs"];
    partDesc.fragmentFunction = [lib_part newFunctionWithName:@"particle_fs"];
    partDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    partDesc.colorAttachments[0].blendingEnabled = YES;
    partDesc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
    partDesc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOne;
    partDesc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
    partDesc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
    partDesc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
    partDesc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
    ctx.particle_hdr_pso = build_render_pso(&ctx, partDesc, &archive_dirty);

    MTLRenderPipelineDescriptor *postDesc = [[MTLRenderPipelineDescriptor alloc] init];
    postDesc.vertexFunction = [lib_post newFunctionWithName:@"post_agx_vs"];
    postDesc.fragmentFunction = [lib_post newFunctionWithName:@"post_agx_fs"];
    postDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    ctx.post_rgba_pso = build_render_pso(&ctx, postDesc, &archive_dirty);

    postDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    ctx.post_bgra_pso = build_render_pso(&ctx, postDesc, &archive_dirty);

    MTLRenderPipelineDescriptor *flatDesc = [[MTLRenderPipelineDescriptor alloc] init];
    flatDesc.vertexFunction = [lib_flat newFunctionWithName:@"flat_vs"];
    flatDesc.fragmentFunction = [lib_flat newFunctionWithName:@"flat_fs"];
    flatDesc.colorAttachments[0].blendingEnabled = YES;
    flatDesc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOne;
    flatDesc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    flatDesc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
    flatDesc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    flatDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    ctx.flat_rgba_pso = build_render_pso(&ctx, flatDesc, &archive_dirty);
    flatDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    ctx.flat_bgra_pso = build_render_pso(&ctx, flatDesc, &archive_dirty);
    flatDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    ctx.flat_hdr_pso = build_render_pso(&ctx, flatDesc, &archive_dirty);

    MTLRenderPipelineDescriptor *lampDesc = [[MTLRenderPipelineDescriptor alloc] init];
    lampDesc.vertexFunction = [lib_rich newFunctionWithName:@"lamp_vs"];
    lampDesc.vertexDescriptor = vd;
    lampDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    ctx.lamp_pso = build_render_pso(&ctx, lampDesc, &archive_dirty);
    ctx.bounce_pso = build_compute_pso(&ctx, lib_rich, @"bounce_points_cs", &archive_dirty);
    ctx.occlusion_pso = build_compute_pso(&ctx, lib_rich, @"occlusion_cs", &archive_dirty);
    ctx.occlusion_blur_pso = build_compute_pso(&ctx, lib_rich, @"occlusion_blur_cs", &archive_dirty);

    // Apple 9 (M3) is the first with ray tracing hardware; older GPUs would trace in software, far too slowly
    if ([ctx.device supportsFamily:MTLGPUFamilyApple9] && ctx.hw_rt_supported) {
        id<MTLLibrary> lib_rays = load_slang_metal_library(ctx.device, [NSString stringWithUTF8String:shader_dir_c], "scene_traced", &lib_compiles);
        if (!lib_rays) return NULL;
        ctx.rays.noise_pso = build_compute_pso(&ctx, lib_rays, @"noise_cs", &archive_dirty);
        MTLSamplerDescriptor *ns = [[MTLSamplerDescriptor alloc] init];
        ns.minFilter = ns.magFilter = MTLSamplerMinMagFilterLinear;
        ns.sAddressMode = ns.tAddressMode = ns.rAddressMode = MTLSamplerAddressModeRepeat;
        ctx.rays.noise_sampler = [ctx.device newSamplerStateWithDescriptor:ns];
        ctx.rays.pose_pso = build_compute_pso(&ctx, lib_rays, @"pose_cs", &archive_dirty);
        ctx.rays.probe_pso = build_compute_pso(&ctx, lib_rays, @"probe_cs", &archive_dirty);
        ctx.rays.remember_pso = build_compute_pso(&ctx, lib_rays, @"remember_cs", &archive_dirty);
        ctx.rays.smooth_pso = build_compute_pso(&ctx, lib_rays, @"smooth_cs", &archive_dirty);
        ctx.rays.trace_pso = build_compute_pso(&ctx, lib_rays, @"trace_cs", &archive_dirty);
        ctx.rays.around_pso = build_compute_pso(&ctx, lib_rays, @"around_cs", &archive_dirty);
        ctx.rays.mirror_pso = build_compute_pso(&ctx, lib_rays, @"mirror_cs", &archive_dirty);
        id<MTLLibrary> lib_seen = load_slang_metal_library(ctx.device, [NSString stringWithUTF8String:shader_dir_c], "arena_traced", &lib_compiles);
        if (!lib_seen) return NULL;
        meshDesc.vertexFunction = [lib_seen newFunctionWithName:@"arena_vs"];
        meshDesc.fragmentFunction = [lib_seen newFunctionWithName:@"arena_esports_fs"];
        ctx.rays.seen_pso = build_render_pso(&ctx, meshDesc, &archive_dirty);
        // The same into the smaller picture of the denoiser
        const MTLPixelFormat small[PORA_SMALL_PICTURES] = { MTLPixelFormatRGBA16Float, MTLPixelFormatRG16Float, MTLPixelFormatRGBA8Unorm_sRGB, MTLPixelFormatRGBA8Unorm_sRGB, MTLPixelFormatRGBA16Float, MTLPixelFormatR8Unorm };
        for (uint32_t i = 0; i < PORA_SMALL_PICTURES; i++) meshDesc.colorAttachments[i].pixelFormat = skyDesc.colorAttachments[i].pixelFormat = small[i];
        meshDesc.rasterSampleCount = skyDesc.rasterSampleCount = 1;
        meshDesc.vertexFunction = [lib_seen newFunctionWithName:@"small_vs"];
        meshDesc.fragmentFunction = [lib_seen newFunctionWithName:@"small_fs"];
        ctx.rays.small_pso = build_render_pso(&ctx, meshDesc, &archive_dirty);
        skyDesc.fragmentFunction = [lib_seen newFunctionWithName:@"small_sky_fs"];
        ctx.rays.small_sky_pso = build_render_pso(&ctx, skyDesc, &archive_dirty);
        id<MTLLibrary> lib_effects = load_slang_metal_library(ctx.device, [NSString stringWithUTF8String:shader_dir_c], "flat_traced", &lib_compiles);
        if (!lib_effects) return NULL;
        flatDesc.vertexFunction = [lib_effects newFunctionWithName:@"flat_vs"];
        flatDesc.fragmentFunction = [lib_effects newFunctionWithName:@"flat_fs"];
        ctx.rays.effects_pso = build_render_pso(&ctx, flatDesc, &archive_dirty);
        if (!ctx.rays.noise_pso || !ctx.rays.noise_sampler || !ctx.rays.effects_pso || !ctx.rays.small_pso || !ctx.rays.small_sky_pso || !ctx.rays.seen_pso || !ctx.rays.pose_pso || !ctx.rays.probe_pso || !ctx.rays.remember_pso || !ctx.rays.smooth_pso || !ctx.rays.trace_pso || !ctx.rays.around_pso || !ctx.rays.mirror_pso) return NULL;
    }

    ctx.mega_cull_pso         = build_compute_pso(&ctx, lib_mega, @"mega_cull_cs", &archive_dirty);
    ctx.megalights_restir_pso = build_compute_pso(&ctx, lib_mega, @"megalights_restir_cs", &archive_dirty);
    ctx.xpbd_cloth_pso        = build_compute_pso(&ctx, lib_mega, @"xpbd_cloth_cs", &archive_dirty);
    ctx.vsm_feedback_pso      = build_compute_pso(&ctx, lib_vsm,  @"vsm_feedback_cs", &archive_dirty);
    ctx.rc_gtao_pso           = build_compute_pso(&ctx, lib_gi,   @"rc_gtao_cs", &archive_dirty);
    ctx.rc_merge_pso          = build_compute_pso(&ctx, lib_gi,   @"rc_cascade_merge_cs", &archive_dirty);
    ctx.rt_sdf_pso            = build_compute_pso(&ctx, lib_rt, @"rt_sdf_trace_cs", &archive_dirty);
    ctx.particle_sim_pso      = build_compute_pso(&ctx, lib_part, @"particle_sim_cs", &archive_dirty);
    ctx.ssr_trace_pso         = build_compute_pso(&ctx, lib_post, @"ssr_trace_cs", &archive_dirty);
    ctx.bloom_down_pso        = build_compute_pso(&ctx, lib_post, @"bloom_downsample_cs", &archive_dirty);
    ctx.bloom_up_pso          = build_compute_pso(&ctx, lib_post, @"bloom_upsample_cs", &archive_dirty);
    ctx.hiz_down_pso          = build_compute_pso(&ctx, lib_hiz, @"hiz_downsample_cs", &archive_dirty);
    ctx.build_indirect_pso    = build_compute_pso(&ctx, lib_util, @"build_indirect_args_cs", &archive_dirty);

    ctx.nanite_cull_pso      = build_compute_pso(&ctx, lib_ncull, @"nanite_cull_cs", &archive_dirty);
    ctx.pcg_scatter_pso      = build_compute_pso(&ctx, lib_pcg,   @"pcg_scatter_cs", &archive_dirty);
    ctx.nanite_skin_pso      = build_compute_pso(&ctx, lib_ncull, @"nanite_skin_verts_cs", &archive_dirty);
    ctx.nanite_sw_clear_pso  = build_compute_pso(&ctx, lib_nrast, @"nanite_sw_clear_cs", &archive_dirty);
    ctx.nanite_sw_depth_pso  = build_compute_pso(&ctx, lib_nrast, @"nanite_sw_depth_cs", &archive_dirty);
    ctx.nanite_sw_vis_pso    = build_compute_pso(&ctx, lib_nrast, @"nanite_sw_vis_cs", &archive_dirty);
    ctx.nanite_vis_merge_pso = build_compute_pso(&ctx, lib_nrast, @"nanite_vis_merge_cs", &archive_dirty);
    ctx.nanite_shade_pso     = build_compute_pso(&ctx, lib_nshd,  @"nanite_material_shade_cs", &archive_dirty);
    ctx.nanite_tsr_pso       = build_compute_pso(&ctx, lib_ntsr,  @"nanite_tsr_resolve_cs", &archive_dirty);

    // Non-indexed vertex-pull HW VisBuffer PSO (ZERO vertexDescriptor -> ZERO buffer(10) collision!)
    MTLRenderPipelineDescriptor *hwVisDesc = [[MTLRenderPipelineDescriptor alloc] init];
    hwVisDesc.vertexFunction = [lib_nrast newFunctionWithName:@"nanite_hw_vis_vs"];
    hwVisDesc.fragmentFunction = [lib_nrast newFunctionWithName:@"nanite_hw_vis_fs"];
    hwVisDesc.colorAttachments[0].pixelFormat = MTLPixelFormatR32Uint;
    hwVisDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    hwVisDesc.rasterSampleCount = 1;
    ctx.nanite_hw_vis_pso = build_render_pso(&ctx, hwVisDesc, &archive_dirty);

    const bool all_pipelines_ready = ctx.vsm_pso && ctx.depth_prepass_pso && ctx.sky_hdr_pso && ctx.mesh_hdr_pso
        && ctx.sky_esports_rgba_pso && ctx.mesh_esports_rgba_pso
        && ctx.sky_esports_bgra_pso && ctx.mesh_esports_bgra_pso
        && ctx.sky_smooth_pso[0] && ctx.sky_smooth_pso[1] && ctx.mesh_smooth_pso[0] && ctx.mesh_smooth_pso[1]
        && ctx.particle_hdr_pso && ctx.post_rgba_pso && ctx.post_bgra_pso
        && ctx.mega_cull_pso && ctx.megalights_restir_pso && ctx.xpbd_cloth_pso
        && ctx.vsm_feedback_pso && ctx.rc_gtao_pso && ctx.rc_merge_pso && ctx.rt_sdf_pso
        && ctx.particle_sim_pso && ctx.ssr_trace_pso
        && ctx.bloom_down_pso && ctx.bloom_up_pso && ctx.hiz_down_pso && ctx.build_indirect_pso
        && ctx.nanite_cull_pso && ctx.pcg_scatter_pso && ctx.nanite_skin_pso
        && ctx.nanite_hw_vis_pso && ctx.nanite_sw_clear_pso
        && ctx.nanite_sw_depth_pso && ctx.nanite_sw_vis_pso && ctx.nanite_vis_merge_pso
        && ctx.nanite_shade_pso && ctx.nanite_tsr_pso
        && ctx.mesh_rich_pso && ctx.flat_hdr_pso && ctx.lamp_pso && ctx.bounce_pso && ctx.occlusion_pso && ctx.occlusion_blur_pso;
    if (!all_pipelines_ready) {
        pora_gpu_error_set("a GPU pipeline from %s failed to build", shader_dir_c);
        return NULL;
    }

    if (ctx.bin_archive && archive_dirty) {
        // Written aside and moved into place, because another process of the same game may be reading the old file
        NSString *fresh = [NSString stringWithFormat:@"%@.%d", ctx.archive_path, getpid()];
        if ([ctx.bin_archive serializeToURL:[NSURL fileURLWithPath:fresh] error:nil]) rename(fresh.UTF8String, ctx.archive_path.UTF8String);
        else unlink(fresh.UTF8String);
    }
    if (ctx.archive_misses) unlink(ctx.archive_path.UTF8String); // the next start writes a complete one
    ctx.init_pso_compiles = (lib_compiles == 0u && archive_existed) ? 0u : lib_compiles;

    // 3. Depth stencil states + Linear clamp sampler + Hardware GPU timestamp counter set
    MTLDepthStencilDescriptor *dsd = [[MTLDepthStencilDescriptor alloc] init];
    dsd.depthCompareFunction = MTLCompareFunctionLessEqual;
    dsd.depthWriteEnabled = YES;
    ctx.depth_write_state = [ctx.device newDepthStencilStateWithDescriptor:dsd];

    dsd.depthWriteEnabled = NO;
    ctx.depth_readonly_state = [ctx.device newDepthStencilStateWithDescriptor:dsd];

    MTLSamplerDescriptor *smp = [[MTLSamplerDescriptor alloc] init];
    smp.minFilter = MTLSamplerMinMagFilterLinear;
    smp.magFilter = MTLSamplerMinMagFilterLinear;
    smp.mipFilter = MTLSamplerMipFilterNotMipmapped;
    smp.sAddressMode = MTLSamplerAddressModeClampToEdge;
    smp.tAddressMode = MTLSamplerAddressModeClampToEdge;
    ctx.linear_clamp_sampler = [ctx.device newSamplerStateWithDescriptor:smp];

    id<MTLCounterSet> ts_counter_set = nil;
    if ([ctx.device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
        for (id<MTLCounterSet> cs in ctx.device.counterSets) {
            if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
                ts_counter_set = cs;
                break;
            }
        }
    }
    ctx.has_gpu_timestamps = (ts_counter_set != nil);

    // 4. Persistent Static + Active 2048x2048 D32F VSM Atlases + 1x1 fallback textures
    MTLTextureDescriptor *vsm_td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                      width:PORA_VSM_DIM
                                                                                     height:PORA_VSM_DIM
                                                                                  mipmapped:NO];
    vsm_td.storageMode = MTLStorageModePrivate;
    vsm_td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    ctx.vsm_static_depth_tex = [ctx.device newTextureWithDescriptor:vsm_td];
    ctx.vsm_depth_tex = [ctx.device newTextureWithDescriptor:vsm_td];
    MTLTextureDescriptor *vsm_e_td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                        width:PORA_VSM_ESPORTS_DIM
                                                                                       height:PORA_VSM_ESPORTS_DIM
                                                                                    mipmapped:NO];
    vsm_e_td.storageMode = MTLStorageModePrivate;
    vsm_e_td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    ctx.vsm_esports_static_tex = [ctx.device newTextureWithDescriptor:vsm_e_td];
    ctx.vsm_esports_depth_tex = [ctx.device newTextureWithDescriptor:vsm_e_td];
    ctx.fallback_white_tex = make_1x1_rgba8(ctx.device, 255, 255, 255, 255);
    ctx.fallback_black_tex = make_1x1_rgba8(ctx.device, 0, 0, 0, 0);
    ctx.fallback_normal_tex = make_1x1_rgba8(ctx.device, 128, 128, 255, 128);
    ctx.fallback_rt_tex = make_1x1_rgba8(ctx.device, 0, 0, 0, 255);
    ctx.svt_atlas_tex = ctx.fallback_white_tex;
    ctx.svt_indirection_tex = ctx.fallback_black_tex;
    ctx.svt_normal_tex = ctx.fallback_normal_tex;

    // Wave 6 1-element dummy fallback buffers (zero weights, identity bone palette, zero SDF occluder)
    ctx.dummy_skin_weights_buf = [ctx.device newBufferWithLength:sizeof(PoraSkinWeightGpu) options:MTLResourceStorageModeShared];
    memset(ctx.dummy_skin_weights_buf.contents, 0, sizeof(PoraSkinWeightGpu));
    ctx.dummy_bone_palettes_buf = [ctx.device newBufferWithLength:PORA_MAX_SKIN_BONES * sizeof(PoraBoneMatGpu) options:MTLResourceStorageModeShared];
    {
        PoraBoneMatGpu *id_b = (PoraBoneMatGpu *)ctx.dummy_bone_palettes_buf.contents;
        for (uint32_t i = 0; i < PORA_MAX_SKIN_BONES; i++) {
            id_b[i] = (PoraBoneMatGpu){
                .row0 = {1.0f, 0.0f, 0.0f, 0.0f},
                .row1 = {0.0f, 1.0f, 0.0f, 0.0f},
                .row2 = {0.0f, 0.0f, 1.0f, 0.0f},
            };
        }
    }
    ctx.dummy_sdf_occluders_buf = [ctx.device newBufferWithLength:sizeof(PoraSdfOccluderGpu) options:MTLResourceStorageModeShared];
    memset(ctx.dummy_sdf_occluders_buf.contents, 0, sizeof(PoraSdfOccluderGpu));
    ctx.dummy_nb_svt_blocks_buf = [ctx.device newBufferWithLength:sizeof(PoraNbSvtBlockGpu) options:MTLResourceStorageModeShared];
    memset(ctx.dummy_nb_svt_blocks_buf.contents, 0, sizeof(PoraNbSvtBlockGpu));

    // 5. Build built-in 6-mesh 32B VertexGpu + MeshletClusterGpu fallback pool
    BuiltinPoolBuilder bpb = {0};
    bpb_build_box(&bpb, 0u);
    bpb_build_fluted_column(&bpb, 1u);
    bpb_build_sphere(&bpb, 2u, 14u, 20u, 0);
    bpb_build_sphere(&bpb, 3u, 16u, 20u, 1);
    bpb_build_crystal(&bpb, 4u);
    bpb_build_ground_grid(&bpb, 5u);

    memcpy(ctx.builtin_meshes, bpb.meshes, sizeof(ctx.builtin_meshes));
    ctx.builtin_cluster_count = bpb.c_count;
    ctx.builtin_vertex_count = bpb.v_count;
    ctx.builtin_clusters_cpu = (PoraMeshletClusterGpu *)malloc((size_t)bpb.c_count * sizeof(PoraMeshletClusterGpu));
    if (ctx.builtin_clusters_cpu) {
        memcpy(ctx.builtin_clusters_cpu, bpb.clusters, (size_t)bpb.c_count * sizeof(PoraMeshletClusterGpu));
    }
    size_t builtin_vb_verts = (((size_t)bpb.v_count + 63u) & ~63ull) + PORA_NANITE_SKIN_SCRATCH_V;
    ctx.builtin_vbuf = [ctx.device newBufferWithLength:builtin_vb_verts * sizeof(PoraVertexGpu) options:MTLResourceStorageModeShared];
    memcpy(ctx.builtin_vbuf.contents, bpb.verts, (size_t)bpb.v_count * sizeof(PoraVertexGpu));
    ctx.builtin_ibuf = [ctx.device newBufferWithBytes:bpb.indices length:(size_t)bpb.i_count * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    ctx.builtin_cbuf = [ctx.device newBufferWithBytes:bpb.clusters length:(size_t)bpb.c_count * sizeof(PoraMeshletClusterGpu) options:MTLResourceStorageModeShared];
    ctx.builtin_mbuf = [ctx.device newBufferWithBytes:bpb.meshes length:sizeof(bpb.meshes) options:MTLResourceStorageModeShared];
    free(bpb.verts);
    free(bpb.indices);
    free(bpb.clusters);

    // Persistent GPU particles & GPU cloth buffers
    ctx.particles_buf = [ctx.device newBufferWithLength:PORA_MAX_PARTICLES * sizeof(PoraParticleGpu) options:MTLResourceStorageModeShared];
    memset(ctx.particles_buf.contents, 0, PORA_MAX_PARTICLES * sizeof(PoraParticleGpu));
    ctx.cloth_particles_buf = [ctx.device newBufferWithLength:PORA_GPU_CLOTH_VERTS * sizeof(PoraClothParticleGpu) options:MTLResourceStorageModeShared];
    init_cloth_particles((PoraClothParticleGpu *)ctx.cloth_particles_buf.contents, PORA_GPU_CLOTH_VERTS);

    // 6. Pre-allocate 2-slot FrameRing buffers (ZERO per-frame malloc/newBufferWithBytes!)
    for (uint32_t s = 0; s < PORA_FRAME_RING_SLOTS; s++) {
        PoraFrameRingSlot *r = &ctx.ring[s];
        r->uniform_buf               = [ctx.device newBufferWithLength:sizeof(PoraFrameUniforms) options:MTLResourceStorageModeShared];
        r->instance_buf              = [ctx.device newBufferWithLength:PORA_MAX_INSTANCES * sizeof(PoraDrawInstance) options:MTLResourceStorageModeShared];
        r->light_buf                 = [ctx.device newBufferWithLength:PORA_MAX_LIGHTS * sizeof(PoraPointLightGpu) options:MTLResourceStorageModeShared];
        r->cull_uniform_buf          = [ctx.device newBufferWithLength:sizeof(PoraMegaCullUniforms) options:MTLResourceStorageModeShared];
        r->restir_uniform_buf        = [ctx.device newBufferWithLength:sizeof(PoraMegaCullUniforms) options:MTLResourceStorageModeShared];
        r->restir_spatial_uniform_buf = [ctx.device newBufferWithLength:sizeof(PoraMegaCullUniforms) options:MTLResourceStorageModeShared];
        r->world_clusters_buf        = [ctx.device newBufferWithLength:PORA_MAX_INDIRECT_CMDS * sizeof(PoraMeshletClusterGpu) options:MTLResourceStorageModeShared];
        r->world_to_pool_buf         = [ctx.device newBufferWithLength:PORA_MAX_INDIRECT_CMDS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        r->pool_to_mesh_buf          = [ctx.device newBufferWithLength:PORA_MAX_POOL_CLUSTERS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        r->indirect_cluster_buf      = [ctx.device newBufferWithLength:PORA_MAX_INDIRECT_CMDS * sizeof(PoraIndirectClusterCmd) options:MTLResourceStorageModeShared];
        r->draw_counter_buf          = [ctx.device newBufferWithLength:64u options:MTLResourceStorageModeShared];
        r->bucket_info_buf           = [ctx.device newBufferWithLength:PORA_MAX_MESH_SLOTS * sizeof(PoraMeshBucketInfo) options:MTLResourceStorageModeShared];
        r->indirect_draw_args_buf    = [ctx.device newBufferWithLength:PORA_MAX_MESH_SLOTS * sizeof(MTLDrawIndexedPrimitivesIndirectArguments) options:MTLResourceStorageModeShared];
        r->cluster_indirect_args_buf = [ctx.device newBufferWithLength:PORA_MAX_POOL_CLUSTERS * sizeof(MTLDrawIndexedPrimitivesIndirectArguments) options:MTLResourceStorageModeShared];
        r->vsm_page_flags_buf        = [ctx.device newBufferWithLength:PORA_VSM_PAGES * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        r->restir_tmp_buf            = [ctx.device newBufferWithLength:PORA_RESTIR_TILES * sizeof(PoraLightReservoirGpu) options:MTLResourceStorageModeShared];
        r->restir_buf                = [ctx.device newBufferWithLength:PORA_RESTIR_TILES * sizeof(PoraLightReservoirGpu) options:MTLResourceStorageModeShared];
        r->hiz_buf                   = [ctx.device newBufferWithLength:PORA_RESTIR_TILES * sizeof(float) options:MTLResourceStorageModeShared];
        r->tile_depth_buf            = [ctx.device newBufferWithLength:PORA_RESTIR_TILES * sizeof(float) options:MTLResourceStorageModeShared];
        r->particle_sim_ubuf         = [ctx.device newBufferWithLength:sizeof(PoraParticleSimUniforms) options:MTLResourceStorageModeShared];
        r->emitter_buf               = [ctx.device newBufferWithLength:PORA_MAX_EMITTERS * sizeof(PoraParticleEmitterGpu) options:MTLResourceStorageModeShared];
        r->particle_alive_buf        = [ctx.device newBufferWithLength:16u options:MTLResourceStorageModeShared];
        r->bone_palettes_buf         = [ctx.device newBufferWithLength:PORA_MAX_SKIN_BONES * sizeof(PoraBoneMatGpu) options:MTLResourceStorageModeShared];
        r->sdf_occluders_buf         = [ctx.device newBufferWithLength:PORA_MAX_SDF_OCCLUDERS * sizeof(PoraSdfOccluderGpu) options:MTLResourceStorageModeShared];
        r->nanite_cull_ubuf          = [ctx.device newBufferWithLength:sizeof(PoraNaniteCullParams) options:MTLResourceStorageModeShared];
        r->nanite_cull_pcg_ubuf      = [ctx.device newBufferWithLength:sizeof(PoraNaniteCullParams) options:MTLResourceStorageModeShared];
        r->pcg_scatter_ubuf          = [ctx.device newBufferWithLength:sizeof(PoraPcgScatterParams) options:MTLResourceStorageModeShared];
        r->nanite_inst_buf           = [ctx.device newBufferWithLength:PORA_NANITE_INST_CAP * sizeof(PoraDrawInstance) options:MTLResourceStorageModeShared];
        r->nanite_prev_inst_buf      = [ctx.device newBufferWithLength:PORA_NANITE_INST_CAP * sizeof(PoraNanitePrevInstanceGpu) options:MTLResourceStorageModeShared];
        r->nanite_vis_tasks_buf      = [ctx.device newBufferWithLength:PORA_MAX_NANITE_VIS_CLUSTERS * sizeof(PoraNaniteDrawTaskGpu) options:MTLResourceStorageModePrivate];
        r->nanite_queues_buf         = [ctx.device newBufferWithLength:(PORA_MAX_NANITE_VIS_CLUSTERS * 2u) * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        r->nanite_counters_buf       = [ctx.device newBufferWithLength:PORA_NANITE_COUNTERS_UINTS * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        r->nb_svt_weights_ubuf       = [ctx.device newBufferWithLength:sizeof(PoraNbSvtWeightsUbo) options:MTLResourceStorageModeShared];
        {
            PoraBoneMatGpu *id_b = (PoraBoneMatGpu *)r->bone_palettes_buf.contents;
            for (uint32_t bi = 0; bi < PORA_MAX_SKIN_BONES; bi++) {
                id_b[bi] = (PoraBoneMatGpu){
                    .row0 = {1.0f, 0.0f, 0.0f, 0.0f},
                    .row1 = {0.0f, 1.0f, 0.0f, 0.0f},
                    .row2 = {0.0f, 0.0f, 1.0f, 0.0f},
                };
            }
            memset(r->sdf_occluders_buf.contents, 0, PORA_MAX_SDF_OCCLUDERS * sizeof(PoraSdfOccluderGpu));
        }

        if (ctx.hw_rt_supported) {
            MTLInstanceAccelerationStructureDescriptor *tlas_sz_d = [MTLInstanceAccelerationStructureDescriptor descriptor];
            tlas_sz_d.instanceCount = PORA_MAX_INSTANCES;
            tlas_sz_d.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeDefault;
            tlas_sz_d.usage = MTLAccelerationStructureUsagePreferFastBuild;
            MTLAccelerationStructureSizes tsz = [ctx.device accelerationStructureSizesWithDescriptor:tlas_sz_d];
            r->tlas = [ctx.device newAccelerationStructureWithSize:tsz.accelerationStructureSize];
            r->tlas_scratch_buf = [ctx.device newBufferWithLength:(tsz.buildScratchBufferSize > 256u ? tsz.buildScratchBufferSize : 256u)
                                                          options:MTLResourceStorageModePrivate];
            r->tlas_inst_desc_buf = [ctx.device newBufferWithLength:PORA_MAX_INSTANCES * sizeof(MTLAccelerationStructureInstanceDescriptor)
                                                            options:MTLResourceStorageModeShared];
            r->tlas_inst_map_buf = [ctx.device newBufferWithLength:PORA_MAX_INSTANCES * sizeof(uint32_t)
                                                           options:MTLResourceStorageModeShared];
            if (!r->tlas || !r->tlas_scratch_buf || !r->tlas_inst_desc_buf || !r->tlas_inst_map_buf) {
                ctx.hw_rt_supported = false;
            }
        }

        memset(r->restir_tmp_buf.contents, 0, PORA_RESTIR_TILES * sizeof(PoraLightReservoirGpu));
        memset(r->restir_buf.contents, 0, PORA_RESTIR_TILES * sizeof(PoraLightReservoirGpu));
        memset(r->emitter_buf.contents, 0, PORA_MAX_EMITTERS * sizeof(PoraParticleEmitterGpu));
        float *hz = (float *)r->hiz_buf.contents;
        float *td = (float *)r->tile_depth_buf.contents;
        for (uint32_t i = 0; i < PORA_RESTIR_TILES; i++) { hz[i] = 1.0f; td[i] = 1.0f; }

        if (ts_counter_set) {
            MTLCounterSampleBufferDescriptor *csbd = [[MTLCounterSampleBufferDescriptor alloc] init];
            csbd.counterSet = ts_counter_set;
            csbd.sampleCount = PORA_TS_SAMPLE_COUNT;
            csbd.storageMode = MTLStorageModeShared;
            csbd.label = @"PoraPassTimestamps";
            r->ts_sample_buf = [ctx.device newCounterSampleBufferWithDescriptor:csbd error:nil];
            if (!r->ts_sample_buf) ctx.has_gpu_timestamps = false;
        }
    }

    ctx.ready = true;
    return &ctx;
}

static int save_rgba_png(const uint8_t *rgba, uint32_t w, uint32_t h, const char *path) {
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) return -10;
    CGDataProviderRef dp = CGDataProviderCreateWithData(NULL, rgba, (size_t)w * (size_t)h * 4u, NULL);
    CGImageRef img = CGImageCreate(
        w, h, 8, 32, (size_t)w * 4u, cs,
        kCGBitmapByteOrderDefault | kCGImageAlphaPremultipliedLast,
        dp, NULL, false, kCGRenderingIntentDefault
    );
    CGDataProviderRelease(dp);
    CGColorSpaceRelease(cs);
    if (!img) return -11;

    NSString *nsPath = [NSString stringWithUTF8String:path];
    NSURL *url = [NSURL fileURLWithPath:nsPath];
    CGImageDestinationRef dest = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, (__bridge CFStringRef)UTTypePNG.identifier, 1, NULL);
    if (!dest) { CGImageRelease(img); return -12; }
    CGImageDestinationAddImage(dest, img, NULL);
    bool ok = CGImageDestinationFinalize(dest);
    CFRelease(dest);
    CGImageRelease(img);
    return ok ? 0 : -13;
}

// =============================================================================
// Cached Per-Mesh Apple Silicon Hardware Metal RT BLAS Pool (0 steady-state rebuilds!)
// =============================================================================
static uint32_t ensure_metal_rt_blas(
    PoraMetalCtx *ctx,
    id<MTLCommandBuffer> cb,
    bool use_uploaded,
    id<MTLBuffer> active_vbuf,
    id<MTLBuffer> active_ibuf,
    const PoraMeshDescriptorGpu *mesh_descs,
    uint32_t mesh_count
) {
    if (!ctx->hw_rt_supported || !active_vbuf || !active_ibuf || !mesh_descs || mesh_count == 0u) {
        return 0u;
    }
    if (ctx->rt_blas_array && ctx->rt_blas_count > 0u
        && ctx->rt_blas_built_for_uploaded == use_uploaded
        && (!use_uploaded || ctx->rt_blas_built_gen == ctx->pool_gen)) {
        return ctx->rt_blas_count;
    }

    NSMutableArray<id<MTLAccelerationStructure>> *arr = [NSMutableArray arrayWithCapacity:mesh_count];
    MTLPrimitiveAccelerationStructureDescriptor *descs[PORA_MAX_MESH_SLOTS];
    size_t scratch_offsets[PORA_MAX_MESH_SLOTS];
    uint32_t built_count = 0u;
    size_t total_scratch = 0u;

    for (uint32_t m = 0; m < PORA_MAX_MESH_SLOTS; m++) {
        ctx->rt_blas_mesh_to_idx[m] = UINT32_MAX;
        ctx->rt_blas[m] = nil;
    }

    for (uint32_t m = 0; m < mesh_count && m < PORA_MAX_MESH_SLOTS; m++) {
        uint32_t tri_cnt = mesh_descs[m].index_count / 3u;
        if (tri_cnt == 0u) continue;
        MTLAccelerationStructureTriangleGeometryDescriptor *geom = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        geom.vertexBuffer = active_vbuf;
        geom.vertexBufferOffset = 0;
        geom.vertexStride = sizeof(PoraVertexGpu);
        geom.vertexFormat = MTLAttributeFormatFloat3;
        geom.indexBuffer = active_ibuf;
        geom.indexBufferOffset = (NSUInteger)mesh_descs[m].first_index * sizeof(uint32_t);
        geom.indexType = MTLIndexTypeUInt32;
        geom.triangleCount = tri_cnt;
        geom.opaque = YES;

        MTLPrimitiveAccelerationStructureDescriptor *bd = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        bd.geometryDescriptors = @[geom];
        bd.usage = MTLAccelerationStructureUsageNone;

        MTLAccelerationStructureSizes bsz = [ctx->device accelerationStructureSizesWithDescriptor:bd];
        id<MTLAccelerationStructure> as = [ctx->device newAccelerationStructureWithSize:bsz.accelerationStructureSize];
        if (!as) continue;

        total_scratch = (total_scratch + 255u) & ~255ull;
        scratch_offsets[built_count] = total_scratch;
        total_scratch += (bsz.buildScratchBufferSize > 256u ? bsz.buildScratchBufferSize : 256u);

        descs[built_count] = bd;
        ctx->rt_blas[built_count] = as;
        ctx->rt_blas_mesh_to_idx[m] = built_count;
        [arr addObject:as];
        built_count++;
    }

    if (built_count == 0u) {
        ctx->rt_blas_array = nil;
        ctx->rt_blas_count = 0u;
        return 0u;
    }

    if (!ctx->rt_blas_scratch_buf || ctx->rt_blas_scratch_cap < total_scratch) {
        ctx->rt_blas_scratch_buf = [ctx->device newBufferWithLength:total_scratch options:MTLResourceStorageModePrivate];
        ctx->rt_blas_scratch_cap = ctx->rt_blas_scratch_buf ? total_scratch : 0u;
    }
    if (!ctx->rt_blas_scratch_buf) {
        ctx->rt_blas_array = nil;
        ctx->rt_blas_count = 0u;
        return 0u;
    }

    id<MTLAccelerationStructureCommandEncoder> ace = [cb accelerationStructureCommandEncoder];
    for (uint32_t bi = 0; bi < built_count; bi++) {
        [ace buildAccelerationStructure:ctx->rt_blas[bi]
                             descriptor:descs[bi]
                          scratchBuffer:ctx->rt_blas_scratch_buf
                    scratchBufferOffset:scratch_offsets[bi]];
    }
    [ace endEncoding];

    ctx->rt_blas_array = arr;
    ctx->rt_blas_count = built_count;
    ctx->rt_blas_built_for_uploaded = use_uploaded;
    ctx->rt_blas_built_gen = ctx->pool_gen;
    return built_count;
}

static void invert_mat4_cols_cpu(
    pora_f32x4 c0, pora_f32x4 c1, pora_f32x4 c2, pora_f32x4 c3,
    float out_cols[16]
) {
    float a00 = c0[0], a01 = c1[0], a02 = c2[0], a03 = c3[0];
    float a10 = c0[1], a11 = c1[1], a12 = c2[1], a13 = c3[1];
    float a20 = c0[2], a21 = c1[2], a22 = c2[2], a23 = c3[2];
    float a30 = c0[3], a31 = c1[3], a32 = c2[3], a33 = c3[3];
    float b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
    float b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
    float b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
    float b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
    float det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    float inv_det = (fabsf(det) > 1e-12f) ? (1.0f / det) : 0.0f;
    out_cols[0]  = ( a11*b11 - a12*b10 + a13*b09) * inv_det;
    out_cols[1]  = (-a10*b11 + a12*b08 - a13*b07) * inv_det;
    out_cols[2]  = ( a10*b10 - a11*b08 + a13*b06) * inv_det;
    out_cols[3]  = (-a10*b09 + a11*b07 - a12*b06) * inv_det;
    out_cols[4]  = (-a01*b11 + a02*b10 - a03*b09) * inv_det;
    out_cols[5]  = ( a00*b11 - a02*b08 + a03*b07) * inv_det;
    out_cols[6]  = (-a00*b10 + a01*b08 - a03*b06) * inv_det;
    out_cols[7]  = ( a00*b09 - a01*b07 + a02*b06) * inv_det;
    out_cols[8]  = ( a31*b05 - a32*b04 + a33*b03) * inv_det;
    out_cols[9]  = (-a30*b05 + a32*b02 - a33*b01) * inv_det;
    out_cols[10] = ( a30*b04 - a31*b02 + a33*b00) * inv_det;
    out_cols[11] = (-a30*b03 + a31*b01 - a32*b00) * inv_det;
    out_cols[12] = (-a21*b05 + a22*b04 - a23*b03) * inv_det;
    out_cols[13] = ( a20*b05 - a22*b02 + a23*b01) * inv_det;
    out_cols[14] = (-a20*b04 + a21*b02 - a23*b00) * inv_det;
    out_cols[15] = ( a20*b03 - a21*b01 + a22*b00) * inv_det;
}

static inline bool inst_is_skinned(const PoraDrawInstance *inst) {
    if (!inst || inst->metal_emit_flash[3] < 4096.0f) return false;
    uint32_t p = (uint32_t)llroundf(inst->metal_emit_flash[3]);
    return (((p >> 12u) & 0xFFFu) != 0u);
}

// =============================================================================
// Full Wave 6 9-Pass GPU-Driven Frame Encoder (Zero Per-Frame Allocations!)
// =============================================================================
// Draws the flat shapes from `first` up to `end` over a picture. False when the GPU has no memory for them.
static bool draw_flat_quads(PoraMetalCtx *ctx, id<MTLCommandBuffer> cb, PoraFrameRingSlot *slot, id<MTLTexture> target,
                            id<MTLRenderPipelineState> pso, id<MTLTexture> depth, size_t first, size_t end, id<MTLBuffer> uniforms, const float *shake) {
    if (first >= end) return true;
    size_t bytes = ctx->flat_quad_count * sizeof(PoraFlatQuadGpu);
    if (!slot->flat_quads_buf || slot->flat_quads_buf.length < bytes) {
        slot->flat_quads_buf = [ctx->device newBufferWithLength:bytes * 2u options:MTLResourceStorageModeShared];
    }
    if (!slot->flat_quads_buf || !ctx->flat_art_buf) return false;
    memcpy(slot->flat_quads_buf.contents, ctx->flat_quads, bytes);
    MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = target;
    rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
    [enc setRenderPipelineState:pso];
    [enc setVertexBuffer:uniforms offset:0 atIndex:0];
    [enc setVertexBuffer:slot->flat_quads_buf offset:first * sizeof(PoraFlatQuadGpu) atIndex:1];
    [enc setVertexBuffer:ctx->flat_art_buf offset:0 atIndex:2];
    [enc setFragmentBuffer:uniforms offset:0 atIndex:0];
    [enc setFragmentBuffer:slot->flat_quads_buf offset:first * sizeof(PoraFlatQuadGpu) atIndex:1];
    [enc setFragmentBuffer:ctx->flat_art_buf offset:0 atIndex:2];
    [enc setFragmentTexture:depth atIndex:3];
    if (pso == ctx->rays.effects_pso) {
        [enc setFragmentBytes:shake length:16u atIndex:15];
        [enc setFragmentTexture:ctx->rays.noise atIndex:35];
        [enc setFragmentSamplerState:ctx->rays.noise_sampler atIndex:5];
    }
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:end - first];
    [enc endEncoding];
    return true;
}

// =============================================================================
// Ray traced lighting of new games
// =============================================================================
static bool ray_buffer(PoraMetalCtx *ctx, id<MTLBuffer> __strong *buf, size_t bytes, MTLResourceOptions mode) {
    if (*buf && (*buf).length >= bytes) return true;
    *buf = [ctx->device newBufferWithLength:bytes + bytes / 2u options:mode];
    return *buf != nil;
}

static MTLPrimitiveAccelerationStructureDescriptor *ray_tree_desc(id<MTLBuffer> points, NSUInteger stride, id<MTLBuffer> indices, const PoraMeshDescriptorGpu *mesh,
                                                                  MTLAccelerationStructureUsage usage) {
    MTLAccelerationStructureTriangleGeometryDescriptor *g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    g.vertexBuffer = points;
    g.vertexStride = stride;
    g.vertexFormat = MTLAttributeFormatFloat3;
    g.indexBuffer = indices;
    g.indexBufferOffset = (NSUInteger)mesh->first_index * sizeof(uint32_t);
    g.indexType = MTLIndexTypeUInt32;
    g.triangleCount = mesh->index_count / 3u;
    g.opaque = YES;
    MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    d.geometryDescriptors = @[g];
    d.usage = usage;
    return d;
}

static uint64_t ray_mesh_hash(id<MTLBuffer> vbuf, const PoraMeshDescriptorGpu *mesh) {
    const PoraVertexGpu *v = (const PoraVertexGpu *)vbuf.contents + mesh->first_vertex;
    uint64_t h = fnv1a_bytes(14695981039346656037ull, mesh, sizeof(*mesh));
    for (uint32_t k = 0; k < 8u && mesh->vertex_count > 0u; k++) h = fnv1a_bytes(h, &v[(uint64_t)k * (mesh->vertex_count - 1u) / 7u], sizeof(PoraVertexGpu));
    return h;
}

static bool ray_shines(const PoraDrawInstance *i) { return i->metal_emit_flash[1] > 0.0f && i->albedo_rough[3] < 15.0f && !inst_is_skinned(i); }

// Traces the light of one picture. `false` when the GPU has no memory for it.
static bool encode_rays(PoraMetalCtx *ctx, id<MTLCommandBuffer> cb, PoraTargetSet *ts, PoraFrameRingSlot *slot, uint32_t ring_idx, const PoraFrameUniforms *u,
                        const PoraMeshDescriptorGpu *meshes, uint32_t mesh_count, const uint32_t *counts, const uint32_t *offsets,
                        id<MTLBuffer> vbuf, id<MTLBuffer> ibuf, id<MTLBuffer> skin_w, id<MTLBuffer> bones, uint32_t *out_trees, uint32_t *out_instances) {
    PoraRays *r = &ctx->rays;
    const PoraDrawInstance *insts = (const PoraDrawInstance *)slot->instance_buf.contents;
    if (!ray_buffer(ctx, &r->map[ring_idx], PORA_MAX_INSTANCES * sizeof(PoraRayInstance), MTLResourceStorageModeShared)
        || !ray_buffer(ctx, &r->emitters[ring_idx], PORA_RAY_EMITTERS * sizeof(PoraRayEmitter), MTLResourceStorageModeShared)) return false;
    for (uint32_t i = 0; i < 2u; i++) if (!ray_buffer(ctx, &r->probes[i], PORA_RAY_PROBES * PORA_RAY_PROBE_BYTES, MTLResourceStorageModePrivate)) return false;

    // Glowing things that rays aim at: the ones that give most light to what is looked at
    float weight[PORA_RAY_EMITTERS] = { 0.0f };
    uint32_t chosen[PORA_RAY_EMITTERS], emitter_count = 0u;
    for (uint32_t m = 0; m < mesh_count; m++) {
        for (uint32_t i = offsets[m]; i < offsets[m] + counts[m]; i++) {
            if (!ray_shines(&insts[i])) continue;
            float dx = insts[i].pos_yaw[0] - u->player_pos_aura[0], dy = insts[i].pos_yaw[1] - u->player_pos_aura[1], dz = insts[i].pos_yaw[2] - u->player_pos_aura[2];
            float s = insts[i].scale_mesh[0] + insts[i].scale_mesh[1] + insts[i].scale_mesh[2];
            float c = insts[i].albedo_rough[0] + insts[i].albedo_rough[1] + insts[i].albedo_rough[2];
            float w = c * insts[i].metal_emit_flash[1] * s * s / (4.0f + dx * dx + dy * dy + dz * dz);
            uint32_t at = emitter_count;
            if (emitter_count == PORA_RAY_EMITTERS) {
                if (w <= weight[emitter_count - 1u]) continue;
                at = emitter_count - 1u;
            } else emitter_count++;
            while (at > 0u && weight[at - 1u] < w) { weight[at] = weight[at - 1u]; chosen[at] = chosen[at - 1u]; at--; }
            weight[at] = w;
            chosen[at] = i;
        }
    }
    PoraRayEmitter *e = r->emitters[ring_idx].contents;
    for (uint32_t k = 0; k < emitter_count; k++) {
        const PoraDrawInstance *i = &insts[chosen[k]];
        float x = i->scale_mesh[0], y = i->scale_mesh[1], z = i->scale_mesh[2], glow = i->metal_emit_flash[1];
        // `emitter_radius` in the shader
        float radius = (fabsf(i->scale_mesh[3] - 40.0f) < 0.5f) ? sqrtf((x * y + y * z + z * x) * 0.5f / 3.14159265f) : (x + y + z) / 6.0f;
        e[k] = (PoraRayEmitter){ { i->pos_yaw[0], i->pos_yaw[1], i->pos_yaw[2], radius },
                                 { i->albedo_rough[0] * glow, i->albedo_rough[1] * glow, i->albedo_rough[2] * glow, 0.0f } };
    }

    // Two pictures are in flight. Without this the GPU sometimes traces the next one before it finishes this one, and then
    // one picture takes twice as long and the next none.
    if (!r->turn) r->turn = [ctx->device newEvent];
    if (!r->turn) return false;
    [cb encodeWaitForEvent:r->turn value:r->turns_done];

    // All meshes get ready when they arrive, so no picture has to wait for one that appears later
    const bool new_meshes = r->mesh_gen != ctx->pool_gen;
    if (new_meshes) for (uint32_t a = 0; a < PORA_RAY_ACTORS; a++) r->actors[a] = (PoraRayActor){0};
    r->mesh_gen = ctx->pool_gen;
    // Trees of new meshes, and which points each character needs
    MTLPrimitiveAccelerationStructureDescriptor *fresh[PORA_MAX_MESH_SLOTS];
    uint32_t fresh_mesh[PORA_MAX_MESH_SLOTS], fresh_count = 0u, actor_count = 0u, renew = UINT32_MAX;
    size_t scratch = 0u, posed_points = 0u;
    #define SCRATCH(bytes) (scratch = (scratch + 255u) & ~(size_t)255u, scratch += (bytes), scratch - (bytes))
    size_t fresh_at[PORA_MAX_MESH_SLOTS], actor_at[PORA_RAY_ACTORS];
    uint32_t actor_instance[PORA_RAY_ACTORS], actor_add[PORA_RAY_ACTORS], actor_mesh[PORA_RAY_ACTORS];
    for (uint32_t m = 0; m < mesh_count; m++) {
        if (meshes[m].index_count < 3u) continue;
        bool still = new_meshes;
        for (uint32_t i = offsets[m]; i < offsets[m] + counts[m]; i++) {
            if (!inst_is_skinned(&insts[i]) || actor_count >= PORA_RAY_ACTORS) { still = true; continue; }
            actor_instance[actor_count] = i;
            const uint32_t coarse = (m < ctx->ray_mesh_count && ctx->ray_meshes[m] < mesh_count) ? ctx->ray_meshes[m] : m;
            actor_mesh[actor_count] = coarse;
            actor_add[actor_count] = (posed_points > meshes[coarse].first_vertex) ? (uint32_t)(posed_points - meshes[coarse].first_vertex) : 0u;
            posed_points = (size_t)actor_add[actor_count] + meshes[coarse].first_vertex + meshes[coarse].vertex_count;
            actor_count++;
        }
        if (!still) continue;
        uint64_t hash = ray_mesh_hash(vbuf, &meshes[m]);
        if (r->trees[m] && r->tree_hash[m] == hash) continue;
        fresh[fresh_count] = ray_tree_desc(vbuf, sizeof(PoraVertexGpu), ibuf, &meshes[m], MTLAccelerationStructureUsageNone);
        MTLAccelerationStructureSizes s = [ctx->device accelerationStructureSizesWithDescriptor:fresh[fresh_count]];
        r->trees[m] = [ctx->device newAccelerationStructureWithSize:s.accelerationStructureSize];
        if (!r->trees[m]) return false;
        r->tree_hash[m] = hash;
        fresh_at[fresh_count] = SCRATCH(s.buildScratchBufferSize);
        fresh_mesh[fresh_count++] = m;
    }
    id<MTLBuffer> posed_before = r->posed;
    if (actor_count > 0u && !ray_buffer(ctx, &r->posed, posed_points * 32u, MTLResourceStorageModePrivate)) return false;
    if (!r->posed && !ray_buffer(ctx, &r->posed, 32u, MTLResourceStorageModePrivate)) return false;
    for (uint32_t a = 0; a < actor_count; a++) {
        PoraRayActor *c = &r->actors[a];
        uint32_t m = actor_mesh[a];
        if (!c->tree || c->mesh != m || c->add != actor_add[a] || r->posed != posed_before) {
            bool other = !c->tree || c->mesh != m;
            c->desc = ray_tree_desc(r->posed, 32u, ibuf, &meshes[m], MTLAccelerationStructureUsageRefit | MTLAccelerationStructureUsagePreferFastBuild);
            ((MTLAccelerationStructureTriangleGeometryDescriptor *)c->desc.geometryDescriptors[0]).vertexBufferOffset = (NSUInteger)actor_add[a] * 32u;
            MTLAccelerationStructureSizes s = [ctx->device accelerationStructureSizesWithDescriptor:c->desc];
            if (other) c->tree = [ctx->device newAccelerationStructureWithSize:s.accelerationStructureSize];
            if (!c->tree) return false;
            c->build_scratch = s.buildScratchBufferSize;
            c->refit_scratch = s.refitScratchBufferSize;
            c->mesh = m;
            c->add = actor_add[a];
            c->age = 0u;
        } else if (c->age >= PORA_RAY_REBUILD_EVERY && renew == UINT32_MAX) { renew = a; c->age = 0u; }
        actor_at[a] = SCRATCH(c->age == 0u ? c->build_scratch : c->refit_scratch);
    }
    #undef SCRATCH
    if (scratch > 0u && !ray_buffer(ctx, &r->scratch, scratch, MTLResourceStorageModePrivate)) return false;

    // Everything that stands in the world
    NSMutableArray<id<MTLAccelerationStructure>> *trees = [NSMutableArray arrayWithCapacity:mesh_count + actor_count];
    MTLAccelerationStructureInstanceDescriptor *d = slot->tlas_inst_desc_buf.contents;
    PoraRayInstance *map = r->map[ring_idx].contents;
    uint32_t total = 0u, actor = 0u;
    for (uint32_t m = 0; m < mesh_count; m++) {
        if (counts[m] == 0u || meshes[m].index_count < 3u) continue;
        uint32_t own = UINT32_MAX;
        for (uint32_t i = offsets[m]; i < offsets[m] + counts[m]; i++) {
            const PoraDrawInstance *inst = &insts[i];
            PoraRayInstance at = { i, 0u, 0u, meshes[m].first_index };
            uint32_t tree;
            if (actor < actor_count && actor_instance[actor] == i) {
                tree = (uint32_t)trees.count;
                [trees addObject:r->actors[actor].tree];
                at.add = actor_add[actor];
                at.kind = 1u;
                at.first_index = meshes[actor_mesh[actor]].first_index;
                actor++;
            } else {
                if (own == UINT32_MAX) { own = (uint32_t)trees.count; [trees addObject:r->trees[m]]; }
                tree = own;
            }
            PoraTurn turn = pora_turn(inst->pos_yaw[3], inst->metal_emit_flash[3]);
            float sx = inst->scale_mesh[0], sy = inst->scale_mesh[1], sz = inst->scale_mesh[2];
            MTLAccelerationStructureInstanceDescriptor v;
            memset(&v, 0, sizeof(v));
            v.transformationMatrix.columns[0] = MTLPackedFloat3Make(sx * turn.x[0], sx * turn.x[1], sx * turn.x[2]);
            v.transformationMatrix.columns[1] = MTLPackedFloat3Make(sy * turn.y[0], sy * turn.y[1], sy * turn.y[2]);
            v.transformationMatrix.columns[2] = MTLPackedFloat3Make(sz * turn.z[0], sz * turn.z[1], sz * turn.z[2]);
            v.transformationMatrix.columns[3] = MTLPackedFloat3Make(inst->pos_yaw[0], inst->pos_yaw[1], inst->pos_yaw[2]);
            v.options = MTLAccelerationStructureInstanceOptionOpaque;
            // `SOLID` in the shader is 1: what shines by itself stops no light
            v.mask = ray_shines(inst) ? 2u : 1u;
            v.accelerationStructureIndex = tree;
            d[total] = v;
            map[total++] = at;
        }
    }
    // The instances keep their order, so the number of an instance is also its place in `map`
    for (uint32_t k = 0; k < emitter_count; k++) if (chosen[k] < total && map[chosen[k]].instance == chosen[k]) map[chosen[k]].kind |= 2u;

    if (!r->noise) {
        MTLTextureDescriptor *nd = [[MTLTextureDescriptor alloc] init];
        nd.textureType = MTLTextureType3D;
        nd.pixelFormat = MTLPixelFormatRGBA8Snorm;
        nd.width = nd.height = nd.depth = PORA_RAY_NOISE;
        nd.storageMode = MTLStorageModePrivate;
        nd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        r->noise = [ctx->device newTextureWithDescriptor:nd];
        if (!r->noise) return false;
        id<MTLComputeCommandEncoder> bake = [cb computeCommandEncoder];
        [bake setComputePipelineState:r->noise_pso];
        [bake setTexture:r->noise atIndex:5];
        [bake dispatchThreadgroups:MTLSizeMake(PORA_RAY_NOISE / 4u, PORA_RAY_NOISE / 4u, PORA_RAY_NOISE / 4u) threadsPerThreadgroup:MTLSizeMake(4, 4, 4)];
        [bake endEncoding];
    }
    MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
    attach_compute_ts(ctx, cpd, slot, 16, MTLCounterDontSample);
    // Each character has points of its own
    cpd.dispatchType = MTLDispatchTypeConcurrent;
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDescriptor:cpd];
    [ce setComputePipelineState:r->pose_pso];
    [ce setBuffer:vbuf offset:0 atIndex:4];
    [ce setBuffer:skin_w offset:0 atIndex:11];
    [ce setBuffer:bones offset:0 atIndex:12];
    [ce setBuffer:r->posed offset:0 atIndex:14];
    for (uint32_t a = 0; a < actor_count; a++) {
        uint32_t m = actor_mesh[a], bits = (uint32_t)llroundf(insts[actor_instance[a]].metal_emit_flash[3]);
        // `unpack_instance_skin_base` in `pora_common.slang`
        uint32_t job[4] = { meshes[m].first_vertex, meshes[m].vertex_count, ((bits >> 12u) & 0xFFFu) - 1u, actor_add[a] };
        [ce setBytes:job length:sizeof(job) atIndex:15];
        [ce dispatchThreadgroups:MTLSizeMake((job[1] + 63u) / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    [ce endEncoding];

    id<MTLAccelerationStructureCommandEncoder> ae = [cb accelerationStructureCommandEncoder];
    for (uint32_t i = 0; i < fresh_count; i++) [ae buildAccelerationStructure:r->trees[fresh_mesh[i]] descriptor:fresh[i] scratchBuffer:r->scratch scratchBufferOffset:fresh_at[i]];
    for (uint32_t a = 0; a < actor_count; a++) {
        PoraRayActor *c = &r->actors[a];
        if (c->age == 0u) [ae buildAccelerationStructure:c->tree descriptor:c->desc scratchBuffer:r->scratch scratchBufferOffset:actor_at[a]];
        else [ae refitAccelerationStructure:c->tree descriptor:c->desc destination:c->tree scratchBuffer:r->scratch scratchBufferOffset:actor_at[a]];
        // Not all of them get a new tree in the same picture
        c->age = (c->age == 0u) ? 1u + a % PORA_RAY_REBUILD_EVERY : c->age + 1u;
    }
    [ae endEncoding];
    MTLInstanceAccelerationStructureDescriptor *wd = [MTLInstanceAccelerationStructureDescriptor descriptor];
    wd.instanceCount = total;
    wd.instanceDescriptorBuffer = slot->tlas_inst_desc_buf;
    wd.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeDefault;
    wd.instancedAccelerationStructures = trees;
    wd.usage = MTLAccelerationStructureUsagePreferFastBuild;
    ae = [cb accelerationStructureCommandEncoder];
    [ae buildAccelerationStructure:slot->tlas descriptor:wd scratchBuffer:slot->tlas_scratch_buf scratchBufferOffset:0];
    [ae endEncoding];

    PoraRayTargets *t = &ts->rays;
    if (!t->raw[0]) {
        MTLTextureDescriptor *half = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
            width:((uint32_t)u->viewport_counts[0] + 1u) / 2u height:((uint32_t)u->viewport_counts[1] + 1u) / 2u mipmapped:NO];
        half.storageMode = MTLStorageModePrivate;
        half.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        for (uint32_t i = 0; i < 5u; i++) {
            t->raw[i] = [ctx->device newTextureWithDescriptor:half];
            for (uint32_t k = 0; k < 2u; k++) {
                t->old[k][i] = [ctx->device newTextureWithDescriptor:half];
                if (i < 4u) t->smooth[k][i] = [ctx->device newTextureWithDescriptor:half];
                if (!t->raw[i] || !t->old[k][i] || (i < 4u && !t->smooth[k][i])) return false;
            }
        }
    }
    const bool first = !t->ready, first_probes = first && !r->going_on;
    cpd = [MTLComputePassDescriptor computePassDescriptor];
    attach_compute_ts(ctx, cpd, slot, MTLCounterDontSample, 17);
    // Programs that do not need each other run side by side; `STEP` waits for the ones before it
    cpd.dispatchType = MTLDispatchTypeConcurrent;
    #define STEP() [ce memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures]
    ce = [cb computeCommandEncoderWithDescriptor:cpd];
    __unsafe_unretained id<MTLResource> used[PORA_MAX_MESH_SLOTS + PORA_RAY_ACTORS];
    for (NSUInteger i = 0; i < trees.count; i++) used[i] = trees[i];
    if (trees.count > 0u) [ce useResources:used count:trees.count usage:MTLResourceUsageRead];
    [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
    [ce setBuffer:slot->instance_buf offset:0 atIndex:1];
    [ce setBuffer:slot->light_buf offset:0 atIndex:2];
    [ce setAccelerationStructure:slot->tlas atBufferIndex:3];
    [ce setBuffer:vbuf offset:0 atIndex:4];
    [ce setBuffer:ibuf offset:0 atIndex:5];
    [ce setBuffer:r->posed offset:0 atIndex:6];
    [ce setBuffer:r->map[ring_idx] offset:0 atIndex:7];
    [ce setBuffer:r->emitters[ring_idx] offset:0 atIndex:8];
    [ce setTexture:r->noise atIndex:35];
    [ce setSamplerState:r->noise_sampler atIndex:5];
    PoraRayParams par = { { 0u, 0u, emitter_count, 0u }, { { 0 } } };
    const int32_t half_size[3] = { 16, 4, 16 };
    const float probe_m[2] = { 0.8f, 2.0f }; // `PROBE_M` in the shader
    for (uint32_t g = 0; g < 2u; g++)
        for (uint32_t i = 0; i < 3u; i++) par.corner[g][i] = (int32_t)floorf(u->player_pos_aura[i] / probe_m[g]) - half_size[i];

    // Light that has bounced more than once
    for (uint32_t k = 0; k < (first_probes ? PORA_RAY_FIRST_PROBES : 1u); k++) {
        // The first round of the first picture knows no probes; every further one adds a bounce
        par.turn[1] = first_probes ? 1u : 0u;
        par.turn[3] = first_probes ? PORA_RAY_RENEWALS : r->probe_turn++ % PORA_RAY_RENEWALS;
        if (k == 0u && first_probes) par.turn[1] = 2u;
        [ce setComputePipelineState:r->probe_pso];
        [ce setBytes:&par length:sizeof(par) atIndex:13];
        [ce setBuffer:r->probes[r->probe_side] offset:0 atIndex:9];
        [ce setBuffer:r->probes[1u - r->probe_side] offset:0 atIndex:10];
        [ce dispatchThreadgroups:MTLSizeMake(PORA_RAY_PROBES / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
        r->probe_side = 1u - r->probe_side;
        if (first_probes) STEP();
    }
    // A running game reads the probes of the picture before while the new ones are worked out
    [ce setBuffer:r->probes[first_probes ? r->probe_side : 1u - r->probe_side] offset:0 atIndex:9];

    MTLSize groups = MTLSizeMake((t->raw[0].width + 7u) / 8u, (t->raw[0].height + 7u) / 8u, 1), eight = MTLSizeMake(8, 8, 1);
    for (uint32_t k = 0; k < (!first ? 1u : first_probes ? PORA_RAY_FIRST_ROUNDS : PORA_RAY_RESIZE_ROUNDS); k++) {
        par.turn[0] = t->count++;
        par.turn[1] = first ? 1u + (k > 0u ? 1u : 0u) : 0u;
        [ce setBytes:&par length:sizeof(par) atIndex:13];
        for (uint32_t i = 0; i < 5u; i++) [ce setTexture:t->raw[i] atIndex:i];
        // Light from all sides and mirrored light take turns: half of the texels each, so half as wide
        MTLSize half = first ? groups : MTLSizeMake((groups.width + 1u) / 2u, groups.height, 1);
        [ce setComputePipelineState:r->trace_pso];
        [ce dispatchThreadgroups:groups threadsPerThreadgroup:eight];
        [ce setComputePipelineState:r->around_pso];
        [ce dispatchThreadgroups:half threadsPerThreadgroup:eight];
        [ce setComputePipelineState:r->mirror_pso];
        [ce dispatchThreadgroups:half threadsPerThreadgroup:eight];
        STEP();
        [ce setComputePipelineState:r->remember_pso];
        for (uint32_t i = 0; i < 5u; i++) {
            [ce setTexture:t->old[1u - t->side][i] atIndex:i];
            [ce setTexture:t->raw[i] atIndex:25u + i];
            [ce setTexture:t->old[t->side][i] atIndex:30u + i];
        }
        [ce dispatchThreadgroups:groups threadsPerThreadgroup:eight];
        STEP();
        t->side = 1u - t->side;
    }
    // Bounced light goes to and fro between the two and ends in the second; the first keeps the rest
    [ce setComputePipelineState:r->smooth_pso];
    for (uint32_t k = 0; k < PORA_RAY_SMOOTH_STEPS; k++) {
        uint32_t gap[4] = { 1u << k, 0u, 0u, 0u };
        [ce setBytes:gap length:sizeof(gap) atIndex:15];
        for (uint32_t i = 0; i < 4u; i++) [ce setTexture:t->smooth[(i == 0u) ? k % 2u : 0u][i] atIndex:i];
        for (uint32_t i = 0; i < 5u; i++) [ce setTexture:(k == 0u || i == 4u) ? t->old[t->side][i] : t->smooth[(i == 0u) ? 1u - k % 2u : 0u][i] atIndex:25u + i];
        [ce dispatchThreadgroups:groups threadsPerThreadgroup:eight];
        STEP();
    }
    #undef STEP
    [ce endEncoding];
    t->ready = true;
    t->collected = first;
    slot->rt_pass_sampled = true;
    slot->sampled_pass_mask |= (1u << 8u);
    *out_trees = (uint32_t)trees.count;
    *out_instances = total;
    return true;
}

#include "pora_denoise.h"

// Which mesh rays meet where a character is drawn with mesh `i`: a simpler one with the same bones
int32_t pora_metal_upload_ray_meshes(const uint32_t *meshes, size_t count) {
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;
        if (count > PORA_MAX_MESH_SLOTS || (count > 0u && !meshes)) return -2;
        if (count > 0u) memcpy(ctx->ray_meshes, meshes, count * sizeof(uint32_t));
        ctx->ray_mesh_count = (uint32_t)count;
        return 0;
    }
}

// Hands the noise of traced light to MetalFX instead of `remember_cs` and four samples a pixel. 0 where there is none.
int32_t pora_metal_use_metalfx(void) {
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx || !small_can(ctx)) return 0;
        ctx->rays.want_small = true;
        return 1;
    }
}

int32_t pora_metal_can_trace(void) {
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        return (ctx && ctx->rays.trace_pso) ? 1 : 0;
    }
}

static int encode_wave5_frame(
    PoraMetalCtx *ctx,
    id<MTLCommandBuffer> cb,
    PoraTargetSet *ts,
    id<MTLTexture> final_out_tex,
    bool is_bgra,
    uint32_t ring_idx,
    const PoraFrameUniforms *uniforms,
    const PoraDrawInstance *instances,
    size_t instance_count,
    const PoraPointLightGpu *lights,
    size_t light_count,
    uint32_t *out_active_flags
) {
    PoraFrameRingSlot *slot = &ctx->ring[ring_idx];
    PoraFrameRingSlot *prev_slot = &ctx->ring[(ring_idx + 1u) % PORA_FRAME_RING_SLOTS];

    const bool use_uploaded_pool = (ctx->pool_mesh_count > 0u && ctx->pool_vbuf && ctx->pool_ibuf && ctx->pool_cbuf);
    const uint32_t mesh_count = use_uploaded_pool ? ctx->pool_mesh_count : PORA_BUILTIN_MESH_COUNT;
    const PoraMeshDescriptorGpu *mesh_descs = use_uploaded_pool ? ctx->pool_meshes : ctx->builtin_meshes;
    const PoraMeshletClusterGpu *pool_clusters = (use_uploaded_pool && ctx->pool_clusters_cpu && ctx->pool_cluster_count > 0u)
        ? ctx->pool_clusters_cpu : ctx->builtin_clusters_cpu;
    const uint32_t raw_pool_clusters = (use_uploaded_pool && ctx->pool_clusters_cpu && ctx->pool_cluster_count > 0u)
        ? ctx->pool_cluster_count : ctx->builtin_cluster_count;
    const uint32_t pool_cluster_count = raw_pool_clusters > PORA_MAX_POOL_CLUSTERS ? PORA_MAX_POOL_CLUSTERS : raw_pool_clusters;
    id<MTLBuffer> active_vbuf = use_uploaded_pool ? ctx->pool_vbuf : ctx->builtin_vbuf;
    id<MTLBuffer> active_ibuf = use_uploaded_pool ? ctx->pool_ibuf : ctx->builtin_ibuf;
    id<MTLBuffer> active_mbuf = use_uploaded_pool ? ctx->pool_mbuf : ctx->builtin_mbuf;
    const uint32_t active_v_count = use_uploaded_pool ? ctx->pool_vertex_count : ctx->builtin_vertex_count;

    // 1. Zero-alloc stack bucketing of DrawInstances directly into FrameRing instance_buf (up to 256 meshes)
    size_t clamped_insts = (instances && instance_count > 0u)
        ? (instance_count > PORA_MAX_INSTANCES ? PORA_MAX_INSTANCES : instance_count) : 0u;
    uint32_t counts[PORA_MAX_MESH_SLOTS] = {0};
    uint32_t offsets[PORA_MAX_MESH_SLOTS] = {0};
    uint32_t cursor[PORA_MAX_MESH_SLOTS] = {0};
    bool mesh_has_skinned[PORA_MAX_MESH_SLOTS] = {false};
    bool any_skinned = false;
    for (size_t i = 0; i < clamped_insts; i++) {
        int mk = (int)lroundf(instances[i].scale_mesh[3]);
        if (mk < 0 || (uint32_t)mk >= mesh_count) mk = 0;
        counts[mk]++;
        if (inst_is_skinned(&instances[i])) {
            mesh_has_skinned[mk] = true;
            any_skinned = true;
        }
    }
    uint32_t running = 0u;
    for (uint32_t m = 0; m < mesh_count; m++) {
        offsets[m] = running;
        cursor[m] = running;
        running += counts[m];
    }
    PoraDrawInstance *dst_insts = (PoraDrawInstance *)slot->instance_buf.contents;
    if (clamped_insts == 0u) {
        memset(dst_insts, 0, sizeof(PoraDrawInstance));
    } else {
        for (size_t i = 0; i < clamped_insts; i++) {
            int mk = (int)lroundf(instances[i].scale_mesh[3]);
            if (mk < 0 || (uint32_t)mk >= mesh_count) mk = 0;
            dst_insts[cursor[mk]++] = instances[i];
        }
    }

    // 2. Resolve Wave 7 RT policy (`z_int & 3u`) + RenderQualityPreset (`(z_int >> 2u) & 1u`, optional `PORA_QUALITY` override),
    //    GPU skinning buffers (`t11`/`t12`), and active `render_flags`
    PoraFrameUniforms u_gpu = *uniforms;
    {
        float pvp_sum = fabsf(u_gpu.prev_vp_col0[0]) + fabsf(u_gpu.prev_vp_col1[1])
                      + fabsf(u_gpu.prev_vp_col2[2]) + fabsf(u_gpu.prev_vp_col3[3]);
        if (pvp_sum < 1e-6f) {
            u_gpu.prev_vp_col0 = u_gpu.vp_col0;
            u_gpu.prev_vp_col1 = u_gpu.vp_col1;
            u_gpu.prev_vp_col2 = u_gpu.vp_col2;
            u_gpu.prev_vp_col3 = u_gpu.vp_col3;
        }
    }
    uint32_t z_int = (u_gpu.reserved0[2] >= 0.0f) ? (uint32_t)floorf(u_gpu.reserved0[2]) : 0u;
    uint32_t rt_policy = z_int & 3u;
    uint32_t quality_preset = (z_int >> 2u) & 1u;
    if (quality_preset == 0u) {
        const char *env_q = getenv("PORA_QUALITY");
        if (env_q && env_q[0] != '\0') {
            if (strcmp(env_q, "esports") == 0 || strcmp(env_q, "competitive") == 0
             || strcmp(env_q, "competitive_esports") == 0 || strcmp(env_q, "fast") == 0 || strcmp(env_q, "1") == 0) {
                quality_preset = 1u;
            }
        }
    }
    const bool is_esports = (quality_preset != 0u);
    const bool is_smooth = (is_esports && (z_int & 8u) != 0u);
    // The demo's fast preset has a small shadow map with only its hero and brutes; new games have the full one
    const bool small_shadows = is_esports && !is_smooth;
    // Rich lighting of new games: lamp shadows, dark corners and shine
    const bool is_rich = is_smooth && (z_int & 16u) != 0u;
    // New games ask for rays only where `pora_metal_can_trace` says yes
    const bool is_traced = is_rich && rt_policy != PORA_RT_POLICY_OFF;
    if (is_traced && !ctx->rays.trace_pso) {
        pora_gpu_error_set("this GPU has no ray tracing hardware");
        return -8;
    }
    if (rt_policy == PORA_RT_POLICY_AUTO && !is_esports) {
        const char *env_pol = getenv("PORA_RT_POLICY");
        if (env_pol && env_pol[0] != '\0') {
            if (strcmp(env_pol, "sw_sdf") == 0 || strcmp(env_pol, "sw") == 0 || strcmp(env_pol, "1") == 0) {
                rt_policy = PORA_RT_POLICY_FORCE_SW_SDF;
            } else if (strcmp(env_pol, "hw") == 0 || strcmp(env_pol, "hw_rt") == 0 || strcmp(env_pol, "2") == 0) {
                rt_policy = PORA_RT_POLICY_FORCE_HW_RT;
            } else if (strcmp(env_pol, "off") == 0 || strcmp(env_pol, "3") == 0) {
                rt_policy = PORA_RT_POLICY_OFF;
            }
        }
    }

    uint32_t orig_r0w = (u_gpu.reserved0[3] >= 0.0f) ? (uint32_t)llroundf(u_gpu.reserved0[3]) : 0u;
    uint32_t sdf_cnt_in = (orig_r0w >> 8u) & 0xFFu;
    uint32_t refl_q_in  = (orig_r0w >> 16u) & 0xFFu;
    uint32_t eff_sdf_cnt = (sdf_cnt_in > 0u) ? sdf_cnt_in : ctx->sdf_occluder_count;
    if (eff_sdf_cnt > PORA_MAX_SDF_OCCLUDERS) eff_sdf_cnt = PORA_MAX_SDF_OCCLUDERS;

    // Ensure skin_weights buffer is safely sized when skinned instances are present; 1-elem dummy when unskinned!
    if (any_skinned && ctx->skin_weight_count < active_v_count && active_v_count > 0u) {
        id<MTLBuffer> padded = [ctx->device newBufferWithLength:(size_t)active_v_count * sizeof(PoraSkinWeightGpu)
                                                        options:MTLResourceStorageModeShared];
        if (padded) {
            memset(padded.contents, 0, (size_t)active_v_count * sizeof(PoraSkinWeightGpu));
            if (ctx->skin_weights_buf && ctx->skin_weight_count > 0u) {
                memcpy(padded.contents, ctx->skin_weights_buf.contents, (size_t)ctx->skin_weight_count * sizeof(PoraSkinWeightGpu));
            }
            ctx->skin_weights_buf = padded;
            ctx->skin_weight_count = active_v_count;
        }
    }
    id<MTLBuffer> skin_w_buf = (ctx->skin_weights_buf && ctx->skin_weight_count > 0u) ? ctx->skin_weights_buf : ctx->dummy_skin_weights_buf;
    id<MTLBuffer> bone_p_buf = ctx->dummy_bone_palettes_buf;
    if (ctx->bone_palette_count > 0u && slot->bone_palettes_buf) {
        PoraBoneMatGpu *bm_dst = (PoraBoneMatGpu *)slot->bone_palettes_buf.contents;
        uint32_t bcnt = ctx->bone_palette_count;
        if (bcnt > PORA_MAX_SKIN_BONES) bcnt = PORA_MAX_SKIN_BONES;
        memcpy(bm_dst, ctx->bone_palettes, (size_t)bcnt * sizeof(PoraBoneMatGpu));
        for (uint32_t bi = bcnt; bi < PORA_MAX_SKIN_BONES; bi++) {
            bm_dst[bi] = (PoraBoneMatGpu){
                .row0 = {1.0f, 0.0f, 0.0f, 0.0f},
                .row1 = {0.0f, 1.0f, 0.0f, 0.0f},
                .row2 = {0.0f, 0.0f, 1.0f, 0.0f},
            };
        }
        bone_p_buf = slot->bone_palettes_buf;
    }
    id<MTLBuffer> sdf_occ_buf = ctx->dummy_sdf_occluders_buf;
    if (ctx->sdf_occluder_count > 0u && slot->sdf_occluders_buf) {
        uint32_t ocnt = ctx->sdf_occluder_count;
        if (ocnt > PORA_MAX_SDF_OCCLUDERS) ocnt = PORA_MAX_SDF_OCCLUDERS;
        memcpy(slot->sdf_occluders_buf.contents, ctx->sdf_occluders, (size_t)ocnt * sizeof(PoraSdfOccluderGpu));
        sdf_occ_buf = slot->sdf_occluders_buf;
    }

    // Determine RT execution mode: Native Metal HW RT (`rt_mode=2`) vs Deterministic SW SDF (`rt_mode=1`) vs Off (`0`)
    uint32_t rt_mode = PORA_RT_MODE_OFF;
    uint32_t active_blas_count = 0u;
    uint32_t active_tlas_instances = 0u;
    if (!is_esports && rt_policy != PORA_RT_POLICY_OFF) {
        bool want_hw = (rt_policy == PORA_RT_POLICY_AUTO || rt_policy == PORA_RT_POLICY_FORCE_HW_RT);
        if (want_hw && ctx->hw_rt_supported && clamped_insts > 0u) {
            uint32_t bcnt = ensure_metal_rt_blas(ctx, cb, use_uploaded_pool, active_vbuf, active_ibuf, mesh_descs, mesh_count);
            if (bcnt > 0u) {
                MTLAccelerationStructureInstanceDescriptor *idescs =
                    (MTLAccelerationStructureInstanceDescriptor *)slot->tlas_inst_desc_buf.contents;
                uint32_t *imap = (uint32_t *)slot->tlas_inst_map_buf.contents;
                uint32_t ti = 0u;
                for (uint32_t m = 0; m < mesh_count && ti < PORA_MAX_INSTANCES; m++) {
                    if (counts[m] == 0u) continue;
                    uint32_t bidx = ctx->rt_blas_mesh_to_idx[m];
                    if (bidx == UINT32_MAX) continue;
                    uint32_t mask = is_vsm_skip_mesh_id(m) ? 0x01u : 0x03u;
                    for (uint32_t k = 0; k < counts[m] && ti < PORA_MAX_INSTANCES; k++) {
                        uint32_t inst_idx = offsets[m] + k;
                        const PoraDrawInstance *inst = &dst_insts[inst_idx];
                        PoraTurn turn = pora_turn(inst->pos_yaw[3], inst->metal_emit_flash[3]);
                        float sx = inst->scale_mesh[0], sy_s = inst->scale_mesh[1], sz = inst->scale_mesh[2];
                        MTLAccelerationStructureInstanceDescriptor d;
                        memset(&d, 0, sizeof(d));
                        d.transformationMatrix.columns[0] = MTLPackedFloat3Make(sx * turn.x[0], sx * turn.x[1], sx * turn.x[2]);
                        d.transformationMatrix.columns[1] = MTLPackedFloat3Make(sy_s * turn.y[0], sy_s * turn.y[1], sy_s * turn.y[2]);
                        d.transformationMatrix.columns[2] = MTLPackedFloat3Make(sz * turn.z[0], sz * turn.z[1], sz * turn.z[2]);
                        d.transformationMatrix.columns[3] = MTLPackedFloat3Make(inst->pos_yaw[0], inst->pos_yaw[1], inst->pos_yaw[2]);
                        d.options = MTLAccelerationStructureInstanceOptionOpaque;
                        d.mask = mask;
                        d.intersectionFunctionTableOffset = 0u;
                        d.accelerationStructureIndex = bidx;
                        idescs[ti] = d;
                        imap[ti] = inst_idx;
                        ti++;
                    }
                }
                if (ti > 0u) {
                    rt_mode = PORA_RT_MODE_HW_METAL;
                    active_blas_count = bcnt;
                    active_tlas_instances = ti;
                    // Build TLAS right now (before Passes 0..4) so Metal finishes TLAS ahead of Pass 4B with zero bubble!
                    MTLInstanceAccelerationStructureDescriptor *tlasDesc = [MTLInstanceAccelerationStructureDescriptor descriptor];
                    tlasDesc.instanceCount = active_tlas_instances;
                    tlasDesc.instanceDescriptorBuffer = slot->tlas_inst_desc_buf;
                    tlasDesc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeDefault;
                    tlasDesc.instancedAccelerationStructures = ctx->rt_blas_array;
                    tlasDesc.usage = MTLAccelerationStructureUsagePreferFastBuild;
                    id<MTLAccelerationStructureCommandEncoder> tace = [cb accelerationStructureCommandEncoder];
                    [tace buildAccelerationStructure:slot->tlas
                                          descriptor:tlasDesc
                                       scratchBuffer:slot->tlas_scratch_buf
                                 scratchBufferOffset:0];
                    [tace endEncoding];
                }
            }
        }
        if (rt_mode == PORA_RT_MODE_OFF && ctx->rt_sdf_pso) {
            rt_mode = PORA_RT_MODE_SW_SDF;
        }
    }

    const bool use_nanite = (!is_esports
        && ctx->nanite_cluster_count > 0u && ctx->nanite_tri_count > 0u
        && ctx->nanite_clusters_buf && ctx->nanite_packed_tris_buf);
    const bool use_pcg = (use_nanite && !is_esports && ctx->pcg_scatter_pso != nil);
    const bool use_nb_svt = (!is_esports && ctx->nb_svt_block_count > 0u
        && ctx->nb_svt_blocks_w > 0u && ctx->nb_svt_blocks_h > 0u && ctx->nb_svt_blocks_buf);

    uint32_t active_flags = 0u;
    if (is_esports) {
        // Single-pass in-tile AgX Direct PBR (PORA_FLAG_HDR_POST = 0 eliminates FP16 HDR store + fullscreen post pass!)
        active_flags = PORA_FLAG_MEGA_GEOM | PORA_FLAG_VSM
                     | PORA_FLAG_CLUSTER_INDIRECT | PORA_FLAG_GPU_SKINNING
                     | PORA_FLAG_COMPETITIVE_ESPORTS;
        if (is_rich) active_flags |= PORA_FLAG_RC_GI_AO | PORA_FLAG_HDR_POST;
    } else {
        active_flags = PORA_FLAG_MEGA_GEOM | PORA_FLAG_VSM | PORA_FLAG_RESTIR
                     | PORA_FLAG_RC_GI_AO | PORA_FLAG_HDR_POST
                     | PORA_FLAG_GPU_PARTICLES | PORA_FLAG_SSR
                     | PORA_FLAG_CLUSTER_INDIRECT | PORA_FLAG_GPU_SKINNING;
    }
    if (ctx->svt_uploaded) active_flags |= PORA_FLAG_SVT_ATLAS;
    if (!is_esports && ctx->svt_normal_uploaded) active_flags |= PORA_FLAG_SVT_NORMAL;
    if (rt_mode != PORA_RT_MODE_OFF) active_flags |= PORA_FLAG_RT_SHADOWS_REFL;
    if (is_traced) rt_mode = PORA_RT_MODE_HW_METAL;
    if (rt_mode == PORA_RT_MODE_HW_METAL) active_flags |= PORA_FLAG_HW_RT_ACTIVE;
    if (use_nanite) {
        active_flags |= PORA_FLAG_NANITE_VISBUF;
        if (!is_esports) active_flags |= PORA_FLAG_TSR_MOTION;
    }
    if (use_pcg) active_flags |= PORA_FLAG_GPU_PCG;
    if (use_nb_svt) active_flags |= PORA_FLAG_NB_SVT;

    u_gpu.svt_params[3] = (float)active_flags;
    // The denoiser wants the camera in a place, not from everywhere at once like a flat game
    const bool is_small = is_traced && fabsf(u_gpu.vp_col0[3]) + fabsf(u_gpu.vp_col1[3]) + fabsf(u_gpu.vp_col2[3]) > 0.5f && ctx->rays.want_small;
    if (is_small && !small_ready(ctx, ts)) {
        pora_gpu_error_set("MetalFX has no denoiser for a picture of %ux%u", ts->width, ts->height);
        return -8;
    }
    const bool first_small = is_small && !ts->rays.ready;
    float shake[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    u_gpu.viewport_counts[0] = (float)(is_small ? ts->small.w : ts->width);
    u_gpu.viewport_counts[1] = (float)(is_small ? ts->small.h : ts->height);
    if (first_small) {
        u_gpu.prev_vp_col0 = u_gpu.vp_col0;
        u_gpu.prev_vp_col1 = u_gpu.vp_col1;
        u_gpu.prev_vp_col2 = u_gpu.vp_col2;
        u_gpu.prev_vp_col3 = u_gpu.vp_col3;
    }
    if (small_shadows) u_gpu.gi_vsm_params[0] = (float)PORA_VSM_ESPORTS_DIM;
    u_gpu.reserved0[3] = (float)((mesh_count & 0xFFu) | ((eff_sdf_cnt & 0xFFu) << 8u) | ((refl_q_in & 0xFFu) << 16u));
    if (out_active_flags) *out_active_flags = active_flags;
    slot->last_rt_mode = rt_mode;
    slot->last_rt_blas_count = active_blas_count;
    slot->last_rt_tlas_instances = active_tlas_instances;
    slot->sampled_pass_mask = 0u;
    slot->rt_pass_sampled = false;
    slot->nanite_active_this_frame = use_nanite;
    slot->pcg_active_this_frame = use_pcg;
    ctx->last_rt_mode = rt_mode;
    ctx->last_rt_blas_count = active_blas_count;
    ctx->last_rt_tlas_instances = active_tlas_instances;
    memcpy(slot->uniform_buf.contents, &u_gpu, sizeof(PoraFrameUniforms));
    // What happens to the full picture: shine over edges, tone mapping, panels and text
    id<MTLBuffer> full_uniforms = slot->uniform_buf;
    if (is_small) {
        if (!ray_buffer(ctx, &ctx->rays.full_uniforms[ring_idx], sizeof(PoraFrameUniforms), MTLResourceStorageModeShared)
            || !small_motion(ctx, ring_idx, instances, (uint32_t)clamped_insts, mesh_count, offsets, first_small)) {
            pora_gpu_error_set("the GPU has no memory for the denoiser");
            return -8;
        }
        full_uniforms = ctx->rays.full_uniforms[ring_idx];
        PoraFrameUniforms full = u_gpu;
        full.viewport_counts[0] = (float)ts->width;
        full.viewport_counts[1] = (float)ts->height;
        memcpy(full_uniforms.contents, &full, sizeof(full));
    }

    // 3. Copy PointLights & Particle Emitters directly into FrameRing buffers
    size_t clamped_lights = (lights && light_count > 0u)
        ? (light_count > PORA_MAX_LIGHTS ? PORA_MAX_LIGHTS : light_count) : 0u;
    if (clamped_lights > 0u) {
        memcpy(slot->light_buf.contents, lights, clamped_lights * sizeof(PoraPointLightGpu));
    } else {
        memset(slot->light_buf.contents, 0, sizeof(PoraPointLightGpu));
    }
    if (ctx->emitter_count > 0u) {
        memcpy(slot->emitter_buf.contents, ctx->emitters, (size_t)ctx->emitter_count * sizeof(PoraParticleEmitterGpu));
    }

    if (is_traced) {
        if (!encode_rays(ctx, cb, ts, slot, ring_idx, &u_gpu, mesh_descs, mesh_count, counts, offsets, active_vbuf, active_ibuf, skin_w_buf, bone_p_buf,
                         &active_blas_count, &active_tlas_instances)) {
            pora_gpu_error_set("the GPU has no memory for ray tracing");
            return -8;
        }
        ctx->last_rt_blas_count = slot->last_rt_blas_count = active_blas_count;
        ctx->last_rt_tlas_instances = slot->last_rt_tlas_instances = active_tlas_instances;
    } else ts->rays.ready = false;

    PoraMeshBucketInfo *buckets = (PoraMeshBucketInfo *)slot->bucket_info_buf.contents;
    for (uint32_t m = 0; m < mesh_count; m++) {
        buckets[m] = (PoraMeshBucketInfo){
            .first_index = mesh_descs[m].first_index,
            .index_count = mesh_descs[m].index_count,
            .instance_count = counts[m],
            .base_instance = offsets[m],
        };
    }

    // 4. Static VSM hash + Pass 0 (Wave 8 GPU Nanite Continuous Cut + Pre-Skin OR Legacy MegaCull)
    uint64_t static_vsm_hash = 14695981039346656037ull;
    static_vsm_hash = fnv1a_bytes(static_vsm_hash, &u_gpu.sun_vp_col0, sizeof(pora_f32x4) * 4u);
    static_vsm_hash = fnv1a_bytes(static_vsm_hash, &u_gpu.sun_dir_intensity, sizeof(pora_f32x4));
    static_vsm_hash = fnv1a_bytes(static_vsm_hash, &ctx->pool_gen, sizeof(ctx->pool_gen));
    static_vsm_hash = fnv1a_bytes(static_vsm_hash, &mesh_count, sizeof(mesh_count));
    for (uint32_t m = 0; m < mesh_count; m++) {
        if (counts[m] == 0u || is_vsm_skip_mesh_id(m) || is_dynamic_mesh_id(m) || mesh_has_skinned[m]) continue;
        static_vsm_hash = fnv1a_bytes(static_vsm_hash, &m, sizeof(m));
        static_vsm_hash = fnv1a_bytes(static_vsm_hash, &counts[m], sizeof(counts[m]));
        for (uint32_t k = 0; k < counts[m]; k++) {
            const PoraDrawInstance *inst = &dst_insts[offsets[m] + k];
            float tilt = fminf(inst->metal_emit_flash[3], 0.0f);
            static_vsm_hash = fnv1a_bytes(static_vsm_hash, &inst->pos_yaw, sizeof(pora_f32x4) * 2u);
            static_vsm_hash = fnv1a_bytes(static_vsm_hash, &tilt, sizeof(tilt));
        }
    }

    memset(slot->draw_counter_buf.contents, 0, 64u);
    memset(slot->vsm_page_flags_buf.contents, 0, PORA_VSM_PAGES * sizeof(uint32_t));
    memset(slot->particle_alive_buf.contents, 0, 16u);

    uint32_t w_cnt = 0u;
    if (use_nanite) {
        // Populate VSM whole-mesh indirect draw args directly (zero GPU round-trip needed for VSM!)
        MTLDrawIndexedPrimitivesIndirectArguments *vsm_args =
            (MTLDrawIndexedPrimitivesIndirectArguments *)slot->indirect_draw_args_buf.contents;
        for (uint32_t m = 0; m < mesh_count; m++) {
            vsm_args[m] = (MTLDrawIndexedPrimitivesIndirectArguments){
                .indexCount = mesh_descs[m].index_count,
                .instanceCount = counts[m],
                .indexStart = mesh_descs[m].first_index,
                .baseVertex = 0,
                .baseInstance = 0,
            };
        }

        // Copy UNBUCKETED instances (1:1 caller order so `prev_instances[inst_id]` matches!)
        PoraDrawInstance *n_inst_dst = (PoraDrawInstance *)slot->nanite_inst_buf.contents;
        PoraNanitePrevInstanceGpu *n_prev_dst = (PoraNanitePrevInstanceGpu *)slot->nanite_prev_inst_buf.contents;
        if (clamped_insts == 0u) {
            memset(n_inst_dst, 0, sizeof(PoraDrawInstance));
            memset(n_prev_dst, 0, sizeof(PoraNanitePrevInstanceGpu));
        } else {
            memcpy(n_inst_dst, instances, clamped_insts * sizeof(PoraDrawInstance));
            if (ctx->nanite_prev_inst_buf && ctx->nanite_prev_inst_count > 0u) {
                uint32_t copy_n = ctx->nanite_prev_inst_count < (uint32_t)clamped_insts
                    ? ctx->nanite_prev_inst_count : (uint32_t)clamped_insts;
                memcpy(n_prev_dst, ctx->nanite_prev_inst_buf.contents, (size_t)copy_n * sizeof(PoraNanitePrevInstanceGpu));
                for (size_t i = copy_n; i < clamped_insts; i++) {
                    n_prev_dst[i].prev_pos_yaw = instances[i].pos_yaw;
                    n_prev_dst[i].prev_scale_pad = instances[i].scale_mesh;
                    n_prev_dst[i].prev_scale_pad[3] = fminf(instances[i].metal_emit_flash[3], 0.0f);
                }
            } else if (ctx->has_auto_prev && ctx->auto_prev_inst_count == (uint32_t)clamped_insts) {
                memcpy(n_prev_dst, ctx->auto_prev_insts, clamped_insts * sizeof(PoraNanitePrevInstanceGpu));
            } else {
                for (size_t i = 0; i < clamped_insts; i++) {
                    n_prev_dst[i].prev_pos_yaw = instances[i].pos_yaw;
                    n_prev_dst[i].prev_scale_pad = instances[i].scale_mesh;
                    n_prev_dst[i].prev_scale_pad[3] = fminf(instances[i].metal_emit_flash[3], 0.0f);
                }
            }
            for (size_t i = 0; i < clamped_insts; i++) {
                ctx->auto_prev_insts[i].prev_pos_yaw = instances[i].pos_yaw;
                ctx->auto_prev_insts[i].prev_scale_pad = instances[i].scale_mesh;
                ctx->auto_prev_insts[i].prev_scale_pad[3] = fminf(instances[i].metal_emit_flash[3], 0.0f);
            }
            ctx->auto_prev_inst_count = (uint32_t)clamped_insts;
            ctx->has_auto_prev = true;
        }

        // Exact focal projection factor `proj_y = 0.5 * H * ||row1(VP)||`
        float row1_n = sqrtf(u_gpu.vp_col0[1] * u_gpu.vp_col0[1]
                           + u_gpu.vp_col1[1] * u_gpu.vp_col1[1]
                           + u_gpu.vp_col2[1] * u_gpu.vp_col2[1]);
        float proj_y = (row1_n > 0.1f) ? (0.5f * (float)ts->height * row1_n) : (1.09f * (float)ts->height);

        uint32_t max_cl_per_mesh = 0u;
        bool any_packed_dag = false;
        for (uint32_t m = 0; m < mesh_count; m++) {
            uint32_t cc = (mesh_descs[m].pad0 >> 16u) & 0xFFFFu;
            if (cc > 0u) {
                any_packed_dag = true;
                if (cc > max_cl_per_mesh) max_cl_per_mesh = cc;
            }
        }
        if (!any_packed_dag) max_cl_per_mesh = ctx->nanite_cluster_count;
        uint32_t total_pairs = (uint32_t)clamped_insts * max_cl_per_mesh;

        bool enable_hiz = ts->has_nanite_prev_depth;
        if (enable_hiz) {
            float vp_diff = 0.0f;
            for (int k = 0; k < 4; k++) {
                vp_diff += fabsf(u_gpu.vp_col0[k] - u_gpu.prev_vp_col0[k])
                         + fabsf(u_gpu.vp_col1[k] - u_gpu.prev_vp_col1[k])
                         + fabsf(u_gpu.vp_col2[k] - u_gpu.prev_vp_col2[k])
                         + fabsf(u_gpu.vp_col3[k] - u_gpu.prev_vp_col3[k]);
            }
            if (vp_diff > 0.08f) enable_hiz = false;
        }

        PoraNaniteCullParams ncp = {0};
        ncp.proj_err_sw_total[0] = proj_y;
        ncp.proj_err_sw_total[1] = 1.0f;
        ncp.proj_err_sw_total[2] = 32.0f;
        ncp.proj_err_sw_total[3] = (float)total_pairs;
        ncp.dims_limits[0] = ts->width;
        ncp.dims_limits[1] = ts->height;
        ncp.dims_limits[2] = PORA_MAX_NANITE_VIS_CLUSTERS;
        ncp.dims_limits[3] = active_v_count;
        ncp.counts_flags[0] = (uint32_t)clamped_insts;
        ncp.counts_flags[1] = mesh_count;
        ncp.counts_flags[2] = ctx->nanite_cluster_count;
        ncp.counts_flags[3] = enable_hiz ? 1u : 0u;
        memcpy(slot->nanite_cull_ubuf.contents, &ncp, sizeof(ncp));
        if (use_pcg) {
            PoraNaniteCullParams ncp_pcg = ncp;
            ncp_pcg.proj_err_sw_total[3] = (float)(PORA_PCG_MAX_INSTANCES * 80u);
            ncp_pcg.counts_flags[0] = PORA_PCG_MAX_INSTANCES;
            ncp_pcg.reserved_pad[0] = (float)clamped_insts;
            ncp_pcg.reserved_pad[1] = 80.0f;
            memcpy(slot->nanite_cull_pcg_ubuf.contents, &ncp_pcg, sizeof(ncp_pcg));

            PoraPcgScatterParams pcg_p;
            fill_pcg_scatter_params(&pcg_p, &u_gpu, instances, clamped_insts, mesh_count, ctx->nanite_mesh2_mat_slot);
            memcpy(slot->pcg_scatter_ubuf.contents, &pcg_p, sizeof(pcg_p));
        }
        memset(slot->nanite_counters_buf.contents, 0, PORA_NANITE_COUNTERS_UINTS * sizeof(uint32_t));

        PoraNbSvtWeightsUbo nbw = {0};
        if (use_nb_svt && ctx->nb_svt_weight_count > 0u) {
            uint32_t wc = ctx->nb_svt_weight_count > PORA_MAX_NB_SVT_MATERIALS
                ? PORA_MAX_NB_SVT_MATERIALS : ctx->nb_svt_weight_count;
            memcpy(nbw.mats, ctx->nb_svt_weights_cpu, (size_t)wc * sizeof(PoraNbSvtWeightsGpu));
        }
        nbw.atlas_dims[0] = use_nb_svt ? ctx->nb_svt_blocks_w : 0u;
        nbw.atlas_dims[1] = use_nb_svt ? ctx->nb_svt_blocks_h : 0u;
        nbw.atlas_dims[2] = use_nb_svt ? ctx->nb_svt_weight_count : 0u;
        nbw.atlas_dims[3] = use_nb_svt ? ctx->nb_svt_block_count : 0u;
        memcpy(slot->nb_svt_weights_ubuf.contents, &nbw, sizeof(nbw));

        PoraMegaCullUniforms cu = {0};
        cu.hiz_dims_cloth[2] = (float)PORA_GPU_CLOTH_VERTS;
        float dt_raw = u_gpu.reserved0[2] - floorf(fmaxf(u_gpu.reserved0[2], 0.0f));
        cu.hiz_dims_cloth[3] = (dt_raw > 0.0005f) ? dt_raw : (1.0f / 60.0f);
        memcpy(slot->cull_uniform_buf.contents, &cu, sizeof(cu));

        // PASS N0: Continuous Nanite DAG Cut + SW/HW Hybrid Split + Indirect Pre-Skinning + XPBD Cloth
        MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
        attach_compute_ts(ctx, cpd, slot, 0, 1);
        slot->sampled_pass_mask |= (1u << 0u);
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDescriptor:cpd];
        if (use_pcg) {
            [ce setComputePipelineState:ctx->pcg_scatter_pso];
            [ce setBuffer:slot->pcg_scatter_ubuf offset:0 atIndex:0];
            [ce setBuffer:slot->nanite_inst_buf offset:0 atIndex:1];
            [ce setBuffer:slot->nanite_prev_inst_buf offset:0 atIndex:2];
            [ce setBuffer:slot->nanite_counters_buf offset:0 atIndex:3];
            [ce dispatchThreadgroups:MTLSizeMake((PORA_PCG_MAX_INSTANCES + 63u) / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        if (total_pairs > 0u || use_pcg) {
            [ce setComputePipelineState:ctx->nanite_cull_pso];
            [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
            [ce setTexture:ts->nanite_merged_depth_tex atIndex:2];
            [ce setBuffer:slot->nanite_inst_buf offset:0 atIndex:3];
            [ce setBuffer:active_mbuf offset:0 atIndex:4];
            [ce setBuffer:ctx->nanite_clusters_buf offset:0 atIndex:5];
            [ce setBuffer:slot->nanite_vis_tasks_buf offset:0 atIndex:6];
            [ce setBuffer:slot->nanite_queues_buf offset:0 atIndex:7];
            [ce setBuffer:slot->nanite_counters_buf offset:0 atIndex:8];
            if (total_pairs > 0u) {
                [ce setBuffer:slot->nanite_cull_ubuf offset:0 atIndex:1];
                [ce dispatchThreadgroups:MTLSizeMake((total_pairs + 63u) / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            if (use_pcg) {
                if (total_pairs > 0u) [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [ce setBuffer:slot->nanite_cull_pcg_ubuf offset:0 atIndex:1];
                [ce dispatchThreadgroups:MTLSizeMake((PORA_PCG_MAX_INSTANCES * 80u + 63u) / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            if (any_skinned && total_pairs > 0u) {
                [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [ce setComputePipelineState:ctx->nanite_skin_pso];
                [ce setBuffer:slot->nanite_cull_ubuf offset:0 atIndex:1];
                [ce setBuffer:skin_w_buf offset:0 atIndex:9];
                [ce setBuffer:bone_p_buf offset:0 atIndex:10];
                [ce setBuffer:active_vbuf offset:0 atIndex:11];
                [ce dispatchThreadgroupsWithIndirectBuffer:slot->nanite_counters_buf
                                      indirectBufferOffset:20u
                                     threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        }
        [ce setComputePipelineState:ctx->xpbd_cloth_pso];
        [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
        [ce setBuffer:slot->cull_uniform_buf offset:0 atIndex:1];
        [ce setBuffer:ctx->cloth_particles_buf offset:0 atIndex:9];
        [ce dispatchThreadgroups:MTLSizeMake((PORA_GPU_CLOTH_VERTS + 63u) / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [ce endEncoding];
    } else {
        // Legacy Wave 5-7 CPU world-cluster expansion + GPU MegaCull + Indirect Builder
        PoraMeshletClusterGpu *w_clusters = (PoraMeshletClusterGpu *)slot->world_clusters_buf.contents;
        uint32_t *w_to_pool = (uint32_t *)slot->world_to_pool_buf.contents;
        uint32_t *pool_to_mesh = (uint32_t *)slot->pool_to_mesh_buf.contents;
        MTLDrawIndexedPrimitivesIndirectArguments *cl_args = (MTLDrawIndexedPrimitivesIndirectArguments *)slot->cluster_indirect_args_buf.contents;
        memset(cl_args, 0, (size_t)pool_cluster_count * sizeof(MTLDrawIndexedPrimitivesIndirectArguments));
        memset(pool_to_mesh, 0, (size_t)pool_cluster_count * sizeof(uint32_t));

        for (uint32_t m = 0; m < mesh_count; m++) {
            uint32_t fc = mesh_descs[m].first_cluster;
            uint32_t cc = mesh_descs[m].cluster_count;
            if (fc + cc > pool_cluster_count) cc = (fc < pool_cluster_count) ? (pool_cluster_count - fc) : 0u;
            for (uint32_t ci = 0; ci < cc; ci++) pool_to_mesh[fc + ci] = m;
            if (counts[m] == 0u) continue;

            for (uint32_t k = 0; k < counts[m]; k++) {
                const PoraDrawInstance *inst = &dst_insts[offsets[m] + k];
                const bool skinned = inst_is_skinned(inst);
                PoraTurn turn = pora_turn(inst->pos_yaw[3], inst->metal_emit_flash[3]);
                float sx = inst->scale_mesh[0], sy_s = inst->scale_mesh[1], sz = inst->scale_mesh[2];
                float max_s = fmaxf(fabsf(sx), fmaxf(fabsf(sy_s), fabsf(sz)));
                if (max_s < 1e-3f) max_s = 1.0f;
                float min_s = fminf(fabsf(sx), fminf(fabsf(sy_s), fabsf(sz)));
                float aniso_pad = (min_s < max_s * 0.72f) ? ((1.0f - min_s / max_s) * 0.10f) : 0.0f;
                bool extreme_aniso = (min_s < max_s * 0.15f);

                for (uint32_t ci = 0; ci < cc; ci++) {
                    uint32_t pcid = fc + ci;
                    if (w_cnt < PORA_MAX_INDIRECT_CMDS) {
                        PoraMeshletClusterGpu lc = pool_clusters[pcid];
                        float bx = lc.bound_sphere[0] * sx, by = lc.bound_sphere[1] * sy_s, bz = lc.bound_sphere[2] * sz;
                        float wx = pora_turned(&turn, 0, bx, by, bz) + inst->pos_yaw[0];
                        float wy = pora_turned(&turn, 1, bx, by, bz) + inst->pos_yaw[1];
                        float wz = pora_turned(&turn, 2, bx, by, bz) + inst->pos_yaw[2];
                        float wr = fmaxf(lc.bound_sphere[3] * max_s, 0.05f);
                        if (skinned) wr *= 1.35f;

                        float px = lc.lod_parent_sphere[0] * sx, py = lc.lod_parent_sphere[1] * sy_s, pz = lc.lod_parent_sphere[2] * sz;
                        float wpx = pora_turned(&turn, 0, px, py, pz) + inst->pos_yaw[0];
                        float wpy = pora_turned(&turn, 1, px, py, pz) + inst->pos_yaw[1];
                        float wpz = pora_turned(&turn, 2, px, py, pz) + inst->pos_yaw[2];

                        float ax = lc.cone_axis_cutoff[0] / fmaxf(fabsf(sx), 1e-3f);
                        float ay = lc.cone_axis_cutoff[1] / fmaxf(fabsf(sy_s), 1e-3f);
                        float az = lc.cone_axis_cutoff[2] / fmaxf(fabsf(sz), 1e-3f);
                        float alen = sqrtf(ax * ax + ay * ay + az * az);
                        if (alen > 1e-4f) { ax /= alen; ay /= alen; az /= alen; }
                        float wax = pora_turned(&turn, 0, ax, ay, az);
                        float way = pora_turned(&turn, 1, ax, ay, az);
                        float waz = pora_turned(&turn, 2, ax, ay, az);
                        float c_cutoff = (skinned || extreme_aniso) ? 1.0f : fminf(1.0f, lc.cone_axis_cutoff[3] + aniso_pad);

                        uint32_t packed = (uint32_t)fmaxf(0.0f, floorf(lc.index_lod_err[2] + 0.5f));
                        uint32_t lod = packed & 7u;
                        float local_pr = (packed >= 8u) ? ((float)(packed >> 3u) / 256.0f) : lc.bound_sphere[3];
                        float world_pr = fminf(fmaxf(local_pr * max_s * (skinned ? 1.35f : 1.0f), wr), 8190.0f);
                        float new_packed = (float)lod + floorf(world_pr * 256.0f + 0.5f) * 8.0f;

                        w_clusters[w_cnt] = (PoraMeshletClusterGpu){
                            .bound_sphere = {wx, wy, wz, wr},
                            .cone_axis_cutoff = {wax, way, waz, c_cutoff},
                            .lod_parent_sphere = {wpx, wpy, wpz, lc.lod_parent_sphere[3] * max_s},
                            .index_lod_err = {lc.index_lod_err[0], lc.index_lod_err[1], new_packed, lc.index_lod_err[3] * max_s},
                        };
                        w_to_pool[w_cnt] = pcid;
                        w_cnt++;
                    } else {
                        uint32_t c_start = (uint32_t)pool_clusters[pcid].index_lod_err[0];
                        uint32_t c_cnt = (uint32_t)pool_clusters[pcid].index_lod_err[1];
                        uint32_t m_start = mesh_descs[m].first_index;
                        uint32_t m_end = m_start + mesh_descs[m].index_count;
                        if (mesh_descs[m].index_count == 0u || (c_start >= m_start && (c_start + c_cnt) <= m_end)) {
                            cl_args[pcid] = (MTLDrawIndexedPrimitivesIndirectArguments){
                                .indexCount = c_cnt,
                                .instanceCount = counts[m],
                                .indexStart = c_start,
                                .baseVertex = 0,
                                .baseInstance = 0,
                            };
                        }
                    }
                }
            }
        }

        PoraMegaCullUniforms cu = {0};
        cu.cam_pos_proj_scale[0] = u_gpu.camera_pos_time[0];
        cu.cam_pos_proj_scale[1] = u_gpu.camera_pos_time[1];
        cu.cam_pos_proj_scale[2] = u_gpu.camera_pos_time[2];
        cu.cam_pos_proj_scale[3] = (float)ts->height * 0.85f;
        cu.error_thresh_counts[0] = 1.0f;
        cu.error_thresh_counts[1] = (float)w_cnt;
        cu.error_thresh_counts[2] = (float)PORA_MAX_INDIRECT_CMDS;
        cu.error_thresh_counts[3] = (float)(ctx->frame_seq & 0xFFFFu);
        cu.hiz_dims_cloth[0] = (float)PORA_RESTIR_COLS;
        cu.hiz_dims_cloth[1] = (float)PORA_RESTIR_ROWS;
        cu.hiz_dims_cloth[2] = (float)PORA_GPU_CLOTH_VERTS;
        float dt_raw = u_gpu.reserved0[2] - floorf(fmaxf(u_gpu.reserved0[2], 0.0f));
        cu.hiz_dims_cloth[3] = (dt_raw > 0.0005f) ? dt_raw : (1.0f / 60.0f);
        memcpy(slot->cull_uniform_buf.contents, &cu, sizeof(cu));

        MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
        attach_compute_ts(ctx, cpd, slot, 0, 1);
        slot->sampled_pass_mask |= (1u << 0u);
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDescriptor:cpd];
        if (w_cnt > 0u) {
            [ce setComputePipelineState:ctx->mega_cull_pso];
            [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
            [ce setBuffer:slot->cull_uniform_buf offset:0 atIndex:1];
            [ce setBuffer:slot->world_clusters_buf offset:0 atIndex:2];
            [ce setBuffer:(ts->has_prev_frame && !is_esports ? prev_slot->hiz_buf : slot->hiz_buf) offset:0 atIndex:3];
            [ce setBuffer:slot->indirect_cluster_buf offset:0 atIndex:4];
            [ce setBuffer:slot->draw_counter_buf offset:0 atIndex:5];
            [ce setBuffer:slot->light_buf offset:0 atIndex:6];
            [ce setBuffer:prev_slot->restir_buf offset:0 atIndex:7];
            [ce setBuffer:slot->restir_buf offset:0 atIndex:8];
            [ce setBuffer:ctx->cloth_particles_buf offset:0 atIndex:9];
            [ce dispatchThreadgroups:MTLSizeMake((w_cnt + 63u) / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        if (!is_esports) {
            [ce setComputePipelineState:ctx->xpbd_cloth_pso];
            [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
            [ce setBuffer:slot->cull_uniform_buf offset:0 atIndex:1];
            [ce setBuffer:ctx->cloth_particles_buf offset:0 atIndex:9];
            [ce dispatchThreadgroups:MTLSizeMake((PORA_GPU_CLOTH_VERTS + 63u) / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        uint32_t build_threads = (!is_esports && w_cnt > mesh_count) ? w_cnt : mesh_count;
        PoraIndirectBuildParams ibp = {
            .max_cmds = PORA_MAX_INDIRECT_CMDS,
            .bucket_count = mesh_count,
            .use_cluster_cmds = (!is_esports && w_cnt > 0u && pool_cluster_count > 0u) ? 1u : 0u,
            .pool_cluster_count = pool_cluster_count,
        };
        [ce setComputePipelineState:ctx->build_indirect_pso];
        [ce setBytes:&ibp length:sizeof(ibp) atIndex:0];
        [ce setBuffer:slot->bucket_info_buf offset:0 atIndex:1];
        [ce setBuffer:slot->indirect_cluster_buf offset:0 atIndex:2];
        [ce setBuffer:slot->draw_counter_buf offset:0 atIndex:3];
        [ce setBuffer:slot->indirect_draw_args_buf offset:0 atIndex:4];
        [ce setBuffer:slot->world_to_pool_buf offset:0 atIndex:5];
        [ce setBuffer:slot->pool_to_mesh_buf offset:0 atIndex:6];
        [ce setBuffer:slot->cluster_indirect_args_buf offset:0 atIndex:7];
        [ce dispatchThreadgroups:MTLSizeMake((build_threads + 63u) / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [ce endEncoding];
    }

    // =========================================================================
    // PASS 1: Static-vs-Dynamic Cached VSM (2048x2048 UltraAAA; lean 1024x1024 static+hero/brute in CompetitiveEsports!)
    // =========================================================================
    id<MTLTexture> active_vsm_tex = small_shadows ? ctx->vsm_esports_depth_tex : ctx->vsm_depth_tex;
    if (is_rich && !is_traced) {
        if (!ctx->rich_shadow_tex) {
            MTLTextureDescriptor *rs = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                width:PORA_VSM_DIM height:PORA_VSM_DIM + PORA_LAMP_ROWS * PORA_LAMP_TILE_PX mipmapped:NO];
            rs.storageMode = MTLStorageModePrivate;
            rs.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            ctx->rich_shadow_tex = [ctx->device newTextureWithDescriptor:rs];
            if (!ctx->rich_shadow_tex) return -8;
            ctx->bounce_buf = [ctx->device newBufferWithLength:PORA_BOUNCE_TILES * 16u * 48u options:MTLResourceStorageModePrivate];
            if (!ctx->bounce_buf) return -8;
        }
        active_vsm_tex = ctx->rich_shadow_tex;
        size_t bytes = ctx->lamp_inst_count * sizeof(PoraDrawInstance);
        if (bytes > 0u && (!slot->lamp_inst_buf || slot->lamp_inst_buf.length < bytes)) {
            slot->lamp_inst_buf = [ctx->device newBufferWithLength:bytes * 2u options:MTLResourceStorageModeShared];
            if (!slot->lamp_inst_buf) return -8;
        }
        if (bytes > 0u) memcpy(slot->lamp_inst_buf.contents, ctx->lamp_insts, bytes);

        MTLRenderPassDescriptor *lamp_rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        lamp_rpd.depthAttachment.texture = active_vsm_tex;
        lamp_rpd.depthAttachment.loadAction = MTLLoadActionClear;
        lamp_rpd.depthAttachment.storeAction = MTLStoreActionStore;
        lamp_rpd.depthAttachment.clearDepth = 1.0;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:lamp_rpd];
        [enc setRenderPipelineState:ctx->lamp_pso];
        [enc setDepthStencilState:ctx->depth_write_state];
        [enc setCullMode:MTLCullModeNone];
        [enc setVertexBuffer:slot->uniform_buf offset:0 atIndex:0];
        [enc setVertexBuffer:slot->light_buf offset:0 atIndex:2];
        [enc setVertexBuffer:active_vbuf offset:0 atIndex:10];
        [enc setVertexBuffer:skin_w_buf offset:0 atIndex:11];
        [enc setVertexBuffer:bone_p_buf offset:0 atIndex:12];
        for (size_t i = 0; i < ctx->lamp_draw_count; i++) {
            PoraLampDrawGpu d = ctx->lamp_draws[i];
            if (d.mesh >= mesh_count) continue;
            if (i == 0u || ctx->lamp_draws[i - 1u].tile != d.tile) {
                [enc setViewport:(MTLViewport){(double)(d.tile % PORA_LAMP_COLS) * PORA_LAMP_TILE_PX, PORA_VSM_DIM + (double)(d.tile / PORA_LAMP_COLS) * PORA_LAMP_TILE_PX,
                                               PORA_LAMP_TILE_PX, PORA_LAMP_TILE_PX, 0.0, 1.0}];
            }
            [enc setVertexBuffer:slot->lamp_inst_buf offset:(NSUInteger)d.first * sizeof(PoraDrawInstance) atIndex:1];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:mesh_descs[d.mesh].index_count indexType:MTLIndexTypeUInt32
                           indexBuffer:active_ibuf indexBufferOffset:(NSUInteger)mesh_descs[d.mesh].first_index * sizeof(uint32_t) instanceCount:d.count];
        }
        [enc endEncoding];
    }
    // Rays need no shadow pictures
    if (!is_traced) {
        id<MTLTexture> vsm_static_tex = small_shadows ? ctx->vsm_esports_static_tex : ctx->vsm_static_depth_tex;
        uint32_t vsm_dim = small_shadows ? PORA_VSM_ESPORTS_DIM : PORA_VSM_DIM;
        bool static_dirty = small_shadows
            ? (!ctx->has_cached_esports_vsm || static_vsm_hash != ctx->cached_esports_vsm_hash)
            : (!ctx->has_cached_vsm || static_vsm_hash != ctx->cached_vsm_hash);
        slot->vsm_was_cached = !static_dirty;
        slot->sampled_pass_mask |= (1u << 1u);
        bool has_dynamic = false;
        if (!small_shadows) {
            for (uint32_t m = 0; m < mesh_count; m++) {
                if (counts[m] > 0u && !is_vsm_skip_mesh_id(m) && (is_dynamic_mesh_id(m) || mesh_has_skinned[m])) {
                    has_dynamic = true; break;
                }
            }
        }

        if (static_dirty) {
            MTLRenderPassDescriptor *sv_rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            sv_rpd.depthAttachment.texture = vsm_static_tex;
            sv_rpd.depthAttachment.loadAction = MTLLoadActionClear;
            sv_rpd.depthAttachment.storeAction = MTLStoreActionStore;
            sv_rpd.depthAttachment.clearDepth = 1.0;
            attach_render_ts(ctx, sv_rpd, slot, 2, has_dynamic ? MTLCounterDontSample : 3);

            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:sv_rpd];
            [enc setRenderPipelineState:ctx->vsm_pso];
            [enc setDepthStencilState:ctx->depth_write_state];
            [enc setCullMode:MTLCullModeBack];
            [enc setFrontFacingWinding:MTLWindingCounterClockwise];
            [enc setDepthBias:1.25f slopeScale:1.75f clamp:0.01f];
            [enc setVertexBuffer:slot->uniform_buf offset:0 atIndex:0];
            [enc setVertexBuffer:active_vbuf offset:0 atIndex:10];
            [enc setVertexBuffer:skin_w_buf offset:0 atIndex:11];
            [enc setVertexBuffer:bone_p_buf offset:0 atIndex:12];
            [enc setVertexTexture:ts->scene_depth_tex atIndex:3];
            [enc setVertexBuffer:slot->vsm_page_flags_buf offset:0 atIndex:4];
            for (uint32_t m = 0; m < mesh_count; m++) {
                if (counts[m] == 0u || is_vsm_skip_mesh_id(m) || is_dynamic_mesh_id(m) || mesh_has_skinned[m]) continue;
                [enc setVertexBuffer:slot->instance_buf offset:(NSUInteger)offsets[m] * sizeof(PoraDrawInstance) atIndex:1];
                [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                 indexType:MTLIndexTypeUInt32
                               indexBuffer:active_ibuf
                         indexBufferOffset:0
                            indirectBuffer:slot->indirect_draw_args_buf
                      indirectBufferOffset:(NSUInteger)m * sizeof(MTLDrawIndexedPrimitivesIndirectArguments)];
            }
            [enc endEncoding];
            if (small_shadows) {
                ctx->cached_esports_vsm_hash = static_vsm_hash;
                ctx->has_cached_esports_vsm = true;
            } else {
                ctx->cached_vsm_hash = static_vsm_hash;
                ctx->has_cached_vsm = true;
            }
        }

        if (small_shadows && !has_dynamic) {
            active_vsm_tex = vsm_static_tex;
            if (!static_dirty) slot->sampled_pass_mask &= ~(1u << 1u);
        } else {
            // Fast GPU DMA copy of cached static architecture shadow map -> active VSM atlas
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromTexture:vsm_static_tex
                      sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(vsm_dim, vsm_dim, 1)
                        toTexture:active_vsm_tex
                 destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
            [blit endEncoding];

            // Composite dynamic & skinned shadow casters onto active VSM atlas
            if (has_dynamic || !static_dirty) {
                MTLRenderPassDescriptor *dv_rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                dv_rpd.depthAttachment.texture = active_vsm_tex;
                dv_rpd.depthAttachment.loadAction = MTLLoadActionLoad;
                dv_rpd.depthAttachment.storeAction = MTLStoreActionStore;
                attach_render_ts(ctx, dv_rpd, slot, static_dirty ? MTLCounterDontSample : 2, 3);

                id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:dv_rpd];
                // Below it are the lamps
                [enc setViewport:(MTLViewport){0.0, 0.0, vsm_dim, vsm_dim, 0.0, 1.0}];
                if (has_dynamic) {
                    [enc setRenderPipelineState:ctx->vsm_pso];
                    [enc setDepthStencilState:ctx->depth_write_state];
                    [enc setCullMode:MTLCullModeBack];
                    [enc setFrontFacingWinding:MTLWindingCounterClockwise];
                    [enc setDepthBias:1.25f slopeScale:1.75f clamp:0.01f];
                    [enc setVertexBuffer:slot->uniform_buf offset:0 atIndex:0];
                    [enc setVertexBuffer:active_vbuf offset:0 atIndex:10];
                    [enc setVertexBuffer:skin_w_buf offset:0 atIndex:11];
                    [enc setVertexBuffer:bone_p_buf offset:0 atIndex:12];
                    [enc setVertexTexture:ts->scene_depth_tex atIndex:3];
                    [enc setVertexBuffer:slot->vsm_page_flags_buf offset:0 atIndex:4];
                    for (uint32_t m = 0; m < mesh_count; m++) {
                        if (counts[m] == 0u || is_vsm_skip_mesh_id(m)) continue;
                        if (small_shadows) {
                            if (m != 4u && m != 5u && (m < 12u || m > 15u)) continue;
                        } else if (!is_dynamic_mesh_id(m) && !mesh_has_skinned[m]) {
                            continue;
                        }
                        [enc setVertexBuffer:slot->instance_buf offset:(NSUInteger)offsets[m] * sizeof(PoraDrawInstance) atIndex:1];
                        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                         indexType:MTLIndexTypeUInt32
                                       indexBuffer:active_ibuf
                                 indexBufferOffset:0
                                    indirectBuffer:slot->indirect_draw_args_buf
                              indirectBufferOffset:(NSUInteger)m * sizeof(MTLDrawIndexedPrimitivesIndirectArguments)];
                    }
                }
                [enc endEncoding];
            }
        }
    }

    // =========================================================================
    // PASS N1 (Wave 8 Hybrid SW/HW VisBuffer) OR PASS 2 (Legacy Depth Prepass) + Hi-Z + VSM Feedback
    // =========================================================================
    id<MTLTexture> active_depth_tex = use_nanite ? ts->nanite_merged_depth_tex : ts->scene_depth_tex;
    if (use_nanite) {
        // PASS N1a: Non-Indexed Vertex-Pull HW VisBuffer (`nanite_hw_vis_pso`, 1x drawIndirect @ offset 32)
        {
            slot->sampled_pass_mask |= (1u << 9u);
            MTLRenderPassDescriptor *hw_rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            hw_rpd.colorAttachments[0].texture = ts->nanite_hw_vis_tex;
            hw_rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
            hw_rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            hw_rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
            hw_rpd.depthAttachment.texture = ts->nanite_hw_depth_tex;
            hw_rpd.depthAttachment.loadAction = MTLLoadActionClear;
            hw_rpd.depthAttachment.storeAction = MTLStoreActionStore;
            hw_rpd.depthAttachment.clearDepth = 1.0;
            attach_render_ts(ctx, hw_rpd, slot, 18, 19);

            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:hw_rpd];
            [enc setRenderPipelineState:ctx->nanite_hw_vis_pso];
            [enc setDepthStencilState:ctx->depth_write_state];
            [enc setCullMode:MTLCullModeBack];
            [enc setFrontFacingWinding:MTLWindingCounterClockwise];
            [enc setVertexBuffer:slot->uniform_buf offset:0 atIndex:0];
            [enc setVertexBuffer:slot->nanite_inst_buf offset:0 atIndex:1];
            [enc setVertexBuffer:ctx->nanite_clusters_buf offset:0 atIndex:2];
            [enc setVertexBuffer:slot->nanite_vis_tasks_buf offset:0 atIndex:3];
            [enc setVertexBuffer:slot->nanite_queues_buf offset:0 atIndex:4];
            [enc setVertexBuffer:active_vbuf offset:0 atIndex:5];
            [enc setVertexBuffer:ctx->nanite_packed_tris_buf offset:0 atIndex:6];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle
                 indirectBuffer:slot->nanite_counters_buf
           indirectBufferOffset:32u];
            [enc endEncoding];
        }

        // PASS N1b: 2-Pass 32-Bit Atomic SW Micro-Triangle Compute Rasterizer + Depth-Accurate Merge
        {
            // Fast Apple Silicon hardware DMA clear of SW VisBuffer (`0xFF` -> `0xFFFFFFFFu` empty depth; `0x00` -> `0u` empty vis ID)
            id<MTLBlitCommandEncoder> bce = [cb blitCommandEncoder];
            [bce fillBuffer:ts->nanite_sw_depth_buf range:NSMakeRange(0, ts->nanite_sw_depth_buf.length) value:0xFF];
            [bce fillBuffer:ts->nanite_sw_id_buf range:NSMakeRange(0, ts->nanite_sw_id_buf.length) value:0x00];
            [bce endEncoding];

            slot->sampled_pass_mask |= (1u << 10u);
            MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
            attach_compute_ts(ctx, cpd, slot, 20, 21);
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDescriptor:cpd];
            NSUInteger gx8 = (ts->width + 7u) / 8u;
            NSUInteger gy8 = (ts->height + 7u) / 8u;

            [ce setComputePipelineState:ctx->nanite_sw_depth_pso];
            [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
            [ce setBuffer:slot->nanite_inst_buf offset:0 atIndex:1];
            [ce setBuffer:ctx->nanite_clusters_buf offset:0 atIndex:2];
            [ce setBuffer:slot->nanite_vis_tasks_buf offset:0 atIndex:3];
            [ce setBuffer:slot->nanite_queues_buf offset:0 atIndex:4];
            [ce setBuffer:active_vbuf offset:0 atIndex:5];
            [ce setBuffer:ctx->nanite_packed_tris_buf offset:0 atIndex:6];
            [ce setBuffer:ts->nanite_sw_depth_buf offset:0 atIndex:7];
            [ce setBuffer:ts->nanite_sw_id_buf offset:0 atIndex:8];
            [ce dispatchThreadgroupsWithIndirectBuffer:slot->nanite_counters_buf
                                  indirectBufferOffset:48u
                                 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [ce setComputePipelineState:ctx->nanite_sw_vis_pso];
            [ce dispatchThreadgroupsWithIndirectBuffer:slot->nanite_counters_buf
                                  indirectBufferOffset:48u
                                 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [ce setComputePipelineState:ctx->nanite_vis_merge_pso];
            [ce setTexture:ts->nanite_merged_vis_tex atIndex:0];
            [ce setTexture:ts->nanite_merged_depth_tex atIndex:1];
            [ce setTexture:ts->nanite_hw_vis_tex atIndex:9];
            [ce setTexture:ts->nanite_hw_depth_tex atIndex:10];
            [ce dispatchThreadgroups:MTLSizeMake(gx8, gy8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [ce endEncoding];
        }

        // PASS 2B: Hi-Z Tile Downsample + VSM Feedback directly from canonical merged depth (UltraAAA only!)
        if (!is_esports) {
            slot->sampled_pass_mask |= (1u << 2u);
            MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
            attach_compute_ts(ctx, cpd, slot, 4, 5);
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDescriptor:cpd];
            [ce setComputePipelineState:ctx->hiz_down_pso];
            [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
            [ce setTexture:active_depth_tex atIndex:1];
            [ce setBuffer:slot->hiz_buf offset:0 atIndex:2];
            [ce setBuffer:slot->tile_depth_buf offset:0 atIndex:3];
            [ce dispatchThreadgroups:MTLSizeMake((PORA_RESTIR_COLS + 7u) / 8u, (PORA_RESTIR_ROWS + 7u) / 8u, 1)
               threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

            [ce setComputePipelineState:ctx->vsm_feedback_pso];
            [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
            [ce setBuffer:slot->instance_buf offset:0 atIndex:1];
            [ce setBuffer:skin_w_buf offset:0 atIndex:11];
            [ce setBuffer:bone_p_buf offset:0 atIndex:12];
            [ce setTexture:active_depth_tex atIndex:3];
            [ce setBuffer:slot->vsm_page_flags_buf offset:0 atIndex:4];
            NSUInteger fb_x = (((ts->width + 3u) / 4u) + 7u) / 8u;
            NSUInteger fb_y = (((ts->height + 3u) / 4u) + 7u) / 8u;
            [ce dispatchThreadgroups:MTLSizeMake(fb_x, fb_y, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [ce endEncoding];
        }
    } else if (is_traced) {
        // Rays need no depth of the picture, and the picture hands its own to the effects
    } else if (!is_esports || is_rich) {
        slot->sampled_pass_mask |= (1u << 2u);
        MTLRenderPassDescriptor *dp_rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        dp_rpd.depthAttachment.texture = ts->scene_depth_tex;
        dp_rpd.depthAttachment.loadAction = MTLLoadActionClear;
        dp_rpd.depthAttachment.storeAction = MTLStoreActionStore;
        dp_rpd.depthAttachment.clearDepth = 1.0;
        attach_render_ts(ctx, dp_rpd, slot, 4, MTLCounterDontSample);

        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:dp_rpd];
        [enc setRenderPipelineState:ctx->depth_prepass_pso];
        [enc setDepthStencilState:ctx->depth_write_state];
        [enc setCullMode:MTLCullModeBack];
        [enc setFrontFacingWinding:MTLWindingCounterClockwise];
        [enc setVertexBuffer:slot->uniform_buf offset:0 atIndex:0];
        [enc setVertexBuffer:slot->light_buf offset:0 atIndex:2];
        [enc setVertexBuffer:slot->restir_buf offset:0 atIndex:8];
        [enc setVertexBuffer:active_vbuf offset:0 atIndex:10];
        [enc setVertexBuffer:skin_w_buf offset:0 atIndex:11];
        [enc setVertexBuffer:bone_p_buf offset:0 atIndex:12];
        [enc setVertexTexture:ctx->vsm_depth_tex atIndex:3];
        [enc setVertexSamplerState:ctx->linear_clamp_sampler atIndex:4];
        [enc setVertexTexture:ctx->fallback_black_tex atIndex:5];
        [enc setVertexTexture:ctx->svt_atlas_tex atIndex:6];
        [enc setVertexTexture:ctx->svt_indirection_tex atIndex:7];
        [enc setVertexTexture:ctx->svt_normal_tex atIndex:9];
        [enc setVertexTexture:ctx->fallback_rt_tex atIndex:10];
        for (uint32_t pass_ord = 0u; pass_ord < 2u; pass_ord++) {
            for (uint32_t m = 0; m < mesh_count; m++) {
                if (counts[m] == 0u) continue;
                bool is_terrain = (m <= 3u);
                if ((pass_ord == 0u && is_terrain) || (pass_ord == 1u && !is_terrain)) continue;
                [enc setVertexBuffer:slot->instance_buf offset:(NSUInteger)offsets[m] * sizeof(PoraDrawInstance) atIndex:1];
                [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                 indexType:MTLIndexTypeUInt32
                               indexBuffer:active_ibuf
                         indexBufferOffset:0
                            indirectBuffer:slot->indirect_draw_args_buf
                      indirectBufferOffset:(NSUInteger)m * sizeof(MTLDrawIndexedPrimitivesIndirectArguments)];
            }
        }
        [enc endEncoding];

        MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
        attach_compute_ts(ctx, cpd, slot, MTLCounterDontSample, 5);
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDescriptor:cpd];
        if (is_rich) {
            // How open the surroundings of each point are, then without its 4x4 pattern
            id<MTLTexture> steps[2][2] = {{ts->gi_ao_raw_tex, ctx->fallback_black_tex}, {ts->gi_ao_merged_tex, ts->gi_ao_raw_tex}};
            [ce setComputePipelineState:ctx->bounce_pso];
            [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
            [ce setBuffer:slot->light_buf offset:0 atIndex:2];
            [ce setTexture:active_vsm_tex atIndex:6];
            [ce setBuffer:ctx->bounce_buf offset:0 atIndex:7];
            [ce dispatchThreadgroups:MTLSizeMake(1, PORA_BOUNCE_TILES, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
            for (uint32_t k = 0; k < 2u; k++) {
                [ce setComputePipelineState:(k == 0u ? ctx->occlusion_pso : ctx->occlusion_blur_pso)];
                [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
                [ce setTexture:steps[k][0] atIndex:0];
                [ce setTexture:active_depth_tex atIndex:3];
                [ce setTexture:steps[k][1] atIndex:4];
                [ce setBuffer:ctx->bounce_buf offset:0 atIndex:8];
                [ce dispatchThreadgroups:MTLSizeMake((ts->gi_ao_raw_tex.width + 7u) / 8u, (ts->gi_ao_raw_tex.height + 7u) / 8u, 1)
                   threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            }
        } else {
        [ce setComputePipelineState:ctx->hiz_down_pso];
        [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
        [ce setTexture:active_depth_tex atIndex:1];
        [ce setBuffer:slot->hiz_buf offset:0 atIndex:2];
        [ce setBuffer:slot->tile_depth_buf offset:0 atIndex:3];
        [ce dispatchThreadgroups:MTLSizeMake((PORA_RESTIR_COLS + 7u) / 8u, (PORA_RESTIR_ROWS + 7u) / 8u, 1)
           threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

        [ce setComputePipelineState:ctx->vsm_feedback_pso];
        [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
        [ce setBuffer:slot->instance_buf offset:0 atIndex:1];
        [ce setBuffer:skin_w_buf offset:0 atIndex:11];
        [ce setBuffer:bone_p_buf offset:0 atIndex:12];
        [ce setTexture:active_depth_tex atIndex:3];
        [ce setBuffer:slot->vsm_page_flags_buf offset:0 atIndex:4];
        NSUInteger fb_x = (((ts->width + 3u) / 4u) + 7u) / 8u;
        NSUInteger fb_y = (((ts->height + 3u) / 4u) + 7u) / 8u;
        [ce dispatchThreadgroups:MTLSizeMake(fb_x, fb_y, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        }
        [ce endEncoding];
    }

    // =========================================================================
    // PASS 3: GPU ReSTIR DI MegaLights (Legacy non-Nanite UltraAAA only)
    // =========================================================================
    if (!is_esports && !use_nanite) {
        slot->sampled_pass_mask |= (1u << 3u);
        PoraMegaCullUniforms ru = {0};
        ru.cam_pos_proj_scale[0] = u_gpu.camera_pos_time[0];
        ru.cam_pos_proj_scale[1] = u_gpu.camera_pos_time[1];
        ru.cam_pos_proj_scale[2] = u_gpu.camera_pos_time[2];
        ru.cam_pos_proj_scale[3] = 0.0018f;
        ru.error_thresh_counts[0] = 0.0f;
        ru.error_thresh_counts[1] = (float)w_cnt;
        ru.error_thresh_counts[2] = (float)clamped_lights;
        ru.error_thresh_counts[3] = (float)(ctx->frame_seq & 0xFFFFu);
        ru.hiz_dims_cloth[0] = (float)PORA_RESTIR_COLS;
        ru.hiz_dims_cloth[1] = (float)PORA_RESTIR_ROWS;
        ru.hiz_dims_cloth[2] = ts->has_prev_frame ? 1.0f : 0.0f;
        ru.hiz_dims_cloth[3] = 1.0f / 60.0f;
        memcpy(slot->restir_uniform_buf.contents, &ru, sizeof(ru));

        ru.error_thresh_counts[0] = 1.0f;
        memcpy(slot->restir_spatial_uniform_buf.contents, &ru, sizeof(ru));

        MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
        attach_compute_ts(ctx, cpd, slot, 6, 7);
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDescriptor:cpd];
        [ce setComputePipelineState:ctx->megalights_restir_pso];
        [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
        [ce setBuffer:slot->restir_uniform_buf offset:0 atIndex:1];
        [ce setBuffer:slot->world_clusters_buf offset:0 atIndex:2];
        [ce setBuffer:slot->tile_depth_buf offset:0 atIndex:3];
        [ce setBuffer:slot->indirect_cluster_buf offset:0 atIndex:4];
        [ce setBuffer:slot->draw_counter_buf offset:0 atIndex:5];
        [ce setBuffer:slot->light_buf offset:0 atIndex:6];
        [ce setBuffer:prev_slot->restir_buf offset:0 atIndex:7];
        [ce setBuffer:slot->restir_tmp_buf offset:0 atIndex:8];
        [ce setBuffer:ctx->cloth_particles_buf offset:0 atIndex:9];
        [ce dispatchThreadgroups:MTLSizeMake((PORA_RESTIR_COLS + 7u) / 8u, (PORA_RESTIR_ROWS + 7u) / 8u, 1)
           threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

        [ce setBuffer:slot->restir_spatial_uniform_buf offset:0 atIndex:1];
        [ce setBuffer:slot->restir_tmp_buf offset:0 atIndex:7];
        [ce setBuffer:slot->restir_buf offset:0 atIndex:8];
        [ce dispatchThreadgroups:MTLSizeMake((PORA_RESTIR_COLS + 7u) / 8u, (PORA_RESTIR_ROWS + 7u) / 8u, 1)
           threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce endEncoding];
    }

    // =========================================================================
    // PASS 4: 4-Cascade Radiance Cascades Multi-Bounce GI + 4-Dir Screen-Space GTAO (Skipped in CompetitiveEsports!)
    // =========================================================================
    id<MTLTexture> cur_hdr_tex = ts->hdr_tex[ts->hdr_slot];
    id<MTLTexture> prev_hdr_tex = ts->has_prev_frame ? ts->hdr_tex[1u - ts->hdr_slot] : ctx->fallback_black_tex;
    if (!is_esports) {
        slot->sampled_pass_mask |= (1u << 4u);
        NSUInteger gw = (ts->gi_ao_raw_tex.width + 7u) / 8u;
        NSUInteger gh = (ts->gi_ao_raw_tex.height + 7u) / 8u;
        MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
        attach_compute_ts(ctx, cpd, slot, 8, 9);
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDescriptor:cpd];

        [ce setComputePipelineState:ctx->rc_gtao_pso];
        [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
        [ce setTexture:active_depth_tex atIndex:1];
        [ce setTexture:prev_hdr_tex atIndex:2];
        [ce setBuffer:slot->light_buf offset:0 atIndex:3];
        [ce setTexture:ts->gi_ao_raw_tex atIndex:0];
        [ce dispatchThreadgroups:MTLSizeMake(gw, gh, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

        [ce setComputePipelineState:ctx->rc_merge_pso];
        [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
        [ce setTexture:active_depth_tex atIndex:1];
        [ce setTexture:ts->gi_ao_raw_tex atIndex:2];
        [ce setBuffer:slot->light_buf offset:0 atIndex:3];
        [ce setTexture:ts->gi_ao_merged_tex atIndex:0];
        [ce dispatchThreadgroups:MTLSizeMake(gw, gh, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce endEncoding];
    }

    // =========================================================================
    // PASS 4B: Wave 6 Hardware Metal RT BLAS/TLAS `intersection_query` OR Deterministic SW SDF RT
    // =========================================================================
    if (rt_mode == PORA_RT_MODE_HW_METAL && active_tlas_instances > 0u && !is_traced) {
        slot->rt_pass_sampled = true;
        slot->sampled_pass_mask |= (1u << 8u);
        float inv_vp_cols[16];
        invert_mat4_cols_cpu(u_gpu.vp_col0, u_gpu.vp_col1, u_gpu.vp_col2, u_gpu.vp_col3, inv_vp_cols);

        NSUInteger rw = (ts->rt_shadow_refl_tex.width + 7u) / 8u;
        NSUInteger rh = (ts->rt_shadow_refl_tex.height + 7u) / 8u;
        MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
        attach_compute_ts(ctx, cpd, slot, 16, 17);
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDescriptor:cpd];
        id<MTLResource> blas_res[PORA_MAX_MESH_SLOTS];
        for (uint32_t bi = 0; bi < ctx->rt_blas_count; bi++) {
            blas_res[bi] = ctx->rt_blas[bi];
        }
        [ce useResources:blas_res count:ctx->rt_blas_count usage:MTLResourceUsageRead];
        [ce setComputePipelineState:ctx->rt_hw_pso];
        [ce setTexture:ts->rt_shadow_refl_tex atIndex:0];
        [ce setTexture:active_depth_tex atIndex:1];
        [ce setTexture:prev_hdr_tex atIndex:2];
        [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
        [ce setBuffer:slot->instance_buf offset:0 atIndex:1];
        [ce setBuffer:slot->light_buf offset:0 atIndex:2];
        [ce setBuffer:active_vbuf offset:0 atIndex:3];
        [ce setBuffer:active_ibuf offset:0 atIndex:4];
        [ce setAccelerationStructure:slot->tlas atBufferIndex:5];
        [ce setBuffer:active_mbuf offset:0 atIndex:6];
        [ce setBuffer:slot->tlas_inst_map_buf offset:0 atIndex:7];
        [ce setBytes:inv_vp_cols length:sizeof(inv_vp_cols) atIndex:8];
        [ce dispatchThreadgroups:MTLSizeMake(rw, rh, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce endEncoding];
    } else if (rt_mode == PORA_RT_MODE_SW_SDF && ctx->rt_sdf_pso) {
        slot->rt_pass_sampled = true;
        slot->sampled_pass_mask |= (1u << 8u);
        NSUInteger rw = (ts->rt_shadow_refl_tex.width + 7u) / 8u;
        NSUInteger rh = (ts->rt_shadow_refl_tex.height + 7u) / 8u;
        MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
        attach_compute_ts(ctx, cpd, slot, 16, 17);
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDescriptor:cpd];
        [ce setComputePipelineState:ctx->rt_sdf_pso];
        [ce setTexture:ts->rt_shadow_refl_tex atIndex:0];
        [ce setTexture:active_depth_tex atIndex:1];
        [ce setTexture:prev_hdr_tex atIndex:2];
        [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
        [ce setBuffer:sdf_occ_buf offset:0 atIndex:3];
        [ce setBuffer:slot->light_buf offset:0 atIndex:4];
        [ce dispatchThreadgroups:MTLSizeMake(rw, rh, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce endEncoding];
    }

    // =========================================================================
    // PASS N2 (Wave 8 Deferred VisBuffer + 8:1 NB-SVT + Motion) OR PASS 5 (Legacy Forward PBR)
    // =========================================================================
    id<MTLTexture> rt_bind_tex = is_traced ? ts->rays.smooth[0][3] : (rt_mode != PORA_RT_MODE_OFF) ? ts->rt_shadow_refl_tex : ctx->fallback_rt_tex;
    if (use_nanite) {
        slot->sampled_pass_mask |= (1u << 5u);
        MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
        attach_compute_ts(ctx, cpd, slot, 10, 11);
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDescriptor:cpd];
        [ce setComputePipelineState:ctx->nanite_shade_pso];
        [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
        [ce setBuffer:slot->nb_svt_weights_ubuf offset:0 atIndex:1];
        [ce setTexture:ts->nanite_hdr_raw_tex atIndex:0];
        [ce setTexture:ts->nanite_motion_tex atIndex:1];
        [ce setTexture:ts->nanite_merged_vis_tex atIndex:2];
        [ce setTexture:active_vsm_tex atIndex:3];
        [ce setTexture:ts->gi_ao_merged_tex atIndex:4];
        [ce setTexture:rt_bind_tex atIndex:5];
        [ce setBuffer:slot->nanite_inst_buf offset:0 atIndex:6];
        [ce setBuffer:slot->nanite_prev_inst_buf offset:0 atIndex:7];
        [ce setBuffer:slot->nanite_vis_tasks_buf offset:0 atIndex:8];
        [ce setBuffer:ctx->nanite_clusters_buf offset:0 atIndex:9];
        [ce setBuffer:active_vbuf offset:0 atIndex:10];
        [ce setBuffer:ctx->nanite_packed_tris_buf offset:0 atIndex:11];
        [ce setBuffer:(use_nb_svt ? ctx->nb_svt_blocks_buf : ctx->dummy_nb_svt_blocks_buf) offset:0 atIndex:12];
        [ce setBuffer:slot->light_buf offset:0 atIndex:13];
        [ce dispatchThreadgroups:MTLSizeMake((ts->width + 7u) / 8u, (ts->height + 7u) / 8u, 1)
           threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce endEncoding];
    } else {
        slot->sampled_pass_mask |= (1u << 5u);
        MTLRenderPassDescriptor *hdr_rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        if (is_smooth && !is_rich) {
            if (!ts->smooth_msaa_tex || ts->smooth_msaa_tex.pixelFormat != final_out_tex.pixelFormat) {
                MTLTextureDescriptor *sm = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:final_out_tex.pixelFormat width:ts->width height:ts->height mipmapped:NO];
                sm.textureType = MTLTextureType2DMultisample;
                sm.sampleCount = 4;
                sm.storageMode = MTLStorageModeMemoryless;
                sm.usage = MTLTextureUsageRenderTarget;
                ts->smooth_msaa_tex = [ctx->device newTextureWithDescriptor:sm];
            }
            hdr_rpd.colorAttachments[0].texture = ts->smooth_msaa_tex;
            hdr_rpd.colorAttachments[0].resolveTexture = final_out_tex;
            hdr_rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            hdr_rpd.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
            hdr_rpd.depthAttachment.texture = ts->depth_msaa_tex;
            hdr_rpd.depthAttachment.loadAction = MTLLoadActionClear;
            hdr_rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
            if (ctx->flat_effect_count > 0u) {
                hdr_rpd.depthAttachment.resolveTexture = ts->scene_depth_tex;
                hdr_rpd.depthAttachment.storeAction = MTLStoreActionMultisampleResolve;
            }
            hdr_rpd.depthAttachment.clearDepth = 1.0;
        } else if (is_esports && !is_rich) {
            hdr_rpd.colorAttachments[0].texture = final_out_tex;
            hdr_rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            hdr_rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            hdr_rpd.depthAttachment.texture = ts->depth_1x_tex;
            hdr_rpd.depthAttachment.loadAction = MTLLoadActionClear;
            hdr_rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
            hdr_rpd.depthAttachment.clearDepth = 1.0;
        } else {
            hdr_rpd.colorAttachments[0].texture = ts->hdr_msaa_tex;
            hdr_rpd.colorAttachments[0].resolveTexture = cur_hdr_tex;
            hdr_rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
            hdr_rpd.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
            hdr_rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.02, 0.03, 0.06, 0.0);
            hdr_rpd.depthAttachment.texture = ts->depth_msaa_tex;
            hdr_rpd.depthAttachment.loadAction = MTLLoadActionClear;
            hdr_rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
            hdr_rpd.depthAttachment.clearDepth = 1.0;
            if (is_traced) {
                hdr_rpd.depthAttachment.resolveTexture = ts->scene_depth_tex;
                hdr_rpd.depthAttachment.storeAction = MTLStoreActionMultisampleResolve;
            }
        }
        const uint32_t rounds = first_small ? PORA_SMALL_FIRST : 1u;
        bool forget = first_small;
        if (is_small) {
            hdr_rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            for (uint32_t i = 0; i < PORA_SMALL_PICTURES; i++) {
                hdr_rpd.colorAttachments[i].texture = ts->small.pic[i];
                hdr_rpd.colorAttachments[i].loadAction = MTLLoadActionDontCare; // the sky fills what nothing covers
                hdr_rpd.colorAttachments[i].storeAction = MTLStoreActionStore;
            }
            hdr_rpd.depthAttachment.texture = ts->small.depth;
            hdr_rpd.depthAttachment.loadAction = MTLLoadActionClear;
            hdr_rpd.depthAttachment.storeAction = MTLStoreActionStore;
            hdr_rpd.depthAttachment.clearDepth = 1.0;
            // After a jump of the camera nothing that was seen helps
            simd_float3 ahead = simd_normalize((simd_float3){ u_gpu.vp_col0[3], u_gpu.vp_col1[3], u_gpu.vp_col2[3] });
            float moved = 0.0f, turned = 0.0f;
            for (uint32_t i = 0; i < 3u; i++) {
                float d = u_gpu.camera_pos_time[i] - ts->small.eye[i];
                moved += d * d;
                turned += ahead[i] * ts->small.ahead[i];
                ts->small.eye[i] = u_gpu.camera_pos_time[i];
                ts->small.ahead[i] = ahead[i];
            }
            forget = forget || moved > 9.0f || turned < 0.8f;
        }
        attach_render_frag_ts(ctx, hdr_rpd, slot, 10, 11);

        for (uint32_t round = 0u; round < rounds; round++) {
        if (is_small) {
            uint32_t step = ts->small.count++ % PORA_SMALL_STEPS + 1u;
            shake[0] = small_step(step, 2u);
            shake[1] = small_step(step, 3u);
        }
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:hdr_rpd];
        if (is_small) {
            [enc setVertexBytes:shake length:sizeof(shake) atIndex:15];
            [enc setFragmentBytes:shake length:sizeof(shake) atIndex:15];
            [enc setVertexBuffer:ctx->rays.old_bones[ring_idx] offset:0 atIndex:14];
        }

        [enc setVertexBuffer:slot->uniform_buf offset:0 atIndex:0];
        [enc setVertexBuffer:slot->instance_buf offset:0 atIndex:1];
        [enc setVertexBuffer:slot->light_buf offset:0 atIndex:2];
        [enc setVertexBuffer:slot->restir_buf offset:0 atIndex:8];
        [enc setVertexBuffer:skin_w_buf offset:0 atIndex:11];
        [enc setVertexBuffer:bone_p_buf offset:0 atIndex:12];
        [enc setVertexTexture:active_vsm_tex atIndex:3];
        [enc setVertexSamplerState:ctx->linear_clamp_sampler atIndex:4];
        [enc setVertexTexture:(!is_esports || is_rich ? ts->gi_ao_merged_tex : ctx->fallback_black_tex) atIndex:5];
        [enc setVertexTexture:ctx->svt_atlas_tex atIndex:6];
        [enc setVertexTexture:ctx->svt_indirection_tex atIndex:7];
        [enc setVertexTexture:ctx->svt_normal_tex atIndex:9];
        [enc setVertexTexture:rt_bind_tex atIndex:10];

        [enc setFragmentBuffer:slot->uniform_buf offset:0 atIndex:0];
        [enc setFragmentBuffer:slot->instance_buf offset:0 atIndex:1];
        [enc setFragmentBuffer:slot->light_buf offset:0 atIndex:2];
        [enc setFragmentBuffer:slot->restir_buf offset:0 atIndex:8];
        [enc setFragmentBuffer:skin_w_buf offset:0 atIndex:11];
        [enc setFragmentBuffer:bone_p_buf offset:0 atIndex:12];
        [enc setFragmentTexture:active_vsm_tex atIndex:3];
        [enc setFragmentSamplerState:ctx->linear_clamp_sampler atIndex:4];
        [enc setFragmentTexture:(!is_esports || is_rich ? ts->gi_ao_merged_tex : ctx->fallback_black_tex) atIndex:5];
        [enc setFragmentTexture:ctx->svt_atlas_tex atIndex:6];
        [enc setFragmentTexture:ctx->svt_indirection_tex atIndex:7];
        [enc setFragmentTexture:ctx->svt_normal_tex atIndex:9];
        [enc setFragmentTexture:rt_bind_tex atIndex:10];
        if (is_traced) {
            // New games have no texture atlas; `surroundings_open` reads what the rays found in its places
            [enc setFragmentTexture:ts->rays.smooth[1][0] atIndex:5];
            [enc setFragmentTexture:ts->rays.smooth[0][1] atIndex:7];
            [enc setFragmentTexture:ts->rays.smooth[0][2] atIndex:9];
            [enc setFragmentTexture:ctx->rays.noise atIndex:35];
            [enc setFragmentSamplerState:ctx->rays.noise_sampler atIndex:5];
        }

        id<MTLRenderPipelineState> sky_pso_cur = is_small ? ctx->rays.small_sky_pso : is_rich ? ctx->sky_hdr_pso : is_smooth ? ctx->sky_smooth_pso[is_bgra ? 1 : 0] : is_esports
            ? (is_bgra ? ctx->sky_esports_bgra_pso : ctx->sky_esports_rgba_pso)
            : ctx->sky_hdr_pso;
        id<MTLRenderPipelineState> mesh_pso_cur = is_small ? ctx->rays.small_pso : is_traced ? ctx->rays.seen_pso : is_rich ? ctx->mesh_rich_pso : is_smooth ? ctx->mesh_smooth_pso[is_bgra ? 1 : 0] : is_esports
            ? (is_bgra ? ctx->mesh_esports_bgra_pso : ctx->mesh_esports_rgba_pso)
            : ctx->mesh_hdr_pso;

        if (!is_esports) {
            [enc setRenderPipelineState:sky_pso_cur];
            [enc setDepthStencilState:ctx->depth_readonly_state];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }

        [enc setRenderPipelineState:mesh_pso_cur];
        [enc setDepthStencilState:ctx->depth_write_state];
        [enc setCullMode:MTLCullModeBack];
        [enc setFrontFacingWinding:MTLWindingCounterClockwise];
        [enc setVertexBuffer:active_vbuf offset:0 atIndex:10];

        // Draw foreground geometry (m > 3) FIRST and terrain/water (m <= 3) LAST so Apple TBDR Early-Z / HSR
        // rejects occluded terrain pixels BEFORE running `arena_fs`! (100% bit-identical output!)
        for (uint32_t pass_ord = 0u; pass_ord < 2u; pass_ord++) {
            for (uint32_t m = 0; m < mesh_count; m++) {
                if (counts[m] == 0u) continue;
                bool is_terrain = (m <= 3u);
                if ((pass_ord == 0u && is_terrain) || (pass_ord == 1u && !is_terrain)) continue;
                [enc setVertexBuffer:slot->instance_buf offset:(NSUInteger)offsets[m] * sizeof(PoraDrawInstance) atIndex:1];
                if (is_small) [enc setVertexBuffer:ctx->rays.old_instances[ring_idx] offset:(NSUInteger)offsets[m] * sizeof(PoraDrawInstance) atIndex:13];
                // Use GPU-built per-mesh LOD 0 indirect args (matching Vulkan/DX12/WebGPU) for bit-exact cross-backend geometry!
                [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                 indexType:MTLIndexTypeUInt32
                               indexBuffer:active_ibuf
                         indexBufferOffset:0
                            indirectBuffer:slot->indirect_draw_args_buf
                      indirectBufferOffset:(NSUInteger)m * sizeof(MTLDrawIndexedPrimitivesIndirectArguments)];
            }
        }
        if (is_esports) {
            // Draw sky LAST in CompetitiveEsports so Apple TBDR Early-Z skips ~97% of occluded sky pixels!
            [enc setRenderPipelineState:sky_pso_cur];
            [enc setDepthStencilState:ctx->depth_readonly_state];
            [enc setCullMode:MTLCullModeNone];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        [enc endEncoding];
        if (!is_small) break;
        small_encode(cb, ts, &u_gpu, shake, cur_hdr_tex, forget);
        forget = false;
        }
    }

    // =========================================================================
    // PASS 5B: GPU Particle Compute Sim + Soft-Depth Additive HDR Billboards (Skipped in CompetitiveEsports!)
    // =========================================================================
    float diag_mode = u_gpu.ground_color_mode[3];
    id<MTLTexture> particle_hdr_target = use_nanite ? ts->nanite_hdr_raw_tex : cur_hdr_tex;
    if (!is_esports && ctx->emitter_count > 0u) {
        slot->sampled_pass_mask |= (1u << 6u);
        uint32_t active_particles = (ctx->emitter_count > 6u) ? PORA_MAX_PARTICLES : 2048u;
        float dt_raw_p = u_gpu.reserved0[2] - floorf(fmaxf(u_gpu.reserved0[2], 0.0f));
        PoraParticleSimUniforms psu = {
            .wind_dt = { 0.85f, 0.12f, 0.35f, (dt_raw_p > 0.0005f) ? dt_raw_p : (1.0f / 60.0f) },
            .counts_seed = { (float)ctx->emitter_count, (float)active_particles, 0.0f, (float)(ctx->frame_seq & 0xFFFFu) },
        };
        memcpy(slot->particle_sim_ubuf.contents, &psu, sizeof(psu));

        MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
        if (diag_mode > 0.5f) attach_compute_ts(ctx, cpd, slot, 12, 13);
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDescriptor:cpd];
        [ce setComputePipelineState:ctx->particle_sim_pso];
        [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
        [ce setBuffer:slot->particle_sim_ubuf offset:0 atIndex:1];
        [ce setBuffer:slot->emitter_buf offset:0 atIndex:2];
        [ce setTexture:active_depth_tex atIndex:3];
        [ce setBuffer:ctx->particles_buf offset:0 atIndex:4];
        [ce setBuffer:slot->particle_alive_buf offset:0 atIndex:5];
        [ce setBuffer:ctx->particles_buf offset:0 atIndex:6];
        [ce dispatchThreadgroups:MTLSizeMake((active_particles + 63u) / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [ce endEncoding];

        if (diag_mode <= 0.5f) {
            MTLRenderPassDescriptor *prpd = [MTLRenderPassDescriptor renderPassDescriptor];
            prpd.colorAttachments[0].texture = particle_hdr_target;
            prpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
            prpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            attach_render_frag_ts(ctx, prpd, slot, 12, 13);

            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:prpd];
            [enc setRenderPipelineState:ctx->particle_hdr_pso];
            [enc setVertexBuffer:slot->uniform_buf offset:0 atIndex:0];
            [enc setVertexBuffer:slot->particle_sim_ubuf offset:0 atIndex:1];
            [enc setVertexBuffer:slot->emitter_buf offset:0 atIndex:2];
            [enc setVertexTexture:active_depth_tex atIndex:3];
            [enc setVertexBuffer:ctx->particles_buf offset:0 atIndex:4];
            [enc setVertexBuffer:slot->particle_alive_buf offset:0 atIndex:5];
            [enc setVertexBuffer:ctx->particles_buf offset:0 atIndex:6];
            [enc setFragmentBuffer:slot->uniform_buf offset:0 atIndex:0];
            [enc setFragmentBuffer:slot->particle_sim_ubuf offset:0 atIndex:1];
            [enc setFragmentBuffer:slot->emitter_buf offset:0 atIndex:2];
            [enc setFragmentTexture:active_depth_tex atIndex:3];
            [enc setFragmentBuffer:ctx->particles_buf offset:0 atIndex:4];
            [enc setFragmentBuffer:slot->particle_alive_buf offset:0 atIndex:5];
            [enc setFragmentBuffer:ctx->particles_buf offset:0 atIndex:6];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:active_particles * 6u];
            [enc endEncoding];
        }
    }

    // =========================================================================
    // PASS N3: Clean-Room MIT Temporal Super Resolution (`nanite_tsr_resolve_cs`, UltraAAA only!)
    // =========================================================================
    if (use_nanite && !is_esports) {
        slot->sampled_pass_mask |= (1u << 11u);
        id<MTLTexture> tsr_hist_tex = ts->has_tsr_history ? ts->hdr_tex[1u - ts->hdr_slot] : ctx->fallback_black_tex;
        MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
        attach_compute_ts(ctx, cpd, slot, 22, 23);
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDescriptor:cpd];
        [ce setComputePipelineState:ctx->nanite_tsr_pso];
        [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
        [ce setTexture:cur_hdr_tex atIndex:0];
        [ce setTexture:ts->nanite_hdr_raw_tex atIndex:1];
        [ce setTexture:ts->nanite_motion_tex atIndex:2];
        [ce setTexture:ts->nanite_merged_depth_tex atIndex:3];
        [ce setTexture:tsr_hist_tex atIndex:4];
        [ce setSamplerState:ctx->linear_clamp_sampler atIndex:5];
        [ce dispatchThreadgroups:MTLSizeMake((ts->width + 7u) / 8u, (ts->height + 7u) / 8u, 1)
           threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce endEncoding];

        ts->has_nanite_prev_depth = true;
        if (diag_mode <= 0.5f) {
            ts->has_tsr_history = true;
        }
    } else if (use_nanite) {
        ts->has_nanite_prev_depth = true;
    }

    // =========================================================================
    // PASS 6: Half-Res Hi-Z SSR + 5-Mip Dual-Kawase Bloom (Skipped in CompetitiveEsports!) + AgX + RCAS
    // =========================================================================
    // The effects of rich lighting go into the bright picture, so flames shine over their edges
    if (is_small) active_depth_tex = ts->small.depth;
    if (is_rich && !draw_flat_quads(ctx, cb, slot, cur_hdr_tex, is_traced ? ctx->rays.effects_pso : ctx->flat_hdr_pso, active_depth_tex, 0u, ctx->flat_effect_count, full_uniforms, shake)) return -8;
    const bool run_post_compute = ((!is_esports || is_rich) && diag_mode <= 0.5f);
    if (run_post_compute) {
        MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
        attach_compute_ts(ctx, cpd, slot, 14, MTLCounterDontSample);
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDescriptor:cpd];

        // 6.0: Half-Res Hi-Z SSR puddle & ceramite reflections -> ts->ssr_tex
        if (!is_rich) {
        [ce setComputePipelineState:ctx->ssr_trace_pso];
        [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
        [ce setTexture:cur_hdr_tex atIndex:1];
        [ce setTexture:active_depth_tex atIndex:2];
        [ce setTexture:ctx->fallback_black_tex atIndex:3];
        [ce setSamplerState:ctx->linear_clamp_sampler atIndex:4];
        [ce setTexture:ctx->vsm_depth_tex atIndex:5];
        [ce setTexture:ctx->fallback_black_tex atIndex:7];
        [ce setTexture:ts->ssr_tex atIndex:0];
        [ce dispatchThreadgroups:MTLSizeMake((ts->ssr_tex.width + 7u) / 8u, (ts->ssr_tex.height + 7u) / 8u, 1)
           threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        }

        // 6A: 5-Mip Dual-Kawase Downsample (Karis firefly filter on Mip 0)
        [ce setComputePipelineState:ctx->bloom_down_pso];
        [ce setBuffer:full_uniforms offset:0 atIndex:0];
        [ce setTexture:active_depth_tex atIndex:2];
        [ce setTexture:ctx->fallback_black_tex atIndex:3];
        [ce setSamplerState:ctx->linear_clamp_sampler atIndex:4];
        [ce setTexture:ctx->vsm_depth_tex atIndex:5];
        [ce setTexture:ts->ssr_tex atIndex:7];
        for (uint32_t m = 0; m < PORA_BLOOM_MIPS; m++) {
            id<MTLTexture> src = (m == 0u) ? cur_hdr_tex : ts->bloom_down[m - 1u];
            id<MTLTexture> dst = ts->bloom_down[m];
            [ce setTexture:src atIndex:1];
            [ce setTexture:dst atIndex:0];
            [ce dispatchThreadgroups:MTLSizeMake((dst.width + 7u) / 8u, (dst.height + 7u) / 8u, 1)
               threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        }

        // 6B: 4-Step Dual-Kawase Tent Upsample Chain
        [ce setComputePipelineState:ctx->bloom_up_pso];
        [ce setBuffer:full_uniforms offset:0 atIndex:0];
        [ce setTexture:active_depth_tex atIndex:2];
        [ce setSamplerState:ctx->linear_clamp_sampler atIndex:4];
        [ce setTexture:ctx->vsm_depth_tex atIndex:5];
        [ce setTexture:ts->ssr_tex atIndex:7];
        for (int m = (int)PORA_BLOOM_MIPS - 2; m >= 0; m--) {
            id<MTLTexture> cur_mip = ts->bloom_down[m];
            id<MTLTexture> lower_mip = (m == (int)PORA_BLOOM_MIPS - 2) ? ts->bloom_down[m + 1] : ts->bloom_up[m + 1];
            id<MTLTexture> dst = ts->bloom_up[m];
            [ce setTexture:cur_mip atIndex:1];
            [ce setTexture:lower_mip atIndex:3];
            [ce setTexture:dst atIndex:0];
            [ce dispatchThreadgroups:MTLSizeMake((dst.width + 7u) / 8u, (dst.height + 7u) / 8u, 1)
               threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        }
        [ce endEncoding];
    }

    // 6C: Final Fullscreen Composite (UltraAAA + Nanite CompetitiveEsports RCAS+AgX; Legacy CompetitiveEsports writes AgX directly in Pass 5!)
    if (!is_esports || use_nanite || is_rich) {
        slot->sampled_pass_mask |= (1u << 7u);
        MTLRenderPassDescriptor *post_rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        post_rpd.colorAttachments[0].texture = final_out_tex;
        post_rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        post_rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        attach_render_ts(ctx, post_rpd, slot, run_post_compute ? MTLCounterDontSample : 14, 15);

        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:post_rpd];
        [enc setRenderPipelineState:(is_bgra ? ctx->post_bgra_pso : ctx->post_rgba_pso)];
        id<MTLTexture> ssr_bind = (run_post_compute && !is_rich) ? ts->ssr_tex : ctx->fallback_black_tex;
        id<MTLTexture> bloom_bind = run_post_compute ? ts->bloom_up[0] : ctx->fallback_black_tex;
        id<MTLTexture> post_hdr_src = (use_nanite && is_esports) ? ts->nanite_hdr_raw_tex : cur_hdr_tex;

        [enc setVertexBuffer:full_uniforms offset:0 atIndex:0];
        [enc setVertexTexture:ts->bloom_down[PORA_BLOOM_MIPS - 1u] atIndex:0];
        [enc setVertexTexture:post_hdr_src atIndex:1];
        [enc setVertexTexture:active_depth_tex atIndex:2];
        [enc setVertexTexture:bloom_bind atIndex:3];
        [enc setVertexSamplerState:ctx->linear_clamp_sampler atIndex:4];
        [enc setVertexTexture:ctx->vsm_depth_tex atIndex:5];
        [enc setVertexTexture:ssr_bind atIndex:7];

        [enc setFragmentBuffer:full_uniforms offset:0 atIndex:0];
        [enc setFragmentTexture:ts->bloom_down[PORA_BLOOM_MIPS - 1u] atIndex:0];
        [enc setFragmentTexture:post_hdr_src atIndex:1];
        [enc setFragmentTexture:active_depth_tex atIndex:2];
        [enc setFragmentTexture:bloom_bind atIndex:3];
        [enc setFragmentSamplerState:ctx->linear_clamp_sampler atIndex:4];
        [enc setFragmentTexture:ctx->vsm_depth_tex atIndex:5];
        [enc setFragmentTexture:ssr_bind atIndex:7];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
    }

    // 7: Sprites, panels and text; without rich lighting also the effects
    size_t effects_done = is_rich ? ctx->flat_effect_count : 0u;
    if (!draw_flat_quads(ctx, cb, slot, final_out_tex, is_bgra ? ctx->flat_bgra_pso : ctx->flat_rgba_pso, active_depth_tex, effects_done, ctx->flat_quad_count, full_uniforms, NULL)) return -8;

    if (is_traced) [cb encodeSignalEvent:ctx->rays.turn value:++ctx->rays.turns_done];
    ts->hdr_slot = 1u - ts->hdr_slot;
    ts->has_prev_frame = true;
    ctx->frame_seq++;
    return 0;
}

static void compute_telemetry_from_slot(PoraMetalCtx *ctx, PoraFrameRingSlot *slot, const PoraFrameUniforms *u) {
    if (slot->nanite_active_this_frame && slot->nanite_counters_buf) {
        const uint32_t *nc = (const uint32_t *)slot->nanite_counters_buf.contents;
        ctx->last_clusters_drawn = nc[0];
        ctx->last_nanite_hw_clusters = nc[1];
        ctx->last_nanite_sw_clusters = nc[2];
        ctx->last_clusters_culled = nc[3];
        ctx->last_nanite_tris_drawn = nc[4];
        ctx->last_pcg_instances_emitted = slot->pcg_active_this_frame ? nc[PORA_PCG_COUNTER_SLOT] : 0u;
        slot->last_nanite_hw_clusters = nc[1];
        slot->last_nanite_sw_clusters = nc[2];
        slot->last_nanite_tris_drawn = nc[4];
        slot->last_pcg_instances_emitted = slot->pcg_active_this_frame ? nc[PORA_PCG_COUNTER_SLOT] : 0u;
    } else {
        const uint32_t *dc = (const uint32_t *)slot->draw_counter_buf.contents;
        ctx->last_clusters_drawn = dc[0];
        ctx->last_clusters_culled = dc[1];
        ctx->last_nanite_hw_clusters = 0u;
        ctx->last_nanite_sw_clusters = 0u;
        ctx->last_nanite_tris_drawn = 0u;
        ctx->last_pcg_instances_emitted = 0u;
        slot->last_nanite_hw_clusters = 0u;
        slot->last_nanite_sw_clusters = 0u;
        slot->last_nanite_tris_drawn = 0u;
        slot->last_pcg_instances_emitted = 0u;
    }

    const uint32_t *pf = (const uint32_t *)slot->vsm_page_flags_buf.contents;
    uint32_t visible_pages = 0u, cached_hits = 0u;
    bool sun_same = ctx->has_prev_vsm
        && fabsf(u->sun_dir_intensity[0] - ctx->prev_sun_dir[0]) < 1e-4f
        && fabsf(u->sun_dir_intensity[1] - ctx->prev_sun_dir[1]) < 1e-4f
        && fabsf(u->sun_dir_intensity[2] - ctx->prev_sun_dir[2]) < 1e-4f;
    for (uint32_t i = 0; i < PORA_VSM_PAGES; i++) {
        if (pf[i] != 0u) {
            visible_pages++;
            if ((sun_same && ctx->prev_vsm_flags[i] != 0u) || slot->vsm_was_cached) cached_hits++;
        }
        ctx->prev_vsm_flags[i] = pf[i];
    }
    ctx->prev_sun_dir[0] = u->sun_dir_intensity[0];
    ctx->prev_sun_dir[1] = u->sun_dir_intensity[1];
    ctx->prev_sun_dir[2] = u->sun_dir_intensity[2];
    ctx->has_prev_vsm = true;
    ctx->last_vsm_hit_pct = (visible_pages > 0u) ? ((cached_hits * 100u) / visible_pages) : (slot->vsm_was_cached ? 100u : 0u);
}

static void fill_pass_stats(
    PoraRenderStats *st,
    const uint32_t pass_us[12],
    uint32_t rt_mode,
    uint32_t rt_blas_count,
    uint32_t rt_tlas_instances,
    uint32_t sw_clusters,
    uint32_t hw_clusters,
    uint32_t tris_drawn,
    uint32_t nb_svt_vram_kb,
    uint32_t mt_workers,
    uint32_t pcg_emitted
) {
    st->pass_cull_us       = pass_us[0];
    st->pass_vsm_us        = pass_us[1];
    st->pass_hiz_us        = pass_us[2];
    st->pass_restir_us     = pass_us[3];
    st->pass_gi_ao_us      = pass_us[4];
    st->pass_pbr_us        = pass_us[5];
    st->pass_particles_us  = pass_us[6];
    st->pass_post_us       = pass_us[7];
    st->pass_rt_us         = pass_us[8];
    st->pass_nanite_hw_us  = pass_us[9];
    st->pass_nanite_sw_us  = pass_us[10];
    st->pass_tsr_us        = pass_us[11];
    st->rt_mode            = rt_mode;
    st->rt_blas_count      = rt_blas_count;
    st->rt_tlas_instances  = rt_tlas_instances;
    st->nanite_sw_clusters = sw_clusters;
    st->nanite_hw_clusters = hw_clusters;
    st->nanite_tris_drawn  = tris_drawn;
    st->nb_svt_vram_kb     = nb_svt_vram_kb;
    st->mt_worker_threads  = mt_workers;
    st->pcg_instances_emitted = pcg_emitted;
    st->pcg_pad0           = 0u;
}

// =============================================================================
// Public C / Blood FFI Entry Points (100% Phase 6.0 ABI Compatible!)
// =============================================================================
int32_t pora_metal_upload_mesh_pool(
    const PoraVertexGpu *vertices,
    size_t vertex_count,
    const uint32_t *indices,
    size_t index_count,
    const PoraMeshletClusterGpu *clusters,
    size_t cluster_count,
    const PoraMeshDescriptorGpu *meshes,
    size_t mesh_count
) {
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;
        if ((vertex_count > 0 && !vertices) || (index_count > 0 && !indices) ||
            (cluster_count > 0 && !clusters) || (mesh_count > 0 && !meshes)) {
            return -1;
        }
        size_t clamped_meshes = mesh_count > PORA_MAX_MESH_SLOTS ? PORA_MAX_MESH_SLOTS : mesh_count;
        // Hash static mesh descriptors + sample vertices so BLAS & static VSM rebuild on static geometry edits
        // while staying 100% cached across dynamic cloth/foliage deform frames!
        uint64_t static_vh = 14695981039346656037ull;
        bool static_topology_changed = (clamped_meshes != (size_t)ctx->pool_mesh_count);
        for (size_t m = 0; m < clamped_meshes; m++) {
            if (is_dynamic_mesh_id((uint32_t)m)) continue;
            if (!static_topology_changed && memcmp(&ctx->pool_meshes[m], &meshes[m], sizeof(PoraMeshDescriptorGpu)) != 0) {
                static_topology_changed = true;
            }
            static_vh = fnv1a_bytes(static_vh, &meshes[m], sizeof(PoraMeshDescriptorGpu));
            if (vertices && meshes[m].vertex_count > 0u && (size_t)meshes[m].first_vertex < vertex_count) {
                uint32_t fv = meshes[m].first_vertex;
                uint32_t vc = meshes[m].vertex_count;
                uint32_t mid = fv + vc / 2u;
                uint32_t lst = fv + vc - 1u;
                static_vh = fnv1a_bytes(static_vh, &vertices[fv], sizeof(PoraVertexGpu));
                if ((size_t)mid < vertex_count) static_vh = fnv1a_bytes(static_vh, &vertices[mid], sizeof(PoraVertexGpu));
                if ((size_t)lst < vertex_count) static_vh = fnv1a_bytes(static_vh, &vertices[lst], sizeof(PoraVertexGpu));
            }
        }
        bool static_changed = (static_topology_changed || static_vh != ctx->pool_static_vhash);
        if (static_changed) {
            ctx->pool_static_vhash = static_vh;
            ctx->pool_gen++;
            ctx->has_cached_vsm = false;
            ctx->has_cached_esports_vsm = false;
        }
        if (mesh_count == 0u || vertex_count == 0u || index_count == 0u) {
            ctx->pool_mesh_count = 0u;
            ctx->pool_cluster_count = 0u;
            ctx->pool_vertex_count = 0u;
            ctx->pool_ibuf_count = 0u;
            free(ctx->pool_clusters_cpu);
            ctx->pool_clusters_cpu = NULL;
            return 0;
        }
        size_t pool_vb_verts = (((size_t)vertex_count + 63u) & ~63ull) + PORA_NANITE_SKIN_SCRATCH_V;
        uint32_t ridx = (ctx->pool_vbuf_ring_idx + 1u) % 3u;
        ctx->pool_vbuf_ring_idx = ridx;
        if (!ctx->pool_vbuf_ring[ridx] || ctx->pool_vbuf_ring_cap[ridx] < pool_vb_verts) {
            ctx->pool_vbuf_ring[ridx] = [ctx->device newBufferWithLength:pool_vb_verts * sizeof(PoraVertexGpu)
                                                                 options:MTLResourceStorageModeShared];
            if (!ctx->pool_vbuf_ring[ridx]) return -2;
            ctx->pool_vbuf_ring_cap[ridx] = pool_vb_verts;
        }
        ctx->pool_vbuf = ctx->pool_vbuf_ring[ridx];
        memcpy(ctx->pool_vbuf.contents, vertices, vertex_count * sizeof(PoraVertexGpu));
        bool reuse_static = (!static_changed
            && ctx->pool_ibuf && ctx->pool_ibuf_count == index_count
            && ctx->pool_mbuf && ctx->pool_mesh_count == (uint32_t)clamped_meshes
            && ctx->pool_cluster_count == (uint32_t)cluster_count
            && (cluster_count == 0u || (ctx->pool_cbuf && ctx->pool_clusters_cpu)));
        ctx->pool_vertex_count = (uint32_t)vertex_count;
        if (!reuse_static) {
            ctx->pool_ibuf = [ctx->device newBufferWithBytes:indices
                                                     length:index_count * sizeof(uint32_t)
                                                    options:MTLResourceStorageModeShared];
            ctx->pool_ibuf_count = index_count;
            free(ctx->pool_clusters_cpu);
            ctx->pool_clusters_cpu = NULL;
            if (cluster_count > 0u) {
                ctx->pool_cbuf = [ctx->device newBufferWithBytes:clusters
                                                         length:cluster_count * sizeof(PoraMeshletClusterGpu)
                                                        options:MTLResourceStorageModeShared];
                ctx->pool_clusters_cpu = (PoraMeshletClusterGpu *)malloc(cluster_count * sizeof(PoraMeshletClusterGpu));
                if (ctx->pool_clusters_cpu) {
                    memcpy(ctx->pool_clusters_cpu, clusters, cluster_count * sizeof(PoraMeshletClusterGpu));
                    ctx->pool_cluster_count = (uint32_t)cluster_count;
                } else {
                    ctx->pool_cluster_count = 0u;
                }
            } else {
                ctx->pool_cbuf = ctx->builtin_cbuf;
                ctx->pool_cluster_count = 0u;
            }
            ctx->pool_mbuf = [ctx->device newBufferWithBytes:meshes
                                                     length:clamped_meshes * sizeof(PoraMeshDescriptorGpu)
                                                    options:MTLResourceStorageModeShared];
            memcpy(ctx->pool_meshes, meshes, clamped_meshes * sizeof(PoraMeshDescriptorGpu));
            ctx->pool_mesh_count = (uint32_t)clamped_meshes;
        }
        return 0;
    }
}

int32_t pora_metal_upload_svt_atlas(
    const uint8_t *rgba_pixels,
    size_t rgba_len,
    uint32_t atlas_width,
    uint32_t atlas_height,
    const uint8_t *indirection_rgba,
    size_t indirection_len,
    uint32_t indirection_width,
    uint32_t indirection_height
) {
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;
        if (atlas_width == 0u || atlas_height == 0u || atlas_width > 16384u || atlas_height > 16384u ||
            indirection_width == 0u || indirection_height == 0u || indirection_width > 4096u || indirection_height > 4096u) {
            return -1;
        }
        size_t need_atlas = (size_t)atlas_width * (size_t)atlas_height * 4u;
        size_t need_ind = (size_t)indirection_width * (size_t)indirection_height * 4u;
        if (!rgba_pixels || rgba_len < need_atlas || !indirection_rgba || indirection_len < need_ind) {
            return -1;
        }

        MTLTextureDescriptor *ad = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                      width:atlas_width
                                                                                     height:atlas_height
                                                                                  mipmapped:NO];
        ad.storageMode = MTLStorageModeShared;
        ad.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> atex = [ctx->device newTextureWithDescriptor:ad];
        [atex replaceRegion:MTLRegionMake2D(0, 0, atlas_width, atlas_height)
                mipmapLevel:0
                  withBytes:rgba_pixels
                bytesPerRow:(NSUInteger)atlas_width * 4u];

        MTLTextureDescriptor *id_d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                        width:indirection_width
                                                                                       height:indirection_height
                                                                                    mipmapped:NO];
        id_d.storageMode = MTLStorageModeShared;
        id_d.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> itex = [ctx->device newTextureWithDescriptor:id_d];
        [itex replaceRegion:MTLRegionMake2D(0, 0, indirection_width, indirection_height)
                mipmapLevel:0
                  withBytes:indirection_rgba
                bytesPerRow:(NSUInteger)indirection_width * 4u];

        uint32_t res_pages = 0u;
        size_t ind_px = (size_t)indirection_width * (size_t)indirection_height;
        for (size_t i = 0; i < ind_px; i++) {
            if (indirection_rgba[i * 4u + 3u] > 0u) res_pages++;
        }

        ctx->svt_atlas_tex = atex;
        ctx->svt_indirection_tex = itex;
        ctx->svt_atlas_w = atlas_width;
        ctx->svt_atlas_h = atlas_height;
        ctx->svt_resident_pages = res_pages;
        ctx->svt_uploaded = true;
        return 0;
    }
}

int32_t pora_metal_upload_svt_normal_atlas(
    const uint8_t *normal_rgba,
    size_t normal_len,
    uint32_t width,
    uint32_t height
) {
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;
        if (width == 0u || height == 0u || width > 16384u || height > 16384u) return -1;
        size_t need = (size_t)width * (size_t)height * 4u;
        if (!normal_rgba || normal_len < need) return -1;

        MTLTextureDescriptor *nd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                      width:width
                                                                                     height:height
                                                                                  mipmapped:NO];
        nd.storageMode = MTLStorageModeShared;
        nd.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> ntex = [ctx->device newTextureWithDescriptor:nd];
        if (!ntex) return -2;
        [ntex replaceRegion:MTLRegionMake2D(0, 0, width, height)
                mipmapLevel:0
                  withBytes:normal_rgba
                bytesPerRow:(NSUInteger)width * 4u];

        ctx->svt_normal_tex = ntex;
        ctx->svt_normal_w = width;
        ctx->svt_normal_h = height;
        ctx->svt_normal_uploaded = true;
        return 0;
    }
}

int32_t pora_metal_upload_particle_emitters(
    const PoraParticleEmitterGpu *emitters,
    size_t emitter_count
) {
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;
        if (emitter_count > PORA_MAX_EMITTERS || (emitter_count > 0u && !emitters)) return -1;
        if (emitter_count > 0u) {
            memcpy(ctx->emitters, emitters, emitter_count * sizeof(PoraParticleEmitterGpu));
        }
        ctx->emitter_count = (uint32_t)emitter_count;
        return 0;
    }
}

int32_t pora_metal_upload_skin_weights(
    const PoraSkinWeightGpu *weights,
    size_t weight_count
) {
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;
        if (weight_count > 0u && !weights) return -1;
        if (weight_count == 0u) {
            ctx->skin_weights_buf = nil;
            ctx->skin_weight_count = 0u;
            return 0;
        }
        id<MTLBuffer> buf = [ctx->device newBufferWithBytes:weights
                                                     length:weight_count * sizeof(PoraSkinWeightGpu)
                                                    options:MTLResourceStorageModeShared];
        if (!buf) return -2;
        ctx->skin_weights_buf = buf;
        ctx->skin_weight_count = (uint32_t)weight_count;
        return 0;
    }
}

int32_t pora_metal_upload_bone_palettes(
    const PoraBoneMatGpu *bones,
    size_t bone_count
) {
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;
        if (bone_count > PORA_MAX_SKIN_BONES || (bone_count > 0u && !bones)) return -1;
        if (bone_count > 0u) {
            memcpy(ctx->bone_palettes, bones, bone_count * sizeof(PoraBoneMatGpu));
        }
        ctx->bone_palette_count = (uint32_t)bone_count;
        return 0;
    }
}

int32_t pora_metal_upload_sdf_occluders(
    const PoraSdfOccluderGpu *occluders,
    size_t occluder_count
) {
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;
        if (occluder_count > PORA_MAX_SDF_OCCLUDERS || (occluder_count > 0u && !occluders)) return -1;
        if (occluder_count > 0u) {
            memcpy(ctx->sdf_occluders, occluders, occluder_count * sizeof(PoraSdfOccluderGpu));
        }
        ctx->sdf_occluder_count = (uint32_t)occluder_count;
        return 0;
    }
}

int32_t pora_metal_set_flat_layer(const PoraFlatQuadGpu *quads, size_t quad_count, const uint32_t *art, size_t art_count) {
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;
        if ((quad_count > 0u && !quads) || (art_count > 0u && !art)) return -1;
        size_t effects = 0u;
        // The shader reads the art without checks of its own
        for (size_t i = 0; i < quad_count; i++) {
            if ((quads[i].mirrored & 2u) != 0u) { // no art, see `flat_layer.slang`
                if (effects != i) return -4; // they must come first
                effects++;
                continue;
            }
            if ((uint64_t)quads[i].art_first + (uint64_t)quads[i].art_w * quads[i].art_h > art_count) return -2;
        }
        if (quad_count > ctx->flat_quad_cap) {
            PoraFlatQuadGpu *grown = realloc(ctx->flat_quads, quad_count * 2u * sizeof(PoraFlatQuadGpu));
            if (!grown) return -3;
            ctx->flat_quads = grown;
            ctx->flat_quad_cap = quad_count * 2u;
        }
        if (quad_count > 0u) memcpy(ctx->flat_quads, quads, quad_count * sizeof(PoraFlatQuadGpu));
        ctx->flat_quad_count = quad_count;
        ctx->flat_effect_count = effects;
        // Frames in flight keep the buffer they were given
        if (art_count != ctx->flat_art_count || !ctx->flat_art_buf) {
            size_t bytes = art_count * sizeof(uint32_t);
            ctx->flat_art_buf = [ctx->device newBufferWithLength:(bytes > 0u ? bytes : 16u) options:MTLResourceStorageModeShared];
            if (!ctx->flat_art_buf) return -3;
            if (bytes > 0u) memcpy(ctx->flat_art_buf.contents, art, bytes);
            ctx->flat_art_count = art_count;
        }
        return 0;
    }
}

int32_t pora_metal_set_lamp_shadows(const PoraLampDrawGpu *draws, size_t draw_count, const PoraDrawInstance *instances, size_t instance_count) {
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;
        if ((draw_count > 0u && !draws) || (instance_count > 0u && !instances)) return -1;
        for (size_t i = 0; i < draw_count; i++) {
            if (draws[i].tile >= PORA_LAMP_TILES || (uint64_t)draws[i].first + draws[i].count > instance_count) return -2;
        }
        if (draw_count > ctx->lamp_draw_cap) {
            PoraLampDrawGpu *grown = realloc(ctx->lamp_draws, draw_count * 2u * sizeof(*grown));
            if (!grown) return -3;
            ctx->lamp_draws = grown;
            ctx->lamp_draw_cap = draw_count * 2u;
        }
        if (instance_count > ctx->lamp_inst_cap) {
            PoraDrawInstance *grown = realloc(ctx->lamp_insts, instance_count * 2u * sizeof(*grown));
            if (!grown) return -3;
            ctx->lamp_insts = grown;
            ctx->lamp_inst_cap = instance_count * 2u;
        }
        if (draw_count > 0u) memcpy(ctx->lamp_draws, draws, draw_count * sizeof(*draws));
        if (instance_count > 0u) memcpy(ctx->lamp_insts, instances, instance_count * sizeof(*instances));
        ctx->lamp_draw_count = draw_count;
        ctx->lamp_inst_count = instance_count;
        return 0;
    }
}

int32_t pora_metal_upload_nanite_dag(
    const PoraNaniteClusterGpu *clusters,
    size_t cluster_count,
    const uint32_t *packed_tris,
    size_t tri_count,
    const PoraNanitePrevInstanceGpu *prev_instances,
    size_t prev_instance_count
) {
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;
        if ((cluster_count > 0u && !clusters) || (tri_count > 0u && !packed_tris) ||
            (prev_instance_count > 0u && !prev_instances)) {
            return -1;
        }
        // Full reset ONLY when all three slices are empty; passing empty `clusters`/`packed_tris`
        // with non-empty `prev_instances` updates per-frame previous poses WITHOUT wiping static DAG!
        if (cluster_count == 0u && tri_count == 0u && prev_instance_count == 0u) {
            ctx->nanite_clusters_buf = nil;
            ctx->nanite_cluster_count = 0u;
            ctx->nanite_packed_tris_buf = nil;
            ctx->nanite_tri_count = 0u;
            ctx->nanite_prev_inst_buf = nil;
            ctx->nanite_prev_inst_count = 0u;
            ctx->nanite_mesh2_mat_slot = 0u;
            ctx->has_auto_prev = false;
            ctx->auto_prev_inst_count = 0u;
            ctx->headless_targets.has_nanite_prev_depth = false;
            ctx->headless_targets.has_tsr_history = false;
            return 0;
        }
        if (cluster_count > 0u && tri_count > 0u) {
            id<MTLBuffer> cb = [ctx->device newBufferWithBytes:clusters
                                                        length:cluster_count * sizeof(PoraNaniteClusterGpu)
                                                       options:MTLResourceStorageModeShared];
            id<MTLBuffer> tb = [ctx->device newBufferWithBytes:packed_tris
                                                        length:tri_count * sizeof(uint32_t)
                                                       options:MTLResourceStorageModeShared];
            if (!cb || !tb) return -2;
            ctx->nanite_clusters_buf = cb;
            ctx->nanite_cluster_count = (uint32_t)cluster_count;
            ctx->nanite_packed_tris_buf = tb;
            ctx->nanite_tri_count = (uint32_t)tri_count;
            ctx->nanite_mesh2_mat_slot = 0u;
            for (size_t ci = 0; ci < cluster_count; ci++) {
                if (clusters[ci].mesh_id == 2u) {
                    ctx->nanite_mesh2_mat_slot = clusters[ci].material_slot_tag & 0xFu;
                    break;
                }
            }
            ctx->has_auto_prev = false;
            ctx->auto_prev_inst_count = 0u;
            ctx->headless_targets.has_nanite_prev_depth = false;
            ctx->headless_targets.has_tsr_history = false;
        } else if (cluster_count > 0u || tri_count > 0u) {
            return -1;
        }
        if (prev_instance_count > 0u) {
            size_t clamped = prev_instance_count > PORA_MAX_INSTANCES ? PORA_MAX_INSTANCES : prev_instance_count;
            id<MTLBuffer> pb = [ctx->device newBufferWithBytes:prev_instances
                                                        length:clamped * sizeof(PoraNanitePrevInstanceGpu)
                                                       options:MTLResourceStorageModeShared];
            if (!pb) return -2;
            ctx->nanite_prev_inst_buf = pb;
            ctx->nanite_prev_inst_count = (uint32_t)clamped;
        }
        return 0;
    }
}

int32_t pora_metal_upload_nb_svt_atlas(
    const PoraNbSvtBlockGpu *blocks,
    size_t block_count,
    uint32_t blocks_w,
    uint32_t blocks_h,
    const PoraNbSvtWeightsGpu *weights,
    size_t weight_count
) {
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;
        if ((block_count > 0u && !blocks) || (weight_count > 0u && !weights) ||
            weight_count > PORA_MAX_NB_SVT_MATERIALS) {
            return -1;
        }
        if (block_count == 0u || blocks_w == 0u || blocks_h == 0u) {
            ctx->nb_svt_blocks_buf = nil;
            ctx->nb_svt_block_count = 0u;
            ctx->nb_svt_blocks_w = 0u;
            ctx->nb_svt_blocks_h = 0u;
            ctx->nb_svt_weights_buf = nil;
            memset(ctx->nb_svt_weights_cpu, 0, sizeof(ctx->nb_svt_weights_cpu));
            ctx->nb_svt_weight_count = 0u;
            ctx->nb_svt_vram_kb = 0u;
            return 0;
        }
        if ((uint64_t)blocks_w * (uint64_t)blocks_h > (uint64_t)block_count) return -1;
        id<MTLBuffer> bb = [ctx->device newBufferWithBytes:blocks
                                                    length:block_count * sizeof(PoraNbSvtBlockGpu)
                                                   options:MTLResourceStorageModeShared];
        if (!bb) return -2;
        id<MTLBuffer> wb = nil;
        memset(ctx->nb_svt_weights_cpu, 0, sizeof(ctx->nb_svt_weights_cpu));
        if (weight_count > 0u) {
            wb = [ctx->device newBufferWithBytes:weights
                                          length:weight_count * sizeof(PoraNbSvtWeightsGpu)
                                         options:MTLResourceStorageModeShared];
            if (!wb) return -2;
            memcpy(ctx->nb_svt_weights_cpu, weights, weight_count * sizeof(PoraNbSvtWeightsGpu));
        }
        ctx->nb_svt_blocks_buf = bb;
        ctx->nb_svt_block_count = (uint32_t)block_count;
        ctx->nb_svt_blocks_w = blocks_w;
        ctx->nb_svt_blocks_h = blocks_h;
        ctx->nb_svt_weights_buf = wb;
        ctx->nb_svt_weight_count = (uint32_t)weight_count;
        size_t total_b = block_count * sizeof(PoraNbSvtBlockGpu) + weight_count * sizeof(PoraNbSvtWeightsGpu);
        ctx->nb_svt_vram_kb = (uint32_t)((total_b + 1023u) / 1024u);
        return 0;
    }
}

int32_t pora_metal_verify_gpu_cloth(uint32_t steps) {
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;
        uint32_t n_steps = steps > 0u ? (steps > 60u ? 60u : steps) : 6u;

        id<MTLBuffer> test_cloth = [ctx->device newBufferWithLength:PORA_GPU_CLOTH_VERTS * sizeof(PoraClothParticleGpu) options:MTLResourceStorageModeShared];
        id<MTLBuffer> test_cu = [ctx->device newBufferWithLength:sizeof(PoraMegaCullUniforms) options:MTLResourceStorageModeShared];
        if (!test_cloth || !test_cu) return -3;

        PoraClothParticleGpu init_state[PORA_GPU_CLOTH_VERTS];
        init_cloth_particles(init_state, PORA_GPU_CLOTH_VERTS);
        memcpy(test_cloth.contents, init_state, sizeof(init_state));

        PoraMegaCullUniforms cu = {0};
        cu.hiz_dims_cloth[2] = (float)PORA_GPU_CLOTH_VERTS;
        cu.hiz_dims_cloth[3] = 1.0f / 60.0f;
        memcpy(test_cu.contents, &cu, sizeof(cu));

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        for (uint32_t s = 0; s < n_steps; s++) {
            PoraFrameUniforms u_step;
            memset(&u_step, 0, sizeof(u_step));
            u_step.camera_pos_time[3] = (float)(s + 1u) / 60.0f;
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:ctx->xpbd_cloth_pso];
            [ce setBytes:&u_step length:sizeof(u_step) atIndex:0];
            [ce setBuffer:test_cu offset:0 atIndex:1];
            [ce setBuffer:test_cloth offset:0 atIndex:9];
            [ce dispatchThreadgroups:MTLSizeMake((PORA_GPU_CLOTH_VERTS + 63u) / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [ce endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];

        const PoraClothParticleGpu *res = (const PoraClothParticleGpu *)test_cloth.contents;
        float max_pinned_err = 0.0f;
        float max_free_disp = 0.0f;
        for (uint32_t i = 0; i < PORA_GPU_CLOTH_VERTS; i++) {
            float dx = res[i].pos_inv_mass[0] - init_state[i].pos_inv_mass[0];
            float dy = res[i].pos_inv_mass[1] - init_state[i].pos_inv_mass[1];
            float dz = res[i].pos_inv_mass[2] - init_state[i].pos_inv_mass[2];
            if (!isfinite(dx) || !isfinite(dy) || !isfinite(dz)) return -4;
            float d = sqrtf(dx * dx + dy * dy + dz * dz);
            if (init_state[i].pos_inv_mass[3] <= 0.0f) {
                if (d > max_pinned_err) max_pinned_err = d;
            } else {
                if (d > max_free_disp) max_free_disp = d;
            }
        }
        if (max_pinned_err > 1e-5f) return -5;
        if (max_free_disp < 0.005f || max_free_disp > 4.0f) return -6;
        return 0;
    }
}

int32_t pora_metal_render_png(
    const PoraFrameUniforms *uniforms,
    const PoraDrawInstance *instances,
    size_t instance_count,
    const PoraPointLightGpu *lights,
    size_t light_count,
    uint32_t width,
    uint32_t height,
    const char *out_path,
    PoraRenderStats *out_stats
) {
    @autoreleasepool {
        uint64_t t_cpu_start = now_us();
        if (!uniforms || !out_path || width == 0 || height == 0) return -1;
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;

        ensure_target_set(ctx, &ctx->headless_targets, width, height, true);

        uint32_t ring_idx = (uint32_t)(ctx->frame_seq % PORA_FRAME_RING_SLOTS);
        uint32_t active_flags = 0u;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        int enc_rc = encode_wave5_frame(
            ctx, cb, &ctx->headless_targets, ctx->headless_targets.png_out_tex, false, ring_idx,
            uniforms, instances, instance_count, lights, light_count, &active_flags
        );
        if (enc_rc != 0) return enc_rc;

        [cb commit];
        [cb waitUntilCompleted];

        uint64_t gpu_us = 0;
        if (cb.GPUEndTime > cb.GPUStartTime) {
            gpu_us = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e6);
        }
        compute_telemetry_from_slot(ctx, &ctx->ring[ring_idx], uniforms);
        resolve_slot_timestamps(ctx, &ctx->ring[ring_idx], gpu_us);

        int png_rc = 0;
        if (out_path[0] != '\0' && strcmp(out_path, "/dev/null") != 0) {
            size_t row_bytes = (size_t)width * 4u;
            uint8_t *pixels = (uint8_t *)malloc(row_bytes * (size_t)height);
            if (!pixels) return -3;
            [ctx->headless_targets.png_out_tex getBytes:pixels
                                            bytesPerRow:row_bytes
                                             fromRegion:MTLRegionMake2D(0, 0, width, height)
                                            mipmapLevel:0];

            png_rc = save_rgba_png(pixels, width, height, out_path);
            if (png_rc != 0) { pora_gpu_error_clear(); pora_gpu_error_set("cannot write image: %s", out_path); }
            free(pixels);
        }

        uint64_t cpu_us = now_us() - t_cpu_start;
        uint32_t pso_c = 0u;
        if (!ctx->reported_init_compiles) {
            pso_c = ctx->init_pso_compiles;
            ctx->reported_init_compiles = true;
        }
        if (out_stats) {
            memset(out_stats, 0, sizeof(*out_stats));
            out_stats->gpu_time_us = gpu_us;
            out_stats->cpu_time_us = cpu_us;
            out_stats->instances_drawn = (uint32_t)instance_count;
            out_stats->lights_active = (uint32_t)light_count;
            out_stats->width = width;
            out_stats->height = height;
            out_stats->status = png_rc;
            out_stats->pso_compiles = pso_c;
            out_stats->clusters_drawn = ctx->last_clusters_drawn;
            out_stats->clusters_culled = ctx->last_clusters_culled;
            out_stats->vsm_cache_hit_pct = ctx->last_vsm_hit_pct;
            out_stats->vram_used_kb = ctx->vram_used_kb;
            out_stats->svt_resident_pages = ctx->svt_resident_pages;
            out_stats->render_flags = active_flags;
            fill_pass_stats(out_stats, ctx->ring[ring_idx].last_pass_us,
                            ctx->ring[ring_idx].last_rt_mode,
                            ctx->ring[ring_idx].last_rt_blas_count,
                            ctx->ring[ring_idx].last_rt_tlas_instances,
                            ctx->ring[ring_idx].last_nanite_sw_clusters,
                            ctx->ring[ring_idx].last_nanite_hw_clusters,
                            ctx->ring[ring_idx].last_nanite_tris_drawn,
                            ctx->nb_svt_vram_kb,
                            pora_detect_mt_workers(),
                            ctx->ring[ring_idx].last_pcg_instances_emitted);
            if (getenv("PORA_PERF_TRACE")) {
                fprintf(stderr,
                    "[PORA_PERF] %ux%u total=%llu us | cull=%u vsm=%u hw=%u sw=%u hiz=%u restir=%u gi=%u rt=%u shade=%u part=%u tsr=%u post=%u | hw_cl=%u sw_cl=%u tris=%u culled=%u flags=0x%x\n",
                    width, height, (unsigned long long)gpu_us,
                    out_stats->pass_cull_us, out_stats->pass_vsm_us,
                    out_stats->pass_nanite_hw_us, out_stats->pass_nanite_sw_us,
                    out_stats->pass_hiz_us, out_stats->pass_restir_us,
                    out_stats->pass_gi_ao_us, out_stats->pass_rt_us,
                    out_stats->pass_pbr_us, out_stats->pass_particles_us,
                    out_stats->pass_tsr_us, out_stats->pass_post_us,
                    out_stats->nanite_hw_clusters, out_stats->nanite_sw_clusters,
                    out_stats->nanite_tris_drawn, out_stats->clusters_culled,
                    out_stats->render_flags);
            }
        }
        return png_rc;
    }
}

// =============================================================================
// Live macOS Interactive Metal Window (`pora play`) — Async 2-In-Flight Zero-Stutter
// =============================================================================
@interface PoraMetalView : NSView
@property (nonatomic, strong) CAMetalLayer *metalLayer;
@end

@implementation PoraMetalView
- (CALayer *)makeBackingLayer {
    CAMetalLayer *layer = [CAMetalLayer layer];
    self.metalLayer = layer;
    return layer;
}
- (BOOL)wantsUpdateLayer { return YES; }
- (BOOL)acceptsFirstResponder { return YES; }
@end

@interface PoraMetalWindowBox : NSObject <NSWindowDelegate>
@property (nonatomic, strong) NSWindow *window;
@property (nonatomic, strong) PoraMetalView *view;
@property (nonatomic, assign) uint32_t diagMode;
@property (nonatomic, assign) BOOL reloadRequested;
@property (nonatomic, assign) BOOL quitRequested;
@end

@implementation PoraMetalWindowBox {
@public
    bool keys[256];
    bool tapped[256]; // pressed since the last poll, even if already released
    bool mouseDownL;
    bool mouseDownR;
    bool mouseTappedL;
    bool mouseTappedR;
    bool wantsPointer; // the game asked for mouse look
    bool hasPointer;   // the pointer is hidden and held right now
    uint32_t pendingRpgCmdOp;
    uint32_t pendingRpgCmdArg;
    uint32_t activeLocationToggle;
    PoraTargetSet targets;
    dispatch_semaphore_t in_flight_sem;
    _Atomic uint64_t last_gpu_us;
    CFTimeInterval gpu_busy_until; // touched only by completion handlers, which run one at a time in commit order
    bool present;
    bool paced;
    bool traced; // showed a ray traced picture before
    id<MTLTexture> unshown; // the frame's target when it is not presented
    // Its size: exactly what was asked for. A shown window has more pixels on a Retina screen and ends at its edges.
    uint32_t unshown_w, unshown_h;
}
- (void)windowWillClose:(NSNotification *)notification {
    (void)notification;
    self.quitRequested = YES;
}
@end

uint64_t pora_metal_win_open(uint32_t width, uint32_t height, const char *title, uint32_t activate_app, uint32_t present) {
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return 0;

        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:(activate_app ? NSApplicationActivationPolicyRegular : NSApplicationActivationPolicyAccessory)];
        [app finishLaunching];

        CGFloat w = width > 0 ? (CGFloat)width : 1280.0;
        CGFloat h = height > 0 ? (CGFloat)height : 720.0;
        NSRect rect = NSMakeRect(120.0, 120.0, w, h);
        NSWindowStyleMask style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;
        NSWindow *win = [[NSWindow alloc] initWithContentRect:rect styleMask:style backing:NSBackingStoreBuffered defer:NO];
        [win setReleasedWhenClosed:NO];
        NSString *nsTitle = title ? [NSString stringWithUTF8String:title] : @"Pora Engine — Wave 5 Metal 4";
        [win setTitle:nsTitle];

        PoraMetalView *view = [[PoraMetalView alloc] initWithFrame:NSMakeRect(0.0, 0.0, w, h)];
        CAMetalLayer *layer = [CAMetalLayer layer];
        layer.device = ctx->device;
        layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        layer.framebufferOnly = YES;
        layer.maximumDrawableCount = 2;
        layer.displaySyncEnabled = YES;
        CGFloat scale = win.backingScaleFactor > 0.0 ? win.backingScaleFactor : 1.0;
        layer.contentsScale = scale;
        layer.drawableSize = CGSizeMake(w * scale, h * scale);
        view.metalLayer = layer;
        [view setLayer:layer];
        [view setWantsLayer:YES];

        PoraMetalWindowBox *box = [[PoraMetalWindowBox alloc] init];
        box.window = win;
        box.view = view;
        box->in_flight_sem = dispatch_semaphore_create(PORA_FRAME_RING_SLOTS);
        atomic_init(&box->last_gpu_us, 0ull);
        box->gpu_busy_until = 0.0;
        box->present = present != 0u;
        box->unshown_w = (uint32_t)w;
        box->unshown_h = (uint32_t)h;
        if (!box->present) layer.drawableSize = CGSizeMake(w, h);
        box->paced = present == 2u; // `Window.open` in packages/pora_gpu
        [win setDelegate:box];
        [win setContentView:view];
        [win setAcceptsMouseMovedEvents:YES];
        [win center];
        if (activate_app) {
            [win makeKeyAndOrderFront:nil];
            [app activateIgnoringOtherApps:YES];
        } else {
            [win orderFront:nil];
        }

        return (uint64_t)(uintptr_t)(__bridge_retained void *)box;
    }
}

static void update_pointer_capture(PoraMetalWindowBox *box) {
    bool hold = box->wantsPointer && box.window.isKeyWindow && NSApp.isActive;
    if (hold == box->hasPointer) return;
    box->hasPointer = hold;
    CGAssociateMouseAndMouseCursorPosition(!hold);
    if (hold) [NSCursor hide]; else [NSCursor unhide];
}

void pora_metal_win_capture_pointer(uint64_t win_handle, uint32_t capture) {
    if (win_handle == 0) return;
    PoraMetalWindowBox *box = (__bridge PoraMetalWindowBox *)(void *)(uintptr_t)win_handle;
    box->wantsPointer = capture != 0u;
    update_pointer_capture(box);
}

static void read_gamepad(PoraWindowInput *out) {
    GCExtendedGamepad *pad = nil;
    for (GCController *c in GCController.controllers) if (c.extendedGamepad) { pad = c.extendedGamepad; break; }
    if (!pad) return;
    GCControllerButtonInput *buttons[13] = {
        pad.buttonA, pad.buttonB, pad.buttonX, pad.buttonY, pad.dpad.up, pad.dpad.down, pad.dpad.left, pad.dpad.right,
        pad.leftShoulder, pad.rightShoulder, pad.leftTrigger, pad.rightTrigger, pad.buttonMenu,
    };
    for (uint32_t i = 0; i < 13u; i++) if (buttons[i].isPressed) out->pad_buttons |= 1u << i;
    out->pad_sticks[0] = pad.leftThumbstick.xAxis.value;
    out->pad_sticks[1] = pad.leftThumbstick.yAxis.value;
    out->pad_sticks[2] = pad.rightThumbstick.xAxis.value;
    out->pad_sticks[3] = pad.rightThumbstick.yAxis.value;
}

int32_t pora_metal_win_poll(uint64_t win_handle, PoraWindowInput *out_input) {
    @autoreleasepool {
        if (!out_input) return -1;
        memset(out_input, 0, sizeof(*out_input));
        if (win_handle == 0) {
            out_input->quit_requested = 1;
            return -1;
        }
        PoraMetalWindowBox *box = (__bridge PoraMetalWindowBox *)(void *)(uintptr_t)win_handle;

        float mouse_dx = 0.0f, mouse_dy = 0.0f;
        NSEvent *ev = nil;
        while ((ev = [NSApp nextEventMatchingMask:NSEventMaskAny
                                        untilDate:[NSDate distantPast]
                                           inMode:NSDefaultRunLoopMode
                                          dequeue:YES]) != nil) {
            if (ev.type == NSEventTypeKeyDown) {
                uint16_t kc = ev.keyCode;
                if (kc < 256) { box->keys[kc] = true; box->tapped[kc] = true; }
                if (kc == 53) box.quitRequested = YES;
                else if (kc == 18) box.diagMode = 0;
                else if (kc == 19) box.diagMode = 1;
                else if (kc == 20) box.diagMode = 2;
                else if (kc == 21) box.diagMode = 3;
                else if (kc == 23) box.diagMode = 4;
                else if (kc == 22) box.diagMode = 5;
                else if (kc == 26) box.diagMode = 6;
                else if (kc == 28) box.diagMode = 7;
                else if (kc == 25) box.diagMode = 8;
                else if (kc == 29) box.diagMode = 9;
                else if (kc == 27) box.diagMode = 10;
                else if (kc == 24) box.diagMode = 11;
                else if (kc == 33) box.diagMode = 12;
                else if (kc == 30) box.diagMode = 13;
                else if (kc == 15) box.reloadRequested = YES;
                else if (kc == 48) {
                    box->activeLocationToggle ^= 1u;
                    box->pendingRpgCmdOp = 6u;
                    box->pendingRpgCmdArg = box->activeLocationToggle;
                }
                continue;
            }
            if (ev.type == NSEventTypeKeyUp) {
                uint16_t kc = ev.keyCode;
                if (kc < 256) box->keys[kc] = false;
                continue;
            }
            if (ev.type == NSEventTypeFlagsChanged) { // Shift and Control send no key events
                box->keys[56] = (ev.modifierFlags & NSEventModifierFlagShift) != 0;
                box->keys[59] = (ev.modifierFlags & NSEventModifierFlagControl) != 0;
                box->tapped[56] |= box->keys[56];
                box->tapped[59] |= box->keys[59];
            }
            if (ev.type == NSEventTypeMouseMoved || ev.type == NSEventTypeLeftMouseDragged || ev.type == NSEventTypeRightMouseDragged) {
                mouse_dx += (float)ev.deltaX;
                mouse_dy += (float)ev.deltaY;
            }
            if (ev.type == NSEventTypeLeftMouseDown) {
                box->mouseDownL = true;
                box->mouseTappedL = true;
            } else if (ev.type == NSEventTypeLeftMouseUp) {
                box->mouseDownL = false;
            } else if (ev.type == NSEventTypeRightMouseDown) {
                box->mouseDownR = true;
                box->mouseTappedR = true;
            } else if (ev.type == NSEventTypeRightMouseUp) {
                box->mouseDownR = false;
            }
            [NSApp sendEvent:ev];
        }
        [NSApp updateWindows];
        // A key held while the window loses focus never reports its release
        if (!box.window.isKeyWindow) {
            memset(box->keys, 0, sizeof(box->keys));
            box->mouseDownL = box->mouseDownR = false;
        }
        update_pointer_capture(box);

        float mx = ((box->keys[2] || box->keys[124]) ? 1.0f : 0.0f) - ((box->keys[0] || box->keys[123]) ? 1.0f : 0.0f);
        float mz = ((box->keys[1] || box->keys[125]) ? 1.0f : 0.0f) - ((box->keys[13] || box->keys[126]) ? 1.0f : 0.0f);

        NSRect bounds = box.view.bounds;
        NSPoint curPt = [box.view convertPoint:[box.window mouseLocationOutsideOfEventStream] fromView:nil];
        float cur_ndc_x = (bounds.size.width > 1.0)
            ? (float)fmax(-1.0, fmin(1.0, (curPt.x / bounds.size.width) * 2.0 - 1.0)) : 0.0f;
        float cur_ndc_y = (bounds.size.height > 1.0)
            ? (float)fmax(-1.0, fmin(1.0, (curPt.y / bounds.size.height) * 2.0 - 1.0)) : 0.0f;
        uint32_t btns = 0u;
        if (box->mouseDownL || box->mouseTappedL) btns |= 1u;
        if (box->mouseDownR || box->mouseTappedR) btns |= 2u;
        box->mouseTappedL = box->mouseTappedR = false;
        if (box->keys[12]) btns |= 4u;
        if (box->keys[6]) btns |= 8u;
        if (box->keys[14]) btns |= 16u;
        if (box->keys[7]) btns |= 32u;
        if (box->keys[3]) btns |= 64u;
        if (box->keys[49] || box->keys[5]) btns |= 128u;

        CGFloat scale = box.window.backingScaleFactor > 0.0 ? box.window.backingScaleFactor : 1.0;
        uint32_t dw = box->present ? (uint32_t)fmax(1.0, round(bounds.size.width * scale)) : box->unshown_w;
        uint32_t dh = box->present ? (uint32_t)fmax(1.0, round(bounds.size.height * scale)) : box->unshown_h;
        CAMetalLayer *layer = box.view.metalLayer;
        if (layer && ((uint32_t)layer.drawableSize.width != dw || (uint32_t)layer.drawableSize.height != dh)) {
            layer.contentsScale = scale;
            layer.drawableSize = CGSizeMake((CGFloat)dw, (CGFloat)dh);
        }

        out_input->move_x = mx;
        out_input->move_z = mz;
        out_input->dash = box->keys[49] ? 1u : 0u;
        out_input->diag_mode = box.diagMode;
        out_input->reload_requested = box.reloadRequested ? 1u : 0u;
        box.reloadRequested = NO;
        out_input->quit_requested = box.quitRequested ? 1u : 0u;
        out_input->width = dw;
        out_input->height = dh;
        out_input->cursor_ndc_x = cur_ndc_x;
        out_input->cursor_ndc_y = cur_ndc_y;
        out_input->buttons = btns;
        out_input->rpg_cmd_op = box->pendingRpgCmdOp;
        out_input->rpg_cmd_arg = box->pendingRpgCmdArg;
        box->pendingRpgCmdOp = 0u;
        box->pendingRpgCmdArg = 0u;
        for (uint32_t k = 0; k < 128u; k++) {
            if (box->keys[k] || box->tapped[k]) out_input->key_codes[k / 32u] |= 1u << (k % 32u);
        }
        memset(box->tapped, 0, sizeof(box->tapped));
        out_input->mouse_dx = mouse_dx;
        out_input->mouse_dy = mouse_dy;
        read_gamepad(out_input);
        return 0;
    }
}

int32_t pora_metal_win_present(
    uint64_t win_handle,
    const PoraFrameUniforms *uniforms,
    const PoraDrawInstance *instances,
    size_t instance_count,
    const PoraPointLightGpu *lights,
    size_t light_count,
    PoraRenderStats *out_stats
) {
    @autoreleasepool {
        uint64_t t_cpu_start = now_us();
        if (win_handle == 0 || !uniforms) return -1;
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;
        PoraMetalWindowBox *box = (__bridge PoraMetalWindowBox *)(void *)(uintptr_t)win_handle;
        CAMetalLayer *layer = box.view.metalLayer;
        if (!layer) return -4;

        // Low-latency uncapped VRR present in CompetitiveEsports (bit 2 of reserved0.z or PORA_QUALITY=esports)
        {
            uint32_t pz = (uniforms->reserved0[2] >= 0.0f) ? (uint32_t)floorf(uniforms->reserved0[2]) : 0u;
            bool want_esports = (((pz >> 2u) & 1u) != 0u);
            if (!want_esports) {
                const char *eq = getenv("PORA_QUALITY");
                if (eq && eq[0] != '\0' && (strcmp(eq, "esports") == 0 || strcmp(eq, "competitive") == 0
                    || strcmp(eq, "competitive_esports") == 0 || strcmp(eq, "fast") == 0 || strcmp(eq, "1") == 0)) {
                    want_esports = true;
                }
            }
            BOOL want_sync = box->present && (box->paced || !want_esports);
            if (layer.displaySyncEnabled != want_sync) {
                layer.displaySyncEnabled = want_sync;
            }
        }

        dispatch_semaphore_wait(box->in_flight_sem, DISPATCH_TIME_FOREVER);

        // The window hands out its images at the display's pace, even if they are never shown. That leaves the GPU idle
        // between frames, so it lowers its clock and every frame reads slower. Unshown frames use an image of their own.
        id<CAMetalDrawable> drawable = nil;
        id<MTLTexture> target = nil;
        if (box->present) {
            drawable = [layer nextDrawable];
            target = drawable.texture;
        } else {
            NSUInteger tw = (NSUInteger)layer.drawableSize.width, th = (NSUInteger)layer.drawableSize.height;
            if (!box->unshown || box->unshown.width != tw || box->unshown.height != th) {
                MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:layer.pixelFormat
                                                                                             width:tw height:th mipmapped:NO];
                d.usage = MTLTextureUsageRenderTarget;
                d.storageMode = MTLStorageModePrivate;
                box->unshown = [ctx->device newTextureWithDescriptor:d];
            }
            target = box->unshown;
        }
        if (!target) {
            dispatch_semaphore_signal(box->in_flight_sem);
            return -4;
        }

        uint32_t w = (uint32_t)target.width;
        uint32_t h = (uint32_t)target.height;
        ensure_target_set(ctx, &box->targets, w, h, false);

        uint32_t ring_idx = (uint32_t)(ctx->frame_seq % PORA_FRAME_RING_SLOTS);
        if (ctx->frame_seq >= PORA_FRAME_RING_SLOTS) {
            compute_telemetry_from_slot(ctx, &ctx->ring[ring_idx], uniforms);
            resolve_slot_timestamps(ctx, &ctx->ring[ring_idx], atomic_load(&box->last_gpu_us));
        }

        uint32_t active_flags = 0u;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        ctx->rays.going_on = box->traced;
        int enc_rc = encode_wave5_frame(
            ctx, cb, &box->targets, target, true, ring_idx,
            uniforms, instances, instance_count, lights, light_count, &active_flags
        );
        ctx->rays.going_on = false;
        if (enc_rc != 0) {
            dispatch_semaphore_signal(box->in_flight_sem);
            return enc_rc;
        }

        dispatch_semaphore_t sem = box->in_flight_sem;
        __weak PoraMetalWindowBox *weakBox = box;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            PoraMetalWindowBox *strongBox = weakBox;
            if (strongBox && done.GPUEndTime > done.GPUStartTime) {
                // Two frames are in flight, so this one may start while the last is still running. Count only its own time.
                CFTimeInterval from = MAX(done.GPUStartTime, strongBox->gpu_busy_until);
                strongBox->gpu_busy_until = MAX(done.GPUEndTime, strongBox->gpu_busy_until);
                atomic_store(&strongBox->last_gpu_us, (uint64_t)(MAX(done.GPUEndTime - from, 0.0) * 1e6));
            }
            dispatch_semaphore_signal(sem);
        }];

        if (box->present) [cb presentDrawable:drawable];
        [cb commit];
        // Traced light collects for a while before its first picture; the pictures after it must not wait for that
        if (box->targets.rays.collected) {
            [cb waitUntilCompleted];
            box->targets.rays.collected = false;
            box->traced = true;
        }

        uint64_t cpu_us = now_us() - t_cpu_start;
        uint32_t pso_c = 0u;
        if (!ctx->reported_init_compiles) {
            pso_c = ctx->init_pso_compiles;
            ctx->reported_init_compiles = true;
        }
        if (out_stats) {
            memset(out_stats, 0, sizeof(*out_stats));
            out_stats->gpu_time_us = atomic_load(&box->last_gpu_us);
            out_stats->cpu_time_us = cpu_us;
            out_stats->instances_drawn = (uint32_t)instance_count;
            out_stats->lights_active = (uint32_t)light_count;
            out_stats->width = w;
            out_stats->height = h;
            out_stats->status = 0;
            out_stats->pso_compiles = pso_c;
            out_stats->clusters_drawn = ctx->last_clusters_drawn;
            out_stats->clusters_culled = ctx->last_clusters_culled;
            out_stats->vsm_cache_hit_pct = ctx->last_vsm_hit_pct;
            out_stats->vram_used_kb = ctx->vram_used_kb;
            out_stats->svt_resident_pages = ctx->svt_resident_pages;
            out_stats->render_flags = active_flags;
            fill_pass_stats(out_stats, ctx->last_pass_us,
                            ctx->last_rt_mode,
                            ctx->last_rt_blas_count,
                            ctx->last_rt_tlas_instances,
                            ctx->last_nanite_sw_clusters,
                            ctx->last_nanite_hw_clusters,
                            ctx->last_nanite_tris_drawn,
                            ctx->nb_svt_vram_kb,
                            pora_detect_mt_workers(),
                            ctx->last_pcg_instances_emitted);
        }
        return 0;
    }
}

void pora_metal_win_close(uint64_t win_handle) {
    @autoreleasepool {
        if (win_handle == 0) return;
        PoraMetalWindowBox *box = (__bridge_transfer PoraMetalWindowBox *)(void *)(uintptr_t)win_handle;
        for (uint32_t i = 0; i < PORA_FRAME_RING_SLOTS; i++) {
            dispatch_semaphore_wait(box->in_flight_sem, DISPATCH_TIME_FOREVER);
        }
        for (uint32_t i = 0; i < PORA_FRAME_RING_SLOTS; i++) {
            dispatch_semaphore_signal(box->in_flight_sem);
        }
        box->wantsPointer = false;
        update_pointer_capture(box);
        [box.window setDelegate:nil];
        [box.window orderOut:nil];
        [box.window close];
        box->targets.scene_depth_tex = nil;
        box->targets.depth_1x_tex = nil;
        box->targets.hdr_msaa_tex = nil;
        box->targets.depth_msaa_tex = nil;
        box->targets.smooth_msaa_tex = nil;
        box->targets.hdr_tex[0] = nil;
        box->targets.hdr_tex[1] = nil;
        box->targets.gi_ao_raw_tex = nil;
        box->targets.gi_ao_merged_tex = nil;
        box->targets.rt_shadow_refl_tex = nil;
        box->targets.ssr_tex = nil;
        box->targets.nanite_hw_vis_tex = nil;
        box->targets.nanite_hw_depth_tex = nil;
        box->targets.nanite_sw_depth_buf = nil;
        box->targets.nanite_sw_id_buf = nil;
        box->targets.nanite_merged_vis_tex = nil;
        box->targets.nanite_merged_depth_tex = nil;
        box->targets.nanite_hdr_raw_tex = nil;
        box->targets.nanite_motion_tex = nil;
        for (uint32_t m = 0; m < PORA_BLOOM_MIPS; m++) {
            box->targets.bloom_down[m] = nil;
            if (m < PORA_BLOOM_MIPS - 1u) box->targets.bloom_up[m] = nil;
        }
        box->targets.png_out_tex = nil;
        box->targets.rays = (PoraRayTargets){0};
        box->targets.small = (PoraSmall){0};
        box.window = nil;
        box.view = nil;
    }
}

uint64_t pora_metal_device_name(uint8_t *dst, size_t dst_len) {
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        const char *name = ctx && ctx->device ? ctx->device.name.UTF8String : "Unavailable";
        size_t len = strlen(name);
        if (len > dst_len) len = dst_len;
        if (dst && len > 0) memcpy(dst, name, len);
        return (uint64_t)len;
    }
}

// Text of the failure behind the last `-99` (e.g. the missing shader file); empty when nothing failed.
uint64_t pora_metal_last_error(uint8_t *dst, size_t dst_len) {
    return pora_gpu_error_copy(dst, dst_len);
}

// Loads all required shader libraries from `shader_dir` (`NULL`/"" = the normal lookup) without touching the renderer.
// 0 = every module present and valid; otherwise `pora_metal_last_error` names the first bad file.
int32_t pora_metal_validate_shader_dir(const char *shader_dir) {
    @autoreleasepool {
        pora_gpu_error_clear();
        char dir[PORA_SHADER_PATH_CAP];
        if (shader_dir && shader_dir[0] != '\0') {
            snprintf(dir, sizeof(dir), "%s", shader_dir);
        } else if (!pora_resolve_shader_dir("out/shaders", dir, sizeof(dir))) {
            return -1;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { pora_gpu_error_set("no Metal device on this machine"); return -99; }
        id<MTLLibrary> libs[PORA_SHADER_LIB_COUNT];
        return load_required_shader_libraries(dev, [NSString stringWithUTF8String:dir], libs, NULL) ? 0 : -1;
    }
}
