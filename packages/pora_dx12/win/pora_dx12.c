// Pora Engine — Wave 4 Windows DirectX 12 Native GPU-Driven Backend (`packages/pora_dx12/win/pora_dx12.c`)
// Consumes Blood-generated `pora_abi_gen.h` (320B/64B/32B `_Static_assert`) and Slang-compiled
// HLSL/DXIL SM 6.6 shaders, supporting unified 64-mesh GpuMeshPool (32B VertexGpu + MeshletClusterGpu),
// ExecuteIndirect, DXGI VRR (`ALLOW_TEARING`), Microsoft WARP headless CI, and the full 7-pass Wave 4
// pipeline matching Metal 4 & Vulkan 1.4 1:1 for CI cross-backend parity:
//   Pass 0: `mega_cull_cs` (monotone DAG + Hi-Z occlusion culling)
//   Pass 1: 2048x2048 D32F VSM Atlas (`vsm_depth_vs` + `ExecuteIndirect`)
//   Pass 2: 1x D32F Depth Prepass (`arena_vs`) + `hiz_downsample_cs` + `vsm_feedback_cs`
//   Pass 3: 2-pass GPU ReSTIR DI MegaLights (`megalights_restir_cs` RIS+Temporal -> 3x3 Spatial)
//   Pass 4: 4-Cascade Radiance Cascades GI + 4-Dir GTAO (`rc_gtao_cs` -> `rc_cascade_merge_cs`)
//   Pass 5: 4x MSAA FP16 HDR Primary PBR (`sky_vs/fs` + `arena_vs/fs` via `ExecuteIndirect`)
//   Pass 6: 5-Mip Dual-Kawase Bloom (Karis filter) + Volumetric Fog/Shafts + Troy Sobotka AgX (`post_agx_vs/fs`)
#if defined(__linux__) && !defined(_DEFAULT_SOURCE)
#define _DEFAULT_SOURCE 1  // `stat` / `readlink` under strict `-std=c23`
#endif
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "pora_abi_gen.h"
#include "pora_png_geom.h"
#include "pora_shader_dir.h"
#include "pora_turn.h"

_Static_assert(sizeof(FrameUniforms) == 400, "DX12 FrameUniforms v8 ABI mismatch");
_Static_assert(sizeof(DrawInstance) == 64, "DX12 DrawInstance ABI mismatch");
_Static_assert(sizeof(PointLightGpu) == 32, "DX12 PointLightGpu ABI mismatch");
_Static_assert(sizeof(VertexGpu) == 32, "DX12 VertexGpu ABI mismatch");
_Static_assert(sizeof(MeshDescriptorGpu) == 32, "DX12 MeshDescriptorGpu ABI mismatch");
_Static_assert(sizeof(MeshletClusterGpu) == 64, "DX12 MeshletClusterGpu ABI mismatch");
_Static_assert(sizeof(SvtFeedbackGpu) == 16, "DX12 SvtFeedbackGpu ABI mismatch");
_Static_assert(sizeof(NaniteClusterGpu) == 96, "DX12 NaniteClusterGpu v8 ABI mismatch");
_Static_assert(sizeof(NaniteDrawTaskGpu) == 16, "DX12 NaniteDrawTaskGpu v8 ABI mismatch");
_Static_assert(sizeof(NanitePrevInstanceGpu) == 32, "DX12 NanitePrevInstanceGpu v8 ABI mismatch");
_Static_assert(sizeof(NbSvtBlockGpu) == 16, "DX12 NbSvtBlockGpu v8 ABI mismatch");
_Static_assert(sizeof(NbSvtWeightsGpu) == 64, "DX12 NbSvtWeightsGpu v8 ABI mismatch");

#define PORA_DX_FLAG_MEGA_GEOM        1u
#define PORA_DX_FLAG_VSM              2u
#define PORA_DX_FLAG_RESTIR           4u
#define PORA_DX_FLAG_RC_GI_AO         8u
#define PORA_DX_FLAG_HDR_POST         16u
#define PORA_DX_FLAG_SVT_ATLAS        32u
#define PORA_DX_FLAG_SVT_NORMAL       64u
#define PORA_DX_FLAG_GPU_PARTICLES    128u
#define PORA_DX_FLAG_SSR              256u
#define PORA_DX_FLAG_CLUSTER_INDIRECT 512u
#define PORA_DX_FLAG_GPU_SKINNING     1024u
#define PORA_DX_FLAG_RT_SHADOWS_REFL     2048u
#define PORA_DX_FLAG_HW_RT_ACTIVE        4096u
#define PORA_DX_FLAG_COMPETITIVE_ESPORTS 8192u
#define PORA_DX_FLAG_NANITE_VISBUF       16384u
#define PORA_DX_FLAG_NB_SVT              32768u
#define PORA_DX_FLAG_TSR_MOTION          65536u
#define PORA_DX_FLAG_GPU_PCG             131072u
#define PORA_DX_PCG_GRID_DIM             24u
#define PORA_DX_PCG_MAX_INSTANCES        (PORA_DX_PCG_GRID_DIM * PORA_DX_PCG_GRID_DIM)
#define PORA_DX_PCG_COUNTER_SLOT         144u
#define PORA_DX_MAX_NB_SVT_MATERIALS     16u
#define PORA_DX_MAX_NANITE_VIS_CLUSTERS  16384u
#define PORA_DX_NANITE_COUNTERS_UINTS    16384u
#define PORA_DX_NANITE_SKIN_SCRATCH_V    (8192u * 64u)
#define PORA_DX_VSM_DIM                  2048u
#define PORA_DX_VSM_ESPORTS_DIM          1024u
#define PORA_DX_VSM_PAGES             256u
#define PORA_DX_RESTIR_COLS           120u
#define PORA_DX_RESTIR_ROWS           68u
#define PORA_DX_RESTIR_TILES          (PORA_DX_RESTIR_COLS * PORA_DX_RESTIR_ROWS)
#define PORA_DX_BLOOM_MIPS            5u
#define PORA_DX_MAX_LIGHTS            1024u
#define PORA_DX_MAX_PARTICLES         4096u
#define PORA_DX_MAX_EMITTERS          16u
#define PORA_DX_MAX_SKIN_BONES        4096u
#define PORA_DX_MAX_SDF_OCCLUDERS     128u
#define PORA_DX_GPU_CLOTH_VERTS       64u
#define PORA_DX_MAX_WORLD_CLUSTERS    4096u
#define PORA_DX_RT_MODE_OFF           0u
#define PORA_DX_RT_MODE_SW_SDF        1u
#define PORA_DX_RT_MODE_HW_DXR        4u
#define PORA_DX_RT_POLICY_AUTO        0u
#define PORA_DX_RT_POLICY_FORCE_SW    1u
#define PORA_DX_RT_POLICY_FORCE_HW    2u
#define PORA_DX_RT_POLICY_OFF         3u

#define PORA_DX_WIN_FLAG_ACTIVATE     1u
#define PORA_DX_WIN_FLAG_HEADLESS_OK  2u
#define PORA_DX_WIN_FLAG_VRR_TEARING  4u

#define PORA_DX_WIN_BACKEND_NONE      0u
#define PORA_DX_WIN_BACKEND_WIN32_VRR 5u
#define PORA_DX_WIN_BACKEND_HEADLESS  6u

typedef struct {
    float move_x;
    float move_z;
    uint32_t dash;
    uint32_t diag_mode;
    uint32_t reload_requested;
    uint32_t quit_requested;
    uint32_t width;
    uint32_t height;
    float cursor_ndc_x;
    float cursor_ndc_y;
    uint32_t buttons;
    uint32_t rpg_cmd_op;
    uint32_t rpg_cmd_arg;
} PoraDx12WindowInput;

_Static_assert(sizeof(PoraDx12WindowInput) == 52, "DX12 WindowInput v9 ABI mismatch");

typedef struct {
    uint32_t available;
    uint32_t raytracing_tier;
    uint32_t mesh_shader_tier;
    uint32_t allow_tearing_vrr;
    uint32_t warp_fallback;
    uint32_t pad0;
} PoraDx12ProbeInfo;

typedef struct {
    uint64_t gpu_time_us;
    uint64_t cpu_time_us;
    uint32_t instances_drawn;
    uint32_t lights_active;
    uint32_t width;
    uint32_t height;
    int32_t status;
    uint32_t pso_compiles;
    uint32_t clusters_drawn;
    uint32_t clusters_culled;
    uint32_t vsm_cache_hit_pct;
    uint32_t vram_used_kb;
    uint32_t svt_resident_pages;
    uint32_t render_flags;
    uint32_t pass_cull_us;
    uint32_t pass_vsm_us;
    uint32_t pass_hiz_us;
    uint32_t pass_restir_us;
    uint32_t pass_gi_ao_us;
    uint32_t pass_pbr_us;
    uint32_t pass_particles_us;
    uint32_t pass_post_us;
    uint32_t pass_rt_us;
    uint32_t rt_mode;
    uint32_t rt_blas_count;
    uint32_t rt_tlas_instances;
    uint32_t pass_nanite_sw_us;
    uint32_t pass_nanite_hw_us;
    uint32_t pass_tsr_us;
    uint32_t nanite_sw_clusters;
    uint32_t nanite_hw_clusters;
    uint32_t nanite_tris_drawn;
    uint32_t nb_svt_vram_kb;
    uint32_t mt_worker_threads;
    uint32_t pcg_instances_emitted;
    uint32_t pcg_pad0;
} PoraDx12RenderStats;

_Static_assert(sizeof(PoraDx12RenderStats) == 152, "DX12 RenderStats v10 ABI mismatch");
_Static_assert(sizeof(ParticleGpu) == 48, "DX12 ParticleGpu v5 ABI mismatch");
_Static_assert(sizeof(ParticleEmitterGpu) == 32, "DX12 ParticleEmitterGpu v5 ABI mismatch");
_Static_assert(sizeof(SkinWeightGpu) == 32, "DX12 SkinWeightGpu v6 ABI mismatch");
_Static_assert(sizeof(BoneMatGpu) == 48, "DX12 BoneMatGpu v6 ABI mismatch");
_Static_assert(sizeof(DualQuatGpu) == 32, "DX12 DualQuatGpu v6 ABI mismatch");
_Static_assert(sizeof(SdfOccluderGpu) == 32, "DX12 SdfOccluderGpu v6 ABI mismatch");

typedef struct {
    float cam_pos_proj_scale[4];
    float error_thresh_counts[4];
    float hiz_dims_cloth[4];
    float world_offset_inst[4];
} PoraDxMegaCullUniforms;

typedef struct {
    uint32_t cluster_id;
    uint32_t instance_id;
    uint32_t first_index;
    uint32_t index_count;
} PoraDxIndirectClusterCmd;

typedef struct {
    uint32_t light_id;
    uint32_t sample_count;
    float weight_sum;
    float target_pdf;
    float final_weight;
    float hit_x;
    float hit_y;
    float hit_z;
} PoraDxLightReservoirGpu;

typedef struct {
    float wind_dt[4];
    float counts_seed[4];
} PoraDxParticleSimUniforms;

typedef struct {
    float pos_inv_mass[4];
    float prev_pos_pad[4];
} PoraDxClothParticleGpu;

typedef struct {
    float proj_err_sw_total[4];
    uint32_t dims_limits[4];
    uint32_t counts_flags[4];
    float reserved_pad[4];
} PoraDxNaniteCullParams;

typedef struct {
    NbSvtWeightsGpu mats[PORA_DX_MAX_NB_SVT_MATERIALS];
    uint32_t atlas_dims[4];
} PoraDxNbSvtWeightsUbo;

_Static_assert(sizeof(PoraDxNaniteCullParams) == 64, "DX12 NaniteCullParams must be 64B");
_Static_assert(sizeof(PoraDxNbSvtWeightsUbo) == 1040, "DX12 NbSvtWeightsUbo must be 1040B");
_Static_assert(sizeof(PcgScatterParams) == 64, "DX12 PcgScatterParams must be 64B");

static uint32_t g_dx_pcg_world_seed_lo = 2026u;
static uint32_t g_dx_pcg_world_seed_hi = 0u;

void pora_dx12_set_world_seed(uint32_t seed_lo, uint32_t seed_hi) {
    g_dx_pcg_world_seed_lo = (seed_lo == 0u && seed_hi == 0u) ? 2026u : seed_lo;
    g_dx_pcg_world_seed_hi = seed_hi;
}

static void dx12_fill_pcg_scatter_params(
    PcgScatterParams *out,
    const FrameUniforms *u,
    const DrawInstance *instances,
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
        int has_mire = 0;
        int is_catacombs = (mesh2_mat_slot == 12u) ? 1 : 0;
        for (size_t i = 0; i < inst_count; i++) {
            uint32_t mid = (uint32_t)lroundf(fmaxf(instances[i].scale_mesh[3], 0.0f));
            if (mid == 2u) {
                has_mire = 1;
                uint32_t tag12 = (instances[i].metal_emit_flash[3] >= 0.0f)
                    ? (((uint32_t)llroundf(instances[i].metal_emit_flash[3])) & 0xFFFu)
                    : 0u;
                if (tag12 == 12u) is_catacombs = 1;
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

    out->origin_cell_seed = (blood_f32x4){ snap_x, snap_z, cell_m, (float)(g_dx_pcg_world_seed_lo & 0xFFFFu) };
    out->biome_water_density = (blood_f32x4){ (float)biome_id, water_y, density, max_slope_ny };
    out->grid_dim = PORA_DX_PCG_GRID_DIM;
    out->base_inst_count = (uint32_t)inst_count;
    out->world_seed_lo = g_dx_pcg_world_seed_lo;
    out->world_seed_hi = g_dx_pcg_world_seed_hi;
    out->reeds_mesh_id = reeds_id;
    out->boulder_mesh_id = boulder_id;
    out->pillar_mesh_id = pillar_id;
    out->pcg_flags = 1u;
}

static uint32_t dx12_detect_mt_workers(void) {
    const char *env_t = getenv("PORA_THREADS");
    if (env_t && env_t[0] != '\0') {
        long v = strtol(env_t, NULL, 10);
        if (v >= 1 && v <= 64) return (uint32_t)v;
    }
    return 1u;
}

// Persistent host-staged GpuMeshPool, SVT Albedo/Normal Atlas & Particle Emitters uploaded via Blood FFI
typedef struct {
    VertexGpu *verts;
    size_t v_count;
    uint32_t *indices;
    size_t i_count;
    MeshletClusterGpu *clusters;
    size_t c_count;
    MeshDescriptorGpu meshes[PORA_MAX_MESH_SLOTS];
    uint32_t mesh_count;
} PoraDxHostMeshPool;

typedef struct {
    uint8_t *atlas_rgba;
    uint32_t atlas_w, atlas_h;
    uint8_t *ind_rgba;
    uint32_t ind_w, ind_h;
    uint32_t resident_pages;
    int uploaded;
    uint8_t *normal_rgba;
    uint32_t normal_w, normal_h;
    int normal_uploaded;
} PoraDxHostSvt;

static PoraDxHostMeshPool g_dx_pool = {0};
static PoraDxHostSvt g_dx_svt = {0};
static ParticleEmitterGpu g_dx_emitters[PORA_DX_MAX_EMITTERS] = {0};
static uint32_t g_dx_emitter_count = 0u;
static SkinWeightGpu *g_dx_skin_weights = NULL;
static size_t g_dx_skin_weight_count = 0u;
static BoneMatGpu g_dx_bone_palettes[PORA_DX_MAX_SKIN_BONES] = {0};
static uint32_t g_dx_bone_palette_count = 0u;
static SdfOccluderGpu g_dx_sdf_occluders[PORA_DX_MAX_SDF_OCCLUDERS] = {0};
static uint32_t g_dx_sdf_occluder_count = 0u;
static NaniteClusterGpu *g_dx_nanite_clusters = NULL;
static size_t g_dx_nanite_cluster_count = 0u;
static uint32_t *g_dx_nanite_tris = NULL;
static size_t g_dx_nanite_tri_count = 0u;
static NanitePrevInstanceGpu *g_dx_nanite_prev_insts = NULL;
static size_t g_dx_nanite_prev_inst_count = 0u;
static uint32_t g_dx_nanite_mesh2_mat_slot = 0u;
static NbSvtBlockGpu *g_dx_nb_svt_blocks = NULL;
static size_t g_dx_nb_svt_block_count = 0u;
static uint32_t g_dx_nb_svt_blocks_w = 0u;
static uint32_t g_dx_nb_svt_blocks_h = 0u;
static NbSvtWeightsGpu g_dx_nb_svt_weights[PORA_DX_MAX_NB_SVT_MATERIALS] = {0};
static uint32_t g_dx_nb_svt_weight_count = 0u;
static uint32_t g_dx_nb_svt_vram_kb = 0u;
static NanitePrevInstanceGpu g_dx_auto_prev_insts[4096] = {0};
static size_t g_dx_auto_prev_count = 0u;

static uint8_t *dx12_read_file(const char *path, size_t *out_len) {
    if (!path || !out_len) return NULL;
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz <= 0) { fclose(fp); return NULL; }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return NULL; }
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_len = (size_t)sz;
    return buf;
}

int32_t pora_dx12_abi_verify(void) {
    return (sizeof(FrameUniforms) == 400
        && sizeof(DrawInstance) == 64
        && sizeof(PointLightGpu) == 32
        && sizeof(VertexGpu) == 32
        && sizeof(MeshDescriptorGpu) == 32
        && sizeof(MeshletClusterGpu) == 64
        && sizeof(SvtFeedbackGpu) == 16
        && sizeof(ParticleGpu) == 48
        && sizeof(ParticleEmitterGpu) == 32
        && sizeof(SkinWeightGpu) == 32
        && sizeof(BoneMatGpu) == 48
        && sizeof(DualQuatGpu) == 32
        && sizeof(SdfOccluderGpu) == 32
        && sizeof(NaniteClusterGpu) == 96
        && sizeof(NaniteDrawTaskGpu) == 16
        && sizeof(NanitePrevInstanceGpu) == 32
        && sizeof(NbSvtBlockGpu) == 16
        && sizeof(NbSvtWeightsGpu) == 64
        && sizeof(PoraDx12RenderStats) == 152) ? 0 : -1;
}

int32_t pora_dx12_upload_mesh_pool(
    const VertexGpu *vertices,
    size_t vertex_count,
    const uint32_t *indices,
    size_t index_count,
    const MeshletClusterGpu *clusters,
    size_t cluster_count,
    const MeshDescriptorGpu *meshes,
    size_t mesh_count
) {
    if ((vertex_count > 0 && !vertices) || (index_count > 0 && !indices) ||
        (cluster_count > 0 && !clusters) || (mesh_count > 0 && !meshes)) {
        return -1;
    }
    free(g_dx_pool.verts); g_dx_pool.verts = NULL; g_dx_pool.v_count = 0;
    free(g_dx_pool.indices); g_dx_pool.indices = NULL; g_dx_pool.i_count = 0;
    free(g_dx_pool.clusters); g_dx_pool.clusters = NULL; g_dx_pool.c_count = 0;
    g_dx_pool.mesh_count = 0;

    if (mesh_count == 0u || vertex_count == 0u || index_count == 0u) return 0;

    size_t cm = mesh_count > PORA_MAX_MESH_SLOTS ? PORA_MAX_MESH_SLOTS : mesh_count;
    g_dx_pool.verts = (VertexGpu *)malloc(vertex_count * sizeof(VertexGpu));
    g_dx_pool.indices = (uint32_t *)malloc(index_count * sizeof(uint32_t));
    if (!g_dx_pool.verts || !g_dx_pool.indices) {
        free(g_dx_pool.verts); free(g_dx_pool.indices);
        memset(&g_dx_pool, 0, sizeof(g_dx_pool));
        return -2;
    }
    memcpy(g_dx_pool.verts, vertices, vertex_count * sizeof(VertexGpu));
    memcpy(g_dx_pool.indices, indices, index_count * sizeof(uint32_t));
    g_dx_pool.v_count = vertex_count;
    g_dx_pool.i_count = index_count;

    if (cluster_count > 0u) {
        g_dx_pool.clusters = (MeshletClusterGpu *)malloc(cluster_count * sizeof(MeshletClusterGpu));
        if (!g_dx_pool.clusters) {
            free(g_dx_pool.verts); free(g_dx_pool.indices);
            memset(&g_dx_pool, 0, sizeof(g_dx_pool));
            return -2;
        }
        memcpy(g_dx_pool.clusters, clusters, cluster_count * sizeof(MeshletClusterGpu));
        g_dx_pool.c_count = cluster_count;
    }
    memcpy(g_dx_pool.meshes, meshes, cm * sizeof(MeshDescriptorGpu));
    g_dx_pool.mesh_count = (uint32_t)cm;
    return 0;
}

int32_t pora_dx12_upload_svt_atlas(
    const uint8_t *rgba_pixels,
    size_t rgba_len,
    uint32_t atlas_width,
    uint32_t atlas_height,
    const uint8_t *indirection_rgba,
    size_t indirection_len,
    uint32_t indirection_width,
    uint32_t indirection_height
) {
    if (atlas_width == 0u || atlas_height == 0u || atlas_width > 16384u || atlas_height > 16384u ||
        indirection_width == 0u || indirection_height == 0u || indirection_width > 4096u || indirection_height > 4096u) {
        return -1;
    }
    size_t need_atlas = (size_t)atlas_width * (size_t)atlas_height * 4u;
    size_t need_ind = (size_t)indirection_width * (size_t)indirection_height * 4u;
    if (!rgba_pixels || rgba_len < need_atlas || !indirection_rgba || indirection_len < need_ind) {
        return -1;
    }
    uint8_t *a_copy = (uint8_t *)malloc(need_atlas);
    uint8_t *i_copy = (uint8_t *)malloc(need_ind);
    if (!a_copy || !i_copy) {
        free(a_copy); free(i_copy);
        return -2;
    }
    memcpy(a_copy, rgba_pixels, need_atlas);
    memcpy(i_copy, indirection_rgba, need_ind);
    uint32_t res_pages = 0u;
    size_t ipx = (size_t)indirection_width * (size_t)indirection_height;
    for (size_t k = 0; k < ipx; k++) {
        if (i_copy[k * 4u + 3u] > 0u) res_pages++;
    }
    free(g_dx_svt.atlas_rgba);
    free(g_dx_svt.ind_rgba);
    g_dx_svt.atlas_rgba = a_copy;
    g_dx_svt.atlas_w = atlas_width;
    g_dx_svt.atlas_h = atlas_height;
    g_dx_svt.ind_rgba = i_copy;
    g_dx_svt.ind_w = indirection_width;
    g_dx_svt.ind_h = indirection_height;
    g_dx_svt.resident_pages = res_pages;
    g_dx_svt.uploaded = 1;
    return 0;
}

int32_t pora_dx12_upload_svt_normal_atlas(
    const uint8_t *normal_rgba,
    size_t normal_len,
    uint32_t width,
    uint32_t height
) {
    if (width == 0u || height == 0u || width > 16384u || height > 16384u) return -1;
    size_t need = (size_t)width * (size_t)height * 4u;
    if (!normal_rgba || normal_len < need) return -1;
    uint8_t *n_copy = (uint8_t *)malloc(need);
    if (!n_copy) return -2;
    memcpy(n_copy, normal_rgba, need);
    free(g_dx_svt.normal_rgba);
    g_dx_svt.normal_rgba = n_copy;
    g_dx_svt.normal_w = width;
    g_dx_svt.normal_h = height;
    g_dx_svt.normal_uploaded = 1;
    return 0;
}

int32_t pora_dx12_upload_particle_emitters(
    const ParticleEmitterGpu *emitters,
    size_t emitter_count
) {
    if (emitter_count > PORA_DX_MAX_EMITTERS || (emitter_count > 0u && !emitters)) return -1;
    if (emitter_count > 0u) {
        memcpy(g_dx_emitters, emitters, emitter_count * sizeof(ParticleEmitterGpu));
    }
    g_dx_emitter_count = (uint32_t)emitter_count;
    return 0;
}

int32_t pora_dx12_upload_skin_weights(
    const SkinWeightGpu *weights,
    size_t weight_count
) {
    if (weight_count > 0u && !weights) return -1;
    free(g_dx_skin_weights);
    g_dx_skin_weights = NULL;
    g_dx_skin_weight_count = 0u;
    if (weight_count == 0u) return 0;
    g_dx_skin_weights = (SkinWeightGpu *)malloc(weight_count * sizeof(SkinWeightGpu));
    if (!g_dx_skin_weights) return -2;
    memcpy(g_dx_skin_weights, weights, weight_count * sizeof(SkinWeightGpu));
    g_dx_skin_weight_count = weight_count;
    return 0;
}

int32_t pora_dx12_upload_bone_palettes(
    const BoneMatGpu *bones,
    size_t bone_count
) {
    if (bone_count > PORA_DX_MAX_SKIN_BONES || (bone_count > 0u && !bones)) return -1;
    if (bone_count > 0u) {
        memcpy(g_dx_bone_palettes, bones, bone_count * sizeof(BoneMatGpu));
    }
    g_dx_bone_palette_count = (uint32_t)bone_count;
    return 0;
}

int32_t pora_dx12_upload_sdf_occluders(
    const SdfOccluderGpu *occluders,
    size_t occluder_count
) {
    if (occluder_count > PORA_DX_MAX_SDF_OCCLUDERS || (occluder_count > 0u && !occluders)) return -1;
    if (occluder_count > 0u) {
        memcpy(g_dx_sdf_occluders, occluders, occluder_count * sizeof(SdfOccluderGpu));
    }
    g_dx_sdf_occluder_count = (uint32_t)occluder_count;
    return 0;
}

int32_t pora_dx12_upload_nanite_dag(
    const NaniteClusterGpu *clusters,
    size_t cluster_count,
    const uint32_t *packed_tris,
    size_t tri_count,
    const NanitePrevInstanceGpu *prev_instances,
    size_t prev_instance_count
) {
    if ((cluster_count > 0u && !clusters) || (tri_count > 0u && !packed_tris) ||
        (prev_instance_count > 0u && !prev_instances)) {
        return -1;
    }
    // Full reset ONLY when all three slices are empty; passing empty `clusters`/`packed_tris`
    // with non-empty `prev_instances` updates per-frame previous poses WITHOUT wiping static DAG!
    if (cluster_count == 0u && tri_count == 0u && prev_instance_count == 0u) {
        free(g_dx_nanite_clusters); g_dx_nanite_clusters = NULL; g_dx_nanite_cluster_count = 0u;
        free(g_dx_nanite_tris); g_dx_nanite_tris = NULL; g_dx_nanite_tri_count = 0u;
        free(g_dx_nanite_prev_insts); g_dx_nanite_prev_insts = NULL; g_dx_nanite_prev_inst_count = 0u;
        g_dx_nanite_mesh2_mat_slot = 0u;
        g_dx_auto_prev_count = 0u;
        return 0;
    }
    if (cluster_count > 0u && tri_count > 0u) {
        NaniteClusterGpu *nc = (NaniteClusterGpu *)malloc(cluster_count * sizeof(NaniteClusterGpu));
        uint32_t *nt = (uint32_t *)malloc(tri_count * sizeof(uint32_t));
        if (!nc || !nt) {
            free(nc); free(nt);
            return -2;
        }
        memcpy(nc, clusters, cluster_count * sizeof(NaniteClusterGpu));
        memcpy(nt, packed_tris, tri_count * sizeof(uint32_t));
        free(g_dx_nanite_clusters);
        free(g_dx_nanite_tris);
        g_dx_nanite_clusters = nc;
        g_dx_nanite_tris = nt;
        g_dx_nanite_cluster_count = cluster_count;
        g_dx_nanite_tri_count = tri_count;
        g_dx_nanite_mesh2_mat_slot = 0u;
        for (size_t ci = 0; ci < cluster_count; ci++) {
            if (clusters[ci].mesh_id == 2u) {
                g_dx_nanite_mesh2_mat_slot = clusters[ci].material_slot_tag & 0xFu;
                break;
            }
        }
        g_dx_auto_prev_count = 0u;
    } else if (cluster_count > 0u || tri_count > 0u) {
        return -1;
    }
    if (prev_instance_count > 0u) {
        NanitePrevInstanceGpu *np = (NanitePrevInstanceGpu *)malloc(prev_instance_count * sizeof(NanitePrevInstanceGpu));
        if (!np) return -2;
        memcpy(np, prev_instances, prev_instance_count * sizeof(NanitePrevInstanceGpu));
        free(g_dx_nanite_prev_insts);
        g_dx_nanite_prev_insts = np;
        g_dx_nanite_prev_inst_count = prev_instance_count;
    }
    return 0;
}

int32_t pora_dx12_upload_nb_svt_atlas(
    const NbSvtBlockGpu *blocks,
    size_t block_count,
    uint32_t blocks_w,
    uint32_t blocks_h,
    const NbSvtWeightsGpu *weights,
    size_t weight_count
) {
    if ((block_count > 0u && !blocks) || (weight_count > 0u && !weights) ||
        weight_count > PORA_DX_MAX_NB_SVT_MATERIALS) {
        return -1;
    }
    free(g_dx_nb_svt_blocks); g_dx_nb_svt_blocks = NULL;
    g_dx_nb_svt_block_count = 0u;
    g_dx_nb_svt_blocks_w = 0u;
    g_dx_nb_svt_blocks_h = 0u;
    g_dx_nb_svt_weight_count = 0u;
    g_dx_nb_svt_vram_kb = 0u;
    if (block_count == 0u || blocks_w == 0u || blocks_h == 0u) return 0;
    if ((uint64_t)blocks_w * (uint64_t)blocks_h > (uint64_t)block_count) return -1;
    g_dx_nb_svt_blocks = (NbSvtBlockGpu *)malloc(block_count * sizeof(NbSvtBlockGpu));
    if (!g_dx_nb_svt_blocks) return -2;
    memcpy(g_dx_nb_svt_blocks, blocks, block_count * sizeof(NbSvtBlockGpu));
    g_dx_nb_svt_block_count = block_count;
    g_dx_nb_svt_blocks_w = blocks_w;
    g_dx_nb_svt_blocks_h = blocks_h;
    if (weight_count > 0u) {
        memcpy(g_dx_nb_svt_weights, weights, weight_count * sizeof(NbSvtWeightsGpu));
        g_dx_nb_svt_weight_count = (uint32_t)weight_count;
    }
    size_t total_b = block_count * sizeof(NbSvtBlockGpu) + weight_count * sizeof(NbSvtWeightsGpu);
    g_dx_nb_svt_vram_kb = (uint32_t)((total_b + 1023u) / 1024u);
    (void)g_dx_nanite_cluster_count; (void)g_dx_nanite_tri_count; (void)g_dx_nanite_prev_inst_count;
    (void)g_dx_nb_svt_block_count; (void)g_dx_nb_svt_blocks_w; (void)g_dx_nb_svt_blocks_h;
    (void)g_dx_nb_svt_weight_count; (void)g_dx_nb_svt_vram_kb;
    (void)g_dx_auto_prev_insts; (void)g_dx_auto_prev_count;
    (void)g_dx_nanite_mesh2_mat_slot;
    (void)dx12_detect_mt_workers;
    (void)dx12_fill_pcg_scatter_params;
    return 0;
}

int32_t pora_dx12_validate_hlsl_dir(const char *shader_dir) {
    if (!shader_dir) return -1;
    static const char *kFiles[27] = {
        "sky_vs.hlsl", "sky_fs.hlsl", "arena_vs.hlsl", "arena_fs.hlsl",
        "vsm_depth_vs.hlsl", "hiz_downsample_cs.hlsl", "mega_cull_cs.hlsl",
        "xpbd_cloth_cs.hlsl", "rc_gtao_cs.hlsl", "rt_sdf_trace_cs.hlsl",
        "rt_hw_query_cs.hlsl",
        "particle_sim_cs.hlsl", "particle_vs.hlsl", "particle_fs.hlsl",
        "ssr_trace_cs.hlsl", "post_agx_fs.hlsl",
        "nanite_cull_cs.hlsl", "nanite_skin_verts_cs.hlsl",
        "nanite_hw_vis_vs.hlsl", "nanite_hw_vis_fs.hlsl",
        "nanite_sw_clear_cs.hlsl", "nanite_sw_depth_cs.hlsl",
        "nanite_sw_vis_cs.hlsl", "nanite_vis_merge_cs.hlsl",
        "nanite_material_shade_cs.hlsl", "nanite_tsr_resolve_cs.hlsl",
        "pcg_scatter_cs.hlsl"
    };
    char p[512];
    for (int i = 0; i < 27; i++) {
        snprintf(p, sizeof(p), "%s/%s", shader_dir, kFiles[i]);
        size_t len = 0;
        uint8_t *b = dx12_read_file(p, &len);
        if (!b || len < 64u) {
            free(b);
            return -(i + 2);
        }
        free(b);
    }
    return 0;
}

int32_t pora_dx12_selftest_geom_png(const char *tmp_png_path) {
    PoraGeomData geom;
    pora_geom_build(&geom);
    int ok = (geom.v_count > 600u && geom.i_count > 2000u && geom.c_count >= 6u && geom.ranges[4].index_count > 30u);
    pora_geom_free(&geom);
    if (!ok) return -1;
    char auto_path[512];
    const char *path = tmp_png_path;
    int unlink_after = 0;
    if (!path || !path[0]) {
        const char *td = getenv("TMPDIR");
        if (!td || !td[0]) td = getenv("TEMP");
        if (!td || !td[0]) td = "/tmp";
        snprintf(auto_path, sizeof(auto_path), "%s/pora_dx12_selftest.png", td);
        path = auto_path;
        unlink_after = 1;
    }
    uint8_t px[16 * 16 * 4];
    for (uint32_t i = 0; i < 16u * 16u; i++) {
        px[i * 4 + 0] = 220u;
        px[i * 4 + 1] = 120u;
        px[i * 4 + 2] = 48u;
        px[i * 4 + 3] = 255u;
    }
    if (pora_write_rgba_png(px, 16u, 16u, path) != 0) return -2;
    size_t flen = 0;
    uint8_t *fb = dx12_read_file(path, &flen);
    int valid_png = (fb && flen > 64u && fb[0] == 137u && fb[1] == 80u && fb[2] == 78u && fb[3] == 71u);
    free(fb);
    if (unlink_after) remove(path);
    return valid_png ? 0 : -3;
}

#if defined(_WIN32)
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>

static uint64_t dx12_now_us(void) {
    LARGE_INTEGER freq, ctr;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&ctr);
    return (uint64_t)((ctr.QuadPart * 1000000ll) / (freq.QuadPart > 0 ? freq.QuadPart : 1ll));
}

static ID3D12Resource *dx12_create_buffer_ex(
    ID3D12Device *dev,
    D3D12_HEAP_TYPE heap_type,
    uint64_t size,
    D3D12_RESOURCE_FLAGS flags,
    D3D12_RESOURCE_STATES init_state
) {
    D3D12_HEAP_PROPERTIES hp;
    memset(&hp, 0, sizeof(hp));
    hp.Type = heap_type;
    D3D12_RESOURCE_DESC rd;
    memset(&rd, 0, sizeof(rd));
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = size > 0 ? size : 256ull;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = flags;
    ID3D12Resource *res = NULL;
    if (FAILED(ID3D12Device_CreateCommittedResource(dev, &hp, D3D12_HEAP_FLAG_NONE, &rd, init_state, NULL, &IID_ID3D12Resource, (void **)&res))) {
        return NULL;
    }
    return res;
}

static ID3D12Resource *dx12_create_buffer(
    ID3D12Device *dev,
    D3D12_HEAP_TYPE heap_type,
    uint64_t size,
    D3D12_RESOURCE_STATES init_state
) {
    return dx12_create_buffer_ex(dev, heap_type, size, D3D12_RESOURCE_FLAG_NONE, init_state);
}

static int dx12_upload_buf(ID3D12Resource *res, const void *src, size_t bytes) {
    if (!res) return -1;
    void *ptr = NULL;
    if (FAILED(ID3D12Resource_Map(res, 0, NULL, &ptr)) || !ptr) return -2;
    if (src) memcpy(ptr, src, bytes);
    else memset(ptr, 0, bytes);
    ID3D12Resource_Unmap(res, 0, NULL);
    return 0;
}

static ID3D12Resource *dx12_create_tex2d(
    ID3D12Device *dev,
    uint32_t w,
    uint32_t h,
    DXGI_FORMAT fmt,
    UINT samples,
    D3D12_RESOURCE_FLAGS flags,
    D3D12_RESOURCE_STATES init_state,
    const D3D12_CLEAR_VALUE *cv
) {
    D3D12_HEAP_PROPERTIES hp;
    memset(&hp, 0, sizeof(hp));
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC td;
    memset(&td, 0, sizeof(td));
    td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = w;
    td.Height = h;
    td.DepthOrArraySize = 1;
    td.MipLevels = 1;
    td.Format = fmt;
    td.SampleDesc.Count = samples;
    td.Flags = flags;
    ID3D12Resource *res = NULL;
    if (FAILED(ID3D12Device_CreateCommittedResource(dev, &hp, D3D12_HEAP_FLAG_NONE, &td, init_state, cv, &IID_ID3D12Resource, (void **)&res))) {
        return NULL;
    }
    return res;
}

static void dx12_barrier(
    ID3D12GraphicsCommandList *cl,
    ID3D12Resource *res,
    D3D12_RESOURCE_STATES before,
    D3D12_RESOURCE_STATES after
) {
    if (!res || before == after) return;
    D3D12_RESOURCE_BARRIER b;
    memset(&b, 0, sizeof(b));
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    ID3D12GraphicsCommandList_ResourceBarrier(cl, 1, &b);
}

static void dx12_uav_barrier(ID3D12GraphicsCommandList *cl, ID3D12Resource *res) {
    D3D12_RESOURCE_BARRIER b;
    memset(&b, 0, sizeof(b));
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = res;
    ID3D12GraphicsCommandList_ResourceBarrier(cl, 1, &b);
}

static void dx12_srv_tlas(
    ID3D12Device *dev,
    D3D12_GPU_VIRTUAL_ADDRESS tlas_va,
    D3D12_CPU_DESCRIPTOR_HANDLE h
) {
    D3D12_SHADER_RESOURCE_VIEW_DESC sd;
    memset(&sd, 0, sizeof(sd));
    sd.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
    sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sd.RaytracingAccelerationStructure.Location = tlas_va;
    ID3D12Device_CreateShaderResourceView(dev, NULL, &sd, h);
}

static D3D12_STATIC_SAMPLER_DESC dx12_linear_clamp_sampler(UINT reg, D3D12_SHADER_VISIBILITY vis) {
    D3D12_STATIC_SAMPLER_DESC s;
    memset(&s, 0, sizeof(s));
    s.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    s.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    s.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    s.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    s.MipLODBias = 0.0f;
    s.MaxAnisotropy = 1;
    s.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
    s.BorderColor = D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK;
    s.MinLOD = 0.0f;
    s.MaxLOD = D3D12_FLOAT32_MAX;
    s.ShaderRegister = reg;
    s.RegisterSpace = 0;
    s.ShaderVisibility = vis;
    return s;
}

static int dx12_create_rootsig(ID3D12Device *dev, const D3D12_ROOT_SIGNATURE_DESC *rsd, ID3D12RootSignature **out_rs) {
    ID3DBlob *rs_blob = NULL, *rs_err = NULL;
    HRESULT hr = D3D12SerializeRootSignature(rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rs_blob, &rs_err);
    if (FAILED(hr) || !rs_blob) {
        if (rs_err) {
            fprintf(stderr, "pora_dx12: D3D12SerializeRootSignature failed: %.*s\n",
                    (int)ID3D10Blob_GetBufferSize(rs_err), (const char *)ID3D10Blob_GetBufferPointer(rs_err));
            ID3D10Blob_Release(rs_err);
        }
        if (rs_blob) ID3D10Blob_Release(rs_blob);
        return -1;
    }
    hr = ID3D12Device_CreateRootSignature(
        dev, 0, ID3D10Blob_GetBufferPointer(rs_blob), ID3D10Blob_GetBufferSize(rs_blob),
        &IID_ID3D12RootSignature, (void **)out_rs
    );
    ID3D10Blob_Release(rs_blob);
    if (rs_err) ID3D10Blob_Release(rs_err);
    return (SUCCEEDED(hr) && *out_rs != NULL) ? 0 : -2;
}

static int dx12_create_compute_pso(
    ID3D12Device *dev,
    ID3D12RootSignature *rs,
    const uint8_t *code,
    size_t len,
    ID3D12PipelineState **out_pso
) {
    if (!rs || !code || len == 0) return -1;
    D3D12_COMPUTE_PIPELINE_STATE_DESC cpd;
    memset(&cpd, 0, sizeof(cpd));
    cpd.pRootSignature = rs;
    cpd.CS.pShaderBytecode = code;
    cpd.CS.BytecodeLength = len;
    HRESULT hr = ID3D12Device_CreateComputePipelineState(dev, &cpd, &IID_ID3D12PipelineState, (void **)out_pso);
    return (SUCCEEDED(hr) && *out_pso != NULL) ? 0 : -2;
}

static void dx12_srv_buf(
    ID3D12Device *dev,
    ID3D12Resource *res,
    UINT first_elem,
    UINT num_elems,
    UINT stride,
    D3D12_CPU_DESCRIPTOR_HANDLE h
) {
    D3D12_SHADER_RESOURCE_VIEW_DESC sd;
    memset(&sd, 0, sizeof(sd));
    sd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sd.Buffer.FirstElement = first_elem;
    sd.Buffer.NumElements = num_elems > 0 ? num_elems : 1u;
    sd.Buffer.StructureByteStride = stride;
    ID3D12Device_CreateShaderResourceView(dev, res, &sd, h);
}

static void dx12_srv_tex2d(
    ID3D12Device *dev,
    ID3D12Resource *res,
    DXGI_FORMAT fmt,
    D3D12_CPU_DESCRIPTOR_HANDLE h
) {
    D3D12_SHADER_RESOURCE_VIEW_DESC sd;
    memset(&sd, 0, sizeof(sd));
    sd.Format = fmt;
    sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sd.Texture2D.MipLevels = 1;
    ID3D12Device_CreateShaderResourceView(dev, res, &sd, h);
}

static void dx12_uav_buf(
    ID3D12Device *dev,
    ID3D12Resource *res,
    UINT num_elems,
    UINT stride,
    D3D12_CPU_DESCRIPTOR_HANDLE h
) {
    D3D12_UNORDERED_ACCESS_VIEW_DESC ud;
    memset(&ud, 0, sizeof(ud));
    ud.Format = DXGI_FORMAT_UNKNOWN;
    ud.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    ud.Buffer.FirstElement = 0;
    ud.Buffer.NumElements = num_elems > 0 ? num_elems : 1u;
    ud.Buffer.StructureByteStride = stride;
    ID3D12Device_CreateUnorderedAccessView(dev, res, NULL, &ud, h);
}

static void dx12_uav_tex2d(
    ID3D12Device *dev,
    ID3D12Resource *res,
    DXGI_FORMAT fmt,
    D3D12_CPU_DESCRIPTOR_HANDLE h
) {
    D3D12_UNORDERED_ACCESS_VIEW_DESC ud;
    memset(&ud, 0, sizeof(ud));
    ud.Format = fmt;
    ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    ud.Texture2D.MipSlice = 0;
    ID3D12Device_CreateUnorderedAccessView(dev, res, NULL, &ud, h);
}

static uint8_t *dx12_load_dxil(const char *shader_dir, const char *name, size_t *out_len) {
    char p[PORA_SHADER_PATH_CAP + 64];
    snprintf(p, sizeof(p), "%s/%s", shader_dir, name);
    uint8_t *bytes = dx12_read_file(p, out_len);
    if (!bytes || *out_len == 0u) {
        free(bytes);
        pora_gpu_error_set("shader missing or empty: %s", p);
        return NULL;
    }
    return bytes;
}

static void dx12_end_ts(ID3D12GraphicsCommandList *cl, ID3D12QueryHeap *qh, UINT idx) {
    if (qh) ID3D12GraphicsCommandList_EndQuery(cl, qh, D3D12_QUERY_TYPE_TIMESTAMP, idx);
}

static void dx12_init_cloth_particles(PoraDxClothParticleGpu *dst, uint32_t count) {
    for (uint32_t i = 0; i < count; i++) {
        uint32_t row = i / 8u;
        uint32_t col = i % 8u;
        float x = ((float)col - 3.5f) * 0.22f;
        float y = 3.85f - (float)row * 0.22f;
        float z = -0.68f;
        float inv_m = (row == 0u) ? 0.0f : 1.0f;
        dst[i] = (PoraDxClothParticleGpu){
            .pos_inv_mass = {x, y, z, inv_m},
            .prev_pos_pad = {x, y, z, (float)col * 0.7f + (float)row * 0.35f},
        };
    }
}

static int dx12_inst_is_skinned(const DrawInstance *inst) {
    if (!inst || inst->metal_emit_flash[3] < 4096.0f) return 0;
    uint32_t p = (uint32_t)llroundf(inst->metal_emit_flash[3]);
    return (((p >> 12u) & 0xFFFu) != 0u) ? 1 : 0;
}

static uint32_t dx12_build_world_clusters(
    const DrawInstance *instances,
    size_t instance_count,
    const MeshDescriptorGpu *meshes,
    uint32_t mesh_count,
    const MeshletClusterGpu *pool_clusters,
    size_t pool_cluster_count,
    MeshletClusterGpu *out_world,
    uint32_t cap
) {
    if (!instances || !meshes || !pool_clusters || !out_world || pool_cluster_count == 0u) return 0u;
    uint32_t w_cnt = 0u;
    for (size_t i = 0; i < instance_count && w_cnt < cap; i++) {
        int mk = (int)lroundf(instances[i].scale_mesh[3]);
        if (mk < 0 || (uint32_t)mk >= mesh_count) mk = 0;
        uint32_t fc = meshes[mk].first_cluster;
        uint32_t cc = meshes[mk].cluster_count;
        if ((size_t)fc >= pool_cluster_count) continue;
        if ((size_t)(fc + cc) > pool_cluster_count) cc = (uint32_t)(pool_cluster_count - fc);

        int skinned = dx12_inst_is_skinned(&instances[i]);
        PoraTurn turn = pora_turn(instances[i].pos_yaw[3], instances[i].metal_emit_flash[3]);
        float sx = instances[i].scale_mesh[0], sy_s = instances[i].scale_mesh[1], sz = instances[i].scale_mesh[2];
        float max_s = fmaxf(fabsf(sx), fmaxf(fabsf(sy_s), fabsf(sz)));
        if (max_s < 1e-3f) max_s = 1.0f;
        float min_s = fminf(fabsf(sx), fminf(fabsf(sy_s), fabsf(sz)));
        float aniso_pad = (min_s < max_s * 0.72f) ? ((1.0f - min_s / max_s) * 0.10f) : 0.0f;
        int extreme_aniso = (min_s < max_s * 0.15f) ? 1 : 0;

        for (uint32_t ci = 0; ci < cc && w_cnt < cap; ci++) {
            MeshletClusterGpu lc = pool_clusters[fc + ci];
            float bx = lc.bound_sphere[0] * sx, by = lc.bound_sphere[1] * sy_s, bz = lc.bound_sphere[2] * sz;
            float wx = pora_turned(&turn, 0, bx, by, bz) + instances[i].pos_yaw[0];
            float wy = pora_turned(&turn, 1, bx, by, bz) + instances[i].pos_yaw[1];
            float wz = pora_turned(&turn, 2, bx, by, bz) + instances[i].pos_yaw[2];
            float wr = fmaxf(lc.bound_sphere[3] * max_s, 0.05f);
            if (skinned) wr *= 1.35f;

            float px = lc.lod_parent_sphere[0] * sx, py = lc.lod_parent_sphere[1] * sy_s, pz = lc.lod_parent_sphere[2] * sz;
            float wpx = pora_turned(&turn, 0, px, py, pz) + instances[i].pos_yaw[0];
            float wpy = pora_turned(&turn, 1, px, py, pz) + instances[i].pos_yaw[1];
            float wpz = pora_turned(&turn, 2, px, py, pz) + instances[i].pos_yaw[2];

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

            out_world[w_cnt++] = (MeshletClusterGpu){
                .bound_sphere = {wx, wy, wz, wr},
                .cone_axis_cutoff = {wax, way, waz, c_cutoff},
                .lod_parent_sphere = {wpx, wpy, wpz, lc.lod_parent_sphere[3] * max_s},
                .index_lod_err = {lc.index_lod_err[0], lc.index_lod_err[1], new_packed, lc.index_lod_err[3] * max_s},
            };
        }
    }
    return w_cnt;
}
#endif

int32_t pora_dx12_probe(PoraDx12ProbeInfo *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
#if defined(_WIN32)
    IDXGIFactory6 *factory = NULL;
    if (FAILED(CreateDXGIFactory1(&IID_IDXGIFactory6, (void **)&factory))) return -2;

    BOOL tearing = FALSE;
    IDXGIFactory5 *f5 = NULL;
    if (SUCCEEDED(IDXGIFactory6_QueryInterface(factory, &IID_IDXGIFactory5, (void **)&f5))) {
        if (SUCCEEDED(IDXGIFactory5_CheckFeatureSupport(f5, DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing, sizeof(tearing)))) {
            out->allow_tearing_vrr = tearing ? 1u : 0u;
        }
        IDXGIFactory5_Release(f5);
    }

    IDXGIAdapter1 *adapter = NULL;
    ID3D12Device *device = NULL;
    if (SUCCEEDED(IDXGIFactory6_EnumAdapterByGpuPreference(factory, 0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, &IID_IDXGIAdapter1, (void **)&adapter))) {
        if (SUCCEEDED(D3D12CreateDevice((IUnknown *)adapter, D3D_FEATURE_LEVEL_12_0, &IID_ID3D12Device, (void **)&device))) {
            out->available = 1u;
        }
        IDXGIAdapter1_Release(adapter);
    }
    if (!device) {
        if (SUCCEEDED(IDXGIFactory6_EnumWarpAdapter(factory, &IID_IDXGIAdapter1, (void **)&adapter))) {
            if (SUCCEEDED(D3D12CreateDevice((IUnknown *)adapter, D3D_FEATURE_LEVEL_12_0, &IID_ID3D12Device, (void **)&device))) {
                out->available = 1u;
                out->warp_fallback = 1u;
            }
            IDXGIAdapter1_Release(adapter);
        }
    }
    if (device) {
        D3D12_FEATURE_DATA_D3D12_OPTIONS5 opt5;
        memset(&opt5, 0, sizeof(opt5));
        if (SUCCEEDED(ID3D12Device_CheckFeatureSupport(device, D3D12_FEATURE_D3D12_OPTIONS5, &opt5, sizeof(opt5)))) {
            out->raytracing_tier = (uint32_t)opt5.RaytracingTier;
        }
        D3D12_FEATURE_DATA_D3D12_OPTIONS7 opt7;
        memset(&opt7, 0, sizeof(opt7));
        if (SUCCEEDED(ID3D12Device_CheckFeatureSupport(device, D3D12_FEATURE_D3D12_OPTIONS7, &opt7, sizeof(opt7)))) {
            out->mesh_shader_tier = (uint32_t)opt7.MeshShaderTier;
        }
        ID3D12Device_Release(device);
    }
    IDXGIFactory6_Release(factory);
    return out->available ? 0 : -3;
#else
    return -99;
#endif
}

#if defined(_WIN32)

typedef struct {
    IDXGIFactory6 *factory;
    ID3D12Device *dev;
    ID3D12Device5 *dev5;
    ID3D12CommandQueue *queue;
    ID3D12CommandSignature *cmd_sig;
    ID3D12CommandSignature *cmd_sig_draw;
    ID3D12CommandSignature *cmd_sig_dispatch;
    ID3D12QueryHeap *ts_heap;

    ID3D12RootSignature *gfx_rs, *mega_rs, *hiz_rs, *vsm_fb_rs;
    ID3D12RootSignature *rc_rs, *rt_rs, *rt_hw_rs, *bloom_rs, *post_gfx_rs;
    ID3D12RootSignature *part_sim_rs, *part_gfx_rs;
    ID3D12RootSignature *nanite_cull_rs, *pcg_scatter_rs, *nanite_skin_rs, *nanite_hw_rs;
    ID3D12RootSignature *nanite_sw_rs, *nanite_merge_rs, *nanite_shade_rs, *nanite_tsr_rs;

    ID3D12PipelineState *sky_pso, *mesh_pso, *sky_esports_pso, *mesh_esports_pso;
    ID3D12PipelineState *vsm_pso, *depth_prepass_pso;
    ID3D12PipelineState *mega_cull_pso, *restir_pso, *xpbd_cloth_pso, *hiz_pso, *vsm_fb_pso;
    ID3D12PipelineState *rc_gtao_pso, *rc_merge_pso, *rt_sdf_pso, *rt_hw_pso;
    ID3D12PipelineState *particle_sim_pso, *particle_hdr_pso, *ssr_trace_pso;
    ID3D12PipelineState *bloom_down_pso, *bloom_up_pso, *post_agx_pso;
    ID3D12PipelineState *nanite_cull_pso, *pcg_scatter_pso, *nanite_skin_pso, *nanite_hw_vis_pso;
    ID3D12PipelineState *nanite_sw_clear_pso, *nanite_sw_depth_pso, *nanite_sw_vis_pso;
    ID3D12PipelineState *nanite_vis_merge_pso, *nanite_shade_pso, *nanite_tsr_pso;

    int warp_fallback;
    int allow_tearing;
    int has_dxr_inline;
    int full_wave4;
    int has_ssr;
    int full_wave5;
    int full_wave6;
    int full_wave8;
} PoraDx12Runtime;

static void dx12_runtime_destroy(PoraDx12Runtime *rt) {
    if (!rt) return;
    if (rt->ts_heap) ID3D12QueryHeap_Release(rt->ts_heap);
    if (rt->nanite_tsr_pso) ID3D12PipelineState_Release(rt->nanite_tsr_pso);
    if (rt->nanite_shade_pso) ID3D12PipelineState_Release(rt->nanite_shade_pso);
    if (rt->nanite_vis_merge_pso) ID3D12PipelineState_Release(rt->nanite_vis_merge_pso);
    if (rt->nanite_sw_vis_pso) ID3D12PipelineState_Release(rt->nanite_sw_vis_pso);
    if (rt->nanite_sw_depth_pso) ID3D12PipelineState_Release(rt->nanite_sw_depth_pso);
    if (rt->nanite_sw_clear_pso) ID3D12PipelineState_Release(rt->nanite_sw_clear_pso);
    if (rt->nanite_hw_vis_pso) ID3D12PipelineState_Release(rt->nanite_hw_vis_pso);
    if (rt->nanite_skin_pso) ID3D12PipelineState_Release(rt->nanite_skin_pso);
    if (rt->pcg_scatter_pso) ID3D12PipelineState_Release(rt->pcg_scatter_pso);
    if (rt->nanite_cull_pso) ID3D12PipelineState_Release(rt->nanite_cull_pso);
    if (rt->post_agx_pso) ID3D12PipelineState_Release(rt->post_agx_pso);
    if (rt->bloom_up_pso) ID3D12PipelineState_Release(rt->bloom_up_pso);
    if (rt->bloom_down_pso) ID3D12PipelineState_Release(rt->bloom_down_pso);
    if (rt->ssr_trace_pso) ID3D12PipelineState_Release(rt->ssr_trace_pso);
    if (rt->particle_hdr_pso) ID3D12PipelineState_Release(rt->particle_hdr_pso);
    if (rt->particle_sim_pso) ID3D12PipelineState_Release(rt->particle_sim_pso);
    if (rt->rt_hw_pso) ID3D12PipelineState_Release(rt->rt_hw_pso);
    if (rt->rt_sdf_pso) ID3D12PipelineState_Release(rt->rt_sdf_pso);
    if (rt->rc_merge_pso) ID3D12PipelineState_Release(rt->rc_merge_pso);
    if (rt->rc_gtao_pso) ID3D12PipelineState_Release(rt->rc_gtao_pso);
    if (rt->vsm_fb_pso) ID3D12PipelineState_Release(rt->vsm_fb_pso);
    if (rt->hiz_pso) ID3D12PipelineState_Release(rt->hiz_pso);
    if (rt->xpbd_cloth_pso) ID3D12PipelineState_Release(rt->xpbd_cloth_pso);
    if (rt->restir_pso) ID3D12PipelineState_Release(rt->restir_pso);
    if (rt->mega_cull_pso) ID3D12PipelineState_Release(rt->mega_cull_pso);
    if (rt->depth_prepass_pso) ID3D12PipelineState_Release(rt->depth_prepass_pso);
    if (rt->vsm_pso) ID3D12PipelineState_Release(rt->vsm_pso);
    if (rt->mesh_esports_pso) ID3D12PipelineState_Release(rt->mesh_esports_pso);
    if (rt->sky_esports_pso) ID3D12PipelineState_Release(rt->sky_esports_pso);
    if (rt->mesh_pso) ID3D12PipelineState_Release(rt->mesh_pso);
    if (rt->sky_pso) ID3D12PipelineState_Release(rt->sky_pso);
    if (rt->cmd_sig_dispatch) ID3D12CommandSignature_Release(rt->cmd_sig_dispatch);
    if (rt->cmd_sig_draw) ID3D12CommandSignature_Release(rt->cmd_sig_draw);
    if (rt->cmd_sig) ID3D12CommandSignature_Release(rt->cmd_sig);
    if (rt->nanite_tsr_rs) ID3D12RootSignature_Release(rt->nanite_tsr_rs);
    if (rt->nanite_shade_rs) ID3D12RootSignature_Release(rt->nanite_shade_rs);
    if (rt->nanite_merge_rs) ID3D12RootSignature_Release(rt->nanite_merge_rs);
    if (rt->nanite_sw_rs) ID3D12RootSignature_Release(rt->nanite_sw_rs);
    if (rt->nanite_hw_rs) ID3D12RootSignature_Release(rt->nanite_hw_rs);
    if (rt->nanite_skin_rs) ID3D12RootSignature_Release(rt->nanite_skin_rs);
    if (rt->pcg_scatter_rs) ID3D12RootSignature_Release(rt->pcg_scatter_rs);
    if (rt->nanite_cull_rs) ID3D12RootSignature_Release(rt->nanite_cull_rs);
    if (rt->part_gfx_rs) ID3D12RootSignature_Release(rt->part_gfx_rs);
    if (rt->part_sim_rs) ID3D12RootSignature_Release(rt->part_sim_rs);
    if (rt->post_gfx_rs) ID3D12RootSignature_Release(rt->post_gfx_rs);
    if (rt->bloom_rs) ID3D12RootSignature_Release(rt->bloom_rs);
    if (rt->rt_hw_rs) ID3D12RootSignature_Release(rt->rt_hw_rs);
    if (rt->rt_rs) ID3D12RootSignature_Release(rt->rt_rs);
    if (rt->rc_rs) ID3D12RootSignature_Release(rt->rc_rs);
    if (rt->vsm_fb_rs) ID3D12RootSignature_Release(rt->vsm_fb_rs);
    if (rt->hiz_rs) ID3D12RootSignature_Release(rt->hiz_rs);
    if (rt->mega_rs) ID3D12RootSignature_Release(rt->mega_rs);
    if (rt->gfx_rs) ID3D12RootSignature_Release(rt->gfx_rs);
    if (rt->queue) ID3D12CommandQueue_Release(rt->queue);
    if (rt->dev5) ID3D12Device5_Release(rt->dev5);
    if (rt->dev) ID3D12Device_Release(rt->dev);
    if (rt->factory) IDXGIFactory6_Release(rt->factory);
    memset(rt, 0, sizeof(*rt));
}

static int dx12_runtime_init(PoraDx12Runtime *rt, const char *requested_shader_dir) {
    memset(rt, 0, sizeof(*rt));
    int rc = -1;
    pora_gpu_error_clear();
    char shader_dir[PORA_SHADER_PATH_CAP];
    if (!pora_resolve_shader_dir(requested_shader_dir, shader_dir, sizeof(shader_dir))) return -10;

    size_t l_svs = 0, l_sfs = 0, l_avs = 0, l_afs = 0, l_vsm = 0, l_vsm_fb = 0, l_hiz = 0;
    size_t l_mega = 0, l_restir = 0, l_cloth = 0, l_rc_gtao = 0, l_rc_merge = 0, l_rt_sdf = 0, l_rt_hw = 0;
    size_t l_psim = 0, l_pvs_pt = 0, l_pfs_pt = 0, l_ssr = 0;
    size_t l_bdown = 0, l_bup = 0, l_pvs = 0, l_pfs = 0;
    size_t l_ncull = 0, l_pcg = 0, l_nskin = 0, l_nhwvs = 0, l_nhwfs = 0, l_nswclr = 0;
    size_t l_nswdep = 0, l_nswvis = 0, l_nmrg = 0, l_nshd = 0, l_ntsr = 0;
    uint8_t *b_svs = NULL, *b_sfs = NULL, *b_avs = NULL, *b_afs = NULL, *b_vsm = NULL, *b_vsm_fb = NULL, *b_hiz = NULL;
    uint8_t *b_mega = NULL, *b_restir = NULL, *b_cloth = NULL, *b_rc_gtao = NULL, *b_rc_merge = NULL, *b_rt_sdf = NULL, *b_rt_hw = NULL;
    uint8_t *b_psim = NULL, *b_pvs_pt = NULL, *b_pfs_pt = NULL, *b_ssr = NULL;
    uint8_t *b_bdown = NULL, *b_bup = NULL, *b_pvs = NULL, *b_pfs = NULL;
    uint8_t *b_ncull = NULL, *b_pcg = NULL, *b_nskin = NULL, *b_nhwvs = NULL, *b_nhwfs = NULL, *b_nswclr = NULL;
    uint8_t *b_nswdep = NULL, *b_nswvis = NULL, *b_nmrg = NULL, *b_nshd = NULL, *b_ntsr = NULL;

    b_svs = dx12_load_dxil(shader_dir, "sky_vs.dxil", &l_svs);
    b_sfs = dx12_load_dxil(shader_dir, "sky_fs.dxil", &l_sfs);
    b_avs = dx12_load_dxil(shader_dir, "arena_vs.dxil", &l_avs);
    b_afs = dx12_load_dxil(shader_dir, "arena_fs.dxil", &l_afs);
    if (!b_svs || !b_sfs || !b_avs || !b_afs) { rc = -10; goto fail; }

    b_vsm      = dx12_load_dxil(shader_dir, "vsm_depth_vs.dxil", &l_vsm);
    b_vsm_fb   = dx12_load_dxil(shader_dir, "vsm_feedback_cs.dxil", &l_vsm_fb);
    b_hiz      = dx12_load_dxil(shader_dir, "hiz_downsample_cs.dxil", &l_hiz);
    b_mega     = dx12_load_dxil(shader_dir, "mega_cull_cs.dxil", &l_mega);
    b_restir   = dx12_load_dxil(shader_dir, "megalights_restir_cs.dxil", &l_restir);
    b_cloth    = dx12_load_dxil(shader_dir, "xpbd_cloth_cs.dxil", &l_cloth);
    b_rc_gtao  = dx12_load_dxil(shader_dir, "rc_gtao_cs.dxil", &l_rc_gtao);
    b_rc_merge = dx12_load_dxil(shader_dir, "rc_cascade_merge_cs.dxil", &l_rc_merge);
    b_rt_sdf   = dx12_load_dxil(shader_dir, "rt_sdf_trace_cs.dxil", &l_rt_sdf);
    b_psim     = dx12_load_dxil(shader_dir, "particle_sim_cs.dxil", &l_psim);
    b_pvs_pt   = dx12_load_dxil(shader_dir, "particle_vs.dxil", &l_pvs_pt);
    b_pfs_pt   = dx12_load_dxil(shader_dir, "particle_fs.dxil", &l_pfs_pt);
    b_ssr      = dx12_load_dxil(shader_dir, "ssr_trace_cs.dxil", &l_ssr);
    b_bdown    = dx12_load_dxil(shader_dir, "bloom_downsample_cs.dxil", &l_bdown);
    b_bup      = dx12_load_dxil(shader_dir, "bloom_upsample_cs.dxil", &l_bup);
    b_pvs      = dx12_load_dxil(shader_dir, "post_agx_vs.dxil", &l_pvs);
    b_pfs      = dx12_load_dxil(shader_dir, "post_agx_fs.dxil", &l_pfs);
    b_ncull    = dx12_load_dxil(shader_dir, "nanite_cull_cs.dxil", &l_ncull);
    b_pcg      = dx12_load_dxil(shader_dir, "pcg_scatter_cs.dxil", &l_pcg);
    b_nskin    = dx12_load_dxil(shader_dir, "nanite_skin_verts_cs.dxil", &l_nskin);
    b_nhwvs    = dx12_load_dxil(shader_dir, "nanite_hw_vis_vs.dxil", &l_nhwvs);
    b_nhwfs    = dx12_load_dxil(shader_dir, "nanite_hw_vis_fs.dxil", &l_nhwfs);
    b_nswclr   = dx12_load_dxil(shader_dir, "nanite_sw_clear_cs.dxil", &l_nswclr);
    b_nswdep   = dx12_load_dxil(shader_dir, "nanite_sw_depth_cs.dxil", &l_nswdep);
    b_nswvis   = dx12_load_dxil(shader_dir, "nanite_sw_vis_cs.dxil", &l_nswvis);
    b_nmrg     = dx12_load_dxil(shader_dir, "nanite_vis_merge_cs.dxil", &l_nmrg);
    b_nshd     = dx12_load_dxil(shader_dir, "nanite_material_shade_cs.dxil", &l_nshd);
    b_ntsr     = dx12_load_dxil(shader_dir, "nanite_tsr_resolve_cs.dxil", &l_ntsr);

    // Every DXIL blob is required; `pora_dx12_last_error` names the first one that is missing.
    if (!b_vsm || !b_vsm_fb || !b_hiz || !b_mega || !b_restir || !b_cloth || !b_rc_gtao || !b_rc_merge
        || !b_rt_sdf || !b_psim || !b_pvs_pt || !b_pfs_pt || !b_ssr || !b_bdown || !b_bup || !b_pvs || !b_pfs
        || !b_ncull || !b_pcg || !b_nskin || !b_nhwvs || !b_nhwfs || !b_nswclr || !b_nswdep || !b_nswvis
        || !b_nmrg || !b_nshd || !b_ntsr) {
        rc = -10;
        goto fail;
    }
    rt->full_wave4 = 1;
    rt->has_ssr = 1;
    rt->full_wave5 = 1;
    rt->full_wave6 = 1;
    rt->full_wave8 = 1;

    if (FAILED(CreateDXGIFactory1(&IID_IDXGIFactory6, (void **)&rt->factory)) || !rt->factory) { rc = -11; goto fail; }
    {
        BOOL tearing = FALSE;
        IDXGIFactory5 *f5 = NULL;
        if (SUCCEEDED(IDXGIFactory6_QueryInterface(rt->factory, &IID_IDXGIFactory5, (void **)&f5)) && f5) {
            if (SUCCEEDED(IDXGIFactory5_CheckFeatureSupport(f5, DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing, sizeof(tearing)))) {
                rt->allow_tearing = tearing ? 1 : 0;
            }
            IDXGIFactory5_Release(f5);
        }
    }
    IDXGIAdapter1 *adapter = NULL;
    if (SUCCEEDED(IDXGIFactory6_EnumAdapterByGpuPreference(rt->factory, 0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, &IID_IDXGIAdapter1, (void **)&adapter)) && adapter) {
        DXGI_ADAPTER_DESC1 ad;
        memset(&ad, 0, sizeof(ad));
        IDXGIAdapter1_GetDesc1(adapter, &ad);
        if ((ad.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0u) {
            if (SUCCEEDED(D3D12CreateDevice((IUnknown *)adapter, D3D_FEATURE_LEVEL_12_0, &IID_ID3D12Device, (void **)&rt->dev))) {
                rt->warp_fallback = 0;
            }
        }
        IDXGIAdapter1_Release(adapter);
    }
    if (!rt->dev) {
        if (SUCCEEDED(IDXGIFactory6_EnumWarpAdapter(rt->factory, &IID_IDXGIAdapter1, (void **)&adapter)) && adapter) {
            if (SUCCEEDED(D3D12CreateDevice((IUnknown *)adapter, D3D_FEATURE_LEVEL_12_0, &IID_ID3D12Device, (void **)&rt->dev))) {
                rt->warp_fallback = 1;
            }
            IDXGIAdapter1_Release(adapter);
        }
    }
    if (!rt->dev) { rc = -12; goto fail; }
    ID3D12Device *dev = rt->dev;

    // Probe DXR 1.1+ / 1.2 inline RayQuery capability ONLY on non-WARP hardware adapters!
    if (!rt->warp_fallback) {
        D3D12_FEATURE_DATA_D3D12_OPTIONS5 opt5;
        memset(&opt5, 0, sizeof(opt5));
        if (SUCCEEDED(ID3D12Device_CheckFeatureSupport(dev, D3D12_FEATURE_D3D12_OPTIONS5, &opt5, sizeof(opt5)))
         && opt5.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1) {
            if (SUCCEEDED(ID3D12Device_QueryInterface(dev, &IID_ID3D12Device5, (void **)&rt->dev5)) && rt->dev5) {
                b_rt_hw = dx12_load_dxil(shader_dir, "rt_hw_query_cs.dxil", &l_rt_hw);
                if (!b_rt_hw) { rc = -10; goto fail; }
                rt->has_dxr_inline = 1;
            }
        }
    }

    D3D12_COMMAND_QUEUE_DESC qd;
    memset(&qd, 0, sizeof(qd));
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    if (FAILED(ID3D12Device_CreateCommandQueue(dev, &qd, &IID_ID3D12CommandQueue, (void **)&rt->queue)) || !rt->queue) {
        rc = -13; goto fail;
    }

    {
        D3D12_QUERY_HEAP_DESC qhd;
        memset(&qhd, 0, sizeof(qhd));
        qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        qhd.Count = 24u;
        if (FAILED(ID3D12Device_CreateQueryHeap(dev, &qhd, &IID_ID3D12QueryHeap, (void **)&rt->ts_heap))) {
            rt->ts_heap = NULL;
        }
    }

    // 1. Primary Graphics Root Signature (`gfx_rs`)
    {
        D3D12_DESCRIPTOR_RANGE r_inst = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 1, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        D3D12_DESCRIPTOR_RANGE ps_ranges[2] = {
            { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 2, 0, 0 },
            { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 6, 5, 0, 2 },
        };
        D3D12_DESCRIPTOR_RANGE r_skin = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 11, 0, 0 };
        D3D12_ROOT_PARAMETER rparams[4];
        memset(rparams, 0, sizeof(rparams));
        rparams[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        rparams[0].Descriptor.ShaderRegister = 0;
        rparams[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        rparams[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        rparams[1].DescriptorTable.NumDescriptorRanges = 1;
        rparams[1].DescriptorTable.pDescriptorRanges = &r_inst;
        rparams[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
        rparams[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        rparams[2].DescriptorTable.NumDescriptorRanges = 2;
        rparams[2].DescriptorTable.pDescriptorRanges = ps_ranges;
        rparams[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        rparams[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        rparams[3].DescriptorTable.NumDescriptorRanges = 1;
        rparams[3].DescriptorTable.pDescriptorRanges = &r_skin;
        rparams[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;

        D3D12_STATIC_SAMPLER_DESC s4 = dx12_linear_clamp_sampler(4, D3D12_SHADER_VISIBILITY_PIXEL);
        D3D12_ROOT_SIGNATURE_DESC rsd;
        memset(&rsd, 0, sizeof(rsd));
        rsd.NumParameters = 4; rsd.pParameters = rparams;
        rsd.NumStaticSamplers = 1; rsd.pStaticSamplers = &s4;
        rsd.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
        if (dx12_create_rootsig(dev, &rsd, &rt->gfx_rs) != 0) { rc = -14; goto fail; }
    }

    if (rt->full_wave4) {
        D3D12_DESCRIPTOR_RANGE m_ranges[4] = {
            { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 2, 0, 0 },
            { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 6, 0, 2 },
            { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, 4, 0, 4 },
            { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, 8, 0, 6 },
        };
        D3D12_ROOT_PARAMETER mp[3];
        memset(mp, 0, sizeof(mp));
        mp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; mp[0].Descriptor.ShaderRegister = 0; mp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        mp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; mp[1].Descriptor.ShaderRegister = 1; mp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        mp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; mp[2].DescriptorTable.NumDescriptorRanges = 4; mp[2].DescriptorTable.pDescriptorRanges = m_ranges; mp[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC mrsd = { 3, mp, 0, NULL, D3D12_ROOT_SIGNATURE_FLAG_NONE };
        if (dx12_create_rootsig(dev, &mrsd, &rt->mega_rs) != 0) { rc = -15; goto fail; }

        D3D12_DESCRIPTOR_RANGE h_ranges[2] = {
            { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 1, 0, 0 },
            { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, 2, 0, 1 },
        };
        D3D12_ROOT_PARAMETER hp[2];
        memset(hp, 0, sizeof(hp));
        hp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; hp[0].Descriptor.ShaderRegister = 0; hp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        hp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; hp[1].DescriptorTable.NumDescriptorRanges = 2; hp[1].DescriptorTable.pDescriptorRanges = h_ranges; hp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC hrsd = { 2, hp, 0, NULL, D3D12_ROOT_SIGNATURE_FLAG_NONE };
        if (dx12_create_rootsig(dev, &hrsd, &rt->hiz_rs) != 0) { rc = -15; goto fail; }

        D3D12_DESCRIPTOR_RANGE vf_ranges[2] = {
            { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 3, 0, 0 },
            { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 4, 0, 1 },
        };
        D3D12_ROOT_PARAMETER vfp[2];
        memset(vfp, 0, sizeof(vfp));
        vfp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; vfp[0].Descriptor.ShaderRegister = 0; vfp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        vfp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; vfp[1].DescriptorTable.NumDescriptorRanges = 2; vfp[1].DescriptorTable.pDescriptorRanges = vf_ranges; vfp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC vfrsd = { 2, vfp, 0, NULL, D3D12_ROOT_SIGNATURE_FLAG_NONE };
        if (dx12_create_rootsig(dev, &vfrsd, &rt->vsm_fb_rs) != 0) { rc = -15; goto fail; }

        D3D12_DESCRIPTOR_RANGE rc_ranges[2] = {
            { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 1, 0, 0 },
            { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 4, 0, 3 },
        };
        D3D12_ROOT_PARAMETER rcp[2];
        memset(rcp, 0, sizeof(rcp));
        rcp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; rcp[0].Descriptor.ShaderRegister = 0; rcp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        rcp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rcp[1].DescriptorTable.NumDescriptorRanges = 2; rcp[1].DescriptorTable.pDescriptorRanges = rc_ranges; rcp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC rcrsd = { 2, rcp, 0, NULL, D3D12_ROOT_SIGNATURE_FLAG_NONE };
        if (dx12_create_rootsig(dev, &rcrsd, &rt->rc_rs) != 0) { rc = -15; goto fail; }

        if (rt->full_wave6) {
            D3D12_DESCRIPTOR_RANGE rt_ranges[2] = {
                { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4, 1, 0, 0 },
                { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 5, 0, 4 },
            };
            D3D12_ROOT_PARAMETER rtp[2];
            memset(rtp, 0, sizeof(rtp));
            rtp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; rtp[0].Descriptor.ShaderRegister = 0; rtp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            rtp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rtp[1].DescriptorTable.NumDescriptorRanges = 2; rtp[1].DescriptorTable.pDescriptorRanges = rt_ranges; rtp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            D3D12_ROOT_SIGNATURE_DESC rtrsd = { 2, rtp, 0, NULL, D3D12_ROOT_SIGNATURE_FLAG_NONE };
            if (dx12_create_rootsig(dev, &rtrsd, &rt->rt_rs) != 0) { rc = -15; goto fail; }

            if (rt->has_dxr_inline) {
                // Isolated DXR 1.2 Inline RayQuery RS (`rt_hw_query_cs.dxil`): b0, table(t1..t4, t6..t10, u5)
                D3D12_DESCRIPTOR_RANGE rth_ranges[3] = {
                    { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4, 1, 0, 0 }, // t1 scene_depth, t2 prev_hdr, t3 tlas, t4 lights
                    { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 5, 6, 0, 4 }, // t6 instances, t7 vertices, t8 indices, t9 meshes, t10 tlas_inst_map
                    { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 5, 0, 9 }, // u5 rt_out
                };
                D3D12_ROOT_PARAMETER rthp[2];
                memset(rthp, 0, sizeof(rthp));
                rthp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; rthp[0].Descriptor.ShaderRegister = 0; rthp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
                rthp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rthp[1].DescriptorTable.NumDescriptorRanges = 3; rthp[1].DescriptorTable.pDescriptorRanges = rth_ranges; rthp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
                D3D12_ROOT_SIGNATURE_DESC rthrsd = { 2, rthp, 0, NULL, D3D12_ROOT_SIGNATURE_FLAG_NONE };
                if (dx12_create_rootsig(dev, &rthrsd, &rt->rt_hw_rs) != 0) {
                    rt->has_dxr_inline = 0;
                }
            }
        }

        D3D12_DESCRIPTOR_RANGE bl_ranges[2] = {
            { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 1, 0, 0 },
            { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 6, 0, 3 },
        };
        D3D12_ROOT_PARAMETER blp[2];
        memset(blp, 0, sizeof(blp));
        blp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; blp[0].Descriptor.ShaderRegister = 0; blp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        blp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; blp[1].DescriptorTable.NumDescriptorRanges = 2; blp[1].DescriptorTable.pDescriptorRanges = bl_ranges; blp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_STATIC_SAMPLER_DESC s4_all = dx12_linear_clamp_sampler(4, D3D12_SHADER_VISIBILITY_ALL);
        D3D12_ROOT_SIGNATURE_DESC blrsd = { 2, blp, 1, &s4_all, D3D12_ROOT_SIGNATURE_FLAG_NONE };
        if (dx12_create_rootsig(dev, &blrsd, &rt->bloom_rs) != 0) { rc = -15; goto fail; }

        D3D12_DESCRIPTOR_RANGE pg_ranges[3] = {
            { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 1, 0, 0 },
            { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 5, 0, 3 },
            { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 7, 0, 4 },
        };
        D3D12_ROOT_PARAMETER pgp[2];
        memset(pgp, 0, sizeof(pgp));
        pgp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pgp[0].Descriptor.ShaderRegister = 0; pgp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        pgp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; pgp[1].DescriptorTable.NumDescriptorRanges = 3; pgp[1].DescriptorTable.pDescriptorRanges = pg_ranges; pgp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        D3D12_STATIC_SAMPLER_DESC s4_ps = dx12_linear_clamp_sampler(4, D3D12_SHADER_VISIBILITY_PIXEL);
        D3D12_ROOT_SIGNATURE_DESC pgrsd = { 2, pgp, 1, &s4_ps, D3D12_ROOT_SIGNATURE_FLAG_NONE };
        if (dx12_create_rootsig(dev, &pgrsd, &rt->post_gfx_rs) != 0) { rc = -15; goto fail; }

        if (rt->full_wave5) {
            D3D12_DESCRIPTOR_RANGE ps_r[2] = {
                { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 2, 0, 0 },
                { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, 4, 0, 1 },
            };
            D3D12_ROOT_PARAMETER psp[3];
            memset(psp, 0, sizeof(psp));
            psp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; psp[0].Descriptor.ShaderRegister = 0; psp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            psp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; psp[1].Descriptor.ShaderRegister = 1; psp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            psp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; psp[2].DescriptorTable.NumDescriptorRanges = 2; psp[2].DescriptorTable.pDescriptorRanges = ps_r; psp[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            D3D12_ROOT_SIGNATURE_DESC psrsd = { 3, psp, 0, NULL, D3D12_ROOT_SIGNATURE_FLAG_NONE };
            if (dx12_create_rootsig(dev, &psrsd, &rt->part_sim_rs) != 0) { rc = -15; goto fail; }

            D3D12_DESCRIPTOR_RANGE pv_r = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 6, 0, 0 };
            D3D12_DESCRIPTOR_RANGE pf_r = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 3, 0, 0 };
            D3D12_ROOT_PARAMETER pgxp[3];
            memset(pgxp, 0, sizeof(pgxp));
            pgxp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pgxp[0].Descriptor.ShaderRegister = 0; pgxp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            pgxp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; pgxp[1].DescriptorTable.NumDescriptorRanges = 1; pgxp[1].DescriptorTable.pDescriptorRanges = &pv_r; pgxp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
            pgxp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; pgxp[2].DescriptorTable.NumDescriptorRanges = 1; pgxp[2].DescriptorTable.pDescriptorRanges = &pf_r; pgxp[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            D3D12_ROOT_SIGNATURE_DESC pgxrsd = { 3, pgxp, 0, NULL, D3D12_ROOT_SIGNATURE_FLAG_NONE };
            if (dx12_create_rootsig(dev, &pgxrsd, &rt->part_gfx_rs) != 0) { rc = -15; goto fail; }
        }

        if (rt->full_wave8) {
            // Pass N0a (`nanite_cull_cs`): b0, b1, table(t2..t5, u6..u8)
            D3D12_DESCRIPTOR_RANGE nc_r[2] = {
                { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4, 2, 0, 0 },
                { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 3, 6, 0, 4 },
            };
            D3D12_ROOT_PARAMETER ncp[3];
            memset(ncp, 0, sizeof(ncp));
            ncp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; ncp[0].Descriptor.ShaderRegister = 0; ncp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            ncp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; ncp[1].Descriptor.ShaderRegister = 1; ncp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            ncp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; ncp[2].DescriptorTable.NumDescriptorRanges = 2; ncp[2].DescriptorTable.pDescriptorRanges = nc_r; ncp[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            D3D12_ROOT_SIGNATURE_DESC ncrsd = { 3, ncp, 0, NULL, D3D12_ROOT_SIGNATURE_FLAG_NONE };
            if (dx12_create_rootsig(dev, &ncrsd, &rt->nanite_cull_rs) != 0) { rc = -15; goto fail; }

            // Pass N-1 (`pcg_scatter_cs`): b0 (`PcgScatterParams`), table(u1 instances, u2 prev_instances, u3 counters)
            D3D12_DESCRIPTOR_RANGE pcg_r = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 3, 1, 0, 0 };
            D3D12_ROOT_PARAMETER pcgp[2];
            memset(pcgp, 0, sizeof(pcgp));
            pcgp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; pcgp[0].Descriptor.ShaderRegister = 0; pcgp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            pcgp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; pcgp[1].DescriptorTable.NumDescriptorRanges = 1; pcgp[1].DescriptorTable.pDescriptorRanges = &pcg_r; pcgp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            D3D12_ROOT_SIGNATURE_DESC pcgrsd = { 2, pcgp, 0, NULL, D3D12_ROOT_SIGNATURE_FLAG_NONE };
            if (dx12_create_rootsig(dev, &pcgrsd, &rt->pcg_scatter_rs) != 0) { rc = -15; goto fail; }

            // Pass N0b (`nanite_skin_verts_cs`): b0, b1, table(t3, t5, t9..t10, u6, u8, u11)
            D3D12_DESCRIPTOR_RANGE ns_r[6] = {
                { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 3,  0, 0 },
                { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 5,  0, 1 },
                { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 9,  0, 2 },
                { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 6,  0, 4 },
                { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 8,  0, 5 },
                { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 11, 0, 6 },
            };
            D3D12_ROOT_PARAMETER nsp[3];
            memset(nsp, 0, sizeof(nsp));
            nsp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; nsp[0].Descriptor.ShaderRegister = 0; nsp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            nsp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; nsp[1].Descriptor.ShaderRegister = 1; nsp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            nsp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; nsp[2].DescriptorTable.NumDescriptorRanges = 6; nsp[2].DescriptorTable.pDescriptorRanges = ns_r; nsp[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            D3D12_ROOT_SIGNATURE_DESC nsrsd = { 3, nsp, 0, NULL, D3D12_ROOT_SIGNATURE_FLAG_NONE };
            if (dx12_create_rootsig(dev, &nsrsd, &rt->nanite_skin_rs) != 0) { rc = -15; goto fail; }

            // Pass N1a (`nanite_hw_vis_vs/fs`): b0, table(t1..t6)
            D3D12_DESCRIPTOR_RANGE nhw_r = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 6, 1, 0, 0 };
            D3D12_ROOT_PARAMETER nhwp[2];
            memset(nhwp, 0, sizeof(nhwp));
            nhwp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; nhwp[0].Descriptor.ShaderRegister = 0; nhwp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            nhwp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; nhwp[1].DescriptorTable.NumDescriptorRanges = 1; nhwp[1].DescriptorTable.pDescriptorRanges = &nhw_r; nhwp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
            D3D12_ROOT_SIGNATURE_DESC nhwrsd = { 2, nhwp, 0, NULL, D3D12_ROOT_SIGNATURE_FLAG_NONE };
            if (dx12_create_rootsig(dev, &nhwrsd, &rt->nanite_hw_rs) != 0) { rc = -15; goto fail; }

            // Pass N1b (`nanite_sw_clear/depth/vis_cs`): b0, table(t1..t6, u7..u8)
            D3D12_DESCRIPTOR_RANGE nsw_r[2] = {
                { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 6, 1, 0, 0 },
                { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, 7, 0, 6 },
            };
            D3D12_ROOT_PARAMETER nswp[2];
            memset(nswp, 0, sizeof(nswp));
            nswp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; nswp[0].Descriptor.ShaderRegister = 0; nswp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            nswp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; nswp[1].DescriptorTable.NumDescriptorRanges = 2; nswp[1].DescriptorTable.pDescriptorRanges = nsw_r; nswp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            D3D12_ROOT_SIGNATURE_DESC nswrsd = { 2, nswp, 0, NULL, D3D12_ROOT_SIGNATURE_FLAG_NONE };
            if (dx12_create_rootsig(dev, &nswrsd, &rt->nanite_sw_rs) != 0) { rc = -15; goto fail; }

            // Pass N1c (`nanite_vis_merge_cs`): b0, table(t9..t10, u7..u8, u11..u12)
            D3D12_DESCRIPTOR_RANGE nmrg_r[3] = {
                { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 9,  0, 0 },
                { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, 7,  0, 2 },
                { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, 11, 0, 4 },
            };
            D3D12_ROOT_PARAMETER nmrgp[2];
            memset(nmrgp, 0, sizeof(nmrgp));
            nmrgp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; nmrgp[0].Descriptor.ShaderRegister = 0; nmrgp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            nmrgp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; nmrgp[1].DescriptorTable.NumDescriptorRanges = 3; nmrgp[1].DescriptorTable.pDescriptorRanges = nmrg_r; nmrgp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            D3D12_ROOT_SIGNATURE_DESC nmrgrsd = { 2, nmrgp, 0, NULL, D3D12_ROOT_SIGNATURE_FLAG_NONE };
            if (dx12_create_rootsig(dev, &nmrgrsd, &rt->nanite_merge_rs) != 0) { rc = -15; goto fail; }

            // Pass N2 (`nanite_material_shade_cs`): b0, b1, table(t2..t13, u14..u15)
            D3D12_DESCRIPTOR_RANGE nshd_r[2] = {
                { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 12, 2,  0, 0 },
                { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2,  14, 0, 12 },
            };
            D3D12_ROOT_PARAMETER nshdp[3];
            memset(nshdp, 0, sizeof(nshdp));
            nshdp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; nshdp[0].Descriptor.ShaderRegister = 0; nshdp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            nshdp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; nshdp[1].Descriptor.ShaderRegister = 1; nshdp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            nshdp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; nshdp[2].DescriptorTable.NumDescriptorRanges = 2; nshdp[2].DescriptorTable.pDescriptorRanges = nshd_r; nshdp[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            D3D12_ROOT_SIGNATURE_DESC nshdrsd = { 3, nshdp, 0, NULL, D3D12_ROOT_SIGNATURE_FLAG_NONE };
            if (dx12_create_rootsig(dev, &nshdrsd, &rt->nanite_shade_rs) != 0) { rc = -15; goto fail; }

            // Pass N3 (`nanite_tsr_resolve_cs`): b0, table(t1..t4, u6), static sampler s5
            D3D12_DESCRIPTOR_RANGE ntsr_r[2] = {
                { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4, 1, 0, 0 },
                { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 6, 0, 4 },
            };
            D3D12_ROOT_PARAMETER ntsrp[2];
            memset(ntsrp, 0, sizeof(ntsrp));
            ntsrp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV; ntsrp[0].Descriptor.ShaderRegister = 0; ntsrp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            ntsrp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; ntsrp[1].DescriptorTable.NumDescriptorRanges = 2; ntsrp[1].DescriptorTable.pDescriptorRanges = ntsr_r; ntsrp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            D3D12_STATIC_SAMPLER_DESC s5_all = dx12_linear_clamp_sampler(5, D3D12_SHADER_VISIBILITY_ALL);
            D3D12_ROOT_SIGNATURE_DESC ntsrrsd = { 2, ntsrp, 1, &s5_all, D3D12_ROOT_SIGNATURE_FLAG_NONE };
            if (dx12_create_rootsig(dev, &ntsrrsd, &rt->nanite_tsr_rs) != 0) { rc = -15; goto fail; }
        }
    }

    // ExecuteIndirect command signatures: DrawIndexed (20B), Draw (16B, Nanite HW), Dispatch (12B, Nanite Skin/SW)
    {
        D3D12_INDIRECT_ARGUMENT_DESC ind_arg;
        memset(&ind_arg, 0, sizeof(ind_arg));
        ind_arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED;
        D3D12_COMMAND_SIGNATURE_DESC cs_desc;
        memset(&cs_desc, 0, sizeof(cs_desc));
        cs_desc.ByteStride = sizeof(D3D12_DRAW_INDEXED_ARGUMENTS);
        cs_desc.NumArgumentDescs = 1;
        cs_desc.pArgumentDescs = &ind_arg;
        if (FAILED(ID3D12Device_CreateCommandSignature(dev, &cs_desc, NULL, &IID_ID3D12CommandSignature, (void **)&rt->cmd_sig)) || !rt->cmd_sig) {
            rc = -16; goto fail;
        }
        if (rt->full_wave8) {
            ind_arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW;
            cs_desc.ByteStride = sizeof(D3D12_DRAW_ARGUMENTS);
            if (FAILED(ID3D12Device_CreateCommandSignature(dev, &cs_desc, NULL, &IID_ID3D12CommandSignature, (void **)&rt->cmd_sig_draw)) || !rt->cmd_sig_draw) {
                rc = -16; goto fail;
            }
            ind_arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
            cs_desc.ByteStride = sizeof(D3D12_DISPATCH_ARGUMENTS);
            if (FAILED(ID3D12Device_CreateCommandSignature(dev, &cs_desc, NULL, &IID_ID3D12CommandSignature, (void **)&rt->cmd_sig_dispatch)) || !rt->cmd_sig_dispatch) {
                rc = -16; goto fail;
            }
        }
    }

    // Pre-compile ALL Graphics & Compute PSOs at init (UltraAAA + CompetitiveEsports -> 0 runtime PSO compiles!)
    {
        D3D12_INPUT_ELEMENT_DESC ied[2] = {
            { "POSITION", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 0,  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "NORMAL",   0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        };
        DXGI_FORMAT primary_fmt = rt->full_wave4 ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM;

        D3D12_GRAPHICS_PIPELINE_STATE_DESC pso_d;
        memset(&pso_d, 0, sizeof(pso_d));
        pso_d.pRootSignature = rt->gfx_rs;
        pso_d.VS.pShaderBytecode = b_svs; pso_d.VS.BytecodeLength = l_svs;
        pso_d.PS.pShaderBytecode = b_sfs; pso_d.PS.BytecodeLength = l_sfs;
        pso_d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        pso_d.SampleMask = UINT_MAX;
        pso_d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        pso_d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        pso_d.RasterizerState.FrontCounterClockwise = TRUE;
        pso_d.RasterizerState.DepthClipEnable = TRUE;
        pso_d.DepthStencilState.DepthEnable = FALSE;
        pso_d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        pso_d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
        pso_d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        pso_d.NumRenderTargets = 1;
        pso_d.RTVFormats[0] = primary_fmt;
        pso_d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
        pso_d.SampleDesc.Count = 4;
        if (FAILED(ID3D12Device_CreateGraphicsPipelineState(dev, &pso_d, &IID_ID3D12PipelineState, (void **)&rt->sky_pso)) || !rt->sky_pso) {
            rc = -17; goto fail;
        }

        // Pre-compiled CompetitiveEsports 1x RGBA8 direct-to-LDR sky PSO
        D3D12_GRAPHICS_PIPELINE_STATE_DESC esp_sky = pso_d;
        esp_sky.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        esp_sky.SampleDesc.Count = 1;
        if (FAILED(ID3D12Device_CreateGraphicsPipelineState(dev, &esp_sky, &IID_ID3D12PipelineState, (void **)&rt->sky_esports_pso)) || !rt->sky_esports_pso) {
            rc = -17; goto fail;
        }

        pso_d.InputLayout.pInputElementDescs = ied;
        pso_d.InputLayout.NumElements = 2;
        pso_d.VS.pShaderBytecode = b_avs; pso_d.VS.BytecodeLength = l_avs;
        pso_d.PS.pShaderBytecode = b_afs; pso_d.PS.BytecodeLength = l_afs;
        pso_d.RasterizerState.CullMode = D3D12_CULL_MODE_BACK;
        pso_d.DepthStencilState.DepthEnable = TRUE;
        pso_d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        pso_d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
        if (FAILED(ID3D12Device_CreateGraphicsPipelineState(dev, &pso_d, &IID_ID3D12PipelineState, (void **)&rt->mesh_pso)) || !rt->mesh_pso) {
            rc = -17; goto fail;
        }

        // Pre-compiled CompetitiveEsports 1x RGBA8 direct-to-LDR mesh PSO
        D3D12_GRAPHICS_PIPELINE_STATE_DESC esp_mesh = pso_d;
        esp_mesh.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        esp_mesh.SampleDesc.Count = 1;
        if (FAILED(ID3D12Device_CreateGraphicsPipelineState(dev, &esp_mesh, &IID_ID3D12PipelineState, (void **)&rt->mesh_esports_pso)) || !rt->mesh_esports_pso) {
            rc = -17; goto fail;
        }

        if (b_vsm) {
            D3D12_GRAPHICS_PIPELINE_STATE_DESC vpd = pso_d;
            vpd.VS.pShaderBytecode = b_vsm; vpd.VS.BytecodeLength = l_vsm;
            vpd.PS.pShaderBytecode = NULL; vpd.PS.BytecodeLength = 0;
            vpd.NumRenderTargets = 0;
            vpd.RTVFormats[0] = DXGI_FORMAT_UNKNOWN;
            vpd.DSVFormat = DXGI_FORMAT_D32_FLOAT;
            vpd.SampleDesc.Count = 1;
            vpd.RasterizerState.DepthBias = 2;
            vpd.RasterizerState.DepthBiasClamp = 0.01f;
            vpd.RasterizerState.SlopeScaledDepthBias = 1.75f;
            if (FAILED(ID3D12Device_CreateGraphicsPipelineState(dev, &vpd, &IID_ID3D12PipelineState, (void **)&rt->vsm_pso)) || !rt->vsm_pso) {
                rc = -18; goto fail;
            }
        }

        if (rt->full_wave4) {
            D3D12_GRAPHICS_PIPELINE_STATE_DESC dpd = pso_d;
            dpd.VS.pShaderBytecode = b_avs; dpd.VS.BytecodeLength = l_avs;
            dpd.PS.pShaderBytecode = NULL; dpd.PS.BytecodeLength = 0;
            dpd.NumRenderTargets = 0;
            dpd.RTVFormats[0] = DXGI_FORMAT_UNKNOWN;
            dpd.DSVFormat = DXGI_FORMAT_D32_FLOAT;
            dpd.SampleDesc.Count = 1;
            if (FAILED(ID3D12Device_CreateGraphicsPipelineState(dev, &dpd, &IID_ID3D12PipelineState, (void **)&rt->depth_prepass_pso)) || !rt->depth_prepass_pso) {
                rc = -18; goto fail;
            }

            D3D12_GRAPHICS_PIPELINE_STATE_DESC pgd;
            memset(&pgd, 0, sizeof(pgd));
            pgd.pRootSignature = rt->post_gfx_rs;
            pgd.VS.pShaderBytecode = b_pvs; pgd.VS.BytecodeLength = l_pvs;
            pgd.PS.pShaderBytecode = b_pfs; pgd.PS.BytecodeLength = l_pfs;
            pgd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
            pgd.SampleMask = UINT_MAX;
            pgd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
            pgd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
            pgd.RasterizerState.FrontCounterClockwise = TRUE;
            pgd.RasterizerState.DepthClipEnable = TRUE;
            pgd.DepthStencilState.DepthEnable = FALSE;
            pgd.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
            pgd.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
            pgd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
            pgd.NumRenderTargets = 1;
            pgd.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            pgd.SampleDesc.Count = 1;
            if (FAILED(ID3D12Device_CreateGraphicsPipelineState(dev, &pgd, &IID_ID3D12PipelineState, (void **)&rt->post_agx_pso)) || !rt->post_agx_pso) {
                rc = -18; goto fail;
            }

            if (dx12_create_compute_pso(dev, rt->mega_rs, b_mega, l_mega, &rt->mega_cull_pso) != 0
             || dx12_create_compute_pso(dev, rt->mega_rs, b_restir, l_restir, &rt->restir_pso) != 0
             || dx12_create_compute_pso(dev, rt->hiz_rs, b_hiz, l_hiz, &rt->hiz_pso) != 0
             || dx12_create_compute_pso(dev, rt->vsm_fb_rs, b_vsm_fb, l_vsm_fb, &rt->vsm_fb_pso) != 0
             || dx12_create_compute_pso(dev, rt->rc_rs, b_rc_gtao, l_rc_gtao, &rt->rc_gtao_pso) != 0
             || dx12_create_compute_pso(dev, rt->rc_rs, b_rc_merge, l_rc_merge, &rt->rc_merge_pso) != 0
             || dx12_create_compute_pso(dev, rt->bloom_rs, b_bdown, l_bdown, &rt->bloom_down_pso) != 0
             || dx12_create_compute_pso(dev, rt->bloom_rs, b_bup, l_bup, &rt->bloom_up_pso) != 0) {
                rc = -19; goto fail;
            }
            if (b_cloth && dx12_create_compute_pso(dev, rt->mega_rs, b_cloth, l_cloth, &rt->xpbd_cloth_pso) != 0) {
                rc = -19; goto fail;
            }
            if (rt->full_wave6 && dx12_create_compute_pso(dev, rt->rt_rs, b_rt_sdf, l_rt_sdf, &rt->rt_sdf_pso) != 0) {
                rc = -19; goto fail;
            }
            if (rt->full_wave6 && rt->has_dxr_inline && rt->rt_hw_rs && b_rt_hw) {
                if (dx12_create_compute_pso(dev, rt->rt_hw_rs, b_rt_hw, l_rt_hw, &rt->rt_hw_pso) != 0) {
                    rt->has_dxr_inline = 0;
                    rt->rt_hw_pso = NULL;
                }
            }
            if (rt->has_ssr && dx12_create_compute_pso(dev, rt->bloom_rs, b_ssr, l_ssr, &rt->ssr_trace_pso) != 0) {
                rc = -19; goto fail;
            }
            if (rt->full_wave5) {
                if (dx12_create_compute_pso(dev, rt->part_sim_rs, b_psim, l_psim, &rt->particle_sim_pso) != 0) {
                    rc = -19; goto fail;
                }
                D3D12_GRAPHICS_PIPELINE_STATE_DESC ptd;
                memset(&ptd, 0, sizeof(ptd));
                ptd.pRootSignature = rt->part_gfx_rs;
                ptd.VS.pShaderBytecode = b_pvs_pt; ptd.VS.BytecodeLength = l_pvs_pt;
                ptd.PS.pShaderBytecode = b_pfs_pt; ptd.PS.BytecodeLength = l_pfs_pt;
                ptd.BlendState.RenderTarget[0].BlendEnable = TRUE;
                ptd.BlendState.RenderTarget[0].SrcBlend = D3D12_BLEND_ONE;
                ptd.BlendState.RenderTarget[0].DestBlend = D3D12_BLEND_ONE;
                ptd.BlendState.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
                ptd.BlendState.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ZERO;
                ptd.BlendState.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ONE;
                ptd.BlendState.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
                ptd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
                ptd.SampleMask = UINT_MAX;
                ptd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
                ptd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
                ptd.RasterizerState.FrontCounterClockwise = TRUE;
                ptd.RasterizerState.DepthClipEnable = TRUE;
                ptd.DepthStencilState.DepthEnable = FALSE;
                ptd.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
                ptd.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
                ptd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
                ptd.NumRenderTargets = 1;
                ptd.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
                ptd.SampleDesc.Count = 1;
                if (FAILED(ID3D12Device_CreateGraphicsPipelineState(dev, &ptd, &IID_ID3D12PipelineState, (void **)&rt->particle_hdr_pso)) || !rt->particle_hdr_pso) {
                    rc = -19; goto fail;
                }
            }
            if (rt->full_wave8) {
                if (dx12_create_compute_pso(dev, rt->nanite_cull_rs, b_ncull, l_ncull, &rt->nanite_cull_pso) != 0
                 || dx12_create_compute_pso(dev, rt->pcg_scatter_rs, b_pcg, l_pcg, &rt->pcg_scatter_pso) != 0
                 || dx12_create_compute_pso(dev, rt->nanite_skin_rs, b_nskin, l_nskin, &rt->nanite_skin_pso) != 0
                 || dx12_create_compute_pso(dev, rt->nanite_sw_rs, b_nswclr, l_nswclr, &rt->nanite_sw_clear_pso) != 0
                 || dx12_create_compute_pso(dev, rt->nanite_sw_rs, b_nswdep, l_nswdep, &rt->nanite_sw_depth_pso) != 0
                 || dx12_create_compute_pso(dev, rt->nanite_sw_rs, b_nswvis, l_nswvis, &rt->nanite_sw_vis_pso) != 0
                 || dx12_create_compute_pso(dev, rt->nanite_merge_rs, b_nmrg, l_nmrg, &rt->nanite_vis_merge_pso) != 0
                 || dx12_create_compute_pso(dev, rt->nanite_shade_rs, b_nshd, l_nshd, &rt->nanite_shade_pso) != 0
                 || dx12_create_compute_pso(dev, rt->nanite_tsr_rs, b_ntsr, l_ntsr, &rt->nanite_tsr_pso) != 0) {
                    rc = -19; goto fail;
                }
                D3D12_GRAPHICS_PIPELINE_STATE_DESC hwvd;
                memset(&hwvd, 0, sizeof(hwvd));
                hwvd.pRootSignature = rt->nanite_hw_rs;
                hwvd.VS.pShaderBytecode = b_nhwvs; hwvd.VS.BytecodeLength = l_nhwvs;
                hwvd.PS.pShaderBytecode = b_nhwfs; hwvd.PS.BytecodeLength = l_nhwfs;
                hwvd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
                hwvd.SampleMask = UINT_MAX;
                hwvd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
                hwvd.RasterizerState.CullMode = D3D12_CULL_MODE_BACK;
                hwvd.RasterizerState.FrontCounterClockwise = TRUE;
                hwvd.RasterizerState.DepthClipEnable = TRUE;
                hwvd.DepthStencilState.DepthEnable = TRUE;
                hwvd.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
                hwvd.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
                hwvd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
                hwvd.NumRenderTargets = 1;
                hwvd.RTVFormats[0] = DXGI_FORMAT_R32_UINT;
                hwvd.DSVFormat = DXGI_FORMAT_D32_FLOAT;
                hwvd.SampleDesc.Count = 1;
                if (FAILED(ID3D12Device_CreateGraphicsPipelineState(dev, &hwvd, &IID_ID3D12PipelineState, (void **)&rt->nanite_hw_vis_pso)) || !rt->nanite_hw_vis_pso) {
                    rc = -19; goto fail;
                }
            }
        }
    }
    rc = 0;

fail:
    free(b_svs); free(b_sfs); free(b_avs); free(b_afs); free(b_vsm); free(b_vsm_fb); free(b_hiz);
    free(b_mega); free(b_restir); free(b_cloth); free(b_rc_gtao); free(b_rc_merge); free(b_rt_sdf); free(b_rt_hw);
    free(b_psim); free(b_pvs_pt); free(b_pfs_pt); free(b_ssr);
    free(b_bdown); free(b_bup); free(b_pvs); free(b_pfs);
    free(b_ncull); free(b_pcg); free(b_nskin); free(b_nhwvs); free(b_nhwfs); free(b_nswclr);
    free(b_nswdep); free(b_nswvis); free(b_nmrg); free(b_nshd); free(b_ntsr);
    if (rc != 0) dx12_runtime_destroy(rt);
    return rc;
}

static int32_t dx12_render_frame_core(
    PoraDx12Runtime *rt,
    const FrameUniforms *uniforms,
    const DrawInstance *instances,
    size_t instance_count,
    const PointLightGpu *lights,
    size_t light_count,
    uint32_t width,
    uint32_t height,
    const char *out_path,
    ID3D12Resource *swapchain_bb,
    PoraDx12RenderStats *out_stats
) {
    uint64_t t_cpu_start = dx12_now_us();
    int32_t rc = -1;
    uint64_t gpu_us = 0;
    uint32_t cl_drawn = 0u, cl_culled = 0u;
    uint32_t nanite_sw_clusters = 0u, nanite_hw_clusters = 0u, nanite_tris_drawn = 0u;
    uint32_t pcg_instances_emitted = 0u;
    uint32_t render_flags = 0u;
    uint32_t pass_us[12] = {0};
    uint32_t rt_mode = PORA_DX_RT_MODE_OFF;
    uint32_t rt_blas_count = 0u;
    uint32_t rt_tlas_instances = 0u;
    uint32_t hw = (width + 1u) / 2u; if (hw < 1u) hw = 1u;
    uint32_t hh = (height + 1u) / 2u; if (hh < 1u) hh = 1u;
    uint32_t bloom_w[PORA_DX_BLOOM_MIPS] = {0}, bloom_h[PORA_DX_BLOOM_MIPS] = {0};

    ID3D12Device *dev = rt->dev;
    ID3D12CommandQueue *queue = rt->queue;
    ID3D12CommandSignature *cmd_sig = rt->cmd_sig;
    ID3D12QueryHeap *ts_heap = rt->ts_heap;

    // Resolve Wave 7 RT policy (`z_int & 3u`) + RenderQualityPreset (`(z_int >> 2u) & 1u`, optional `PORA_QUALITY` override)
    uint32_t z_int = (uniforms->reserved0[2] >= 0.0f) ? (uint32_t)floorf(uniforms->reserved0[2]) : 0u;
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
    const int is_esports = (quality_preset != 0u) ? 1 : 0;
    const uint32_t vsm_dim = is_esports ? PORA_DX_VSM_ESPORTS_DIM : PORA_DX_VSM_DIM;
    const int run_full_wave4 = (rt->full_wave4 && !is_esports) ? 1 : 0;
    const int run_has_ssr = (rt->has_ssr && !is_esports) ? 1 : 0;
    const int run_full_wave5 = (rt->full_wave5 && !is_esports) ? 1 : 0;
    const int run_full_wave6 = (rt->full_wave6 && !is_esports) ? 1 : 0;
    const int use_nanite = (rt->full_wave8 && !is_esports
        && g_dx_nanite_clusters && g_dx_nanite_cluster_count > 0u
        && g_dx_nanite_tris && g_dx_nanite_tri_count > 0u) ? 1 : 0;
    const int use_pcg = (use_nanite && !is_esports && rt->pcg_scatter_pso != NULL) ? 1 : 0;
    const int use_nb_svt = (!is_esports
        && g_dx_nb_svt_blocks && g_dx_nb_svt_block_count > 0u
        && g_dx_nb_svt_blocks_w > 0u && g_dx_nb_svt_blocks_h > 0u) ? 1 : 0;

    int geom_built = 0;
    PoraGeomData builtin_geom;
    memset(&builtin_geom, 0, sizeof(builtin_geom));
    MeshletClusterGpu *world_clusters_cpu = NULL;

    ID3D12Resource *vbuf = NULL, *vbuf_up = NULL, *ibuf = NULL, *cbuf = NULL, *cu_buf = NULL, *inst_buf = NULL, *light_buf = NULL;
    ID3D12Resource *cluster_buf = NULL, *ind_buf = NULL, *restir_prev_buf = NULL;
    ID3D12Resource *hiz_init_up = NULL, *zero_up = NULL, *fb_up = NULL, *fb_normal_up = NULL, *fb_rt_up = NULL;
    ID3D12Resource *skin_weights_buf = NULL, *bone_palettes_buf = NULL, *sdf_occluders_buf = NULL;
    ID3D12Resource *cloth_init_up = NULL, *cloth_buf = NULL;
    ID3D12Resource *part_sim_cb = NULL, *emitter_buf = NULL, *particles_zero_up = NULL, *particles_buf = NULL, *particle_alive_buf = NULL;
    ID3D12Resource *hiz_max_buf = NULL, *tile_depth_buf = NULL, *out_cmds_buf = NULL, *counter_buf = NULL, *vsm_flags_buf = NULL;
    ID3D12Resource *restir_tmp_buf = NULL, *restir_buf = NULL, *counter_rb = NULL, *ts_rb = NULL, *readback = NULL;
    ID3D12Resource *svt_atlas_up = NULL, *svt_ind_up = NULL, *svt_normal_up = NULL;
    // Wave 8 Nanite + Wave 10 GPU PCG + NB-SVT GPU buffers
    ID3D12Resource *nanite_cull_cb = NULL, *pcg_scatter_cb = NULL;
    ID3D12Resource *nanite_inst_buf = NULL, *nanite_inst_up = NULL;
    ID3D12Resource *nanite_prev_inst_buf = NULL, *nanite_prev_inst_up = NULL;
    ID3D12Resource *nanite_meshes_buf = NULL;
    ID3D12Resource *nanite_clusters_buf = NULL, *nanite_tris_buf = NULL, *nanite_vis_tasks_buf = NULL, *nanite_queues_buf = NULL;
    ID3D12Resource *nanite_counters_buf = NULL, *nanite_zero_up = NULL, *nanite_indirect_args_buf = NULL;
    ID3D12Resource *nanite_sw_depth_buf = NULL, *nanite_sw_id_buf = NULL;
    ID3D12Resource *nb_svt_blocks_buf = NULL, *nb_svt_weights_cb = NULL;

    // DXR 1.2 BLAS + TLAS resources (allocated ONLY when want_hw_rt!)
    ID3D12Resource *rt_inst_buf = NULL, *rt_meshes_buf = NULL, *tlas_inst_map_buf = NULL, *tlas_inst_desc_buf = NULL;
    ID3D12Resource *rt_blas_buf[PORA_MAX_MESH_SLOTS];
    ID3D12Resource *rt_blas_scratch[PORA_MAX_MESH_SLOTS];
    memset(rt_blas_buf, 0, sizeof(rt_blas_buf));
    memset(rt_blas_scratch, 0, sizeof(rt_blas_scratch));
    ID3D12Resource *rt_tlas_buf = NULL, *rt_tlas_scratch = NULL;
    ID3D12GraphicsCommandList4 *cl4 = NULL;

    ID3D12Resource *msaa_rt = NULL, *res_rt = NULL, *final_rt = NULL, *fb_tex = NULL, *fb_normal_tex = NULL, *fb_rt_tex = NULL;
    ID3D12Resource *svt_atlas_tex = NULL, *svt_ind_tex = NULL, *svt_normal_tex = NULL;
    ID3D12Resource *depth_rt = NULL, *scene_depth_rt = NULL, *vsm_rt = NULL;
    ID3D12Resource *gi_ao_raw_rt = NULL, *gi_ao_merged_rt = NULL, *rt_shadow_refl_rt = NULL, *ssr_rt = NULL;
    ID3D12Resource *nanite_hw_vis_rt = NULL, *nanite_hw_depth_rt = NULL, *nanite_merged_vis_rt = NULL, *nanite_merged_depth_rt = NULL;
    ID3D12Resource *nanite_hdr_raw_rt = NULL, *nanite_motion_rt = NULL;
    ID3D12Resource *bloom_down_rt[PORA_DX_BLOOM_MIPS] = {0};
    ID3D12Resource *bloom_up_rt[PORA_DX_BLOOM_MIPS - 1u] = {0};

    ID3D12DescriptorHeap *rtv_heap = NULL, *dsv_heap = NULL, *srv_heap = NULL;
    ID3D12CommandAllocator *alloc = NULL;
    ID3D12GraphicsCommandList *cl = NULL;
    ID3D12Fence *fence = NULL;
    HANDLE ev = NULL;
    uint8_t *tight = NULL;

    // Active geometry pool (uploaded GpuMeshPool up to 64 meshes, else built-in 6 meshes)
    pora_geom_build(&builtin_geom);
    geom_built = 1;
    const int use_pool = (g_dx_pool.mesh_count > 0u && g_dx_pool.verts && g_dx_pool.indices);
    const uint32_t mesh_count = use_pool ? g_dx_pool.mesh_count : PORA_MESH_COUNT;
    const VertexGpu *verts_ptr = use_pool ? g_dx_pool.verts : builtin_geom.verts;
    const size_t v_count = use_pool ? g_dx_pool.v_count : (size_t)builtin_geom.v_count;
    const uint32_t *idx_ptr = use_pool ? g_dx_pool.indices : builtin_geom.indices;
    const size_t i_count = use_pool ? g_dx_pool.i_count : (size_t)builtin_geom.i_count;
    const MeshletClusterGpu *cl_ptr = (use_pool && g_dx_pool.clusters) ? g_dx_pool.clusters : builtin_geom.clusters;
    const size_t c_count = (use_pool && g_dx_pool.clusters) ? g_dx_pool.c_count : (size_t)builtin_geom.c_count;
    const MeshDescriptorGpu *meshes_ptr = use_pool ? g_dx_pool.meshes : builtin_geom.meshes;

    size_t clamped_lights = light_count > PORA_DX_MAX_LIGHTS ? PORA_DX_MAX_LIGHTS : light_count;
    size_t active_inst_count = instances ? instance_count : 0u;
    size_t counts[PORA_MAX_MESH_SLOTS] = {0}, offsets[PORA_MAX_MESH_SLOTS] = {0};
    int any_skinned = 0;
    for (size_t i = 0; i < active_inst_count; i++) {
        int mk = (int)lroundf(instances[i].scale_mesh[3]);
        if (mk < 0 || (uint32_t)mk >= mesh_count) mk = 0;
        counts[mk]++;
        if (dx12_inst_is_skinned(&instances[i])) any_skinned = 1;
    }
    size_t running = 0;
    for (uint32_t m = 0; m < mesh_count; m++) { offsets[m] = running; running += counts[m]; }
    size_t total_inst = running > 0 ? running : 1u;

    if (rt_policy == PORA_DX_RT_POLICY_AUTO && !is_esports) {
        const char *env_pol = getenv("PORA_RT_POLICY");
        if (env_pol && env_pol[0] != '\0') {
            if (strcmp(env_pol, "sw_sdf") == 0 || strcmp(env_pol, "sw") == 0 || strcmp(env_pol, "1") == 0) {
                rt_policy = PORA_DX_RT_POLICY_FORCE_SW;
            } else if (strcmp(env_pol, "hw") == 0 || strcmp(env_pol, "hw_rt") == 0 || strcmp(env_pol, "2") == 0) {
                rt_policy = PORA_DX_RT_POLICY_FORCE_HW;
            } else if (strcmp(env_pol, "off") == 0 || strcmp(env_pol, "3") == 0) {
                rt_policy = PORA_DX_RT_POLICY_OFF;
            }
        }
    }

    int want_hw_rt = 0;
    if (run_full_wave6 && rt->has_dxr_inline && rt->dev5 != NULL && rt->rt_hw_pso != NULL && rt->rt_hw_rs != NULL
     && (rt_policy == PORA_DX_RT_POLICY_AUTO || rt_policy == PORA_DX_RT_POLICY_FORCE_HW)
     && active_inst_count > 0u) {
        want_hw_rt = 1;
        rt_mode = PORA_DX_RT_MODE_HW_DXR;
    } else if (run_full_wave6 && rt_policy != PORA_DX_RT_POLICY_OFF) {
        rt_mode = PORA_DX_RT_MODE_SW_SDF;
    }

    const int has_svt = (g_dx_svt.uploaded && g_dx_svt.atlas_rgba && g_dx_svt.ind_rgba && g_dx_svt.atlas_w > 0u && g_dx_svt.ind_w > 0u);
    const int has_svt_normal = (g_dx_svt.normal_uploaded && g_dx_svt.normal_rgba && g_dx_svt.normal_w > 0u && g_dx_svt.normal_h > 0u);
    if (is_esports) {
        render_flags = PORA_DX_FLAG_VSM | PORA_DX_FLAG_CLUSTER_INDIRECT
                     | PORA_DX_FLAG_GPU_SKINNING | PORA_DX_FLAG_COMPETITIVE_ESPORTS;
    } else if (run_full_wave4) {
        render_flags = PORA_DX_FLAG_MEGA_GEOM | PORA_DX_FLAG_VSM | PORA_DX_FLAG_RESTIR
                     | PORA_DX_FLAG_RC_GI_AO | PORA_DX_FLAG_HDR_POST | PORA_DX_FLAG_CLUSTER_INDIRECT
                     | PORA_DX_FLAG_GPU_SKINNING;
    } else {
        if (rt->vsm_pso) render_flags |= PORA_DX_FLAG_VSM;
    }
    if (run_has_ssr) render_flags |= PORA_DX_FLAG_SSR;
    if (run_full_wave5) render_flags |= PORA_DX_FLAG_GPU_PARTICLES;
    if (has_svt) render_flags |= PORA_DX_FLAG_SVT_ATLAS;
    if (!is_esports && has_svt_normal) render_flags |= PORA_DX_FLAG_SVT_NORMAL;
    if (rt_mode != PORA_DX_RT_MODE_OFF) render_flags |= PORA_DX_FLAG_RT_SHADOWS_REFL;
    if (rt_mode == PORA_DX_RT_MODE_HW_DXR) render_flags |= PORA_DX_FLAG_HW_RT_ACTIVE;
    if (use_nanite) render_flags |= PORA_DX_FLAG_NANITE_VISBUF | PORA_DX_FLAG_TSR_MOTION;
    if (use_pcg) render_flags |= PORA_DX_FLAG_GPU_PCG;
    if (use_nb_svt) render_flags |= PORA_DX_FLAG_NB_SVT;

    // Expand world-space (instance, cluster) cull list matching Metal & Vulkan 1:1
    world_clusters_cpu = (MeshletClusterGpu *)malloc(PORA_DX_MAX_WORLD_CLUSTERS * sizeof(MeshletClusterGpu));
    if (!world_clusters_cpu) { rc = -20; goto cleanup; }
    uint32_t w_cluster_count = dx12_build_world_clusters(
        instances, active_inst_count, meshes_ptr, mesh_count,
        cl_ptr, c_count, world_clusters_cpu, PORA_DX_MAX_WORLD_CLUSTERS
    );
    const MeshletClusterGpu *cull_cl_ptr = (w_cluster_count > 0u) ? world_clusters_cpu : cl_ptr;
    const size_t cull_c_count = (w_cluster_count > 0u) ? (size_t)w_cluster_count : c_count;
    const uint32_t active_particles = (g_dx_emitter_count > 6u) ? PORA_DX_MAX_PARTICLES : 2048u;

    FrameUniforms u_gpu = *uniforms;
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
    uint32_t orig_r0w = (u_gpu.reserved0[3] >= 0.0f) ? (uint32_t)llroundf(u_gpu.reserved0[3]) : 0u;
    uint32_t sdf_cnt_in = (orig_r0w >> 8u) & 0xFFu;
    uint32_t refl_q_in  = (orig_r0w >> 16u) & 0xFFu;
    uint32_t eff_sdf_cnt = (sdf_cnt_in > 0u) ? sdf_cnt_in : g_dx_sdf_occluder_count;
    if (eff_sdf_cnt > PORA_DX_MAX_SDF_OCCLUDERS) eff_sdf_cnt = PORA_DX_MAX_SDF_OCCLUDERS;
    u_gpu.svt_params[3] = (float)render_flags;
    u_gpu.viewport_counts[0] = (float)width;
    u_gpu.viewport_counts[1] = (float)height;
    if (is_esports) u_gpu.gi_vsm_params[0] = (float)vsm_dim;
    u_gpu.reserved0[3] = (float)((mesh_count & 0xFFu) | ((eff_sdf_cnt & 0xFFu) << 8u) | ((refl_q_in & 0xFFu) << 16u));
    const float diag_mode = u_gpu.ground_color_mode[3];

    // Buffers (all checked!)
    uint64_t cb_aligned = ((uint64_t)sizeof(FrameUniforms) + 255ull) & ~255ull;
    size_t skin_w_elems = (any_skinned && v_count > g_dx_skin_weight_count) ? v_count : (g_dx_skin_weight_count > 0u ? g_dx_skin_weight_count : 1u);
    size_t vb_alloc_verts = use_nanite ? ((((v_count + 63u) & ~63ull) + PORA_DX_NANITE_SKIN_SCRATCH_V)) : v_count;
    if (use_nanite) {
        vbuf_up = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, v_count * sizeof(VertexGpu), D3D12_RESOURCE_STATE_GENERIC_READ);
        vbuf = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, (uint64_t)vb_alloc_verts * sizeof(VertexGpu), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    } else {
        vbuf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, v_count * sizeof(VertexGpu), D3D12_RESOURCE_STATE_GENERIC_READ);
    }
    ibuf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, i_count * sizeof(uint32_t), D3D12_RESOURCE_STATE_GENERIC_READ);
    cbuf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, cb_aligned, D3D12_RESOURCE_STATE_GENERIC_READ);
    inst_buf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, total_inst * sizeof(DrawInstance), D3D12_RESOURCE_STATE_GENERIC_READ);
    light_buf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, (clamped_lights > 0 ? clamped_lights : 1u) * sizeof(PointLightGpu), D3D12_RESOURCE_STATE_GENERIC_READ);
    ind_buf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, (uint64_t)mesh_count * sizeof(D3D12_DRAW_INDEXED_ARGUMENTS), D3D12_RESOURCE_STATE_GENERIC_READ);
    restir_prev_buf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, PORA_DX_RESTIR_TILES * sizeof(PoraDxLightReservoirGpu), D3D12_RESOURCE_STATE_GENERIC_READ);
    fb_up = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, 256ull, D3D12_RESOURCE_STATE_GENERIC_READ);
    fb_normal_up = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, 256ull, D3D12_RESOURCE_STATE_GENERIC_READ);
    fb_rt_up = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, 256ull, D3D12_RESOURCE_STATE_GENERIC_READ);
    skin_weights_buf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, skin_w_elems * sizeof(SkinWeightGpu), D3D12_RESOURCE_STATE_GENERIC_READ);
    bone_palettes_buf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, PORA_DX_MAX_SKIN_BONES * sizeof(BoneMatGpu), D3D12_RESOURCE_STATE_GENERIC_READ);
    sdf_occluders_buf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, PORA_DX_MAX_SDF_OCCLUDERS * sizeof(SdfOccluderGpu), D3D12_RESOURCE_STATE_GENERIC_READ);
    if (ts_heap) ts_rb = dx12_create_buffer(dev, D3D12_HEAP_TYPE_READBACK, 24ull * sizeof(uint64_t), D3D12_RESOURCE_STATE_COPY_DEST);
    if (!vbuf || (use_nanite && !vbuf_up) || !ibuf || !cbuf || !inst_buf || !light_buf || !ind_buf || !restir_prev_buf || !fb_up || !fb_normal_up || !fb_rt_up || !skin_weights_buf || !bone_palettes_buf || !sdf_occluders_buf) { rc = -20; goto cleanup; }

    uint8_t neutral_norm_px[4] = { 128u, 128u, 255u, 128u };
    uint8_t neutral_rt_px[4] = { 0u, 0u, 0u, 255u };
    if (dx12_upload_buf(use_nanite ? vbuf_up : vbuf, verts_ptr, v_count * sizeof(VertexGpu)) != 0
     || dx12_upload_buf(ibuf, idx_ptr, i_count * sizeof(uint32_t)) != 0
     || dx12_upload_buf(cbuf, &u_gpu, sizeof(FrameUniforms)) != 0
     || dx12_upload_buf(light_buf, (clamped_lights > 0 && lights) ? (const void *)lights : NULL, (clamped_lights > 0 ? clamped_lights : 1u) * sizeof(PointLightGpu)) != 0
     || dx12_upload_buf(restir_prev_buf, NULL, PORA_DX_RESTIR_TILES * sizeof(PoraDxLightReservoirGpu)) != 0
     || dx12_upload_buf(fb_up, NULL, 256u) != 0
     || dx12_upload_buf(fb_normal_up, neutral_norm_px, 4u) != 0
     || dx12_upload_buf(fb_rt_up, neutral_rt_px, 4u) != 0
     || dx12_upload_buf(skin_weights_buf, NULL, skin_w_elems * sizeof(SkinWeightGpu)) != 0
     || dx12_upload_buf(sdf_occluders_buf, g_dx_sdf_occluder_count > 0u ? (const void *)g_dx_sdf_occluders : NULL, g_dx_sdf_occluder_count > 0u ? (size_t)g_dx_sdf_occluder_count * sizeof(SdfOccluderGpu) : PORA_DX_MAX_SDF_OCCLUDERS * sizeof(SdfOccluderGpu)) != 0) {
        rc = -21; goto cleanup;
    }
    if (g_dx_skin_weights && g_dx_skin_weight_count > 0u) {
        if (dx12_upload_buf(skin_weights_buf, g_dx_skin_weights, g_dx_skin_weight_count * sizeof(SkinWeightGpu)) != 0) { rc = -21; goto cleanup; }
    }
    {
        void *bm_ptr = NULL;
        if (FAILED(ID3D12Resource_Map(bone_palettes_buf, 0, NULL, &bm_ptr)) || !bm_ptr) { rc = -21; goto cleanup; }
        BoneMatGpu *bm_dst = (BoneMatGpu *)bm_ptr;
        for (uint32_t bi = 0; bi < PORA_DX_MAX_SKIN_BONES; bi++) {
            bm_dst[bi] = (BoneMatGpu){
                .row0 = {1.0f, 0.0f, 0.0f, 0.0f},
                .row1 = {0.0f, 1.0f, 0.0f, 0.0f},
                .row2 = {0.0f, 0.0f, 1.0f, 0.0f},
            };
        }
        if (g_dx_bone_palette_count > 0u) {
            memcpy(bm_dst, g_dx_bone_palettes, (size_t)g_dx_bone_palette_count * sizeof(BoneMatGpu));
        }
        ID3D12Resource_Unmap(bone_palettes_buf, 0, NULL);
    }
    {
        void *ptr = NULL;
        if (FAILED(ID3D12Resource_Map(inst_buf, 0, NULL, &ptr)) || !ptr) { rc = -21; goto cleanup; }
        memset(ptr, 0, total_inst * sizeof(DrawInstance));
        size_t cursor[PORA_MAX_MESH_SLOTS];
        memcpy(cursor, offsets, sizeof(offsets));
        for (size_t i = 0; i < active_inst_count; i++) {
            int mk = (int)lroundf(instances[i].scale_mesh[3]);
            if (mk < 0 || (uint32_t)mk >= mesh_count) mk = 0;
            ((DrawInstance *)ptr)[cursor[mk]++] = instances[i];
        }
        ID3D12Resource_Unmap(inst_buf, 0, NULL);

        if (FAILED(ID3D12Resource_Map(ind_buf, 0, NULL, &ptr)) || !ptr) { rc = -21; goto cleanup; }
        D3D12_DRAW_INDEXED_ARGUMENTS *dargs = (D3D12_DRAW_INDEXED_ARGUMENTS *)ptr;
        for (uint32_t m = 0; m < mesh_count; m++) {
            dargs[m].IndexCountPerInstance = meshes_ptr[m].index_count;
            dargs[m].InstanceCount = (UINT)counts[m];
            dargs[m].StartIndexLocation = meshes_ptr[m].first_index;
            dargs[m].BaseVertexLocation = 0;
            dargs[m].StartInstanceLocation = 0;
        }
        ID3D12Resource_Unmap(ind_buf, 0, NULL);
    }

    if (run_full_wave4) {
        cu_buf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, 768ull, D3D12_RESOURCE_STATE_GENERIC_READ);
        cluster_buf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, (cull_c_count > 0 ? cull_c_count : 1u) * sizeof(MeshletClusterGpu), D3D12_RESOURCE_STATE_GENERIC_READ);
        hiz_init_up = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, PORA_DX_RESTIR_TILES * sizeof(float), D3D12_RESOURCE_STATE_GENERIC_READ);
        zero_up = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, PORA_DX_VSM_PAGES * sizeof(uint32_t), D3D12_RESOURCE_STATE_GENERIC_READ);
        cloth_init_up = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, PORA_DX_GPU_CLOTH_VERTS * sizeof(PoraDxClothParticleGpu), D3D12_RESOURCE_STATE_GENERIC_READ);
        cloth_buf = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, PORA_DX_GPU_CLOTH_VERTS * sizeof(PoraDxClothParticleGpu), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        hiz_max_buf = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, PORA_DX_RESTIR_TILES * sizeof(float), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        tile_depth_buf = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, PORA_DX_RESTIR_TILES * sizeof(float), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        out_cmds_buf = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, (cull_c_count > 0 ? cull_c_count : 1u) * sizeof(PoraDxIndirectClusterCmd), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        counter_buf = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, 64ull, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        vsm_flags_buf = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, PORA_DX_VSM_PAGES * sizeof(uint32_t), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        restir_tmp_buf = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, PORA_DX_RESTIR_TILES * sizeof(PoraDxLightReservoirGpu), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        restir_buf = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, PORA_DX_RESTIR_TILES * sizeof(PoraDxLightReservoirGpu), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        counter_rb = dx12_create_buffer(dev, D3D12_HEAP_TYPE_READBACK, 128ull, D3D12_RESOURCE_STATE_COPY_DEST);
        if (!cu_buf || !cluster_buf || !hiz_init_up || !zero_up || !cloth_init_up || !cloth_buf || !hiz_max_buf || !tile_depth_buf
         || !out_cmds_buf || !counter_buf || !vsm_flags_buf || !restir_tmp_buf || !restir_buf || !counter_rb) {
            rc = -20; goto cleanup;
        }
        PoraDxClothParticleGpu init_cloth[PORA_DX_GPU_CLOTH_VERTS];
        dx12_init_cloth_particles(init_cloth, PORA_DX_GPU_CLOTH_VERTS);
        if (dx12_upload_buf(cluster_buf, (cull_c_count > 0 && cull_cl_ptr) ? (const void *)cull_cl_ptr : NULL, (cull_c_count > 0 ? cull_c_count : 1u) * sizeof(MeshletClusterGpu)) != 0
         || dx12_upload_buf(zero_up, NULL, PORA_DX_VSM_PAGES * sizeof(uint32_t)) != 0
         || dx12_upload_buf(cloth_init_up, init_cloth, sizeof(init_cloth)) != 0) {
            rc = -21; goto cleanup;
        }
        void *ptr = NULL;
        if (FAILED(ID3D12Resource_Map(cu_buf, 0, NULL, &ptr)) || !ptr) { rc = -21; goto cleanup; }
        memset(ptr, 0, 768u);
        float dt_dx_raw = u_gpu.reserved0[2] - floorf(fmaxf(u_gpu.reserved0[2], 0.0f));
        float dt_dx = (dt_dx_raw > 0.0005f) ? dt_dx_raw : (1.0f / 60.0f);
        PoraDxMegaCullUniforms cu0 = {
            .cam_pos_proj_scale = { u_gpu.camera_pos_time[0], u_gpu.camera_pos_time[1], u_gpu.camera_pos_time[2], (float)height * 0.85f },
            .error_thresh_counts = { 1.0f, (float)cull_c_count, (float)(cull_c_count > 0 ? cull_c_count : 1u), 0.0f },
            .hiz_dims_cloth = { (float)PORA_DX_RESTIR_COLS, (float)PORA_DX_RESTIR_ROWS, (float)PORA_DX_GPU_CLOTH_VERTS, dt_dx },
            .world_offset_inst = { 0.0f, 0.0f, 0.0f, 0.0f },
        };
        PoraDxMegaCullUniforms rua = {
            .cam_pos_proj_scale = { u_gpu.camera_pos_time[0], u_gpu.camera_pos_time[1], u_gpu.camera_pos_time[2], 0.0018f },
            .error_thresh_counts = { 0.0f, (float)cull_c_count, (float)clamped_lights, 0.0f },
            .hiz_dims_cloth = { (float)PORA_DX_RESTIR_COLS, (float)PORA_DX_RESTIR_ROWS, 0.0f, 1.0f / 60.0f },
            .world_offset_inst = { 0.0f, 0.0f, 0.0f, 0.0f },
        };
        PoraDxMegaCullUniforms rub = rua;
        rub.error_thresh_counts[0] = 1.0f;
        memcpy((uint8_t *)ptr + 0u,   &cu0, sizeof(cu0));
        memcpy((uint8_t *)ptr + 256u, &rua, sizeof(rua));
        memcpy((uint8_t *)ptr + 512u, &rub, sizeof(rub));
        ID3D12Resource_Unmap(cu_buf, 0, NULL);

        if (FAILED(ID3D12Resource_Map(hiz_init_up, 0, NULL, &ptr)) || !ptr) { rc = -21; goto cleanup; }
        float *hf = (float *)ptr;
        for (uint32_t i = 0; i < PORA_DX_RESTIR_TILES; i++) hf[i] = 1.0f;
        ID3D12Resource_Unmap(hiz_init_up, 0, NULL);

        if (run_full_wave5) {
            part_sim_cb = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, 256ull, D3D12_RESOURCE_STATE_GENERIC_READ);
            emitter_buf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, PORA_DX_MAX_EMITTERS * sizeof(ParticleEmitterGpu), D3D12_RESOURCE_STATE_GENERIC_READ);
            particles_zero_up = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, PORA_DX_MAX_PARTICLES * sizeof(ParticleGpu), D3D12_RESOURCE_STATE_GENERIC_READ);
            particles_buf = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, PORA_DX_MAX_PARTICLES * sizeof(ParticleGpu), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
            particle_alive_buf = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, 16ull, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
            if (!part_sim_cb || !emitter_buf || !particles_zero_up || !particles_buf || !particle_alive_buf) { rc = -20; goto cleanup; }
            PoraDxParticleSimUniforms psu = {
                .wind_dt = { 0.85f, 0.12f, 0.35f, dt_dx },
                .counts_seed = { (float)g_dx_emitter_count, (float)active_particles, 0.0f, 0.0f },
            };
            if (dx12_upload_buf(part_sim_cb, &psu, sizeof(psu)) != 0
             || dx12_upload_buf(emitter_buf, g_dx_emitter_count > 0u ? (const void *)g_dx_emitters : NULL, PORA_DX_MAX_EMITTERS * sizeof(ParticleEmitterGpu)) != 0
             || dx12_upload_buf(particles_zero_up, NULL, PORA_DX_MAX_PARTICLES * sizeof(ParticleGpu)) != 0) {
                rc = -21; goto cleanup;
            }
        }
    }

    uint32_t nanite_total_pairs = 0u;
    size_t n_inst_cnt = 1u;
    if (use_nanite) {
        n_inst_cnt = active_inst_count + (use_pcg ? PORA_DX_PCG_MAX_INSTANCES : 0u);
        if (n_inst_cnt == 0u) n_inst_cnt = 1u;
        size_t sw_px_cnt = (size_t)width * (size_t)height;
        size_t nb_blk_cnt = use_nb_svt ? g_dx_nb_svt_block_count : 1u;
        uint64_t nbw_cb_sz = ((uint64_t)sizeof(PoraDxNbSvtWeightsUbo) + 255ull) & ~255ull;
        nanite_cull_cb = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, 512ull, D3D12_RESOURCE_STATE_GENERIC_READ);
        pcg_scatter_cb = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, 256ull, D3D12_RESOURCE_STATE_GENERIC_READ);
        nanite_inst_up = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, (uint64_t)n_inst_cnt * sizeof(DrawInstance), D3D12_RESOURCE_STATE_GENERIC_READ);
        nanite_inst_buf = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, (uint64_t)n_inst_cnt * sizeof(DrawInstance), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        nanite_prev_inst_up = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, (uint64_t)n_inst_cnt * sizeof(NanitePrevInstanceGpu), D3D12_RESOURCE_STATE_GENERIC_READ);
        nanite_prev_inst_buf = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, (uint64_t)n_inst_cnt * sizeof(NanitePrevInstanceGpu), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        nanite_meshes_buf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, (uint64_t)mesh_count * sizeof(MeshDescriptorGpu), D3D12_RESOURCE_STATE_GENERIC_READ);
        nanite_clusters_buf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, (uint64_t)g_dx_nanite_cluster_count * sizeof(NaniteClusterGpu), D3D12_RESOURCE_STATE_GENERIC_READ);
        nanite_tris_buf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, (uint64_t)g_dx_nanite_tri_count * sizeof(uint32_t), D3D12_RESOURCE_STATE_GENERIC_READ);
        nanite_vis_tasks_buf = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, (uint64_t)PORA_DX_MAX_NANITE_VIS_CLUSTERS * sizeof(NaniteDrawTaskGpu), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        nanite_queues_buf = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, (uint64_t)(PORA_DX_MAX_NANITE_VIS_CLUSTERS * 2u) * sizeof(uint32_t), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        nanite_counters_buf = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, (uint64_t)PORA_DX_NANITE_COUNTERS_UINTS * sizeof(uint32_t), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        nanite_zero_up = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, (uint64_t)PORA_DX_NANITE_COUNTERS_UINTS * sizeof(uint32_t), D3D12_RESOURCE_STATE_GENERIC_READ);
        nanite_indirect_args_buf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_DEFAULT, 64ull, D3D12_RESOURCE_STATE_COMMON);
        nanite_sw_depth_buf = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, (uint64_t)sw_px_cnt * sizeof(uint32_t), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        nanite_sw_id_buf = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, (uint64_t)sw_px_cnt * sizeof(uint32_t), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        nb_svt_blocks_buf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, (uint64_t)nb_blk_cnt * sizeof(NbSvtBlockGpu), D3D12_RESOURCE_STATE_GENERIC_READ);
        nb_svt_weights_cb = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, nbw_cb_sz, D3D12_RESOURCE_STATE_GENERIC_READ);
        if (!nanite_cull_cb || !pcg_scatter_cb || !nanite_inst_up || !nanite_inst_buf
         || !nanite_prev_inst_up || !nanite_prev_inst_buf || !nanite_meshes_buf
         || !nanite_clusters_buf || !nanite_tris_buf || !nanite_vis_tasks_buf || !nanite_queues_buf
         || !nanite_counters_buf || !nanite_zero_up || !nanite_indirect_args_buf
         || !nanite_sw_depth_buf || !nanite_sw_id_buf || !nb_svt_blocks_buf || !nb_svt_weights_cb) {
            rc = -20; goto cleanup;
        }

        float row1_n = sqrtf(u_gpu.vp_col0[1] * u_gpu.vp_col0[1]
                           + u_gpu.vp_col1[1] * u_gpu.vp_col1[1]
                           + u_gpu.vp_col2[1] * u_gpu.vp_col2[1]);
        float proj_y = (row1_n > 0.1f) ? (0.5f * (float)height * row1_n) : (1.09f * (float)height);
        uint32_t max_cl_per_mesh = 0u;
        int any_packed_dag = 0;
        for (uint32_t m = 0; m < mesh_count; m++) {
            uint32_t cc = (meshes_ptr[m].pad0 >> 16u) & 0xFFFFu;
            if (cc > 0u) {
                any_packed_dag = 1;
                if (cc > max_cl_per_mesh) max_cl_per_mesh = cc;
            }
        }
        if (!any_packed_dag) max_cl_per_mesh = (uint32_t)g_dx_nanite_cluster_count;
        nanite_total_pairs = (uint32_t)active_inst_count * max_cl_per_mesh;

        PoraDxNaniteCullParams ncp = {0};
        ncp.proj_err_sw_total[0] = proj_y;
        ncp.proj_err_sw_total[1] = 1.0f;
        ncp.proj_err_sw_total[2] = 32.0f;
        ncp.proj_err_sw_total[3] = (float)nanite_total_pairs;
        ncp.dims_limits[0] = width;
        ncp.dims_limits[1] = height;
        ncp.dims_limits[2] = PORA_DX_MAX_NANITE_VIS_CLUSTERS;
        ncp.dims_limits[3] = (uint32_t)v_count;
        ncp.counts_flags[0] = (uint32_t)active_inst_count;
        ncp.counts_flags[1] = mesh_count;
        ncp.counts_flags[2] = (uint32_t)g_dx_nanite_cluster_count;
        ncp.counts_flags[3] = 0u;

        PoraDxNbSvtWeightsUbo nbw = {0};
        if (use_nb_svt && g_dx_nb_svt_weight_count > 0u) {
            uint32_t wc = g_dx_nb_svt_weight_count > PORA_DX_MAX_NB_SVT_MATERIALS
                ? PORA_DX_MAX_NB_SVT_MATERIALS : g_dx_nb_svt_weight_count;
            memcpy(nbw.mats, g_dx_nb_svt_weights, (size_t)wc * sizeof(NbSvtWeightsGpu));
        }
        nbw.atlas_dims[0] = use_nb_svt ? g_dx_nb_svt_blocks_w : 0u;
        nbw.atlas_dims[1] = use_nb_svt ? g_dx_nb_svt_blocks_h : 0u;
        nbw.atlas_dims[2] = use_nb_svt ? g_dx_nb_svt_weight_count : 0u;
        nbw.atlas_dims[3] = use_nb_svt ? (uint32_t)g_dx_nb_svt_block_count : 0u;

        {
            void *nc_map = NULL;
            if (FAILED(ID3D12Resource_Map(nanite_cull_cb, 0, NULL, &nc_map)) || !nc_map) { rc = -21; goto cleanup; }
            memset(nc_map, 0, 512u);
            memcpy((uint8_t *)nc_map + 0u, &ncp, sizeof(ncp));
            if (use_pcg) {
                PoraDxNaniteCullParams ncp_pcg = ncp;
                ncp_pcg.proj_err_sw_total[3] = (float)(PORA_DX_PCG_MAX_INSTANCES * 80u);
                ncp_pcg.counts_flags[0] = PORA_DX_PCG_MAX_INSTANCES;
                ncp_pcg.reserved_pad[0] = (float)active_inst_count;
                ncp_pcg.reserved_pad[1] = 80.0f;
                memcpy((uint8_t *)nc_map + 256u, &ncp_pcg, sizeof(ncp_pcg));
            }
            ID3D12Resource_Unmap(nanite_cull_cb, 0, NULL);
        }
        if (use_pcg) {
            PcgScatterParams pcg_p;
            dx12_fill_pcg_scatter_params(&pcg_p, &u_gpu, instances, active_inst_count, mesh_count, g_dx_nanite_mesh2_mat_slot);
            if (dx12_upload_buf(pcg_scatter_cb, &pcg_p, sizeof(pcg_p)) != 0) { rc = -21; goto cleanup; }
        } else {
            if (dx12_upload_buf(pcg_scatter_cb, NULL, sizeof(PcgScatterParams)) != 0) { rc = -21; goto cleanup; }
        }
        {
            void *imap = NULL;
            if (FAILED(ID3D12Resource_Map(nanite_inst_up, 0, NULL, &imap)) || !imap) { rc = -21; goto cleanup; }
            memset(imap, 0, n_inst_cnt * sizeof(DrawInstance));
            if (active_inst_count > 0u && instances) {
                memcpy(imap, instances, active_inst_count * sizeof(DrawInstance));
            }
            ID3D12Resource_Unmap(nanite_inst_up, 0, NULL);
        }
        if (dx12_upload_buf(nanite_meshes_buf, meshes_ptr, (size_t)mesh_count * sizeof(MeshDescriptorGpu)) != 0
         || dx12_upload_buf(nanite_clusters_buf, g_dx_nanite_clusters, g_dx_nanite_cluster_count * sizeof(NaniteClusterGpu)) != 0
         || dx12_upload_buf(nanite_tris_buf, g_dx_nanite_tris, g_dx_nanite_tri_count * sizeof(uint32_t)) != 0
         || dx12_upload_buf(nanite_zero_up, NULL, (size_t)PORA_DX_NANITE_COUNTERS_UINTS * sizeof(uint32_t)) != 0
         || dx12_upload_buf(nb_svt_blocks_buf, use_nb_svt ? (const void *)g_dx_nb_svt_blocks : NULL, nb_blk_cnt * sizeof(NbSvtBlockGpu)) != 0
         || dx12_upload_buf(nb_svt_weights_cb, &nbw, sizeof(nbw)) != 0) {
            rc = -21; goto cleanup;
        }
        void *pmap = NULL;
        if (FAILED(ID3D12Resource_Map(nanite_prev_inst_up, 0, NULL, &pmap)) || !pmap) { rc = -21; goto cleanup; }
        NanitePrevInstanceGpu *pdst = (NanitePrevInstanceGpu *)pmap;
        memset(pdst, 0, n_inst_cnt * sizeof(NanitePrevInstanceGpu));
        if (active_inst_count > 0u) {
            if (g_dx_nanite_prev_insts && g_dx_nanite_prev_inst_count > 0u) {
                size_t cn = g_dx_nanite_prev_inst_count < active_inst_count ? g_dx_nanite_prev_inst_count : active_inst_count;
                memcpy(pdst, g_dx_nanite_prev_insts, cn * sizeof(NanitePrevInstanceGpu));
                for (size_t i = cn; i < active_inst_count; i++) {
                    pdst[i].prev_pos_yaw = instances[i].pos_yaw;
                    pdst[i].prev_scale_pad = instances[i].scale_mesh;
                    pdst[i].prev_scale_pad[3] = fminf(instances[i].metal_emit_flash[3], 0.0f);
                }
            } else if (g_dx_auto_prev_count == active_inst_count && active_inst_count <= 4096u) {
                memcpy(pdst, g_dx_auto_prev_insts, active_inst_count * sizeof(NanitePrevInstanceGpu));
            } else {
                for (size_t i = 0; i < active_inst_count; i++) {
                    pdst[i].prev_pos_yaw = instances[i].pos_yaw;
                    pdst[i].prev_scale_pad = instances[i].scale_mesh;
                    pdst[i].prev_scale_pad[3] = fminf(instances[i].metal_emit_flash[3], 0.0f);
                }
            }
            size_t snap_n = active_inst_count > 4096u ? 4096u : active_inst_count;
            for (size_t i = 0; i < snap_n; i++) {
                g_dx_auto_prev_insts[i].prev_pos_yaw = instances[i].pos_yaw;
                g_dx_auto_prev_insts[i].prev_scale_pad = instances[i].scale_mesh;
                g_dx_auto_prev_insts[i].prev_scale_pad[3] = fminf(instances[i].metal_emit_flash[3], 0.0f);
            }
            g_dx_auto_prev_count = snap_n;
        }
        ID3D12Resource_Unmap(nanite_prev_inst_up, 0, NULL);
    }

    // DXR 1.2 Hardware BLAS + TLAS Buffers & Instance Descriptors (ONLY when want_hw_rt; WARP skips completely!)
    if (want_hw_rt) {
        rt_inst_buf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, active_inst_count * sizeof(DrawInstance), D3D12_RESOURCE_STATE_GENERIC_READ);
        rt_meshes_buf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, (uint64_t)mesh_count * sizeof(MeshDescriptorGpu), D3D12_RESOURCE_STATE_GENERIC_READ);
        if (!rt_inst_buf || !rt_meshes_buf
         || dx12_upload_buf(rt_inst_buf, instances, active_inst_count * sizeof(DrawInstance)) != 0
         || dx12_upload_buf(rt_meshes_buf, meshes_ptr, (size_t)mesh_count * sizeof(MeshDescriptorGpu)) != 0) {
            rc = -21; goto cleanup;
        }
        D3D12_GPU_VIRTUAL_ADDRESS vb_va0 = ID3D12Resource_GetGPUVirtualAddress(vbuf);
        D3D12_GPU_VIRTUAL_ADDRESS ib_va0 = ID3D12Resource_GetGPUVirtualAddress(ibuf);
        for (uint32_t m = 0; m < mesh_count; m++) {
            if (meshes_ptr[m].index_count < 3u || v_count == 0u) continue;
            D3D12_RAYTRACING_GEOMETRY_DESC gd;
            memset(&gd, 0, sizeof(gd));
            gd.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
            gd.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
            gd.Triangles.IndexFormat = DXGI_FORMAT_R32_UINT;
            gd.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
            gd.Triangles.IndexCount = meshes_ptr[m].index_count;
            gd.Triangles.VertexCount = (UINT)v_count;
            gd.Triangles.IndexBuffer = ib_va0 + (D3D12_GPU_VIRTUAL_ADDRESS)meshes_ptr[m].first_index * sizeof(uint32_t);
            gd.Triangles.VertexBuffer.StartAddress = vb_va0;
            gd.Triangles.VertexBuffer.StrideInBytes = sizeof(VertexGpu);

            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS bi;
            memset(&bi, 0, sizeof(bi));
            bi.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
            bi.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
            bi.NumDescs = 1u;
            bi.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
            bi.pGeometryDescs = &gd;

            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO pbi;
            memset(&pbi, 0, sizeof(pbi));
            ID3D12Device5_GetRaytracingAccelerationStructurePrebuildInfo(rt->dev5, &bi, &pbi);
            uint64_t rsz = (pbi.ResultDataMaxSizeInBytes + 255ull) & ~255ull;
            uint64_t ssz = (pbi.ScratchDataSizeInBytes + 255ull) & ~255ull;
            if (rsz < 256ull) rsz = 256ull;
            if (ssz < 256ull) ssz = 256ull;
            rt_blas_buf[m] = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, rsz, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
            rt_blas_scratch[m] = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, ssz, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            if (!rt_blas_buf[m] || !rt_blas_scratch[m]) { rc = -21; goto cleanup; }
            rt_blas_count++;
        }

        uint32_t *map_cpu = (uint32_t *)malloc(active_inst_count * sizeof(uint32_t));
        D3D12_RAYTRACING_INSTANCE_DESC *descs_cpu = (D3D12_RAYTRACING_INSTANCE_DESC *)malloc(active_inst_count * sizeof(D3D12_RAYTRACING_INSTANCE_DESC));
        if (!map_cpu || !descs_cpu) { free(map_cpu); free(descs_cpu); rc = -21; goto cleanup; }
        for (size_t i = 0; i < active_inst_count; i++) {
            int mk = (int)lroundf(instances[i].scale_mesh[3]);
            if (mk < 0 || (uint32_t)mk >= mesh_count) mk = 0;
            if (!rt_blas_buf[mk]) continue;
            PoraTurn turn = pora_turn(instances[i].pos_yaw[3], instances[i].metal_emit_flash[3]);
            float sx = instances[i].scale_mesh[0], sy_s = instances[i].scale_mesh[1], sz = instances[i].scale_mesh[2];
            uint32_t ti = rt_tlas_instances;
            map_cpu[ti] = (uint32_t)i;
            D3D12_RAYTRACING_INSTANCE_DESC d;
            memset(&d, 0, sizeof(d));
            for (int r = 0; r < 3; r++) {
                d.Transform[r][0] = sx * turn.x[r]; d.Transform[r][1] = sy_s * turn.y[r]; d.Transform[r][2] = sz * turn.z[r]; d.Transform[r][3] = instances[i].pos_yaw[r];
            }
            d.InstanceID = ti & 0xFFFFFFu;
            d.InstanceMask = (mk == 3 || mk == 11 || mk == 25 || mk == 26) ? 0x01u : 0x03u;
            d.InstanceContributionToHitGroupIndex = 0u;
            d.Flags = D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE;
            d.AccelerationStructure = ID3D12Resource_GetGPUVirtualAddress(rt_blas_buf[mk]);
            descs_cpu[ti] = d;
            rt_tlas_instances++;
        }

        if (rt_tlas_instances > 0u) {
            tlas_inst_map_buf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, (uint64_t)rt_tlas_instances * sizeof(uint32_t), D3D12_RESOURCE_STATE_GENERIC_READ);
            tlas_inst_desc_buf = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, (uint64_t)rt_tlas_instances * sizeof(D3D12_RAYTRACING_INSTANCE_DESC), D3D12_RESOURCE_STATE_GENERIC_READ);
            if (!tlas_inst_map_buf || !tlas_inst_desc_buf
             || dx12_upload_buf(tlas_inst_map_buf, map_cpu, (size_t)rt_tlas_instances * sizeof(uint32_t)) != 0
             || dx12_upload_buf(tlas_inst_desc_buf, descs_cpu, (size_t)rt_tlas_instances * sizeof(D3D12_RAYTRACING_INSTANCE_DESC)) != 0) {
                free(map_cpu); free(descs_cpu);
                rc = -21; goto cleanup;
            }
            free(map_cpu); free(descs_cpu);

            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS ti;
            memset(&ti, 0, sizeof(ti));
            ti.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
            ti.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
            ti.NumDescs = rt_tlas_instances;
            ti.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
            ti.InstanceDescs = ID3D12Resource_GetGPUVirtualAddress(tlas_inst_desc_buf);

            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO tpbi;
            memset(&tpbi, 0, sizeof(tpbi));
            ID3D12Device5_GetRaytracingAccelerationStructurePrebuildInfo(rt->dev5, &ti, &tpbi);
            uint64_t trsz = (tpbi.ResultDataMaxSizeInBytes + 255ull) & ~255ull;
            uint64_t tssz = (tpbi.ScratchDataSizeInBytes + 255ull) & ~255ull;
            if (trsz < 256ull) trsz = 256ull;
            if (tssz < 256ull) tssz = 256ull;
            rt_tlas_buf = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, trsz, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
            rt_tlas_scratch = dx12_create_buffer_ex(dev, D3D12_HEAP_TYPE_DEFAULT, tssz, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            if (!rt_tlas_buf || !rt_tlas_scratch) { rc = -21; goto cleanup; }
        } else {
            free(map_cpu); free(descs_cpu);
            want_hw_rt = 0;
            rt_blas_count = 0u;
            rt_mode = PORA_DX_RT_MODE_SW_SDF;
            render_flags &= ~PORA_DX_FLAG_HW_RT_ACTIVE;
            u_gpu.svt_params[3] = (float)render_flags;
            if (dx12_upload_buf(cbuf, &u_gpu, sizeof(FrameUniforms)) != 0) { rc = -21; goto cleanup; }
        }
    }

    // Textures (all checked!)
    DXGI_FORMAT primary_fmt = run_full_wave4 ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM;
    D3D12_CLEAR_VALUE cv_c;
    memset(&cv_c, 0, sizeof(cv_c));
    cv_c.Format = primary_fmt;
    cv_c.Color[0] = 0.02f; cv_c.Color[1] = 0.03f; cv_c.Color[2] = 0.06f; cv_c.Color[3] = 0.0f;
    D3D12_CLEAR_VALUE cv_d;
    memset(&cv_d, 0, sizeof(cv_d));
    cv_d.Format = DXGI_FORMAT_D32_FLOAT; cv_d.DepthStencil.Depth = 1.0f;

    if (!is_esports) {
        msaa_rt = dx12_create_tex2d(dev, width, height, primary_fmt, 4, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, &cv_c);
        D3D12_RESOURCE_FLAGS res_fl = (run_full_wave5 ? D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET : D3D12_RESOURCE_FLAG_NONE)
            | (use_nanite ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE);
        D3D12_RESOURCE_STATES res_st = use_nanite ? D3D12_RESOURCE_STATE_COMMON : D3D12_RESOURCE_STATE_RESOLVE_DEST;
        res_rt = dx12_create_tex2d(dev, width, height, primary_fmt, 1, res_fl, res_st, NULL);
    } else {
        res_rt = dx12_create_tex2d(dev, width, height, primary_fmt, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, &cv_c);
    }
    fb_tex = dx12_create_tex2d(dev, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, 1, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, NULL);
    fb_normal_tex = dx12_create_tex2d(dev, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, 1, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, NULL);
    fb_rt_tex = dx12_create_tex2d(dev, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, 1, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, NULL);
    depth_rt = dx12_create_tex2d(dev, width, height, DXGI_FORMAT_D32_FLOAT, is_esports ? 1u : 4u, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_DEPTH_WRITE, &cv_d);
    vsm_rt = dx12_create_tex2d(dev, vsm_dim, vsm_dim, DXGI_FORMAT_R32_TYPELESS, 1, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_DEPTH_WRITE, &cv_d);
    if ((!is_esports && !msaa_rt) || !res_rt || !fb_tex || !fb_normal_tex || !fb_rt_tex || !depth_rt || !vsm_rt) { rc = -22; goto cleanup; }

    if (run_full_wave4) {
        D3D12_CLEAR_VALUE cv_ldr;
        memset(&cv_ldr, 0, sizeof(cv_ldr));
        cv_ldr.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        D3D12_RESOURCE_STATES srv_all_init = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        final_rt = dx12_create_tex2d(dev, width, height, DXGI_FORMAT_R8G8B8A8_UNORM, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, &cv_ldr);
        scene_depth_rt = dx12_create_tex2d(dev, width, height, DXGI_FORMAT_R32_TYPELESS, 1, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_DEPTH_WRITE, &cv_d);
        gi_ao_raw_rt = dx12_create_tex2d(dev, hw, hh, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, NULL);
        gi_ao_merged_rt = dx12_create_tex2d(dev, hw, hh, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, NULL);
        rt_shadow_refl_rt = dx12_create_tex2d(dev, hw, hh, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, NULL);
        ssr_rt = dx12_create_tex2d(dev, hw, hh, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, srv_all_init, NULL);
        if (!final_rt || !scene_depth_rt || !gi_ao_raw_rt || !gi_ao_merged_rt || !rt_shadow_refl_rt || !ssr_rt) { rc = -22; goto cleanup; }

        uint32_t mw = hw, mh = hh;
        for (uint32_t m = 0; m < PORA_DX_BLOOM_MIPS; m++) {
            bloom_w[m] = mw; bloom_h[m] = mh;
            bloom_down_rt[m] = dx12_create_tex2d(dev, mw, mh, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, srv_all_init, NULL);
            if (!bloom_down_rt[m]) { rc = -22; goto cleanup; }
            if (m < PORA_DX_BLOOM_MIPS - 1u) {
                bloom_up_rt[m] = dx12_create_tex2d(dev, mw, mh, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, srv_all_init, NULL);
                if (!bloom_up_rt[m]) { rc = -22; goto cleanup; }
            }
            mw = (mw > 1u) ? (mw / 2u) : 1u;
            mh = (mh > 1u) ? (mh / 2u) : 1u;
        }
    }
    if (use_nanite) {
        D3D12_CLEAR_VALUE cv_vis;
        memset(&cv_vis, 0, sizeof(cv_vis));
        cv_vis.Format = DXGI_FORMAT_R32_UINT;
        nanite_hw_vis_rt = dx12_create_tex2d(dev, width, height, DXGI_FORMAT_R32_UINT, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, &cv_vis);
        nanite_hw_depth_rt = dx12_create_tex2d(dev, width, height, DXGI_FORMAT_R32_TYPELESS, 1, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_DEPTH_WRITE, &cv_d);
        nanite_merged_vis_rt = dx12_create_tex2d(dev, width, height, DXGI_FORMAT_R32_UINT, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, NULL);
        nanite_merged_depth_rt = dx12_create_tex2d(dev, width, height, DXGI_FORMAT_R32_FLOAT, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, NULL);
        nanite_hdr_raw_rt = dx12_create_tex2d(dev, width, height, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, NULL);
        nanite_motion_rt = dx12_create_tex2d(dev, width, height, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, NULL);
        if (!nanite_hw_vis_rt || !nanite_hw_depth_rt || !nanite_merged_vis_rt
         || !nanite_merged_depth_rt || !nanite_hdr_raw_rt || !nanite_motion_rt) {
            rc = -22; goto cleanup;
        }
    }

    UINT svt_a_pitch = 0, svt_i_pitch = 0, svt_n_pitch = 0;
    if (has_svt) {
        svt_a_pitch = ((g_dx_svt.atlas_w * 4u) + 255u) & ~255u;
        svt_i_pitch = ((g_dx_svt.ind_w * 4u) + 255u) & ~255u;
        svt_atlas_tex = dx12_create_tex2d(dev, g_dx_svt.atlas_w, g_dx_svt.atlas_h, DXGI_FORMAT_R8G8B8A8_UNORM, 1, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, NULL);
        svt_ind_tex = dx12_create_tex2d(dev, g_dx_svt.ind_w, g_dx_svt.ind_h, DXGI_FORMAT_R8G8B8A8_UNORM, 1, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, NULL);
        svt_atlas_up = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, (uint64_t)svt_a_pitch * g_dx_svt.atlas_h, D3D12_RESOURCE_STATE_GENERIC_READ);
        svt_ind_up = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, (uint64_t)svt_i_pitch * g_dx_svt.ind_h, D3D12_RESOURCE_STATE_GENERIC_READ);
        if (!svt_atlas_tex || !svt_ind_tex || !svt_atlas_up || !svt_ind_up) { rc = -22; goto cleanup; }
        void *ptr = NULL;
        if (FAILED(ID3D12Resource_Map(svt_atlas_up, 0, NULL, &ptr)) || !ptr) { rc = -21; goto cleanup; }
        for (uint32_t y = 0; y < g_dx_svt.atlas_h; y++) {
            memcpy((uint8_t *)ptr + (size_t)y * svt_a_pitch, g_dx_svt.atlas_rgba + (size_t)y * g_dx_svt.atlas_w * 4u, (size_t)g_dx_svt.atlas_w * 4u);
        }
        ID3D12Resource_Unmap(svt_atlas_up, 0, NULL);
        if (FAILED(ID3D12Resource_Map(svt_ind_up, 0, NULL, &ptr)) || !ptr) { rc = -21; goto cleanup; }
        for (uint32_t y = 0; y < g_dx_svt.ind_h; y++) {
            memcpy((uint8_t *)ptr + (size_t)y * svt_i_pitch, g_dx_svt.ind_rgba + (size_t)y * g_dx_svt.ind_w * 4u, (size_t)g_dx_svt.ind_w * 4u);
        }
        ID3D12Resource_Unmap(svt_ind_up, 0, NULL);
    }
    if (has_svt_normal) {
        svt_n_pitch = ((g_dx_svt.normal_w * 4u) + 255u) & ~255u;
        svt_normal_tex = dx12_create_tex2d(dev, g_dx_svt.normal_w, g_dx_svt.normal_h, DXGI_FORMAT_R8G8B8A8_UNORM, 1, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, NULL);
        svt_normal_up = dx12_create_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, (uint64_t)svt_n_pitch * g_dx_svt.normal_h, D3D12_RESOURCE_STATE_GENERIC_READ);
        if (!svt_normal_tex || !svt_normal_up) { rc = -22; goto cleanup; }
        void *ptr = NULL;
        if (FAILED(ID3D12Resource_Map(svt_normal_up, 0, NULL, &ptr)) || !ptr) { rc = -21; goto cleanup; }
        for (uint32_t y = 0; y < g_dx_svt.normal_h; y++) {
            memcpy((uint8_t *)ptr + (size_t)y * svt_n_pitch, g_dx_svt.normal_rgba + (size_t)y * g_dx_svt.normal_w * 4u, (size_t)g_dx_svt.normal_w * 4u);
        }
        ID3D12Resource_Unmap(svt_normal_up, 0, NULL);
    }

    // Descriptor Heaps (RTV, DSV, CBV/SRV/UAV)
    const UINT idx_pbr_ps     = mesh_count;
    const UINT idx_skin_vs    = idx_pbr_ps + 8u;
    const UINT idx_mega_cull  = idx_skin_vs + 2u;
    const UINT idx_restir_a   = idx_mega_cull + 8u;
    const UINT idx_restir_b   = idx_restir_a + 8u;
    const UINT idx_hiz        = idx_restir_b + 8u;
    const UINT idx_vsm_fb     = idx_hiz + 3u;
    const UINT idx_rc_gtao    = idx_vsm_fb + 2u;
    const UINT idx_rc_merge   = idx_rc_gtao + 4u;
    const UINT idx_rt_sdf     = idx_rc_merge + 4u;
    const UINT idx_ssr        = idx_rt_sdf + 5u;
    const UINT idx_bloom_down = idx_ssr + 4u;
    const UINT idx_bloom_up   = idx_bloom_down + PORA_DX_BLOOM_MIPS * 4u;
    const UINT idx_post_gfx   = idx_bloom_up + (PORA_DX_BLOOM_MIPS - 1u) * 4u;
    const UINT idx_part_sim   = idx_post_gfx + 5u;
    const UINT idx_part_gfx   = idx_part_sim + 3u;
    const UINT idx_rt_hw      = idx_part_gfx + 2u;
    const UINT idx_ncull      = idx_rt_hw + (want_hw_rt ? 10u : 0u);
    const UINT idx_pcg        = idx_ncull + 7u;
    const UINT idx_nskin      = idx_pcg + 3u;
    const UINT idx_nhw        = idx_nskin + 7u;
    const UINT idx_nsw        = idx_nhw + 6u;
    const UINT idx_nmerge     = idx_nsw + 8u;
    const UINT idx_nshade     = idx_nmerge + 6u;
    const UINT idx_ntsr       = idx_nshade + 14u;
    const UINT total_srvs     = run_full_wave4 ? (use_nanite ? (idx_ntsr + 5u) : idx_ncull) : (idx_skin_vs + 2u);

    {
        D3D12_DESCRIPTOR_HEAP_DESC hd;
        memset(&hd, 0, sizeof(hd));
        hd.NumDescriptors = use_nanite ? 5u : (run_full_wave5 ? 3u : (run_full_wave4 ? 2u : 1u)); hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
        if (FAILED(ID3D12Device_CreateDescriptorHeap(dev, &hd, &IID_ID3D12DescriptorHeap, (void **)&rtv_heap)) || !rtv_heap) { rc = -23; goto cleanup; }

        hd.NumDescriptors = use_nanite ? 4u : (run_full_wave4 ? 3u : 2u); hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
        if (FAILED(ID3D12Device_CreateDescriptorHeap(dev, &hd, &IID_ID3D12DescriptorHeap, (void **)&dsv_heap)) || !dsv_heap) { rc = -23; goto cleanup; }

        hd.NumDescriptors = total_srvs;
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(ID3D12Device_CreateDescriptorHeap(dev, &hd, &IID_ID3D12DescriptorHeap, (void **)&srv_heap)) || !srv_heap) { rc = -23; goto cleanup; }
    }

    UINT rtv_inc = ID3D12Device_GetDescriptorHandleIncrementSize(dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    UINT dsv_inc = ID3D12Device_GetDescriptorHandleIncrementSize(dev, D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    UINT srv_inc = ID3D12Device_GetDescriptorHandleIncrementSize(dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    D3D12_CPU_DESCRIPTOR_HANDLE rtv_h, dsv_h, srv_cpu;
    ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(rtv_heap, &rtv_h);
    ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(dsv_heap, &dsv_h);
    ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(srv_heap, &srv_cpu);

    ID3D12Device_CreateRenderTargetView(dev, is_esports ? res_rt : msaa_rt, NULL, rtv_h);
    D3D12_CPU_DESCRIPTOR_HANDLE final_rtv_h = { rtv_h.ptr + rtv_inc };
    D3D12_CPU_DESCRIPTOR_HANDLE res_rtv_h = { rtv_h.ptr + (SIZE_T)2u * rtv_inc };
    D3D12_CPU_DESCRIPTOR_HANDLE nanite_hw_vis_rtv_h = { rtv_h.ptr + (SIZE_T)3u * rtv_inc };
    D3D12_CPU_DESCRIPTOR_HANDLE nanite_hdr_raw_rtv_h = { rtv_h.ptr + (SIZE_T)4u * rtv_inc };
    if (run_full_wave4) ID3D12Device_CreateRenderTargetView(dev, final_rt, NULL, final_rtv_h);
    if (run_full_wave5) ID3D12Device_CreateRenderTargetView(dev, res_rt, NULL, res_rtv_h);
    if (use_nanite) {
        ID3D12Device_CreateRenderTargetView(dev, nanite_hw_vis_rt, NULL, nanite_hw_vis_rtv_h);
        ID3D12Device_CreateRenderTargetView(dev, nanite_hdr_raw_rt, NULL, nanite_hdr_raw_rtv_h);
    }

    ID3D12Device_CreateDepthStencilView(dev, depth_rt, NULL, dsv_h);
    D3D12_CPU_DESCRIPTOR_HANDLE vsm_dsv_h = { dsv_h.ptr + dsv_inc };
    D3D12_CPU_DESCRIPTOR_HANDLE scene_dsv_h = { dsv_h.ptr + (SIZE_T)2u * dsv_inc };
    D3D12_CPU_DESCRIPTOR_HANDLE nanite_hw_dsv_h = { dsv_h.ptr + (SIZE_T)3u * dsv_inc };
    D3D12_DEPTH_STENCIL_VIEW_DESC vdsd;
    memset(&vdsd, 0, sizeof(vdsd));
    vdsd.Format = DXGI_FORMAT_D32_FLOAT; vdsd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
    ID3D12Device_CreateDepthStencilView(dev, vsm_rt, &vdsd, vsm_dsv_h);
    if (run_full_wave4) ID3D12Device_CreateDepthStencilView(dev, scene_depth_rt, &vdsd, scene_dsv_h);
    if (use_nanite) ID3D12Device_CreateDepthStencilView(dev, nanite_hw_depth_rt, &vdsd, nanite_hw_dsv_h);

    // Populate SRV/UAV descriptors
    for (uint32_t m = 0; m < mesh_count; m++) {
        D3D12_CPU_DESCRIPTOR_HANDLE h = { srv_cpu.ptr + (SIZE_T)m * srv_inc };
        dx12_srv_buf(dev, inst_buf, (UINT)(counts[m] > 0 ? offsets[m] : 0u), (UINT)(counts[m] > 0 ? counts[m] : 1u), sizeof(DrawInstance), h);
    }
    // Primary PS table (idx_pbr_ps + 0..7): t2 lights, t3 vsm, t5 gi_ao, t6 svt, t7 svt_ind, t8 restir, t9 svt_normal, t10 rt_shadow_refl
    {
        dx12_srv_buf(dev, light_buf, 0, (UINT)(clamped_lights > 0 ? clamped_lights : 1u), sizeof(PointLightGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_pbr_ps + 0u) * srv_inc });
        dx12_srv_tex2d(dev, vsm_rt, DXGI_FORMAT_R32_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_pbr_ps + 1u) * srv_inc });
        dx12_srv_tex2d(dev, run_full_wave4 ? gi_ao_merged_rt : fb_tex, run_full_wave4 ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_pbr_ps + 2u) * srv_inc });
        dx12_srv_tex2d(dev, has_svt ? svt_atlas_tex : fb_tex, DXGI_FORMAT_R8G8B8A8_UNORM, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_pbr_ps + 3u) * srv_inc });
        dx12_srv_tex2d(dev, has_svt ? svt_ind_tex : fb_tex, DXGI_FORMAT_R8G8B8A8_UNORM, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_pbr_ps + 4u) * srv_inc });
        dx12_srv_buf(dev, run_full_wave4 ? restir_buf : restir_prev_buf, 0, PORA_DX_RESTIR_TILES, sizeof(PoraDxLightReservoirGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_pbr_ps + 5u) * srv_inc });
        dx12_srv_tex2d(dev, (!is_esports && has_svt_normal) ? svt_normal_tex : fb_normal_tex, DXGI_FORMAT_R8G8B8A8_UNORM, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_pbr_ps + 6u) * srv_inc });
        dx12_srv_tex2d(dev, (run_full_wave4 && rt_mode != PORA_DX_RT_MODE_OFF) ? rt_shadow_refl_rt : fb_rt_tex, (run_full_wave4 && rt_mode != PORA_DX_RT_MODE_OFF) ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_pbr_ps + 7u) * srv_inc });
    }
    // VS Skinning table (idx_skin_vs + 0..1): t11 skin_weights, t12 bone_palettes
    {
        dx12_srv_buf(dev, skin_weights_buf, 0, (UINT)skin_w_elems, sizeof(SkinWeightGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_skin_vs + 0u) * srv_inc });
        dx12_srv_buf(dev, bone_palettes_buf, 0, PORA_DX_MAX_SKIN_BONES, sizeof(BoneMatGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_skin_vs + 1u) * srv_inc });
    }
    if (run_full_wave4) {
        UINT c_elems = (UINT)(cull_c_count > 0 ? cull_c_count : 1u);
        UINT l_elems = (UINT)(clamped_lights > 0 ? clamped_lights : 1u);
        // idx_mega_cull: t2 clusters, t3 hiz_max, t6 lights, t7 restir_prev, u4 out_cmds, u5 counter, u8 restir_tmp, u9 cloth
        dx12_srv_buf(dev, cluster_buf, 0, c_elems, sizeof(MeshletClusterGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_mega_cull + 0u) * srv_inc });
        dx12_srv_buf(dev, hiz_max_buf, 0, PORA_DX_RESTIR_TILES, sizeof(float), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_mega_cull + 1u) * srv_inc });
        dx12_srv_buf(dev, light_buf, 0, l_elems, sizeof(PointLightGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_mega_cull + 2u) * srv_inc });
        dx12_srv_buf(dev, restir_prev_buf, 0, PORA_DX_RESTIR_TILES, sizeof(PoraDxLightReservoirGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_mega_cull + 3u) * srv_inc });
        dx12_uav_buf(dev, out_cmds_buf, c_elems, sizeof(PoraDxIndirectClusterCmd), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_mega_cull + 4u) * srv_inc });
        dx12_uav_buf(dev, counter_buf, 4u, sizeof(uint32_t), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_mega_cull + 5u) * srv_inc });
        dx12_uav_buf(dev, restir_tmp_buf, PORA_DX_RESTIR_TILES, sizeof(PoraDxLightReservoirGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_mega_cull + 6u) * srv_inc });
        dx12_uav_buf(dev, cloth_buf, PORA_DX_GPU_CLOTH_VERTS, sizeof(PoraDxClothParticleGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_mega_cull + 7u) * srv_inc });

        // idx_restir_a: t2 clusters, t3 tile_depth, t6 lights, t7 restir_prev, u4 out_cmds, u5 counter, u8 restir_tmp, u9 cloth
        dx12_srv_buf(dev, cluster_buf, 0, c_elems, sizeof(MeshletClusterGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_restir_a + 0u) * srv_inc });
        dx12_srv_buf(dev, tile_depth_buf, 0, PORA_DX_RESTIR_TILES, sizeof(float), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_restir_a + 1u) * srv_inc });
        dx12_srv_buf(dev, light_buf, 0, l_elems, sizeof(PointLightGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_restir_a + 2u) * srv_inc });
        dx12_srv_buf(dev, restir_prev_buf, 0, PORA_DX_RESTIR_TILES, sizeof(PoraDxLightReservoirGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_restir_a + 3u) * srv_inc });
        dx12_uav_buf(dev, out_cmds_buf, c_elems, sizeof(PoraDxIndirectClusterCmd), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_restir_a + 4u) * srv_inc });
        dx12_uav_buf(dev, counter_buf, 4u, sizeof(uint32_t), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_restir_a + 5u) * srv_inc });
        dx12_uav_buf(dev, restir_tmp_buf, PORA_DX_RESTIR_TILES, sizeof(PoraDxLightReservoirGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_restir_a + 6u) * srv_inc });
        dx12_uav_buf(dev, cloth_buf, PORA_DX_GPU_CLOTH_VERTS, sizeof(PoraDxClothParticleGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_restir_a + 7u) * srv_inc });

        // idx_restir_b: t2 clusters, t3 tile_depth, t6 lights, t7 restir_tmp, u4 out_cmds, u5 counter, u8 restir_buf, u9 cloth
        dx12_srv_buf(dev, cluster_buf, 0, c_elems, sizeof(MeshletClusterGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_restir_b + 0u) * srv_inc });
        dx12_srv_buf(dev, tile_depth_buf, 0, PORA_DX_RESTIR_TILES, sizeof(float), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_restir_b + 1u) * srv_inc });
        dx12_srv_buf(dev, light_buf, 0, l_elems, sizeof(PointLightGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_restir_b + 2u) * srv_inc });
        dx12_srv_buf(dev, restir_tmp_buf, 0, PORA_DX_RESTIR_TILES, sizeof(PoraDxLightReservoirGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_restir_b + 3u) * srv_inc });
        dx12_uav_buf(dev, out_cmds_buf, c_elems, sizeof(PoraDxIndirectClusterCmd), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_restir_b + 4u) * srv_inc });
        dx12_uav_buf(dev, counter_buf, 4u, sizeof(uint32_t), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_restir_b + 5u) * srv_inc });
        dx12_uav_buf(dev, restir_buf, PORA_DX_RESTIR_TILES, sizeof(PoraDxLightReservoirGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_restir_b + 6u) * srv_inc });
        dx12_uav_buf(dev, cloth_buf, PORA_DX_GPU_CLOTH_VERTS, sizeof(PoraDxClothParticleGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_restir_b + 7u) * srv_inc });

        ID3D12Resource *active_depth_rt = use_nanite ? nanite_merged_depth_rt : scene_depth_rt;

        // idx_hiz: t1 active_depth, u2 hiz_max, u3 tile_depth
        dx12_srv_tex2d(dev, active_depth_rt, DXGI_FORMAT_R32_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_hiz + 0u) * srv_inc });
        dx12_uav_buf(dev, hiz_max_buf, PORA_DX_RESTIR_TILES, sizeof(float), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_hiz + 1u) * srv_inc });
        dx12_uav_buf(dev, tile_depth_buf, PORA_DX_RESTIR_TILES, sizeof(float), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_hiz + 2u) * srv_inc });

        // idx_vsm_fb: t3 active_depth, u4 vsm_flags
        dx12_srv_tex2d(dev, active_depth_rt, DXGI_FORMAT_R32_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_vsm_fb + 0u) * srv_inc });
        dx12_uav_buf(dev, vsm_flags_buf, PORA_DX_VSM_PAGES, sizeof(uint32_t), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_vsm_fb + 1u) * srv_inc });

        // idx_rc_gtao: t1 active_depth, t2 fb_tex, t3 lights, u4 gi_ao_raw
        dx12_srv_tex2d(dev, active_depth_rt, DXGI_FORMAT_R32_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rc_gtao + 0u) * srv_inc });
        dx12_srv_tex2d(dev, fb_tex, DXGI_FORMAT_R8G8B8A8_UNORM, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rc_gtao + 1u) * srv_inc });
        dx12_srv_buf(dev, light_buf, 0, l_elems, sizeof(PointLightGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rc_gtao + 2u) * srv_inc });
        dx12_uav_tex2d(dev, gi_ao_raw_rt, DXGI_FORMAT_R16G16B16A16_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rc_gtao + 3u) * srv_inc });

        // idx_rc_merge: t1 active_depth, t2 gi_ao_raw, t3 lights, u4 gi_ao_merged
        dx12_srv_tex2d(dev, active_depth_rt, DXGI_FORMAT_R32_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rc_merge + 0u) * srv_inc });
        dx12_srv_tex2d(dev, gi_ao_raw_rt, DXGI_FORMAT_R16G16B16A16_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rc_merge + 1u) * srv_inc });
        dx12_srv_buf(dev, light_buf, 0, l_elems, sizeof(PointLightGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rc_merge + 2u) * srv_inc });
        dx12_uav_tex2d(dev, gi_ao_merged_rt, DXGI_FORMAT_R16G16B16A16_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rc_merge + 3u) * srv_inc });

        // idx_rt_sdf: t1 active_depth, t2 fb_tex, t3 sdf_occluders, t4 lights, u5 rt_shadow_refl_rt
        dx12_srv_tex2d(dev, active_depth_rt, DXGI_FORMAT_R32_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rt_sdf + 0u) * srv_inc });
        dx12_srv_tex2d(dev, fb_tex, DXGI_FORMAT_R8G8B8A8_UNORM, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rt_sdf + 1u) * srv_inc });
        dx12_srv_buf(dev, sdf_occluders_buf, 0, PORA_DX_MAX_SDF_OCCLUDERS, sizeof(SdfOccluderGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rt_sdf + 2u) * srv_inc });
        dx12_srv_buf(dev, light_buf, 0, l_elems, sizeof(PointLightGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rt_sdf + 3u) * srv_inc });
        dx12_uav_tex2d(dev, rt_shadow_refl_rt, DXGI_FORMAT_R16G16B16A16_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rt_sdf + 4u) * srv_inc });

        // idx_ssr: t1 res_rt, t2 active_depth, t3 fb_tex, u6 ssr_rt
        dx12_srv_tex2d(dev, res_rt, DXGI_FORMAT_R16G16B16A16_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_ssr + 0u) * srv_inc });
        dx12_srv_tex2d(dev, active_depth_rt, DXGI_FORMAT_R32_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_ssr + 1u) * srv_inc });
        dx12_srv_tex2d(dev, fb_tex, DXGI_FORMAT_R8G8B8A8_UNORM, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_ssr + 2u) * srv_inc });
        dx12_uav_tex2d(dev, ssr_rt, DXGI_FORMAT_R16G16B16A16_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_ssr + 3u) * srv_inc });

        // idx_bloom_down[0..4]: t1 src, t2 active_depth, t3 fb_tex, u6 bloom_down[m]
        for (uint32_t m = 0; m < PORA_DX_BLOOM_MIPS; m++) {
            UINT base = idx_bloom_down + m * 4u;
            dx12_srv_tex2d(dev, (m == 0u) ? res_rt : bloom_down_rt[m - 1u], DXGI_FORMAT_R16G16B16A16_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(base + 0u) * srv_inc });
            dx12_srv_tex2d(dev, active_depth_rt, DXGI_FORMAT_R32_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(base + 1u) * srv_inc });
            dx12_srv_tex2d(dev, fb_tex, DXGI_FORMAT_R8G8B8A8_UNORM, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(base + 2u) * srv_inc });
            dx12_uav_tex2d(dev, bloom_down_rt[m], DXGI_FORMAT_R16G16B16A16_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(base + 3u) * srv_inc });
        }
        // idx_bloom_up[0..3]: t1 bloom_down[m], t2 active_depth, t3 lower, u6 bloom_up[m]
        for (uint32_t m = 0; m < PORA_DX_BLOOM_MIPS - 1u; m++) {
            UINT base = idx_bloom_up + m * 4u;
            ID3D12Resource *lo = (m == PORA_DX_BLOOM_MIPS - 2u) ? bloom_down_rt[m + 1u] : bloom_up_rt[m + 1u];
            dx12_srv_tex2d(dev, bloom_down_rt[m], DXGI_FORMAT_R16G16B16A16_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(base + 0u) * srv_inc });
            dx12_srv_tex2d(dev, active_depth_rt, DXGI_FORMAT_R32_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(base + 1u) * srv_inc });
            dx12_srv_tex2d(dev, lo, DXGI_FORMAT_R16G16B16A16_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(base + 2u) * srv_inc });
            dx12_uav_tex2d(dev, bloom_up_rt[m], DXGI_FORMAT_R16G16B16A16_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(base + 3u) * srv_inc });
        }
        // idx_post_gfx: t1 hdr_res, t2 active_depth, t3 bloom_up[0] (or fb_tex), t5 vsm, t7 ssr_rt (or fb_tex)
        dx12_srv_tex2d(dev, res_rt, DXGI_FORMAT_R16G16B16A16_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_post_gfx + 0u) * srv_inc });
        dx12_srv_tex2d(dev, active_depth_rt, DXGI_FORMAT_R32_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_post_gfx + 1u) * srv_inc });
        dx12_srv_tex2d(dev, (diag_mode <= 0.5f) ? bloom_up_rt[0] : fb_tex, (diag_mode <= 0.5f) ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_post_gfx + 2u) * srv_inc });
        dx12_srv_tex2d(dev, vsm_rt, DXGI_FORMAT_R32_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_post_gfx + 3u) * srv_inc });
        dx12_srv_tex2d(dev, (run_has_ssr && diag_mode <= 0.5f) ? ssr_rt : fb_tex, (run_has_ssr && diag_mode <= 0.5f) ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_post_gfx + 4u) * srv_inc });

        if (run_full_wave5) {
            // idx_part_sim: t2 emitters, u4 particles, u5 alive_counter
            dx12_srv_buf(dev, emitter_buf, 0, PORA_DX_MAX_EMITTERS, sizeof(ParticleEmitterGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_part_sim + 0u) * srv_inc });
            dx12_uav_buf(dev, particles_buf, PORA_DX_MAX_PARTICLES, sizeof(ParticleGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_part_sim + 1u) * srv_inc });
            dx12_uav_buf(dev, particle_alive_buf, 4u, sizeof(uint32_t), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_part_sim + 2u) * srv_inc });
            // idx_part_gfx: +0 = t6 particles_ro (VS), +1 = t3 active_depth (PS)
            dx12_srv_buf(dev, particles_buf, 0, PORA_DX_MAX_PARTICLES, sizeof(ParticleGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_part_gfx + 0u) * srv_inc });
            dx12_srv_tex2d(dev, active_depth_rt, DXGI_FORMAT_R32_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_part_gfx + 1u) * srv_inc });
        }

        if (want_hw_rt && rt_tlas_buf) {
            // idx_rt_hw: +0 t1 active_depth, +1 t2 prev_hdr, +2 t3 tlas, +3 t4 lights,
            //            +4 t6 instances, +5 t7 vertices, +6 t8 indices, +7 t9 meshes, +8 t10 tlas_inst_map, +9 u5 rt_out
            dx12_srv_tex2d(dev, active_depth_rt, DXGI_FORMAT_R32_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rt_hw + 0u) * srv_inc });
            dx12_srv_tex2d(dev, fb_tex, DXGI_FORMAT_R8G8B8A8_UNORM, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rt_hw + 1u) * srv_inc });
            dx12_srv_tlas(dev, ID3D12Resource_GetGPUVirtualAddress(rt_tlas_buf), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rt_hw + 2u) * srv_inc });
            dx12_srv_buf(dev, light_buf, 0, l_elems, sizeof(PointLightGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rt_hw + 3u) * srv_inc });
            dx12_srv_buf(dev, rt_inst_buf, 0, (UINT)active_inst_count, sizeof(DrawInstance), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rt_hw + 4u) * srv_inc });
            dx12_srv_buf(dev, vbuf, 0, (UINT)v_count, sizeof(VertexGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rt_hw + 5u) * srv_inc });
            dx12_srv_buf(dev, ibuf, 0, (UINT)i_count, sizeof(uint32_t), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rt_hw + 6u) * srv_inc });
            dx12_srv_buf(dev, rt_meshes_buf, 0, mesh_count, sizeof(MeshDescriptorGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rt_hw + 7u) * srv_inc });
            dx12_srv_buf(dev, tlas_inst_map_buf, 0, rt_tlas_instances, sizeof(uint32_t), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rt_hw + 8u) * srv_inc });
            dx12_uav_tex2d(dev, rt_shadow_refl_rt, DXGI_FORMAT_R16G16B16A16_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_rt_hw + 9u) * srv_inc });
        }

        if (use_nanite) {
            UINT ni_elems = (UINT)n_inst_cnt;
            UINT ncl_elems = (UINT)g_dx_nanite_cluster_count;
            UINT ntr_elems = (UINT)g_dx_nanite_tri_count;
            UINT sw_px_elems = width * height;
            UINT nb_elems = (UINT)(use_nb_svt ? g_dx_nb_svt_block_count : 1u);
            UINT vb_elems = (UINT)vb_alloc_verts;

            // idx_ncull (7): t2 hiz_depth(fb), t3 instances, t4 meshes, t5 nanite_clusters, u6 vis_tasks, u7 queues, u8 counters
            dx12_srv_tex2d(dev, fb_tex, DXGI_FORMAT_R8G8B8A8_UNORM, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_ncull + 0u) * srv_inc });
            dx12_srv_buf(dev, nanite_inst_buf, 0, ni_elems, sizeof(DrawInstance), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_ncull + 1u) * srv_inc });
            dx12_srv_buf(dev, nanite_meshes_buf, 0, mesh_count, sizeof(MeshDescriptorGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_ncull + 2u) * srv_inc });
            dx12_srv_buf(dev, nanite_clusters_buf, 0, ncl_elems, sizeof(NaniteClusterGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_ncull + 3u) * srv_inc });
            dx12_uav_buf(dev, nanite_vis_tasks_buf, PORA_DX_MAX_NANITE_VIS_CLUSTERS, sizeof(NaniteDrawTaskGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_ncull + 4u) * srv_inc });
            dx12_uav_buf(dev, nanite_queues_buf, PORA_DX_MAX_NANITE_VIS_CLUSTERS * 2u, sizeof(uint32_t), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_ncull + 5u) * srv_inc });
            dx12_uav_buf(dev, nanite_counters_buf, PORA_DX_NANITE_COUNTERS_UINTS, sizeof(uint32_t), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_ncull + 6u) * srv_inc });

            // idx_pcg (3): u1 instances, u2 prev_instances, u3 counters
            dx12_uav_buf(dev, nanite_inst_buf, ni_elems, sizeof(DrawInstance), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_pcg + 0u) * srv_inc });
            dx12_uav_buf(dev, nanite_prev_inst_buf, ni_elems, sizeof(NanitePrevInstanceGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_pcg + 1u) * srv_inc });
            dx12_uav_buf(dev, nanite_counters_buf, PORA_DX_NANITE_COUNTERS_UINTS, sizeof(uint32_t), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_pcg + 2u) * srv_inc });

            // idx_nskin (7): t3 instances, t5 nanite_clusters, t9 skin_weights, t10 bone_palettes, u6 vis_tasks, u8 counters, u11 vertices
            dx12_srv_buf(dev, nanite_inst_buf, 0, ni_elems, sizeof(DrawInstance), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nskin + 0u) * srv_inc });
            dx12_srv_buf(dev, nanite_clusters_buf, 0, ncl_elems, sizeof(NaniteClusterGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nskin + 1u) * srv_inc });
            dx12_srv_buf(dev, skin_weights_buf, 0, (UINT)skin_w_elems, sizeof(SkinWeightGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nskin + 2u) * srv_inc });
            dx12_srv_buf(dev, bone_palettes_buf, 0, PORA_DX_MAX_SKIN_BONES, sizeof(BoneMatGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nskin + 3u) * srv_inc });
            dx12_uav_buf(dev, nanite_vis_tasks_buf, PORA_DX_MAX_NANITE_VIS_CLUSTERS, sizeof(NaniteDrawTaskGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nskin + 4u) * srv_inc });
            dx12_uav_buf(dev, nanite_counters_buf, PORA_DX_NANITE_COUNTERS_UINTS, sizeof(uint32_t), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nskin + 5u) * srv_inc });
            dx12_uav_buf(dev, vbuf, vb_elems, sizeof(VertexGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nskin + 6u) * srv_inc });

            // idx_nhw (6): t1 instances, t2 clusters, t3 vis_tasks, t4 queues, t5 vertices, t6 packed_tris
            dx12_srv_buf(dev, nanite_inst_buf, 0, ni_elems, sizeof(DrawInstance), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nhw + 0u) * srv_inc });
            dx12_srv_buf(dev, nanite_clusters_buf, 0, ncl_elems, sizeof(NaniteClusterGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nhw + 1u) * srv_inc });
            dx12_srv_buf(dev, nanite_vis_tasks_buf, 0, PORA_DX_MAX_NANITE_VIS_CLUSTERS, sizeof(NaniteDrawTaskGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nhw + 2u) * srv_inc });
            dx12_srv_buf(dev, nanite_queues_buf, 0, PORA_DX_MAX_NANITE_VIS_CLUSTERS * 2u, sizeof(uint32_t), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nhw + 3u) * srv_inc });
            dx12_srv_buf(dev, vbuf, 0, vb_elems, sizeof(VertexGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nhw + 4u) * srv_inc });
            dx12_srv_buf(dev, nanite_tris_buf, 0, ntr_elems, sizeof(uint32_t), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nhw + 5u) * srv_inc });

            // idx_nsw (8): t1..t6 + u7 sw_depth, u8 sw_id
            dx12_srv_buf(dev, nanite_inst_buf, 0, ni_elems, sizeof(DrawInstance), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nsw + 0u) * srv_inc });
            dx12_srv_buf(dev, nanite_clusters_buf, 0, ncl_elems, sizeof(NaniteClusterGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nsw + 1u) * srv_inc });
            dx12_srv_buf(dev, nanite_vis_tasks_buf, 0, PORA_DX_MAX_NANITE_VIS_CLUSTERS, sizeof(NaniteDrawTaskGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nsw + 2u) * srv_inc });
            dx12_srv_buf(dev, nanite_queues_buf, 0, PORA_DX_MAX_NANITE_VIS_CLUSTERS * 2u, sizeof(uint32_t), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nsw + 3u) * srv_inc });
            dx12_srv_buf(dev, vbuf, 0, vb_elems, sizeof(VertexGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nsw + 4u) * srv_inc });
            dx12_srv_buf(dev, nanite_tris_buf, 0, ntr_elems, sizeof(uint32_t), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nsw + 5u) * srv_inc });
            dx12_uav_buf(dev, nanite_sw_depth_buf, sw_px_elems, sizeof(uint32_t), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nsw + 6u) * srv_inc });
            dx12_uav_buf(dev, nanite_sw_id_buf, sw_px_elems, sizeof(uint32_t), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nsw + 7u) * srv_inc });

            // idx_nmerge (6): t9 hw_vis, t10 hw_depth, u7 sw_depth, u8 sw_id, u11 merged_vis, u12 merged_depth
            dx12_srv_tex2d(dev, nanite_hw_vis_rt, DXGI_FORMAT_R32_UINT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nmerge + 0u) * srv_inc });
            dx12_srv_tex2d(dev, nanite_hw_depth_rt, DXGI_FORMAT_R32_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nmerge + 1u) * srv_inc });
            dx12_uav_buf(dev, nanite_sw_depth_buf, sw_px_elems, sizeof(uint32_t), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nmerge + 2u) * srv_inc });
            dx12_uav_buf(dev, nanite_sw_id_buf, sw_px_elems, sizeof(uint32_t), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nmerge + 3u) * srv_inc });
            dx12_uav_tex2d(dev, nanite_merged_vis_rt, DXGI_FORMAT_R32_UINT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nmerge + 4u) * srv_inc });
            dx12_uav_tex2d(dev, nanite_merged_depth_rt, DXGI_FORMAT_R32_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nmerge + 5u) * srv_inc });

            // idx_nshade (14): t2 merged_vis, t3 vsm, t4 gi_ao, t5 rt, t6 inst, t7 prev_inst, t8 tasks, t9 cl, t10 verts, t11 tris, t12 nb_blocks, t13 lights, u14 hdr_raw, u15 motion
            dx12_srv_tex2d(dev, nanite_merged_vis_rt, DXGI_FORMAT_R32_UINT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nshade + 0u) * srv_inc });
            dx12_srv_tex2d(dev, vsm_rt, DXGI_FORMAT_R32_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nshade + 1u) * srv_inc });
            dx12_srv_tex2d(dev, gi_ao_merged_rt, DXGI_FORMAT_R16G16B16A16_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nshade + 2u) * srv_inc });
            dx12_srv_tex2d(dev, (rt_mode != PORA_DX_RT_MODE_OFF) ? rt_shadow_refl_rt : fb_rt_tex, (rt_mode != PORA_DX_RT_MODE_OFF) ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nshade + 3u) * srv_inc });
            dx12_srv_buf(dev, nanite_inst_buf, 0, ni_elems, sizeof(DrawInstance), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nshade + 4u) * srv_inc });
            dx12_srv_buf(dev, nanite_prev_inst_buf, 0, ni_elems, sizeof(NanitePrevInstanceGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nshade + 5u) * srv_inc });
            dx12_srv_buf(dev, nanite_vis_tasks_buf, 0, PORA_DX_MAX_NANITE_VIS_CLUSTERS, sizeof(NaniteDrawTaskGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nshade + 6u) * srv_inc });
            dx12_srv_buf(dev, nanite_clusters_buf, 0, ncl_elems, sizeof(NaniteClusterGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nshade + 7u) * srv_inc });
            dx12_srv_buf(dev, vbuf, 0, vb_elems, sizeof(VertexGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nshade + 8u) * srv_inc });
            dx12_srv_buf(dev, nanite_tris_buf, 0, ntr_elems, sizeof(uint32_t), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nshade + 9u) * srv_inc });
            dx12_srv_buf(dev, nb_svt_blocks_buf, 0, nb_elems, sizeof(NbSvtBlockGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nshade + 10u) * srv_inc });
            dx12_srv_buf(dev, light_buf, 0, l_elems, sizeof(PointLightGpu), (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nshade + 11u) * srv_inc });
            dx12_uav_tex2d(dev, nanite_hdr_raw_rt, DXGI_FORMAT_R16G16B16A16_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nshade + 12u) * srv_inc });
            dx12_uav_tex2d(dev, nanite_motion_rt, DXGI_FORMAT_R16G16B16A16_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_nshade + 13u) * srv_inc });

            // idx_ntsr (5): t1 hdr_raw, t2 motion, t3 merged_depth, t4 history(fb 1x1), u6 tsr_out(res_rt)
            dx12_srv_tex2d(dev, nanite_hdr_raw_rt, DXGI_FORMAT_R16G16B16A16_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_ntsr + 0u) * srv_inc });
            dx12_srv_tex2d(dev, nanite_motion_rt, DXGI_FORMAT_R16G16B16A16_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_ntsr + 1u) * srv_inc });
            dx12_srv_tex2d(dev, nanite_merged_depth_rt, DXGI_FORMAT_R32_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_ntsr + 2u) * srv_inc });
            dx12_srv_tex2d(dev, fb_tex, DXGI_FORMAT_R8G8B8A8_UNORM, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_ntsr + 3u) * srv_inc });
            dx12_uav_tex2d(dev, res_rt, DXGI_FORMAT_R16G16B16A16_FLOAT, (D3D12_CPU_DESCRIPTOR_HANDLE){ srv_cpu.ptr + (SIZE_T)(idx_ntsr + 4u) * srv_inc });
        }
    }

    UINT row_pitch = ((width * 4u) + 255u) & ~255u;
    if (out_path != NULL) {
        readback = dx12_create_buffer(dev, D3D12_HEAP_TYPE_READBACK, (uint64_t)row_pitch * height, D3D12_RESOURCE_STATE_COPY_DEST);
        if (!readback) { rc = -24; goto cleanup; }
    }

    if (FAILED(ID3D12Device_CreateCommandAllocator(dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &IID_ID3D12CommandAllocator, (void **)&alloc)) || !alloc) {
        rc = -25; goto cleanup;
    }
    if (FAILED(ID3D12Device_CreateCommandList(dev, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, is_esports ? rt->sky_esports_pso : rt->sky_pso, &IID_ID3D12GraphicsCommandList, (void **)&cl)) || !cl) {
        rc = -25; goto cleanup;
    }
    if (want_hw_rt) {
        if (FAILED(ID3D12GraphicsCommandList_QueryInterface(cl, &IID_ID3D12GraphicsCommandList4, (void **)&cl4)) || !cl4) {
            rc = -25; goto cleanup;
        }
    }

    ID3D12GraphicsCommandList_SetDescriptorHeaps(cl, 1, &srv_heap);
    D3D12_GPU_DESCRIPTOR_HANDLE srv_gpu;
    ID3D12DescriptorHeap_GetGPUDescriptorHandleForHeapStart(srv_heap, &srv_gpu);
    D3D12_GPU_VIRTUAL_ADDRESS cb_va = ID3D12Resource_GetGPUVirtualAddress(cbuf);
    D3D12_VERTEX_BUFFER_VIEW vbv = { ID3D12Resource_GetGPUVirtualAddress(vbuf), (UINT)(v_count * sizeof(VertexGpu)), (UINT)sizeof(VertexGpu) };
    D3D12_INDEX_BUFFER_VIEW ibv = { ID3D12Resource_GetGPUVirtualAddress(ibuf), (UINT)(i_count * sizeof(uint32_t)), DXGI_FORMAT_R32_UINT };
    D3D12_RESOURCE_STATES srv_all = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

    // Upload deterministic zero pixel + neutral normal (128,128,255,128) + neutral RT (0,0,0,255) + optional SVT atlases
    {
        D3D12_TEXTURE_COPY_LOCATION sf = {0}, df = {0}, sn = {0}, dn = {0}, sr = {0}, dr = {0};
        sf.pResource = fb_up; sf.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        sf.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        sf.PlacedFootprint.Footprint.Width = 1; sf.PlacedFootprint.Footprint.Height = 1;
        sf.PlacedFootprint.Footprint.Depth = 1; sf.PlacedFootprint.Footprint.RowPitch = 256;
        df.pResource = fb_tex; df.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        ID3D12GraphicsCommandList_CopyTextureRegion(cl, &df, 0, 0, 0, &sf, NULL);
        sn = sf; sn.pResource = fb_normal_up;
        dn.pResource = fb_normal_tex; dn.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        ID3D12GraphicsCommandList_CopyTextureRegion(cl, &dn, 0, 0, 0, &sn, NULL);
        sr = sf; sr.pResource = fb_rt_up;
        dr.pResource = fb_rt_tex; dr.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        ID3D12GraphicsCommandList_CopyTextureRegion(cl, &dr, 0, 0, 0, &sr, NULL);
        dx12_barrier(cl, fb_tex, D3D12_RESOURCE_STATE_COPY_DEST, srv_all);
        dx12_barrier(cl, fb_normal_tex, D3D12_RESOURCE_STATE_COPY_DEST, srv_all);
        dx12_barrier(cl, fb_rt_tex, D3D12_RESOURCE_STATE_COPY_DEST, srv_all);
    }
    if (has_svt) {
        D3D12_TEXTURE_COPY_LOCATION s_a = {0}, d_a = {0}, s_i = {0}, d_i = {0};
        s_a.pResource = svt_atlas_up; s_a.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        s_a.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        s_a.PlacedFootprint.Footprint.Width = g_dx_svt.atlas_w; s_a.PlacedFootprint.Footprint.Height = g_dx_svt.atlas_h;
        s_a.PlacedFootprint.Footprint.Depth = 1; s_a.PlacedFootprint.Footprint.RowPitch = svt_a_pitch;
        d_a.pResource = svt_atlas_tex; d_a.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        ID3D12GraphicsCommandList_CopyTextureRegion(cl, &d_a, 0, 0, 0, &s_a, NULL);
        s_i.pResource = svt_ind_up; s_i.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        s_i.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        s_i.PlacedFootprint.Footprint.Width = g_dx_svt.ind_w; s_i.PlacedFootprint.Footprint.Height = g_dx_svt.ind_h;
        s_i.PlacedFootprint.Footprint.Depth = 1; s_i.PlacedFootprint.Footprint.RowPitch = svt_i_pitch;
        d_i.pResource = svt_ind_tex; d_i.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        ID3D12GraphicsCommandList_CopyTextureRegion(cl, &d_i, 0, 0, 0, &s_i, NULL);
        dx12_barrier(cl, svt_atlas_tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        dx12_barrier(cl, svt_ind_tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }
    if (has_svt_normal) {
        D3D12_TEXTURE_COPY_LOCATION s_n = {0}, d_n = {0};
        s_n.pResource = svt_normal_up; s_n.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        s_n.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        s_n.PlacedFootprint.Footprint.Width = g_dx_svt.normal_w; s_n.PlacedFootprint.Footprint.Height = g_dx_svt.normal_h;
        s_n.PlacedFootprint.Footprint.Depth = 1; s_n.PlacedFootprint.Footprint.RowPitch = svt_n_pitch;
        d_n.pResource = svt_normal_tex; d_n.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        ID3D12GraphicsCommandList_CopyTextureRegion(cl, &d_n, 0, 0, 0, &s_n, NULL);
        dx12_barrier(cl, svt_normal_tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }

    // PASS N0 (Wave 8 Nanite Continuous Cut + Pre-Skin) OR PASS 0 (Legacy MegaCull) + XPBD Cloth
    uint32_t sampled_pass_mask = 0u;
    if (run_full_wave4) {
        sampled_pass_mask |= (1u << 0);
        dx12_end_ts(cl, ts_heap, 0u);
        ID3D12GraphicsCommandList_CopyBufferRegion(cl, hiz_max_buf, 0, hiz_init_up, 0, PORA_DX_RESTIR_TILES * sizeof(float));
        ID3D12GraphicsCommandList_CopyBufferRegion(cl, counter_buf, 0, zero_up, 0, 64ull);
        ID3D12GraphicsCommandList_CopyBufferRegion(cl, vsm_flags_buf, 0, zero_up, 0, PORA_DX_VSM_PAGES * sizeof(uint32_t));
        ID3D12GraphicsCommandList_CopyBufferRegion(cl, cloth_buf, 0, cloth_init_up, 0, PORA_DX_GPU_CLOTH_VERTS * sizeof(PoraDxClothParticleGpu));
        if (run_full_wave5) {
            ID3D12GraphicsCommandList_CopyBufferRegion(cl, particles_buf, 0, particles_zero_up, 0, PORA_DX_MAX_PARTICLES * sizeof(ParticleGpu));
            ID3D12GraphicsCommandList_CopyBufferRegion(cl, particle_alive_buf, 0, zero_up, 0, 16ull);
            dx12_barrier(cl, particles_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx12_barrier(cl, particle_alive_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }
        dx12_barrier(cl, hiz_max_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx12_barrier(cl, counter_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx12_barrier(cl, vsm_flags_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx12_barrier(cl, cloth_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx12_barrier(cl, tile_depth_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx12_barrier(cl, out_cmds_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx12_barrier(cl, restir_tmp_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx12_barrier(cl, restir_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        D3D12_GPU_VIRTUAL_ADDRESS cu_va = ID3D12Resource_GetGPUVirtualAddress(cu_buf);
        if (use_nanite) {
            // Upload DEFAULT vertex buffer (for RW pre-skinning), DEFAULT instance buffers (for PCG UAV), & zero Nanite counters
            dx12_barrier(cl, vbuf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            ID3D12GraphicsCommandList_CopyBufferRegion(cl, vbuf, 0, vbuf_up, 0, (uint64_t)v_count * sizeof(VertexGpu));
            dx12_barrier(cl, nanite_inst_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            ID3D12GraphicsCommandList_CopyBufferRegion(cl, nanite_inst_buf, 0, nanite_inst_up, 0, (uint64_t)n_inst_cnt * sizeof(DrawInstance));
            dx12_barrier(cl, nanite_prev_inst_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            ID3D12GraphicsCommandList_CopyBufferRegion(cl, nanite_prev_inst_buf, 0, nanite_prev_inst_up, 0, (uint64_t)n_inst_cnt * sizeof(NanitePrevInstanceGpu));
            dx12_barrier(cl, nanite_counters_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            ID3D12GraphicsCommandList_CopyBufferRegion(cl, nanite_counters_buf, 0, nanite_zero_up, 0, (uint64_t)PORA_DX_NANITE_COUNTERS_UINTS * sizeof(uint32_t));
            dx12_barrier(cl, nanite_counters_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx12_barrier(cl, nanite_vis_tasks_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx12_barrier(cl, nanite_queues_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx12_barrier(cl, nanite_sw_depth_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx12_barrier(cl, nanite_sw_id_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

            if (use_pcg) {
                dx12_barrier(cl, nanite_inst_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx12_barrier(cl, nanite_prev_inst_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                ID3D12GraphicsCommandList_SetComputeRootSignature(cl, rt->pcg_scatter_rs);
                ID3D12GraphicsCommandList_SetPipelineState(cl, rt->pcg_scatter_pso);
                ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 0, ID3D12Resource_GetGPUVirtualAddress(pcg_scatter_cb));
                ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_pcg * srv_inc });
                ID3D12GraphicsCommandList_Dispatch(cl, (PORA_DX_PCG_MAX_INSTANCES + 63u) / 64u, 1, 1);
                dx12_barrier(cl, nanite_inst_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx12_barrier(cl, nanite_prev_inst_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx12_uav_barrier(cl, nanite_counters_buf);
            } else {
                dx12_barrier(cl, nanite_inst_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                dx12_barrier(cl, nanite_prev_inst_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            }

            D3D12_GPU_VIRTUAL_ADDRESS ncu_va = ID3D12Resource_GetGPUVirtualAddress(nanite_cull_cb);
            if (nanite_total_pairs > 0u || use_pcg) {
                ID3D12GraphicsCommandList_SetComputeRootSignature(cl, rt->nanite_cull_rs);
                ID3D12GraphicsCommandList_SetPipelineState(cl, rt->nanite_cull_pso);
                ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 0, cb_va);
                ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 2, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_ncull * srv_inc });
                if (nanite_total_pairs > 0u) {
                    ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 1, ncu_va);
                    ID3D12GraphicsCommandList_Dispatch(cl, (nanite_total_pairs + 63u) / 64u, 1, 1);
                }
                if (use_pcg) {
                    if (nanite_total_pairs > 0u) {
                        dx12_uav_barrier(cl, nanite_vis_tasks_buf);
                        dx12_uav_barrier(cl, nanite_queues_buf);
                        dx12_uav_barrier(cl, nanite_counters_buf);
                    }
                    ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 1, ncu_va + 256ull);
                    ID3D12GraphicsCommandList_Dispatch(cl, (PORA_DX_PCG_MAX_INSTANCES * 80u + 63u) / 64u, 1, 1);
                }
            }

            // Copy counters + all 3 GPU indirect args to dedicated `nanite_indirect_args_buf` + `counter_rb` (+ PCG emitted slot 144 -> offset 64)
            dx12_barrier(cl, nanite_counters_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            dx12_barrier(cl, nanite_indirect_args_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            ID3D12GraphicsCommandList_CopyBufferRegion(cl, nanite_indirect_args_buf, 0, nanite_counters_buf, 0, 64ull);
            ID3D12GraphicsCommandList_CopyBufferRegion(cl, counter_rb, 0, nanite_counters_buf, 0, 64ull);
            if (use_pcg) {
                ID3D12GraphicsCommandList_CopyBufferRegion(cl, counter_rb, 64ull, nanite_counters_buf, (uint64_t)PORA_DX_PCG_COUNTER_SLOT * sizeof(uint32_t), sizeof(uint32_t));
            }
            dx12_barrier(cl, nanite_indirect_args_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);

            if (any_skinned && nanite_total_pairs > 0u) {
                dx12_barrier(cl, nanite_counters_buf, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx12_barrier(cl, vbuf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                dx12_uav_barrier(cl, nanite_vis_tasks_buf);
                ID3D12GraphicsCommandList_SetComputeRootSignature(cl, rt->nanite_skin_rs);
                ID3D12GraphicsCommandList_SetPipelineState(cl, rt->nanite_skin_pso);
                ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 0, cb_va);
                ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 1, ncu_va);
                ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 2, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_nskin * srv_inc });
                ID3D12GraphicsCommandList_ExecuteIndirect(cl, rt->cmd_sig_dispatch, 1, nanite_indirect_args_buf, 20ull, NULL, 0);
                dx12_barrier(cl, vbuf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            } else {
                dx12_barrier(cl, vbuf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            }
            dx12_barrier(cl, nanite_vis_tasks_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            dx12_barrier(cl, nanite_queues_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            if (rt->xpbd_cloth_pso) {
                ID3D12GraphicsCommandList_SetComputeRootSignature(cl, rt->mega_rs);
                ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 0, cb_va);
                ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 1, cu_va + 0ull);
                ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 2, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_mega_cull * srv_inc });
                ID3D12GraphicsCommandList_SetPipelineState(cl, rt->xpbd_cloth_pso);
                ID3D12GraphicsCommandList_Dispatch(cl, (PORA_DX_GPU_CLOTH_VERTS + 63u) / 64u, 1, 1);
            }
            dx12_barrier(cl, hiz_max_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        } else {
            ID3D12GraphicsCommandList_SetComputeRootSignature(cl, rt->mega_rs);
            ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 0, cb_va);
            ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 1, cu_va + 0ull);
            ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 2, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_mega_cull * srv_inc });
            if (cull_c_count > 0) {
                ID3D12GraphicsCommandList_SetPipelineState(cl, rt->mega_cull_pso);
                ID3D12GraphicsCommandList_Dispatch(cl, (UINT)((cull_c_count + 63u) / 64u), 1, 1);
            }
            if (rt->xpbd_cloth_pso) {
                ID3D12GraphicsCommandList_SetPipelineState(cl, rt->xpbd_cloth_pso);
                ID3D12GraphicsCommandList_Dispatch(cl, (PORA_DX_GPU_CLOTH_VERTS + 63u) / 64u, 1, 1);
            }
            dx12_barrier(cl, hiz_max_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            dx12_barrier(cl, counter_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            ID3D12GraphicsCommandList_CopyBufferRegion(cl, counter_rb, 0, counter_buf, 0, 64ull);
            dx12_barrier(cl, counter_buf, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }
        dx12_end_ts(cl, ts_heap, 1u);
    }

    // PASS 1: D32F VSM Shadow Atlas via ExecuteIndirect (2048^2 UltraAAA, 1024^2 CompetitiveEsports; skip water/VFX 3,11,25,26)
    if (rt->vsm_pso) {
        sampled_pass_mask |= (1u << 1);
        dx12_end_ts(cl, ts_heap, 2u);
    }
    ID3D12GraphicsCommandList_SetGraphicsRootSignature(cl, rt->gfx_rs);
    ID3D12GraphicsCommandList_SetGraphicsRootConstantBufferView(cl, 0, cb_va);
    ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(cl, 3, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_skin_vs * srv_inc });
    ID3D12GraphicsCommandList_IASetPrimitiveTopology(cl, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D12GraphicsCommandList_ClearDepthStencilView(cl, vsm_dsv_h, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, NULL);
    if (rt->vsm_pso) {
        D3D12_VIEWPORT vvp = { 0.0f, 0.0f, (float)vsm_dim, (float)vsm_dim, 0.0f, 1.0f };
        D3D12_RECT vsc = { 0, 0, (LONG)vsm_dim, (LONG)vsm_dim };
        ID3D12GraphicsCommandList_RSSetViewports(cl, 1, &vvp);
        ID3D12GraphicsCommandList_RSSetScissorRects(cl, 1, &vsc);
        ID3D12GraphicsCommandList_OMSetRenderTargets(cl, 0, NULL, FALSE, &vsm_dsv_h);
        ID3D12GraphicsCommandList_SetPipelineState(cl, rt->vsm_pso);
        ID3D12GraphicsCommandList_IASetVertexBuffers(cl, 0, 1, &vbv);
        ID3D12GraphicsCommandList_IASetIndexBuffer(cl, &ibv);
        for (uint32_t m = 0; m < mesh_count; m++) {
            if (counts[m] == 0u || m == 3u || m == 11u || m == 25u || m == 26u) continue;
            ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(cl, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)m * srv_inc });
            ID3D12GraphicsCommandList_ExecuteIndirect(cl, cmd_sig, 1, ind_buf, (UINT64)m * sizeof(D3D12_DRAW_INDEXED_ARGUMENTS), NULL, 0);
        }
    }
    dx12_barrier(cl, vsm_rt, D3D12_RESOURCE_STATE_DEPTH_WRITE, srv_all);
    if (rt->vsm_pso) {
        dx12_end_ts(cl, ts_heap, 3u);
    }

    D3D12_VIEWPORT vp = { 0.0f, 0.0f, (float)width, (float)height, 0.0f, 1.0f };
    D3D12_RECT sc = { 0, 0, (LONG)width, (LONG)height };

    if (run_full_wave4) {
        D3D12_GPU_VIRTUAL_ADDRESS cu_va = ID3D12Resource_GetGPUVirtualAddress(cu_buf);

        if (use_nanite) {
            // PASS N1a: Non-Indexed Vertex-Pull HW VisBuffer (`nanite_hw_vis_vs/fs`, 1x ExecuteIndirect Draw @ 32)
            sampled_pass_mask |= (1u << 9);
            dx12_end_ts(cl, ts_heap, 18u);
            const FLOAT zero_vis[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            ID3D12GraphicsCommandList_RSSetViewports(cl, 1, &vp);
            ID3D12GraphicsCommandList_RSSetScissorRects(cl, 1, &sc);
            ID3D12GraphicsCommandList_OMSetRenderTargets(cl, 1, &nanite_hw_vis_rtv_h, FALSE, &nanite_hw_dsv_h);
            ID3D12GraphicsCommandList_ClearRenderTargetView(cl, nanite_hw_vis_rtv_h, zero_vis, 0, NULL);
            ID3D12GraphicsCommandList_ClearDepthStencilView(cl, nanite_hw_dsv_h, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, NULL);
            ID3D12GraphicsCommandList_SetGraphicsRootSignature(cl, rt->nanite_hw_rs);
            ID3D12GraphicsCommandList_SetPipelineState(cl, rt->nanite_hw_vis_pso);
            ID3D12GraphicsCommandList_SetGraphicsRootConstantBufferView(cl, 0, cb_va);
            ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(cl, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_nhw * srv_inc });
            ID3D12GraphicsCommandList_IASetPrimitiveTopology(cl, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ID3D12GraphicsCommandList_ExecuteIndirect(cl, rt->cmd_sig_draw, 1, nanite_indirect_args_buf, 32ull, NULL, 0);
            dx12_barrier(cl, nanite_hw_vis_rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            dx12_barrier(cl, nanite_hw_depth_rt, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            dx12_end_ts(cl, ts_heap, 19u);

            // PASS N1b: 2-Pass 32-Bit Atomic SW Micro-Triangle Compute Rasterizer + Depth-Accurate Merge
            sampled_pass_mask |= (1u << 10);
            dx12_end_ts(cl, ts_heap, 20u);
            UINT gx8 = (width + 7u) / 8u;
            UINT gy8 = (height + 7u) / 8u;
            ID3D12GraphicsCommandList_SetComputeRootSignature(cl, rt->nanite_sw_rs);
            ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 0, cb_va);
            ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_nsw * srv_inc });
            ID3D12GraphicsCommandList_SetPipelineState(cl, rt->nanite_sw_clear_pso);
            ID3D12GraphicsCommandList_Dispatch(cl, gx8, gy8, 1);

            dx12_uav_barrier(cl, nanite_sw_depth_buf);
            dx12_uav_barrier(cl, nanite_sw_id_buf);
            ID3D12GraphicsCommandList_SetPipelineState(cl, rt->nanite_sw_depth_pso);
            ID3D12GraphicsCommandList_ExecuteIndirect(cl, rt->cmd_sig_dispatch, 1, nanite_indirect_args_buf, 48ull, NULL, 0);

            dx12_uav_barrier(cl, nanite_sw_depth_buf);
            ID3D12GraphicsCommandList_SetPipelineState(cl, rt->nanite_sw_vis_pso);
            ID3D12GraphicsCommandList_ExecuteIndirect(cl, rt->cmd_sig_dispatch, 1, nanite_indirect_args_buf, 48ull, NULL, 0);

            dx12_uav_barrier(cl, nanite_sw_depth_buf);
            dx12_uav_barrier(cl, nanite_sw_id_buf);
            ID3D12GraphicsCommandList_SetComputeRootSignature(cl, rt->nanite_merge_rs);
            ID3D12GraphicsCommandList_SetPipelineState(cl, rt->nanite_vis_merge_pso);
            ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 0, cb_va);
            ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_nmerge * srv_inc });
            ID3D12GraphicsCommandList_Dispatch(cl, gx8, gy8, 1);

            dx12_barrier(cl, nanite_merged_vis_rt, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            dx12_barrier(cl, nanite_merged_depth_rt, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, srv_all);
            dx12_end_ts(cl, ts_heap, 21u);

            // PASS 2B: Hi-Z Downsample + VSM Feedback directly from canonical merged depth
            sampled_pass_mask |= (1u << 2);
            dx12_end_ts(cl, ts_heap, 4u);
            ID3D12GraphicsCommandList_SetComputeRootSignature(cl, rt->hiz_rs);
            ID3D12GraphicsCommandList_SetPipelineState(cl, rt->hiz_pso);
            ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 0, cb_va);
            ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_hiz * srv_inc });
            ID3D12GraphicsCommandList_Dispatch(cl, (PORA_DX_RESTIR_COLS + 7u) / 8u, (PORA_DX_RESTIR_ROWS + 7u) / 8u, 1);

            ID3D12GraphicsCommandList_SetComputeRootSignature(cl, rt->vsm_fb_rs);
            ID3D12GraphicsCommandList_SetPipelineState(cl, rt->vsm_fb_pso);
            ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 0, cb_va);
            ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_vsm_fb * srv_inc });
            ID3D12GraphicsCommandList_Dispatch(cl, (((width + 3u) / 4u) + 7u) / 8u, (((height + 3u) / 4u) + 7u) / 8u, 1);
            dx12_end_ts(cl, ts_heap, 5u);
        } else {
            // PASS 2A: 1x D32F Primary Depth Prepass
            sampled_pass_mask |= (1u << 2);
            dx12_end_ts(cl, ts_heap, 4u);
            ID3D12GraphicsCommandList_RSSetViewports(cl, 1, &vp);
            ID3D12GraphicsCommandList_RSSetScissorRects(cl, 1, &sc);
            ID3D12GraphicsCommandList_OMSetRenderTargets(cl, 0, NULL, FALSE, &scene_dsv_h);
            ID3D12GraphicsCommandList_ClearDepthStencilView(cl, scene_dsv_h, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, NULL);
            ID3D12GraphicsCommandList_SetPipelineState(cl, rt->depth_prepass_pso);
            ID3D12GraphicsCommandList_IASetVertexBuffers(cl, 0, 1, &vbv);
            ID3D12GraphicsCommandList_IASetIndexBuffer(cl, &ibv);
            for (uint32_t m = 0; m < mesh_count; m++) {
                if (counts[m] == 0u) continue;
                ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(cl, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)m * srv_inc });
                ID3D12GraphicsCommandList_ExecuteIndirect(cl, cmd_sig, 1, ind_buf, (UINT64)m * sizeof(D3D12_DRAW_INDEXED_ARGUMENTS), NULL, 0);
            }
            dx12_barrier(cl, scene_depth_rt, D3D12_RESOURCE_STATE_DEPTH_WRITE, srv_all);

            // PASS 2B: Single-Source Hi-Z Downsample + VSM Page Residency Feedback
            ID3D12GraphicsCommandList_SetComputeRootSignature(cl, rt->hiz_rs);
            ID3D12GraphicsCommandList_SetPipelineState(cl, rt->hiz_pso);
            ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 0, cb_va);
            ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_hiz * srv_inc });
            ID3D12GraphicsCommandList_Dispatch(cl, (PORA_DX_RESTIR_COLS + 7u) / 8u, (PORA_DX_RESTIR_ROWS + 7u) / 8u, 1);

            ID3D12GraphicsCommandList_SetComputeRootSignature(cl, rt->vsm_fb_rs);
            ID3D12GraphicsCommandList_SetPipelineState(cl, rt->vsm_fb_pso);
            ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 0, cb_va);
            ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_vsm_fb * srv_inc });
            ID3D12GraphicsCommandList_Dispatch(cl, (((width + 3u) / 4u) + 7u) / 8u, (((height + 3u) / 4u) + 7u) / 8u, 1);

            dx12_barrier(cl, tile_depth_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            dx12_end_ts(cl, ts_heap, 5u);

            // PASS 3: 2-Pass GPU ReSTIR DI MegaLights (Legacy non-Nanite UltraAAA)
            sampled_pass_mask |= (1u << 3);
            dx12_end_ts(cl, ts_heap, 6u);
            ID3D12GraphicsCommandList_SetComputeRootSignature(cl, rt->mega_rs);
            ID3D12GraphicsCommandList_SetPipelineState(cl, rt->restir_pso);
            ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 0, cb_va);
            ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 1, cu_va + 256ull);
            ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 2, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_restir_a * srv_inc });
            ID3D12GraphicsCommandList_Dispatch(cl, (PORA_DX_RESTIR_COLS + 7u) / 8u, (PORA_DX_RESTIR_ROWS + 7u) / 8u, 1);

            dx12_barrier(cl, restir_tmp_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

            ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 1, cu_va + 512ull);
            ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 2, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_restir_b * srv_inc });
            ID3D12GraphicsCommandList_Dispatch(cl, (PORA_DX_RESTIR_COLS + 7u) / 8u, (PORA_DX_RESTIR_ROWS + 7u) / 8u, 1);

            dx12_barrier(cl, restir_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            dx12_end_ts(cl, ts_heap, 7u);
        }

        // PASS 4: 4-Cascade Radiance Cascades GI + Screen-Space GTAO
        sampled_pass_mask |= (1u << 4);
        dx12_end_ts(cl, ts_heap, 8u);
        UINT gw = (hw + 7u) / 8u, gh = (hh + 7u) / 8u;
        ID3D12GraphicsCommandList_SetComputeRootSignature(cl, rt->rc_rs);
        ID3D12GraphicsCommandList_SetPipelineState(cl, rt->rc_gtao_pso);
        ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 0, cb_va);
        ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_rc_gtao * srv_inc });
        ID3D12GraphicsCommandList_Dispatch(cl, gw, gh, 1);

        dx12_barrier(cl, gi_ao_raw_rt, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        ID3D12GraphicsCommandList_SetPipelineState(cl, rt->rc_merge_pso);
        ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_rc_merge * srv_inc });
        ID3D12GraphicsCommandList_Dispatch(cl, gw, gh, 1);

        dx12_barrier(cl, gi_ao_merged_rt, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, srv_all);
        dx12_end_ts(cl, ts_heap, 9u);

        // PASS 4B: Hardware DXR 1.2 BLAS+TLAS (`rt_hw_query_cs.dxil`, rt_mode=4) OR Software SDF RT (`rt_sdf_trace_cs.dxil`, rt_mode=1)
        if (want_hw_rt && cl4 != NULL && rt_tlas_buf != NULL && rt->rt_hw_pso != NULL) {
            sampled_pass_mask |= (1u << 8);
            dx12_end_ts(cl, ts_heap, 16u);
            D3D12_GPU_VIRTUAL_ADDRESS vb_va0 = ID3D12Resource_GetGPUVirtualAddress(vbuf);
            D3D12_GPU_VIRTUAL_ADDRESS ib_va0 = ID3D12Resource_GetGPUVirtualAddress(ibuf);
            for (uint32_t m = 0; m < mesh_count; m++) {
                if (!rt_blas_buf[m] || !rt_blas_scratch[m]) continue;
                D3D12_RAYTRACING_GEOMETRY_DESC gd;
                memset(&gd, 0, sizeof(gd));
                gd.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
                gd.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
                gd.Triangles.IndexFormat = DXGI_FORMAT_R32_UINT;
                gd.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
                gd.Triangles.IndexCount = meshes_ptr[m].index_count;
                gd.Triangles.VertexCount = (UINT)v_count;
                gd.Triangles.IndexBuffer = ib_va0 + (D3D12_GPU_VIRTUAL_ADDRESS)meshes_ptr[m].first_index * sizeof(uint32_t);
                gd.Triangles.VertexBuffer.StartAddress = vb_va0;
                gd.Triangles.VertexBuffer.StrideInBytes = sizeof(VertexGpu);

                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd;
                memset(&bd, 0, sizeof(bd));
                bd.DestAccelerationStructureData = ID3D12Resource_GetGPUVirtualAddress(rt_blas_buf[m]);
                bd.ScratchAccelerationStructureData = ID3D12Resource_GetGPUVirtualAddress(rt_blas_scratch[m]);
                bd.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
                bd.Inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
                bd.Inputs.NumDescs = 1u;
                bd.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
                bd.Inputs.pGeometryDescs = &gd;
                ID3D12GraphicsCommandList4_BuildRaytracingAccelerationStructure(cl4, &bd, 0, NULL);
            }
            dx12_uav_barrier(cl, NULL);

            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC tbd;
            memset(&tbd, 0, sizeof(tbd));
            tbd.DestAccelerationStructureData = ID3D12Resource_GetGPUVirtualAddress(rt_tlas_buf);
            tbd.ScratchAccelerationStructureData = ID3D12Resource_GetGPUVirtualAddress(rt_tlas_scratch);
            tbd.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
            tbd.Inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
            tbd.Inputs.NumDescs = rt_tlas_instances;
            tbd.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
            tbd.Inputs.InstanceDescs = ID3D12Resource_GetGPUVirtualAddress(tlas_inst_desc_buf);
            ID3D12GraphicsCommandList4_BuildRaytracingAccelerationStructure(cl4, &tbd, 0, NULL);
            dx12_uav_barrier(cl, rt_tlas_buf);

            ID3D12GraphicsCommandList_SetComputeRootSignature(cl, rt->rt_hw_rs);
            ID3D12GraphicsCommandList_SetPipelineState(cl, rt->rt_hw_pso);
            ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 0, cb_va);
            ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_rt_hw * srv_inc });
            ID3D12GraphicsCommandList_Dispatch(cl, gw, gh, 1);
            dx12_barrier(cl, rt_shadow_refl_rt, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, srv_all);
            dx12_end_ts(cl, ts_heap, 17u);
        } else if (rt_mode != PORA_DX_RT_MODE_OFF && rt->rt_sdf_pso != NULL) {
            sampled_pass_mask |= (1u << 8);
            dx12_end_ts(cl, ts_heap, 16u);
            ID3D12GraphicsCommandList_SetComputeRootSignature(cl, rt->rt_rs);
            ID3D12GraphicsCommandList_SetPipelineState(cl, rt->rt_sdf_pso);
            ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 0, cb_va);
            ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_rt_sdf * srv_inc });
            ID3D12GraphicsCommandList_Dispatch(cl, gw, gh, 1);
            dx12_barrier(cl, rt_shadow_refl_rt, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, srv_all);
            dx12_end_ts(cl, ts_heap, 17u);
        }
    }

    // PASS N2 (Wave 8 Deferred VisBuffer + 8:1 NB-SVT + Motion) OR PASS 5 (Legacy Forward PBR)
    sampled_pass_mask |= (1u << 5);
    dx12_end_ts(cl, ts_heap, 10u);
    if (use_nanite) {
        ID3D12GraphicsCommandList_SetComputeRootSignature(cl, rt->nanite_shade_rs);
        ID3D12GraphicsCommandList_SetPipelineState(cl, rt->nanite_shade_pso);
        ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 0, cb_va);
        ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 1, ID3D12Resource_GetGPUVirtualAddress(nb_svt_weights_cb));
        ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 2, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_nshade * srv_inc });
        ID3D12GraphicsCommandList_Dispatch(cl, (width + 7u) / 8u, (height + 7u) / 8u, 1);
    } else {
        ID3D12GraphicsCommandList_SetGraphicsRootSignature(cl, rt->gfx_rs);
        ID3D12GraphicsCommandList_SetGraphicsRootConstantBufferView(cl, 0, cb_va);
        ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(cl, 3, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_skin_vs * srv_inc });
        ID3D12GraphicsCommandList_RSSetViewports(cl, 1, &vp);
        ID3D12GraphicsCommandList_RSSetScissorRects(cl, 1, &sc);
        ID3D12GraphicsCommandList_OMSetRenderTargets(cl, 1, &rtv_h, FALSE, &dsv_h);
        ID3D12GraphicsCommandList_ClearRenderTargetView(cl, rtv_h, cv_c.Color, 0, NULL);
        ID3D12GraphicsCommandList_ClearDepthStencilView(cl, dsv_h, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, NULL);
        ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(cl, 2, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_pbr_ps * srv_inc });

        ID3D12GraphicsCommandList_SetPipelineState(cl, is_esports ? rt->sky_esports_pso : rt->sky_pso);
        ID3D12GraphicsCommandList_DrawInstanced(cl, 3, 1, 0, 0);

        ID3D12GraphicsCommandList_SetPipelineState(cl, is_esports ? rt->mesh_esports_pso : rt->mesh_pso);
        ID3D12GraphicsCommandList_IASetVertexBuffers(cl, 0, 1, &vbv);
        ID3D12GraphicsCommandList_IASetIndexBuffer(cl, &ibv);
        for (uint32_t m = 0; m < mesh_count; m++) {
            if (counts[m] == 0u) continue;
            ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(cl, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)m * srv_inc });
            ID3D12GraphicsCommandList_ExecuteIndirect(cl, cmd_sig, 1, ind_buf, (UINT64)m * sizeof(D3D12_DRAW_INDEXED_ARGUMENTS), NULL, 0);
        }

        if (!is_esports) {
            dx12_barrier(cl, msaa_rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
            ID3D12GraphicsCommandList_ResolveSubresource(cl, res_rt, 0, msaa_rt, 0, primary_fmt);
        }
    }
    dx12_end_ts(cl, ts_heap, 11u);

    // PASS 5B: GPU Particle Compute Sim + Soft-Depth Additive HDR Billboards
    if (run_full_wave5) {
        sampled_pass_mask |= (1u << 6);
        dx12_end_ts(cl, ts_heap, 12u);
        ID3D12GraphicsCommandList_SetComputeRootSignature(cl, rt->part_sim_rs);
        ID3D12GraphicsCommandList_SetPipelineState(cl, rt->particle_sim_pso);
        ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 0, cb_va);
        ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 1, ID3D12Resource_GetGPUVirtualAddress(part_sim_cb));
        ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 2, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_part_sim * srv_inc });
        ID3D12GraphicsCommandList_Dispatch(cl, (active_particles + 63u) / 64u, 1, 1);

        dx12_barrier(cl, particles_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        if (diag_mode <= 0.5f) {
            ID3D12Resource *ptgt = use_nanite ? nanite_hdr_raw_rt : res_rt;
            D3D12_CPU_DESCRIPTOR_HANDLE ptgt_rtv = use_nanite ? nanite_hdr_raw_rtv_h : res_rtv_h;
            dx12_barrier(cl, ptgt, use_nanite ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_RESOLVE_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET);
            ID3D12GraphicsCommandList_SetGraphicsRootSignature(cl, rt->part_gfx_rs);
            ID3D12GraphicsCommandList_SetPipelineState(cl, rt->particle_hdr_pso);
            ID3D12GraphicsCommandList_SetGraphicsRootConstantBufferView(cl, 0, cb_va);
            ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(cl, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)(idx_part_gfx + 0u) * srv_inc });
            ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(cl, 2, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)(idx_part_gfx + 1u) * srv_inc });
            ID3D12GraphicsCommandList_RSSetViewports(cl, 1, &vp);
            ID3D12GraphicsCommandList_RSSetScissorRects(cl, 1, &sc);
            ID3D12GraphicsCommandList_OMSetRenderTargets(cl, 1, &ptgt_rtv, FALSE, NULL);
            ID3D12GraphicsCommandList_IASetPrimitiveTopology(cl, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ID3D12GraphicsCommandList_DrawInstanced(cl, active_particles * 6u, 1, 0, 0);
            dx12_barrier(cl, ptgt, D3D12_RESOURCE_STATE_RENDER_TARGET, srv_all);
        } else {
            if (use_nanite) {
                dx12_barrier(cl, nanite_hdr_raw_rt, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, srv_all);
            } else {
                dx12_barrier(cl, res_rt, D3D12_RESOURCE_STATE_RESOLVE_DEST, srv_all);
            }
        }
        dx12_end_ts(cl, ts_heap, 13u);
    }

    // PASS N3: Clean-Room MIT Temporal Super Resolution (`nanite_tsr_resolve_cs` -> `res_rt`)
    if (use_nanite) {
        sampled_pass_mask |= (1u << 11);
        dx12_end_ts(cl, ts_heap, 22u);
        if (!run_full_wave5) {
            dx12_barrier(cl, nanite_hdr_raw_rt, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, srv_all);
        }
        dx12_barrier(cl, nanite_motion_rt, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        dx12_barrier(cl, res_rt, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        ID3D12GraphicsCommandList_SetComputeRootSignature(cl, rt->nanite_tsr_rs);
        ID3D12GraphicsCommandList_SetPipelineState(cl, rt->nanite_tsr_pso);
        ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 0, cb_va);
        ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_ntsr * srv_inc });
        ID3D12GraphicsCommandList_Dispatch(cl, (width + 7u) / 8u, (height + 7u) / 8u, 1);
        dx12_barrier(cl, res_rt, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, srv_all);
        dx12_end_ts(cl, ts_heap, 23u);
    }

    ID3D12Resource *copy_src_rt = res_rt;
    if (run_full_wave4) {
        sampled_pass_mask |= (1u << 7);
        dx12_end_ts(cl, ts_heap, 14u);
        if (!run_full_wave5 && !use_nanite) dx12_barrier(cl, res_rt, D3D12_RESOURCE_STATE_RESOLVE_DEST, srv_all);

        // PASS 6.0 (Half-Res Hi-Z SSR) + PASS 6A & 6B (5-Mip Dual-Kawase Bloom)
        if (diag_mode <= 0.5f) {
            ID3D12GraphicsCommandList_SetComputeRootSignature(cl, rt->bloom_rs);
            ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, 0, cb_va);
            if (rt->ssr_trace_pso) {
                dx12_barrier(cl, ssr_rt, srv_all, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                ID3D12GraphicsCommandList_SetPipelineState(cl, rt->ssr_trace_pso);
                ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_ssr * srv_inc });
                ID3D12GraphicsCommandList_Dispatch(cl, (hw + 7u) / 8u, (hh + 7u) / 8u, 1);
                dx12_barrier(cl, ssr_rt, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, srv_all);
            }

            ID3D12GraphicsCommandList_SetPipelineState(cl, rt->bloom_down_pso);
            for (uint32_t m = 0; m < PORA_DX_BLOOM_MIPS; m++) {
                dx12_barrier(cl, bloom_down_rt[m], srv_all, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)(idx_bloom_down + m * 4u) * srv_inc });
                ID3D12GraphicsCommandList_Dispatch(cl, (bloom_w[m] + 7u) / 8u, (bloom_h[m] + 7u) / 8u, 1);
                dx12_barrier(cl, bloom_down_rt[m], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, srv_all);
            }
            ID3D12GraphicsCommandList_SetPipelineState(cl, rt->bloom_up_pso);
            for (int m = (int)PORA_DX_BLOOM_MIPS - 2; m >= 0; m--) {
                dx12_barrier(cl, bloom_up_rt[m], srv_all, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)(idx_bloom_up + (UINT)m * 4u) * srv_inc });
                ID3D12GraphicsCommandList_Dispatch(cl, (bloom_w[m] + 7u) / 8u, (bloom_h[m] + 7u) / 8u, 1);
                dx12_barrier(cl, bloom_up_rt[m], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, srv_all);
            }
        }

        // PASS 6C: SSR Composite + Volumetric Arched God-Rays + Bloom + Troy Sobotka AgX + RCAS -> RGBA8
        ID3D12GraphicsCommandList_SetGraphicsRootSignature(cl, rt->post_gfx_rs);
        ID3D12GraphicsCommandList_SetPipelineState(cl, rt->post_agx_pso);
        ID3D12GraphicsCommandList_SetGraphicsRootConstantBufferView(cl, 0, cb_va);
        ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(cl, 1, (D3D12_GPU_DESCRIPTOR_HANDLE){ srv_gpu.ptr + (UINT64)idx_post_gfx * srv_inc });
        ID3D12GraphicsCommandList_RSSetViewports(cl, 1, &vp);
        ID3D12GraphicsCommandList_RSSetScissorRects(cl, 1, &sc);
        ID3D12GraphicsCommandList_OMSetRenderTargets(cl, 1, &final_rtv_h, FALSE, NULL);
        ID3D12GraphicsCommandList_IASetPrimitiveTopology(cl, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ID3D12GraphicsCommandList_DrawInstanced(cl, 3, 1, 0, 0);
        dx12_end_ts(cl, ts_heap, 15u);

        dx12_barrier(cl, final_rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
        copy_src_rt = final_rt;
    } else {
        dx12_barrier(cl, res_rt, is_esports ? D3D12_RESOURCE_STATE_RENDER_TARGET : D3D12_RESOURCE_STATE_RESOLVE_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    }

    if (ts_heap && ts_rb && sampled_pass_mask != 0u) {
        for (int p = 0; p < 12; p++) {
            if ((sampled_pass_mask & (1u << p)) == 0u) continue;
            ID3D12GraphicsCommandList_ResolveQueryData(
                cl, ts_heap, D3D12_QUERY_TYPE_TIMESTAMP,
                (UINT)(p * 2), 2u, ts_rb, (UINT64)(p * 2) * sizeof(uint64_t)
            );
        }
    }

    if (swapchain_bb != NULL) {
        dx12_barrier(cl, swapchain_bb, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST);
        D3D12_TEXTURE_COPY_LOCATION src_loc, dst_loc;
        memset(&src_loc, 0, sizeof(src_loc));
        memset(&dst_loc, 0, sizeof(dst_loc));
        src_loc.pResource = copy_src_rt; src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; src_loc.SubresourceIndex = 0;
        dst_loc.pResource = swapchain_bb; dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; dst_loc.SubresourceIndex = 0;
        ID3D12GraphicsCommandList_CopyTextureRegion(cl, &dst_loc, 0, 0, 0, &src_loc, NULL);
        dx12_barrier(cl, swapchain_bb, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
    } else if (out_path != NULL) {
        D3D12_TEXTURE_COPY_LOCATION src_loc, dst_loc;
        memset(&src_loc, 0, sizeof(src_loc));
        memset(&dst_loc, 0, sizeof(dst_loc));
        src_loc.pResource = copy_src_rt; src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; src_loc.SubresourceIndex = 0;
        dst_loc.pResource = readback; dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst_loc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        dst_loc.PlacedFootprint.Footprint.Width = width;
        dst_loc.PlacedFootprint.Footprint.Height = height;
        dst_loc.PlacedFootprint.Footprint.Depth = 1;
        dst_loc.PlacedFootprint.Footprint.RowPitch = row_pitch;
        ID3D12GraphicsCommandList_CopyTextureRegion(cl, &dst_loc, 0, 0, 0, &src_loc, NULL);
    }
    if (FAILED(ID3D12GraphicsCommandList_Close(cl))) { rc = -26; goto cleanup; }

    if (FAILED(ID3D12Device_CreateFence(dev, 0, D3D12_FENCE_FLAG_NONE, &IID_ID3D12Fence, (void **)&fence)) || !fence) {
        rc = -27; goto cleanup;
    }
    ev = CreateEventA(NULL, FALSE, FALSE, NULL);
    if (!ev) { rc = -27; goto cleanup; }

    uint64_t t_gpu0 = dx12_now_us();
    ID3D12CommandList *lists[1] = { (ID3D12CommandList *)cl };
    ID3D12CommandQueue_ExecuteCommandLists(queue, 1, lists);
    if (FAILED(ID3D12CommandQueue_Signal(queue, fence, 1))
     || FAILED(ID3D12Fence_SetEventOnCompletion(fence, 1, ev))) {
        rc = -28; goto cleanup;
    }
    WaitForSingleObject(ev, INFINITE);
    gpu_us = dx12_now_us() - t_gpu0;

    if (ts_heap && ts_rb && sampled_pass_mask != 0u) {
        UINT64 ts_freq = 0;
        if (SUCCEEDED(ID3D12CommandQueue_GetTimestampFrequency(queue, &ts_freq)) && ts_freq > 0) {
            void *tptr = NULL;
            if (SUCCEEDED(ID3D12Resource_Map(ts_rb, 0, NULL, &tptr)) && tptr) {
                const uint64_t *ts_vals = (const uint64_t *)tptr;
                for (int p = 0; p < 12; p++) {
                    if ((sampled_pass_mask & (1u << p)) == 0u) continue;
                    uint64_t t0 = ts_vals[p * 2];
                    uint64_t t1 = ts_vals[p * 2 + 1];
                    if (t1 > t0) {
                        uint64_t us = (uint64_t)llround(((double)(t1 - t0) * 1e6) / (double)ts_freq);
                        if (us == 0u) us = 1u;
                        pass_us[p] = (uint32_t)(us > UINT32_MAX ? UINT32_MAX : us);
                    }
                }
                ID3D12Resource_Unmap(ts_rb, 0, NULL);
            }
        }
    }

    if (counter_rb) {
        void *cptr = NULL;
        if (SUCCEEDED(ID3D12Resource_Map(counter_rb, 0, NULL, &cptr)) && cptr) {
            const uint32_t *nc = (const uint32_t *)cptr;
            if (use_nanite) {
                cl_drawn = nc[0];
                nanite_hw_clusters = nc[1];
                nanite_sw_clusters = nc[2];
                cl_culled = nc[3];
                nanite_tris_drawn = nc[4];
                pcg_instances_emitted = use_pcg ? nc[16] : 0u;
            } else {
                cl_drawn = nc[0];
                cl_culled = nc[1];
            }
            ID3D12Resource_Unmap(counter_rb, 0, NULL);
        }
    }

    if (out_path != NULL) {
        tight = (uint8_t *)malloc((size_t)width * (size_t)height * 4u);
        if (!tight) { rc = -29; goto cleanup; }
        {
            void *ptr = NULL;
            if (FAILED(ID3D12Resource_Map(readback, 0, NULL, &ptr)) || !ptr) { rc = -30; goto cleanup; }
            for (uint32_t y = 0; y < height; y++) {
                memcpy(tight + (size_t)y * width * 4u, (const uint8_t *)ptr + (size_t)y * row_pitch, (size_t)width * 4u);
            }
            ID3D12Resource_Unmap(readback, 0, NULL);
        }
        rc = pora_write_rgba_png(tight, width, height, out_path);
        if (rc != 0) { pora_gpu_error_clear(); pora_gpu_error_set("cannot write image: %s", out_path); }
    } else {
        rc = 0;
    }

cleanup:
    free(tight);
    free(world_clusters_cpu);
    if (geom_built) pora_geom_free(&builtin_geom);
    if (ev) CloseHandle(ev);
    if (fence) ID3D12Fence_Release(fence);
    if (cl4) ID3D12GraphicsCommandList4_Release(cl4);
    if (cl) ID3D12GraphicsCommandList_Release(cl);
    if (alloc) ID3D12CommandAllocator_Release(alloc);
    if (readback) ID3D12Resource_Release(readback);
    if (ts_rb) ID3D12Resource_Release(ts_rb);
    if (counter_rb) ID3D12Resource_Release(counter_rb);
    if (rt_tlas_scratch) ID3D12Resource_Release(rt_tlas_scratch);
    if (rt_tlas_buf) ID3D12Resource_Release(rt_tlas_buf);
    for (uint32_t m = 0; m < PORA_MAX_MESH_SLOTS; m++) {
        if (rt_blas_scratch[m]) ID3D12Resource_Release(rt_blas_scratch[m]);
        if (rt_blas_buf[m]) ID3D12Resource_Release(rt_blas_buf[m]);
    }
    if (tlas_inst_desc_buf) ID3D12Resource_Release(tlas_inst_desc_buf);
    if (tlas_inst_map_buf) ID3D12Resource_Release(tlas_inst_map_buf);
    if (rt_meshes_buf) ID3D12Resource_Release(rt_meshes_buf);
    if (rt_inst_buf) ID3D12Resource_Release(rt_inst_buf);
    for (uint32_t m = 0; m < PORA_DX_BLOOM_MIPS - 1u; m++) if (bloom_up_rt[m]) ID3D12Resource_Release(bloom_up_rt[m]);
    for (uint32_t m = 0; m < PORA_DX_BLOOM_MIPS; m++) if (bloom_down_rt[m]) ID3D12Resource_Release(bloom_down_rt[m]);
    if (nanite_motion_rt) ID3D12Resource_Release(nanite_motion_rt);
    if (nanite_hdr_raw_rt) ID3D12Resource_Release(nanite_hdr_raw_rt);
    if (nanite_merged_depth_rt) ID3D12Resource_Release(nanite_merged_depth_rt);
    if (nanite_merged_vis_rt) ID3D12Resource_Release(nanite_merged_vis_rt);
    if (nanite_hw_depth_rt) ID3D12Resource_Release(nanite_hw_depth_rt);
    if (nanite_hw_vis_rt) ID3D12Resource_Release(nanite_hw_vis_rt);
    if (ssr_rt) ID3D12Resource_Release(ssr_rt);
    if (rt_shadow_refl_rt) ID3D12Resource_Release(rt_shadow_refl_rt);
    if (gi_ao_merged_rt) ID3D12Resource_Release(gi_ao_merged_rt);
    if (gi_ao_raw_rt) ID3D12Resource_Release(gi_ao_raw_rt);
    if (scene_depth_rt) ID3D12Resource_Release(scene_depth_rt);
    if (final_rt) ID3D12Resource_Release(final_rt);
    if (vsm_rt) ID3D12Resource_Release(vsm_rt);
    if (depth_rt) ID3D12Resource_Release(depth_rt);
    if (svt_normal_up) ID3D12Resource_Release(svt_normal_up);
    if (svt_ind_up) ID3D12Resource_Release(svt_ind_up);
    if (svt_atlas_up) ID3D12Resource_Release(svt_atlas_up);
    if (svt_normal_tex) ID3D12Resource_Release(svt_normal_tex);
    if (svt_ind_tex) ID3D12Resource_Release(svt_ind_tex);
    if (svt_atlas_tex) ID3D12Resource_Release(svt_atlas_tex);
    if (fb_rt_tex) ID3D12Resource_Release(fb_rt_tex);
    if (fb_normal_tex) ID3D12Resource_Release(fb_normal_tex);
    if (fb_tex) ID3D12Resource_Release(fb_tex);
    if (res_rt) ID3D12Resource_Release(res_rt);
    if (msaa_rt) ID3D12Resource_Release(msaa_rt);
    if (srv_heap) ID3D12DescriptorHeap_Release(srv_heap);
    if (dsv_heap) ID3D12DescriptorHeap_Release(dsv_heap);
    if (rtv_heap) ID3D12DescriptorHeap_Release(rtv_heap);
    if (nb_svt_weights_cb) ID3D12Resource_Release(nb_svt_weights_cb);
    if (nb_svt_blocks_buf) ID3D12Resource_Release(nb_svt_blocks_buf);
    if (nanite_sw_id_buf) ID3D12Resource_Release(nanite_sw_id_buf);
    if (nanite_sw_depth_buf) ID3D12Resource_Release(nanite_sw_depth_buf);
    if (nanite_indirect_args_buf) ID3D12Resource_Release(nanite_indirect_args_buf);
    if (nanite_zero_up) ID3D12Resource_Release(nanite_zero_up);
    if (nanite_counters_buf) ID3D12Resource_Release(nanite_counters_buf);
    if (nanite_queues_buf) ID3D12Resource_Release(nanite_queues_buf);
    if (nanite_vis_tasks_buf) ID3D12Resource_Release(nanite_vis_tasks_buf);
    if (nanite_tris_buf) ID3D12Resource_Release(nanite_tris_buf);
    if (nanite_clusters_buf) ID3D12Resource_Release(nanite_clusters_buf);
    if (nanite_meshes_buf) ID3D12Resource_Release(nanite_meshes_buf);
    if (nanite_prev_inst_buf) ID3D12Resource_Release(nanite_prev_inst_buf);
    if (nanite_prev_inst_up) ID3D12Resource_Release(nanite_prev_inst_up);
    if (nanite_inst_buf) ID3D12Resource_Release(nanite_inst_buf);
    if (nanite_inst_up) ID3D12Resource_Release(nanite_inst_up);
    if (pcg_scatter_cb) ID3D12Resource_Release(pcg_scatter_cb);
    if (nanite_cull_cb) ID3D12Resource_Release(nanite_cull_cb);
    if (particle_alive_buf) ID3D12Resource_Release(particle_alive_buf);
    if (particles_buf) ID3D12Resource_Release(particles_buf);
    if (particles_zero_up) ID3D12Resource_Release(particles_zero_up);
    if (emitter_buf) ID3D12Resource_Release(emitter_buf);
    if (part_sim_cb) ID3D12Resource_Release(part_sim_cb);
    if (cloth_buf) ID3D12Resource_Release(cloth_buf);
    if (cloth_init_up) ID3D12Resource_Release(cloth_init_up);
    if (restir_buf) ID3D12Resource_Release(restir_buf);
    if (restir_tmp_buf) ID3D12Resource_Release(restir_tmp_buf);
    if (vsm_flags_buf) ID3D12Resource_Release(vsm_flags_buf);
    if (counter_buf) ID3D12Resource_Release(counter_buf);
    if (out_cmds_buf) ID3D12Resource_Release(out_cmds_buf);
    if (tile_depth_buf) ID3D12Resource_Release(tile_depth_buf);
    if (hiz_max_buf) ID3D12Resource_Release(hiz_max_buf);
    if (zero_up) ID3D12Resource_Release(zero_up);
    if (hiz_init_up) ID3D12Resource_Release(hiz_init_up);
    if (sdf_occluders_buf) ID3D12Resource_Release(sdf_occluders_buf);
    if (bone_palettes_buf) ID3D12Resource_Release(bone_palettes_buf);
    if (skin_weights_buf) ID3D12Resource_Release(skin_weights_buf);
    if (fb_rt_up) ID3D12Resource_Release(fb_rt_up);
    if (fb_normal_up) ID3D12Resource_Release(fb_normal_up);
    if (fb_up) ID3D12Resource_Release(fb_up);
    if (restir_prev_buf) ID3D12Resource_Release(restir_prev_buf);
    if (ind_buf) ID3D12Resource_Release(ind_buf);
    if (cluster_buf) ID3D12Resource_Release(cluster_buf);
    if (light_buf) ID3D12Resource_Release(light_buf);
    if (inst_buf) ID3D12Resource_Release(inst_buf);
    if (cu_buf) ID3D12Resource_Release(cu_buf);
    if (cbuf) ID3D12Resource_Release(cbuf);
    if (ibuf) ID3D12Resource_Release(ibuf);
    if (vbuf) ID3D12Resource_Release(vbuf);
    if (vbuf_up) ID3D12Resource_Release(vbuf_up);

    uint64_t cpu_us = dx12_now_us() - t_cpu_start;
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->gpu_time_us = gpu_us;
        out_stats->cpu_time_us = cpu_us;
        out_stats->instances_drawn = (uint32_t)instance_count;
        out_stats->lights_active = (uint32_t)light_count;
        out_stats->width = width;
        out_stats->height = height;
        out_stats->status = rc;
        out_stats->clusters_drawn = cl_drawn;
        out_stats->clusters_culled = cl_culled;
        uint64_t vram_bytes = (uint64_t)vsm_dim * vsm_dim * 4ull
            + (uint64_t)width * height * (is_esports ? 8ull : 24ull)
            + (is_esports ? 0ull : (uint64_t)hw * hh * 48ull);
        out_stats->vram_used_kb = (uint32_t)(vram_bytes / 1024ull);
        out_stats->svt_resident_pages = g_dx_svt.resident_pages;
        out_stats->render_flags = render_flags;
        out_stats->pass_cull_us       = pass_us[0];
        out_stats->pass_vsm_us        = pass_us[1];
        out_stats->pass_hiz_us        = pass_us[2];
        out_stats->pass_restir_us     = pass_us[3];
        out_stats->pass_gi_ao_us      = pass_us[4];
        out_stats->pass_pbr_us        = pass_us[5];
        out_stats->pass_particles_us  = pass_us[6];
        out_stats->pass_post_us       = pass_us[7];
        out_stats->pass_rt_us         = pass_us[8];
        out_stats->pass_nanite_hw_us  = pass_us[9];
        out_stats->pass_nanite_sw_us  = pass_us[10];
        out_stats->pass_tsr_us        = pass_us[11];
        out_stats->rt_mode            = rt_mode;
        out_stats->rt_blas_count      = rt_blas_count;
        out_stats->rt_tlas_instances  = rt_tlas_instances;
        out_stats->nanite_sw_clusters = nanite_sw_clusters;
        out_stats->nanite_hw_clusters = nanite_hw_clusters;
        out_stats->nanite_tris_drawn  = nanite_tris_drawn;
        out_stats->nb_svt_vram_kb     = g_dx_nb_svt_vram_kb;
        out_stats->mt_worker_threads  = dx12_detect_mt_workers();
        out_stats->pcg_instances_emitted = pcg_instances_emitted;
        out_stats->pcg_pad0           = 0u;
    }
    return rc;
}
#endif

int32_t pora_dx12_render_png(
    const FrameUniforms *uniforms,
    const DrawInstance *instances,
    size_t instance_count,
    const PointLightGpu *lights,
    size_t light_count,
    uint32_t width,
    uint32_t height,
    const char *shader_dir,
    const char *out_path,
    PoraDx12RenderStats *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!uniforms || !shader_dir || !out_path || width == 0 || height == 0) return -1;
#if !defined(_WIN32)
    (void)instances; (void)instance_count; (void)lights; (void)light_count;
    if (out_stats) out_stats->status = -99;
    return -99;
#else
    PoraDx12Runtime rt;
    int init_rc = dx12_runtime_init(&rt, shader_dir);
    if (init_rc != 0) {
        if (out_stats) {
            out_stats->width = width;
            out_stats->height = height;
            out_stats->status = init_rc;
        }
        return init_rc;
    }
    int32_t rc = dx12_render_frame_core(
        &rt, uniforms, instances, instance_count, lights, light_count,
        width, height, out_path, NULL, out_stats
    );
    dx12_runtime_destroy(&rt);
    return rc;
#endif
}

uint64_t pora_dx12_device_name(uint8_t *dst, size_t dst_len) {
    const char *msg = "DirectX 12 shim (non-Windows host)";
#if defined(_WIN32)
    msg = "DirectX 12 Native / WARP";
#endif
    size_t len = strlen(msg);
    if (len > dst_len) len = dst_len;
    if (dst && len > 0) memcpy(dst, msg, len);
    return (uint64_t)len;
}

// =================================================================================================
// Wave 7 Windows Native Interactive Windowing: Win32 `CreateWindowExW` + DXGI 1.5
// `CreateSwapChainForHwnd` (`FLIP_DISCARD`, `ALLOW_TEARING` VRR) + `PeekMessageW` + seamless
// Headless CI Fallback (`PORA_DX_WIN_BACKEND_HEADLESS = 6`).
// =================================================================================================
#if defined(_WIN32)

typedef struct {
    uint32_t backend_kind;
    uint32_t width;
    uint32_t height;
    uint32_t flags;
    int tearing_enabled;
    int resize_pending;

    PoraDx12Runtime rt;
    HWND hwnd;
    IDXGISwapChain3 *swapchain;
    ID3D12Resource *backbufs[3];

    uint8_t key_w, key_s, key_a, key_d, key_dash;
    uint32_t diag_mode;
    uint32_t reload_pending;
    uint32_t quit_requested;
} PoraDx12Window;

static LRESULT CALLBACK pora_dx12_wndproc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    PoraDx12Window *w = (PoraDx12Window *)(uintptr_t)GetWindowLongPtrW(hwnd, GWLP_USERDATA);
    if (w) {
        switch (msg) {
            case WM_CLOSE:
            case WM_DESTROY:
                w->quit_requested = 1u;
                return 0;
            case WM_KILLFOCUS:
                w->key_w = w->key_s = w->key_a = w->key_d = w->key_dash = 0u;
                break;
            case WM_SIZE: {
                UINT nw = LOWORD(lp);
                UINT nh = HIWORD(lp);
                if (nw > 0u && nh > 0u && (nw != w->width || nh != w->height)) {
                    w->width = nw;
                    w->height = nh;
                    w->resize_pending = 1;
                }
                break;
            }
            case WM_KEYDOWN:
            case WM_SYSKEYDOWN:
            case WM_KEYUP:
            case WM_SYSKEYUP: {
                uint8_t down = (msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN) ? 1u : 0u;
                switch (wp) {
                    case 'W': case VK_UP:    w->key_w = down; break;
                    case 'S': case VK_DOWN:  w->key_s = down; break;
                    case 'A': case VK_LEFT:  w->key_a = down; break;
                    case 'D': case VK_RIGHT: w->key_d = down; break;
                    case VK_SPACE:           w->key_dash = down; break;
                    case 'R':                if (down) w->reload_pending = 1u; break;
                    case VK_ESCAPE:          if (down) w->quit_requested = 1u; break;
                    default:
                        if (down) {
                            if (wp >= '1' && wp <= '9') w->diag_mode = (uint32_t)(wp - '0');
                            else if (wp == '0') w->diag_mode = 0u;
                            else if (wp == VK_OEM_MINUS) w->diag_mode = 10u;
                            else if (wp == VK_OEM_PLUS) w->diag_mode = 11u;
                            else if (wp == VK_OEM_4) w->diag_mode = 12u;
                            else if (wp == VK_OEM_6) w->diag_mode = 13u;
                        }
                        break;
                }
                return 0;
            }
            default:
                break;
        }
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static void dx12_win_flush_queue(PoraDx12Window *w) {
    if (!w || !w->rt.dev || !w->rt.queue) return;
    ID3D12Fence *fence = NULL;
    if (FAILED(ID3D12Device_CreateFence(w->rt.dev, 0, D3D12_FENCE_FLAG_NONE, &IID_ID3D12Fence, (void **)&fence)) || !fence) {
        return;
    }
    HANDLE ev = CreateEventA(NULL, FALSE, FALSE, NULL);
    if (ev) {
        if (SUCCEEDED(ID3D12CommandQueue_Signal(w->rt.queue, fence, 1))
         && SUCCEEDED(ID3D12Fence_SetEventOnCompletion(fence, 1, ev))) {
            WaitForSingleObject(ev, INFINITE);
        }
        CloseHandle(ev);
    }
    ID3D12Fence_Release(fence);
}

static void dx12_win_release_backbufs(PoraDx12Window *w) {
    for (uint32_t i = 0; i < 3u; i++) {
        if (w->backbufs[i]) {
            ID3D12Resource_Release(w->backbufs[i]);
            w->backbufs[i] = NULL;
        }
    }
}

static int dx12_win_fetch_backbufs(PoraDx12Window *w) {
    for (uint32_t i = 0; i < 3u; i++) {
        if (FAILED(IDXGISwapChain3_GetBuffer(w->swapchain, i, &IID_ID3D12Resource, (void **)&w->backbufs[i])) || !w->backbufs[i]) {
            dx12_win_release_backbufs(w);
            return -1;
        }
    }
    return 0;
}

static int dx12_win_try_win32_swapchain(PoraDx12Window *w, uint32_t width, uint32_t height, const char *title, uint32_t flags) {
    if (!GetDesktopWindow()) return -1;
    HINSTANCE hinst = GetModuleHandleW(NULL);
    const wchar_t *cls_name = L"PoraEngineDx12WindowClass";
    WNDCLASSEXW wc;
    memset(&wc, 0, sizeof(wc));
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = pora_dx12_wndproc;
    wc.hInstance = hinst;
    wc.lpszClassName = cls_name;
    if (!RegisterClassExW(&wc) && GetLastError() != ERROR_CLASS_ALREADY_EXISTS) return -2;

    wchar_t wtitle[256];
    memset(wtitle, 0, sizeof(wtitle));
    if (title && title[0] != '\0') {
        MultiByteToWideChar(CP_UTF8, 0, title, -1, wtitle, 255);
    } else {
        static const wchar_t kDefaultTitle[] = L"Pora Engine";
        memcpy(wtitle, kDefaultTitle, sizeof(kDefaultTitle));
    }

    RECT rc = { 0, 0, (LONG)width, (LONG)height };
    DWORD style = WS_OVERLAPPEDWINDOW;
    AdjustWindowRect(&rc, style, FALSE);
    w->hwnd = CreateWindowExW(
        0, cls_name, wtitle, style, CW_USEDEFAULT, CW_USEDEFAULT,
        rc.right - rc.left, rc.bottom - rc.top, NULL, NULL, hinst, NULL
    );
    if (!w->hwnd) return -3;
    SetWindowLongPtrW(w->hwnd, GWLP_USERDATA, (LONG_PTR)(uintptr_t)w);

    IDXGIFactory2 *f2 = NULL;
    if (FAILED(IDXGIFactory6_QueryInterface(w->rt.factory, &IID_IDXGIFactory2, (void **)&f2)) || !f2) {
        return -4;
    }

    int want_tear = ((flags & PORA_DX_WIN_FLAG_VRR_TEARING) != 0u && w->rt.allow_tearing != 0) ? 1 : 0;
    DXGI_SWAP_CHAIN_DESC1 scd;
    memset(&scd, 0, sizeof(scd));
    scd.Width = width;
    scd.Height = height;
    scd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    scd.SampleDesc.Count = 1;
    scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    scd.BufferCount = 3;
    scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    scd.Flags = want_tear ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u;

    IDXGISwapChain1 *sc1 = NULL;
    HRESULT hr = IDXGIFactory2_CreateSwapChainForHwnd(f2, (IUnknown *)w->rt.queue, w->hwnd, &scd, NULL, NULL, &sc1);
    if (FAILED(hr) && want_tear) {
        want_tear = 0;
        scd.Flags = 0u;
        hr = IDXGIFactory2_CreateSwapChainForHwnd(f2, (IUnknown *)w->rt.queue, w->hwnd, &scd, NULL, NULL, &sc1);
    }
    IDXGIFactory2_MakeWindowAssociation(f2, w->hwnd, DXGI_MWA_NO_ALT_ENTER);
    IDXGIFactory2_Release(f2);
    if (FAILED(hr) || !sc1) return -5;

    hr = IDXGISwapChain1_QueryInterface(sc1, &IID_IDXGISwapChain3, (void **)&w->swapchain);
    IDXGISwapChain1_Release(sc1);
    if (FAILED(hr) || !w->swapchain) return -6;
    if (dx12_win_fetch_backbufs(w) != 0) return -7;

    w->tearing_enabled = want_tear;
    w->width = width;
    w->height = height;
    ShowWindow(w->hwnd, (flags & PORA_DX_WIN_FLAG_ACTIVATE) ? SW_SHOW : SW_SHOWNOACTIVATE);
    w->backend_kind = PORA_DX_WIN_BACKEND_WIN32_VRR;
    return 0;
}

#endif

uint64_t pora_dx12_win_open(
    uint32_t width,
    uint32_t height,
    const char *title,
    const char *shader_dir,
    uint32_t flags
) {
#if !defined(_WIN32)
    (void)width; (void)height; (void)title; (void)shader_dir; (void)flags;
    return 0;
#else
    if (width == 0u || height == 0u || width > 8192u || height > 8192u) return 0;
    const char *sdir = (shader_dir && shader_dir[0] != '\0') ? shader_dir : "out/shaders";

    PoraDx12Window *w = (PoraDx12Window *)calloc(1, sizeof(PoraDx12Window));
    if (!w) return 0;
    w->width = width;
    w->height = height;
    w->flags = flags;

    if (dx12_runtime_init(&w->rt, sdir) != 0) {
        free(w);
        return 0;
    }

    const char *env_hl = getenv("PORA_HEADLESS");
    int force_headless = (env_hl && env_hl[0] != '\0' && strcmp(env_hl, "0") != 0) ? 1 : 0;

    int opened = 0;
    if (!force_headless) {
        if (dx12_win_try_win32_swapchain(w, width, height, title, flags) == 0) {
            opened = 1;
        } else {
            dx12_win_release_backbufs(w);
            if (w->swapchain) { IDXGISwapChain3_Release(w->swapchain); w->swapchain = NULL; }
            if (w->hwnd) { DestroyWindow(w->hwnd); w->hwnd = NULL; }
        }
    }
    if (!opened && (flags & PORA_DX_WIN_FLAG_HEADLESS_OK) != 0u) {
        w->backend_kind = PORA_DX_WIN_BACKEND_HEADLESS;
        opened = 1;
    }
    if (!opened) {
        dx12_runtime_destroy(&w->rt);
        free(w);
        return 0;
    }
    return (uint64_t)(uintptr_t)w;
#endif
}

int32_t pora_dx12_win_poll(uint64_t win_handle, PoraDx12WindowInput *out_input) {
    if (!out_input) return -1;
    memset(out_input, 0, sizeof(*out_input));
#if !defined(_WIN32)
    (void)win_handle;
    out_input->quit_requested = 1u;
    return -99;
#else
    if (win_handle == 0u) { out_input->quit_requested = 1u; return -1; }
    PoraDx12Window *w = (PoraDx12Window *)(uintptr_t)win_handle;
    if (w->hwnd) {
        MSG msg;
        while (PeekMessageW(&msg, w->hwnd, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    out_input->move_x = (float)w->key_d - (float)w->key_a;
    out_input->move_z = (float)w->key_w - (float)w->key_s;
    out_input->dash = w->key_dash;
    out_input->diag_mode = w->diag_mode;
    out_input->reload_requested = w->reload_pending;
    w->reload_pending = 0u;
    out_input->quit_requested = w->quit_requested;
    out_input->width = w->width;
    out_input->height = w->height;
    return 0;
#endif
}

int32_t pora_dx12_win_present(
    uint64_t win_handle,
    const FrameUniforms *uniforms,
    const DrawInstance *instances,
    size_t instance_count,
    const PointLightGpu *lights,
    size_t light_count,
    PoraDx12RenderStats *out_stats
) {
#if !defined(_WIN32)
    (void)win_handle; (void)uniforms; (void)instances; (void)instance_count;
    (void)lights; (void)light_count;
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->status = -99;
    }
    return -99;
#else
    if (win_handle == 0u || !uniforms) {
        if (out_stats) { memset(out_stats, 0, sizeof(*out_stats)); out_stats->status = -1; }
        return -1;
    }
    PoraDx12Window *w = (PoraDx12Window *)(uintptr_t)win_handle;
    if (w->backend_kind == PORA_DX_WIN_BACKEND_HEADLESS || !w->swapchain) {
        return dx12_render_frame_core(
            &w->rt, uniforms, instances, instance_count, lights, light_count,
            w->width, w->height, NULL, NULL, out_stats
        );
    }
    if (w->resize_pending) {
        dx12_win_flush_queue(w);
        dx12_win_release_backbufs(w);
        UINT sc_flags = w->tearing_enabled ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u;
        if (FAILED(IDXGISwapChain3_ResizeBuffers(w->swapchain, 3u, w->width, w->height, DXGI_FORMAT_R8G8B8A8_UNORM, sc_flags))
         || dx12_win_fetch_backbufs(w) != 0) {
            if (out_stats) { memset(out_stats, 0, sizeof(*out_stats)); out_stats->status = -32; }
            return -32;
        }
        w->resize_pending = 0;
    }
    UINT bb_idx = IDXGISwapChain3_GetCurrentBackBufferIndex(w->swapchain);
    if (bb_idx >= 3u || !w->backbufs[bb_idx]) return -33;
    int32_t rc = dx12_render_frame_core(
        &w->rt, uniforms, instances, instance_count, lights, light_count,
        w->width, w->height, NULL, w->backbufs[bb_idx], out_stats
    );
    if (rc != 0) return rc;
    UINT sync_interval = w->tearing_enabled ? 0u : 1u;
    UINT present_flags = w->tearing_enabled ? DXGI_PRESENT_ALLOW_TEARING : 0u;
    HRESULT phr = IDXGISwapChain3_Present(w->swapchain, sync_interval, present_flags);
    return SUCCEEDED(phr) ? 0 : -34;
#endif
}

void pora_dx12_win_close(uint64_t win_handle) {
#if !defined(_WIN32)
    (void)win_handle;
#else
    if (win_handle == 0u) return;
    PoraDx12Window *w = (PoraDx12Window *)(uintptr_t)win_handle;
    dx12_win_flush_queue(w);
    dx12_win_release_backbufs(w);
    if (w->swapchain) IDXGISwapChain3_Release(w->swapchain);
    if (w->hwnd) DestroyWindow(w->hwnd);
    dx12_runtime_destroy(&w->rt);
    free(w);
#endif
}

uint32_t pora_dx12_win_backend_kind(uint64_t win_handle) {
#if !defined(_WIN32)
    (void)win_handle;
    return PORA_DX_WIN_BACKEND_NONE;
#else
    if (win_handle == 0u) return PORA_DX_WIN_BACKEND_NONE;
    PoraDx12Window *w = (PoraDx12Window *)(uintptr_t)win_handle;
    return w->backend_kind;
#endif
}

// Text of the failure behind the last failed render/window open (e.g. the missing shader file); empty when none.
uint64_t pora_dx12_last_error(uint8_t *dst, size_t dst_len) {
    return pora_gpu_error_copy(dst, dst_len);
}
