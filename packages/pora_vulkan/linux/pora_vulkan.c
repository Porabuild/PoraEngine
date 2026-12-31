// Pora Engine — Wave 4 Vulkan 1.4 Native GPU-Driven Backend (`packages/pora_vulkan/linux/pora_vulkan.c`)
// Consumes Blood-generated `pora_abi_gen.h` (320B/64B/32B `_Static_assert`) and Slang-compiled
// SPIR-V 1.6 (`arena_pbr.spv`, `mega_geometry.spv`, `vsm_shadow.spv`, `hiz_downsample.spv`,
// `radiance_cascades_gi.spv`, `post_agx_bloom.spv`) via Vulkan 1.3/1.4 Dynamic Rendering (Lavapipe-safe!):
//   - Unified 64-mesh GpuMeshPool (32B VertexGpu + MeshletClusterGpu) + uploaded SVT Atlas
//   - Full 7-pass Wave 4 pipeline matching Metal 4 & DX12 1:1 for CI cross-backend parity:
//     Pass 0: `mega_cull_cs` (monotone DAG + Hi-Z occlusion culling + indirect draw args)
//     Pass 1: 2048x2048 D32F VSM Atlas (`vsm_depth_vs` + `vkCmdDrawIndexedIndirect`)
//     Pass 2: 1x D32F Depth Prepass (`arena_vs`) + `hiz_downsample_cs` + `vsm_feedback_cs`
//     Pass 3: 2-pass GPU ReSTIR DI MegaLights (`megalights_restir_cs` RIS+Temporal -> 3x3 Spatial)
//     Pass 4: 4-Cascade Radiance Cascades GI + 4-Dir GTAO (`rc_gtao_cs` -> `rc_cascade_merge_cs`)
//     Pass 5: 4x MSAA FP16 HDR Primary PBR (`sky_vs/fs` + `arena_vs/fs` via `vkCmdDrawIndexedIndirect`)
//     Pass 6: 5-Mip Dual-Kawase Bloom (Karis filter) + Volumetric Fog/Shafts + Troy Sobotka AgX (`post_agx_vs/fs`)
#if defined(__linux__) && !defined(_DEFAULT_SOURCE)
#define _DEFAULT_SOURCE 1  // `stat` / `readlink` under strict `-std=c23`
#endif
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "pora_abi_gen.h"
#include "pora_png_geom.h"
#include "pora_shader_dir.h"
#include "pora_turn.h"

_Static_assert(sizeof(FrameUniforms) == 400, "Vulkan FrameUniforms v8 ABI mismatch");
_Static_assert(sizeof(DrawInstance) == 64, "Vulkan DrawInstance ABI mismatch");
_Static_assert(sizeof(PointLightGpu) == 32, "Vulkan PointLightGpu ABI mismatch");
_Static_assert(sizeof(VertexGpu) == 32, "Vulkan VertexGpu ABI mismatch");
_Static_assert(sizeof(MeshDescriptorGpu) == 32, "Vulkan MeshDescriptorGpu ABI mismatch");
_Static_assert(sizeof(MeshletClusterGpu) == 64, "Vulkan MeshletClusterGpu ABI mismatch");
_Static_assert(sizeof(SvtFeedbackGpu) == 16, "Vulkan SvtFeedbackGpu ABI mismatch");
_Static_assert(sizeof(NaniteClusterGpu) == 96, "Vulkan NaniteClusterGpu v8 ABI mismatch");
_Static_assert(sizeof(NaniteDrawTaskGpu) == 16, "Vulkan NaniteDrawTaskGpu v8 ABI mismatch");
_Static_assert(sizeof(NanitePrevInstanceGpu) == 32, "Vulkan NanitePrevInstanceGpu v8 ABI mismatch");
_Static_assert(sizeof(NbSvtBlockGpu) == 16, "Vulkan NbSvtBlockGpu v8 ABI mismatch");
_Static_assert(sizeof(NbSvtWeightsGpu) == 64, "Vulkan NbSvtWeightsGpu v8 ABI mismatch");

#define PORA_VK_FLAG_MEGA_GEOM        1u
#define PORA_VK_FLAG_VSM              2u
#define PORA_VK_FLAG_RESTIR           4u
#define PORA_VK_FLAG_RC_GI_AO         8u
#define PORA_VK_FLAG_HDR_POST         16u
#define PORA_VK_FLAG_SVT_ATLAS        32u
#define PORA_VK_FLAG_SVT_NORMAL       64u
#define PORA_VK_FLAG_GPU_PARTICLES    128u
#define PORA_VK_FLAG_SSR              256u
#define PORA_VK_FLAG_CLUSTER_INDIRECT 512u
#define PORA_VK_FLAG_GPU_SKINNING        1024u
#define PORA_VK_FLAG_RT_SHADOWS_REFL     2048u
#define PORA_VK_FLAG_HW_RT_ACTIVE        4096u
#define PORA_VK_FLAG_COMPETITIVE_ESPORTS 8192u
#define PORA_VK_FLAG_NANITE_VISBUF       16384u
#define PORA_VK_FLAG_NB_SVT              32768u
#define PORA_VK_FLAG_TSR_MOTION          65536u
#define PORA_VK_FLAG_GPU_PCG             131072u
#define PORA_VK_MAX_NB_SVT_MATERIALS     16u
#define PORA_VK_PCG_GRID_DIM             24u
#define PORA_VK_PCG_MAX_INSTANCES        576u
#define PORA_VK_PCG_COUNTER_SLOT         144u
#define PORA_VK_MAX_NANITE_VIS_CLUSTERS  16384u
#define PORA_VK_NANITE_COUNTERS_UINTS    16384u
#define PORA_VK_NANITE_SKIN_SCRATCH_V    (8192u * 64u)
#define PORA_VK_VSM_DIM                  2048u
#define PORA_VK_VSM_ESPORTS_DIM          1024u
#define PORA_VK_VSM_PAGES             256u
#define PORA_VK_RESTIR_COLS           120u
#define PORA_VK_RESTIR_ROWS           68u
#define PORA_VK_RESTIR_TILES          (PORA_VK_RESTIR_COLS * PORA_VK_RESTIR_ROWS)
#define PORA_VK_BLOOM_MIPS            5u
#define PORA_VK_MAX_LIGHTS            1024u
#define PORA_VK_MAX_PARTICLES         4096u
#define PORA_VK_MAX_EMITTERS          16u
#define PORA_VK_MAX_SKIN_BONES        4096u
#define PORA_VK_MAX_SDF_OCCLUDERS     128u
#define PORA_VK_GPU_CLOTH_VERTS       64u
#define PORA_VK_MAX_WORLD_CLUSTERS    4096u
#define PORA_VK_RT_MODE_OFF           0u
#define PORA_VK_RT_MODE_SW_SDF        1u
#define PORA_VK_RT_MODE_HW_VULKAN     3u
#define PORA_VK_RT_POLICY_AUTO        0u
#define PORA_VK_RT_POLICY_FORCE_SW    1u
#define PORA_VK_RT_POLICY_FORCE_HW    2u
#define PORA_VK_RT_POLICY_OFF         3u

#define PORA_VK_WIN_FLAG_ACTIVATE     1u
#define PORA_VK_WIN_FLAG_HEADLESS_OK  2u
#define PORA_VK_WIN_FLAG_VRR_TEARING  4u

#define PORA_VK_WIN_BACKEND_NONE      0u
#define PORA_VK_WIN_BACKEND_WAYLAND   2u
#define PORA_VK_WIN_BACKEND_X11       3u
#define PORA_VK_WIN_BACKEND_HEADLESS  4u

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
} PoraVulkanWindowInput;

_Static_assert(sizeof(PoraVulkanWindowInput) == 52, "Vulkan WindowInput v9 ABI mismatch");

typedef struct {
    uint32_t available;
    uint32_t api_major;
    uint32_t api_minor;
    uint32_t has_mesh_shader;
    uint32_t has_ray_tracing;
    uint32_t has_cooperative_matrix;
    uint32_t has_gpl_zero_stutter;
    uint32_t has_present_timing_vrr;
} PoraVulkanProbeInfo;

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
} PoraVulkanRenderStats;

_Static_assert(sizeof(PoraVulkanRenderStats) == 152, "Vulkan RenderStats v10 ABI mismatch");
_Static_assert(sizeof(ParticleGpu) == 48, "Vulkan ParticleGpu v5 ABI mismatch");
_Static_assert(sizeof(ParticleEmitterGpu) == 32, "Vulkan ParticleEmitterGpu v5 ABI mismatch");
_Static_assert(sizeof(SkinWeightGpu) == 32, "Vulkan SkinWeightGpu v6 ABI mismatch");
_Static_assert(sizeof(BoneMatGpu) == 48, "Vulkan BoneMatGpu v6 ABI mismatch");
_Static_assert(sizeof(DualQuatGpu) == 32, "Vulkan DualQuatGpu v6 ABI mismatch");
_Static_assert(sizeof(SdfOccluderGpu) == 32, "Vulkan SdfOccluderGpu v6 ABI mismatch");

typedef struct {
    float cam_pos_proj_scale[4];
    float error_thresh_counts[4];
    float hiz_dims_cloth[4];
    float world_offset_inst[4];
} PoraVkMegaCullUniforms;

typedef struct {
    uint32_t cluster_id;
    uint32_t instance_id;
    uint32_t first_index;
    uint32_t index_count;
} PoraVkIndirectClusterCmd;

typedef struct {
    uint32_t light_id;
    uint32_t sample_count;
    float weight_sum;
    float target_pdf;
    float final_weight;
    float hit_x;
    float hit_y;
    float hit_z;
} PoraVkLightReservoirGpu;

typedef struct {
    float wind_dt[4];
    float counts_seed[4];
} PoraVkParticleSimUniforms;

typedef struct {
    float pos_inv_mass[4];
    float prev_pos_pad[4];
} PoraVkClothParticleGpu;

typedef struct {
    float proj_err_sw_total[4];
    uint32_t dims_limits[4];
    uint32_t counts_flags[4];
    float reserved_pad[4];
} PoraVkNaniteCullParams;

typedef struct {
    NbSvtWeightsGpu mats[PORA_VK_MAX_NB_SVT_MATERIALS];
    uint32_t atlas_dims[4];
} PoraVkNbSvtWeightsUbo;

_Static_assert(sizeof(PoraVkNaniteCullParams) == 64, "Vulkan NaniteCullParams must be 64B");
_Static_assert(sizeof(PoraVkNbSvtWeightsUbo) == 1040, "Vulkan NbSvtWeightsUbo must be 1040B");
_Static_assert(sizeof(PcgScatterParams) == 64, "Vulkan PcgScatterParams must be 64B");

static uint32_t g_vk_pcg_world_seed_lo = 2026u;
static uint32_t g_vk_pcg_world_seed_hi = 0u;

void pora_vulkan_set_world_seed(uint32_t seed_lo, uint32_t seed_hi) {
    g_vk_pcg_world_seed_lo = (seed_lo == 0u && seed_hi == 0u) ? 2026u : seed_lo;
    g_vk_pcg_world_seed_hi = seed_hi;
}

static void vk_fill_pcg_scatter_params(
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

    out->origin_cell_seed = (blood_f32x4){ snap_x, snap_z, cell_m, (float)(g_vk_pcg_world_seed_lo & 0xFFFFu) };
    out->biome_water_density = (blood_f32x4){ (float)biome_id, water_y, density, max_slope_ny };
    out->grid_dim = PORA_VK_PCG_GRID_DIM;
    out->base_inst_count = (uint32_t)inst_count;
    out->world_seed_lo = g_vk_pcg_world_seed_lo;
    out->world_seed_hi = g_vk_pcg_world_seed_hi;
    out->reeds_mesh_id = reeds_id;
    out->boulder_mesh_id = boulder_id;
    out->pillar_mesh_id = pillar_id;
    out->pcg_flags = 1u;
}

static uint32_t vk_detect_mt_workers(void) {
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
} PoraVkHostMeshPool;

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
} PoraVkHostSvt;

static PoraVkHostMeshPool g_vk_pool = {0};
static PoraVkHostSvt g_vk_svt = {0};
static ParticleEmitterGpu g_vk_emitters[PORA_VK_MAX_EMITTERS] = {0};
static uint32_t g_vk_emitter_count = 0u;
static SkinWeightGpu *g_vk_skin_weights = NULL;
static size_t g_vk_skin_weight_count = 0u;
static BoneMatGpu g_vk_bone_palettes[PORA_VK_MAX_SKIN_BONES] = {0};
static uint32_t g_vk_bone_palette_count = 0u;
static SdfOccluderGpu g_vk_sdf_occluders[PORA_VK_MAX_SDF_OCCLUDERS] = {0};
static uint32_t g_vk_sdf_occluder_count = 0u;
static NaniteClusterGpu *g_vk_nanite_clusters = NULL;
static size_t g_vk_nanite_cluster_count = 0u;
static uint32_t *g_vk_nanite_tris = NULL;
static size_t g_vk_nanite_tri_count = 0u;
static NanitePrevInstanceGpu *g_vk_nanite_prev_insts = NULL;
static size_t g_vk_nanite_prev_inst_count = 0u;
static NbSvtBlockGpu *g_vk_nb_svt_blocks = NULL;
static size_t g_vk_nb_svt_block_count = 0u;
static uint32_t g_vk_nb_svt_blocks_w = 0u;
static uint32_t g_vk_nb_svt_blocks_h = 0u;
static NbSvtWeightsGpu g_vk_nb_svt_weights[PORA_VK_MAX_NB_SVT_MATERIALS] = {0};
static uint32_t g_vk_nb_svt_weight_count = 0u;
static uint32_t g_vk_nb_svt_vram_kb = 0u;
static NanitePrevInstanceGpu g_vk_auto_prev_insts[4096] = {0};
static size_t g_vk_auto_prev_count = 0u;

static uint8_t *vk_read_file(const char *path, size_t *out_len) {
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

int32_t pora_vulkan_abi_verify(void) {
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
        && sizeof(PoraVulkanRenderStats) == 152) ? 0 : -1;
}

int32_t pora_vulkan_upload_mesh_pool(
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
    free(g_vk_pool.verts); g_vk_pool.verts = NULL; g_vk_pool.v_count = 0;
    free(g_vk_pool.indices); g_vk_pool.indices = NULL; g_vk_pool.i_count = 0;
    free(g_vk_pool.clusters); g_vk_pool.clusters = NULL; g_vk_pool.c_count = 0;
    g_vk_pool.mesh_count = 0;

    if (mesh_count == 0u || vertex_count == 0u || index_count == 0u) return 0;

    size_t cm = mesh_count > PORA_MAX_MESH_SLOTS ? PORA_MAX_MESH_SLOTS : mesh_count;
    g_vk_pool.verts = (VertexGpu *)malloc(vertex_count * sizeof(VertexGpu));
    g_vk_pool.indices = (uint32_t *)malloc(index_count * sizeof(uint32_t));
    if (!g_vk_pool.verts || !g_vk_pool.indices) {
        free(g_vk_pool.verts); free(g_vk_pool.indices);
        memset(&g_vk_pool, 0, sizeof(g_vk_pool));
        return -2;
    }
    memcpy(g_vk_pool.verts, vertices, vertex_count * sizeof(VertexGpu));
    memcpy(g_vk_pool.indices, indices, index_count * sizeof(uint32_t));
    g_vk_pool.v_count = vertex_count;
    g_vk_pool.i_count = index_count;

    if (cluster_count > 0u) {
        g_vk_pool.clusters = (MeshletClusterGpu *)malloc(cluster_count * sizeof(MeshletClusterGpu));
        if (!g_vk_pool.clusters) {
            free(g_vk_pool.verts); free(g_vk_pool.indices);
            memset(&g_vk_pool, 0, sizeof(g_vk_pool));
            return -2;
        }
        memcpy(g_vk_pool.clusters, clusters, cluster_count * sizeof(MeshletClusterGpu));
        g_vk_pool.c_count = cluster_count;
    }
    memcpy(g_vk_pool.meshes, meshes, cm * sizeof(MeshDescriptorGpu));
    g_vk_pool.mesh_count = (uint32_t)cm;
    return 0;
}

int32_t pora_vulkan_upload_svt_atlas(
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
    free(g_vk_svt.atlas_rgba);
    free(g_vk_svt.ind_rgba);
    g_vk_svt.atlas_rgba = a_copy;
    g_vk_svt.atlas_w = atlas_width;
    g_vk_svt.atlas_h = atlas_height;
    g_vk_svt.ind_rgba = i_copy;
    g_vk_svt.ind_w = indirection_width;
    g_vk_svt.ind_h = indirection_height;
    g_vk_svt.resident_pages = res_pages;
    g_vk_svt.uploaded = 1;
    return 0;
}

int32_t pora_vulkan_upload_svt_normal_atlas(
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
    free(g_vk_svt.normal_rgba);
    g_vk_svt.normal_rgba = n_copy;
    g_vk_svt.normal_w = width;
    g_vk_svt.normal_h = height;
    g_vk_svt.normal_uploaded = 1;
    return 0;
}

int32_t pora_vulkan_upload_particle_emitters(
    const ParticleEmitterGpu *emitters,
    size_t emitter_count
) {
    if (emitter_count > PORA_VK_MAX_EMITTERS || (emitter_count > 0u && !emitters)) return -1;
    if (emitter_count > 0u) {
        memcpy(g_vk_emitters, emitters, emitter_count * sizeof(ParticleEmitterGpu));
    }
    g_vk_emitter_count = (uint32_t)emitter_count;
    return 0;
}

int32_t pora_vulkan_upload_skin_weights(
    const SkinWeightGpu *weights,
    size_t weight_count
) {
    if (weight_count > 0u && !weights) return -1;
    free(g_vk_skin_weights);
    g_vk_skin_weights = NULL;
    g_vk_skin_weight_count = 0u;
    if (weight_count == 0u) return 0;
    g_vk_skin_weights = (SkinWeightGpu *)malloc(weight_count * sizeof(SkinWeightGpu));
    if (!g_vk_skin_weights) return -2;
    memcpy(g_vk_skin_weights, weights, weight_count * sizeof(SkinWeightGpu));
    g_vk_skin_weight_count = weight_count;
    return 0;
}

int32_t pora_vulkan_upload_bone_palettes(
    const BoneMatGpu *bones,
    size_t bone_count
) {
    if (bone_count > PORA_VK_MAX_SKIN_BONES || (bone_count > 0u && !bones)) return -1;
    if (bone_count > 0u) {
        memcpy(g_vk_bone_palettes, bones, bone_count * sizeof(BoneMatGpu));
    }
    g_vk_bone_palette_count = (uint32_t)bone_count;
    return 0;
}

int32_t pora_vulkan_upload_sdf_occluders(
    const SdfOccluderGpu *occluders,
    size_t occluder_count
) {
    if (occluder_count > PORA_VK_MAX_SDF_OCCLUDERS || (occluder_count > 0u && !occluders)) return -1;
    if (occluder_count > 0u) {
        memcpy(g_vk_sdf_occluders, occluders, occluder_count * sizeof(SdfOccluderGpu));
    }
    g_vk_sdf_occluder_count = (uint32_t)occluder_count;
    return 0;
}

int32_t pora_vulkan_upload_nanite_dag(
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
        free(g_vk_nanite_clusters); g_vk_nanite_clusters = NULL; g_vk_nanite_cluster_count = 0u;
        free(g_vk_nanite_tris); g_vk_nanite_tris = NULL; g_vk_nanite_tri_count = 0u;
        free(g_vk_nanite_prev_insts); g_vk_nanite_prev_insts = NULL; g_vk_nanite_prev_inst_count = 0u;
        g_vk_auto_prev_count = 0u;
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
        free(g_vk_nanite_clusters);
        free(g_vk_nanite_tris);
        g_vk_nanite_clusters = nc;
        g_vk_nanite_tris = nt;
        g_vk_nanite_cluster_count = cluster_count;
        g_vk_nanite_tri_count = tri_count;
        g_vk_auto_prev_count = 0u;
    } else if (cluster_count > 0u || tri_count > 0u) {
        return -1;
    }
    if (prev_instance_count > 0u) {
        NanitePrevInstanceGpu *np = (NanitePrevInstanceGpu *)malloc(prev_instance_count * sizeof(NanitePrevInstanceGpu));
        if (!np) return -2;
        memcpy(np, prev_instances, prev_instance_count * sizeof(NanitePrevInstanceGpu));
        free(g_vk_nanite_prev_insts);
        g_vk_nanite_prev_insts = np;
        g_vk_nanite_prev_inst_count = prev_instance_count;
    }
    return 0;
}

int32_t pora_vulkan_upload_nb_svt_atlas(
    const NbSvtBlockGpu *blocks,
    size_t block_count,
    uint32_t blocks_w,
    uint32_t blocks_h,
    const NbSvtWeightsGpu *weights,
    size_t weight_count
) {
    if ((block_count > 0u && !blocks) || (weight_count > 0u && !weights) ||
        weight_count > PORA_VK_MAX_NB_SVT_MATERIALS) {
        return -1;
    }
    free(g_vk_nb_svt_blocks); g_vk_nb_svt_blocks = NULL;
    g_vk_nb_svt_block_count = 0u;
    g_vk_nb_svt_blocks_w = 0u;
    g_vk_nb_svt_blocks_h = 0u;
    g_vk_nb_svt_weight_count = 0u;
    g_vk_nb_svt_vram_kb = 0u;
    if (block_count == 0u || blocks_w == 0u || blocks_h == 0u) return 0;
    if ((uint64_t)blocks_w * (uint64_t)blocks_h > (uint64_t)block_count) return -1;
    g_vk_nb_svt_blocks = (NbSvtBlockGpu *)malloc(block_count * sizeof(NbSvtBlockGpu));
    if (!g_vk_nb_svt_blocks) return -2;
    memcpy(g_vk_nb_svt_blocks, blocks, block_count * sizeof(NbSvtBlockGpu));
    g_vk_nb_svt_block_count = block_count;
    g_vk_nb_svt_blocks_w = blocks_w;
    g_vk_nb_svt_blocks_h = blocks_h;
    if (weight_count > 0u) {
        memcpy(g_vk_nb_svt_weights, weights, weight_count * sizeof(NbSvtWeightsGpu));
        g_vk_nb_svt_weight_count = (uint32_t)weight_count;
    }
    size_t total_b = block_count * sizeof(NbSvtBlockGpu) + weight_count * sizeof(NbSvtWeightsGpu);
    g_vk_nb_svt_vram_kb = (uint32_t)((total_b + 1023u) / 1024u);
    (void)g_vk_nanite_cluster_count; (void)g_vk_nanite_tri_count; (void)g_vk_nanite_prev_inst_count;
    (void)g_vk_nb_svt_block_count; (void)g_vk_nb_svt_blocks_w; (void)g_vk_nb_svt_blocks_h;
    (void)g_vk_nb_svt_weight_count; (void)g_vk_nb_svt_vram_kb;
    (void)g_vk_auto_prev_insts; (void)g_vk_auto_prev_count;
    (void)vk_detect_mt_workers;
    (void)vk_fill_pcg_scatter_params;
    return 0;
}

int32_t pora_vulkan_validate_spv(const char *spv_path) {
    size_t len = 0;
    uint8_t *bytes = vk_read_file(spv_path, &len);
    if (!bytes) return -1;
    int32_t rc = 0;
    if (len < 20u || (len & 3u) != 0u) {
        rc = -2;
    } else {
        uint32_t magic = 0;
        memcpy(&magic, bytes, 4);
        if (magic != 0x07230203u) rc = -3;
    }
    free(bytes);
    return rc;
}

int32_t pora_vulkan_selftest_geom_png(const char *tmp_png_path) {
    PoraGeomData geom;
    pora_geom_build(&geom);
    int ok = (geom.v_count > 600u && geom.i_count > 2000u && geom.c_count >= 6u && geom.ranges[1].index_count > 100u);
    pora_geom_free(&geom);
    if (!ok) return -1;
    char auto_path[512];
    const char *path = tmp_png_path;
    int unlink_after = 0;
    if (!path || !path[0]) {
        const char *td = getenv("TMPDIR");
        if (!td || !td[0]) td = getenv("TEMP");
        if (!td || !td[0]) td = "/tmp";
        snprintf(auto_path, sizeof(auto_path), "%s/pora_vk_selftest.png", td);
        path = auto_path;
        unlink_after = 1;
    }
    uint8_t px[16 * 16 * 4];
    for (uint32_t i = 0; i < 16u * 16u; i++) {
        px[i * 4 + 0] = 64u;
        px[i * 4 + 1] = 140u;
        px[i * 4 + 2] = 220u;
        px[i * 4 + 3] = 255u;
    }
    if (pora_write_rgba_png(px, 16u, 16u, path) != 0) return -2;
    size_t flen = 0;
    uint8_t *fb = vk_read_file(path, &flen);
    int valid_png = (fb && flen > 64u && fb[0] == 137u && fb[1] == 80u && fb[2] == 78u && fb[3] == 71u);
    free(fb);
    if (unlink_after) remove(path);
    return valid_png ? 0 : -3;
}

#if defined(__linux__) && defined(__has_include)
#  if __has_include(<vulkan/vulkan.h>)
#    define PORA_HAS_VULKAN_HEADERS 1
#    include <dlfcn.h>
#    include <poll.h>
#    include <unistd.h>
#    include <vulkan/vulkan.h>
#    if defined(VK_KHR_acceleration_structure) && defined(VK_KHR_ray_query)
#      define PORA_VK_HAS_RT_HEADERS 1
#    else
#      define PORA_VK_HAS_RT_HEADERS 0
#    endif
#  endif
#endif

#ifndef PORA_HAS_VULKAN_HEADERS
#  define PORA_HAS_VULKAN_HEADERS 0
#endif

#if PORA_HAS_VULKAN_HEADERS

static uint64_t vk_now_us(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (uint64_t)ts.tv_sec * 1000000ull + (uint64_t)ts.tv_nsec / 1000ull;
}

static void vk_dlsym_assign(void *lib, const char *name, void *dst_fn) {
    void *sym = lib ? dlsym(lib, name) : NULL;
    memcpy(dst_fn, &sym, sizeof(void *));
}

static uint32_t vk_find_mem_type(
    const VkPhysicalDeviceMemoryProperties *mp,
    uint32_t type_bits,
    VkMemoryPropertyFlags req
) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) && ((mp->memoryTypes[i].propertyFlags & req) == req)) {
            return i;
        }
    }
    return UINT32_MAX;
}

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    VkDeviceSize size;
} VkBufAlloc;

static int vk_create_buffer_ex(
    VkDevice dev,
    const VkPhysicalDeviceMemoryProperties *mp,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags props,
    int need_bda,
    VkBufAlloc *out
) {
    memset(out, 0, sizeof(*out));
    out->size = size > 0 ? size : 64u;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = out->size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer(dev, &bci, NULL, &out->buf) != VK_SUCCESS) return -1;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, out->buf, &mr);
    uint32_t mt = vk_find_mem_type(mp, mr.memoryTypeBits, props);
    if (mt == UINT32_MAX && props == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
        mt = vk_find_mem_type(mp, mr.memoryTypeBits, 0);
    }
    if (mt == UINT32_MAX) { vkDestroyBuffer(dev, out->buf, NULL); out->buf = VK_NULL_HANDLE; return -2; }
    VkMemoryAllocateFlagsInfo mafi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = need_bda ? &mafi : NULL,
        .allocationSize = mr.size,
        .memoryTypeIndex = mt,
    };
    if (vkAllocateMemory(dev, &mai, NULL, &out->mem) != VK_SUCCESS) {
        vkDestroyBuffer(dev, out->buf, NULL);
        out->buf = VK_NULL_HANDLE;
        return -3;
    }
    if (vkBindBufferMemory(dev, out->buf, out->mem, 0) != VK_SUCCESS) {
        vkFreeMemory(dev, out->mem, NULL);
        vkDestroyBuffer(dev, out->buf, NULL);
        memset(out, 0, sizeof(*out));
        return -4;
    }
    return 0;
}

static int vk_create_buffer(
    VkDevice dev,
    const VkPhysicalDeviceMemoryProperties *mp,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags props,
    VkBufAlloc *out
) {
    return vk_create_buffer_ex(dev, mp, size, usage, props, 0, out);
}

#if PORA_VK_HAS_RT_HEADERS
static VkDeviceAddress vk_get_buf_bda(VkDevice dev, VkBuffer buf) {
    VkBufferDeviceAddressInfo bdai = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = buf,
    };
    return vkGetBufferDeviceAddress(dev, &bdai);
}
#endif

static int vk_upload_buffer(VkDevice dev, const VkBufAlloc *b, const void *src, VkDeviceSize bytes) {
    if (!b || !b->mem) return -1;
    void *mapped = NULL;
    if (vkMapMemory(dev, b->mem, 0, bytes, 0, &mapped) != VK_SUCCESS || !mapped) return -2;
    if (src) memcpy(mapped, src, (size_t)bytes);
    else memset(mapped, 0, (size_t)bytes);
    vkUnmapMemory(dev, b->mem);
    return 0;
}

static void vk_destroy_buffer(VkDevice dev, VkBufAlloc *b) {
    if (b->buf) vkDestroyBuffer(dev, b->buf, NULL);
    if (b->mem) vkFreeMemory(dev, b->mem, NULL);
    memset(b, 0, sizeof(*b));
}

typedef struct {
    VkImage img;
    VkDeviceMemory mem;
    VkImageView view;
    uint32_t w, h;
} VkImgAlloc;

static int vk_create_image(
    VkDevice dev,
    const VkPhysicalDeviceMemoryProperties *mp,
    uint32_t w,
    uint32_t h,
    VkFormat fmt,
    VkSampleCountFlagBits samples,
    VkImageUsageFlags usage,
    VkImageAspectFlags aspect,
    VkImgAlloc *out
) {
    memset(out, 0, sizeof(*out));
    out->w = w;
    out->h = h;
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = { w, h, 1u },
        .mipLevels = 1u,
        .arrayLayers = 1u,
        .samples = samples,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vkCreateImage(dev, &ici, NULL, &out->img) != VK_SUCCESS) return -1;
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(dev, out->img, &mr);
    uint32_t mt = vk_find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) mt = vk_find_mem_type(mp, mr.memoryTypeBits, 0);
    if (mt == UINT32_MAX) { vkDestroyImage(dev, out->img, NULL); out->img = VK_NULL_HANDLE; return -2; }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = mt,
    };
    if (vkAllocateMemory(dev, &mai, NULL, &out->mem) != VK_SUCCESS) {
        vkDestroyImage(dev, out->img, NULL);
        out->img = VK_NULL_HANDLE;
        return -3;
    }
    if (vkBindImageMemory(dev, out->img, out->mem, 0) != VK_SUCCESS) {
        vkFreeMemory(dev, out->mem, NULL);
        vkDestroyImage(dev, out->img, NULL);
        memset(out, 0, sizeof(*out));
        return -4;
    }
    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = out->img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt,
        .subresourceRange = { aspect, 0, 1, 0, 1 },
    };
    if (vkCreateImageView(dev, &vci, NULL, &out->view) != VK_SUCCESS) {
        vkFreeMemory(dev, out->mem, NULL);
        vkDestroyImage(dev, out->img, NULL);
        memset(out, 0, sizeof(*out));
        return -5;
    }
    return 0;
}

static void vk_destroy_image(VkDevice dev, VkImgAlloc *im) {
    if (im->view) vkDestroyImageView(dev, im->view, NULL);
    if (im->img) vkDestroyImage(dev, im->img, NULL);
    if (im->mem) vkFreeMemory(dev, im->mem, NULL);
    memset(im, 0, sizeof(*im));
}

static void vk_transition_image(
    VkCommandBuffer cmd,
    VkImage img,
    VkImageAspectFlags aspect,
    VkImageLayout old_l,
    VkImageLayout new_l,
    VkAccessFlags src_a,
    VkAccessFlags dst_a,
    VkPipelineStageFlags src_s,
    VkPipelineStageFlags dst_s
) {
    VkImageMemoryBarrier b = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = src_a,
        .dstAccessMask = dst_a,
        .oldLayout = old_l,
        .newLayout = new_l,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = img,
        .subresourceRange = { aspect, 0, 1, 0, 1 },
    };
    vkCmdPipelineBarrier(cmd, src_s, dst_s, 0, 0, NULL, 0, NULL, 1, &b);
}

static void vk_memory_barrier(
    VkCommandBuffer cmd,
    VkAccessFlags src_a,
    VkAccessFlags dst_a,
    VkPipelineStageFlags src_s,
    VkPipelineStageFlags dst_s
) {
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = src_a,
        .dstAccessMask = dst_a,
    };
    vkCmdPipelineBarrier(cmd, src_s, dst_s, 0, 1, &mb, 0, NULL, 0, NULL);
}

// Directory part of `spv_path`, resolved like every other backend (working directory, then the executable).
static int vk_resolve_spv_dir(const char *spv_path, char *dst, size_t cap) {
    char requested[PORA_SHADER_PATH_CAP];
    snprintf(requested, sizeof(requested), "%s", spv_path);
    char *slash = strrchr(requested, '/');
    if (slash) *slash = '\0'; else requested[0] = '\0';
    return pora_resolve_shader_dir(requested, dst, cap);
}

static VkShaderModule vk_load_spv_module(VkDevice dev, const char *path) {
    size_t len = 0;
    uint8_t *bytes = vk_read_file(path, &len);
    if (!bytes || len < 20u || (len & 3u) != 0u) {
        free(bytes);
        return VK_NULL_HANDLE;
    }
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = len,
        .pCode = (const uint32_t *)bytes,
    };
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &smci, NULL, &sm) != VK_SUCCESS) {
        sm = VK_NULL_HANDLE;
    }
    free(bytes);
    return sm;
}

static int vk_make_compute_pso(
    VkDevice dev,
    VkPipelineCache pcache,
    VkPipelineLayout layout,
    VkShaderModule sm,
    const char *entry,
    VkPipeline *out_pso
) {
    VkComputePipelineCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = sm,
            .pName = entry,
        },
        .layout = layout,
    };
    return (vkCreateComputePipelines(dev, pcache, 1, &ci, NULL, out_pso) == VK_SUCCESS && *out_pso != VK_NULL_HANDLE) ? 0 : -1;
}

static int vk_make_dsl_and_layout(
    VkDevice dev,
    const VkDescriptorSetLayoutBinding *bindings,
    uint32_t count,
    VkDescriptorSetLayout *out_dsl,
    VkPipelineLayout *out_layout
) {
    VkDescriptorSetLayoutCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = count,
        .pBindings = bindings,
    };
    if (vkCreateDescriptorSetLayout(dev, &dci, NULL, out_dsl) != VK_SUCCESS) return -1;
    VkPipelineLayoutCreateInfo lci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = out_dsl,
    };
    if (vkCreatePipelineLayout(dev, &lci, NULL, out_layout) != VK_SUCCESS) return -2;
    return 0;
}

static void vk_write_ts(VkCommandBuffer cmd, VkQueryPool qp, VkPipelineStageFlags stage, uint32_t qidx) {
    if (qp != VK_NULL_HANDLE) vkCmdWriteTimestamp(cmd, stage, qp, qidx);
}

static void vk_init_cloth_particles(PoraVkClothParticleGpu *dst, uint32_t count) {
    for (uint32_t i = 0; i < count; i++) {
        uint32_t row = i / 8u;
        uint32_t col = i % 8u;
        float x = ((float)col - 3.5f) * 0.22f;
        float y = 3.85f - (float)row * 0.22f;
        float z = -0.68f;
        float inv_m = (row == 0u) ? 0.0f : 1.0f;
        dst[i] = (PoraVkClothParticleGpu){
            .pos_inv_mass = {x, y, z, inv_m},
            .prev_pos_pad = {x, y, z, (float)col * 0.7f + (float)row * 0.35f},
        };
    }
}

static int vk_inst_is_skinned(const DrawInstance *inst) {
    if (!inst || inst->metal_emit_flash[3] < 4096.0f) return 0;
    uint32_t p = (uint32_t)llroundf(inst->metal_emit_flash[3]);
    return (((p >> 12u) & 0xFFFu) != 0u) ? 1 : 0;
}

static uint32_t vk_build_world_clusters(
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

        int skinned = vk_inst_is_skinned(&instances[i]);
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

int32_t pora_vulkan_probe(PoraVulkanProbeInfo *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
#if PORA_HAS_VULKAN_HEADERS
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "PoraEngine",
        .applicationVersion = VK_MAKE_VERSION(0, 4, 0),
        .pEngineName = "PoraEngine",
        .engineVersion = VK_MAKE_VERSION(0, 4, 0),
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ci, NULL, &inst) != VK_SUCCESS) return -2;

    uint32_t dev_count = 0;
    if (vkEnumeratePhysicalDevices(inst, &dev_count, NULL) == VK_SUCCESS && dev_count > 0) {
        VkPhysicalDevice pd = VK_NULL_HANDLE;
        uint32_t one = 1;
        if (vkEnumeratePhysicalDevices(inst, &one, &pd) == VK_SUCCESS && pd != VK_NULL_HANDLE) {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(pd, &props);
            out->available = 1;
            out->api_major = VK_API_VERSION_MAJOR(props.apiVersion);
            out->api_minor = VK_API_VERSION_MINOR(props.apiVersion);

            uint32_t ext_count = 0;
            if (vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_count, NULL) == VK_SUCCESS && ext_count > 0 && ext_count < 4096) {
                VkExtensionProperties exts[512];
                uint32_t cap = ext_count > 512 ? 512 : ext_count;
                if (vkEnumerateDeviceExtensionProperties(pd, NULL, &cap, exts) == VK_SUCCESS) {
                    int has_rq = 0, has_as = 0;
                    for (uint32_t i = 0; i < cap; i++) {
                        if (strcmp(exts[i].extensionName, "VK_EXT_mesh_shader") == 0) out->has_mesh_shader = 1;
                        if (strcmp(exts[i].extensionName, "VK_KHR_ray_tracing_pipeline") == 0) out->has_ray_tracing = 1;
                        if (strcmp(exts[i].extensionName, "VK_KHR_ray_query") == 0) has_rq = 1;
                        if (strcmp(exts[i].extensionName, "VK_KHR_acceleration_structure") == 0) has_as = 1;
                        if (strcmp(exts[i].extensionName, "VK_KHR_cooperative_matrix") == 0) out->has_cooperative_matrix = 1;
                        if (strcmp(exts[i].extensionName, "VK_EXT_graphics_pipeline_library") == 0) out->has_gpl_zero_stutter = 1;
                        if (strcmp(exts[i].extensionName, "VK_EXT_present_timing") == 0) out->has_present_timing_vrr = 1;
                    }
                    if (has_rq && has_as) out->has_ray_tracing = 1;
                }
            }
        }
    }
    vkDestroyInstance(inst, NULL);
    return out->available ? 0 : -3;
#else
    return -99;
#endif
}

#if PORA_HAS_VULKAN_HEADERS

typedef struct {
    VkInstance inst;
    int owns_inst;
    VkPhysicalDevice pd;
    VkDevice dev;
    VkQueue queue;
    uint32_t gfx_q;
    VkPhysicalDeviceProperties pd_props;
    VkPhysicalDeviceMemoryProperties mem_props;
    VkPipelineCache pcache;
    VkQueryPool qpool;
    VkShaderModule sm_pbr, sm_vsm, sm_mega, sm_hiz, sm_rc, sm_post, sm_particles, sm_rt, sm_rt_hw;
    VkShaderModule sm_nanite_cull, sm_nanite_raster, sm_nanite_shade, sm_nanite_tsr, sm_pcg_scatter;
    int has_vk_hw_rt;
    uint32_t as_scratch_align;
    int full_wave4;
    int full_wave5;
    int full_wave6;
    int full_wave8;
#if PORA_VK_HAS_RT_HEADERS
    PFN_vkCreateAccelerationStructureKHR pfn_create_as;
    PFN_vkDestroyAccelerationStructureKHR pfn_destroy_as;
    PFN_vkGetAccelerationStructureBuildSizesKHR pfn_get_as_build_sizes;
    PFN_vkCmdBuildAccelerationStructuresKHR pfn_cmd_build_as;
    PFN_vkGetAccelerationStructureDeviceAddressKHR pfn_get_as_bda;
#endif
} PoraVkRuntime;

static void vk_runtime_destroy(PoraVkRuntime *rt) {
    if (!rt) return;
    if (rt->dev != VK_NULL_HANDLE) {
        if (rt->qpool) vkDestroyQueryPool(rt->dev, rt->qpool, NULL);
        if (rt->sm_pcg_scatter) vkDestroyShaderModule(rt->dev, rt->sm_pcg_scatter, NULL);
        if (rt->sm_nanite_tsr) vkDestroyShaderModule(rt->dev, rt->sm_nanite_tsr, NULL);
        if (rt->sm_nanite_shade) vkDestroyShaderModule(rt->dev, rt->sm_nanite_shade, NULL);
        if (rt->sm_nanite_raster) vkDestroyShaderModule(rt->dev, rt->sm_nanite_raster, NULL);
        if (rt->sm_nanite_cull) vkDestroyShaderModule(rt->dev, rt->sm_nanite_cull, NULL);
        if (rt->sm_rt_hw) vkDestroyShaderModule(rt->dev, rt->sm_rt_hw, NULL);
        if (rt->sm_rt) vkDestroyShaderModule(rt->dev, rt->sm_rt, NULL);
        if (rt->sm_particles) vkDestroyShaderModule(rt->dev, rt->sm_particles, NULL);
        if (rt->sm_post) vkDestroyShaderModule(rt->dev, rt->sm_post, NULL);
        if (rt->sm_rc) vkDestroyShaderModule(rt->dev, rt->sm_rc, NULL);
        if (rt->sm_hiz) vkDestroyShaderModule(rt->dev, rt->sm_hiz, NULL);
        if (rt->sm_mega) vkDestroyShaderModule(rt->dev, rt->sm_mega, NULL);
        if (rt->sm_vsm) vkDestroyShaderModule(rt->dev, rt->sm_vsm, NULL);
        if (rt->sm_pbr) vkDestroyShaderModule(rt->dev, rt->sm_pbr, NULL);
        if (rt->pcache) vkDestroyPipelineCache(rt->dev, rt->pcache, NULL);
        vkDestroyDevice(rt->dev, NULL);
    }
    if (rt->owns_inst && rt->inst != VK_NULL_HANDLE) {
        vkDestroyInstance(rt->inst, NULL);
    }
    memset(rt, 0, sizeof(*rt));
}

static int vk_runtime_init(
    PoraVkRuntime *rt,
    const char *spv_path,
    VkInstance external_inst,
    VkSurfaceKHR opt_surface,
    int want_swapchain
) {
    memset(rt, 0, sizeof(*rt));
    rt->as_scratch_align = 256u;

    if (external_inst != VK_NULL_HANDLE) {
        rt->inst = external_inst;
        rt->owns_inst = 0;
    } else {
        VkApplicationInfo app = {
            .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
            .pApplicationName = "PoraEngine",
            .applicationVersion = VK_MAKE_VERSION(0, 7, 0),
            .pEngineName = "PoraEngine",
            .engineVersion = VK_MAKE_VERSION(0, 7, 0),
            .apiVersion = VK_API_VERSION_1_3,
        };
        VkInstanceCreateInfo ici = {
            .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            .pApplicationInfo = &app,
        };
        if (vkCreateInstance(&ici, NULL, &rt->inst) != VK_SUCCESS) return -11;
        rt->owns_inst = 1;
    }

    uint32_t dev_count = 0;
    if (vkEnumeratePhysicalDevices(rt->inst, &dev_count, NULL) != VK_SUCCESS || dev_count == 0) {
        vk_runtime_destroy(rt);
        return -12;
    }
    VkPhysicalDevice pds[16];
    uint32_t pick_cap = dev_count > 16 ? 16 : dev_count;
    if (vkEnumeratePhysicalDevices(rt->inst, &pick_cap, pds) != VK_SUCCESS || pick_cap == 0) {
        vk_runtime_destroy(rt);
        return -12;
    }

    PFN_vkGetPhysicalDeviceSurfaceSupportKHR pfn_surf_sup = NULL;
    if (opt_surface != VK_NULL_HANDLE) {
        pfn_surf_sup = (PFN_vkGetPhysicalDeviceSurfaceSupportKHR)vkGetInstanceProcAddr(rt->inst, "vkGetPhysicalDeviceSurfaceSupportKHR");
    }

    VkPhysicalDevice pd = VK_NULL_HANDLE;
    uint32_t gfx_q = UINT32_MAX;
    int best_score = -1;
    for (uint32_t i = 0; i < pick_cap; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pds[i], &p);
        if (VK_API_VERSION_MAJOR(p.apiVersion) < 1 || (VK_API_VERSION_MAJOR(p.apiVersion) == 1 && VK_API_VERSION_MINOR(p.apiVersion) < 3)) {
            continue;
        }
        uint32_t qf_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pds[i], &qf_count, NULL);
        VkQueueFamilyProperties qfs[32];
        uint32_t qf_cap = qf_count > 32 ? 32 : qf_count;
        vkGetPhysicalDeviceQueueFamilyProperties(pds[i], &qf_cap, qfs);
        uint32_t cand_q = UINT32_MAX;
        for (uint32_t qi = 0; qi < qf_cap; qi++) {
            if ((qfs[qi].queueFlags & VK_QUEUE_GRAPHICS_BIT) && (qfs[qi].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                if (opt_surface != VK_NULL_HANDLE && pfn_surf_sup) {
                    VkBool32 sup = VK_FALSE;
                    if (pfn_surf_sup(pds[i], qi, opt_surface, &sup) != VK_SUCCESS || !sup) continue;
                }
                cand_q = qi;
                break;
            }
        }
        if (cand_q == UINT32_MAX) continue;
        int sc = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 4
               : (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 3
               : (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) ? 2 : 1;
        if (sc > best_score) { best_score = sc; pd = pds[i]; gfx_q = cand_q; }
    }
    if (pd == VK_NULL_HANDLE || gfx_q == UINT32_MAX) {
        vk_runtime_destroy(rt);
        return -13;
    }

    rt->pd = pd;
    rt->gfx_q = gfx_q;
    vkGetPhysicalDeviceProperties(pd, &rt->pd_props);
    vkGetPhysicalDeviceMemoryProperties(pd, &rt->mem_props);

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, NULL);
    VkQueueFamilyProperties qfs[32];
    uint32_t qf_cap = qf_count > 32 ? 32 : qf_count;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_cap, qfs);

    // Probe device extensions (Lavapipe-safe: HW RT extensions enabled ONLY when advertised + features supported!)
    int has_swap_ext = 0;
    int has_rt_exts = 0;
    {
        uint32_t ext_cnt = 0;
        if (vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_cnt, NULL) == VK_SUCCESS && ext_cnt > 0u && ext_cnt < 4096u) {
            VkExtensionProperties exts[512];
            uint32_t ecap = ext_cnt > 512u ? 512u : ext_cnt;
            if (vkEnumerateDeviceExtensionProperties(pd, NULL, &ecap, exts) == VK_SUCCESS) {
                int has_rq = 0, has_as = 0, has_dho = 0;
                for (uint32_t i = 0; i < ecap; i++) {
                    if (strcmp(exts[i].extensionName, "VK_KHR_swapchain") == 0) has_swap_ext = 1;
                    if (strcmp(exts[i].extensionName, "VK_KHR_ray_query") == 0) has_rq = 1;
                    if (strcmp(exts[i].extensionName, "VK_KHR_acceleration_structure") == 0) has_as = 1;
                    if (strcmp(exts[i].extensionName, "VK_KHR_deferred_host_operations") == 0) has_dho = 1;
                }
                has_rt_exts = (has_rq && has_as && has_dho) ? 1 : 0;
            }
        }
    }
    if (want_swapchain && !has_swap_ext) {
        vk_runtime_destroy(rt);
        return -13;
    }

    int enable_hw_rt = 0;
#if PORA_VK_HAS_RT_HEADERS
    if (has_rt_exts) {
        VkPhysicalDeviceBufferDeviceAddressFeatures q_bda = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES };
        VkPhysicalDeviceAccelerationStructureFeaturesKHR q_as = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, .pNext = &q_bda };
        VkPhysicalDeviceRayQueryFeaturesKHR q_rq = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR, .pNext = &q_as };
        VkPhysicalDeviceFeatures2 q_f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &q_rq };
        vkGetPhysicalDeviceFeatures2(pd, &q_f2);
        if (q_bda.bufferDeviceAddress && q_as.accelerationStructure && q_rq.rayQuery) {
            enable_hw_rt = 1;
            VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props = {
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR,
            };
            VkPhysicalDeviceProperties2 p2 = {
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                .pNext = &as_props,
            };
            vkGetPhysicalDeviceProperties2(pd, &p2);
            if (as_props.minAccelerationStructureScratchOffsetAlignment > 0u) {
                rt->as_scratch_align = as_props.minAccelerationStructureScratchOffsetAlignment;
            }
        }
    }
#else
    (void)has_rt_exts;
#endif

    const char *enabled_exts[8];
    uint32_t enabled_ext_count = 0u;
    if (want_swapchain) enabled_exts[enabled_ext_count++] = "VK_KHR_swapchain";

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = gfx_q,
        .queueCount = 1,
        .pQueuePriorities = &q_prio,
    };
    VkPhysicalDeviceDynamicRenderingFeatures dyn_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES,
        .dynamicRendering = VK_TRUE,
    };
    VkPhysicalDeviceShaderDrawParametersFeatures draw_params_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES,
        .pNext = &dyn_feat,
        .shaderDrawParameters = VK_TRUE,
    };
    void *feat_chain = &draw_params_feat;
#if PORA_VK_HAS_RT_HEADERS
    VkPhysicalDeviceBufferDeviceAddressFeatures bda_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
        .pNext = &draw_params_feat,
        .bufferDeviceAddress = VK_TRUE,
    };
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
        .pNext = &bda_feat,
        .accelerationStructure = VK_TRUE,
    };
    VkPhysicalDeviceRayQueryFeaturesKHR rq_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
        .pNext = &as_feat,
        .rayQuery = VK_TRUE,
    };
    if (enable_hw_rt) {
        enabled_exts[enabled_ext_count++] = "VK_KHR_acceleration_structure";
        enabled_exts[enabled_ext_count++] = "VK_KHR_ray_query";
        enabled_exts[enabled_ext_count++] = "VK_KHR_deferred_host_operations";
        feat_chain = &rq_feat;
    }
#endif

    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = feat_chain,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = enabled_ext_count,
        .ppEnabledExtensionNames = enabled_ext_count > 0u ? enabled_exts : NULL,
    };
    if (vkCreateDevice(pd, &dci, NULL, &rt->dev) != VK_SUCCESS) {
        vk_runtime_destroy(rt);
        return -14;
    }
    vkGetDeviceQueue(rt->dev, gfx_q, 0, &rt->queue);

#if PORA_VK_HAS_RT_HEADERS
    if (enable_hw_rt) {
        rt->pfn_create_as = (PFN_vkCreateAccelerationStructureKHR)vkGetDeviceProcAddr(rt->dev, "vkCreateAccelerationStructureKHR");
        rt->pfn_destroy_as = (PFN_vkDestroyAccelerationStructureKHR)vkGetDeviceProcAddr(rt->dev, "vkDestroyAccelerationStructureKHR");
        rt->pfn_get_as_build_sizes = (PFN_vkGetAccelerationStructureBuildSizesKHR)vkGetDeviceProcAddr(rt->dev, "vkGetAccelerationStructureBuildSizesKHR");
        rt->pfn_cmd_build_as = (PFN_vkCmdBuildAccelerationStructuresKHR)vkGetDeviceProcAddr(rt->dev, "vkCmdBuildAccelerationStructuresKHR");
        rt->pfn_get_as_bda = (PFN_vkGetAccelerationStructureDeviceAddressKHR)vkGetDeviceProcAddr(rt->dev, "vkGetAccelerationStructureDeviceAddressKHR");
        if (rt->pfn_create_as && rt->pfn_destroy_as && rt->pfn_get_as_build_sizes && rt->pfn_cmd_build_as && rt->pfn_get_as_bda) {
            rt->has_vk_hw_rt = 1;
        }
    }
#endif

    VkPipelineCacheCreateInfo pcci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
    if (vkCreatePipelineCache(rt->dev, &pcci, NULL, &rt->pcache) != VK_SUCCESS) {
        vk_runtime_destroy(rt);
        return -14;
    }

    if (rt->pd_props.limits.timestampPeriod > 0.0f && gfx_q < qf_cap && qfs[gfx_q].timestampValidBits > 0u) {
        VkQueryPoolCreateInfo qpci = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 24u,
        };
        if (vkCreateQueryPool(rt->dev, &qpci, NULL, &rt->qpool) != VK_SUCCESS) {
            rt->qpool = VK_NULL_HANDLE;
        }
    }

    // Every SPIR-V module is required (Lavapipe-safe {1,50,4427}); rt_hw_query.spv only when HW RT is enabled.
    // One missing or invalid file fails init and is named by `pora_vulkan_last_error`.
    char shader_dir[PORA_SHADER_PATH_CAP];
    if (!vk_resolve_spv_dir(spv_path, shader_dir, sizeof(shader_dir))) { vk_runtime_destroy(rt); return -15; }
    const struct { const char *file; VkShaderModule *slot; int required; } modules[14] = {
        { "arena_pbr.spv",            &rt->sm_pbr,           1 },
        { "vsm_shadow.spv",           &rt->sm_vsm,           1 },
        { "mega_geometry.spv",        &rt->sm_mega,          1 },
        { "hiz_downsample.spv",       &rt->sm_hiz,           1 },
        { "radiance_cascades_gi.spv", &rt->sm_rc,            1 },
        { "post_agx_bloom.spv",       &rt->sm_post,          1 },
        { "gpu_particles.spv",        &rt->sm_particles,     1 },
        { "rt_sdf_trace.spv",         &rt->sm_rt,            1 },
        { "nanite_cull.spv",          &rt->sm_nanite_cull,   1 },
        { "nanite_raster.spv",        &rt->sm_nanite_raster, 1 },
        { "nanite_shade.spv",         &rt->sm_nanite_shade,  1 },
        { "nanite_tsr.spv",           &rt->sm_nanite_tsr,    1 },
        { "pcg_scatter.spv",          &rt->sm_pcg_scatter,   1 },
        { "rt_hw_query.spv",          &rt->sm_rt_hw,         rt->has_vk_hw_rt },
    };
    for (uint32_t mi = 0u; mi < 14u; mi++) {
        if (!modules[mi].required) continue;
        char mod_path[PORA_SHADER_PATH_CAP + 64];
        snprintf(mod_path, sizeof(mod_path), "%s/%s", shader_dir, modules[mi].file);
        *modules[mi].slot = vk_load_spv_module(rt->dev, mod_path);
        if (*modules[mi].slot == VK_NULL_HANDLE) {
            pora_gpu_error_set("shader missing or invalid: %s", mod_path);
            vk_runtime_destroy(rt);
            return -15;
        }
    }
    rt->full_wave4 = 1;
    rt->full_wave5 = 1;
    rt->full_wave6 = 1;
    rt->full_wave8 = 1;
    return 0;
}

static int32_t vk_render_frame_core(
    PoraVkRuntime *rt,
    const FrameUniforms *uniforms,
    const DrawInstance *instances,
    size_t instance_count,
    const PointLightGpu *lights,
    size_t light_count,
    uint32_t width,
    uint32_t height,
    const char *out_png_path,
    VkImage swapchain_img,
    uint32_t sw_w,
    uint32_t sw_h,
    VkSemaphore wait_sem,
    VkSemaphore sig_sem,
    PoraVulkanRenderStats *out_stats
) {
    uint64_t t_cpu_start = vk_now_us();
    int32_t rc = -1;
    uint64_t gpu_us = 0;
    uint32_t cl_drawn = 0u, cl_culled = 0u;
    uint32_t nanite_sw_clusters = 0u, nanite_hw_clusters = 0u, nanite_tris_drawn = 0u;
    uint32_t pcg_instances_emitted = 0u;
    uint32_t render_flags = 0u;
    uint32_t pass_us[12] = {0};
    uint32_t rt_mode = PORA_VK_RT_MODE_OFF;
    uint32_t rt_blas_count = 0u;
    uint32_t rt_tlas_instances = 0u;
    uint32_t hw = (width + 1u) / 2u; if (hw < 1u) hw = 1u;
    uint32_t hh = (height + 1u) / 2u; if (hh < 1u) hh = 1u;

    VkDevice dev = rt->dev;
    VkQueue queue = rt->queue;
    uint32_t gfx_q = rt->gfx_q;
    VkPhysicalDeviceProperties pd_props = rt->pd_props;
    VkPhysicalDeviceMemoryProperties mem_props = rt->mem_props;
    VkPipelineCache pcache = rt->pcache;
    VkQueryPool qpool = rt->qpool;
    VkShaderModule sm_pbr = rt->sm_pbr, sm_vsm = rt->sm_vsm, sm_mega = rt->sm_mega;
    VkShaderModule sm_hiz = rt->sm_hiz, sm_rc = rt->sm_rc, sm_post = rt->sm_post;
    VkShaderModule sm_particles = rt->sm_particles, sm_rt = rt->sm_rt;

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
    const uint32_t vsm_dim = is_esports ? PORA_VK_VSM_ESPORTS_DIM : PORA_VK_VSM_DIM;
    const int run_full_wave4 = (rt->full_wave4 && !is_esports) ? 1 : 0;
    const int run_full_wave5 = (rt->full_wave5 && !is_esports) ? 1 : 0;
    const int run_full_wave6 = (rt->full_wave6 && !is_esports) ? 1 : 0;
    const int use_nanite = (rt->full_wave8 && !is_esports
        && g_vk_nanite_clusters && g_vk_nanite_cluster_count > 0u
        && g_vk_nanite_tris && g_vk_nanite_tri_count > 0u) ? 1 : 0;
    const int use_pcg = (use_nanite && !is_esports && rt->sm_pcg_scatter != VK_NULL_HANDLE) ? 1 : 0;
    const int use_nb_svt = (!is_esports
        && g_vk_nb_svt_blocks && g_vk_nb_svt_block_count > 0u
        && g_vk_nb_svt_blocks_w > 0u && g_vk_nb_svt_blocks_h > 0u) ? 1 : 0;

    int geom_built = 0;
    PoraGeomData builtin_geom;
    memset(&builtin_geom, 0, sizeof(builtin_geom));
    MeshletClusterGpu *world_clusters_cpu = NULL;

    VkDescriptorSetLayout dsl = VK_NULL_HANDLE, mega_dsl = VK_NULL_HANDLE, vsm_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout vsm_fb_dsl = VK_NULL_HANDLE, hiz_dsl = VK_NULL_HANDLE, rc_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout rt_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout post_cs_dsl = VK_NULL_HANDLE, post_gfx_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout part_cs_dsl = VK_NULL_HANDLE, part_gfx_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout nanite_cull_dsl = VK_NULL_HANDLE, nanite_hw_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout nanite_sw_dsl = VK_NULL_HANDLE, nanite_merge_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout nanite_shade_dsl = VK_NULL_HANDLE, nanite_tsr_dsl = VK_NULL_HANDLE, pcg_scatter_dsl = VK_NULL_HANDLE;

    VkPipelineLayout playout = VK_NULL_HANDLE, mega_playout = VK_NULL_HANDLE, vsm_playout = VK_NULL_HANDLE;
    VkPipelineLayout vsm_fb_playout = VK_NULL_HANDLE, hiz_playout = VK_NULL_HANDLE, rc_playout = VK_NULL_HANDLE;
    VkPipelineLayout rt_playout = VK_NULL_HANDLE;
    VkPipelineLayout post_cs_playout = VK_NULL_HANDLE, post_gfx_playout = VK_NULL_HANDLE;
    VkPipelineLayout part_cs_playout = VK_NULL_HANDLE, part_gfx_playout = VK_NULL_HANDLE;
    VkPipelineLayout nanite_cull_playout = VK_NULL_HANDLE, nanite_hw_playout = VK_NULL_HANDLE;
    VkPipelineLayout nanite_sw_playout = VK_NULL_HANDLE, nanite_merge_playout = VK_NULL_HANDLE;
    VkPipelineLayout nanite_shade_playout = VK_NULL_HANDLE, nanite_tsr_playout = VK_NULL_HANDLE, pcg_scatter_playout = VK_NULL_HANDLE;

    VkPipeline sky_pso = VK_NULL_HANDLE, mesh_pso = VK_NULL_HANDLE, depth_prepass_pso = VK_NULL_HANDLE;
    VkPipeline vsm_pso = VK_NULL_HANDLE, mega_cull_pso = VK_NULL_HANDLE, restir_pso = VK_NULL_HANDLE, xpbd_cloth_pso = VK_NULL_HANDLE;
    VkPipeline hiz_pso = VK_NULL_HANDLE, vsm_fb_pso = VK_NULL_HANDLE;
    VkPipeline rc_gtao_pso = VK_NULL_HANDLE, rc_merge_pso = VK_NULL_HANDLE, rt_sdf_pso = VK_NULL_HANDLE;
    VkPipeline particle_sim_pso = VK_NULL_HANDLE, particle_hdr_pso = VK_NULL_HANDLE;
    VkPipeline ssr_trace_pso = VK_NULL_HANDLE, bloom_down_pso = VK_NULL_HANDLE, bloom_up_pso = VK_NULL_HANDLE, post_agx_pso = VK_NULL_HANDLE;
    VkPipeline nanite_cull_pso = VK_NULL_HANDLE, nanite_skin_pso = VK_NULL_HANDLE, nanite_hw_vis_pso = VK_NULL_HANDLE;
    VkPipeline nanite_sw_clear_pso = VK_NULL_HANDLE, nanite_sw_depth_pso = VK_NULL_HANDLE, nanite_sw_vis_pso = VK_NULL_HANDLE;
    VkPipeline nanite_vis_merge_pso = VK_NULL_HANDLE, nanite_shade_pso = VK_NULL_HANDLE, nanite_tsr_pso = VK_NULL_HANDLE, pcg_scatter_pso = VK_NULL_HANDLE;

    VkBufAlloc vbuf = {0}, ibuf = {0}, ubuf = {0}, inst_buf = {0}, light_buf = {0}, readback_buf = {0};
    VkBufAlloc indirect_buf = {0}, cluster_buf = {0}, cull_ubuf = {0}, restir_a_ubuf = {0}, restir_b_ubuf = {0};
    VkBufAlloc hiz_buf = {0}, tile_depth_buf = {0}, out_cmds_buf = {0}, counter_buf = {0}, vsm_flags_buf = {0};
    VkBufAlloc restir_prev_buf = {0}, restir_tmp_buf = {0}, restir_buf = {0}, cloth_buf = {0};
    VkBufAlloc svt_atlas_stg = {0}, svt_ind_stg = {0}, svt_normal_stg = {0};
    VkBufAlloc particles_buf = {0}, particle_sim_ubuf = {0}, emitter_buf = {0}, particle_alive_buf = {0};
    VkBufAlloc skin_weights_buf = {0}, bone_palettes_buf = {0}, sdf_occluders_buf = {0};
    VkBufAlloc nanite_cull_ubuf = {0}, nanite_cull_pcg_ubuf = {0}, pcg_scatter_ubuf = {0};
    VkBufAlloc nanite_inst_buf = {0}, nanite_prev_inst_buf = {0}, nanite_meshes_buf = {0};
    VkBufAlloc nanite_clusters_buf = {0}, nanite_tris_buf = {0}, nanite_vis_tasks_buf = {0}, nanite_queues_buf = {0};
    VkBufAlloc nanite_counters_buf = {0}, nanite_sw_depth_buf = {0}, nanite_sw_id_buf = {0};
    VkBufAlloc nb_svt_blocks_buf = {0}, nb_svt_weights_ubuf = {0};

#if PORA_VK_HAS_RT_HEADERS
    VkDescriptorSetLayout rt_hw_dsl = VK_NULL_HANDLE;
    VkPipelineLayout rt_hw_playout = VK_NULL_HANDLE;
    VkPipeline rt_hw_pso = VK_NULL_HANDLE;
    VkDescriptorSet rt_hw_dset = VK_NULL_HANDLE;
    VkBufAlloc rt_inst_buf = {0}, rt_meshes_buf = {0}, tlas_inst_map_buf = {0}, tlas_inst_desc_buf = {0};
    VkBufAlloc rt_blas_buf[PORA_MAX_MESH_SLOTS];
    VkBufAlloc rt_blas_scratch[PORA_MAX_MESH_SLOTS];
    VkAccelerationStructureKHR rt_blas[PORA_MAX_MESH_SLOTS];
    VkDeviceAddress rt_blas_addr[PORA_MAX_MESH_SLOTS];
    VkDeviceAddress rt_blas_scratch_addr[PORA_MAX_MESH_SLOTS];
    uint32_t rt_blas_tri_cnt[PORA_MAX_MESH_SLOTS];
    memset(rt_blas_buf, 0, sizeof(rt_blas_buf));
    memset(rt_blas_scratch, 0, sizeof(rt_blas_scratch));
    memset(rt_blas, 0, sizeof(rt_blas));
    memset(rt_blas_addr, 0, sizeof(rt_blas_addr));
    memset(rt_blas_scratch_addr, 0, sizeof(rt_blas_scratch_addr));
    memset(rt_blas_tri_cnt, 0, sizeof(rt_blas_tri_cnt));
    VkBufAlloc rt_tlas_buf = {0}, rt_tlas_scratch = {0};
    VkAccelerationStructureKHR rt_tlas = VK_NULL_HANDLE;
    VkDeviceAddress rt_tlas_scratch_addr = 0;
    VkDeviceAddress rt_vb_addr = 0, rt_ib_addr = 0, rt_tlas_desc_addr = 0;
#endif

    VkImgAlloc msaa_img = {0}, res_img = {0}, depth_img = {0}, scene_depth_img = {0};
    VkImgAlloc vsm_img = {0}, fallback_img = {0}, fallback_normal_img = {0}, fallback_rt_img = {0};
    VkImgAlloc svt_atlas_img = {0}, svt_ind_img = {0}, svt_normal_img = {0};
    VkImgAlloc gi_ao_raw_img = {0}, gi_ao_merged_img = {0}, rt_shadow_refl_img = {0}, ssr_img = {0}, final_img = {0};
    VkImgAlloc nanite_hw_vis_img = {0}, nanite_hw_depth_img = {0}, nanite_merged_vis_img = {0}, nanite_merged_depth_img = {0};
    VkImgAlloc nanite_hdr_raw_img = {0}, nanite_motion_img = {0};
    VkImgAlloc bloom_down_img[PORA_VK_BLOOM_MIPS];
    VkImgAlloc bloom_up_img[PORA_VK_BLOOM_MIPS - 1u];
    memset(bloom_down_img, 0, sizeof(bloom_down_img));
    memset(bloom_up_img, 0, sizeof(bloom_up_img));

    VkSampler linear_sampler = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkCommandPool cpool = VK_NULL_HANDLE;

    // Build active geometry pool (uploaded GpuMeshPool up to 64 meshes, else built-in 6-mesh pool)
    pora_geom_build(&builtin_geom);
    geom_built = 1;
    const int use_pool = (g_vk_pool.mesh_count > 0u && g_vk_pool.verts && g_vk_pool.indices);
    const uint32_t mesh_count = use_pool ? g_vk_pool.mesh_count : PORA_MESH_COUNT;
    const VertexGpu *verts_ptr = use_pool ? g_vk_pool.verts : builtin_geom.verts;
    const size_t v_count = use_pool ? g_vk_pool.v_count : (size_t)builtin_geom.v_count;
    const uint32_t *idx_ptr = use_pool ? g_vk_pool.indices : builtin_geom.indices;
    const size_t i_count = use_pool ? g_vk_pool.i_count : (size_t)builtin_geom.i_count;
    const MeshletClusterGpu *cl_ptr = (use_pool && g_vk_pool.clusters) ? g_vk_pool.clusters : builtin_geom.clusters;
    const size_t c_count = (use_pool && g_vk_pool.clusters) ? g_vk_pool.c_count : (size_t)builtin_geom.c_count;
    const MeshDescriptorGpu *meshes_ptr = use_pool ? g_vk_pool.meshes : builtin_geom.meshes;

    size_t clamped_lights = light_count > PORA_VK_MAX_LIGHTS ? PORA_VK_MAX_LIGHTS : light_count;
    size_t active_inst_count = instances ? instance_count : 0u;
    size_t counts[PORA_MAX_MESH_SLOTS] = {0};
    int any_skinned = 0;
    for (size_t i = 0; i < active_inst_count; i++) {
        int mk = (int)lroundf(instances[i].scale_mesh[3]);
        if (mk < 0 || (uint32_t)mk >= mesh_count) mk = 0;
        counts[mk]++;
        if (vk_inst_is_skinned(&instances[i])) any_skinned = 1;
    }
    VkDeviceSize align = pd_props.limits.minStorageBufferOffsetAlignment;
    if (align < 64u) align = 64u;
    VkDeviceSize bucket_offsets[PORA_MAX_MESH_SLOTS] = {0};
    VkDeviceSize total_inst_bytes = 0;
    for (uint32_t m = 0; m < mesh_count; m++) {
        bucket_offsets[m] = total_inst_bytes;
        VkDeviceSize bsz = (counts[m] > 0 ? counts[m] : 1u) * sizeof(DrawInstance);
        total_inst_bytes += ((bsz + align - 1u) / align) * align;
    }

    if (rt_policy == PORA_VK_RT_POLICY_AUTO && !is_esports) {
        const char *env_pol = getenv("PORA_RT_POLICY");
        if (env_pol && env_pol[0] != '\0') {
            if (strcmp(env_pol, "sw_sdf") == 0 || strcmp(env_pol, "sw") == 0 || strcmp(env_pol, "1") == 0) {
                rt_policy = PORA_VK_RT_POLICY_FORCE_SW;
            } else if (strcmp(env_pol, "hw") == 0 || strcmp(env_pol, "hw_rt") == 0 || strcmp(env_pol, "2") == 0) {
                rt_policy = PORA_VK_RT_POLICY_FORCE_HW;
            } else if (strcmp(env_pol, "off") == 0 || strcmp(env_pol, "3") == 0) {
                rt_policy = PORA_VK_RT_POLICY_OFF;
            }
        }
    }

    int want_hw_rt = 0;
#if PORA_VK_HAS_RT_HEADERS
    if (run_full_wave6 && rt->has_vk_hw_rt && rt->sm_rt_hw != VK_NULL_HANDLE
     && (rt_policy == PORA_VK_RT_POLICY_AUTO || rt_policy == PORA_VK_RT_POLICY_FORCE_HW)
     && active_inst_count > 0u) {
        want_hw_rt = 1;
        rt_mode = PORA_VK_RT_MODE_HW_VULKAN;
    }
#endif
    if (!want_hw_rt && run_full_wave6 && rt_policy != PORA_VK_RT_POLICY_OFF) {
        rt_mode = PORA_VK_RT_MODE_SW_SDF;
    }

    const int has_svt = (g_vk_svt.uploaded && g_vk_svt.atlas_rgba && g_vk_svt.ind_rgba && g_vk_svt.atlas_w > 0u && g_vk_svt.ind_w > 0u);
    const int has_svt_normal = (g_vk_svt.normal_uploaded && g_vk_svt.normal_rgba && g_vk_svt.normal_w > 0u && g_vk_svt.normal_h > 0u);
    if (is_esports) {
        render_flags = PORA_VK_FLAG_MEGA_GEOM | PORA_VK_FLAG_VSM | PORA_VK_FLAG_CLUSTER_INDIRECT
                     | PORA_VK_FLAG_GPU_SKINNING | PORA_VK_FLAG_COMPETITIVE_ESPORTS;
    } else if (run_full_wave4) {
        render_flags = PORA_VK_FLAG_MEGA_GEOM | PORA_VK_FLAG_VSM | PORA_VK_FLAG_RESTIR
                     | PORA_VK_FLAG_RC_GI_AO | PORA_VK_FLAG_HDR_POST | PORA_VK_FLAG_SSR
                     | PORA_VK_FLAG_CLUSTER_INDIRECT | PORA_VK_FLAG_GPU_SKINNING;
    } else {
        if (sm_mega) render_flags |= PORA_VK_FLAG_MEGA_GEOM;
        if (sm_vsm) render_flags |= PORA_VK_FLAG_VSM;
    }
    if (run_full_wave5) render_flags |= PORA_VK_FLAG_GPU_PARTICLES;
    if (has_svt) render_flags |= PORA_VK_FLAG_SVT_ATLAS;
    if (!is_esports && has_svt_normal) render_flags |= PORA_VK_FLAG_SVT_NORMAL;
    if (rt_mode != PORA_VK_RT_MODE_OFF) render_flags |= PORA_VK_FLAG_RT_SHADOWS_REFL;
    if (rt_mode == PORA_VK_RT_MODE_HW_VULKAN) render_flags |= PORA_VK_FLAG_HW_RT_ACTIVE;
    if (use_nanite) render_flags |= PORA_VK_FLAG_NANITE_VISBUF | PORA_VK_FLAG_TSR_MOTION;
    if (use_pcg) render_flags |= PORA_VK_FLAG_GPU_PCG;
    if (use_nb_svt) render_flags |= PORA_VK_FLAG_NB_SVT;

    // Expand world-space (instance, cluster) cull list matching Metal 1:1
    world_clusters_cpu = (MeshletClusterGpu *)malloc(PORA_VK_MAX_WORLD_CLUSTERS * sizeof(MeshletClusterGpu));
    if (!world_clusters_cpu) { rc = -16; goto cleanup; }
    uint32_t w_cluster_count = vk_build_world_clusters(
        instances, active_inst_count, meshes_ptr, mesh_count,
        cl_ptr, c_count, world_clusters_cpu, PORA_VK_MAX_WORLD_CLUSTERS
    );
    const MeshletClusterGpu *cull_cl_ptr = (w_cluster_count > 0u) ? world_clusters_cpu : cl_ptr;
    const size_t cull_c_count = (w_cluster_count > 0u) ? (size_t)w_cluster_count : c_count;
    const uint32_t active_particles = (g_vk_emitter_count > 6u) ? PORA_VK_MAX_PARTICLES : 2048u;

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
    uint32_t eff_sdf_cnt = (sdf_cnt_in > 0u) ? sdf_cnt_in : g_vk_sdf_occluder_count;
    if (eff_sdf_cnt > PORA_VK_MAX_SDF_OCCLUDERS) eff_sdf_cnt = PORA_VK_MAX_SDF_OCCLUDERS;
    u_gpu.svt_params[3] = (float)render_flags;
    u_gpu.viewport_counts[0] = (float)width;
    u_gpu.viewport_counts[1] = (float)height;
    if (is_esports) u_gpu.gi_vsm_params[0] = (float)vsm_dim;
    u_gpu.reserved0[3] = (float)((mesh_count & 0xFFu) | ((eff_sdf_cnt & 0xFFu) << 8u) | ((refl_q_in & 0xFFu) << 16u));
    const float diag_mode = u_gpu.ground_color_mode[3];

    // Descriptor Set Layouts & Pipeline Layouts (Pass 3 Wave 6 adds t10 RT, t11 skin_weights, t12 bone_palettes!)
    const VkDescriptorSetLayoutBinding pbr_bindings[13] = {
        { .binding = 0,  .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 1,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 2,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 3,  .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 4,  .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 5,  .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 6,  .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 7,  .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 8,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 9,  .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 10, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 11, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT },
        { .binding = 12, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT },
    };
    if (vk_make_dsl_and_layout(dev, pbr_bindings, 13, &dsl, &playout) != 0) { rc = -16; goto cleanup; }

    VkVertexInputBindingDescription vb_desc = {
        .binding = 0,
        .stride = sizeof(VertexGpu),
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
    };
    VkVertexInputAttributeDescription va_desc[2] = {
        { .location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 0 },
        { .location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 16 },
    };
    VkPipelineVertexInputStateCreateInfo mesh_vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vb_desc,
        .vertexAttributeDescriptionCount = 2, .pVertexAttributeDescriptions = va_desc,
    };
    VkPipelineVertexInputStateCreateInfo empty_vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    VkPipelineInputAssemblyStateCreateInfo ia_st = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };

    if (sm_mega) {
        const VkDescriptorSetLayoutBinding mb[10] = {
            { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 6, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 7, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 8, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 9, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        };
        if (vk_make_dsl_and_layout(dev, mb, 10, &mega_dsl, &mega_playout) != 0) { rc = -17; goto cleanup; }
        if (vk_make_compute_pso(dev, pcache, mega_playout, sm_mega, "mega_cull_cs", &mega_cull_pso) != 0) { rc = -17; goto cleanup; }
        if (run_full_wave4) {
            if (vk_make_compute_pso(dev, pcache, mega_playout, sm_mega, "megalights_restir_cs", &restir_pso) != 0) { rc = -17; goto cleanup; }
            if (vk_make_compute_pso(dev, pcache, mega_playout, sm_mega, "xpbd_cloth_cs", &xpbd_cloth_pso) != 0) { rc = -17; goto cleanup; }
        }
    }

    VkFormat depth_fmt = VK_FORMAT_D32_SFLOAT;
    VkViewport vp = { 0.0f, (float)height, (float)width, -(float)height, 0.0f, 1.0f };
    VkRect2D scissor = { {0, 0}, {width, height} };
    VkPipelineViewportStateCreateInfo vp_st = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &scissor,
    };
    VkPipelineMultisampleStateCreateInfo ms1_st = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkPipelineMultisampleStateCreateInfo ms4_st = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_4_BIT,
    };
    VkPipelineDepthStencilStateCreateInfo depth_rw = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE, .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
    };
    VkPipelineDepthStencilStateCreateInfo depth_off = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_FALSE, .depthWriteEnable = VK_FALSE, .depthCompareOp = VK_COMPARE_OP_ALWAYS,
    };

    if (sm_vsm) {
        const VkDescriptorSetLayoutBinding vb[4] = {
            { .binding = 0,  .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT },
            { .binding = 1,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT },
            { .binding = 11, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT },
            { .binding = 12, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT },
        };
        if (vk_make_dsl_and_layout(dev, vb, 4, &vsm_dsl, &vsm_playout) != 0) { rc = -18; goto cleanup; }
        VkPipelineRenderingCreateInfo vprci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .depthAttachmentFormat = depth_fmt };
        VkViewport vvp = { 0.0f, (float)vsm_dim, (float)vsm_dim, -(float)vsm_dim, 0.0f, 1.0f };
        VkRect2D vsc = { {0, 0}, {vsm_dim, vsm_dim} };
        VkPipelineViewportStateCreateInfo vvs = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &vvp, .scissorCount = 1, .pScissors = &vsc };
        VkPipelineRasterizationStateCreateInfo vrs = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_BACK_BIT, .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
            .depthBiasEnable = VK_TRUE, .depthBiasConstantFactor = 1.25f, .depthBiasSlopeFactor = 1.75f, .lineWidth = 1.0f,
        };
        VkPipelineShaderStageCreateInfo vst = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = sm_vsm, .pName = "vsm_depth_vs" };
        VkGraphicsPipelineCreateInfo vgpci = {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &vprci,
            .stageCount = 1, .pStages = &vst, .pVertexInputState = &mesh_vi, .pInputAssemblyState = &ia_st,
            .pViewportState = &vvs, .pRasterizationState = &vrs, .pMultisampleState = &ms1_st, .pDepthStencilState = &depth_rw,
            .layout = vsm_playout,
        };
        if (vkCreateGraphicsPipelines(dev, pcache, 1, &vgpci, NULL, &vsm_pso) != VK_SUCCESS) { rc = -18; goto cleanup; }
    }

    VkPipelineColorBlendAttachmentState cb_att = {
        .blendEnable = VK_FALSE,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    VkPipelineColorBlendStateCreateInfo cb_st = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &cb_att,
    };
    VkPipelineRasterizationStateCreateInfo no_cull_rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f,
    };
    VkPipelineRasterizationStateCreateInfo mesh_rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_BACK_BIT, .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f,
    };

    if (run_full_wave4) {
        // Depth Prepass PSO (1x D32F, reuses vsm_playout & arena_vs!)
        VkPipelineRenderingCreateInfo dp_rci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .depthAttachmentFormat = depth_fmt };
        VkPipelineShaderStageCreateInfo dp_st = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = sm_pbr, .pName = "arena_vs" };
        VkGraphicsPipelineCreateInfo dp_pci = {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &dp_rci,
            .stageCount = 1, .pStages = &dp_st, .pVertexInputState = &mesh_vi, .pInputAssemblyState = &ia_st,
            .pViewportState = &vp_st, .pRasterizationState = &mesh_rs, .pMultisampleState = &ms1_st, .pDepthStencilState = &depth_rw,
            .layout = vsm_playout,
        };
        if (vkCreateGraphicsPipelines(dev, pcache, 1, &dp_pci, NULL, &depth_prepass_pso) != VK_SUCCESS) { rc = -19; goto cleanup; }

        // Hi-Z Downsample Compute PSO
        const VkDescriptorSetLayoutBinding hb[4] = {
            { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        };
        if (vk_make_dsl_and_layout(dev, hb, 4, &hiz_dsl, &hiz_playout) != 0) { rc = -19; goto cleanup; }
        if (vk_make_compute_pso(dev, pcache, hiz_playout, sm_hiz, "hiz_downsample_cs", &hiz_pso) != 0) { rc = -19; goto cleanup; }

        // VSM Page Residency Feedback Compute PSO
        const VkDescriptorSetLayoutBinding vfb[3] = {
            { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        };
        if (vk_make_dsl_and_layout(dev, vfb, 3, &vsm_fb_dsl, &vsm_fb_playout) != 0) { rc = -19; goto cleanup; }
        if (vk_make_compute_pso(dev, pcache, vsm_fb_playout, sm_vsm, "vsm_feedback_cs", &vsm_fb_pso) != 0) { rc = -19; goto cleanup; }

        // Radiance Cascades GI + GTAO Compute PSOs
        const VkDescriptorSetLayoutBinding rcb[5] = {
            { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        };
        if (vk_make_dsl_and_layout(dev, rcb, 5, &rc_dsl, &rc_playout) != 0) { rc = -20; goto cleanup; }
        if (vk_make_compute_pso(dev, pcache, rc_playout, sm_rc, "rc_gtao_cs", &rc_gtao_pso) != 0) { rc = -20; goto cleanup; }
        if (vk_make_compute_pso(dev, pcache, rc_playout, sm_rc, "rc_cascade_merge_cs", &rc_merge_pso) != 0) { rc = -20; goto cleanup; }

        // Pass 4B: Deterministic Software SDF RT (`rt_sdf_trace_cs`) + Isolated Hardware VK_KHR_ray_query (`rt_hw_query_cs`)
        if (run_full_wave6) {
            const VkDescriptorSetLayoutBinding rtb[6] = {
                { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                { .binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                { .binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                { .binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            };
            if (vk_make_dsl_and_layout(dev, rtb, 6, &rt_dsl, &rt_playout) != 0) { rc = -20; goto cleanup; }
            if (vk_make_compute_pso(dev, pcache, rt_playout, sm_rt, "rt_sdf_trace_cs", &rt_sdf_pso) != 0) { rc = -20; goto cleanup; }

#if PORA_VK_HAS_RT_HEADERS
            if (want_hw_rt) {
                const VkDescriptorSetLayoutBinding rthb[11] = {
                    { .binding = 0,  .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,             .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                    { .binding = 1,  .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,              .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                    { .binding = 2,  .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,              .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                    { .binding = 3,  .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                    { .binding = 4,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                    { .binding = 5,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,              .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                    { .binding = 6,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                    { .binding = 7,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                    { .binding = 8,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                    { .binding = 9,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                    { .binding = 10, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                };
                if (vk_make_dsl_and_layout(dev, rthb, 11, &rt_hw_dsl, &rt_hw_playout) != 0
                 || vk_make_compute_pso(dev, pcache, rt_hw_playout, rt->sm_rt_hw, "rt_hw_query_cs", &rt_hw_pso) != 0) {
                    rc = -20; goto cleanup;
                }
            }
#endif
        }

        // SSR + Bloom Compute PSOs + Post AgX Fullscreen Graphics PSO (with Wave 5 t7 ssr_tex)
        const VkDescriptorSetLayoutBinding pcsb[7] = {
            { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 6, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        };
        if (vk_make_dsl_and_layout(dev, pcsb, 7, &post_cs_dsl, &post_cs_playout) != 0) { rc = -21; goto cleanup; }
        if (vk_make_compute_pso(dev, pcache, post_cs_playout, sm_post, "ssr_trace_cs", &ssr_trace_pso) != 0) { rc = -21; goto cleanup; }
        if (vk_make_compute_pso(dev, pcache, post_cs_playout, sm_post, "bloom_downsample_cs", &bloom_down_pso) != 0) { rc = -21; goto cleanup; }
        if (vk_make_compute_pso(dev, pcache, post_cs_playout, sm_post, "bloom_upsample_cs", &bloom_up_pso) != 0) { rc = -21; goto cleanup; }

        const VkDescriptorSetLayoutBinding pgfb[7] = {
            { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT },
            { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
            { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
            { .binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
            { .binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
            { .binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
            { .binding = 7, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        };
        if (vk_make_dsl_and_layout(dev, pgfb, 7, &post_gfx_dsl, &post_gfx_playout) != 0) { rc = -21; goto cleanup; }
        VkFormat ldr_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        VkPipelineRenderingCreateInfo post_rci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
            .colorAttachmentCount = 1, .pColorAttachmentFormats = &ldr_fmt,
        };
        VkPipelineShaderStageCreateInfo post_stages[2] = {
            { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = sm_post, .pName = "post_agx_vs" },
            { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = sm_post, .pName = "post_agx_fs" },
        };
        VkGraphicsPipelineCreateInfo post_pci = {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &post_rci,
            .stageCount = 2, .pStages = post_stages, .pVertexInputState = &empty_vi, .pInputAssemblyState = &ia_st,
            .pViewportState = &vp_st, .pRasterizationState = &no_cull_rs, .pMultisampleState = &ms1_st,
            .pDepthStencilState = &depth_off, .pColorBlendState = &cb_st, .layout = post_gfx_playout,
        };
        if (vkCreateGraphicsPipelines(dev, pcache, 1, &post_pci, NULL, &post_agx_pso) != VK_SUCCESS) { rc = -21; goto cleanup; }

        if (run_full_wave5) {
            // Pass 5B: GPU Particle Compute + Soft-Depth Additive HDR Billboards
            const VkDescriptorSetLayoutBinding part_cs_b[5] = {
                { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                { .binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                { .binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            };
            if (vk_make_dsl_and_layout(dev, part_cs_b, 5, &part_cs_dsl, &part_cs_playout) != 0) { rc = -21; goto cleanup; }
            if (vk_make_compute_pso(dev, pcache, part_cs_playout, sm_particles, "particle_sim_cs", &particle_sim_pso) != 0) { rc = -21; goto cleanup; }

            const VkDescriptorSetLayoutBinding part_gfx_b[3] = {
                { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT },
                { .binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
                { .binding = 6, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT },
            };
            if (vk_make_dsl_and_layout(dev, part_gfx_b, 3, &part_gfx_dsl, &part_gfx_playout) != 0) { rc = -21; goto cleanup; }

            VkFormat hdr_p_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
            VkPipelineRenderingCreateInfo part_rci = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                .colorAttachmentCount = 1, .pColorAttachmentFormats = &hdr_p_fmt,
            };
            VkPipelineColorBlendAttachmentState add_att = {
                .blendEnable = VK_TRUE,
                .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
                .dstColorBlendFactor = VK_BLEND_FACTOR_ONE,
                .colorBlendOp = VK_BLEND_OP_ADD,
                .srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
                .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
                .alphaBlendOp = VK_BLEND_OP_ADD,
                .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
            };
            VkPipelineColorBlendStateCreateInfo add_cb = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                .attachmentCount = 1, .pAttachments = &add_att,
            };
            VkPipelineShaderStageCreateInfo part_stages[2] = {
                { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = sm_particles, .pName = "particle_vs" },
                { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = sm_particles, .pName = "particle_fs" },
            };
            VkGraphicsPipelineCreateInfo part_pci = {
                .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &part_rci,
                .stageCount = 2, .pStages = part_stages, .pVertexInputState = &empty_vi, .pInputAssemblyState = &ia_st,
                .pViewportState = &vp_st, .pRasterizationState = &no_cull_rs, .pMultisampleState = &ms1_st,
                .pDepthStencilState = &depth_off, .pColorBlendState = &add_cb, .layout = part_gfx_playout,
            };
            if (vkCreateGraphicsPipelines(dev, pcache, 1, &part_pci, NULL, &particle_hdr_pso) != VK_SUCCESS) { rc = -21; goto cleanup; }
        }
    }

    // Primary PBR PSOs (4x MSAA FP16 HDR when run_full_wave4, 1x RGBA8_UNORM in CompetitiveEsports, 4x RGBA8 fallback)
    VkFormat primary_fmt = run_full_wave4 ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineMultisampleStateCreateInfo *primary_ms_st = is_esports ? &ms1_st : &ms4_st;
    VkPipelineRenderingCreateInfo prci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1, .pColorAttachmentFormats = &primary_fmt, .depthAttachmentFormat = depth_fmt,
    };
    VkPipelineShaderStageCreateInfo sky_stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = sm_pbr, .pName = "sky_vs" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = sm_pbr, .pName = "sky_fs" },
    };
    VkGraphicsPipelineCreateInfo sky_pci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &prci,
        .stageCount = 2, .pStages = sky_stages, .pVertexInputState = &empty_vi, .pInputAssemblyState = &ia_st,
        .pViewportState = &vp_st, .pRasterizationState = &no_cull_rs, .pMultisampleState = primary_ms_st,
        .pDepthStencilState = &depth_off, .pColorBlendState = &cb_st, .layout = playout,
    };
    if (vkCreateGraphicsPipelines(dev, pcache, 1, &sky_pci, NULL, &sky_pso) != VK_SUCCESS) { rc = -22; goto cleanup; }

    VkPipelineShaderStageCreateInfo mesh_stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = sm_pbr, .pName = "arena_vs" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = sm_pbr, .pName = "arena_fs" },
    };
    VkGraphicsPipelineCreateInfo mesh_pci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &prci,
        .stageCount = 2, .pStages = mesh_stages, .pVertexInputState = &mesh_vi, .pInputAssemblyState = &ia_st,
        .pViewportState = &vp_st, .pRasterizationState = &mesh_rs, .pMultisampleState = primary_ms_st,
        .pDepthStencilState = &depth_rw, .pColorBlendState = &cb_st, .layout = playout,
    };
    if (vkCreateGraphicsPipelines(dev, pcache, 1, &mesh_pci, NULL, &mesh_pso) != VK_SUCCESS) { rc = -22; goto cleanup; }

    // Wave 8 Nanite GPU Continuous Cut + Hybrid SW/HW VisBuffer + Deferred Shade/NB-SVT + TSR Pipelines
    if (use_nanite) {
        const VkDescriptorSetLayoutBinding ncb[12] = {
            { .binding = 0,  .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 1,  .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 2,  .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 3,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 4,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 5,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 6,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 7,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 8,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 9,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 10, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 11, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        };
        if (vk_make_dsl_and_layout(dev, ncb, 12, &nanite_cull_dsl, &nanite_cull_playout) != 0
         || vk_make_compute_pso(dev, pcache, nanite_cull_playout, rt->sm_nanite_cull, "nanite_cull_cs", &nanite_cull_pso) != 0
         || vk_make_compute_pso(dev, pcache, nanite_cull_playout, rt->sm_nanite_cull, "nanite_skin_verts_cs", &nanite_skin_pso) != 0) {
            rc = -22; goto cleanup;
        }

        const VkDescriptorSetLayoutBinding nhwb[7] = {
            { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT },
            { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT },
            { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT },
            { .binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT },
            { .binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT },
            { .binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT },
            { .binding = 6, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT },
        };
        if (vk_make_dsl_and_layout(dev, nhwb, 7, &nanite_hw_dsl, &nanite_hw_playout) != 0) { rc = -22; goto cleanup; }
        VkFormat vis_fmt = VK_FORMAT_R32_UINT;
        VkPipelineRenderingCreateInfo hwv_rci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
            .colorAttachmentCount = 1, .pColorAttachmentFormats = &vis_fmt, .depthAttachmentFormat = depth_fmt,
        };
        VkPipelineShaderStageCreateInfo hwv_stages[2] = {
            { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = rt->sm_nanite_raster, .pName = "nanite_hw_vis_vs" },
            { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = rt->sm_nanite_raster, .pName = "nanite_hw_vis_fs" },
        };
        VkGraphicsPipelineCreateInfo hwv_pci = {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &hwv_rci,
            .stageCount = 2, .pStages = hwv_stages, .pVertexInputState = &empty_vi, .pInputAssemblyState = &ia_st,
            .pViewportState = &vp_st, .pRasterizationState = &mesh_rs, .pMultisampleState = &ms1_st,
            .pDepthStencilState = &depth_rw, .pColorBlendState = &cb_st, .layout = nanite_hw_playout,
        };
        if (vkCreateGraphicsPipelines(dev, pcache, 1, &hwv_pci, NULL, &nanite_hw_vis_pso) != VK_SUCCESS) { rc = -22; goto cleanup; }

        const VkDescriptorSetLayoutBinding nswb[9] = {
            { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 6, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 7, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 8, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        };
        if (vk_make_dsl_and_layout(dev, nswb, 9, &nanite_sw_dsl, &nanite_sw_playout) != 0
         || vk_make_compute_pso(dev, pcache, nanite_sw_playout, rt->sm_nanite_raster, "nanite_sw_clear_cs", &nanite_sw_clear_pso) != 0
         || vk_make_compute_pso(dev, pcache, nanite_sw_playout, rt->sm_nanite_raster, "nanite_sw_depth_cs", &nanite_sw_depth_pso) != 0
         || vk_make_compute_pso(dev, pcache, nanite_sw_playout, rt->sm_nanite_raster, "nanite_sw_vis_cs", &nanite_sw_vis_pso) != 0) {
            rc = -22; goto cleanup;
        }

        const VkDescriptorSetLayoutBinding nmrg[7] = {
            { .binding = 0,  .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 7,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 8,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 9,  .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 10, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 11, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 12, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        };
        if (vk_make_dsl_and_layout(dev, nmrg, 7, &nanite_merge_dsl, &nanite_merge_playout) != 0
         || vk_make_compute_pso(dev, pcache, nanite_merge_playout, rt->sm_nanite_raster, "nanite_vis_merge_cs", &nanite_vis_merge_pso) != 0) {
            rc = -22; goto cleanup;
        }

        const VkDescriptorSetLayoutBinding nshd[16] = {
            { .binding = 0,  .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 1,  .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 2,  .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 3,  .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 4,  .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 5,  .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 6,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 7,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 8,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 9,  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 10, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 11, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 12, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 13, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 14, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 15, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        };
        if (vk_make_dsl_and_layout(dev, nshd, 16, &nanite_shade_dsl, &nanite_shade_playout) != 0
         || vk_make_compute_pso(dev, pcache, nanite_shade_playout, rt->sm_nanite_shade, "nanite_material_shade_cs", &nanite_shade_pso) != 0) {
            rc = -22; goto cleanup;
        }

        const VkDescriptorSetLayoutBinding ntsr[7] = {
            { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 6, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        };
        if (vk_make_dsl_and_layout(dev, ntsr, 7, &nanite_tsr_dsl, &nanite_tsr_playout) != 0
         || vk_make_compute_pso(dev, pcache, nanite_tsr_playout, rt->sm_nanite_tsr, "nanite_tsr_resolve_cs", &nanite_tsr_pso) != 0) {
            rc = -22; goto cleanup;
        }

        if (use_pcg) {
            const VkDescriptorSetLayoutBinding pcgb[4] = {
                { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
                { .binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            };
            if (vk_make_dsl_and_layout(dev, pcgb, 4, &pcg_scatter_dsl, &pcg_scatter_playout) != 0
             || vk_make_compute_pso(dev, pcache, pcg_scatter_playout, rt->sm_pcg_scatter, "pcg_scatter_cs", &pcg_scatter_pso) != 0) {
                rc = -22; goto cleanup;
            }
        }
    }

    // Allocate GPU buffers (all checked! BDA + AS build flags enabled ONLY when want_hw_rt!)
    VkMemoryPropertyFlags host_vis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkBufferUsageFlags vb_usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | (use_nanite ? VK_BUFFER_USAGE_STORAGE_BUFFER_BIT : 0u);
    VkBufferUsageFlags ib_usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
#if PORA_VK_HAS_RT_HEADERS
    if (want_hw_rt) {
        vb_usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                  | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        ib_usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                  | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    }
#endif
    size_t vb_alloc_verts = use_nanite ? ((((v_count + 63u) & ~63ull) + PORA_VK_NANITE_SKIN_SCRATCH_V)) : v_count;
    if (vk_create_buffer_ex(dev, &mem_props, vb_alloc_verts * sizeof(VertexGpu), vb_usage, host_vis, want_hw_rt, &vbuf) != 0
     || vk_create_buffer_ex(dev, &mem_props, i_count * sizeof(uint32_t), ib_usage, host_vis, want_hw_rt, &ibuf) != 0
     || vk_create_buffer(dev, &mem_props, sizeof(FrameUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_vis, &ubuf) != 0
     || vk_create_buffer(dev, &mem_props, total_inst_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &inst_buf) != 0
     || vk_create_buffer(dev, &mem_props, (clamped_lights > 0 ? clamped_lights : 1u) * sizeof(PointLightGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &light_buf) != 0
     || (out_png_path != NULL && vk_create_buffer(dev, &mem_props, (VkDeviceSize)width * (VkDeviceSize)height * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_vis, &readback_buf) != 0)
     || vk_create_buffer(dev, &mem_props, (VkDeviceSize)mesh_count * sizeof(VkDrawIndexedIndirectCommand), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &indirect_buf) != 0
     || vk_create_buffer(dev, &mem_props, (cull_c_count > 0 ? cull_c_count : 1u) * sizeof(MeshletClusterGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &cluster_buf) != 0
     || vk_create_buffer(dev, &mem_props, sizeof(PoraVkMegaCullUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_vis, &cull_ubuf) != 0
     || vk_create_buffer(dev, &mem_props, sizeof(PoraVkMegaCullUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_vis, &restir_a_ubuf) != 0
     || vk_create_buffer(dev, &mem_props, sizeof(PoraVkMegaCullUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_vis, &restir_b_ubuf) != 0
     || vk_create_buffer(dev, &mem_props, PORA_VK_RESTIR_TILES * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &hiz_buf) != 0
     || vk_create_buffer(dev, &mem_props, PORA_VK_RESTIR_TILES * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &tile_depth_buf) != 0
     || vk_create_buffer(dev, &mem_props, (cull_c_count > 0 ? cull_c_count : 1u) * sizeof(PoraVkIndirectClusterCmd), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &out_cmds_buf) != 0
     || vk_create_buffer(dev, &mem_props, 64u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &counter_buf) != 0
     || vk_create_buffer(dev, &mem_props, PORA_VK_VSM_PAGES * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &vsm_flags_buf) != 0
     || vk_create_buffer(dev, &mem_props, PORA_VK_RESTIR_TILES * sizeof(PoraVkLightReservoirGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &restir_prev_buf) != 0
     || vk_create_buffer(dev, &mem_props, PORA_VK_RESTIR_TILES * sizeof(PoraVkLightReservoirGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &restir_tmp_buf) != 0
     || vk_create_buffer(dev, &mem_props, PORA_VK_RESTIR_TILES * sizeof(PoraVkLightReservoirGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &restir_buf) != 0
     || vk_create_buffer(dev, &mem_props, PORA_VK_GPU_CLOTH_VERTS * sizeof(PoraVkClothParticleGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &cloth_buf) != 0
     || vk_create_buffer(dev, &mem_props, PORA_VK_MAX_PARTICLES * sizeof(ParticleGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &particles_buf) != 0
     || vk_create_buffer(dev, &mem_props, sizeof(PoraVkParticleSimUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_vis, &particle_sim_ubuf) != 0
     || vk_create_buffer(dev, &mem_props, PORA_VK_MAX_EMITTERS * sizeof(ParticleEmitterGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &emitter_buf) != 0
     || vk_create_buffer(dev, &mem_props, 16u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &particle_alive_buf) != 0
     || vk_create_buffer(dev, &mem_props, ((any_skinned && v_count > g_vk_skin_weight_count) ? v_count : (g_vk_skin_weight_count > 0u ? g_vk_skin_weight_count : 1u)) * sizeof(SkinWeightGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &skin_weights_buf) != 0
     || vk_create_buffer(dev, &mem_props, PORA_VK_MAX_SKIN_BONES * sizeof(BoneMatGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &bone_palettes_buf) != 0
     || vk_create_buffer(dev, &mem_props, PORA_VK_MAX_SDF_OCCLUDERS * sizeof(SdfOccluderGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &sdf_occluders_buf) != 0) {
        rc = -23; goto cleanup;
    }

    // Upload host data (checked!)
    PoraVkClothParticleGpu init_cloth[PORA_VK_GPU_CLOTH_VERTS];
    vk_init_cloth_particles(init_cloth, PORA_VK_GPU_CLOTH_VERTS);
    float dt_vk_raw = u_gpu.reserved0[2] - floorf(fmaxf(u_gpu.reserved0[2], 0.0f));
    float dt_vk = (dt_vk_raw > 0.0005f) ? dt_vk_raw : (1.0f / 60.0f);
    PoraVkParticleSimUniforms psu = {
        .wind_dt = { 0.85f, 0.12f, 0.35f, dt_vk },
        .counts_seed = { (float)g_vk_emitter_count, (float)active_particles, 0.0f, 0.0f },
    };
    if (vk_upload_buffer(dev, &vbuf, verts_ptr, v_count * sizeof(VertexGpu)) != 0
     || vk_upload_buffer(dev, &ibuf, idx_ptr, i_count * sizeof(uint32_t)) != 0
     || vk_upload_buffer(dev, &ubuf, &u_gpu, sizeof(FrameUniforms)) != 0
     || vk_upload_buffer(dev, &light_buf, (clamped_lights > 0 && lights) ? (const void *)lights : NULL, (clamped_lights > 0 ? clamped_lights : 1u) * sizeof(PointLightGpu)) != 0
     || vk_upload_buffer(dev, &cluster_buf, (cull_c_count > 0 && cull_cl_ptr) ? (const void *)cull_cl_ptr : NULL, (cull_c_count > 0 ? cull_c_count : 1u) * sizeof(MeshletClusterGpu)) != 0
     || vk_upload_buffer(dev, &counter_buf, NULL, 64u) != 0
     || vk_upload_buffer(dev, &vsm_flags_buf, NULL, PORA_VK_VSM_PAGES * sizeof(uint32_t)) != 0
     || vk_upload_buffer(dev, &restir_prev_buf, NULL, restir_prev_buf.size) != 0
     || vk_upload_buffer(dev, &restir_tmp_buf, NULL, restir_tmp_buf.size) != 0
     || vk_upload_buffer(dev, &restir_buf, NULL, restir_buf.size) != 0
     || vk_upload_buffer(dev, &cloth_buf, init_cloth, sizeof(init_cloth)) != 0
     || vk_upload_buffer(dev, &particles_buf, NULL, particles_buf.size) != 0
     || vk_upload_buffer(dev, &particle_sim_ubuf, &psu, sizeof(psu)) != 0
     || vk_upload_buffer(dev, &emitter_buf, g_vk_emitter_count > 0u ? (const void *)g_vk_emitters : NULL, emitter_buf.size) != 0
     || vk_upload_buffer(dev, &particle_alive_buf, NULL, 16u) != 0
     || vk_upload_buffer(dev, &skin_weights_buf, NULL, skin_weights_buf.size) != 0
     || vk_upload_buffer(dev, &sdf_occluders_buf, g_vk_sdf_occluder_count > 0u ? (const void *)g_vk_sdf_occluders : NULL, g_vk_sdf_occluder_count > 0u ? (VkDeviceSize)g_vk_sdf_occluder_count * sizeof(SdfOccluderGpu) : sdf_occluders_buf.size) != 0) {
        rc = -24; goto cleanup;
    }
    if (g_vk_skin_weights && g_vk_skin_weight_count > 0u) {
        if (vk_upload_buffer(dev, &skin_weights_buf, g_vk_skin_weights, g_vk_skin_weight_count * sizeof(SkinWeightGpu)) != 0) {
            rc = -24; goto cleanup;
        }
    }
    {
        void *bm_map = NULL;
        if (vkMapMemory(dev, bone_palettes_buf.mem, 0, bone_palettes_buf.size, 0, &bm_map) != VK_SUCCESS || !bm_map) { rc = -24; goto cleanup; }
        BoneMatGpu *bm_dst = (BoneMatGpu *)bm_map;
        for (uint32_t bi = 0; bi < PORA_VK_MAX_SKIN_BONES; bi++) {
            bm_dst[bi] = (BoneMatGpu){
                .row0 = {1.0f, 0.0f, 0.0f, 0.0f},
                .row1 = {0.0f, 1.0f, 0.0f, 0.0f},
                .row2 = {0.0f, 0.0f, 1.0f, 0.0f},
            };
        }
        if (g_vk_bone_palette_count > 0u) {
            memcpy(bm_dst, g_vk_bone_palettes, (size_t)g_vk_bone_palette_count * sizeof(BoneMatGpu));
        }
        vkUnmapMemory(dev, bone_palettes_buf.mem);
    }
    {
        void *mapped = NULL;
        if (vkMapMemory(dev, inst_buf.mem, 0, total_inst_bytes, 0, &mapped) != VK_SUCCESS || !mapped) { rc = -24; goto cleanup; }
        memset(mapped, 0, (size_t)total_inst_bytes);
        size_t written[PORA_MAX_MESH_SLOTS] = {0};
        for (size_t i = 0; i < active_inst_count; i++) {
            int mk = (int)lroundf(instances[i].scale_mesh[3]);
            if (mk < 0 || (uint32_t)mk >= mesh_count) mk = 0;
            DrawInstance *dst = (DrawInstance *)((uint8_t *)mapped + bucket_offsets[mk]);
            dst[written[mk]++] = instances[i];
        }
        vkUnmapMemory(dev, inst_buf.mem);

        if (vkMapMemory(dev, indirect_buf.mem, 0, indirect_buf.size, 0, &mapped) != VK_SUCCESS || !mapped) { rc = -24; goto cleanup; }
        VkDrawIndexedIndirectCommand *icmds = (VkDrawIndexedIndirectCommand *)mapped;
        for (uint32_t m = 0; m < mesh_count; m++) {
            icmds[m] = (VkDrawIndexedIndirectCommand){
                .indexCount = meshes_ptr[m].index_count,
                .instanceCount = (uint32_t)counts[m],
                .firstIndex = meshes_ptr[m].first_index,
                .vertexOffset = 0,
                .firstInstance = 0,
            };
        }
        vkUnmapMemory(dev, indirect_buf.mem);

        PoraVkMegaCullUniforms cu = {
            .cam_pos_proj_scale = { u_gpu.camera_pos_time[0], u_gpu.camera_pos_time[1], u_gpu.camera_pos_time[2], (float)height * 0.85f },
            .error_thresh_counts = { 1.0f, (float)cull_c_count, (float)(cull_c_count > 0 ? cull_c_count : 1u), 0.0f },
            .hiz_dims_cloth = { (float)PORA_VK_RESTIR_COLS, (float)PORA_VK_RESTIR_ROWS, (float)PORA_VK_GPU_CLOTH_VERTS, dt_vk },
            .world_offset_inst = { 0.0f, 0.0f, 0.0f, 0.0f },
        };
        PoraVkMegaCullUniforms ru_a = {
            .cam_pos_proj_scale = { u_gpu.camera_pos_time[0], u_gpu.camera_pos_time[1], u_gpu.camera_pos_time[2], 0.0018f },
            .error_thresh_counts = { 0.0f, (float)cull_c_count, (float)clamped_lights, 0.0f },
            .hiz_dims_cloth = { (float)PORA_VK_RESTIR_COLS, (float)PORA_VK_RESTIR_ROWS, 0.0f, 1.0f / 60.0f },
            .world_offset_inst = { 0.0f, 0.0f, 0.0f, 0.0f },
        };
        PoraVkMegaCullUniforms ru_b = ru_a;
        ru_b.error_thresh_counts[0] = 1.0f;
        if (vk_upload_buffer(dev, &cull_ubuf, &cu, sizeof(cu)) != 0
         || vk_upload_buffer(dev, &restir_a_ubuf, &ru_a, sizeof(ru_a)) != 0
         || vk_upload_buffer(dev, &restir_b_ubuf, &ru_b, sizeof(ru_b)) != 0) {
            rc = -24; goto cleanup;
        }

        if (vkMapMemory(dev, hiz_buf.mem, 0, hiz_buf.size, 0, &mapped) != VK_SUCCESS || !mapped) { rc = -24; goto cleanup; }
        float *hf = (float *)mapped;
        for (uint32_t i = 0; i < PORA_VK_RESTIR_TILES; i++) hf[i] = 1.0f;
        vkUnmapMemory(dev, hiz_buf.mem);

        if (vkMapMemory(dev, tile_depth_buf.mem, 0, tile_depth_buf.size, 0, &mapped) != VK_SUCCESS || !mapped) { rc = -24; goto cleanup; }
        float *tf = (float *)mapped;
        for (uint32_t i = 0; i < PORA_VK_RESTIR_TILES; i++) tf[i] = 1.0f;
        vkUnmapMemory(dev, tile_depth_buf.mem);
    }

#if PORA_VK_HAS_RT_HEADERS
    if (want_hw_rt) {
        rt_vb_addr = vk_get_buf_bda(dev, vbuf.buf);
        rt_ib_addr = vk_get_buf_bda(dev, ibuf.buf);
        if (vk_create_buffer(dev, &mem_props, active_inst_count * sizeof(DrawInstance), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &rt_inst_buf) != 0
         || vk_upload_buffer(dev, &rt_inst_buf, instances, active_inst_count * sizeof(DrawInstance)) != 0
         || vk_create_buffer(dev, &mem_props, (VkDeviceSize)mesh_count * sizeof(MeshDescriptorGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &rt_meshes_buf) != 0
         || vk_upload_buffer(dev, &rt_meshes_buf, meshes_ptr, (VkDeviceSize)mesh_count * sizeof(MeshDescriptorGpu)) != 0) {
            rc = -24; goto cleanup;
        }
        VkDeviceSize s_align = (rt->as_scratch_align >= 16u) ? (VkDeviceSize)rt->as_scratch_align : 256u;
        for (uint32_t m = 0; m < mesh_count; m++) {
            uint32_t prim_count = meshes_ptr[m].index_count / 3u;
            if (prim_count == 0u || v_count == 0u) continue;
            VkAccelerationStructureGeometryKHR blas_geom = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
                .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
                .geometry = {
                    .triangles = {
                        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                        .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
                        .vertexData = { .deviceAddress = rt_vb_addr },
                        .vertexStride = sizeof(VertexGpu),
                        .maxVertex = (uint32_t)(v_count - 1u),
                        .indexType = VK_INDEX_TYPE_UINT32,
                        .indexData = { .deviceAddress = rt_ib_addr + (VkDeviceAddress)meshes_ptr[m].first_index * sizeof(uint32_t) },
                    },
                },
            };
            VkAccelerationStructureBuildGeometryInfoKHR bgi = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
                .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
                .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                .geometryCount = 1u,
                .pGeometries = &blas_geom,
            };
            VkAccelerationStructureBuildSizesInfoKHR bsz = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
            };
            rt->pfn_get_as_build_sizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, &prim_count, &bsz);
            if (vk_create_buffer_ex(dev, &mem_props, bsz.accelerationStructureSize,
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1, &rt_blas_buf[m]) != 0
             || vk_create_buffer_ex(dev, &mem_props, bsz.buildScratchSize + s_align,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1, &rt_blas_scratch[m]) != 0) {
                rc = -24; goto cleanup;
            }
            VkDeviceAddress raw_sa = vk_get_buf_bda(dev, rt_blas_scratch[m].buf);
            rt_blas_scratch_addr[m] = (raw_sa + s_align - 1ull) & ~(s_align - 1ull);
            VkAccelerationStructureCreateInfoKHR asci = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
                .buffer = rt_blas_buf[m].buf,
                .offset = 0,
                .size = bsz.accelerationStructureSize,
                .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
            };
            if (rt->pfn_create_as(dev, &asci, NULL, &rt_blas[m]) != VK_SUCCESS || rt_blas[m] == VK_NULL_HANDLE) {
                rc = -24; goto cleanup;
            }
            VkAccelerationStructureDeviceAddressInfoKHR asdai = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
                .accelerationStructure = rt_blas[m],
            };
            rt_blas_addr[m] = rt->pfn_get_as_bda(dev, &asdai);
            rt_blas_tri_cnt[m] = prim_count;
            rt_blas_count++;
        }

        uint32_t *map_cpu = (uint32_t *)malloc(active_inst_count * sizeof(uint32_t));
        VkAccelerationStructureInstanceKHR *descs_cpu = (VkAccelerationStructureInstanceKHR *)malloc(active_inst_count * sizeof(VkAccelerationStructureInstanceKHR));
        if (!map_cpu || !descs_cpu) {
            free(map_cpu);
            free(descs_cpu);
            rc = -24; goto cleanup;
        }
        for (size_t i = 0; i < active_inst_count; i++) {
            int mk = (int)lroundf(instances[i].scale_mesh[3]);
            if (mk < 0 || (uint32_t)mk >= mesh_count) mk = 0;
            if (rt_blas[mk] == VK_NULL_HANDLE || rt_blas_addr[mk] == 0) continue;
            PoraTurn turn = pora_turn(instances[i].pos_yaw[3], instances[i].metal_emit_flash[3]);
            float sx = instances[i].scale_mesh[0], sy_s = instances[i].scale_mesh[1], sz = instances[i].scale_mesh[2];
            uint32_t ti = rt_tlas_instances;
            map_cpu[ti] = (uint32_t)i;
            VkAccelerationStructureInstanceKHR d;
            memset(&d, 0, sizeof(d));
            for (int r = 0; r < 3; r++) {
                d.transform.matrix[r][0] = sx * turn.x[r]; d.transform.matrix[r][1] = sy_s * turn.y[r]; d.transform.matrix[r][2] = sz * turn.z[r]; d.transform.matrix[r][3] = instances[i].pos_yaw[r];
            }
            d.instanceCustomIndex = ti & 0xFFFFFFu;
            d.mask = (mk == 3 || mk == 11 || mk == 25 || mk == 26) ? 0x01u : 0x03u;
            d.instanceShaderBindingTableRecordOffset = 0u;
            d.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            d.accelerationStructureReference = rt_blas_addr[mk];
            descs_cpu[ti] = d;
            rt_tlas_instances++;
        }

        if (rt_tlas_instances > 0u) {
            if (vk_create_buffer(dev, &mem_props, (VkDeviceSize)rt_tlas_instances * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &tlas_inst_map_buf) != 0
             || vk_upload_buffer(dev, &tlas_inst_map_buf, map_cpu, (VkDeviceSize)rt_tlas_instances * sizeof(uint32_t)) != 0
             || vk_create_buffer_ex(dev, &mem_props, (VkDeviceSize)rt_tlas_instances * sizeof(VkAccelerationStructureInstanceKHR),
                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                    host_vis, 1, &tlas_inst_desc_buf) != 0
             || vk_upload_buffer(dev, &tlas_inst_desc_buf, descs_cpu, (VkDeviceSize)rt_tlas_instances * sizeof(VkAccelerationStructureInstanceKHR)) != 0) {
                free(map_cpu);
                free(descs_cpu);
                rc = -24; goto cleanup;
            }
            free(map_cpu);
            free(descs_cpu);

            rt_tlas_desc_addr = vk_get_buf_bda(dev, tlas_inst_desc_buf.buf);
            VkAccelerationStructureGeometryKHR tlas_geom = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
                .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
                .geometry = {
                    .instances = {
                        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                        .arrayOfPointers = VK_FALSE,
                        .data = { .deviceAddress = rt_tlas_desc_addr },
                    },
                },
            };
            VkAccelerationStructureBuildGeometryInfoKHR tbgi = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
                .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
                .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                .geometryCount = 1u,
                .pGeometries = &tlas_geom,
            };
            VkAccelerationStructureBuildSizesInfoKHR tbsz = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
            };
            rt->pfn_get_as_build_sizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tbgi, &rt_tlas_instances, &tbsz);
            if (vk_create_buffer_ex(dev, &mem_props, tbsz.accelerationStructureSize,
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1, &rt_tlas_buf) != 0
             || vk_create_buffer_ex(dev, &mem_props, tbsz.buildScratchSize + s_align,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1, &rt_tlas_scratch) != 0) {
                rc = -24; goto cleanup;
            }
            VkDeviceAddress raw_tsa = vk_get_buf_bda(dev, rt_tlas_scratch.buf);
            rt_tlas_scratch_addr = (raw_tsa + s_align - 1ull) & ~(s_align - 1ull);
            VkAccelerationStructureCreateInfoKHR tasci = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
                .buffer = rt_tlas_buf.buf,
                .offset = 0,
                .size = tbsz.accelerationStructureSize,
                .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
            };
            if (rt->pfn_create_as(dev, &tasci, NULL, &rt_tlas) != VK_SUCCESS || rt_tlas == VK_NULL_HANDLE) {
                rc = -24; goto cleanup;
            }
        } else {
            free(map_cpu);
            free(descs_cpu);
            want_hw_rt = 0;
            rt_blas_count = 0u;
            rt_mode = PORA_VK_RT_MODE_SW_SDF;
            render_flags &= ~PORA_VK_FLAG_HW_RT_ACTIVE;
            u_gpu.svt_params[3] = (float)render_flags;
            if (vk_upload_buffer(dev, &ubuf, &u_gpu, sizeof(FrameUniforms)) != 0) { rc = -24; goto cleanup; }
        }
    }
#endif

    uint32_t nanite_total_pairs = 0u;
    if (use_nanite) {
        size_t n_inst_cnt = active_inst_count + (use_pcg ? PORA_VK_PCG_MAX_INSTANCES : 0u);
        if (n_inst_cnt == 0u) n_inst_cnt = 1u;
        size_t sw_px_cnt = (size_t)width * (size_t)height;
        size_t nb_blk_cnt = use_nb_svt ? g_vk_nb_svt_block_count : 1u;
        if (vk_create_buffer(dev, &mem_props, sizeof(PoraVkNaniteCullParams), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_vis, &nanite_cull_ubuf) != 0
         || vk_create_buffer(dev, &mem_props, sizeof(PoraVkNaniteCullParams), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_vis, &nanite_cull_pcg_ubuf) != 0
         || vk_create_buffer(dev, &mem_props, sizeof(PcgScatterParams), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_vis, &pcg_scatter_ubuf) != 0
         || vk_create_buffer(dev, &mem_props, n_inst_cnt * sizeof(DrawInstance), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &nanite_inst_buf) != 0
         || vk_create_buffer(dev, &mem_props, n_inst_cnt * sizeof(NanitePrevInstanceGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &nanite_prev_inst_buf) != 0
         || vk_create_buffer(dev, &mem_props, (VkDeviceSize)mesh_count * sizeof(MeshDescriptorGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &nanite_meshes_buf) != 0
         || vk_create_buffer(dev, &mem_props, g_vk_nanite_cluster_count * sizeof(NaniteClusterGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &nanite_clusters_buf) != 0
         || vk_create_buffer(dev, &mem_props, g_vk_nanite_tri_count * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &nanite_tris_buf) != 0
         || vk_create_buffer(dev, &mem_props, (VkDeviceSize)PORA_VK_MAX_NANITE_VIS_CLUSTERS * sizeof(NaniteDrawTaskGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &nanite_vis_tasks_buf) != 0
         || vk_create_buffer(dev, &mem_props, (VkDeviceSize)(PORA_VK_MAX_NANITE_VIS_CLUSTERS * 2u) * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &nanite_queues_buf) != 0
         || vk_create_buffer(dev, &mem_props, (VkDeviceSize)PORA_VK_NANITE_COUNTERS_UINTS * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, host_vis, &nanite_counters_buf) != 0
         || vk_create_buffer(dev, &mem_props, (VkDeviceSize)sw_px_cnt * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &nanite_sw_depth_buf) != 0
         || vk_create_buffer(dev, &mem_props, (VkDeviceSize)sw_px_cnt * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &nanite_sw_id_buf) != 0
         || vk_create_buffer(dev, &mem_props, (VkDeviceSize)nb_blk_cnt * sizeof(NbSvtBlockGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &nb_svt_blocks_buf) != 0
         || vk_create_buffer(dev, &mem_props, sizeof(PoraVkNbSvtWeightsUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_vis, &nb_svt_weights_ubuf) != 0) {
            rc = -23; goto cleanup;
        }

        // Exact focal projection factor `proj_y` + per-mesh cluster stride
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
        if (!any_packed_dag) max_cl_per_mesh = (uint32_t)g_vk_nanite_cluster_count;
        nanite_total_pairs = (uint32_t)active_inst_count * max_cl_per_mesh;

        PoraVkNaniteCullParams ncp = {0};
        ncp.proj_err_sw_total[0] = proj_y;
        ncp.proj_err_sw_total[1] = 1.0f;
        ncp.proj_err_sw_total[2] = 32.0f;
        ncp.proj_err_sw_total[3] = (float)nanite_total_pairs;
        ncp.dims_limits[0] = width;
        ncp.dims_limits[1] = height;
        ncp.dims_limits[2] = PORA_VK_MAX_NANITE_VIS_CLUSTERS;
        ncp.dims_limits[3] = (uint32_t)v_count;
        ncp.counts_flags[0] = (uint32_t)active_inst_count;
        ncp.counts_flags[1] = mesh_count;
        ncp.counts_flags[2] = (uint32_t)g_vk_nanite_cluster_count;
        ncp.counts_flags[3] = 0u;

        PoraVkNaniteCullParams ncp_pcg = ncp;
        ncp_pcg.counts_flags[0] = PORA_VK_PCG_MAX_INSTANCES;
        ncp_pcg.proj_err_sw_total[3] = (float)(PORA_VK_PCG_MAX_INSTANCES * 80u);
        ncp_pcg.reserved_pad[0] = (float)active_inst_count;
        ncp_pcg.reserved_pad[1] = 80.0f;
        ncp_pcg.reserved_pad[2] = 0.0f;
        ncp_pcg.reserved_pad[3] = 0.0f;

        uint32_t mesh2_mat_slot = 0u;
        for (size_t ci = 0; ci < g_vk_nanite_cluster_count; ci++) {
            if (g_vk_nanite_clusters[ci].mesh_id == 2u) {
                mesh2_mat_slot = g_vk_nanite_clusters[ci].material_slot_tag & 0xFu;
                break;
            }
        }
        PcgScatterParams pcg_p;
        vk_fill_pcg_scatter_params(&pcg_p, &u_gpu, instances, active_inst_count, mesh_count, mesh2_mat_slot);

        PoraVkNbSvtWeightsUbo nbw = {0};
        if (use_nb_svt && g_vk_nb_svt_weight_count > 0u) {
            uint32_t wc = g_vk_nb_svt_weight_count > PORA_VK_MAX_NB_SVT_MATERIALS
                ? PORA_VK_MAX_NB_SVT_MATERIALS : g_vk_nb_svt_weight_count;
            memcpy(nbw.mats, g_vk_nb_svt_weights, (size_t)wc * sizeof(NbSvtWeightsGpu));
        }
        nbw.atlas_dims[0] = use_nb_svt ? g_vk_nb_svt_blocks_w : 0u;
        nbw.atlas_dims[1] = use_nb_svt ? g_vk_nb_svt_blocks_h : 0u;
        nbw.atlas_dims[2] = use_nb_svt ? g_vk_nb_svt_weight_count : 0u;
        nbw.atlas_dims[3] = use_nb_svt ? (uint32_t)g_vk_nb_svt_block_count : 0u;

        if (vk_upload_buffer(dev, &nanite_cull_ubuf, &ncp, sizeof(ncp)) != 0
         || vk_upload_buffer(dev, &nanite_cull_pcg_ubuf, &ncp_pcg, sizeof(ncp_pcg)) != 0
         || vk_upload_buffer(dev, &pcg_scatter_ubuf, &pcg_p, sizeof(pcg_p)) != 0
         || vk_upload_buffer(dev, &nanite_inst_buf, NULL, n_inst_cnt * sizeof(DrawInstance)) != 0
         || (active_inst_count > 0u && vk_upload_buffer(dev, &nanite_inst_buf, (const void *)instances, active_inst_count * sizeof(DrawInstance)) != 0)
         || vk_upload_buffer(dev, &nanite_meshes_buf, meshes_ptr, (VkDeviceSize)mesh_count * sizeof(MeshDescriptorGpu)) != 0
         || vk_upload_buffer(dev, &nanite_clusters_buf, g_vk_nanite_clusters, g_vk_nanite_cluster_count * sizeof(NaniteClusterGpu)) != 0
         || vk_upload_buffer(dev, &nanite_tris_buf, g_vk_nanite_tris, g_vk_nanite_tri_count * sizeof(uint32_t)) != 0
         || vk_upload_buffer(dev, &nanite_counters_buf, NULL, nanite_counters_buf.size) != 0
         || vk_upload_buffer(dev, &nb_svt_blocks_buf, use_nb_svt ? (const void *)g_vk_nb_svt_blocks : NULL, (VkDeviceSize)nb_blk_cnt * sizeof(NbSvtBlockGpu)) != 0
         || vk_upload_buffer(dev, &nb_svt_weights_ubuf, &nbw, sizeof(nbw)) != 0) {
            rc = -24; goto cleanup;
        }

        void *pmap = NULL;
        if (vkMapMemory(dev, nanite_prev_inst_buf.mem, 0, nanite_prev_inst_buf.size, 0, &pmap) != VK_SUCCESS || !pmap) {
            rc = -24; goto cleanup;
        }
        NanitePrevInstanceGpu *pdst = (NanitePrevInstanceGpu *)pmap;
        if (active_inst_count == 0u) {
            memset(pdst, 0, sizeof(NanitePrevInstanceGpu));
        } else {
            if (g_vk_nanite_prev_insts && g_vk_nanite_prev_inst_count > 0u) {
                size_t cn = g_vk_nanite_prev_inst_count < active_inst_count ? g_vk_nanite_prev_inst_count : active_inst_count;
                memcpy(pdst, g_vk_nanite_prev_insts, cn * sizeof(NanitePrevInstanceGpu));
                for (size_t i = cn; i < active_inst_count; i++) {
                    pdst[i].prev_pos_yaw = instances[i].pos_yaw;
                    pdst[i].prev_scale_pad = instances[i].scale_mesh;
                    pdst[i].prev_scale_pad[3] = fminf(instances[i].metal_emit_flash[3], 0.0f);
                }
            } else if (g_vk_auto_prev_count == active_inst_count && active_inst_count <= 4096u) {
                memcpy(pdst, g_vk_auto_prev_insts, active_inst_count * sizeof(NanitePrevInstanceGpu));
            } else {
                for (size_t i = 0; i < active_inst_count; i++) {
                    pdst[i].prev_pos_yaw = instances[i].pos_yaw;
                    pdst[i].prev_scale_pad = instances[i].scale_mesh;
                    pdst[i].prev_scale_pad[3] = fminf(instances[i].metal_emit_flash[3], 0.0f);
                }
            }
            size_t snap_n = active_inst_count > 4096u ? 4096u : active_inst_count;
            for (size_t i = 0; i < snap_n; i++) {
                g_vk_auto_prev_insts[i].prev_pos_yaw = instances[i].pos_yaw;
                g_vk_auto_prev_insts[i].prev_scale_pad = instances[i].scale_mesh;
                g_vk_auto_prev_insts[i].prev_scale_pad[3] = fminf(instances[i].metal_emit_flash[3], 0.0f);
            }
            g_vk_auto_prev_count = snap_n;
        }
        vkUnmapMemory(dev, nanite_prev_inst_buf.mem);
    }

    // Create textures (all checked!)
    VkFormat ldr_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkFormat hdr_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    VkSampleCountFlagBits primary_samples = is_esports ? VK_SAMPLE_COUNT_1_BIT : VK_SAMPLE_COUNT_4_BIT;
    VkImageUsageFlags res_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
        | (run_full_wave4 ? VK_IMAGE_USAGE_SAMPLED_BIT : VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
        | (use_nanite ? VK_IMAGE_USAGE_STORAGE_BIT : 0u);
    if ((!is_esports && vk_create_image(dev, &mem_props, width, height, primary_fmt, VK_SAMPLE_COUNT_4_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &msaa_img) != 0)
     || vk_create_image(dev, &mem_props, width, height, primary_fmt, VK_SAMPLE_COUNT_1_BIT, res_usage, VK_IMAGE_ASPECT_COLOR_BIT, &res_img) != 0
     || vk_create_image(dev, &mem_props, width, height, depth_fmt, primary_samples, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, &depth_img) != 0
     || vk_create_image(dev, &mem_props, vsm_dim, vsm_dim, depth_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, &vsm_img) != 0
     || vk_create_image(dev, &mem_props, 1u, 1u, ldr_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &fallback_img) != 0
     || vk_create_image(dev, &mem_props, 1u, 1u, ldr_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &fallback_normal_img) != 0
     || vk_create_image(dev, &mem_props, 1u, 1u, ldr_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &fallback_rt_img) != 0) {
        rc = -25; goto cleanup;
    }
    if (run_full_wave4) {
        if (vk_create_image(dev, &mem_props, width, height, depth_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, &scene_depth_img) != 0
         || vk_create_image(dev, &mem_props, hw, hh, hdr_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &gi_ao_raw_img) != 0
         || vk_create_image(dev, &mem_props, hw, hh, hdr_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &gi_ao_merged_img) != 0
         || vk_create_image(dev, &mem_props, hw, hh, hdr_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &rt_shadow_refl_img) != 0
         || vk_create_image(dev, &mem_props, hw, hh, hdr_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &ssr_img) != 0
         || vk_create_image(dev, &mem_props, width, height, ldr_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &final_img) != 0) {
            rc = -25; goto cleanup;
        }
        uint32_t mw = hw, mh = hh;
        for (uint32_t m = 0; m < PORA_VK_BLOOM_MIPS; m++) {
            if (vk_create_image(dev, &mem_props, mw, mh, hdr_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &bloom_down_img[m]) != 0) {
                rc = -25; goto cleanup;
            }
            if (m < PORA_VK_BLOOM_MIPS - 1u) {
                if (vk_create_image(dev, &mem_props, mw, mh, hdr_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &bloom_up_img[m]) != 0) {
                    rc = -25; goto cleanup;
                }
            }
            mw = (mw > 1u) ? (mw / 2u) : 1u;
            mh = (mh > 1u) ? (mh / 2u) : 1u;
        }
    }
    if (use_nanite) {
        if (vk_create_image(dev, &mem_props, width, height, VK_FORMAT_R32_UINT, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &nanite_hw_vis_img) != 0
         || vk_create_image(dev, &mem_props, width, height, depth_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, &nanite_hw_depth_img) != 0
         || vk_create_image(dev, &mem_props, width, height, VK_FORMAT_R32_UINT, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &nanite_merged_vis_img) != 0
         || vk_create_image(dev, &mem_props, width, height, VK_FORMAT_R32_SFLOAT, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &nanite_merged_depth_img) != 0
         || vk_create_image(dev, &mem_props, width, height, hdr_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &nanite_hdr_raw_img) != 0
         || vk_create_image(dev, &mem_props, width, height, hdr_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &nanite_motion_img) != 0) {
            rc = -25; goto cleanup;
        }
    }
    if (has_svt) {
        size_t ab = (size_t)g_vk_svt.atlas_w * (size_t)g_vk_svt.atlas_h * 4u;
        size_t ib = (size_t)g_vk_svt.ind_w * (size_t)g_vk_svt.ind_h * 4u;
        if (vk_create_image(dev, &mem_props, g_vk_svt.atlas_w, g_vk_svt.atlas_h, ldr_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &svt_atlas_img) != 0
         || vk_create_image(dev, &mem_props, g_vk_svt.ind_w, g_vk_svt.ind_h, ldr_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &svt_ind_img) != 0
         || vk_create_buffer(dev, &mem_props, ab, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_vis, &svt_atlas_stg) != 0
         || vk_create_buffer(dev, &mem_props, ib, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_vis, &svt_ind_stg) != 0
         || vk_upload_buffer(dev, &svt_atlas_stg, g_vk_svt.atlas_rgba, ab) != 0
         || vk_upload_buffer(dev, &svt_ind_stg, g_vk_svt.ind_rgba, ib) != 0) {
            rc = -25; goto cleanup;
        }
    }
    if (has_svt_normal) {
        size_t nb = (size_t)g_vk_svt.normal_w * (size_t)g_vk_svt.normal_h * 4u;
        if (vk_create_image(dev, &mem_props, g_vk_svt.normal_w, g_vk_svt.normal_h, ldr_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &svt_normal_img) != 0
         || vk_create_buffer(dev, &mem_props, nb, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_vis, &svt_normal_stg) != 0
         || vk_upload_buffer(dev, &svt_normal_stg, g_vk_svt.normal_rgba, nb) != 0) {
            rc = -25; goto cleanup;
        }
    }

    VkSamplerCreateInfo sci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .maxLod = 0.0f,
    };
    if (vkCreateSampler(dev, &sci, NULL, &linear_sampler) != VK_SUCCESS) { rc = -26; goto cleanup; }

    // Descriptor Pool + Descriptor Sets (ACCELERATION_STRUCTURE_KHR pool entry ONLY when want_hw_rt!)
    uint32_t max_sets = mesh_count * 2u + 60u;
    VkDescriptorPoolSize pool_sizes[6] = {
        { .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = mesh_count * 2u + 84u },
        { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = mesh_count * 8u + 172u },
        { .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = mesh_count * 6u + 132u },
        { .type = VK_DESCRIPTOR_TYPE_SAMPLER,        .descriptorCount = mesh_count + 28u },
        { .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .descriptorCount = 52u },
        { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1u },
    };
    uint32_t pool_size_count = 5u;
#if PORA_VK_HAS_RT_HEADERS
    if (want_hw_rt) {
        pool_sizes[5] = (VkDescriptorPoolSize){ .type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, .descriptorCount = 2u };
        pool_size_count = 6u;
    }
#endif
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = max_sets, .poolSizeCount = pool_size_count, .pPoolSizes = pool_sizes,
    };
    if (vkCreateDescriptorPool(dev, &dpci, NULL, &dpool) != VK_SUCCESS) { rc = -27; goto cleanup; }

    VkDescriptorSetLayout dsls[PORA_MAX_MESH_SLOTS];
    VkDescriptorSet dsets[PORA_MAX_MESH_SLOTS];
    for (uint32_t m = 0; m < mesh_count; m++) dsls[m] = dsl;
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool, .descriptorSetCount = mesh_count, .pSetLayouts = dsls,
    };
    if (vkAllocateDescriptorSets(dev, &dsai, dsets) != VK_SUCCESS) { rc = -27; goto cleanup; }

    VkDescriptorImageInfo vsm_ii = { .imageView = vsm_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo smp_ii = { .sampler = linear_sampler };
    VkDescriptorImageInfo fb_ii  = { .imageView = fallback_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo gi_ii  = { .imageView = run_full_wave4 ? gi_ao_merged_img.view : fallback_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo svt_a_ii = { .imageView = has_svt ? svt_atlas_img.view : fallback_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo svt_i_ii = { .imageView = has_svt ? svt_ind_img.view : fallback_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo svt_n_ii = { .imageView = (!is_esports && has_svt_normal) ? svt_normal_img.view : fallback_normal_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo rt_ro_ii = { .imageView = (run_full_wave4 && rt_mode != PORA_VK_RT_MODE_OFF) ? rt_shadow_refl_img.view : fallback_rt_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorBufferInfo sw_bi   = { .buffer = skin_weights_buf.buf, .offset = 0, .range = skin_weights_buf.size };
    VkDescriptorBufferInfo bm_bi   = { .buffer = bone_palettes_buf.buf, .offset = 0, .range = bone_palettes_buf.size };

    for (uint32_t m = 0; m < mesh_count; m++) {
        VkDescriptorBufferInfo u_bi = { .buffer = ubuf.buf, .offset = 0, .range = sizeof(FrameUniforms) };
        VkDescriptorBufferInfo i_bi = { .buffer = inst_buf.buf, .offset = bucket_offsets[m], .range = (counts[m] > 0 ? counts[m] : 1u) * sizeof(DrawInstance) };
        VkDescriptorBufferInfo l_bi = { .buffer = light_buf.buf, .offset = 0, .range = (clamped_lights > 0 ? clamped_lights : 1u) * sizeof(PointLightGpu) };
        VkDescriptorBufferInfo r_bi = { .buffer = restir_buf.buf, .offset = 0, .range = restir_buf.size };
        VkWriteDescriptorSet wds[13] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 0,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 1,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &i_bi },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 2,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &l_bi },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 3,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &vsm_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 4,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,        .pImageInfo  = &smp_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 5,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &gi_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 6,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &svt_a_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 7,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &svt_i_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 8,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &r_bi },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 9,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &svt_n_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 10, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &rt_ro_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 11, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &sw_bi },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 12, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bm_bi },
        };
        vkUpdateDescriptorSets(dev, 13, wds, 0, NULL);
    }

    VkDescriptorSet vsm_dsets[PORA_MAX_MESH_SLOTS];
    memset(vsm_dsets, 0, sizeof(vsm_dsets));
    if (vsm_pso) {
        VkDescriptorSetLayout vdsls[PORA_MAX_MESH_SLOTS];
        for (uint32_t m = 0; m < mesh_count; m++) vdsls[m] = vsm_dsl;
        VkDescriptorSetAllocateInfo vdsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = mesh_count, .pSetLayouts = vdsls };
        if (vkAllocateDescriptorSets(dev, &vdsai, vsm_dsets) != VK_SUCCESS) { rc = -27; goto cleanup; }
        for (uint32_t m = 0; m < mesh_count; m++) {
            VkDescriptorBufferInfo u_bi = { .buffer = ubuf.buf, .offset = 0, .range = sizeof(FrameUniforms) };
            VkDescriptorBufferInfo i_bi = { .buffer = inst_buf.buf, .offset = bucket_offsets[m], .range = (counts[m] > 0 ? counts[m] : 1u) * sizeof(DrawInstance) };
            VkWriteDescriptorSet vw[4] = {
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = vsm_dsets[m], .dstBinding = 0,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = vsm_dsets[m], .dstBinding = 1,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &i_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = vsm_dsets[m], .dstBinding = 11, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &sw_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = vsm_dsets[m], .dstBinding = 12, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bm_bi },
            };
            vkUpdateDescriptorSets(dev, 4, vw, 0, NULL);
        }
    }

    VkDescriptorSet mega_cull_dset = VK_NULL_HANDLE, restir_a_dset = VK_NULL_HANDLE, restir_b_dset = VK_NULL_HANDLE;
    if (mega_cull_pso) {
        VkDescriptorSetLayout mdsls[3] = { mega_dsl, mega_dsl, mega_dsl };
        VkDescriptorSet mdsets[3] = { VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE };
        VkDescriptorSetAllocateInfo mdsai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = dpool, .descriptorSetCount = run_full_wave4 ? 3u : 1u, .pSetLayouts = mdsls,
        };
        if (vkAllocateDescriptorSets(dev, &mdsai, mdsets) != VK_SUCCESS) { rc = -27; goto cleanup; }
        mega_cull_dset = mdsets[0];
        restir_a_dset = mdsets[1];
        restir_b_dset = mdsets[2];

        VkDescriptorBufferInfo b0 = { ubuf.buf, 0, sizeof(FrameUniforms) };
        VkDescriptorBufferInfo b2 = { cluster_buf.buf, 0, cluster_buf.size };
        VkDescriptorBufferInfo b4 = { out_cmds_buf.buf, 0, out_cmds_buf.size };
        VkDescriptorBufferInfo b5 = { counter_buf.buf, 0, 64u };
        VkDescriptorBufferInfo b6 = { light_buf.buf, 0, light_buf.size };
        VkDescriptorBufferInfo b9 = { cloth_buf.buf, 0, cloth_buf.size }; // Real GPU XPBD cloth buffer, zero aliasing!

        // Pass 0: mega_cull_dset
        VkDescriptorBufferInfo c_b1 = { cull_ubuf.buf, 0, sizeof(PoraVkMegaCullUniforms) };
        VkDescriptorBufferInfo c_b3 = { hiz_buf.buf, 0, hiz_buf.size };
        VkDescriptorBufferInfo c_b7 = { restir_prev_buf.buf, 0, restir_prev_buf.size };
        VkDescriptorBufferInfo c_b8 = { restir_tmp_buf.buf, 0, restir_tmp_buf.size };
        VkWriteDescriptorSet mw0[10] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = mega_cull_dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &b0 },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = mega_cull_dset, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &c_b1 },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = mega_cull_dset, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b2 },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = mega_cull_dset, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &c_b3 },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = mega_cull_dset, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b4 },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = mega_cull_dset, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b5 },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = mega_cull_dset, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b6 },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = mega_cull_dset, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &c_b7 },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = mega_cull_dset, .dstBinding = 8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &c_b8 },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = mega_cull_dset, .dstBinding = 9, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b9 },
        };
        vkUpdateDescriptorSets(dev, 10, mw0, 0, NULL);

        if (run_full_wave4) {
            VkDescriptorBufferInfo ra_b1 = { restir_a_ubuf.buf, 0, sizeof(PoraVkMegaCullUniforms) };
            VkDescriptorBufferInfo rb_b1 = { restir_b_ubuf.buf, 0, sizeof(PoraVkMegaCullUniforms) };
            VkDescriptorBufferInfo td_b3 = { tile_depth_buf.buf, 0, tile_depth_buf.size };
            VkDescriptorBufferInfo rt_b7 = { restir_tmp_buf.buf, 0, restir_tmp_buf.size };
            VkDescriptorBufferInfo rf_b8 = { restir_buf.buf, 0, restir_buf.size };
            VkWriteDescriptorSet mwa[10] = {
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = restir_a_dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &b0 },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = restir_a_dset, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &ra_b1 },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = restir_a_dset, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b2 },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = restir_a_dset, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &td_b3 },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = restir_a_dset, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b4 },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = restir_a_dset, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b5 },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = restir_a_dset, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b6 },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = restir_a_dset, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &c_b7 },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = restir_a_dset, .dstBinding = 8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &c_b8 },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = restir_a_dset, .dstBinding = 9, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b9 },
            };
            vkUpdateDescriptorSets(dev, 10, mwa, 0, NULL);

            VkWriteDescriptorSet mwb[10] = {
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = restir_b_dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &b0 },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = restir_b_dset, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &rb_b1 },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = restir_b_dset, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b2 },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = restir_b_dset, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &td_b3 },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = restir_b_dset, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b4 },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = restir_b_dset, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b5 },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = restir_b_dset, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b6 },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = restir_b_dset, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &rt_b7 },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = restir_b_dset, .dstBinding = 8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &rf_b8 },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = restir_b_dset, .dstBinding = 9, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b9 },
            };
            vkUpdateDescriptorSets(dev, 10, mwb, 0, NULL);
        }
    }

    VkDescriptorSet hiz_dset = VK_NULL_HANDLE, vsm_fb_dset = VK_NULL_HANDLE;
    VkDescriptorSet rc_gtao_dset = VK_NULL_HANDLE, rc_merge_dset = VK_NULL_HANDLE, rt_sdf_dset = VK_NULL_HANDLE;
    VkDescriptorSet ssr_dset = VK_NULL_HANDLE;
    VkDescriptorSet part_cs_dset = VK_NULL_HANDLE, part_gfx_dset = VK_NULL_HANDLE;
    VkDescriptorSet bloom_down_dset[PORA_VK_BLOOM_MIPS] = {0};
    VkDescriptorSet bloom_up_dset[PORA_VK_BLOOM_MIPS - 1u] = {0};
    VkDescriptorSet post_gfx_dset = VK_NULL_HANDLE;
    VkDescriptorSet nanite_cull_dset = VK_NULL_HANDLE, nanite_cull_pcg_dset = VK_NULL_HANDLE, pcg_scatter_dset = VK_NULL_HANDLE;
    VkDescriptorSet nanite_hw_dset = VK_NULL_HANDLE;
    VkDescriptorSet nanite_sw_dset = VK_NULL_HANDLE, nanite_merge_dset = VK_NULL_HANDLE;
    VkDescriptorSet nanite_shade_dset = VK_NULL_HANDLE, nanite_tsr_dset = VK_NULL_HANDLE;

    if (run_full_wave4) {
        VkDescriptorBufferInfo u_bi = { ubuf.buf, 0, sizeof(FrameUniforms) };
        VkDescriptorBufferInfo l_bi = { light_buf.buf, 0, (clamped_lights > 0 ? clamped_lights : 1u) * sizeof(PointLightGpu) };
        VkDescriptorImageInfo sd_ii = { .imageView = use_nanite ? nanite_merged_depth_img.view : scene_depth_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        VkDescriptorImageInfo hdr_ii = { .imageView = res_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };

        // Hi-Z Downsample dset
        VkDescriptorSetAllocateInfo hai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &hiz_dsl };
        if (vkAllocateDescriptorSets(dev, &hai, &hiz_dset) != VK_SUCCESS) { rc = -27; goto cleanup; }
        VkDescriptorBufferInfo hz_bi = { hiz_buf.buf, 0, hiz_buf.size };
        VkDescriptorBufferInfo td_bi = { tile_depth_buf.buf, 0, tile_depth_buf.size };
        VkWriteDescriptorSet hw_w[4] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = hiz_dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = hiz_dset, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &sd_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = hiz_dset, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &hz_bi },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = hiz_dset, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &td_bi },
        };
        vkUpdateDescriptorSets(dev, 4, hw_w, 0, NULL);

        // VSM Feedback dset
        VkDescriptorSetAllocateInfo vfai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &vsm_fb_dsl };
        if (vkAllocateDescriptorSets(dev, &vfai, &vsm_fb_dset) != VK_SUCCESS) { rc = -27; goto cleanup; }
        VkDescriptorBufferInfo vf_bi = { vsm_flags_buf.buf, 0, vsm_flags_buf.size };
        VkWriteDescriptorSet vfw[3] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = vsm_fb_dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = vsm_fb_dset, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &sd_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = vsm_fb_dset, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &vf_bi },
        };
        vkUpdateDescriptorSets(dev, 3, vfw, 0, NULL);

        // RC GI + GTAO dsets
        VkDescriptorSetLayout rc_dsls[2] = { rc_dsl, rc_dsl };
        VkDescriptorSet rc_sets[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
        VkDescriptorSetAllocateInfo rcai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = 2, .pSetLayouts = rc_dsls };
        if (vkAllocateDescriptorSets(dev, &rcai, rc_sets) != VK_SUCCESS) { rc = -27; goto cleanup; }
        rc_gtao_dset = rc_sets[0];
        rc_merge_dset = rc_sets[1];

        VkDescriptorImageInfo gi_raw_rw = { .imageView = gi_ao_raw_img.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
        VkDescriptorImageInfo gi_raw_ro = { .imageView = gi_ao_raw_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        VkDescriptorImageInfo gi_mrg_rw = { .imageView = gi_ao_merged_img.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
        VkWriteDescriptorSet rcw0[5] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rc_gtao_dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rc_gtao_dset, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &sd_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rc_gtao_dset, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &fb_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rc_gtao_dset, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &l_bi },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rc_gtao_dset, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &gi_raw_rw },
        };
        vkUpdateDescriptorSets(dev, 5, rcw0, 0, NULL);

        VkWriteDescriptorSet rcw1[5] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rc_merge_dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rc_merge_dset, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &sd_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rc_merge_dset, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &gi_raw_ro },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rc_merge_dset, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &l_bi },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rc_merge_dset, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &gi_mrg_rw },
        };
        vkUpdateDescriptorSets(dev, 5, rcw1, 0, NULL);

        // Pass 4B RT SDF Trace dset + Isolated Hardware VK_KHR_ray_query dset
        if (run_full_wave6 && rt_dsl != VK_NULL_HANDLE) {
            VkDescriptorSetAllocateInfo rtai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &rt_dsl };
            if (vkAllocateDescriptorSets(dev, &rtai, &rt_sdf_dset) != VK_SUCCESS) { rc = -27; goto cleanup; }
            VkDescriptorBufferInfo occ_bi = { sdf_occluders_buf.buf, 0, sdf_occluders_buf.size };
            VkDescriptorImageInfo rt_rw = { .imageView = rt_shadow_refl_img.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
            VkWriteDescriptorSet rtw[6] = {
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rt_sdf_dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rt_sdf_dset, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &sd_ii },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rt_sdf_dset, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &fb_ii },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rt_sdf_dset, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &occ_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rt_sdf_dset, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &l_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rt_sdf_dset, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &rt_rw },
            };
            vkUpdateDescriptorSets(dev, 6, rtw, 0, NULL);

#if PORA_VK_HAS_RT_HEADERS
            if (want_hw_rt && rt_hw_dsl != VK_NULL_HANDLE && rt_tlas != VK_NULL_HANDLE) {
                VkDescriptorSetAllocateInfo rthai = {
                    .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                    .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &rt_hw_dsl,
                };
                if (vkAllocateDescriptorSets(dev, &rthai, &rt_hw_dset) != VK_SUCCESS) { rc = -27; goto cleanup; }
                VkWriteDescriptorSetAccelerationStructureKHR as_write = {
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
                    .accelerationStructureCount = 1u,
                    .pAccelerationStructures = &rt_tlas,
                };
                VkDescriptorBufferInfo ri_bi = { rt_inst_buf.buf, 0, rt_inst_buf.size };
                VkDescriptorBufferInfo rv_bi = { vbuf.buf, 0, vbuf.size };
                VkDescriptorBufferInfo rx_bi = { ibuf.buf, 0, ibuf.size };
                VkDescriptorBufferInfo rm_bi = { rt_meshes_buf.buf, 0, rt_meshes_buf.size };
                VkDescriptorBufferInfo rtm_bi = { tlas_inst_map_buf.buf, 0, tlas_inst_map_buf.size };
                VkWriteDescriptorSet rthw[11] = {
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rt_hw_dset, .dstBinding = 0,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,             .pBufferInfo = &u_bi },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rt_hw_dset, .dstBinding = 1,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,              .pImageInfo  = &sd_ii },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rt_hw_dset, .dstBinding = 2,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,              .pImageInfo  = &fb_ii },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .pNext = &as_write, .dstSet = rt_hw_dset, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rt_hw_dset, .dstBinding = 4,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             .pBufferInfo = &l_bi },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rt_hw_dset, .dstBinding = 5,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,              .pImageInfo  = &rt_rw },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rt_hw_dset, .dstBinding = 6,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             .pBufferInfo = &ri_bi },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rt_hw_dset, .dstBinding = 7,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             .pBufferInfo = &rv_bi },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rt_hw_dset, .dstBinding = 8,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             .pBufferInfo = &rx_bi },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rt_hw_dset, .dstBinding = 9,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             .pBufferInfo = &rm_bi },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = rt_hw_dset, .dstBinding = 10, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             .pBufferInfo = &rtm_bi },
                };
                vkUpdateDescriptorSets(dev, 11, rthw, 0, NULL);
            }
#endif
        }

        // Bloom Downsample (5) + Upsample (4) dsets
        VkDescriptorSetLayout b_dsls[9];
        for (uint32_t i = 0; i < 9u; i++) b_dsls[i] = post_cs_dsl;
        VkDescriptorSet b_sets[9] = {0};
        VkDescriptorSetAllocateInfo bai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = 9, .pSetLayouts = b_dsls };
        if (vkAllocateDescriptorSets(dev, &bai, b_sets) != VK_SUCCESS) { rc = -27; goto cleanup; }
        for (uint32_t m = 0; m < PORA_VK_BLOOM_MIPS; m++) {
            bloom_down_dset[m] = b_sets[m];
            VkDescriptorImageInfo src_ii = { .imageView = (m == 0u) ? res_img.view : bloom_down_img[m - 1u].view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            VkDescriptorImageInfo dst_ii = { .imageView = bloom_down_img[m].view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
            VkWriteDescriptorSet bw[7] = {
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = bloom_down_dset[m], .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = bloom_down_dset[m], .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &src_ii },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = bloom_down_dset[m], .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &sd_ii },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = bloom_down_dset[m], .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &fb_ii },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = bloom_down_dset[m], .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,        .pImageInfo  = &smp_ii },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = bloom_down_dset[m], .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &vsm_ii },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = bloom_down_dset[m], .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &dst_ii },
            };
            vkUpdateDescriptorSets(dev, 7, bw, 0, NULL);
        }
        for (uint32_t m = 0; m < PORA_VK_BLOOM_MIPS - 1u; m++) {
            bloom_up_dset[m] = b_sets[PORA_VK_BLOOM_MIPS + m];
            VkDescriptorImageInfo cur_ii = { .imageView = bloom_down_img[m].view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            VkDescriptorImageInfo lo_ii  = { .imageView = (m == PORA_VK_BLOOM_MIPS - 2u) ? bloom_down_img[m + 1u].view : bloom_up_img[m + 1u].view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            VkDescriptorImageInfo dst_ii = { .imageView = bloom_up_img[m].view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
            VkWriteDescriptorSet bw[7] = {
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = bloom_up_dset[m], .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = bloom_up_dset[m], .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &cur_ii },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = bloom_up_dset[m], .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &sd_ii },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = bloom_up_dset[m], .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &lo_ii },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = bloom_up_dset[m], .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,        .pImageInfo  = &smp_ii },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = bloom_up_dset[m], .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &vsm_ii },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = bloom_up_dset[m], .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &dst_ii },
            };
            vkUpdateDescriptorSets(dev, 7, bw, 0, NULL);
        }

        // SSR Compute dset + Post AgX Graphics dset (with Wave 5 t7 ssr_tex)
        VkDescriptorSetAllocateInfo ssr_ai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &post_cs_dsl };
        if (vkAllocateDescriptorSets(dev, &ssr_ai, &ssr_dset) != VK_SUCCESS) { rc = -27; goto cleanup; }
        VkDescriptorImageInfo ssr_rw = { .imageView = ssr_img.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
        VkWriteDescriptorSet ssr_w[7] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ssr_dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ssr_dset, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &hdr_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ssr_dset, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &sd_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ssr_dset, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &fb_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ssr_dset, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,        .pImageInfo  = &smp_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ssr_dset, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &vsm_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ssr_dset, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &ssr_rw },
        };
        vkUpdateDescriptorSets(dev, 7, ssr_w, 0, NULL);

        VkDescriptorSetAllocateInfo pgai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &post_gfx_dsl };
        if (vkAllocateDescriptorSets(dev, &pgai, &post_gfx_dset) != VK_SUCCESS) { rc = -27; goto cleanup; }
        VkDescriptorImageInfo bloom0_ii = { .imageView = (diag_mode <= 0.5f) ? bloom_up_img[0].view : fallback_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        VkDescriptorImageInfo ssr_ro_ii = { .imageView = (diag_mode <= 0.5f) ? ssr_img.view : fallback_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        VkWriteDescriptorSet pgw[7] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = post_gfx_dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = post_gfx_dset, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &hdr_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = post_gfx_dset, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &sd_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = post_gfx_dset, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &bloom0_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = post_gfx_dset, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,        .pImageInfo  = &smp_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = post_gfx_dset, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &vsm_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = post_gfx_dset, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &ssr_ro_ii },
        };
        vkUpdateDescriptorSets(dev, 7, pgw, 0, NULL);

        if (run_full_wave5) {
            VkDescriptorSetAllocateInfo pcs_ai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &part_cs_dsl };
            VkDescriptorSetAllocateInfo pgx_ai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &part_gfx_dsl };
            if (vkAllocateDescriptorSets(dev, &pcs_ai, &part_cs_dset) != VK_SUCCESS
             || vkAllocateDescriptorSets(dev, &pgx_ai, &part_gfx_dset) != VK_SUCCESS) { rc = -27; goto cleanup; }

            VkDescriptorBufferInfo ps_u_bi = { particle_sim_ubuf.buf, 0, sizeof(PoraVkParticleSimUniforms) };
            VkDescriptorBufferInfo em_bi   = { emitter_buf.buf, 0, emitter_buf.size };
            VkDescriptorBufferInfo pt_bi   = { particles_buf.buf, 0, particles_buf.size };
            VkDescriptorBufferInfo al_bi   = { particle_alive_buf.buf, 0, 16u };
            VkWriteDescriptorSet pcsw[5] = {
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = part_cs_dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = part_cs_dset, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &ps_u_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = part_cs_dset, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &em_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = part_cs_dset, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &pt_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = part_cs_dset, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &al_bi },
            };
            vkUpdateDescriptorSets(dev, 5, pcsw, 0, NULL);

            VkWriteDescriptorSet pgxw[3] = {
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = part_gfx_dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = part_gfx_dset, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &sd_ii },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = part_gfx_dset, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &pt_bi },
            };
            vkUpdateDescriptorSets(dev, 3, pgxw, 0, NULL);
        }

        if (use_nanite) {
            VkDescriptorSetLayout ndsls[8] = {
                nanite_cull_dsl, nanite_hw_dsl, nanite_sw_dsl,
                nanite_merge_dsl, nanite_shade_dsl, nanite_tsr_dsl,
                nanite_cull_dsl, use_pcg ? pcg_scatter_dsl : nanite_cull_dsl
            };
            VkDescriptorSet ndsets[8] = {0};
            VkDescriptorSetAllocateInfo ndai = {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                .descriptorPool = dpool, .descriptorSetCount = use_pcg ? 8u : 6u, .pSetLayouts = ndsls,
            };
            if (vkAllocateDescriptorSets(dev, &ndai, ndsets) != VK_SUCCESS) { rc = -27; goto cleanup; }
            nanite_cull_dset     = ndsets[0];
            nanite_hw_dset       = ndsets[1];
            nanite_sw_dset       = ndsets[2];
            nanite_merge_dset    = ndsets[3];
            nanite_shade_dset    = ndsets[4];
            nanite_tsr_dset      = ndsets[5];
            nanite_cull_pcg_dset = use_pcg ? ndsets[6] : VK_NULL_HANDLE;
            pcg_scatter_dset     = use_pcg ? ndsets[7] : VK_NULL_HANDLE;

            VkDescriptorBufferInfo ncu_bi  = { nanite_cull_ubuf.buf, 0, sizeof(PoraVkNaniteCullParams) };
            VkDescriptorBufferInfo ncup_bi = { nanite_cull_pcg_ubuf.buf, 0, sizeof(PoraVkNaniteCullParams) };
            VkDescriptorBufferInfo pcgu_bi = { pcg_scatter_ubuf.buf, 0, sizeof(PcgScatterParams) };
            VkDescriptorBufferInfo ni_bi   = { nanite_inst_buf.buf, 0, nanite_inst_buf.size };
            VkDescriptorBufferInfo npi_bi  = { nanite_prev_inst_buf.buf, 0, nanite_prev_inst_buf.size };
            VkDescriptorBufferInfo nm_bi   = { nanite_meshes_buf.buf, 0, nanite_meshes_buf.size };
            VkDescriptorBufferInfo ncl_bi  = { nanite_clusters_buf.buf, 0, nanite_clusters_buf.size };
            VkDescriptorBufferInfo nvt_bi  = { nanite_vis_tasks_buf.buf, 0, nanite_vis_tasks_buf.size };
            VkDescriptorBufferInfo nq_bi   = { nanite_queues_buf.buf, 0, nanite_queues_buf.size };
            VkDescriptorBufferInfo ncnt_bi = { nanite_counters_buf.buf, 0, nanite_counters_buf.size };
            VkDescriptorBufferInfo nvb_bi  = { vbuf.buf, 0, vbuf.size };
            VkDescriptorBufferInfo ntr_bi  = { nanite_tris_buf.buf, 0, nanite_tris_buf.size };
            VkDescriptorBufferInfo nsd_bi  = { nanite_sw_depth_buf.buf, 0, nanite_sw_depth_buf.size };
            VkDescriptorBufferInfo nsi_bi  = { nanite_sw_id_buf.buf, 0, nanite_sw_id_buf.size };
            VkDescriptorBufferInfo nbb_bi  = { nb_svt_blocks_buf.buf, 0, nb_svt_blocks_buf.size };
            VkDescriptorBufferInfo nbw_bi  = { nb_svt_weights_ubuf.buf, 0, sizeof(PoraVkNbSvtWeightsUbo) };

            VkDescriptorImageInfo hw_vis_ro = { .imageView = nanite_hw_vis_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            VkDescriptorImageInfo hw_dep_ro = { .imageView = nanite_hw_depth_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            VkDescriptorImageInfo mvis_rw   = { .imageView = nanite_merged_vis_img.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
            VkDescriptorImageInfo mdep_rw   = { .imageView = nanite_merged_depth_img.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
            VkDescriptorImageInfo mvis_ro   = { .imageView = nanite_merged_vis_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            VkDescriptorImageInfo mdep_ro   = { .imageView = nanite_merged_depth_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            VkDescriptorImageInfo nhdr_rw   = { .imageView = nanite_hdr_raw_img.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
            VkDescriptorImageInfo nhdr_ro   = { .imageView = nanite_hdr_raw_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            VkDescriptorImageInfo nmot_rw   = { .imageView = nanite_motion_img.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
            VkDescriptorImageInfo nmot_ro   = { .imageView = nanite_motion_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            VkDescriptorImageInfo tsr_rw    = { .imageView = res_img.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };

            VkWriteDescriptorSet ncw[12] = {
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_dset, .dstBinding = 0,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_dset, .dstBinding = 1,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &ncu_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_dset, .dstBinding = 2,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &fb_ii },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_dset, .dstBinding = 3,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &ni_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_dset, .dstBinding = 4,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nm_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_dset, .dstBinding = 5,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &ncl_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_dset, .dstBinding = 6,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nvt_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_dset, .dstBinding = 7,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nq_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_dset, .dstBinding = 8,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &ncnt_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_dset, .dstBinding = 9,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &sw_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_dset, .dstBinding = 10, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bm_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_dset, .dstBinding = 11, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nvb_bi },
            };
            vkUpdateDescriptorSets(dev, 12, ncw, 0, NULL);

            VkWriteDescriptorSet nhww[7] = {
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_hw_dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_hw_dset, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &ni_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_hw_dset, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &ncl_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_hw_dset, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nvt_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_hw_dset, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nq_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_hw_dset, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nvb_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_hw_dset, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &ntr_bi },
            };
            vkUpdateDescriptorSets(dev, 7, nhww, 0, NULL);

            VkWriteDescriptorSet nsww[9] = {
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_sw_dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_sw_dset, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &ni_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_sw_dset, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &ncl_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_sw_dset, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nvt_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_sw_dset, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nq_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_sw_dset, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nvb_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_sw_dset, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &ntr_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_sw_dset, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nsd_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_sw_dset, .dstBinding = 8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nsi_bi },
            };
            vkUpdateDescriptorSets(dev, 9, nsww, 0, NULL);

            VkWriteDescriptorSet nmrgw[7] = {
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_merge_dset, .dstBinding = 0,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_merge_dset, .dstBinding = 7,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nsd_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_merge_dset, .dstBinding = 8,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nsi_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_merge_dset, .dstBinding = 9,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &hw_vis_ro },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_merge_dset, .dstBinding = 10, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &hw_dep_ro },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_merge_dset, .dstBinding = 11, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &mvis_rw },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_merge_dset, .dstBinding = 12, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &mdep_rw },
            };
            vkUpdateDescriptorSets(dev, 7, nmrgw, 0, NULL);

            VkWriteDescriptorSet nshdw[16] = {
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_shade_dset, .dstBinding = 0,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_shade_dset, .dstBinding = 1,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &nbw_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_shade_dset, .dstBinding = 2,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &mvis_ro },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_shade_dset, .dstBinding = 3,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &vsm_ii },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_shade_dset, .dstBinding = 4,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &gi_ii },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_shade_dset, .dstBinding = 5,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &rt_ro_ii },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_shade_dset, .dstBinding = 6,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &ni_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_shade_dset, .dstBinding = 7,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &npi_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_shade_dset, .dstBinding = 8,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nvt_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_shade_dset, .dstBinding = 9,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &ncl_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_shade_dset, .dstBinding = 10, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nvb_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_shade_dset, .dstBinding = 11, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &ntr_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_shade_dset, .dstBinding = 12, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nbb_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_shade_dset, .dstBinding = 13, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &l_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_shade_dset, .dstBinding = 14, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &nhdr_rw },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_shade_dset, .dstBinding = 15, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &nmot_rw },
            };
            vkUpdateDescriptorSets(dev, 16, nshdw, 0, NULL);

            VkWriteDescriptorSet ntsrw[7] = {
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_tsr_dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_tsr_dset, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &nhdr_ro },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_tsr_dset, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &nmot_ro },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_tsr_dset, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &mdep_ro },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_tsr_dset, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &fb_ii },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_tsr_dset, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,        .pImageInfo  = &smp_ii },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_tsr_dset, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo  = &tsr_rw },
            };
            vkUpdateDescriptorSets(dev, 7, ntsrw, 0, NULL);

            if (use_pcg) {
                VkWriteDescriptorSet ncw_pcg[12] = {
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_pcg_dset, .dstBinding = 0,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_pcg_dset, .dstBinding = 1,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &ncup_bi },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_pcg_dset, .dstBinding = 2,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &fb_ii },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_pcg_dset, .dstBinding = 3,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &ni_bi },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_pcg_dset, .dstBinding = 4,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nm_bi },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_pcg_dset, .dstBinding = 5,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &ncl_bi },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_pcg_dset, .dstBinding = 6,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nvt_bi },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_pcg_dset, .dstBinding = 7,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nq_bi },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_pcg_dset, .dstBinding = 8,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &ncnt_bi },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_pcg_dset, .dstBinding = 9,  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &sw_bi },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_pcg_dset, .dstBinding = 10, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bm_bi },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = nanite_cull_pcg_dset, .dstBinding = 11, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &nvb_bi },
                };
                vkUpdateDescriptorSets(dev, 12, ncw_pcg, 0, NULL);

                VkWriteDescriptorSet pcgw[4] = {
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = pcg_scatter_dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &pcgu_bi },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = pcg_scatter_dset, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &ni_bi },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = pcg_scatter_dset, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &npi_bi },
                    { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = pcg_scatter_dset, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &ncnt_bi },
                };
                vkUpdateDescriptorSets(dev, 4, pcgw, 0, NULL);
            }
        }
    }

    // Command Buffer Recording
    VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = gfx_q };
    if (vkCreateCommandPool(dev, &cpci, NULL, &cpool) != VK_SUCCESS) { rc = -28; goto cleanup; }
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(dev, &cbai, &cmd) != VK_SUCCESS) { rc = -28; goto cleanup; }

    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) { rc = -29; goto cleanup; }
    if (qpool != VK_NULL_HANDLE) vkCmdResetQueryPool(cmd, qpool, 0, 24u);

    // Clear 1x1 fallback textures (zero + neutral normal + neutral RT (0,0,0,1)) & upload optional SVT atlases
    vk_transition_image(cmd, fallback_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    vk_transition_image(cmd, fallback_normal_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    vk_transition_image(cmd, fallback_rt_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkClearColorValue zero_col = { .float32 = {0.0f, 0.0f, 0.0f, 0.0f} };
    VkClearColorValue neutral_norm_col = { .float32 = {128.0f / 255.0f, 128.0f / 255.0f, 1.0f, 128.0f / 255.0f} };
    VkClearColorValue neutral_rt_col = { .float32 = {0.0f, 0.0f, 0.0f, 1.0f} };
    VkImageSubresourceRange csr = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    vkCmdClearColorImage(cmd, fallback_img.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero_col, 1, &csr);
    vkCmdClearColorImage(cmd, fallback_normal_img.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &neutral_norm_col, 1, &csr);
    vkCmdClearColorImage(cmd, fallback_rt_img.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &neutral_rt_col, 1, &csr);
    vk_transition_image(cmd, fallback_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    vk_transition_image(cmd, fallback_normal_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    vk_transition_image(cmd, fallback_rt_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    if (has_svt) {
        vk_transition_image(cmd, svt_atlas_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        vk_transition_image(cmd, svt_ind_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy ca = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageExtent = { g_vk_svt.atlas_w, g_vk_svt.atlas_h, 1 } };
        VkBufferImageCopy ci_r = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageExtent = { g_vk_svt.ind_w, g_vk_svt.ind_h, 1 } };
        vkCmdCopyBufferToImage(cmd, svt_atlas_stg.buf, svt_atlas_img.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ca);
        vkCmdCopyBufferToImage(cmd, svt_ind_stg.buf, svt_ind_img.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ci_r);
        vk_transition_image(cmd, svt_atlas_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        vk_transition_image(cmd, svt_ind_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    }
    if (has_svt_normal) {
        vk_transition_image(cmd, svt_normal_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy cn = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageExtent = { g_vk_svt.normal_w, g_vk_svt.normal_h, 1 } };
        vkCmdCopyBufferToImage(cmd, svt_normal_stg.buf, svt_normal_img.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cn);
        vk_transition_image(cmd, svt_normal_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    }

    // PASS N-1 (GPU PCG Scatter) + PASS N0 (Wave 8 Nanite Continuous Cut + PCG Cull + Pre-Skin) OR PASS 0 (Legacy MegaCull) + XPBD Cloth
    uint32_t sampled_pass_mask = 0u;
    if (use_nanite) {
        sampled_pass_mask |= (1u << 0);
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0u);
        if (use_pcg) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pcg_scatter_pso);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pcg_scatter_playout, 0, 1, &pcg_scatter_dset, 0, NULL);
            vkCmdDispatch(cmd, (PORA_VK_PCG_MAX_INSTANCES + 63u) / 64u, 1, 1);
            vk_memory_barrier(cmd,
                VK_ACCESS_SHADER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
        if (nanite_total_pairs > 0u || use_pcg) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, nanite_cull_pso);
            if (nanite_total_pairs > 0u) {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, nanite_cull_playout, 0, 1, &nanite_cull_dset, 0, NULL);
                vkCmdDispatch(cmd, (nanite_total_pairs + 63u) / 64u, 1, 1);
            }
            if (use_pcg) {
                if (nanite_total_pairs > 0u) {
                    vk_memory_barrier(cmd,
                        VK_ACCESS_SHADER_WRITE_BIT,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                }
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, nanite_cull_playout, 0, 1, &nanite_cull_pcg_dset, 0, NULL);
                vkCmdDispatch(cmd, (PORA_VK_PCG_MAX_INSTANCES * 80u + 63u) / 64u, 1, 1);
            }
            vk_memory_barrier(cmd,
                VK_ACCESS_SHADER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT);
            if (any_skinned) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, nanite_skin_pso);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, nanite_cull_playout, 0, 1, &nanite_cull_dset, 0, NULL);
                vkCmdDispatchIndirect(cmd, nanite_counters_buf.buf, 20u);
                vk_memory_barrier(cmd,
                    VK_ACCESS_SHADER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            }
        }
        if (xpbd_cloth_pso) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, xpbd_cloth_pso);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mega_playout, 0, 1, &mega_cull_dset, 0, NULL);
            vkCmdDispatch(cmd, (PORA_VK_GPU_CLOTH_VERTS + 63u) / 64u, 1, 1);
        }
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 1u);
    } else if ((mega_cull_pso && cull_c_count > 0) || xpbd_cloth_pso) {
        sampled_pass_mask |= (1u << 0);
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0u);
        if (mega_cull_pso && cull_c_count > 0) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mega_cull_pso);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mega_playout, 0, 1, &mega_cull_dset, 0, NULL);
            vkCmdDispatch(cmd, (uint32_t)((cull_c_count + 63u) / 64u), 1, 1);
        }
        if (xpbd_cloth_pso) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, xpbd_cloth_pso);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mega_playout, 0, 1, &mega_cull_dset, 0, NULL);
            vkCmdDispatch(cmd, (PORA_VK_GPU_CLOTH_VERTS + 63u) / 64u, 1, 1);
        }
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 1u);
    }

    // PASS 1: D32F VSM Shadow Atlas Depth Pass (2048^2 UltraAAA, 1024^2 CompetitiveEsports; skip water/VFX 3,11,25,26)
    if (vsm_pso) {
        sampled_pass_mask |= (1u << 1);
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 2u);
    }
    vk_transition_image(cmd, vsm_img.img, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, 0, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
    if (vsm_pso) {
        VkRenderingAttachmentInfo vsm_att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = vsm_img.view, .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = { .depthStencil = {1.0f, 0u} },
        };
        VkRenderingInfo vrinfo = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = { {0, 0}, {vsm_dim, vsm_dim} },
            .layerCount = 1, .pDepthAttachment = &vsm_att,
        };
        vkCmdBeginRendering(cmd, &vrinfo);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vsm_pso);
        VkDeviceSize vb_off = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &vbuf.buf, &vb_off);
        vkCmdBindIndexBuffer(cmd, ibuf.buf, 0, VK_INDEX_TYPE_UINT32);
        for (uint32_t m = 0; m < mesh_count; m++) {
            if (counts[m] == 0u || m == 3u || m == 11u || m == 25u || m == 26u) continue;
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vsm_playout, 0, 1, &vsm_dsets[m], 0, NULL);
            vkCmdDrawIndexedIndirect(cmd, indirect_buf.buf, (VkDeviceSize)m * sizeof(VkDrawIndexedIndirectCommand), 1, sizeof(VkDrawIndexedIndirectCommand));
        }
        vkCmdEndRendering(cmd);
    }
    vk_transition_image(cmd, vsm_img.img, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    if (vsm_pso) {
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 3u);
    }

    if (run_full_wave4) {
        if (use_nanite) {
            // PASS N1a: Non-Indexed Vertex-Pull HW VisBuffer (`nanite_hw_vis_vs/fs` via 1x `vkCmdDrawIndirect` @ 32)
            sampled_pass_mask |= (1u << 9);
            vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 18u);
            vk_transition_image(cmd, nanite_hw_vis_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
            vk_transition_image(cmd, nanite_hw_depth_img.img, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, 0, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
            {
                VkRenderingAttachmentInfo hv_att = {
                    .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                    .imageView = nanite_hw_vis_img.view, .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                    .clearValue = { .color = { .uint32 = {0u, 0u, 0u, 0u} } },
                };
                VkRenderingAttachmentInfo hd_att = {
                    .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                    .imageView = nanite_hw_depth_img.view, .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                    .clearValue = { .depthStencil = {1.0f, 0u} },
                };
                VkRenderingInfo hw_ri = {
                    .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                    .renderArea = { {0, 0}, {width, height} },
                    .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &hv_att, .pDepthAttachment = &hd_att,
                };
                vkCmdBeginRendering(cmd, &hw_ri);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, nanite_hw_vis_pso);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, nanite_hw_playout, 0, 1, &nanite_hw_dset, 0, NULL);
                vkCmdDrawIndirect(cmd, nanite_counters_buf.buf, 32u, 1u, 16u);
                vkCmdEndRendering(cmd);
            }
            vk_transition_image(cmd, nanite_hw_vis_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vk_transition_image(cmd, nanite_hw_depth_img.img, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 19u);

            // PASS N1b: 2-Pass 32-Bit Atomic SW Micro-Triangle Compute Rasterizer + Depth-Accurate Merge
            sampled_pass_mask |= (1u << 10);
            vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 20u);
            uint32_t gx8 = (width + 7u) / 8u;
            uint32_t gy8 = (height + 7u) / 8u;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, nanite_sw_clear_pso);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, nanite_sw_playout, 0, 1, &nanite_sw_dset, 0, NULL);
            vkCmdDispatch(cmd, gx8, gy8, 1);

            vk_memory_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, nanite_sw_depth_pso);
            vkCmdDispatchIndirect(cmd, nanite_counters_buf.buf, 48u);

            vk_memory_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, nanite_sw_vis_pso);
            vkCmdDispatchIndirect(cmd, nanite_counters_buf.buf, 48u);

            vk_memory_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vk_transition_image(cmd, nanite_merged_vis_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vk_transition_image(cmd, nanite_merged_depth_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, nanite_vis_merge_pso);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, nanite_merge_playout, 0, 1, &nanite_merge_dset, 0, NULL);
            vkCmdDispatch(cmd, gx8, gy8, 1);

            vk_transition_image(cmd, nanite_merged_vis_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vk_transition_image(cmd, nanite_merged_depth_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
            vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 21u);

            // PASS 2B: Hi-Z Downsample + VSM Feedback directly from canonical merged depth
            sampled_pass_mask |= (1u << 2);
            vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 4u);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hiz_pso);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hiz_playout, 0, 1, &hiz_dset, 0, NULL);
            vkCmdDispatch(cmd, (PORA_VK_RESTIR_COLS + 7u) / 8u, (PORA_VK_RESTIR_ROWS + 7u) / 8u, 1);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vsm_fb_pso);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vsm_fb_playout, 0, 1, &vsm_fb_dset, 0, NULL);
            uint32_t fb_x = (((width + 3u) / 4u) + 7u) / 8u;
            uint32_t fb_y = (((height + 3u) / 4u) + 7u) / 8u;
            vkCmdDispatch(cmd, fb_x, fb_y, 1);
            vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 5u);
        } else {
            // PASS 2A: 1x D32F Primary Depth Prepass
            sampled_pass_mask |= (1u << 2);
            vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 4u);
            vk_transition_image(cmd, scene_depth_img.img, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, 0, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
            {
                VkRenderingAttachmentInfo dp_att = {
                    .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                    .imageView = scene_depth_img.view, .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                    .clearValue = { .depthStencil = {1.0f, 0u} },
                };
                VkRenderingInfo dp_ri = {
                    .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                    .renderArea = { {0, 0}, {width, height} },
                    .layerCount = 1, .pDepthAttachment = &dp_att,
                };
                vkCmdBeginRendering(cmd, &dp_ri);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, depth_prepass_pso);
                VkDeviceSize vb_off = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &vbuf.buf, &vb_off);
                vkCmdBindIndexBuffer(cmd, ibuf.buf, 0, VK_INDEX_TYPE_UINT32);
                for (uint32_t m = 0; m < mesh_count; m++) {
                    if (counts[m] == 0u) continue;
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vsm_playout, 0, 1, &vsm_dsets[m], 0, NULL);
                    vkCmdDrawIndexedIndirect(cmd, indirect_buf.buf, (VkDeviceSize)m * sizeof(VkDrawIndexedIndirectCommand), 1, sizeof(VkDrawIndexedIndirectCommand));
                }
                vkCmdEndRendering(cmd);
            }
            vk_transition_image(cmd, scene_depth_img.img, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

            // PASS 2B: Single-Source Hi-Z Downsample + VSM Page Residency Feedback
            vk_memory_barrier(cmd, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hiz_pso);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hiz_playout, 0, 1, &hiz_dset, 0, NULL);
            vkCmdDispatch(cmd, (PORA_VK_RESTIR_COLS + 7u) / 8u, (PORA_VK_RESTIR_ROWS + 7u) / 8u, 1);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vsm_fb_pso);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vsm_fb_playout, 0, 1, &vsm_fb_dset, 0, NULL);
            uint32_t fb_x = (((width + 3u) / 4u) + 7u) / 8u;
            uint32_t fb_y = (((height + 3u) / 4u) + 7u) / 8u;
            vkCmdDispatch(cmd, fb_x, fb_y, 1);
            vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 5u);

            // PASS 3: 2-Pass GPU ReSTIR DI MegaLights (Legacy non-Nanite UltraAAA)
            sampled_pass_mask |= (1u << 3);
            vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 6u);
            vk_memory_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, restir_pso);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mega_playout, 0, 1, &restir_a_dset, 0, NULL);
            vkCmdDispatch(cmd, (PORA_VK_RESTIR_COLS + 7u) / 8u, (PORA_VK_RESTIR_ROWS + 7u) / 8u, 1);

            vk_memory_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mega_playout, 0, 1, &restir_b_dset, 0, NULL);
            vkCmdDispatch(cmd, (PORA_VK_RESTIR_COLS + 7u) / 8u, (PORA_VK_RESTIR_ROWS + 7u) / 8u, 1);
            vk_memory_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
            vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 7u);
        }

        // PASS 4: 4-Cascade Radiance Cascades GI + Screen-Space GTAO (4A Evaluate -> 4B Bilateral Merge)
        sampled_pass_mask |= (1u << 4);
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 8u);
        uint32_t gw = (hw + 7u) / 8u;
        uint32_t gh = (hh + 7u) / 8u;
        vk_transition_image(cmd, gi_ao_raw_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rc_gtao_pso);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rc_playout, 0, 1, &rc_gtao_dset, 0, NULL);
        vkCmdDispatch(cmd, gw, gh, 1);

        vk_transition_image(cmd, gi_ao_raw_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        vk_transition_image(cmd, gi_ao_merged_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rc_merge_pso);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rc_playout, 0, 1, &rc_merge_dset, 0, NULL);
        vkCmdDispatch(cmd, gw, gh, 1);
        vk_transition_image(cmd, gi_ao_merged_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 9u);

        // PASS 4B: Hardware VK_KHR_ray_query BLAS+TLAS (`rt_hw_query_cs`, rt_mode=3) OR Software SDF RT (`rt_sdf_trace_cs`, rt_mode=1)
        int ran_rt_pass = 0;
#if PORA_VK_HAS_RT_HEADERS
        if (want_hw_rt && rt_hw_pso != VK_NULL_HANDLE && rt_tlas != VK_NULL_HANDLE) {
            ran_rt_pass = 1;
            sampled_pass_mask |= (1u << 8);
            vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 16u);
            // 1) Build per-mesh BLASes
            for (uint32_t m = 0; m < mesh_count; m++) {
                if (rt_blas[m] == VK_NULL_HANDLE || rt_blas_tri_cnt[m] == 0u) continue;
                VkAccelerationStructureGeometryKHR blas_geom = {
                    .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
                    .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                    .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
                    .geometry = {
                        .triangles = {
                            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
                            .vertexData = { .deviceAddress = rt_vb_addr },
                            .vertexStride = sizeof(VertexGpu),
                            .maxVertex = (uint32_t)(v_count - 1u),
                            .indexType = VK_INDEX_TYPE_UINT32,
                            .indexData = { .deviceAddress = rt_ib_addr + (VkDeviceAddress)meshes_ptr[m].first_index * sizeof(uint32_t) },
                        },
                    },
                };
                VkAccelerationStructureBuildGeometryInfoKHR bgi = {
                    .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
                    .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                    .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
                    .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                    .dstAccelerationStructure = rt_blas[m],
                    .geometryCount = 1u,
                    .pGeometries = &blas_geom,
                    .scratchData = { .deviceAddress = rt_blas_scratch_addr[m] },
                };
                VkAccelerationStructureBuildRangeInfoKHR br = { .primitiveCount = rt_blas_tri_cnt[m] };
                const VkAccelerationStructureBuildRangeInfoKHR *p_br = &br;
                rt->pfn_cmd_build_as(cmd, 1u, &bgi, &p_br);
            }
            vk_memory_barrier(cmd,
                VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR,
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR);

            // 2) Build scene TLAS
            VkAccelerationStructureGeometryKHR tlas_geom = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
                .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
                .geometry = {
                    .instances = {
                        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                        .arrayOfPointers = VK_FALSE,
                        .data = { .deviceAddress = rt_tlas_desc_addr },
                    },
                },
            };
            VkAccelerationStructureBuildGeometryInfoKHR tbgi = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
                .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
                .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                .dstAccelerationStructure = rt_tlas,
                .geometryCount = 1u,
                .pGeometries = &tlas_geom,
                .scratchData = { .deviceAddress = rt_tlas_scratch_addr },
            };
            VkAccelerationStructureBuildRangeInfoKHR tbr = { .primitiveCount = rt_tlas_instances };
            const VkAccelerationStructureBuildRangeInfoKHR *p_tbr = &tbr;
            rt->pfn_cmd_build_as(cmd, 1u, &tbgi, &p_tbr);
            vk_memory_barrier(cmd,
                VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR,
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

            // 3) Dispatch isolated VK_KHR_ray_query compute shader (`rt_hw_query_cs`)
            vk_transition_image(cmd, rt_shadow_refl_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rt_hw_pso);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rt_hw_playout, 0, 1, &rt_hw_dset, 0, NULL);
            vkCmdDispatch(cmd, gw, gh, 1);
            vk_transition_image(cmd, rt_shadow_refl_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        } else
#endif
        if (rt_mode != PORA_VK_RT_MODE_OFF && rt_sdf_pso != VK_NULL_HANDLE) {
            ran_rt_pass = 1;
            sampled_pass_mask |= (1u << 8);
            vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 16u);
            vk_transition_image(cmd, rt_shadow_refl_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rt_sdf_pso);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rt_playout, 0, 1, &rt_sdf_dset, 0, NULL);
            vkCmdDispatch(cmd, gw, gh, 1);
            vk_transition_image(cmd, rt_shadow_refl_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        }
        if (ran_rt_pass) {
            vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 17u);
        }
    }

    // PASS N2 (Wave 8 Deferred VisBuffer + 8:1 NB-SVT + Motion) OR PASS 5 (Legacy Forward PBR)
    sampled_pass_mask |= (1u << 5);
    vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 10u);
    if (use_nanite) {
        vk_transition_image(cmd, nanite_hdr_raw_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        vk_transition_image(cmd, nanite_motion_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, nanite_shade_pso);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, nanite_shade_playout, 0, 1, &nanite_shade_dset, 0, NULL);
        vkCmdDispatch(cmd, (width + 7u) / 8u, (height + 7u) / 8u, 1);
    } else {
        if (!is_esports) {
            vk_transition_image(cmd, msaa_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
        }
        vk_transition_image(cmd, res_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
        vk_transition_image(cmd, depth_img.img, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, 0, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
        {
            VkRenderingAttachmentInfo color_att = {
                .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                .imageView = is_esports ? res_img.view : msaa_img.view,
                .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .resolveMode = is_esports ? VK_RESOLVE_MODE_NONE : VK_RESOLVE_MODE_AVERAGE_BIT,
                .resolveImageView = is_esports ? VK_NULL_HANDLE : res_img.view,
                .resolveImageLayout = is_esports ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                .storeOp = is_esports ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE,
                .clearValue = { .color = { .float32 = {0.02f, 0.03f, 0.06f, 0.0f} } },
            };
            VkRenderingAttachmentInfo depth_att = {
                .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                .imageView = depth_img.view, .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                .clearValue = { .depthStencil = {1.0f, 0u} },
            };
            VkRenderingInfo rinfo = {
                .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                .renderArea = { {0, 0}, {width, height} },
                .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &color_att, .pDepthAttachment = &depth_att,
            };
            vkCmdBeginRendering(cmd, &rinfo);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sky_pso);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, playout, 0, 1, &dsets[0], 0, NULL);
            vkCmdDraw(cmd, 3, 1, 0, 0);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mesh_pso);
            VkDeviceSize vb_off = 0;
            vkCmdBindVertexBuffers(cmd, 0, 1, &vbuf.buf, &vb_off);
            vkCmdBindIndexBuffer(cmd, ibuf.buf, 0, VK_INDEX_TYPE_UINT32);
            for (uint32_t m = 0; m < mesh_count; m++) {
                if (counts[m] == 0u) continue;
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, playout, 0, 1, &dsets[m], 0, NULL);
                vkCmdDrawIndexedIndirect(cmd, indirect_buf.buf, (VkDeviceSize)m * sizeof(VkDrawIndexedIndirectCommand), 1, sizeof(VkDrawIndexedIndirectCommand));
            }
            vkCmdEndRendering(cmd);
        }
    }
    vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 11u);

    // PASS 5B: GPU Particle Compute Sim + Soft-Depth Additive HDR Billboards
    if (run_full_wave5) {
        sampled_pass_mask |= (1u << 6);
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 12u);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, particle_sim_pso);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, part_cs_playout, 0, 1, &part_cs_dset, 0, NULL);
        vkCmdDispatch(cmd, (active_particles + 63u) / 64u, 1, 1);
        vk_memory_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT);

        if (diag_mode <= 0.5f) {
            VkImgAlloc *ptgt = use_nanite ? &nanite_hdr_raw_img : &res_img;
            vk_transition_image(
                cmd, ptgt->img, VK_IMAGE_ASPECT_COLOR_BIT,
                use_nanite ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                use_nanite ? VK_ACCESS_SHADER_WRITE_BIT : VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                use_nanite ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
            );
            VkRenderingAttachmentInfo part_att = {
                .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                .imageView = ptgt->view, .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            };
            VkRenderingInfo part_ri = {
                .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                .renderArea = { {0, 0}, {width, height} },
                .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &part_att,
            };
            vkCmdBeginRendering(cmd, &part_ri);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, particle_hdr_pso);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, part_gfx_playout, 0, 1, &part_gfx_dset, 0, NULL);
            vkCmdDraw(cmd, active_particles * 6u, 1, 0, 0);
            vkCmdEndRendering(cmd);
        }
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 13u);
    }

    // PASS N3: Clean-Room MIT Temporal Super Resolution (`nanite_tsr_resolve_cs` -> `res_img`)
    if (use_nanite) {
        sampled_pass_mask |= (1u << 11);
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 22u);
        if (run_full_wave5 && diag_mode <= 0.5f) {
            vk_transition_image(cmd, nanite_hdr_raw_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        } else {
            vk_transition_image(cmd, nanite_hdr_raw_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
        vk_transition_image(cmd, nanite_motion_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        vk_transition_image(cmd, res_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, nanite_tsr_pso);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, nanite_tsr_playout, 0, 1, &nanite_tsr_dset, 0, NULL);
        vkCmdDispatch(cmd, (width + 7u) / 8u, (height + 7u) / 8u, 1);
        vk_transition_image(cmd, res_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 23u);
    }

    if (run_full_wave4) {
        sampled_pass_mask |= (1u << 7);
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 14u);
        if (!use_nanite) {
            vk_transition_image(cmd, res_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        }

        // PASS 6.0 (Half-Res Hi-Z SSR) + PASS 6A & 6B (5-Mip Dual-Kawase Bloom)
        if (diag_mode <= 0.5f) {
            vk_transition_image(cmd, ssr_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ssr_trace_pso);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, post_cs_playout, 0, 1, &ssr_dset, 0, NULL);
            vkCmdDispatch(cmd, (hw + 7u) / 8u, (hh + 7u) / 8u, 1);
            vk_transition_image(cmd, ssr_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_down_pso);
            for (uint32_t m = 0; m < PORA_VK_BLOOM_MIPS; m++) {
                vk_transition_image(cmd, bloom_down_img[m].img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, post_cs_playout, 0, 1, &bloom_down_dset[m], 0, NULL);
                vkCmdDispatch(cmd, (bloom_down_img[m].w + 7u) / 8u, (bloom_down_img[m].h + 7u) / 8u, 1);
                vk_transition_image(cmd, bloom_down_img[m].img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            }
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_up_pso);
            for (int m = (int)PORA_VK_BLOOM_MIPS - 2; m >= 0; m--) {
                vk_transition_image(cmd, bloom_up_img[m].img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, post_cs_playout, 0, 1, &bloom_up_dset[m], 0, NULL);
                vkCmdDispatch(cmd, (bloom_up_img[m].w + 7u) / 8u, (bloom_up_img[m].h + 7u) / 8u, 1);
                VkPipelineStageFlags dst_s = (m == 0) ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                vk_transition_image(cmd, bloom_up_img[m].img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst_s);
            }
        }

        // PASS 6C: SSR Composite + Volumetric Arched God-Rays + Bloom + Troy Sobotka AgX + RCAS -> RGBA8
        vk_transition_image(cmd, final_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
        VkRenderingAttachmentInfo post_att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = final_img.view, .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        };
        VkRenderingInfo post_ri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = { {0, 0}, {width, height} },
            .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &post_att,
        };
        vkCmdBeginRendering(cmd, &post_ri);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, post_agx_pso);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, post_gfx_playout, 0, 1, &post_gfx_dset, 0, NULL);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 15u);
    }

    VkImage present_src = run_full_wave4 ? final_img.img : res_img.img;
    if (swapchain_img != VK_NULL_HANDLE) {
        vk_transition_image(cmd, present_src, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        vk_transition_image(cmd, swapchain_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkImageBlit blit = {
            .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .srcOffsets = { { 0, 0, 0 }, { (int32_t)width, (int32_t)height, 1 } },
            .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .dstOffsets = { { 0, 0, 0 }, { (int32_t)sw_w, (int32_t)sw_h, 1 } },
        };
        vkCmdBlitImage(cmd, present_src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, swapchain_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, (width == sw_w && height == sw_h) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
        vk_transition_image(cmd, swapchain_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_ACCESS_TRANSFER_WRITE_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    } else if (out_png_path != NULL) {
        vk_transition_image(cmd, present_src, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy copy = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageExtent = { width, height, 1 } };
        vkCmdCopyImageToBuffer(cmd, present_src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback_buf.buf, 1, &copy);
    }

    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) { rc = -29; goto cleanup; }

    uint64_t t_gpu0 = vk_now_us();
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = (wait_sem != VK_NULL_HANDLE) ? 1u : 0u,
        .pWaitSemaphores = (wait_sem != VK_NULL_HANDLE) ? &wait_sem : NULL,
        .pWaitDstStageMask = (wait_sem != VK_NULL_HANDLE) ? &wait_stage : NULL,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
        .signalSemaphoreCount = (sig_sem != VK_NULL_HANDLE) ? 1u : 0u,
        .pSignalSemaphores = (sig_sem != VK_NULL_HANDLE) ? &sig_sem : NULL,
    };
    if (vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) { rc = -30; goto cleanup; }
    if (vkQueueWaitIdle(queue) != VK_SUCCESS) { rc = -30; goto cleanup; }
    gpu_us = vk_now_us() - t_gpu0;

    if (qpool != VK_NULL_HANDLE && pd_props.limits.timestampPeriod > 0.0f && sampled_pass_mask != 0u) {
        double ns_per_tick = (double)pd_props.limits.timestampPeriod;
        for (int p = 0; p < 12; p++) {
            if ((sampled_pass_mask & (1u << p)) == 0u) continue;
            uint64_t pair[2] = {0, 0};
            if (vkGetQueryPoolResults(
                    dev, qpool, (uint32_t)(p * 2), 2u,
                    sizeof(pair), pair, sizeof(uint64_t),
                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                if (pair[1] > pair[0]) {
                    uint64_t us = (uint64_t)llround(((double)(pair[1] - pair[0]) * ns_per_tick) / 1000.0);
                    if (us == 0u) us = 1u;
                    pass_us[p] = (uint32_t)(us > UINT32_MAX ? UINT32_MAX : us);
                }
            }
        }
    }

    {
        void *mapped = NULL;
        if (use_nanite && nanite_counters_buf.mem) {
            if (vkMapMemory(dev, nanite_counters_buf.mem, 0, 160u * sizeof(uint32_t), 0, &mapped) == VK_SUCCESS && mapped) {
                const uint32_t *nc = (const uint32_t *)mapped;
                cl_drawn = nc[0];
                nanite_hw_clusters = nc[1];
                nanite_sw_clusters = nc[2];
                cl_culled = nc[3];
                nanite_tris_drawn = nc[4];
                pcg_instances_emitted = nc[PORA_VK_PCG_COUNTER_SLOT];
                vkUnmapMemory(dev, nanite_counters_buf.mem);
            }
        } else if (vkMapMemory(dev, counter_buf.mem, 0, 64u, 0, &mapped) == VK_SUCCESS && mapped) {
            cl_drawn = ((const uint32_t *)mapped)[0];
            cl_culled = ((const uint32_t *)mapped)[1];
            vkUnmapMemory(dev, counter_buf.mem);
        }
        if (out_png_path != NULL) {
            mapped = NULL;
            if (vkMapMemory(dev, readback_buf.mem, 0, readback_buf.size, 0, &mapped) != VK_SUCCESS || !mapped) {
                rc = -31; goto cleanup;
            }
            rc = pora_write_rgba_png((const uint8_t *)mapped, width, height, out_png_path);
            if (rc != 0) { pora_gpu_error_clear(); pora_gpu_error_set("cannot write image: %s", out_png_path); }
            vkUnmapMemory(dev, readback_buf.mem);
        } else {
            rc = 0;
        }
    }

cleanup:
    free(world_clusters_cpu);
    if (geom_built) pora_geom_free(&builtin_geom);
    if (dev != VK_NULL_HANDLE) {
        if (cpool) vkDestroyCommandPool(dev, cpool, NULL);
        if (linear_sampler) vkDestroySampler(dev, linear_sampler, NULL);
        for (uint32_t m = 0; m < PORA_VK_BLOOM_MIPS - 1u; m++) vk_destroy_image(dev, &bloom_up_img[m]);
        for (uint32_t m = 0; m < PORA_VK_BLOOM_MIPS; m++) vk_destroy_image(dev, &bloom_down_img[m]);
        vk_destroy_image(dev, &nanite_motion_img);
        vk_destroy_image(dev, &nanite_hdr_raw_img);
        vk_destroy_image(dev, &nanite_merged_depth_img);
        vk_destroy_image(dev, &nanite_merged_vis_img);
        vk_destroy_image(dev, &nanite_hw_depth_img);
        vk_destroy_image(dev, &nanite_hw_vis_img);
        vk_destroy_image(dev, &final_img);
        vk_destroy_image(dev, &ssr_img);
        vk_destroy_image(dev, &rt_shadow_refl_img);
        vk_destroy_image(dev, &gi_ao_merged_img);
        vk_destroy_image(dev, &gi_ao_raw_img);
        vk_destroy_image(dev, &svt_normal_img);
        vk_destroy_image(dev, &svt_ind_img);
        vk_destroy_image(dev, &svt_atlas_img);
        vk_destroy_buffer(dev, &svt_normal_stg);
        vk_destroy_buffer(dev, &svt_ind_stg);
        vk_destroy_buffer(dev, &svt_atlas_stg);
        vk_destroy_image(dev, &fallback_rt_img);
        vk_destroy_image(dev, &fallback_normal_img);
        vk_destroy_image(dev, &fallback_img);
        vk_destroy_image(dev, &vsm_img);
        vk_destroy_image(dev, &scene_depth_img);
        vk_destroy_image(dev, &depth_img);
        vk_destroy_image(dev, &res_img);
        vk_destroy_image(dev, &msaa_img);
        if (dpool) vkDestroyDescriptorPool(dev, dpool, NULL);
#if PORA_VK_HAS_RT_HEADERS
        if (rt_tlas != VK_NULL_HANDLE && rt->pfn_destroy_as) rt->pfn_destroy_as(dev, rt_tlas, NULL);
        vk_destroy_buffer(dev, &rt_tlas_scratch);
        vk_destroy_buffer(dev, &rt_tlas_buf);
        for (uint32_t m = 0; m < PORA_MAX_MESH_SLOTS; m++) {
            if (rt_blas[m] != VK_NULL_HANDLE && rt->pfn_destroy_as) rt->pfn_destroy_as(dev, rt_blas[m], NULL);
            vk_destroy_buffer(dev, &rt_blas_scratch[m]);
            vk_destroy_buffer(dev, &rt_blas_buf[m]);
        }
        vk_destroy_buffer(dev, &tlas_inst_desc_buf);
        vk_destroy_buffer(dev, &tlas_inst_map_buf);
        vk_destroy_buffer(dev, &rt_meshes_buf);
        vk_destroy_buffer(dev, &rt_inst_buf);
        if (rt_hw_pso) vkDestroyPipeline(dev, rt_hw_pso, NULL);
        if (rt_hw_playout) vkDestroyPipelineLayout(dev, rt_hw_playout, NULL);
        if (rt_hw_dsl) vkDestroyDescriptorSetLayout(dev, rt_hw_dsl, NULL);
#endif
        vk_destroy_buffer(dev, &nb_svt_weights_ubuf);
        vk_destroy_buffer(dev, &nb_svt_blocks_buf);
        vk_destroy_buffer(dev, &nanite_sw_id_buf);
        vk_destroy_buffer(dev, &nanite_sw_depth_buf);
        vk_destroy_buffer(dev, &nanite_counters_buf);
        vk_destroy_buffer(dev, &nanite_queues_buf);
        vk_destroy_buffer(dev, &nanite_vis_tasks_buf);
        vk_destroy_buffer(dev, &nanite_tris_buf);
        vk_destroy_buffer(dev, &nanite_clusters_buf);
        vk_destroy_buffer(dev, &nanite_meshes_buf);
        vk_destroy_buffer(dev, &nanite_prev_inst_buf);
        vk_destroy_buffer(dev, &nanite_inst_buf);
        vk_destroy_buffer(dev, &pcg_scatter_ubuf);
        vk_destroy_buffer(dev, &nanite_cull_pcg_ubuf);
        vk_destroy_buffer(dev, &nanite_cull_ubuf);
        vk_destroy_buffer(dev, &sdf_occluders_buf);
        vk_destroy_buffer(dev, &bone_palettes_buf);
        vk_destroy_buffer(dev, &skin_weights_buf);
        vk_destroy_buffer(dev, &particle_alive_buf);
        vk_destroy_buffer(dev, &emitter_buf);
        vk_destroy_buffer(dev, &particle_sim_ubuf);
        vk_destroy_buffer(dev, &particles_buf);
        vk_destroy_buffer(dev, &cloth_buf);
        vk_destroy_buffer(dev, &restir_buf);
        vk_destroy_buffer(dev, &restir_tmp_buf);
        vk_destroy_buffer(dev, &restir_prev_buf);
        vk_destroy_buffer(dev, &vsm_flags_buf);
        vk_destroy_buffer(dev, &counter_buf);
        vk_destroy_buffer(dev, &out_cmds_buf);
        vk_destroy_buffer(dev, &tile_depth_buf);
        vk_destroy_buffer(dev, &hiz_buf);
        vk_destroy_buffer(dev, &restir_b_ubuf);
        vk_destroy_buffer(dev, &restir_a_ubuf);
        vk_destroy_buffer(dev, &cull_ubuf);
        vk_destroy_buffer(dev, &cluster_buf);
        vk_destroy_buffer(dev, &indirect_buf);
        vk_destroy_buffer(dev, &readback_buf);
        vk_destroy_buffer(dev, &light_buf);
        vk_destroy_buffer(dev, &inst_buf);
        vk_destroy_buffer(dev, &ubuf);
        vk_destroy_buffer(dev, &ibuf);
        vk_destroy_buffer(dev, &vbuf);
        if (pcg_scatter_pso) vkDestroyPipeline(dev, pcg_scatter_pso, NULL);
        if (nanite_tsr_pso) vkDestroyPipeline(dev, nanite_tsr_pso, NULL);
        if (nanite_shade_pso) vkDestroyPipeline(dev, nanite_shade_pso, NULL);
        if (nanite_vis_merge_pso) vkDestroyPipeline(dev, nanite_vis_merge_pso, NULL);
        if (nanite_sw_vis_pso) vkDestroyPipeline(dev, nanite_sw_vis_pso, NULL);
        if (nanite_sw_depth_pso) vkDestroyPipeline(dev, nanite_sw_depth_pso, NULL);
        if (nanite_sw_clear_pso) vkDestroyPipeline(dev, nanite_sw_clear_pso, NULL);
        if (nanite_hw_vis_pso) vkDestroyPipeline(dev, nanite_hw_vis_pso, NULL);
        if (nanite_skin_pso) vkDestroyPipeline(dev, nanite_skin_pso, NULL);
        if (nanite_cull_pso) vkDestroyPipeline(dev, nanite_cull_pso, NULL);
        if (post_agx_pso) vkDestroyPipeline(dev, post_agx_pso, NULL);
        if (bloom_up_pso) vkDestroyPipeline(dev, bloom_up_pso, NULL);
        if (bloom_down_pso) vkDestroyPipeline(dev, bloom_down_pso, NULL);
        if (ssr_trace_pso) vkDestroyPipeline(dev, ssr_trace_pso, NULL);
        if (particle_hdr_pso) vkDestroyPipeline(dev, particle_hdr_pso, NULL);
        if (particle_sim_pso) vkDestroyPipeline(dev, particle_sim_pso, NULL);
        if (rt_sdf_pso) vkDestroyPipeline(dev, rt_sdf_pso, NULL);
        if (rc_merge_pso) vkDestroyPipeline(dev, rc_merge_pso, NULL);
        if (rc_gtao_pso) vkDestroyPipeline(dev, rc_gtao_pso, NULL);
        if (vsm_fb_pso) vkDestroyPipeline(dev, vsm_fb_pso, NULL);
        if (hiz_pso) vkDestroyPipeline(dev, hiz_pso, NULL);
        if (xpbd_cloth_pso) vkDestroyPipeline(dev, xpbd_cloth_pso, NULL);
        if (restir_pso) vkDestroyPipeline(dev, restir_pso, NULL);
        if (mega_cull_pso) vkDestroyPipeline(dev, mega_cull_pso, NULL);
        if (depth_prepass_pso) vkDestroyPipeline(dev, depth_prepass_pso, NULL);
        if (vsm_pso) vkDestroyPipeline(dev, vsm_pso, NULL);
        if (mesh_pso) vkDestroyPipeline(dev, mesh_pso, NULL);
        if (sky_pso) vkDestroyPipeline(dev, sky_pso, NULL);
        if (pcg_scatter_playout) vkDestroyPipelineLayout(dev, pcg_scatter_playout, NULL);
        if (nanite_tsr_playout) vkDestroyPipelineLayout(dev, nanite_tsr_playout, NULL);
        if (nanite_shade_playout) vkDestroyPipelineLayout(dev, nanite_shade_playout, NULL);
        if (nanite_merge_playout) vkDestroyPipelineLayout(dev, nanite_merge_playout, NULL);
        if (nanite_sw_playout) vkDestroyPipelineLayout(dev, nanite_sw_playout, NULL);
        if (nanite_hw_playout) vkDestroyPipelineLayout(dev, nanite_hw_playout, NULL);
        if (nanite_cull_playout) vkDestroyPipelineLayout(dev, nanite_cull_playout, NULL);
        if (part_gfx_playout) vkDestroyPipelineLayout(dev, part_gfx_playout, NULL);
        if (part_cs_playout) vkDestroyPipelineLayout(dev, part_cs_playout, NULL);
        if (post_gfx_playout) vkDestroyPipelineLayout(dev, post_gfx_playout, NULL);
        if (post_cs_playout) vkDestroyPipelineLayout(dev, post_cs_playout, NULL);
        if (rt_playout) vkDestroyPipelineLayout(dev, rt_playout, NULL);
        if (rc_playout) vkDestroyPipelineLayout(dev, rc_playout, NULL);
        if (hiz_playout) vkDestroyPipelineLayout(dev, hiz_playout, NULL);
        if (vsm_fb_playout) vkDestroyPipelineLayout(dev, vsm_fb_playout, NULL);
        if (vsm_playout) vkDestroyPipelineLayout(dev, vsm_playout, NULL);
        if (mega_playout) vkDestroyPipelineLayout(dev, mega_playout, NULL);
        if (playout) vkDestroyPipelineLayout(dev, playout, NULL);
        if (pcg_scatter_dsl) vkDestroyDescriptorSetLayout(dev, pcg_scatter_dsl, NULL);
        if (nanite_tsr_dsl) vkDestroyDescriptorSetLayout(dev, nanite_tsr_dsl, NULL);
        if (nanite_shade_dsl) vkDestroyDescriptorSetLayout(dev, nanite_shade_dsl, NULL);
        if (nanite_merge_dsl) vkDestroyDescriptorSetLayout(dev, nanite_merge_dsl, NULL);
        if (nanite_sw_dsl) vkDestroyDescriptorSetLayout(dev, nanite_sw_dsl, NULL);
        if (nanite_hw_dsl) vkDestroyDescriptorSetLayout(dev, nanite_hw_dsl, NULL);
        if (nanite_cull_dsl) vkDestroyDescriptorSetLayout(dev, nanite_cull_dsl, NULL);
        if (part_gfx_dsl) vkDestroyDescriptorSetLayout(dev, part_gfx_dsl, NULL);
        if (part_cs_dsl) vkDestroyDescriptorSetLayout(dev, part_cs_dsl, NULL);
        if (post_gfx_dsl) vkDestroyDescriptorSetLayout(dev, post_gfx_dsl, NULL);
        if (post_cs_dsl) vkDestroyDescriptorSetLayout(dev, post_cs_dsl, NULL);
        if (rt_dsl) vkDestroyDescriptorSetLayout(dev, rt_dsl, NULL);
        if (rc_dsl) vkDestroyDescriptorSetLayout(dev, rc_dsl, NULL);
        if (hiz_dsl) vkDestroyDescriptorSetLayout(dev, hiz_dsl, NULL);
        if (vsm_fb_dsl) vkDestroyDescriptorSetLayout(dev, vsm_fb_dsl, NULL);
        if (vsm_dsl) vkDestroyDescriptorSetLayout(dev, vsm_dsl, NULL);
        if (mega_dsl) vkDestroyDescriptorSetLayout(dev, mega_dsl, NULL);
        if (dsl) vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    }

    uint64_t cpu_us = vk_now_us() - t_cpu_start;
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
        out_stats->svt_resident_pages = g_vk_svt.resident_pages;
        out_stats->render_flags = render_flags;
        out_stats->pass_cull_us      = pass_us[0];
        out_stats->pass_vsm_us       = pass_us[1];
        out_stats->pass_hiz_us       = pass_us[2];
        out_stats->pass_restir_us    = pass_us[3];
        out_stats->pass_gi_ao_us     = pass_us[4];
        out_stats->pass_pbr_us       = pass_us[5];
        out_stats->pass_particles_us = pass_us[6];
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
        out_stats->nb_svt_vram_kb     = g_vk_nb_svt_vram_kb;
        out_stats->mt_worker_threads  = vk_detect_mt_workers();
        out_stats->pcg_instances_emitted = pcg_instances_emitted;
        out_stats->pcg_pad0              = 0u;
    }
    return rc;
}
#endif

int32_t pora_vulkan_render_png(
    const FrameUniforms *uniforms,
    const DrawInstance *instances,
    size_t instance_count,
    const PointLightGpu *lights,
    size_t light_count,
    uint32_t width,
    uint32_t height,
    const char *spv_path,
    const char *out_path,
    PoraVulkanRenderStats *out_stats
) {
    if (!uniforms || !spv_path || !out_path || width == 0 || height == 0 || width > 8192 || height > 8192) {
        if (out_stats) { memset(out_stats, 0, sizeof(*out_stats)); out_stats->status = -1; }
        return -1;
    }
#if !PORA_HAS_VULKAN_HEADERS
    (void)instances; (void)instance_count; (void)lights; (void)light_count;
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->width = width;
        out_stats->height = height;
        out_stats->status = -99;
    }
    return -99;
#else
    PoraVkRuntime rt;
    pora_gpu_error_clear();
    int init_rc = vk_runtime_init(&rt, spv_path, VK_NULL_HANDLE, VK_NULL_HANDLE, 0);
    if (init_rc != 0) {
        if (out_stats) {
            memset(out_stats, 0, sizeof(*out_stats));
            out_stats->width = width;
            out_stats->height = height;
            out_stats->status = init_rc;
        }
        return init_rc;
    }
    int32_t rc = vk_render_frame_core(
        &rt, uniforms, instances, instance_count, lights, light_count,
        width, height, out_path, VK_NULL_HANDLE, 0u, 0u, VK_NULL_HANDLE, VK_NULL_HANDLE, out_stats
    );
    vk_runtime_destroy(&rt);
    return rc;
#endif
}

uint64_t pora_vulkan_device_name(uint8_t *dst, size_t dst_len) {
    const char *msg = "Vulkan 1.4 shim (non-Linux host)";
    char dev_name[256];
    memset(dev_name, 0, sizeof(dev_name));
#if PORA_HAS_VULKAN_HEADERS
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "PoraEngine", .apiVersion = VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ci, NULL, &inst) == VK_SUCCESS) {
        uint32_t cnt = 1;
        VkPhysicalDevice pd = VK_NULL_HANDLE;
        if (vkEnumeratePhysicalDevices(inst, &cnt, &pd) == VK_SUCCESS && cnt > 0 && pd) {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(pd, &props);
            snprintf(dev_name, sizeof(dev_name), "%s (Vulkan %u.%u)", props.deviceName, VK_API_VERSION_MAJOR(props.apiVersion), VK_API_VERSION_MINOR(props.apiVersion));
            msg = dev_name;
        }
        vkDestroyInstance(inst, NULL);
    }
#endif
    size_t len = strlen(msg);
    if (len > dst_len) len = dst_len;
    if (dst && len > 0) memcpy(dst, msg, len);
    return (uint64_t)len;
}

// =================================================================================================
// Wave 7 Linux Native Interactive Windowing: zero-extra-link-dep `dlopen` Wayland / X11 + Vulkan
// `VK_KHR_surface` / `VK_KHR_swapchain` (`MAILBOX` / `IMMEDIATE` / `FIFO_RELAXED` VRR) + seamless
// Headless CI Fallback (`PORA_VK_WIN_BACKEND_HEADLESS = 4`).
// =================================================================================================
#if PORA_HAS_VULKAN_HEADERS

// Minimal ABI-compatible Vulkan WSI surface structs (no <X11/Xlib.h> or <wayland-client.h> needed!)
typedef struct {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    void *dpy;
    unsigned long window;
} PoraVkXlibSurfaceCreateInfoKHR;

typedef struct {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    void *display;
    void *surface;
} PoraVkWaylandSurfaceCreateInfoKHR;

typedef VkResult (*PoraPFN_vkCreateXlibSurfaceKHR)(
    VkInstance, const PoraVkXlibSurfaceCreateInfoKHR *, const VkAllocationCallbacks *, VkSurfaceKHR *
);
typedef VkResult (*PoraPFN_vkCreateWaylandSurfaceKHR)(
    VkInstance, const PoraVkWaylandSurfaceCreateInfoKHR *, const VkAllocationCallbacks *, VkSurfaceKHR *
);

// Minimal ABI-compatible X11 types & event union (LP64 Linux libX11.so.6)
typedef unsigned long PoraXID;
typedef unsigned long PoraAtom;
typedef unsigned long PoraKeySym;

typedef struct {
    int type;
    unsigned long serial;
    int send_event;
    void *display;
    PoraXID window;
    PoraXID root;
    PoraXID subwindow;
    unsigned long time;
    int x, y;
    int x_root, y_root;
    unsigned int state;
    unsigned int keycode;
    int same_screen;
} PoraXKeyEvent;

typedef struct {
    int type;
    unsigned long serial;
    int send_event;
    void *display;
    PoraXID event;
    PoraXID window;
    int x, y;
    int width, height;
    int border_width;
    PoraXID above;
    int override_redirect;
} PoraXConfigureEvent;

typedef struct {
    int type;
    unsigned long serial;
    int send_event;
    void *display;
    PoraXID window;
    PoraAtom message_type;
    int format;
    union {
        char b[20];
        short s[10];
        long l[5];
    } data;
} PoraXClientMessageEvent;

typedef union {
    int type;
    PoraXKeyEvent xkey;
    PoraXConfigureEvent xconfigure;
    PoraXClientMessageEvent xclient;
    long pad[24];
} PoraXEvent;

// Minimal ABI-compatible Wayland client structs (libwayland-client.so.0 + xdg-shell v1 wire spec)
typedef struct PoraWlInterface PoraWlInterface;
typedef struct {
    const char *name;
    const char *signature;
    const PoraWlInterface **types;
} PoraWlMessage;

struct PoraWlInterface {
    const char *name;
    int version;
    int method_count;
    const PoraWlMessage *methods;
    int event_count;
    const PoraWlMessage *events;
};

typedef void *(*PoraPFN_wl_display_connect)(const char *);
typedef void  (*PoraPFN_wl_display_disconnect)(void *);
typedef int   (*PoraPFN_wl_display_get_fd)(void *);
typedef int   (*PoraPFN_wl_display_roundtrip)(void *);
typedef int   (*PoraPFN_wl_display_dispatch_pending)(void *);
typedef int   (*PoraPFN_wl_display_flush)(void *);
typedef int   (*PoraPFN_wl_display_prepare_read)(void *);
typedef int   (*PoraPFN_wl_display_read_events)(void *);
typedef void  (*PoraPFN_wl_display_cancel_read)(void *);
typedef void *(*PoraPFN_wl_proxy_marshal_constructor)(void *, uint32_t, const PoraWlInterface *, ...);
typedef void *(*PoraPFN_wl_proxy_marshal_constructor_versioned)(void *, uint32_t, const PoraWlInterface *, uint32_t, ...);
typedef void  (*PoraPFN_wl_proxy_marshal)(void *, uint32_t, ...);
typedef int   (*PoraPFN_wl_proxy_add_listener)(void *, void (**)(void), void *);
typedef void  (*PoraPFN_wl_proxy_destroy)(void *);

typedef void *(*PoraPFN_XOpenDisplay)(const char *);
typedef int   (*PoraPFN_XCloseDisplay)(void *);
typedef int   (*PoraPFN_XDefaultScreen)(void *);
typedef PoraXID (*PoraPFN_XRootWindow)(void *, int);
typedef PoraXID (*PoraPFN_XCreateSimpleWindow)(void *, PoraXID, int, int, unsigned int, unsigned int, unsigned int, unsigned long, unsigned long);
typedef int   (*PoraPFN_XDestroyWindow)(void *, PoraXID);
typedef int   (*PoraPFN_XStoreName)(void *, PoraXID, const char *);
typedef int   (*PoraPFN_XSelectInput)(void *, PoraXID, long);
typedef PoraAtom (*PoraPFN_XInternAtom)(void *, const char *, int);
typedef int   (*PoraPFN_XSetWMProtocols)(void *, PoraXID, PoraAtom *, int);
typedef int   (*PoraPFN_XMapWindow)(void *, PoraXID);
typedef int   (*PoraPFN_XMapRaised)(void *, PoraXID);
typedef int   (*PoraPFN_XFlush)(void *);
typedef int   (*PoraPFN_XPending)(void *);
typedef int   (*PoraPFN_XNextEvent)(void *, PoraXEvent *);
typedef PoraKeySym (*PoraPFN_XLookupKeysym)(PoraXKeyEvent *, int);

static const PoraWlInterface *g_wl_null_types[4] = { NULL, NULL, NULL, NULL };
static const PoraWlInterface *g_xdg_get_surface_types[2] = { NULL, NULL };
static const PoraWlInterface *g_xdg_get_toplevel_types[1] = { NULL };

static const PoraWlMessage g_xdg_wm_base_reqs[4] = {
    { "destroy", "", g_wl_null_types },
    { "create_positioner", "n", g_wl_null_types },
    { "get_xdg_surface", "no", g_xdg_get_surface_types },
    { "pong", "u", g_wl_null_types },
};
static const PoraWlMessage g_xdg_wm_base_evts[1] = {
    { "ping", "u", g_wl_null_types },
};
static const PoraWlInterface g_xdg_wm_base_iface = {
    "xdg_wm_base", 1, 4, g_xdg_wm_base_reqs, 1, g_xdg_wm_base_evts,
};

static const PoraWlMessage g_xdg_surface_reqs[5] = {
    { "destroy", "", g_wl_null_types },
    { "get_toplevel", "n", g_xdg_get_toplevel_types },
    { "get_popup", "n?oo", g_wl_null_types },
    { "set_window_geometry", "iiii", g_wl_null_types },
    { "ack_configure", "u", g_wl_null_types },
};
static const PoraWlMessage g_xdg_surface_evts[1] = {
    { "configure", "u", g_wl_null_types },
};
static const PoraWlInterface g_xdg_surface_iface = {
    "xdg_surface", 1, 5, g_xdg_surface_reqs, 1, g_xdg_surface_evts,
};

static const PoraWlMessage g_xdg_toplevel_reqs[4] = {
    { "destroy", "", g_wl_null_types },
    { "set_parent", "?o", g_wl_null_types },
    { "set_title", "s", g_wl_null_types },
    { "set_app_id", "s", g_wl_null_types },
};
static const PoraWlMessage g_xdg_toplevel_evts[2] = {
    { "configure", "iia", g_wl_null_types },
    { "close", "", g_wl_null_types },
};
static const PoraWlInterface g_xdg_toplevel_iface = {
    "xdg_toplevel", 1, 4, g_xdg_toplevel_reqs, 2, g_xdg_toplevel_evts,
};

typedef struct {
    uint32_t backend_kind;
    uint32_t width;
    uint32_t height;
    uint32_t flags;
    int swapchain_dirty;

    // Vulkan runtime + WSI swapchain
    PoraVkRuntime rt;
    VkInstance wsi_inst;
    VkSurfaceKHR surface;
    VkSwapchainKHR swapchain;
    VkImage sw_images[8];
    uint32_t sw_image_count;
    VkFormat sw_format;
    uint32_t sw_w;
    uint32_t sw_h;
    VkSemaphore img_avail_sem;
    VkSemaphore render_done_sem[8];

    PFN_vkDestroySurfaceKHR pfn_destroy_surface;
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR pfn_get_surf_caps;
    PFN_vkGetPhysicalDeviceSurfaceFormatsKHR pfn_get_surf_fmts;
    PFN_vkGetPhysicalDeviceSurfacePresentModesKHR pfn_get_surf_modes;
    PFN_vkCreateSwapchainKHR pfn_create_swapchain;
    PFN_vkDestroySwapchainKHR pfn_destroy_swapchain;
    PFN_vkGetSwapchainImagesKHR pfn_get_sw_images;
    PFN_vkAcquireNextImageKHR pfn_acquire_next;
    PFN_vkQueuePresentKHR pfn_queue_present;

    // Wayland dynamic state
    void *wl_lib;
    void *wl_display;
    void *wl_registry;
    void *wl_compositor;
    void *wl_surface;
    void *wl_seat;
    void *wl_keyboard;
    void *xdg_wm_base;
    void *xdg_surface;
    void *xdg_toplevel;
    int wl_configured;
    const PoraWlInterface *wl_registry_iface;
    const PoraWlInterface *wl_compositor_iface;
    const PoraWlInterface *wl_surface_iface;
    const PoraWlInterface *wl_seat_iface;
    const PoraWlInterface *wl_keyboard_iface;
    PoraPFN_wl_display_connect wl_display_connect;
    PoraPFN_wl_display_disconnect wl_display_disconnect;
    PoraPFN_wl_display_get_fd wl_display_get_fd;
    PoraPFN_wl_display_roundtrip wl_display_roundtrip;
    PoraPFN_wl_display_dispatch_pending wl_display_dispatch_pending;
    PoraPFN_wl_display_flush wl_display_flush;
    PoraPFN_wl_display_prepare_read wl_display_prepare_read;
    PoraPFN_wl_display_read_events wl_display_read_events;
    PoraPFN_wl_display_cancel_read wl_display_cancel_read;
    PoraPFN_wl_proxy_marshal_constructor wl_proxy_marshal_constructor;
    PoraPFN_wl_proxy_marshal_constructor_versioned wl_proxy_marshal_constructor_versioned;
    PoraPFN_wl_proxy_marshal wl_proxy_marshal;
    PoraPFN_wl_proxy_add_listener wl_proxy_add_listener;
    PoraPFN_wl_proxy_destroy wl_proxy_destroy;

    // X11 dynamic state
    void *x11_lib;
    void *x11_dpy;
    PoraXID x11_win;
    PoraAtom x11_wm_delete;
    PoraPFN_XOpenDisplay x_open_display;
    PoraPFN_XCloseDisplay x_close_display;
    PoraPFN_XDefaultScreen x_default_screen;
    PoraPFN_XRootWindow x_root_window;
    PoraPFN_XCreateSimpleWindow x_create_simple_window;
    PoraPFN_XDestroyWindow x_destroy_window;
    PoraPFN_XStoreName x_store_name;
    PoraPFN_XSelectInput x_select_input;
    PoraPFN_XInternAtom x_intern_atom;
    PoraPFN_XSetWMProtocols x_set_wm_protocols;
    PoraPFN_XMapWindow x_map_window;
    PoraPFN_XMapRaised x_map_raised;
    PoraPFN_XFlush x_flush;
    PoraPFN_XPending x_pending;
    PoraPFN_XNextEvent x_next_event;
    PoraPFN_XLookupKeysym x_lookup_keysym;

    // Live keyboard / window input state
    uint8_t key_w, key_s, key_a, key_d, key_dash;
    uint32_t diag_mode;
    uint32_t reload_pending;
    uint32_t quit_requested;
} PoraVkWindow;

// Wayland protocol listener callbacks
static void wl_kb_keymap_cb(void *data, void *kb, uint32_t fmt, int32_t fd, uint32_t size) {
    (void)data; (void)kb; (void)fmt; (void)size;
    if (fd >= 0) close(fd);
}
static void wl_kb_enter_cb(void *data, void *kb, uint32_t serial, void *surf, void *keys) {
    (void)data; (void)kb; (void)serial; (void)surf; (void)keys;
}
static void wl_kb_leave_cb(void *data, void *kb, uint32_t serial, void *surf) {
    (void)kb; (void)serial; (void)surf;
    PoraVkWindow *w = (PoraVkWindow *)data;
    w->key_w = w->key_s = w->key_a = w->key_d = w->key_dash = 0u;
}
static void wl_kb_key_cb(void *data, void *kb, uint32_t serial, uint32_t time_ms, uint32_t key, uint32_t state) {
    (void)kb; (void)serial; (void)time_ms;
    PoraVkWindow *w = (PoraVkWindow *)data;
    uint8_t down = (state != 0u) ? 1u : 0u;
    switch (key) {
        case 17u: case 103u: w->key_w = down; break;
        case 31u: case 108u: w->key_s = down; break;
        case 30u: case 105u: w->key_a = down; break;
        case 32u: case 106u: w->key_d = down; break;
        case 57u: w->key_dash = down; break;
        case 19u: if (down) w->reload_pending = 1u; break;
        case 1u:  if (down) w->quit_requested = 1u; break;
        default:
            if (down) {
                if (key >= 2u && key <= 10u) w->diag_mode = key - 1u;
                else if (key == 11u) w->diag_mode = 0u;
                else if (key == 12u) w->diag_mode = 10u;
                else if (key == 13u) w->diag_mode = 11u;
                else if (key == 26u) w->diag_mode = 12u;
                else if (key == 27u) w->diag_mode = 13u;
            }
            break;
    }
}
static void wl_kb_mods_cb(void *data, void *kb, uint32_t serial, uint32_t dep, uint32_t lat, uint32_t loc, uint32_t grp) {
    (void)data; (void)kb; (void)serial; (void)dep; (void)lat; (void)loc; (void)grp;
}
static void wl_kb_repeat_cb(void *data, void *kb, int32_t rate, int32_t delay) {
    (void)data; (void)kb; (void)rate; (void)delay;
}
static struct {
    void (*keymap)(void *, void *, uint32_t, int32_t, uint32_t);
    void (*enter)(void *, void *, uint32_t, void *, void *);
    void (*leave)(void *, void *, uint32_t, void *);
    void (*key)(void *, void *, uint32_t, uint32_t, uint32_t, uint32_t);
    void (*modifiers)(void *, void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
    void (*repeat_info)(void *, void *, int32_t, int32_t);
} g_wl_kb_listener = {
    wl_kb_keymap_cb, wl_kb_enter_cb, wl_kb_leave_cb, wl_kb_key_cb, wl_kb_mods_cb, wl_kb_repeat_cb
};

static void wl_seat_caps_cb(void *data, void *seat, uint32_t caps) {
    PoraVkWindow *w = (PoraVkWindow *)data;
    if ((caps & 2u) && !w->wl_keyboard && w->wl_keyboard_iface) {
        w->wl_keyboard = w->wl_proxy_marshal_constructor(seat, 1u, w->wl_keyboard_iface, NULL);
        if (w->wl_keyboard) {
            w->wl_proxy_add_listener(w->wl_keyboard, (void (**)(void))(void *)&g_wl_kb_listener, w);
        }
    }
}
static void wl_seat_name_cb(void *data, void *seat, const char *name) {
    (void)data; (void)seat; (void)name;
}
static struct {
    void (*capabilities)(void *, void *, uint32_t);
    void (*name)(void *, void *, const char *);
} g_wl_seat_listener = { wl_seat_caps_cb, wl_seat_name_cb };

static void xdg_wm_base_ping_cb(void *data, void *wm_base, uint32_t serial) {
    PoraVkWindow *w = (PoraVkWindow *)data;
    w->wl_proxy_marshal(wm_base, 3u, serial);
}
static struct {
    void (*ping)(void *, void *, uint32_t);
} g_xdg_wm_base_listener = { xdg_wm_base_ping_cb };

static void xdg_surface_configure_cb(void *data, void *xdg_surf, uint32_t serial) {
    PoraVkWindow *w = (PoraVkWindow *)data;
    w->wl_proxy_marshal(xdg_surf, 4u, serial);
    w->wl_configured = 1;
}
static struct {
    void (*configure)(void *, void *, uint32_t);
} g_xdg_surface_listener = { xdg_surface_configure_cb };

static void xdg_toplevel_configure_cb(void *data, void *tl, int32_t width, int32_t height, void *states) {
    (void)tl; (void)states;
    PoraVkWindow *w = (PoraVkWindow *)data;
    if (width > 0 && height > 0) {
        uint32_t nw = (uint32_t)width, nh = (uint32_t)height;
        if (nw != w->width || nh != w->height) {
            w->width = nw;
            w->height = nh;
            w->swapchain_dirty = 1;
        }
    }
}
static void xdg_toplevel_close_cb(void *data, void *tl) {
    (void)tl;
    PoraVkWindow *w = (PoraVkWindow *)data;
    w->quit_requested = 1u;
}
static struct {
    void (*configure)(void *, void *, int32_t, int32_t, void *);
    void (*close)(void *, void *);
} g_xdg_toplevel_listener = { xdg_toplevel_configure_cb, xdg_toplevel_close_cb };

static void wl_reg_global_cb(void *data, void *reg, uint32_t name, const char *iface, uint32_t ver) {
    PoraVkWindow *w = (PoraVkWindow *)data;
    if (strcmp(iface, "wl_compositor") == 0 && w->wl_compositor_iface && !w->wl_compositor) {
        uint32_t v = ver < 4u ? ver : 4u;
        w->wl_compositor = w->wl_proxy_marshal_constructor_versioned(reg, 0u, w->wl_compositor_iface, v, name, iface, v, NULL);
    } else if (strcmp(iface, "xdg_wm_base") == 0 && !w->xdg_wm_base) {
        w->xdg_wm_base = w->wl_proxy_marshal_constructor_versioned(reg, 0u, &g_xdg_wm_base_iface, 1u, name, iface, 1u, NULL);
        if (w->xdg_wm_base) {
            w->wl_proxy_add_listener(w->xdg_wm_base, (void (**)(void))(void *)&g_xdg_wm_base_listener, w);
        }
    } else if (strcmp(iface, "wl_seat") == 0 && w->wl_seat_iface && !w->wl_seat) {
        w->wl_seat = w->wl_proxy_marshal_constructor_versioned(reg, 0u, w->wl_seat_iface, 1u, name, iface, 1u, NULL);
        if (w->wl_seat) {
            w->wl_proxy_add_listener(w->wl_seat, (void (**)(void))(void *)&g_wl_seat_listener, w);
        }
    }
}
static void wl_reg_remove_cb(void *data, void *reg, uint32_t name) {
    (void)data; (void)reg; (void)name;
}
static struct {
    void (*global)(void *, void *, uint32_t, const char *, uint32_t);
    void (*global_remove)(void *, void *, uint32_t);
} g_wl_reg_listener = { wl_reg_global_cb, wl_reg_remove_cb };

static int vk_win_recreate_swapchain(PoraVkWindow *w) {
    if (!w || w->rt.dev == VK_NULL_HANDLE || w->surface == VK_NULL_HANDLE) return -1;
    vkDeviceWaitIdle(w->rt.dev);

    VkSurfaceCapabilitiesKHR caps;
    if (w->pfn_get_surf_caps(w->rt.pd, w->surface, &caps) != VK_SUCCESS) return -2;
    if ((caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT) == 0u) return -3;

    uint32_t fmt_cnt = 0;
    if (w->pfn_get_surf_fmts(w->rt.pd, w->surface, &fmt_cnt, NULL) != VK_SUCCESS || fmt_cnt == 0u) return -4;
    VkSurfaceFormatKHR fmts[32];
    uint32_t fcap = fmt_cnt > 32u ? 32u : fmt_cnt;
    w->pfn_get_surf_fmts(w->rt.pd, w->surface, &fcap, fmts);
    VkSurfaceFormatKHR chosen_fmt = fmts[0];
    for (uint32_t i = 0; i < fcap; i++) {
        if ((fmts[i].format == VK_FORMAT_B8G8R8A8_UNORM || fmts[i].format == VK_FORMAT_R8G8B8A8_UNORM)
         && fmts[i].colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosen_fmt = fmts[i];
            break;
        }
    }

    uint32_t pm_cnt = 0;
    VkPresentModeKHR pms[16];
    VkPresentModeKHR chosen_pm = VK_PRESENT_MODE_FIFO_KHR;
    if (w->pfn_get_surf_modes(w->rt.pd, w->surface, &pm_cnt, NULL) == VK_SUCCESS && pm_cnt > 0u) {
        uint32_t pcap = pm_cnt > 16u ? 16u : pm_cnt;
        w->pfn_get_surf_modes(w->rt.pd, w->surface, &pcap, pms);
        int has_mailbox = 0, has_immed = 0, has_relaxed = 0;
        for (uint32_t i = 0; i < pcap; i++) {
            if (pms[i] == VK_PRESENT_MODE_MAILBOX_KHR) has_mailbox = 1;
            if (pms[i] == VK_PRESENT_MODE_IMMEDIATE_KHR) has_immed = 1;
            if (pms[i] == VK_PRESENT_MODE_FIFO_RELAXED_KHR) has_relaxed = 1;
        }
        if (has_mailbox) chosen_pm = VK_PRESENT_MODE_MAILBOX_KHR;
        else if ((w->flags & PORA_VK_WIN_FLAG_VRR_TEARING) && has_immed) chosen_pm = VK_PRESENT_MODE_IMMEDIATE_KHR;
        else if ((w->flags & PORA_VK_WIN_FLAG_VRR_TEARING) && has_relaxed) chosen_pm = VK_PRESENT_MODE_FIFO_RELAXED_KHR;
    }

    uint32_t ew = (caps.currentExtent.width != UINT32_MAX) ? caps.currentExtent.width : w->width;
    uint32_t eh = (caps.currentExtent.height != UINT32_MAX) ? caps.currentExtent.height : w->height;
    if (ew < caps.minImageExtent.width) ew = caps.minImageExtent.width;
    if (ew > caps.maxImageExtent.width) ew = caps.maxImageExtent.width;
    if (eh < caps.minImageExtent.height) eh = caps.minImageExtent.height;
    if (eh > caps.maxImageExtent.height) eh = caps.maxImageExtent.height;
    if (ew == 0u) ew = 1u;
    if (eh == 0u) eh = 1u;

    uint32_t img_cnt = caps.minImageCount + 1u;
    if (img_cnt < 3u) img_cnt = 3u;
    if (caps.maxImageCount > 0u && img_cnt > caps.maxImageCount) img_cnt = caps.maxImageCount;
    if (img_cnt > 8u) img_cnt = 8u;

    VkImageUsageFlags sw_usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if ((caps.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0u) {
        sw_usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    }

    VkCompositeAlphaFlagBitsKHR comp_alpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    if ((caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) != 0u) {
        comp_alpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    } else if ((caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR) != 0u) {
        comp_alpha = VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR;
    } else if ((caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR) != 0u) {
        comp_alpha = VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR;
    } else if ((caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR) != 0u) {
        comp_alpha = VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    } else {
        return -5;
    }

    VkSwapchainKHR old_sw = w->swapchain;
    VkSwapchainCreateInfoKHR sci = {
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface = w->surface,
        .minImageCount = img_cnt,
        .imageFormat = chosen_fmt.format,
        .imageColorSpace = chosen_fmt.colorSpace,
        .imageExtent = { ew, eh },
        .imageArrayLayers = 1u,
        .imageUsage = sw_usage,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .preTransform = caps.currentTransform,
        .compositeAlpha = comp_alpha,
        .presentMode = chosen_pm,
        .clipped = VK_TRUE,
        .oldSwapchain = old_sw,
    };
    VkSwapchainKHR new_sw = VK_NULL_HANDLE;
    if (w->pfn_create_swapchain(w->rt.dev, &sci, NULL, &new_sw) != VK_SUCCESS || new_sw == VK_NULL_HANDLE) {
        return -5;
    }
    if (old_sw != VK_NULL_HANDLE) {
        w->pfn_destroy_swapchain(w->rt.dev, old_sw, NULL);
    }
    w->swapchain = new_sw;
    w->sw_format = chosen_fmt.format;
    w->sw_w = ew;
    w->sw_h = eh;
    uint32_t actual = 0u;
    if (w->pfn_get_sw_images(w->rt.dev, w->swapchain, &actual, NULL) != VK_SUCCESS || actual == 0u) {
        return -6;
    }
    uint32_t got = actual > 8u ? 8u : actual;
    VkResult gr = w->pfn_get_sw_images(w->rt.dev, w->swapchain, &got, w->sw_images);
    if ((gr != VK_SUCCESS && gr != VK_INCOMPLETE) || got == 0u) {
        return -6;
    }
    w->sw_image_count = got;
    w->swapchain_dirty = 0;
    return 0;
}

static void vk_win_cleanup_wsi_and_os(PoraVkWindow *w) {
    if (!w) return;
    if (w->rt.dev != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(w->rt.dev);
        if (w->img_avail_sem) vkDestroySemaphore(w->rt.dev, w->img_avail_sem, NULL);
        for (uint32_t i = 0; i < 8u; i++) {
            if (w->render_done_sem[i]) vkDestroySemaphore(w->rt.dev, w->render_done_sem[i], NULL);
        }
        if (w->swapchain && w->pfn_destroy_swapchain) w->pfn_destroy_swapchain(w->rt.dev, w->swapchain, NULL);
    }
    vk_runtime_destroy(&w->rt);
    if (w->surface && w->wsi_inst && w->pfn_destroy_surface) {
        w->pfn_destroy_surface(w->wsi_inst, w->surface, NULL);
    }
    if (w->wsi_inst) {
        vkDestroyInstance(w->wsi_inst, NULL);
    }
    if (w->wl_lib) {
        if (w->wl_keyboard && w->wl_proxy_destroy) w->wl_proxy_destroy(w->wl_keyboard);
        if (w->xdg_toplevel && w->wl_proxy_destroy) w->wl_proxy_destroy(w->xdg_toplevel);
        if (w->xdg_surface && w->wl_proxy_destroy) w->wl_proxy_destroy(w->xdg_surface);
        if (w->wl_surface && w->wl_proxy_destroy) w->wl_proxy_destroy(w->wl_surface);
        if (w->xdg_wm_base && w->wl_proxy_destroy) w->wl_proxy_destroy(w->xdg_wm_base);
        if (w->wl_seat && w->wl_proxy_destroy) w->wl_proxy_destroy(w->wl_seat);
        if (w->wl_compositor && w->wl_proxy_destroy) w->wl_proxy_destroy(w->wl_compositor);
        if (w->wl_registry && w->wl_proxy_destroy) w->wl_proxy_destroy(w->wl_registry);
        if (w->wl_display && w->wl_display_disconnect) w->wl_display_disconnect(w->wl_display);
        dlclose(w->wl_lib);
    }
    if (w->x11_lib) {
        if (w->x11_dpy) {
            if (w->x11_win && w->x_destroy_window) w->x_destroy_window(w->x11_dpy, w->x11_win);
            if (w->x_close_display) w->x_close_display(w->x11_dpy);
        }
        dlclose(w->x11_lib);
    }
    memset(w, 0, sizeof(*w));
}

static int vk_win_init_wsi_common(PoraVkWindow *w, const char *spv_path) {
    if (vk_runtime_init(&w->rt, spv_path, w->wsi_inst, w->surface, 1) != 0) return -1;
    w->pfn_get_surf_caps = (PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR)vkGetInstanceProcAddr(w->wsi_inst, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
    w->pfn_get_surf_fmts = (PFN_vkGetPhysicalDeviceSurfaceFormatsKHR)vkGetInstanceProcAddr(w->wsi_inst, "vkGetPhysicalDeviceSurfaceFormatsKHR");
    w->pfn_get_surf_modes = (PFN_vkGetPhysicalDeviceSurfacePresentModesKHR)vkGetInstanceProcAddr(w->wsi_inst, "vkGetPhysicalDeviceSurfacePresentModesKHR");
    w->pfn_create_swapchain = (PFN_vkCreateSwapchainKHR)vkGetDeviceProcAddr(w->rt.dev, "vkCreateSwapchainKHR");
    w->pfn_destroy_swapchain = (PFN_vkDestroySwapchainKHR)vkGetDeviceProcAddr(w->rt.dev, "vkDestroySwapchainKHR");
    w->pfn_get_sw_images = (PFN_vkGetSwapchainImagesKHR)vkGetDeviceProcAddr(w->rt.dev, "vkGetSwapchainImagesKHR");
    w->pfn_acquire_next = (PFN_vkAcquireNextImageKHR)vkGetDeviceProcAddr(w->rt.dev, "vkAcquireNextImageKHR");
    w->pfn_queue_present = (PFN_vkQueuePresentKHR)vkGetDeviceProcAddr(w->rt.dev, "vkQueuePresentKHR");
    if (!w->pfn_get_surf_caps || !w->pfn_get_surf_fmts || !w->pfn_get_surf_modes
     || !w->pfn_create_swapchain || !w->pfn_destroy_swapchain || !w->pfn_get_sw_images
     || !w->pfn_acquire_next || !w->pfn_queue_present) {
        return -2;
    }
    VkSemaphoreCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    if (vkCreateSemaphore(w->rt.dev, &smci, NULL, &w->img_avail_sem) != VK_SUCCESS) return -3;
    for (uint32_t i = 0; i < 8u; i++) {
        if (vkCreateSemaphore(w->rt.dev, &smci, NULL, &w->render_done_sem[i]) != VK_SUCCESS) return -3;
    }
    if (vk_win_recreate_swapchain(w) != 0) return -4;
    return 0;
}

static int vk_win_try_wayland(PoraVkWindow *w, uint32_t width, uint32_t height, const char *title, const char *spv_path) {
    w->wl_lib = dlopen("libwayland-client.so.0", RTLD_LAZY);
    if (!w->wl_lib) return -1;
    vk_dlsym_assign(w->wl_lib, "wl_display_connect", &w->wl_display_connect);
    vk_dlsym_assign(w->wl_lib, "wl_display_disconnect", &w->wl_display_disconnect);
    vk_dlsym_assign(w->wl_lib, "wl_display_get_fd", &w->wl_display_get_fd);
    vk_dlsym_assign(w->wl_lib, "wl_display_roundtrip", &w->wl_display_roundtrip);
    vk_dlsym_assign(w->wl_lib, "wl_display_dispatch_pending", &w->wl_display_dispatch_pending);
    vk_dlsym_assign(w->wl_lib, "wl_display_flush", &w->wl_display_flush);
    vk_dlsym_assign(w->wl_lib, "wl_display_prepare_read", &w->wl_display_prepare_read);
    vk_dlsym_assign(w->wl_lib, "wl_display_read_events", &w->wl_display_read_events);
    vk_dlsym_assign(w->wl_lib, "wl_display_cancel_read", &w->wl_display_cancel_read);
    vk_dlsym_assign(w->wl_lib, "wl_proxy_marshal_constructor", &w->wl_proxy_marshal_constructor);
    vk_dlsym_assign(w->wl_lib, "wl_proxy_marshal_constructor_versioned", &w->wl_proxy_marshal_constructor_versioned);
    vk_dlsym_assign(w->wl_lib, "wl_proxy_marshal", &w->wl_proxy_marshal);
    vk_dlsym_assign(w->wl_lib, "wl_proxy_add_listener", &w->wl_proxy_add_listener);
    vk_dlsym_assign(w->wl_lib, "wl_proxy_destroy", &w->wl_proxy_destroy);
    w->wl_registry_iface = (const PoraWlInterface *)dlsym(w->wl_lib, "wl_registry_interface");
    w->wl_compositor_iface = (const PoraWlInterface *)dlsym(w->wl_lib, "wl_compositor_interface");
    w->wl_surface_iface = (const PoraWlInterface *)dlsym(w->wl_lib, "wl_surface_interface");
    w->wl_seat_iface = (const PoraWlInterface *)dlsym(w->wl_lib, "wl_seat_interface");
    w->wl_keyboard_iface = (const PoraWlInterface *)dlsym(w->wl_lib, "wl_keyboard_interface");
    if (!w->wl_display_connect || !w->wl_display_disconnect || !w->wl_display_roundtrip
     || !w->wl_display_dispatch_pending || !w->wl_display_flush || !w->wl_proxy_marshal_constructor
     || !w->wl_proxy_marshal_constructor_versioned || !w->wl_proxy_marshal || !w->wl_proxy_add_listener
     || !w->wl_proxy_destroy || !w->wl_registry_iface || !w->wl_compositor_iface || !w->wl_surface_iface) {
        return -2;
    }
    g_xdg_get_surface_types[0] = &g_xdg_surface_iface;
    g_xdg_get_surface_types[1] = w->wl_surface_iface;
    g_xdg_get_toplevel_types[0] = &g_xdg_toplevel_iface;

    w->wl_display = w->wl_display_connect(NULL);
    if (!w->wl_display) return -3;
    w->wl_registry = w->wl_proxy_marshal_constructor(w->wl_display, 1u, w->wl_registry_iface, NULL);
    if (!w->wl_registry) return -4;
    w->wl_proxy_add_listener(w->wl_registry, (void (**)(void))(void *)&g_wl_reg_listener, w);
    w->wl_display_roundtrip(w->wl_display);
    w->wl_display_roundtrip(w->wl_display);
    if (!w->wl_compositor || !w->xdg_wm_base) return -5;

    w->wl_surface = w->wl_proxy_marshal_constructor(w->wl_compositor, 0u, w->wl_surface_iface, NULL);
    if (!w->wl_surface) return -6;
    w->xdg_surface = w->wl_proxy_marshal_constructor(w->xdg_wm_base, 2u, &g_xdg_surface_iface, NULL, w->wl_surface);
    if (!w->xdg_surface) return -7;
    w->wl_proxy_add_listener(w->xdg_surface, (void (**)(void))(void *)&g_xdg_surface_listener, w);
    w->xdg_toplevel = w->wl_proxy_marshal_constructor(w->xdg_surface, 1u, &g_xdg_toplevel_iface, NULL);
    if (!w->xdg_toplevel) return -8;
    w->wl_proxy_add_listener(w->xdg_toplevel, (void (**)(void))(void *)&g_xdg_toplevel_listener, w);
    w->wl_proxy_marshal(w->xdg_toplevel, 2u, title ? title : "Pora Engine");
    w->wl_proxy_marshal(w->xdg_toplevel, 3u, "dev.pora.engine");
    w->wl_proxy_marshal(w->wl_surface, 6u);
    w->wl_display_roundtrip(w->wl_display);

    const char *inst_exts[2] = { "VK_KHR_surface", "VK_KHR_wayland_surface" };
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "PoraEngine",
        .applicationVersion = VK_MAKE_VERSION(0, 7, 0),
        .pEngineName = "PoraEngine",
        .engineVersion = VK_MAKE_VERSION(0, 7, 0),
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
        .enabledExtensionCount = 2u,
        .ppEnabledExtensionNames = inst_exts,
    };
    if (vkCreateInstance(&ici, NULL, &w->wsi_inst) != VK_SUCCESS) return -9;
    w->pfn_destroy_surface = (PFN_vkDestroySurfaceKHR)vkGetInstanceProcAddr(w->wsi_inst, "vkDestroySurfaceKHR");
    PoraPFN_vkCreateWaylandSurfaceKHR pfn_wl_surf = (PoraPFN_vkCreateWaylandSurfaceKHR)vkGetInstanceProcAddr(w->wsi_inst, "vkCreateWaylandSurfaceKHR");
    if (!pfn_wl_surf || !w->pfn_destroy_surface) return -10;

    PoraVkWaylandSurfaceCreateInfoKHR wsci = {
        .sType = (VkStructureType)1000006000, // VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR
        .display = w->wl_display,
        .surface = w->wl_surface,
    };
    if (pfn_wl_surf(w->wsi_inst, &wsci, NULL, &w->surface) != VK_SUCCESS) return -11;
    w->width = width;
    w->height = height;
    if (vk_win_init_wsi_common(w, spv_path) != 0) return -12;
    w->backend_kind = PORA_VK_WIN_BACKEND_WAYLAND;
    return 0;
}

static int vk_win_try_x11(PoraVkWindow *w, uint32_t width, uint32_t height, const char *title, const char *spv_path, uint32_t flags) {
    w->x11_lib = dlopen("libX11.so.6", RTLD_LAZY);
    if (!w->x11_lib) return -1;
    vk_dlsym_assign(w->x11_lib, "XOpenDisplay", &w->x_open_display);
    vk_dlsym_assign(w->x11_lib, "XCloseDisplay", &w->x_close_display);
    vk_dlsym_assign(w->x11_lib, "XDefaultScreen", &w->x_default_screen);
    vk_dlsym_assign(w->x11_lib, "XRootWindow", &w->x_root_window);
    vk_dlsym_assign(w->x11_lib, "XCreateSimpleWindow", &w->x_create_simple_window);
    vk_dlsym_assign(w->x11_lib, "XDestroyWindow", &w->x_destroy_window);
    vk_dlsym_assign(w->x11_lib, "XStoreName", &w->x_store_name);
    vk_dlsym_assign(w->x11_lib, "XSelectInput", &w->x_select_input);
    vk_dlsym_assign(w->x11_lib, "XInternAtom", &w->x_intern_atom);
    vk_dlsym_assign(w->x11_lib, "XSetWMProtocols", &w->x_set_wm_protocols);
    vk_dlsym_assign(w->x11_lib, "XMapWindow", &w->x_map_window);
    vk_dlsym_assign(w->x11_lib, "XMapRaised", &w->x_map_raised);
    vk_dlsym_assign(w->x11_lib, "XFlush", &w->x_flush);
    vk_dlsym_assign(w->x11_lib, "XPending", &w->x_pending);
    vk_dlsym_assign(w->x11_lib, "XNextEvent", &w->x_next_event);
    vk_dlsym_assign(w->x11_lib, "XLookupKeysym", &w->x_lookup_keysym);
    if (!w->x_open_display || !w->x_close_display || !w->x_default_screen || !w->x_root_window
     || !w->x_create_simple_window || !w->x_destroy_window || !w->x_select_input
     || !w->x_map_window || !w->x_flush || !w->x_pending || !w->x_next_event || !w->x_lookup_keysym) {
        return -2;
    }

    w->x11_dpy = w->x_open_display(NULL);
    if (!w->x11_dpy) return -3;
    int scr = w->x_default_screen(w->x11_dpy);
    PoraXID root = w->x_root_window(w->x11_dpy, scr);
    w->x11_win = w->x_create_simple_window(w->x11_dpy, root, 0, 0, width, height, 0, 0ul, 0ul);
    if (!w->x11_win) return -4;
    if (w->x_store_name) w->x_store_name(w->x11_dpy, w->x11_win, title ? title : "Pora Engine");
    w->x_select_input(w->x11_dpy, w->x11_win, (1L << 0) | (1L << 1) | (1L << 17));
    if (w->x_intern_atom && w->x_set_wm_protocols) {
        w->x11_wm_delete = w->x_intern_atom(w->x11_dpy, "WM_DELETE_WINDOW", 0);
        if (w->x11_wm_delete) w->x_set_wm_protocols(w->x11_dpy, w->x11_win, &w->x11_wm_delete, 1);
    }
    if ((flags & PORA_VK_WIN_FLAG_ACTIVATE) && w->x_map_raised) w->x_map_raised(w->x11_dpy, w->x11_win);
    else w->x_map_window(w->x11_dpy, w->x11_win);
    w->x_flush(w->x11_dpy);

    const char *inst_exts[2] = { "VK_KHR_surface", "VK_KHR_xlib_surface" };
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "PoraEngine",
        .applicationVersion = VK_MAKE_VERSION(0, 7, 0),
        .pEngineName = "PoraEngine",
        .engineVersion = VK_MAKE_VERSION(0, 7, 0),
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
        .enabledExtensionCount = 2u,
        .ppEnabledExtensionNames = inst_exts,
    };
    if (vkCreateInstance(&ici, NULL, &w->wsi_inst) != VK_SUCCESS) return -5;
    w->pfn_destroy_surface = (PFN_vkDestroySurfaceKHR)vkGetInstanceProcAddr(w->wsi_inst, "vkDestroySurfaceKHR");
    PoraPFN_vkCreateXlibSurfaceKHR pfn_x11_surf = (PoraPFN_vkCreateXlibSurfaceKHR)vkGetInstanceProcAddr(w->wsi_inst, "vkCreateXlibSurfaceKHR");
    if (!pfn_x11_surf || !w->pfn_destroy_surface) return -6;

    PoraVkXlibSurfaceCreateInfoKHR xsci = {
        .sType = (VkStructureType)1000004000, // VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR
        .dpy = w->x11_dpy,
        .window = w->x11_win,
    };
    if (pfn_x11_surf(w->wsi_inst, &xsci, NULL, &w->surface) != VK_SUCCESS) return -7;
    w->width = width;
    w->height = height;
    if (vk_win_init_wsi_common(w, spv_path) != 0) return -8;
    w->backend_kind = PORA_VK_WIN_BACKEND_X11;
    return 0;
}

#endif

uint64_t pora_vulkan_win_open(
    uint32_t width,
    uint32_t height,
    const char *title,
    const char *shader_dir,
    uint32_t flags
) {
#if !PORA_HAS_VULKAN_HEADERS
    (void)width; (void)height; (void)title; (void)shader_dir; (void)flags;
    return 0;
#else
    if (width == 0u || height == 0u || width > 8192u || height > 8192u) return 0;
    pora_gpu_error_clear();
    const char *sdir = (shader_dir && shader_dir[0] != '\0') ? shader_dir : "out/shaders";
    char spv_path[PORA_SHADER_PATH_CAP];
    snprintf(spv_path, sizeof(spv_path), "%s/arena_pbr.spv", sdir);

    PoraVkWindow *w = (PoraVkWindow *)calloc(1, sizeof(PoraVkWindow));
    if (!w) return 0;
    w->width = width;
    w->height = height;
    w->flags = flags;

    const char *env_hl = getenv("PORA_HEADLESS");
    int force_headless = (env_hl && env_hl[0] != '\0' && strcmp(env_hl, "0") != 0) ? 1 : 0;
    const char *wl_dpy = getenv("WAYLAND_DISPLAY");
    const char *x11_dpy = getenv("DISPLAY");

    int opened = 0;
    if (!force_headless && wl_dpy && wl_dpy[0] != '\0') {
        if (vk_win_try_wayland(w, width, height, title, spv_path) == 0) {
            opened = 1;
        } else {
            vk_win_cleanup_wsi_and_os(w);
            w->width = width; w->height = height; w->flags = flags;
        }
    }
    if (!opened && !force_headless && x11_dpy && x11_dpy[0] != '\0') {
        if (vk_win_try_x11(w, width, height, title, spv_path, flags) == 0) {
            opened = 1;
        } else {
            vk_win_cleanup_wsi_and_os(w);
            w->width = width; w->height = height; w->flags = flags;
        }
    }
    if (!opened && (flags & PORA_VK_WIN_FLAG_HEADLESS_OK) != 0u) {
        if (vk_runtime_init(&w->rt, spv_path, VK_NULL_HANDLE, VK_NULL_HANDLE, 0) == 0) {
            w->backend_kind = PORA_VK_WIN_BACKEND_HEADLESS;
            opened = 1;
        }
    }
    if (!opened) {
        vk_win_cleanup_wsi_and_os(w);
        free(w);
        return 0;
    }
    return (uint64_t)(uintptr_t)w;
#endif
}

int32_t pora_vulkan_win_poll(uint64_t win_handle, PoraVulkanWindowInput *out_input) {
    if (!out_input) return -1;
    memset(out_input, 0, sizeof(*out_input));
#if !PORA_HAS_VULKAN_HEADERS
    (void)win_handle;
    out_input->quit_requested = 1u;
    return -99;
#else
    if (win_handle == 0u) { out_input->quit_requested = 1u; return -1; }
    PoraVkWindow *w = (PoraVkWindow *)(uintptr_t)win_handle;

    if (w->backend_kind == PORA_VK_WIN_BACKEND_WAYLAND && w->wl_display) {
        w->wl_display_dispatch_pending(w->wl_display);
        w->wl_display_flush(w->wl_display);
        if (w->wl_display_prepare_read && w->wl_display_read_events && w->wl_display_cancel_read && w->wl_display_get_fd) {
            if (w->wl_display_prepare_read(w->wl_display) == 0) {
                struct pollfd pfd = { .fd = w->wl_display_get_fd(w->wl_display), .events = POLLIN };
                if (poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN)) {
                    w->wl_display_read_events(w->wl_display);
                    w->wl_display_dispatch_pending(w->wl_display);
                } else {
                    w->wl_display_cancel_read(w->wl_display);
                }
            } else {
                w->wl_display_dispatch_pending(w->wl_display);
            }
        }
    } else if (w->backend_kind == PORA_VK_WIN_BACKEND_X11 && w->x11_dpy) {
        while (w->x_pending(w->x11_dpy) > 0) {
            PoraXEvent ev;
            memset(&ev, 0, sizeof(ev));
            w->x_next_event(w->x11_dpy, &ev);
            if (ev.type == 2 || ev.type == 3) { // KeyPress / KeyRelease
                uint8_t down = (ev.type == 2) ? 1u : 0u;
                PoraKeySym ks = w->x_lookup_keysym(&ev.xkey, 0);
                switch (ks) {
                    case 0x0077ul: case 0x0057ul: case 0xff52ul: w->key_w = down; break;
                    case 0x0073ul: case 0x0053ul: case 0xff54ul: w->key_s = down; break;
                    case 0x0061ul: case 0x0041ul: case 0xff51ul: w->key_a = down; break;
                    case 0x0064ul: case 0x0044ul: case 0xff53ul: w->key_d = down; break;
                    case 0x0020ul: w->key_dash = down; break;
                    case 0x0072ul: case 0x0052ul: if (down) w->reload_pending = 1u; break;
                    case 0xff1bul: if (down) w->quit_requested = 1u; break;
                    default:
                        if (down) {
                            if (ks >= 0x0031ul && ks <= 0x0039ul) w->diag_mode = (uint32_t)(ks - 0x0030ul);
                            else if (ks == 0x0030ul) w->diag_mode = 0u;
                            else if (ks == 0x002dul) w->diag_mode = 10u;
                            else if (ks == 0x003dul) w->diag_mode = 11u;
                            else if (ks == 0x005bul) w->diag_mode = 12u;
                            else if (ks == 0x005dul) w->diag_mode = 13u;
                        }
                        break;
                }
            } else if (ev.type == 22) { // ConfigureNotify
                if (ev.xconfigure.width > 0 && ev.xconfigure.height > 0) {
                    uint32_t nw = (uint32_t)ev.xconfigure.width, nh = (uint32_t)ev.xconfigure.height;
                    if (nw != w->width || nh != w->height) {
                        w->width = nw;
                        w->height = nh;
                        w->swapchain_dirty = 1;
                    }
                }
            } else if (ev.type == 33) { // ClientMessage
                if (w->x11_wm_delete && (PoraAtom)ev.xclient.data.l[0] == w->x11_wm_delete) {
                    w->quit_requested = 1u;
                }
            }
        }
    }

    out_input->move_x = (float)w->key_d - (float)w->key_a;
    out_input->move_z = (float)w->key_w - (float)w->key_s;
    out_input->dash = w->key_dash;
    out_input->diag_mode = w->diag_mode;
    out_input->reload_requested = w->reload_pending;
    w->reload_pending = 0u;
    out_input->quit_requested = w->quit_requested;
    out_input->width = (w->sw_w > 0u) ? w->sw_w : w->width;
    out_input->height = (w->sw_h > 0u) ? w->sw_h : w->height;
    return 0;
#endif
}

int32_t pora_vulkan_win_present(
    uint64_t win_handle,
    const FrameUniforms *uniforms,
    const DrawInstance *instances,
    size_t instance_count,
    const PointLightGpu *lights,
    size_t light_count,
    PoraVulkanRenderStats *out_stats
) {
#if !PORA_HAS_VULKAN_HEADERS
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
    PoraVkWindow *w = (PoraVkWindow *)(uintptr_t)win_handle;

    if (w->backend_kind == PORA_VK_WIN_BACKEND_HEADLESS) {
        return vk_render_frame_core(
            &w->rt, uniforms, instances, instance_count, lights, light_count,
            w->width, w->height, NULL, VK_NULL_HANDLE, 0u, 0u, VK_NULL_HANDLE, VK_NULL_HANDLE, out_stats
        );
    }

    if (w->swapchain_dirty || w->swapchain == VK_NULL_HANDLE) {
        if (vk_win_recreate_swapchain(w) != 0) {
            if (out_stats) { memset(out_stats, 0, sizeof(*out_stats)); out_stats->status = -32; }
            return -32;
        }
    }

    uint32_t img_idx = 0u;
    VkResult ar = w->pfn_acquire_next(w->rt.dev, w->swapchain, UINT64_MAX, w->img_avail_sem, VK_NULL_HANDLE, &img_idx);
    if (ar == VK_ERROR_OUT_OF_DATE_KHR) {
        if (vk_win_recreate_swapchain(w) != 0) return -33;
        ar = w->pfn_acquire_next(w->rt.dev, w->swapchain, UINT64_MAX, w->img_avail_sem, VK_NULL_HANDLE, &img_idx);
    }
    if ((ar != VK_SUCCESS && ar != VK_SUBOPTIMAL_KHR) || img_idx >= w->sw_image_count) {
        if (out_stats) { memset(out_stats, 0, sizeof(*out_stats)); out_stats->status = -33; }
        return -33;
    }

    VkSemaphore sig_sem = w->render_done_sem[img_idx];
    int32_t rc = vk_render_frame_core(
        &w->rt, uniforms, instances, instance_count, lights, light_count,
        w->sw_w, w->sw_h, NULL, w->sw_images[img_idx], w->sw_w, w->sw_h,
        w->img_avail_sem, sig_sem, out_stats
    );
    if (rc != 0) return rc;

    VkPresentInfoKHR pi = {
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1u,
        .pWaitSemaphores = &sig_sem,
        .swapchainCount = 1u,
        .pSwapchains = &w->swapchain,
        .pImageIndices = &img_idx,
    };
    VkResult pr = w->pfn_queue_present(w->rt.queue, &pi);
    if (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR) {
        w->swapchain_dirty = 1;
    }
    return 0;
#endif
}

void pora_vulkan_win_close(uint64_t win_handle) {
#if !PORA_HAS_VULKAN_HEADERS
    (void)win_handle;
#else
    if (win_handle == 0u) return;
    PoraVkWindow *w = (PoraVkWindow *)(uintptr_t)win_handle;
    vk_win_cleanup_wsi_and_os(w);
    free(w);
#endif
}

uint32_t pora_vulkan_win_backend_kind(uint64_t win_handle) {
#if !PORA_HAS_VULKAN_HEADERS
    (void)win_handle;
    return PORA_VK_WIN_BACKEND_NONE;
#else
    if (win_handle == 0u) return PORA_VK_WIN_BACKEND_NONE;
    PoraVkWindow *w = (PoraVkWindow *)(uintptr_t)win_handle;
    return w->backend_kind;
#endif
}

// Text of the failure behind the last failed render/window open (e.g. the missing shader file); empty when none.
uint64_t pora_vulkan_last_error(uint8_t *dst, size_t dst_len) {
    return pora_gpu_error_copy(dst, dst_len);
}
