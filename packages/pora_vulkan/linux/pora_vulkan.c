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
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "pora_abi_gen.h"
#include "pora_png_geom.h"

_Static_assert(sizeof(FrameUniforms) == 320, "Vulkan FrameUniforms v4 ABI mismatch");
_Static_assert(sizeof(DrawInstance) == 64, "Vulkan DrawInstance ABI mismatch");
_Static_assert(sizeof(PointLightGpu) == 32, "Vulkan PointLightGpu ABI mismatch");
_Static_assert(sizeof(VertexGpu) == 32, "Vulkan VertexGpu ABI mismatch");
_Static_assert(sizeof(MeshDescriptorGpu) == 32, "Vulkan MeshDescriptorGpu ABI mismatch");
_Static_assert(sizeof(MeshletClusterGpu) == 64, "Vulkan MeshletClusterGpu ABI mismatch");
_Static_assert(sizeof(SvtFeedbackGpu) == 16, "Vulkan SvtFeedbackGpu ABI mismatch");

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
#define PORA_VK_FLAG_GPU_SKINNING     1024u
#define PORA_VK_FLAG_RT_SHADOWS_REFL  2048u
#define PORA_VK_FLAG_HW_RT_ACTIVE     4096u
#define PORA_VK_VSM_DIM               2048u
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
} PoraVulkanWindowInput;

_Static_assert(sizeof(PoraVulkanWindowInput) == 32, "Vulkan WindowInput v7 ABI mismatch");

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
} PoraVulkanRenderStats;

_Static_assert(sizeof(PoraVulkanRenderStats) == 112, "Vulkan RenderStats v6 ABI mismatch");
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

static uint64_t vk_now_us(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (uint64_t)ts.tv_sec * 1000000ull + (uint64_t)ts.tv_nsec / 1000ull;
}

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
    return (sizeof(FrameUniforms) == 320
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
        && sizeof(PoraVulkanRenderStats) == 112) ? 0 : -1;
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
#    include <vulkan/vulkan.h>
#  endif
#endif

#ifndef PORA_HAS_VULKAN_HEADERS
#  define PORA_HAS_VULKAN_HEADERS 0
#endif

#if PORA_HAS_VULKAN_HEADERS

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

static int vk_create_buffer(
    VkDevice dev,
    const VkPhysicalDeviceMemoryProperties *mp,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags props,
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
    if (mt == UINT32_MAX) { vkDestroyBuffer(dev, out->buf, NULL); out->buf = VK_NULL_HANDLE; return -2; }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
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

static void vk_sibling_spv_path(const char *spv_path, const char *filename, char *dst, size_t dst_cap) {
    const char *slash = strrchr(spv_path, '/');
    const char *bslash = strrchr(spv_path, '\\');
    if (bslash && (!slash || bslash > slash)) slash = bslash;
    if (slash) {
        size_t dir_len = (size_t)(slash - spv_path);
        if (dir_len + strlen(filename) + 2u < dst_cap) {
            memcpy(dst, spv_path, dir_len);
            dst[dir_len] = '/';
            strcpy(dst + dir_len + 1u, filename);
            return;
        }
    }
    snprintf(dst, dst_cap, "%s", filename);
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
        float yaw = instances[i].pos_yaw[3];
        float sy = sinf(yaw), cy = cosf(yaw);
        float sx = instances[i].scale_mesh[0], sy_s = instances[i].scale_mesh[1], sz = instances[i].scale_mesh[2];
        float max_s = fmaxf(fabsf(sx), fmaxf(fabsf(sy_s), fabsf(sz)));
        if (max_s < 1e-3f) max_s = 1.0f;
        float min_s = fminf(fabsf(sx), fminf(fabsf(sy_s), fabsf(sz)));
        float aniso_pad = (min_s < max_s * 0.72f) ? ((1.0f - min_s / max_s) * 0.10f) : 0.0f;
        int extreme_aniso = (min_s < max_s * 0.15f) ? 1 : 0;

        for (uint32_t ci = 0; ci < cc && w_cnt < cap; ci++) {
            MeshletClusterGpu lc = pool_clusters[fc + ci];
            float bx = lc.bound_sphere[0] * sx, by = lc.bound_sphere[1] * sy_s, bz = lc.bound_sphere[2] * sz;
            float wx = bx * cy + bz * sy + instances[i].pos_yaw[0];
            float wy = by + instances[i].pos_yaw[1];
            float wz = -bx * sy + bz * cy + instances[i].pos_yaw[2];
            float wr = fmaxf(lc.bound_sphere[3] * max_s, 0.05f);
            if (skinned) wr *= 1.35f;

            float px = lc.lod_parent_sphere[0] * sx, py = lc.lod_parent_sphere[1] * sy_s, pz = lc.lod_parent_sphere[2] * sz;
            float wpx = px * cy + pz * sy + instances[i].pos_yaw[0];
            float wpy = py + instances[i].pos_yaw[1];
            float wpz = -px * sy + pz * cy + instances[i].pos_yaw[2];

            float ax = lc.cone_axis_cutoff[0] / fmaxf(fabsf(sx), 1e-3f);
            float ay = lc.cone_axis_cutoff[1] / fmaxf(fabsf(sy_s), 1e-3f);
            float az = lc.cone_axis_cutoff[2] / fmaxf(fabsf(sz), 1e-3f);
            float alen = sqrtf(ax * ax + ay * ay + az * az);
            if (alen > 1e-4f) { ax /= alen; ay /= alen; az /= alen; }
            float wax = ax * cy + az * sy;
            float waz = -ax * sy + az * cy;
            float c_cutoff = (skinned || extreme_aniso) ? 1.0f : fminf(1.0f, lc.cone_axis_cutoff[3] + aniso_pad);

            uint32_t packed = (uint32_t)fmaxf(0.0f, floorf(lc.index_lod_err[2] + 0.5f));
            uint32_t lod = packed & 7u;
            float local_pr = (packed >= 8u) ? ((float)(packed >> 3u) / 256.0f) : lc.bound_sphere[3];
            float world_pr = fminf(fmaxf(local_pr * max_s * (skinned ? 1.35f : 1.0f), wr), 8190.0f);
            float new_packed = (float)lod + floorf(world_pr * 256.0f + 0.5f) * 8.0f;

            out_world[w_cnt++] = (MeshletClusterGpu){
                .bound_sphere = {wx, wy, wz, wr},
                .cone_axis_cutoff = {wax, ay, waz, c_cutoff},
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
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!uniforms || !spv_path || !out_path || width == 0 || height == 0) return -1;
#if !PORA_HAS_VULKAN_HEADERS
    (void)instances; (void)instance_count; (void)lights; (void)light_count;
    (void)vk_now_us;
    if (out_stats) out_stats->status = -99;
    return -99;
#else
    uint64_t t_cpu_start = vk_now_us();
    int32_t rc = -1;
    uint64_t gpu_us = 0;
    uint32_t cl_drawn = 0u, cl_culled = 0u;
    uint32_t render_flags = 0u;
    uint32_t pass_us[9] = {0};
    uint32_t rt_mode = PORA_VK_RT_MODE_OFF;
    uint32_t rt_blas_count = 0u;
    uint32_t rt_tlas_instances = 0u;
    uint32_t hw = (width + 1u) / 2u; if (hw < 1u) hw = 1u;
    uint32_t hh = (height + 1u) / 2u; if (hh < 1u) hh = 1u;

    // Declare all resources upfront for leak-free unified `goto cleanup;` teardown
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkPipelineCache pcache = VK_NULL_HANDLE;
    VkQueryPool qpool = VK_NULL_HANDLE;

    VkShaderModule sm_pbr = VK_NULL_HANDLE, sm_vsm = VK_NULL_HANDLE, sm_mega = VK_NULL_HANDLE;
    VkShaderModule sm_hiz = VK_NULL_HANDLE, sm_rc = VK_NULL_HANDLE, sm_post = VK_NULL_HANDLE;
    VkShaderModule sm_particles = VK_NULL_HANDLE, sm_rt = VK_NULL_HANDLE;

    int geom_built = 0;
    PoraGeomData builtin_geom;
    memset(&builtin_geom, 0, sizeof(builtin_geom));
    MeshletClusterGpu *world_clusters_cpu = NULL;

    VkDescriptorSetLayout dsl = VK_NULL_HANDLE, mega_dsl = VK_NULL_HANDLE, vsm_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout vsm_fb_dsl = VK_NULL_HANDLE, hiz_dsl = VK_NULL_HANDLE, rc_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout rt_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout post_cs_dsl = VK_NULL_HANDLE, post_gfx_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout part_cs_dsl = VK_NULL_HANDLE, part_gfx_dsl = VK_NULL_HANDLE;

    VkPipelineLayout playout = VK_NULL_HANDLE, mega_playout = VK_NULL_HANDLE, vsm_playout = VK_NULL_HANDLE;
    VkPipelineLayout vsm_fb_playout = VK_NULL_HANDLE, hiz_playout = VK_NULL_HANDLE, rc_playout = VK_NULL_HANDLE;
    VkPipelineLayout rt_playout = VK_NULL_HANDLE;
    VkPipelineLayout post_cs_playout = VK_NULL_HANDLE, post_gfx_playout = VK_NULL_HANDLE;
    VkPipelineLayout part_cs_playout = VK_NULL_HANDLE, part_gfx_playout = VK_NULL_HANDLE;

    VkPipeline sky_pso = VK_NULL_HANDLE, mesh_pso = VK_NULL_HANDLE, depth_prepass_pso = VK_NULL_HANDLE;
    VkPipeline vsm_pso = VK_NULL_HANDLE, mega_cull_pso = VK_NULL_HANDLE, restir_pso = VK_NULL_HANDLE, xpbd_cloth_pso = VK_NULL_HANDLE;
    VkPipeline hiz_pso = VK_NULL_HANDLE, vsm_fb_pso = VK_NULL_HANDLE;
    VkPipeline rc_gtao_pso = VK_NULL_HANDLE, rc_merge_pso = VK_NULL_HANDLE, rt_sdf_pso = VK_NULL_HANDLE;
    VkPipeline particle_sim_pso = VK_NULL_HANDLE, particle_hdr_pso = VK_NULL_HANDLE;
    VkPipeline ssr_trace_pso = VK_NULL_HANDLE, bloom_down_pso = VK_NULL_HANDLE, bloom_up_pso = VK_NULL_HANDLE, post_agx_pso = VK_NULL_HANDLE;

    VkBufAlloc vbuf = {0}, ibuf = {0}, ubuf = {0}, inst_buf = {0}, light_buf = {0}, readback_buf = {0};
    VkBufAlloc indirect_buf = {0}, cluster_buf = {0}, cull_ubuf = {0}, restir_a_ubuf = {0}, restir_b_ubuf = {0};
    VkBufAlloc hiz_buf = {0}, tile_depth_buf = {0}, out_cmds_buf = {0}, counter_buf = {0}, vsm_flags_buf = {0};
    VkBufAlloc restir_prev_buf = {0}, restir_tmp_buf = {0}, restir_buf = {0}, cloth_buf = {0};
    VkBufAlloc svt_atlas_stg = {0}, svt_ind_stg = {0}, svt_normal_stg = {0};
    VkBufAlloc particles_buf = {0}, particle_sim_ubuf = {0}, emitter_buf = {0}, particle_alive_buf = {0};
    VkBufAlloc skin_weights_buf = {0}, bone_palettes_buf = {0}, sdf_occluders_buf = {0};

    VkImgAlloc msaa_img = {0}, res_img = {0}, depth_img = {0}, scene_depth_img = {0};
    VkImgAlloc vsm_img = {0}, fallback_img = {0}, fallback_normal_img = {0}, fallback_rt_img = {0};
    VkImgAlloc svt_atlas_img = {0}, svt_ind_img = {0}, svt_normal_img = {0};
    VkImgAlloc gi_ao_raw_img = {0}, gi_ao_merged_img = {0}, rt_shadow_refl_img = {0}, ssr_img = {0}, final_img = {0};
    VkImgAlloc bloom_down_img[PORA_VK_BLOOM_MIPS];
    VkImgAlloc bloom_up_img[PORA_VK_BLOOM_MIPS - 1u];
    memset(bloom_down_img, 0, sizeof(bloom_down_img));
    memset(bloom_up_img, 0, sizeof(bloom_up_img));

    VkSampler linear_sampler = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkCommandPool cpool = VK_NULL_HANDLE;

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "PoraEngine",
        .applicationVersion = VK_MAKE_VERSION(0, 4, 0),
        .pEngineName = "PoraEngine",
        .engineVersion = VK_MAKE_VERSION(0, 4, 0),
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) { rc = -11; goto cleanup; }

    uint32_t dev_count = 0;
    if (vkEnumeratePhysicalDevices(inst, &dev_count, NULL) != VK_SUCCESS || dev_count == 0) { rc = -12; goto cleanup; }
    VkPhysicalDevice pds[16];
    uint32_t pick_cap = dev_count > 16 ? 16 : dev_count;
    if (vkEnumeratePhysicalDevices(inst, &pick_cap, pds) != VK_SUCCESS || pick_cap == 0) { rc = -12; goto cleanup; }

    VkPhysicalDevice pd = pds[0];
    int best_score = -1;
    for (uint32_t i = 0; i < pick_cap; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pds[i], &p);
        if (VK_API_VERSION_MAJOR(p.apiVersion) < 1 || (VK_API_VERSION_MAJOR(p.apiVersion) == 1 && VK_API_VERSION_MINOR(p.apiVersion) < 3)) {
            continue;
        }
        int sc = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 4
               : (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 3
               : (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) ? 2 : 1;
        if (sc > best_score) { best_score = sc; pd = pds[i]; }
    }

    VkPhysicalDeviceProperties pd_props;
    vkGetPhysicalDeviceProperties(pd, &pd_props);
    VkPhysicalDeviceMemoryProperties mem_props;
    vkGetPhysicalDeviceMemoryProperties(pd, &mem_props);

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, NULL);
    VkQueueFamilyProperties qfs[32];
    uint32_t qf_cap = qf_count > 32 ? 32 : qf_count;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_cap, qfs);
    uint32_t gfx_q = UINT32_MAX;
    for (uint32_t i = 0; i < qf_cap; i++) {
        if ((qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
            gfx_q = i;
            break;
        }
    }
    if (gfx_q == UINT32_MAX) { rc = -13; goto cleanup; }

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
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &draw_params_feat,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };
    // Probe runtime Vulkan HW RT extensions cleanly (Lavapipe-safe: never breaks software device creation)
    int has_vk_hw_rt = 0;
    {
        uint32_t ext_cnt = 0;
        if (vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_cnt, NULL) == VK_SUCCESS && ext_cnt > 0u && ext_cnt < 4096u) {
            VkExtensionProperties exts[512];
            uint32_t ecap = ext_cnt > 512u ? 512u : ext_cnt;
            if (vkEnumerateDeviceExtensionProperties(pd, NULL, &ecap, exts) == VK_SUCCESS) {
                int has_rq = 0, has_as = 0;
                for (uint32_t i = 0; i < ecap; i++) {
                    if (strcmp(exts[i].extensionName, "VK_KHR_ray_query") == 0) has_rq = 1;
                    if (strcmp(exts[i].extensionName, "VK_KHR_acceleration_structure") == 0) has_as = 1;
                }
                has_vk_hw_rt = (has_rq && has_as) ? 1 : 0;
            }
        }
    }
    (void)has_vk_hw_rt;

    if (vkCreateDevice(pd, &dci, NULL, &dev) != VK_SUCCESS) { rc = -14; goto cleanup; }
    vkGetDeviceQueue(dev, gfx_q, 0, &queue);

    VkPipelineCacheCreateInfo pcci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
    if (vkCreatePipelineCache(dev, &pcci, NULL, &pcache) != VK_SUCCESS) { rc = -14; goto cleanup; }

    if (pd_props.limits.timestampPeriod > 0.0f && qfs[gfx_q].timestampValidBits > 0u) {
        VkQueryPoolCreateInfo qpci = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 18u,
        };
        if (vkCreateQueryPool(dev, &qpci, NULL, &qpool) != VK_SUCCESS) {
            qpool = VK_NULL_HANDLE;
        }
    }

    // Load primary SPIR-V 1.6 module + Wave 6 sibling modules
    sm_pbr = vk_load_spv_module(dev, spv_path);
    if (!sm_pbr) { rc = -15; goto cleanup; }
    char sib_path[512];
    vk_sibling_spv_path(spv_path, "vsm_shadow.spv", sib_path, sizeof(sib_path));
    sm_vsm = vk_load_spv_module(dev, sib_path);
    vk_sibling_spv_path(spv_path, "mega_geometry.spv", sib_path, sizeof(sib_path));
    sm_mega = vk_load_spv_module(dev, sib_path);
    vk_sibling_spv_path(spv_path, "hiz_downsample.spv", sib_path, sizeof(sib_path));
    sm_hiz = vk_load_spv_module(dev, sib_path);
    vk_sibling_spv_path(spv_path, "radiance_cascades_gi.spv", sib_path, sizeof(sib_path));
    sm_rc = vk_load_spv_module(dev, sib_path);
    vk_sibling_spv_path(spv_path, "post_agx_bloom.spv", sib_path, sizeof(sib_path));
    sm_post = vk_load_spv_module(dev, sib_path);
    vk_sibling_spv_path(spv_path, "gpu_particles.spv", sib_path, sizeof(sib_path));
    sm_particles = vk_load_spv_module(dev, sib_path);
    vk_sibling_spv_path(spv_path, "rt_sdf_trace.spv", sib_path, sizeof(sib_path));
    sm_rt = vk_load_spv_module(dev, sib_path);

    const int full_wave4 = (sm_vsm && sm_mega && sm_hiz && sm_rc && sm_post);
    const int full_wave5 = (full_wave4 && sm_particles != VK_NULL_HANDLE);
    const int full_wave6 = (full_wave5 && sm_rt != VK_NULL_HANDLE);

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

    uint32_t rt_policy = (uniforms->reserved0[2] >= 0.0f) ? (uint32_t)floorf(uniforms->reserved0[2]) : PORA_VK_RT_POLICY_AUTO;
    if (rt_policy > PORA_VK_RT_POLICY_OFF) rt_policy = PORA_VK_RT_POLICY_AUTO;
    if (rt_policy == PORA_VK_RT_POLICY_AUTO) {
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
    if (full_wave6 && rt_policy != PORA_VK_RT_POLICY_OFF) {
        rt_mode = PORA_VK_RT_MODE_SW_SDF;
    }

    const int has_svt = (g_vk_svt.uploaded && g_vk_svt.atlas_rgba && g_vk_svt.ind_rgba && g_vk_svt.atlas_w > 0u && g_vk_svt.ind_w > 0u);
    const int has_svt_normal = (g_vk_svt.normal_uploaded && g_vk_svt.normal_rgba && g_vk_svt.normal_w > 0u && g_vk_svt.normal_h > 0u);
    if (full_wave4) {
        render_flags = PORA_VK_FLAG_MEGA_GEOM | PORA_VK_FLAG_VSM | PORA_VK_FLAG_RESTIR
                     | PORA_VK_FLAG_RC_GI_AO | PORA_VK_FLAG_HDR_POST | PORA_VK_FLAG_SSR
                     | PORA_VK_FLAG_CLUSTER_INDIRECT | PORA_VK_FLAG_GPU_SKINNING;
    } else {
        if (sm_mega) render_flags |= PORA_VK_FLAG_MEGA_GEOM;
        if (sm_vsm) render_flags |= PORA_VK_FLAG_VSM;
    }
    if (full_wave5) render_flags |= PORA_VK_FLAG_GPU_PARTICLES;
    if (has_svt) render_flags |= PORA_VK_FLAG_SVT_ATLAS;
    if (has_svt_normal) render_flags |= PORA_VK_FLAG_SVT_NORMAL;
    if (rt_mode != PORA_VK_RT_MODE_OFF) render_flags |= PORA_VK_FLAG_RT_SHADOWS_REFL;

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
    uint32_t orig_r0w = (u_gpu.reserved0[3] >= 0.0f) ? (uint32_t)llroundf(u_gpu.reserved0[3]) : 0u;
    uint32_t sdf_cnt_in = (orig_r0w >> 8u) & 0xFFu;
    uint32_t refl_q_in  = (orig_r0w >> 16u) & 0xFFu;
    uint32_t eff_sdf_cnt = (sdf_cnt_in > 0u) ? sdf_cnt_in : g_vk_sdf_occluder_count;
    if (eff_sdf_cnt > PORA_VK_MAX_SDF_OCCLUDERS) eff_sdf_cnt = PORA_VK_MAX_SDF_OCCLUDERS;
    u_gpu.svt_params[3] = (float)render_flags;
    u_gpu.viewport_counts[0] = (float)width;
    u_gpu.viewport_counts[1] = (float)height;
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
        if (full_wave4) {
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
        VkViewport vvp = { 0.0f, (float)PORA_VK_VSM_DIM, (float)PORA_VK_VSM_DIM, -(float)PORA_VK_VSM_DIM, 0.0f, 1.0f };
        VkRect2D vsc = { {0, 0}, {PORA_VK_VSM_DIM, PORA_VK_VSM_DIM} };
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

    if (full_wave4) {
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

        // Pass 4B: Deterministic Cross-Backend Software SDF RT Shadows & Reflections Compute PSO
        if (full_wave6) {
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

        if (full_wave5) {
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

    // Primary 4x MSAA PBR PSOs (FP16 HDR when full_wave4, else RGBA8_UNORM fallback)
    VkFormat primary_fmt = full_wave4 ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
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
        .pViewportState = &vp_st, .pRasterizationState = &no_cull_rs, .pMultisampleState = &ms4_st,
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
        .pViewportState = &vp_st, .pRasterizationState = &mesh_rs, .pMultisampleState = &ms4_st,
        .pDepthStencilState = &depth_rw, .pColorBlendState = &cb_st, .layout = playout,
    };
    if (vkCreateGraphicsPipelines(dev, pcache, 1, &mesh_pci, NULL, &mesh_pso) != VK_SUCCESS) { rc = -22; goto cleanup; }

    // Allocate GPU buffers (all checked!)
    VkMemoryPropertyFlags host_vis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (vk_create_buffer(dev, &mem_props, v_count * sizeof(VertexGpu), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, host_vis, &vbuf) != 0
     || vk_create_buffer(dev, &mem_props, i_count * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, host_vis, &ibuf) != 0
     || vk_create_buffer(dev, &mem_props, sizeof(FrameUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_vis, &ubuf) != 0
     || vk_create_buffer(dev, &mem_props, total_inst_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &inst_buf) != 0
     || vk_create_buffer(dev, &mem_props, (clamped_lights > 0 ? clamped_lights : 1u) * sizeof(PointLightGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &light_buf) != 0
     || vk_create_buffer(dev, &mem_props, (VkDeviceSize)width * (VkDeviceSize)height * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_vis, &readback_buf) != 0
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

    // Create textures (all checked!)
    VkFormat ldr_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkFormat hdr_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    if (vk_create_image(dev, &mem_props, width, height, primary_fmt, VK_SAMPLE_COUNT_4_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &msaa_img) != 0
     || vk_create_image(dev, &mem_props, width, height, primary_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | (full_wave4 ? VK_IMAGE_USAGE_SAMPLED_BIT : VK_IMAGE_USAGE_TRANSFER_SRC_BIT), VK_IMAGE_ASPECT_COLOR_BIT, &res_img) != 0
     || vk_create_image(dev, &mem_props, width, height, depth_fmt, VK_SAMPLE_COUNT_4_BIT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, &depth_img) != 0
     || vk_create_image(dev, &mem_props, PORA_VK_VSM_DIM, PORA_VK_VSM_DIM, depth_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, &vsm_img) != 0
     || vk_create_image(dev, &mem_props, 1u, 1u, ldr_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &fallback_img) != 0
     || vk_create_image(dev, &mem_props, 1u, 1u, ldr_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &fallback_normal_img) != 0
     || vk_create_image(dev, &mem_props, 1u, 1u, ldr_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &fallback_rt_img) != 0) {
        rc = -25; goto cleanup;
    }
    if (full_wave4) {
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

    // Descriptor Pool + Descriptor Sets
    uint32_t max_sets = mesh_count * 2u + 40u;
    VkDescriptorPoolSize pool_sizes[5] = {
        { .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = mesh_count * 2u + 56u },
        { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = mesh_count * 8u + 80u },
        { .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = mesh_count * 6u + 96u },
        { .type = VK_DESCRIPTOR_TYPE_SAMPLER,        .descriptorCount = mesh_count + 24u },
        { .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .descriptorCount = 32u },
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = max_sets, .poolSizeCount = 5, .pPoolSizes = pool_sizes,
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
    VkDescriptorImageInfo gi_ii  = { .imageView = full_wave4 ? gi_ao_merged_img.view : fallback_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo svt_a_ii = { .imageView = has_svt ? svt_atlas_img.view : fallback_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo svt_i_ii = { .imageView = has_svt ? svt_ind_img.view : fallback_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo svt_n_ii = { .imageView = has_svt_normal ? svt_normal_img.view : fallback_normal_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo rt_ro_ii = { .imageView = (rt_mode != PORA_VK_RT_MODE_OFF) ? rt_shadow_refl_img.view : fallback_rt_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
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
            .descriptorPool = dpool, .descriptorSetCount = full_wave4 ? 3u : 1u, .pSetLayouts = mdsls,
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

        if (full_wave4) {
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

    if (full_wave4) {
        VkDescriptorBufferInfo u_bi = { ubuf.buf, 0, sizeof(FrameUniforms) };
        VkDescriptorBufferInfo l_bi = { light_buf.buf, 0, (clamped_lights > 0 ? clamped_lights : 1u) * sizeof(PointLightGpu) };
        VkDescriptorImageInfo sd_ii = { .imageView = scene_depth_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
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

        // Pass 4B RT SDF Trace dset
        if (full_wave6 && rt_dsl != VK_NULL_HANDLE) {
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

        if (full_wave5) {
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
    if (qpool != VK_NULL_HANDLE) vkCmdResetQueryPool(cmd, qpool, 0, 18u);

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

    // PASS 0: World-Space GPU Mega Geometry Cluster Culling (`mega_cull_cs`) + GPU XPBD Cloth (`xpbd_cloth_cs`)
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

    // PASS 1: 2048x2048 D32F VSM Shadow Atlas Depth Pass (skip floor mesh m == 5u matching Metal & DX12)
    vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 2u);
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
            .renderArea = { {0, 0}, {PORA_VK_VSM_DIM, PORA_VK_VSM_DIM} },
            .layerCount = 1, .pDepthAttachment = &vsm_att,
        };
        vkCmdBeginRendering(cmd, &vrinfo);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vsm_pso);
        VkDeviceSize vb_off = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &vbuf.buf, &vb_off);
        vkCmdBindIndexBuffer(cmd, ibuf.buf, 0, VK_INDEX_TYPE_UINT32);
        for (uint32_t m = 0; m < mesh_count; m++) {
            if (counts[m] == 0u || m == 5u) continue;
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vsm_playout, 0, 1, &vsm_dsets[m], 0, NULL);
            vkCmdDrawIndexedIndirect(cmd, indirect_buf.buf, (VkDeviceSize)m * sizeof(VkDrawIndexedIndirectCommand), 1, sizeof(VkDrawIndexedIndirectCommand));
        }
        vkCmdEndRendering(cmd);
    }
    vk_transition_image(cmd, vsm_img.img, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 3u);

    if (full_wave4) {
        // PASS 2A: 1x D32F Primary Depth Prepass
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

        // PASS 3: 2-Pass GPU ReSTIR DI MegaLights (3A: 32-Cand RIS + Temporal -> 3B: 3x3 Spatial + Local Shadows)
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

        // PASS 4: 4-Cascade Radiance Cascades GI + Screen-Space GTAO (4A Evaluate -> 4B Bilateral Merge)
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
        vk_transition_image(cmd, gi_ao_merged_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 9u);

        // PASS 4B: Deterministic Cross-Backend Software SDF RT Shadows & Reflections (`rt_sdf_trace_cs`)
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 16u);
        if (rt_mode != PORA_VK_RT_MODE_OFF && rt_sdf_pso != VK_NULL_HANDLE) {
            vk_transition_image(cmd, rt_shadow_refl_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rt_sdf_pso);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rt_playout, 0, 1, &rt_sdf_dset, 0, NULL);
            vkCmdDispatch(cmd, gw, gh, 1);
            vk_transition_image(cmd, rt_shadow_refl_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        }
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 17u);
    } else {
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 4u);
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 5u);
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 6u);
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 7u);
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 8u);
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 9u);
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 16u);
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 17u);
    }

    // PASS 5: Primary 4x MSAA PBR Shading Pass (FP16 HDR when full_wave4, else RGBA8 fallback)
    vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 10u);
    vk_transition_image(cmd, msaa_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
    vk_transition_image(cmd, res_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
    vk_transition_image(cmd, depth_img.img, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, 0, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
    {
        VkRenderingAttachmentInfo color_att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = msaa_img.view, .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT, .resolveImageView = res_img.view, .resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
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
    vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 11u);

    // PASS 5B: GPU Particle Compute Sim + Soft-Depth Additive HDR Billboards
    vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 12u);
    if (full_wave5) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, particle_sim_pso);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, part_cs_playout, 0, 1, &part_cs_dset, 0, NULL);
        vkCmdDispatch(cmd, (active_particles + 63u) / 64u, 1, 1);
        vk_memory_barrier(cmd, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT);

        if (diag_mode <= 0.5f) {
            vk_transition_image(
                cmd, res_img.img, VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
            );
            VkRenderingAttachmentInfo part_att = {
                .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                .imageView = res_img.view, .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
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
    }
    vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 13u);

    vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 14u);
    if (full_wave4) {
        vk_transition_image(cmd, res_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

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

        vk_transition_image(cmd, final_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy copy = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageExtent = { width, height, 1 } };
        vkCmdCopyImageToBuffer(cmd, final_img.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback_buf.buf, 1, &copy);
    } else {
        vk_write_ts(cmd, qpool, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 15u);
        vk_transition_image(cmd, res_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy copy = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageExtent = { width, height, 1 } };
        vkCmdCopyImageToBuffer(cmd, res_img.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback_buf.buf, 1, &copy);
    }

    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) { rc = -29; goto cleanup; }

    uint64_t t_gpu0 = vk_now_us();
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    if (vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) { rc = -30; goto cleanup; }
    if (vkQueueWaitIdle(queue) != VK_SUCCESS) { rc = -30; goto cleanup; }
    gpu_us = vk_now_us() - t_gpu0;

    if (qpool != VK_NULL_HANDLE && pd_props.limits.timestampPeriod > 0.0f) {
        uint64_t ts_vals[18] = {0};
        if (vkGetQueryPoolResults(dev, qpool, 0, 18u, sizeof(ts_vals), ts_vals, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            double ns_per_tick = (double)pd_props.limits.timestampPeriod;
            for (int p = 0; p < 9; p++) {
                uint64_t t0 = ts_vals[p * 2];
                uint64_t t1 = ts_vals[p * 2 + 1];
                if (t1 > t0) {
                    uint64_t us = (uint64_t)llround(((double)(t1 - t0) * ns_per_tick) / 1000.0);
                    if (us == 0u) us = 1u;
                    pass_us[p] = (uint32_t)(us > UINT32_MAX ? UINT32_MAX : us);
                }
            }
        }
    }

    {
        void *mapped = NULL;
        if (vkMapMemory(dev, counter_buf.mem, 0, 64u, 0, &mapped) == VK_SUCCESS && mapped) {
            cl_drawn = ((const uint32_t *)mapped)[0];
            cl_culled = ((const uint32_t *)mapped)[1];
            vkUnmapMemory(dev, counter_buf.mem);
        }
        mapped = NULL;
        if (vkMapMemory(dev, readback_buf.mem, 0, readback_buf.size, 0, &mapped) != VK_SUCCESS || !mapped) {
            rc = -31; goto cleanup;
        }
        rc = pora_write_rgba_png((const uint8_t *)mapped, width, height, out_path);
        vkUnmapMemory(dev, readback_buf.mem);
    }

cleanup:
    free(world_clusters_cpu);
    if (geom_built) pora_geom_free(&builtin_geom);
    if (dev != VK_NULL_HANDLE) {
        if (qpool) vkDestroyQueryPool(dev, qpool, NULL);
        if (cpool) vkDestroyCommandPool(dev, cpool, NULL);
        if (linear_sampler) vkDestroySampler(dev, linear_sampler, NULL);
        for (uint32_t m = 0; m < PORA_VK_BLOOM_MIPS - 1u; m++) vk_destroy_image(dev, &bloom_up_img[m]);
        for (uint32_t m = 0; m < PORA_VK_BLOOM_MIPS; m++) vk_destroy_image(dev, &bloom_down_img[m]);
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
        if (sm_rt) vkDestroyShaderModule(dev, sm_rt, NULL);
        if (sm_particles) vkDestroyShaderModule(dev, sm_particles, NULL);
        if (sm_post) vkDestroyShaderModule(dev, sm_post, NULL);
        if (sm_rc) vkDestroyShaderModule(dev, sm_rc, NULL);
        if (sm_hiz) vkDestroyShaderModule(dev, sm_hiz, NULL);
        if (sm_mega) vkDestroyShaderModule(dev, sm_mega, NULL);
        if (sm_vsm) vkDestroyShaderModule(dev, sm_vsm, NULL);
        if (sm_pbr) vkDestroyShaderModule(dev, sm_pbr, NULL);
        if (pcache) vkDestroyPipelineCache(dev, pcache, NULL);
        vkDestroyDevice(dev, NULL);
    }
    if (inst != VK_NULL_HANDLE) vkDestroyInstance(inst, NULL);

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
        out_stats->vram_used_kb = (uint32_t)(((uint64_t)PORA_VK_VSM_DIM * PORA_VK_VSM_DIM * 4ull + (uint64_t)width * height * 24ull + (uint64_t)hw * hh * 48ull) / 1024ull);
        out_stats->svt_resident_pages = g_vk_svt.resident_pages;
        out_stats->render_flags = render_flags;
        out_stats->pass_cull_us      = pass_us[0];
        out_stats->pass_vsm_us       = pass_us[1];
        out_stats->pass_hiz_us       = pass_us[2];
        out_stats->pass_restir_us    = pass_us[3];
        out_stats->pass_gi_ao_us     = pass_us[4];
        out_stats->pass_pbr_us       = pass_us[5];
        out_stats->pass_particles_us = pass_us[6];
        out_stats->pass_post_us      = pass_us[7];
        out_stats->pass_rt_us        = pass_us[8];
        out_stats->rt_mode           = rt_mode;
        out_stats->rt_blas_count     = rt_blas_count;
        out_stats->rt_tlas_instances = rt_tlas_instances;
    }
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

// Phase 7.0 Frozen Cross-OS Interactive Windowing FFI Stubs (implemented in WS-7A via dlopen Wayland/X11 + headless CI fallback).
uint64_t pora_vulkan_win_open(
    uint32_t width,
    uint32_t height,
    const char *title,
    const char *shader_dir,
    uint32_t flags
) {
    (void)width; (void)height; (void)title; (void)shader_dir; (void)flags;
    return 0;
}

int32_t pora_vulkan_win_poll(uint64_t win_handle, PoraVulkanWindowInput *out_input) {
    (void)win_handle;
    if (!out_input) return -1;
    memset(out_input, 0, sizeof(*out_input));
    out_input->quit_requested = 1u;
    return -99;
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
    (void)win_handle; (void)uniforms; (void)instances; (void)instance_count;
    (void)lights; (void)light_count;
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->status = -99;
    }
    return -99;
}

void pora_vulkan_win_close(uint64_t win_handle) {
    (void)win_handle;
}

uint32_t pora_vulkan_win_backend_kind(uint64_t win_handle) {
    (void)win_handle;
    return PORA_VK_WIN_BACKEND_NONE;
}
