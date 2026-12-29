// Pora Engine — Wave 4 Vulkan 1.4 Native GPU-Driven Backend (`packages/pora_vulkan/linux/pora_vulkan.c`)
// Consumes Blood-generated `pora_abi_gen.h` (320B/64B/32B `_Static_assert`) and Slang-compiled
// SPIR-V 1.6 (`arena_pbr.spv`, `mega_geometry.spv`, `vsm_shadow.spv`, `radiance_cascades_gi.spv`,
// `post_agx_bloom.spv`) via Vulkan 1.3/1.4 Dynamic Rendering (Lavapipe-safe!), supporting:
//   - Unified GpuMeshPool (up to 64 meshes, 32B VertexGpu + MeshletClusterGpu)
//   - GPU `mega_cull_cs` + `vkCmdDrawIndexedIndirect`
//   - 2048x2048 D32F VSM Atlas + 1x1 fallback textures + uploaded SVT Atlas
//   - Full 9-binding Set 0 layout aligned 1:1 with `docs/WAVE4_ABI_CONTRACT.md`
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

#define PORA_VK_FLAG_MEGA_GEOM 1u
#define PORA_VK_FLAG_VSM       2u
#define PORA_VK_FLAG_RESTIR    4u
#define PORA_VK_FLAG_RC_GI_AO  8u
#define PORA_VK_FLAG_HDR_POST  16u
#define PORA_VK_FLAG_SVT_ATLAS 32u
#define PORA_VK_VSM_DIM        2048u
#define PORA_VK_RESTIR_COLS    120u
#define PORA_VK_RESTIR_ROWS    68u
#define PORA_VK_RESTIR_TILES   (PORA_VK_RESTIR_COLS * PORA_VK_RESTIR_ROWS)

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
} PoraVulkanRenderStats;

_Static_assert(sizeof(PoraVulkanRenderStats) == 64, "Vulkan RenderStats v4 ABI mismatch");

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

// Persistent host-staged GpuMeshPool & SVT Atlas uploaded via Blood FFI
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
} PoraVkHostSvt;

static PoraVkHostMeshPool g_vk_pool = {0};
static PoraVkHostSvt g_vk_svt = {0};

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
        && sizeof(PoraVulkanRenderStats) == 64) ? 0 : -1;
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
    if (mt == UINT32_MAX) { vkDestroyBuffer(dev, out->buf, NULL); return -2; }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = mt,
    };
    if (vkAllocateMemory(dev, &mai, NULL, &out->mem) != VK_SUCCESS) {
        vkDestroyBuffer(dev, out->buf, NULL);
        return -3;
    }
    vkBindBufferMemory(dev, out->buf, out->mem, 0);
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
    if (mt == UINT32_MAX) { vkDestroyImage(dev, out->img, NULL); return -2; }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = mt,
    };
    if (vkAllocateMemory(dev, &mai, NULL, &out->mem) != VK_SUCCESS) {
        vkDestroyImage(dev, out->img, NULL);
        return -3;
    }
    vkBindImageMemory(dev, out->img, out->mem, 0);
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
        return -4;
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

static void vk_sibling_spv_path(const char *spv_path, const char *filename, char *dst, size_t dst_cap) {
    const char *slash = strrchr(spv_path, '/');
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
    vkCreateShaderModule(dev, &smci, NULL, &sm);
    free(bytes);
    return sm;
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
    vkEnumeratePhysicalDevices(inst, &dev_count, NULL);
    if (dev_count > 0) {
        VkPhysicalDevice pd = VK_NULL_HANDLE;
        uint32_t one = 1;
        vkEnumeratePhysicalDevices(inst, &one, &pd);
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(pd, &props);
        out->available = 1;
        out->api_major = VK_API_VERSION_MAJOR(props.apiVersion);
        out->api_minor = VK_API_VERSION_MINOR(props.apiVersion);

        uint32_t ext_count = 0;
        vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_count, NULL);
        if (ext_count > 0 && ext_count < 4096) {
            VkExtensionProperties exts[512];
            uint32_t cap = ext_count > 512 ? 512 : ext_count;
            vkEnumerateDeviceExtensionProperties(pd, NULL, &cap, exts);
            for (uint32_t i = 0; i < cap; i++) {
                if (strcmp(exts[i].extensionName, "VK_EXT_mesh_shader") == 0) out->has_mesh_shader = 1;
                if (strcmp(exts[i].extensionName, "VK_KHR_ray_tracing_pipeline") == 0) out->has_ray_tracing = 1;
                if (strcmp(exts[i].extensionName, "VK_KHR_cooperative_matrix") == 0) out->has_cooperative_matrix = 1;
                if (strcmp(exts[i].extensionName, "VK_EXT_graphics_pipeline_library") == 0) out->has_gpl_zero_stutter = 1;
                if (strcmp(exts[i].extensionName, "VK_EXT_present_timing") == 0) out->has_present_timing_vrr = 1;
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
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) return -11;

    uint32_t dev_count = 0;
    vkEnumeratePhysicalDevices(inst, &dev_count, NULL);
    if (dev_count == 0) { vkDestroyInstance(inst, NULL); return -12; }
    VkPhysicalDevice pds[16];
    uint32_t pick_cap = dev_count > 16 ? 16 : dev_count;
    vkEnumeratePhysicalDevices(inst, &pick_cap, pds);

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
    if (gfx_q == UINT32_MAX) { vkDestroyInstance(inst, NULL); return -13; }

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
    VkDevice dev = VK_NULL_HANDLE;
    if (vkCreateDevice(pd, &dci, NULL, &dev) != VK_SUCCESS) {
        vkDestroyInstance(inst, NULL);
        return -14;
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, gfx_q, 0, &queue);

    VkPipelineCacheCreateInfo pcci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
    VkPipelineCache pcache = VK_NULL_HANDLE;
    vkCreatePipelineCache(dev, &pcci, NULL, &pcache);

    // Load primary SPIR-V 1.6 module + optional Wave 4 sibling modules (VSM, Mega Geometry)
    VkShaderModule sm_pbr = vk_load_spv_module(dev, spv_path);
    if (!sm_pbr) {
        vkDestroyPipelineCache(dev, pcache, NULL);
        vkDestroyDevice(dev, NULL);
        vkDestroyInstance(inst, NULL);
        return -15;
    }
    char sib_path[512];
    vk_sibling_spv_path(spv_path, "vsm_shadow.spv", sib_path, sizeof(sib_path));
    VkShaderModule sm_vsm = vk_load_spv_module(dev, sib_path);
    vk_sibling_spv_path(spv_path, "mega_geometry.spv", sib_path, sizeof(sib_path));
    VkShaderModule sm_mega = vk_load_spv_module(dev, sib_path);

    // Build active geometry pool (uploaded GpuMeshPool up to 64 meshes, else built-in 6-mesh pool)
    PoraGeomData builtin_geom;
    pora_geom_build(&builtin_geom);
    const int use_pool = (g_vk_pool.mesh_count > 0u && g_vk_pool.verts && g_vk_pool.indices);
    const uint32_t mesh_count = use_pool ? g_vk_pool.mesh_count : PORA_MESH_COUNT;
    const VertexGpu *verts_ptr = use_pool ? g_vk_pool.verts : builtin_geom.verts;
    const size_t v_count = use_pool ? g_vk_pool.v_count : (size_t)builtin_geom.v_count;
    const uint32_t *idx_ptr = use_pool ? g_vk_pool.indices : builtin_geom.indices;
    const size_t i_count = use_pool ? g_vk_pool.i_count : (size_t)builtin_geom.i_count;
    const MeshletClusterGpu *cl_ptr = (use_pool && g_vk_pool.clusters) ? g_vk_pool.clusters : builtin_geom.clusters;
    const size_t c_count = (use_pool && g_vk_pool.clusters) ? g_vk_pool.c_count : (size_t)builtin_geom.c_count;
    const MeshDescriptorGpu *meshes_ptr = use_pool ? g_vk_pool.meshes : builtin_geom.meshes;

    // Bucket instances across up to 64 mesh slots
    size_t counts[PORA_MAX_MESH_SLOTS] = {0};
    for (size_t i = 0; i < instance_count; i++) {
        int mk = (int)lroundf(instances[i].scale_mesh[3]);
        if (mk < 0 || (uint32_t)mk >= mesh_count) mk = 0;
        counts[mk]++;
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

    uint32_t render_flags = 0u;
    if (sm_mega) render_flags |= PORA_VK_FLAG_MEGA_GEOM;
    if (sm_vsm) render_flags |= PORA_VK_FLAG_VSM;
    if (g_vk_svt.uploaded && g_vk_svt.atlas_rgba && g_vk_svt.ind_rgba) render_flags |= PORA_VK_FLAG_SVT_ATLAS;

    FrameUniforms u_gpu = *uniforms;
    u_gpu.svt_params[3] = (float)render_flags;
    u_gpu.viewport_counts[0] = (float)width;
    u_gpu.viewport_counts[1] = (float)height;
    u_gpu.reserved0[3] = (float)mesh_count;

    // Frozen 9-binding Descriptor Set Layout for Pass 3 (`arena_pbr.spv`, slots 0..8)
    VkDescriptorSetLayoutBinding pbr_bindings[9] = {
        { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 6, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 7, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 8, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 9,
        .pBindings = pbr_bindings,
    };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl);
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
    };
    VkPipelineLayout playout = VK_NULL_HANDLE;
    vkCreatePipelineLayout(dev, &plci, NULL, &playout);

    // Optional Pass 1 Mega Geometry Compute DSL (slots 0..9)
    VkDescriptorSetLayout mega_dsl = VK_NULL_HANDLE;
    VkPipelineLayout mega_playout = VK_NULL_HANDLE;
    VkPipeline mega_cull_pso = VK_NULL_HANDLE;
    if (sm_mega) {
        VkDescriptorSetLayoutBinding mb[10] = {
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
        VkDescriptorSetLayoutCreateInfo mdci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 10, .pBindings = mb };
        vkCreateDescriptorSetLayout(dev, &mdci, NULL, &mega_dsl);
        VkPipelineLayoutCreateInfo mplci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &mega_dsl };
        vkCreatePipelineLayout(dev, &mplci, NULL, &mega_playout);
        VkComputePipelineCreateInfo cpci_m = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm_mega, .pName = "mega_cull_cs" },
            .layout = mega_playout,
        };
        vkCreateComputePipelines(dev, pcache, 1, &cpci_m, NULL, &mega_cull_pso);
    }

    // Optional Pass 2 VSM 2048x2048 D32F Graphics Pipeline
    VkDescriptorSetLayout vsm_dsl = VK_NULL_HANDLE;
    VkPipelineLayout vsm_playout = VK_NULL_HANDLE;
    VkPipeline vsm_pso = VK_NULL_HANDLE;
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
    VkPipelineInputAssemblyStateCreateInfo ia_st = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    if (sm_vsm) {
        VkDescriptorSetLayoutBinding vb[2] = {
            { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT },
            { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT },
        };
        VkDescriptorSetLayoutCreateInfo vdci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = vb };
        vkCreateDescriptorSetLayout(dev, &vdci, NULL, &vsm_dsl);
        VkPipelineLayoutCreateInfo vplci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &vsm_dsl };
        vkCreatePipelineLayout(dev, &vplci, NULL, &vsm_playout);

        VkFormat vsm_dfmt = VK_FORMAT_D32_SFLOAT;
        VkPipelineRenderingCreateInfo vprci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .depthAttachmentFormat = vsm_dfmt };
        VkViewport vvp = { 0.0f, (float)PORA_VK_VSM_DIM, (float)PORA_VK_VSM_DIM, -(float)PORA_VK_VSM_DIM, 0.0f, 1.0f };
        VkRect2D vsc = { {0, 0}, {PORA_VK_VSM_DIM, PORA_VK_VSM_DIM} };
        VkPipelineViewportStateCreateInfo vvs = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &vvp, .scissorCount = 1, .pScissors = &vsc };
        VkPipelineRasterizationStateCreateInfo vrs = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_BACK_BIT, .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
            .depthBiasEnable = VK_TRUE, .depthBiasConstantFactor = 1.25f, .depthBiasSlopeFactor = 1.75f, .lineWidth = 1.0f,
        };
        VkPipelineMultisampleStateCreateInfo vms = { .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
        VkPipelineDepthStencilStateCreateInfo vds = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE, .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
        };
        VkPipelineShaderStageCreateInfo vst = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = sm_vsm, .pName = "vsm_depth_vs" };
        VkGraphicsPipelineCreateInfo vgpci = {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &vprci,
            .stageCount = 1, .pStages = &vst, .pVertexInputState = &mesh_vi, .pInputAssemblyState = &ia_st,
            .pViewportState = &vvs, .pRasterizationState = &vrs, .pMultisampleState = &vms, .pDepthStencilState = &vds,
            .layout = vsm_playout,
        };
        vkCreateGraphicsPipelines(dev, pcache, 1, &vgpci, NULL, &vsm_pso);
    }

    // Build Dynamic Rendering PSOs (4x MSAA, RGBA8_UNORM + D32_SFLOAT)
    VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkFormat depth_fmt = VK_FORMAT_D32_SFLOAT;
    VkPipelineRenderingCreateInfo prci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1, .pColorAttachmentFormats = &color_fmt, .depthAttachmentFormat = depth_fmt,
    };
    VkViewport vp = { 0.0f, (float)height, (float)width, -(float)height, 0.0f, 1.0f };
    VkRect2D scissor = { {0, 0}, {width, height} };
    VkPipelineViewportStateCreateInfo vp_st = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &scissor,
    };
    VkPipelineMultisampleStateCreateInfo ms_st = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_4_BIT,
    };
    VkPipelineColorBlendAttachmentState cb_att = {
        .blendEnable = VK_FALSE,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    VkPipelineColorBlendStateCreateInfo cb_st = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &cb_att,
    };

    VkPipelineShaderStageCreateInfo sky_stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = sm_pbr, .pName = "sky_vs" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = sm_pbr, .pName = "sky_fs" },
    };
    VkPipelineVertexInputStateCreateInfo empty_vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    VkPipelineRasterizationStateCreateInfo sky_rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f,
    };
    VkPipelineDepthStencilStateCreateInfo sky_ds = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_FALSE, .depthWriteEnable = VK_FALSE, .depthCompareOp = VK_COMPARE_OP_ALWAYS,
    };
    VkGraphicsPipelineCreateInfo sky_pci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &prci,
        .stageCount = 2, .pStages = sky_stages, .pVertexInputState = &empty_vi, .pInputAssemblyState = &ia_st,
        .pViewportState = &vp_st, .pRasterizationState = &sky_rs, .pMultisampleState = &ms_st,
        .pDepthStencilState = &sky_ds, .pColorBlendState = &cb_st, .layout = playout,
    };
    VkPipeline sky_pso = VK_NULL_HANDLE;
    vkCreateGraphicsPipelines(dev, pcache, 1, &sky_pci, NULL, &sky_pso);

    VkPipelineShaderStageCreateInfo mesh_stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = sm_pbr, .pName = "arena_vs" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = sm_pbr, .pName = "arena_fs" },
    };
    VkPipelineRasterizationStateCreateInfo mesh_rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_BACK_BIT, .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f,
    };
    VkPipelineDepthStencilStateCreateInfo mesh_ds = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE, .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
    };
    VkGraphicsPipelineCreateInfo mesh_pci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &prci,
        .stageCount = 2, .pStages = mesh_stages, .pVertexInputState = &mesh_vi, .pInputAssemblyState = &ia_st,
        .pViewportState = &vp_st, .pRasterizationState = &mesh_rs, .pMultisampleState = &ms_st,
        .pDepthStencilState = &mesh_ds, .pColorBlendState = &cb_st, .layout = playout,
    };
    VkPipeline mesh_pso = VK_NULL_HANDLE;
    vkCreateGraphicsPipelines(dev, pcache, 1, &mesh_pci, NULL, &mesh_pso);

    VkMemoryPropertyFlags host_vis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkBufAlloc vbuf = {0}, ibuf = {0}, ubuf = {0}, inst_buf = {0}, light_buf = {0}, readback_buf = {0};
    VkBufAlloc indirect_buf = {0}, cluster_buf = {0}, cull_ubuf = {0}, hiz_buf = {0}, out_cmds_buf = {0}, counter_buf = {0}, restir_buf = {0};
    vk_create_buffer(dev, &mem_props, v_count * sizeof(VertexGpu), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, host_vis, &vbuf);
    vk_create_buffer(dev, &mem_props, i_count * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, host_vis, &ibuf);
    vk_create_buffer(dev, &mem_props, sizeof(FrameUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_vis, &ubuf);
    vk_create_buffer(dev, &mem_props, total_inst_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &inst_buf);
    vk_create_buffer(dev, &mem_props, (light_count > 0 ? light_count : 1u) * sizeof(PointLightGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &light_buf);
    vk_create_buffer(dev, &mem_props, (VkDeviceSize)width * (VkDeviceSize)height * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_vis, &readback_buf);
    vk_create_buffer(dev, &mem_props, (VkDeviceSize)mesh_count * sizeof(VkDrawIndexedIndirectCommand), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &indirect_buf);
    vk_create_buffer(dev, &mem_props, (c_count > 0 ? c_count : 1u) * sizeof(MeshletClusterGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &cluster_buf);
    vk_create_buffer(dev, &mem_props, sizeof(PoraVkMegaCullUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_vis, &cull_ubuf);
    vk_create_buffer(dev, &mem_props, PORA_VK_RESTIR_TILES * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &hiz_buf);
    vk_create_buffer(dev, &mem_props, (c_count > 0 ? c_count : 1u) * sizeof(PoraVkIndirectClusterCmd), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &out_cmds_buf);
    vk_create_buffer(dev, &mem_props, 64u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &counter_buf);
    vk_create_buffer(dev, &mem_props, PORA_VK_RESTIR_TILES * sizeof(PoraVkLightReservoirGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_vis, &restir_buf);

    void *mapped = NULL;
    vkMapMemory(dev, vbuf.mem, 0, vbuf.size, 0, &mapped); memcpy(mapped, verts_ptr, v_count * sizeof(VertexGpu)); vkUnmapMemory(dev, vbuf.mem);
    vkMapMemory(dev, ibuf.mem, 0, ibuf.size, 0, &mapped); memcpy(mapped, idx_ptr, i_count * sizeof(uint32_t)); vkUnmapMemory(dev, ibuf.mem);
    vkMapMemory(dev, ubuf.mem, 0, sizeof(FrameUniforms), 0, &mapped); memcpy(mapped, &u_gpu, sizeof(FrameUniforms)); vkUnmapMemory(dev, ubuf.mem);
    vkMapMemory(dev, inst_buf.mem, 0, total_inst_bytes, 0, &mapped);
    memset(mapped, 0, (size_t)total_inst_bytes);
    size_t written[PORA_MAX_MESH_SLOTS] = {0};
    for (size_t i = 0; i < instance_count; i++) {
        int mk = (int)lroundf(instances[i].scale_mesh[3]);
        if (mk < 0 || (uint32_t)mk >= mesh_count) mk = 0;
        DrawInstance *dst = (DrawInstance *)((uint8_t *)mapped + bucket_offsets[mk]);
        dst[written[mk]++] = instances[i];
    }
    vkUnmapMemory(dev, inst_buf.mem);
    vkMapMemory(dev, light_buf.mem, 0, light_buf.size, 0, &mapped);
    if (light_count > 0 && lights) memcpy(mapped, lights, light_count * sizeof(PointLightGpu));
    else memset(mapped, 0, (size_t)light_buf.size);
    vkUnmapMemory(dev, light_buf.mem);
    vkMapMemory(dev, indirect_buf.mem, 0, indirect_buf.size, 0, &mapped);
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
    vkMapMemory(dev, cluster_buf.mem, 0, cluster_buf.size, 0, &mapped);
    if (c_count > 0 && cl_ptr) memcpy(mapped, cl_ptr, c_count * sizeof(MeshletClusterGpu));
    else memset(mapped, 0, (size_t)cluster_buf.size);
    vkUnmapMemory(dev, cluster_buf.mem);
    vkMapMemory(dev, cull_ubuf.mem, 0, sizeof(PoraVkMegaCullUniforms), 0, &mapped);
    PoraVkMegaCullUniforms cu = {
        .cam_pos_proj_scale = { u_gpu.camera_pos_time[0], u_gpu.camera_pos_time[1], u_gpu.camera_pos_time[2], (float)height * 0.85f },
        .error_thresh_counts = { 1.0f, (float)c_count, (float)(c_count > 0 ? c_count : 1u), 0.0f },
        .hiz_dims_cloth = { (float)PORA_VK_RESTIR_COLS, (float)PORA_VK_RESTIR_ROWS, 0.0f, 1.0f / 60.0f },
        .world_offset_inst = { 0.0f, 0.0f, 0.0f, 0.0f },
    };
    memcpy(mapped, &cu, sizeof(cu));
    vkUnmapMemory(dev, cull_ubuf.mem);
    vkMapMemory(dev, hiz_buf.mem, 0, hiz_buf.size, 0, &mapped);
    float *hf = (float *)mapped;
    for (uint32_t i = 0; i < PORA_VK_RESTIR_TILES; i++) hf[i] = 1.0f;
    vkUnmapMemory(dev, hiz_buf.mem);
    vkMapMemory(dev, counter_buf.mem, 0, 64u, 0, &mapped); memset(mapped, 0, 64u); vkUnmapMemory(dev, counter_buf.mem);
    vkMapMemory(dev, restir_buf.mem, 0, restir_buf.size, 0, &mapped); memset(mapped, 0, (size_t)restir_buf.size); vkUnmapMemory(dev, restir_buf.mem);

    // Textures: 4x MSAA color, 1x resolve color, 4x MSAA depth, 2048^2 VSM depth, 1x1 fallback, plus uploaded SVT atlas/indirection
    VkImgAlloc msaa_img = {0}, res_img = {0}, depth_img = {0}, vsm_img = {0}, fallback_img = {0};
    VkImgAlloc svt_atlas_img = {0}, svt_ind_img = {0};
    VkBufAlloc svt_atlas_stg = {0}, svt_ind_stg = {0};
    const int has_svt = (g_vk_svt.uploaded && g_vk_svt.atlas_rgba && g_vk_svt.ind_rgba && g_vk_svt.atlas_w > 0u && g_vk_svt.ind_w > 0u);
    vk_create_image(dev, &mem_props, width, height, color_fmt, VK_SAMPLE_COUNT_4_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &msaa_img);
    vk_create_image(dev, &mem_props, width, height, color_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &res_img);
    vk_create_image(dev, &mem_props, width, height, depth_fmt, VK_SAMPLE_COUNT_4_BIT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, &depth_img);
    vk_create_image(dev, &mem_props, PORA_VK_VSM_DIM, PORA_VK_VSM_DIM, depth_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, &vsm_img);
    vk_create_image(dev, &mem_props, 1u, 1u, color_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &fallback_img);
    if (has_svt) {
        size_t ab = (size_t)g_vk_svt.atlas_w * (size_t)g_vk_svt.atlas_h * 4u;
        size_t ib = (size_t)g_vk_svt.ind_w * (size_t)g_vk_svt.ind_h * 4u;
        vk_create_image(dev, &mem_props, g_vk_svt.atlas_w, g_vk_svt.atlas_h, color_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &svt_atlas_img);
        vk_create_image(dev, &mem_props, g_vk_svt.ind_w, g_vk_svt.ind_h, color_fmt, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &svt_ind_img);
        vk_create_buffer(dev, &mem_props, ab, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_vis, &svt_atlas_stg);
        vk_create_buffer(dev, &mem_props, ib, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_vis, &svt_ind_stg);
        vkMapMemory(dev, svt_atlas_stg.mem, 0, ab, 0, &mapped); memcpy(mapped, g_vk_svt.atlas_rgba, ab); vkUnmapMemory(dev, svt_atlas_stg.mem);
        vkMapMemory(dev, svt_ind_stg.mem, 0, ib, 0, &mapped); memcpy(mapped, g_vk_svt.ind_rgba, ib); vkUnmapMemory(dev, svt_ind_stg.mem);
    }

    VkSamplerCreateInfo sci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    };
    VkSampler linear_sampler = VK_NULL_HANDLE;
    vkCreateSampler(dev, &sci, NULL, &linear_sampler);

    // Descriptor pool + per-mesh descriptor sets (up to 64 meshes + VSM + MegaCull)
    uint32_t max_sets = mesh_count * 2u + 2u;
    VkDescriptorPoolSize pool_sizes[4] = {
        { .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = max_sets * 2u },
        { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = max_sets * 8u },
        { .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .descriptorCount = max_sets * 4u },
        { .type = VK_DESCRIPTOR_TYPE_SAMPLER,        .descriptorCount = max_sets },
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = max_sets, .poolSizeCount = 4, .pPoolSizes = pool_sizes,
    };
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    vkCreateDescriptorPool(dev, &dpci, NULL, &dpool);

    VkDescriptorSetLayout dsls[PORA_MAX_MESH_SLOTS];
    VkDescriptorSet dsets[PORA_MAX_MESH_SLOTS];
    for (uint32_t m = 0; m < mesh_count; m++) dsls[m] = dsl;
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool, .descriptorSetCount = mesh_count, .pSetLayouts = dsls,
    };
    vkAllocateDescriptorSets(dev, &dsai, dsets);

    VkDescriptorImageInfo vsm_ii = { .imageView = vsm_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo smp_ii = { .sampler = linear_sampler };
    VkDescriptorImageInfo fb_ii  = { .imageView = fallback_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo svt_a_ii = { .imageView = has_svt ? svt_atlas_img.view : fallback_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo svt_i_ii = { .imageView = has_svt ? svt_ind_img.view : fallback_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    for (uint32_t m = 0; m < mesh_count; m++) {
        VkDescriptorBufferInfo u_bi = { .buffer = ubuf.buf, .offset = 0, .range = sizeof(FrameUniforms) };
        VkDescriptorBufferInfo i_bi = { .buffer = inst_buf.buf, .offset = bucket_offsets[m], .range = (counts[m] > 0 ? counts[m] : 1u) * sizeof(DrawInstance) };
        VkDescriptorBufferInfo l_bi = { .buffer = light_buf.buf, .offset = 0, .range = (light_count > 0 ? light_count : 1u) * sizeof(PointLightGpu) };
        VkDescriptorBufferInfo r_bi = { .buffer = restir_buf.buf, .offset = 0, .range = restir_buf.size };
        VkWriteDescriptorSet wds[9] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &i_bi },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &l_bi },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &vsm_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,        .pImageInfo  = &smp_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &fb_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &svt_a_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  .pImageInfo  = &svt_i_ii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[m], .dstBinding = 8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &r_bi },
        };
        vkUpdateDescriptorSets(dev, 9, wds, 0, NULL);
    }

    VkDescriptorSet vsm_dsets[PORA_MAX_MESH_SLOTS];
    memset(vsm_dsets, 0, sizeof(vsm_dsets));
    if (vsm_pso) {
        VkDescriptorSetLayout vdsls[PORA_MAX_MESH_SLOTS];
        for (uint32_t m = 0; m < mesh_count; m++) vdsls[m] = vsm_dsl;
        VkDescriptorSetAllocateInfo vdsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = mesh_count, .pSetLayouts = vdsls };
        vkAllocateDescriptorSets(dev, &vdsai, vsm_dsets);
        for (uint32_t m = 0; m < mesh_count; m++) {
            VkDescriptorBufferInfo u_bi = { .buffer = ubuf.buf, .offset = 0, .range = sizeof(FrameUniforms) };
            VkDescriptorBufferInfo i_bi = { .buffer = inst_buf.buf, .offset = bucket_offsets[m], .range = (counts[m] > 0 ? counts[m] : 1u) * sizeof(DrawInstance) };
            VkWriteDescriptorSet vw[2] = {
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = vsm_dsets[m], .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &u_bi },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = vsm_dsets[m], .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &i_bi },
            };
            vkUpdateDescriptorSets(dev, 2, vw, 0, NULL);
        }
    }

    VkDescriptorSet mega_dset = VK_NULL_HANDLE;
    if (mega_cull_pso) {
        VkDescriptorSetAllocateInfo mdsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &mega_dsl };
        vkAllocateDescriptorSets(dev, &mdsai, &mega_dset);
        VkDescriptorBufferInfo b0 = { ubuf.buf, 0, sizeof(FrameUniforms) };
        VkDescriptorBufferInfo b1 = { cull_ubuf.buf, 0, sizeof(PoraVkMegaCullUniforms) };
        VkDescriptorBufferInfo b2 = { cluster_buf.buf, 0, cluster_buf.size };
        VkDescriptorBufferInfo b3 = { hiz_buf.buf, 0, hiz_buf.size };
        VkDescriptorBufferInfo b4 = { out_cmds_buf.buf, 0, out_cmds_buf.size };
        VkDescriptorBufferInfo b5 = { counter_buf.buf, 0, 64u };
        VkDescriptorBufferInfo b6 = { light_buf.buf, 0, light_buf.size };
        VkDescriptorBufferInfo b7 = { restir_buf.buf, 0, restir_buf.size };
        VkWriteDescriptorSet mw[10] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = mega_dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &b0 },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = mega_dset, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &b1 },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = mega_dset, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b2 },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = mega_dset, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b3 },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = mega_dset, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b4 },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = mega_dset, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b5 },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = mega_dset, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b6 },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = mega_dset, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b7 },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = mega_dset, .dstBinding = 8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b7 },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = mega_dset, .dstBinding = 9, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b5 },
        };
        vkUpdateDescriptorSets(dev, 10, mw, 0, NULL);
    }

    VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = gfx_q };
    VkCommandPool cpool = VK_NULL_HANDLE;
    vkCreateCommandPool(dev, &cpci, NULL, &cpool);
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(dev, &cbai, &cmd);

    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    vkBeginCommandBuffer(cmd, &bi);

    // Clear 1x1 fallback texture & transition to SHADER_READ_ONLY
    vk_transition_image(cmd, fallback_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkClearColorValue zero_col = { .float32 = {0.0f, 0.0f, 0.0f, 0.0f} };
    VkImageSubresourceRange csr = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    vkCmdClearColorImage(cmd, fallback_img.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero_col, 1, &csr);
    vk_transition_image(cmd, fallback_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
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

    // Pass 0: GPU Mega Geometry Cluster Culling (`mega_cull_cs`)
    if (mega_cull_pso && c_count > 0) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mega_cull_pso);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mega_playout, 0, 1, &mega_dset, 0, NULL);
        vkCmdDispatch(cmd, (uint32_t)((c_count + 63u) / 64u), 1, 1);
    }

    // Pass 1: 2048x2048 D32F VSM Shadow Atlas Depth Pass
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
            if (counts[m] == 0 || (!use_pool && m == 5u)) continue;
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vsm_playout, 0, 1, &vsm_dsets[m], 0, NULL);
            vkCmdDrawIndexedIndirect(cmd, indirect_buf.buf, (VkDeviceSize)m * sizeof(VkDrawIndexedIndirectCommand), 1, sizeof(VkDrawIndexedIndirectCommand));
        }
        vkCmdEndRendering(cmd);
    }
    vk_transition_image(cmd, vsm_img.img, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

    // Pass 2: Primary 4x MSAA PBR + VSM + AgX Pass via `vkCmdDrawIndexedIndirect`
    vk_transition_image(cmd, msaa_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
    vk_transition_image(cmd, res_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
    vk_transition_image(cmd, depth_img.img, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, 0, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);

    VkRenderingAttachmentInfo color_att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = msaa_img.view, .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT, .resolveImageView = res_img.view, .resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .clearValue = { .color = { .float32 = {0.02f, 0.03f, 0.06f, 1.0f} } },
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
        if (counts[m] == 0) continue;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, playout, 0, 1, &dsets[m], 0, NULL);
        vkCmdDrawIndexedIndirect(cmd, indirect_buf.buf, (VkDeviceSize)m * sizeof(VkDrawIndexedIndirectCommand), 1, sizeof(VkDrawIndexedIndirectCommand));
    }
    vkCmdEndRendering(cmd);

    vk_transition_image(cmd, res_img.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy copy = {
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .imageExtent = { width, height, 1 },
    };
    vkCmdCopyImageToBuffer(cmd, res_img.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback_buf.buf, 1, &copy);
    vkEndCommandBuffer(cmd);

    uint64_t t_gpu0 = vk_now_us();
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue);
    uint64_t gpu_us = vk_now_us() - t_gpu0;

    uint32_t cl_drawn = 0u, cl_culled = 0u;
    vkMapMemory(dev, counter_buf.mem, 0, 64u, 0, &mapped);
    cl_drawn = ((const uint32_t *)mapped)[0];
    cl_culled = ((const uint32_t *)mapped)[1];
    vkUnmapMemory(dev, counter_buf.mem);

    vkMapMemory(dev, readback_buf.mem, 0, readback_buf.size, 0, &mapped);
    int png_rc = pora_write_rgba_png((const uint8_t *)mapped, width, height, out_path);
    vkUnmapMemory(dev, readback_buf.mem);

    pora_geom_free(&builtin_geom);
    vkDestroyCommandPool(dev, cpool, NULL);
    vkDestroySampler(dev, linear_sampler, NULL);
    if (has_svt) {
        vk_destroy_image(dev, &svt_ind_img);
        vk_destroy_image(dev, &svt_atlas_img);
        vk_destroy_buffer(dev, &svt_ind_stg);
        vk_destroy_buffer(dev, &svt_atlas_stg);
    }
    vk_destroy_image(dev, &fallback_img);
    vk_destroy_image(dev, &vsm_img);
    vk_destroy_image(dev, &depth_img);
    vk_destroy_image(dev, &res_img);
    vk_destroy_image(dev, &msaa_img);
    vkDestroyDescriptorPool(dev, dpool, NULL);
    vk_destroy_buffer(dev, &restir_buf);
    vk_destroy_buffer(dev, &counter_buf);
    vk_destroy_buffer(dev, &out_cmds_buf);
    vk_destroy_buffer(dev, &hiz_buf);
    vk_destroy_buffer(dev, &cull_ubuf);
    vk_destroy_buffer(dev, &cluster_buf);
    vk_destroy_buffer(dev, &indirect_buf);
    vk_destroy_buffer(dev, &readback_buf);
    vk_destroy_buffer(dev, &light_buf);
    vk_destroy_buffer(dev, &inst_buf);
    vk_destroy_buffer(dev, &ubuf);
    vk_destroy_buffer(dev, &ibuf);
    vk_destroy_buffer(dev, &vbuf);
    if (mega_cull_pso) vkDestroyPipeline(dev, mega_cull_pso, NULL);
    if (mega_playout) vkDestroyPipelineLayout(dev, mega_playout, NULL);
    if (mega_dsl) vkDestroyDescriptorSetLayout(dev, mega_dsl, NULL);
    if (vsm_pso) vkDestroyPipeline(dev, vsm_pso, NULL);
    if (vsm_playout) vkDestroyPipelineLayout(dev, vsm_playout, NULL);
    if (vsm_dsl) vkDestroyDescriptorSetLayout(dev, vsm_dsl, NULL);
    vkDestroyPipeline(dev, mesh_pso, NULL);
    vkDestroyPipeline(dev, sky_pso, NULL);
    vkDestroyPipelineLayout(dev, playout, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    if (sm_mega) vkDestroyShaderModule(dev, sm_mega, NULL);
    if (sm_vsm) vkDestroyShaderModule(dev, sm_vsm, NULL);
    vkDestroyShaderModule(dev, sm_pbr, NULL);
    vkDestroyPipelineCache(dev, pcache, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);

    uint64_t cpu_us = vk_now_us() - t_cpu_start;
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->gpu_time_us = gpu_us;
        out_stats->cpu_time_us = cpu_us;
        out_stats->instances_drawn = (uint32_t)instance_count;
        out_stats->lights_active = (uint32_t)light_count;
        out_stats->width = width;
        out_stats->height = height;
        out_stats->status = png_rc;
        out_stats->clusters_drawn = cl_drawn;
        out_stats->clusters_culled = cl_culled;
        out_stats->vram_used_kb = (uint32_t)(((uint64_t)PORA_VK_VSM_DIM * PORA_VK_VSM_DIM * 4ull + (uint64_t)width * height * 24ull) / 1024ull);
        out_stats->svt_resident_pages = g_vk_svt.resident_pages;
        out_stats->render_flags = render_flags;
    }
    return png_rc;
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
