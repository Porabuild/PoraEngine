// Pora Engine — Vulkan 1.4 Native Backend Shim (packages/pora_vulkan/linux/pora_vulkan.c)
// Consumes Blood-generated `shaders/pora_abi_gen.h` directly for zero CPU-GPU struct drift.
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "pora_abi_gen.h"

_Static_assert(sizeof(FrameUniforms) == 192, "Vulkan FrameUniforms ABI mismatch");
_Static_assert(sizeof(DrawInstance) == 64, "Vulkan DrawInstance ABI mismatch");
_Static_assert(sizeof(PointLightGpu) == 32, "Vulkan PointLightGpu ABI mismatch");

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

#if defined(__linux__) && defined(__has_include)
#  if __has_include(<vulkan/vulkan.h>)
#    define PORA_HAS_VULKAN_HEADERS 1
#    include <vulkan/vulkan.h>
#  endif
#endif

#ifndef PORA_HAS_VULKAN_HEADERS
#  define PORA_HAS_VULKAN_HEADERS 0
#endif

int32_t pora_vulkan_abi_verify(void) {
    return (sizeof(FrameUniforms) == 192 && sizeof(DrawInstance) == 64 && sizeof(PointLightGpu) == 32) ? 0 : -1;
}

int32_t pora_vulkan_probe(PoraVulkanProbeInfo *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
#if PORA_HAS_VULKAN_HEADERS
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "PoraEngine",
        .applicationVersion = VK_MAKE_VERSION(0, 1, 0),
        .pEngineName = "PoraEngine",
        .engineVersion = VK_MAKE_VERSION(0, 1, 0),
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

uint64_t pora_vulkan_device_name(uint8_t *dst, size_t dst_len) {
    const char *msg = PORA_HAS_VULKAN_HEADERS ? "Vulkan 1.4 Native Linux" : "Vulkan shim (non-Linux host)";
    size_t len = strlen(msg);
    if (len > dst_len) len = dst_len;
    if (dst && len > 0) memcpy(dst, msg, len);
    return (uint64_t)len;
}
