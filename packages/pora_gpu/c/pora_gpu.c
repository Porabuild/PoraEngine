// New games draw through these functions on every system: Metal on a Mac, DirectX 12 on Windows. Both backends have the
// same functions with the same arguments, so this file only picks one. Linux has no window for new games yet.
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__APPLE__)
#define BACKEND(name) pora_metal_##name
#elif defined(_WIN32)
#define BACKEND(name) pora_dx12_game_##name
#endif

// Both backends begin their numbers with the time of the GPU
typedef struct { uint64_t gpu_us, rest[31]; } Stats;

#ifdef BACKEND
#define FORWARD(type, name, params, args, none) \
    type BACKEND(name) params; \
    type pora_gpu_##name params { return BACKEND(name) args; }
#define FORWARD_VOID(name, params, args) \
    void BACKEND(name) params; \
    void pora_gpu_##name params { BACKEND(name) args; }
#else
#define FORWARD(type, name, params, args, none) type pora_gpu_##name params { return none; }
#define FORWARD_VOID(name, params, args) void pora_gpu_##name params {}
#endif

FORWARD(int32_t, upload_mesh_pool,
    (const void *vertices, size_t vertex_count, const uint32_t *indices, size_t index_count, const void *clusters, size_t cluster_count, const void *meshes, size_t mesh_count),
    (vertices, vertex_count, indices, index_count, clusters, cluster_count, meshes, mesh_count), -99)
FORWARD(int32_t, upload_ray_meshes, (const uint32_t *meshes, size_t count), (meshes, count), -99)
FORWARD(int32_t, upload_skin_weights, (const void *weights, size_t count), (weights, count), -99)
FORWARD(int32_t, upload_bone_palettes, (const void *bones, size_t count), (bones, count), -99)
FORWARD(int32_t, set_flat_layer, (const void *quads, size_t quad_count, const uint32_t *art, size_t art_count), (quads, quad_count, art, art_count), -99)
FORWARD(int32_t, set_lamp_shadows, (const void *draws, size_t draw_count, const void *instances, size_t instance_count), (draws, draw_count, instances, instance_count), -99)
FORWARD(int32_t, can_trace, (void), (), 0)
FORWARD(uint64_t, device_name, (uint8_t *dst, size_t len), (dst, len), 0)
FORWARD(uint64_t, win_open, (uint32_t width, uint32_t height, const char *title, uint32_t activate, uint32_t present), (width, height, title, activate, present), 0)
FORWARD(int32_t, win_poll, (uint64_t window, void *input), (window, input), -99)
FORWARD_VOID(win_capture_pointer, (uint64_t window, uint32_t capture), (window, capture))
FORWARD_VOID(win_close, (uint64_t window), (window))

int32_t pora_gpu_use_metalfx(void) {
#if defined(__APPLE__)
    int32_t pora_metal_use_metalfx(void);
    return pora_metal_use_metalfx();
#else
    return 0;
#endif
}

#ifdef BACKEND
int32_t BACKEND(render_png)(const void *uniforms, const void *instances, size_t instance_count, const void *lights, size_t light_count, uint32_t width, uint32_t height, const char *path, void *stats);
int32_t BACKEND(win_present)(uint64_t window, const void *uniforms, const void *instances, size_t instance_count, const void *lights, size_t light_count, void *stats);
uint64_t BACKEND(last_error)(uint8_t *dst, size_t len);
#endif

int32_t pora_gpu_render_png(const void *uniforms, const void *instances, size_t instance_count, const void *lights, size_t light_count, uint32_t width, uint32_t height, const char *path, uint64_t *gpu_us) {
#ifdef BACKEND
    Stats s = {0};
    int32_t rc = BACKEND(render_png)(uniforms, instances, instance_count, lights, light_count, width, height, path, &s);
    *gpu_us = s.gpu_us;
    return rc;
#else
    return -99;
#endif
}

int32_t pora_gpu_win_present(uint64_t window, const void *uniforms, const void *instances, size_t instance_count, const void *lights, size_t light_count) {
#ifdef BACKEND
    Stats s = {0};
    return BACKEND(win_present)(window, uniforms, instances, instance_count, lights, light_count, &s);
#else
    return -99;
#endif
}

uint64_t pora_gpu_last_error(uint8_t *dst, size_t len) {
#ifdef BACKEND
    return BACKEND(last_error)(dst, len);
#else
    const char *why = "new games draw on a Mac and on Windows; on Linux they run, but have no picture yet";
    size_t n = strlen(why);
    if (dst && n <= len) memcpy(dst, why, n);
    return n;
#endif
}
