#include "pora_metal.h"
#include <string.h>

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
    (void)uniforms; (void)instances; (void)instance_count;
    (void)lights; (void)light_count; (void)width; (void)height; (void)out_path;
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->status = -99;
    }
    return -99;
}

uint64_t pora_metal_device_name(uint8_t *dst, size_t dst_len) {
    const char *msg = "Metal unavailable on this OS";
    size_t len = strlen(msg);
    if (len > dst_len) len = dst_len;
    if (dst && len > 0) memcpy(dst, msg, len);
    return (uint64_t)len;
}

uint64_t pora_metal_win_open(uint32_t width, uint32_t height, const char *title, uint32_t activate_app) {
    (void)width; (void)height; (void)title; (void)activate_app;
    return 0;
}

int32_t pora_metal_win_poll(uint64_t win_handle, PoraWindowInput *out_input) {
    (void)win_handle;
    if (out_input) {
        memset(out_input, 0, sizeof(*out_input));
        out_input->quit_requested = 1;
    }
    return -99;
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
    (void)win_handle; (void)uniforms; (void)instances; (void)instance_count;
    (void)lights; (void)light_count;
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->status = -99;
    }
    return -99;
}

void pora_metal_win_close(uint64_t win_handle) {
    (void)win_handle;
}
