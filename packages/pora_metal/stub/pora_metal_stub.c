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
