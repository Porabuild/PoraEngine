#ifndef PORA_METAL_H
#define PORA_METAL_H

#include <stddef.h>
#include <stdint.h>

typedef float pora_f32x4 __attribute__((ext_vector_type(4)));

typedef struct {
    pora_f32x4 vp_col0;
    pora_f32x4 vp_col1;
    pora_f32x4 vp_col2;
    pora_f32x4 vp_col3;
    pora_f32x4 camera_pos_time;
    pora_f32x4 sun_dir_intensity;
    pora_f32x4 sun_color_ambient;
    pora_f32x4 sky_zenith_fog;
    pora_f32x4 sky_horizon_exp;
    pora_f32x4 ground_color_mode;
    pora_f32x4 viewport_counts;
    pora_f32x4 player_pos_aura;
} PoraFrameUniforms;

typedef struct {
    pora_f32x4 pos_yaw;
    pora_f32x4 scale_mesh;
    pora_f32x4 albedo_rough;
    pora_f32x4 metal_emit_flash;
} PoraDrawInstance;

typedef struct {
    pora_f32x4 pos_radius;
    pora_f32x4 color_intensity;
} PoraPointLightGpu;

typedef struct {
    uint64_t gpu_time_us;
    uint64_t cpu_time_us;
    uint32_t instances_drawn;
    uint32_t lights_active;
    uint32_t width;
    uint32_t height;
    int32_t status;
    int32_t pad0;
} PoraRenderStats;

_Static_assert(sizeof(PoraFrameUniforms) == 192, "FrameUniforms size must match Blood 192B ABI");
_Static_assert(sizeof(PoraDrawInstance) == 64, "DrawInstance size must match Blood 64B ABI");
_Static_assert(sizeof(PoraPointLightGpu) == 32, "PointLightGpu size must match Blood 32B ABI");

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
);

uint64_t pora_metal_device_name(uint8_t *dst, size_t dst_len);

typedef struct {
    float move_x;
    float move_z;
    uint32_t dash;
    uint32_t diag_mode;
    uint32_t reload_requested;
    uint32_t quit_requested;
    uint32_t width;
    uint32_t height;
} PoraWindowInput;

uint64_t pora_metal_win_open(uint32_t width, uint32_t height, const char *title, uint32_t activate_app);
int32_t pora_metal_win_poll(uint64_t win_handle, PoraWindowInput *out_input);
int32_t pora_metal_win_present(
    uint64_t win_handle,
    const PoraFrameUniforms *uniforms,
    const PoraDrawInstance *instances,
    size_t instance_count,
    const PoraPointLightGpu *lights,
    size_t light_count,
    PoraRenderStats *out_stats
);
void pora_metal_win_close(uint64_t win_handle);

#endif
