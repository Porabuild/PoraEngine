#include <metal_stdlib>
using namespace metal;

struct FrameUniforms {
    float4 vp_col0;
    float4 vp_col1;
    float4 vp_col2;
    float4 vp_col3;
    float4 camera_pos_time;
    float4 sun_dir_intensity;
    float4 sun_color_ambient;
    float4 sky_zenith_fog;
    float4 sky_horizon_exp;
    float4 ground_color_mode;
    float4 viewport_counts;
    float4 player_pos_aura;
};
static_assert(sizeof(FrameUniforms) == 192, "FrameUniforms: size");
static_assert(alignof(FrameUniforms) == 16, "FrameUniforms: align");
static_assert(__builtin_offsetof(FrameUniforms, vp_col0) == 0, "FrameUniforms.vp_col0: offset");
static_assert(__builtin_offsetof(FrameUniforms, vp_col1) == 16, "FrameUniforms.vp_col1: offset");
static_assert(__builtin_offsetof(FrameUniforms, vp_col2) == 32, "FrameUniforms.vp_col2: offset");
static_assert(__builtin_offsetof(FrameUniforms, vp_col3) == 48, "FrameUniforms.vp_col3: offset");
static_assert(__builtin_offsetof(FrameUniforms, camera_pos_time) == 64, "FrameUniforms.camera_pos_time: offset");
static_assert(__builtin_offsetof(FrameUniforms, sun_dir_intensity) == 80, "FrameUniforms.sun_dir_intensity: offset");
static_assert(__builtin_offsetof(FrameUniforms, sun_color_ambient) == 96, "FrameUniforms.sun_color_ambient: offset");
static_assert(__builtin_offsetof(FrameUniforms, sky_zenith_fog) == 112, "FrameUniforms.sky_zenith_fog: offset");
static_assert(__builtin_offsetof(FrameUniforms, sky_horizon_exp) == 128, "FrameUniforms.sky_horizon_exp: offset");
static_assert(__builtin_offsetof(FrameUniforms, ground_color_mode) == 144, "FrameUniforms.ground_color_mode: offset");
static_assert(__builtin_offsetof(FrameUniforms, viewport_counts) == 160, "FrameUniforms.viewport_counts: offset");
static_assert(__builtin_offsetof(FrameUniforms, player_pos_aura) == 176, "FrameUniforms.player_pos_aura: offset");

struct DrawInstance {
    float4 pos_yaw;
    float4 scale_mesh;
    float4 albedo_rough;
    float4 metal_emit_flash;
};
static_assert(sizeof(DrawInstance) == 64, "DrawInstance: size");
static_assert(alignof(DrawInstance) == 16, "DrawInstance: align");
static_assert(__builtin_offsetof(DrawInstance, pos_yaw) == 0, "DrawInstance.pos_yaw: offset");
static_assert(__builtin_offsetof(DrawInstance, scale_mesh) == 16, "DrawInstance.scale_mesh: offset");
static_assert(__builtin_offsetof(DrawInstance, albedo_rough) == 32, "DrawInstance.albedo_rough: offset");
static_assert(__builtin_offsetof(DrawInstance, metal_emit_flash) == 48, "DrawInstance.metal_emit_flash: offset");

struct PointLightGpu {
    float4 pos_radius;
    float4 color_intensity;
};
static_assert(sizeof(PointLightGpu) == 32, "PointLightGpu: size");
static_assert(alignof(PointLightGpu) == 16, "PointLightGpu: align");
static_assert(__builtin_offsetof(PointLightGpu, pos_radius) == 0, "PointLightGpu.pos_radius: offset");
static_assert(__builtin_offsetof(PointLightGpu, color_intensity) == 16, "PointLightGpu.color_intensity: offset");

