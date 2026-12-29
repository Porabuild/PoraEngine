#ifndef PORA_GPU_ABI_H
#define PORA_GPU_ABI_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifndef blood_f32x4_defined
#define blood_f32x4_defined
#if defined(__clang__)
typedef float blood_f32x4 __attribute__((ext_vector_type(4)));
#elif defined(__GNUC__)
typedef float blood_f32x4 __attribute__((vector_size(16)));
#elif defined(_MSC_VER) && defined(_M_ARM64)
#include <arm_neon.h>
typedef __n128 blood_f32x4;
#else
#error "blood_f32x4 requires Clang, GCC, or MSVC ARM64 vector ABI support"
#endif
#endif
typedef struct FrameUniforms {
    blood_f32x4 vp_col0;
    blood_f32x4 vp_col1;
    blood_f32x4 vp_col2;
    blood_f32x4 vp_col3;
    blood_f32x4 camera_pos_time;
    blood_f32x4 sun_dir_intensity;
    blood_f32x4 sun_color_ambient;
    blood_f32x4 sky_zenith_fog;
    blood_f32x4 sky_horizon_exp;
    blood_f32x4 ground_color_mode;
    blood_f32x4 viewport_counts;
    blood_f32x4 player_pos_aura;
} FrameUniforms;
_Static_assert(sizeof(FrameUniforms) == 192, "FrameUniforms: size");
_Static_assert(_Alignof(FrameUniforms) == 16, "FrameUniforms: align");
_Static_assert(offsetof(FrameUniforms, vp_col0) == 0, "FrameUniforms.vp_col0: offset");
_Static_assert(offsetof(FrameUniforms, vp_col1) == 16, "FrameUniforms.vp_col1: offset");
_Static_assert(offsetof(FrameUniforms, vp_col2) == 32, "FrameUniforms.vp_col2: offset");
_Static_assert(offsetof(FrameUniforms, vp_col3) == 48, "FrameUniforms.vp_col3: offset");
_Static_assert(offsetof(FrameUniforms, camera_pos_time) == 64, "FrameUniforms.camera_pos_time: offset");
_Static_assert(offsetof(FrameUniforms, sun_dir_intensity) == 80, "FrameUniforms.sun_dir_intensity: offset");
_Static_assert(offsetof(FrameUniforms, sun_color_ambient) == 96, "FrameUniforms.sun_color_ambient: offset");
_Static_assert(offsetof(FrameUniforms, sky_zenith_fog) == 112, "FrameUniforms.sky_zenith_fog: offset");
_Static_assert(offsetof(FrameUniforms, sky_horizon_exp) == 128, "FrameUniforms.sky_horizon_exp: offset");
_Static_assert(offsetof(FrameUniforms, ground_color_mode) == 144, "FrameUniforms.ground_color_mode: offset");
_Static_assert(offsetof(FrameUniforms, viewport_counts) == 160, "FrameUniforms.viewport_counts: offset");
_Static_assert(offsetof(FrameUniforms, player_pos_aura) == 176, "FrameUniforms.player_pos_aura: offset");

typedef struct DrawInstance {
    blood_f32x4 pos_yaw;
    blood_f32x4 scale_mesh;
    blood_f32x4 albedo_rough;
    blood_f32x4 metal_emit_flash;
} DrawInstance;
_Static_assert(sizeof(DrawInstance) == 64, "DrawInstance: size");
_Static_assert(_Alignof(DrawInstance) == 16, "DrawInstance: align");
_Static_assert(offsetof(DrawInstance, pos_yaw) == 0, "DrawInstance.pos_yaw: offset");
_Static_assert(offsetof(DrawInstance, scale_mesh) == 16, "DrawInstance.scale_mesh: offset");
_Static_assert(offsetof(DrawInstance, albedo_rough) == 32, "DrawInstance.albedo_rough: offset");
_Static_assert(offsetof(DrawInstance, metal_emit_flash) == 48, "DrawInstance.metal_emit_flash: offset");

typedef struct PointLightGpu {
    blood_f32x4 pos_radius;
    blood_f32x4 color_intensity;
} PointLightGpu;
_Static_assert(sizeof(PointLightGpu) == 32, "PointLightGpu: size");
_Static_assert(_Alignof(PointLightGpu) == 16, "PointLightGpu: align");
_Static_assert(offsetof(PointLightGpu, pos_radius) == 0, "PointLightGpu.pos_radius: offset");
_Static_assert(offsetof(PointLightGpu, color_intensity) == 16, "PointLightGpu.color_intensity: offset");

#endif
