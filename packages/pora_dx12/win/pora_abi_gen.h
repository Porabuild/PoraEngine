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
    blood_f32x4 sun_vp_col0;
    blood_f32x4 sun_vp_col1;
    blood_f32x4 sun_vp_col2;
    blood_f32x4 sun_vp_col3;
    blood_f32x4 camera_pos_time;
    blood_f32x4 sun_dir_intensity;
    blood_f32x4 sun_color_ambient;
    blood_f32x4 sky_zenith_fog;
    blood_f32x4 sky_horizon_exp;
    blood_f32x4 ground_color_mode;
    blood_f32x4 viewport_counts;
    blood_f32x4 player_pos_aura;
    blood_f32x4 post_params;
    blood_f32x4 gi_vsm_params;
    blood_f32x4 svt_params;
    blood_f32x4 reserved0;
} FrameUniforms;
_Static_assert(sizeof(FrameUniforms) == 320, "FrameUniforms: size");
_Static_assert(_Alignof(FrameUniforms) == 16, "FrameUniforms: align");
_Static_assert(offsetof(FrameUniforms, vp_col0) == 0, "FrameUniforms.vp_col0: offset");
_Static_assert(offsetof(FrameUniforms, vp_col1) == 16, "FrameUniforms.vp_col1: offset");
_Static_assert(offsetof(FrameUniforms, vp_col2) == 32, "FrameUniforms.vp_col2: offset");
_Static_assert(offsetof(FrameUniforms, vp_col3) == 48, "FrameUniforms.vp_col3: offset");
_Static_assert(offsetof(FrameUniforms, sun_vp_col0) == 64, "FrameUniforms.sun_vp_col0: offset");
_Static_assert(offsetof(FrameUniforms, sun_vp_col1) == 80, "FrameUniforms.sun_vp_col1: offset");
_Static_assert(offsetof(FrameUniforms, sun_vp_col2) == 96, "FrameUniforms.sun_vp_col2: offset");
_Static_assert(offsetof(FrameUniforms, sun_vp_col3) == 112, "FrameUniforms.sun_vp_col3: offset");
_Static_assert(offsetof(FrameUniforms, camera_pos_time) == 128, "FrameUniforms.camera_pos_time: offset");
_Static_assert(offsetof(FrameUniforms, sun_dir_intensity) == 144, "FrameUniforms.sun_dir_intensity: offset");
_Static_assert(offsetof(FrameUniforms, sun_color_ambient) == 160, "FrameUniforms.sun_color_ambient: offset");
_Static_assert(offsetof(FrameUniforms, sky_zenith_fog) == 176, "FrameUniforms.sky_zenith_fog: offset");
_Static_assert(offsetof(FrameUniforms, sky_horizon_exp) == 192, "FrameUniforms.sky_horizon_exp: offset");
_Static_assert(offsetof(FrameUniforms, ground_color_mode) == 208, "FrameUniforms.ground_color_mode: offset");
_Static_assert(offsetof(FrameUniforms, viewport_counts) == 224, "FrameUniforms.viewport_counts: offset");
_Static_assert(offsetof(FrameUniforms, player_pos_aura) == 240, "FrameUniforms.player_pos_aura: offset");
_Static_assert(offsetof(FrameUniforms, post_params) == 256, "FrameUniforms.post_params: offset");
_Static_assert(offsetof(FrameUniforms, gi_vsm_params) == 272, "FrameUniforms.gi_vsm_params: offset");
_Static_assert(offsetof(FrameUniforms, svt_params) == 288, "FrameUniforms.svt_params: offset");
_Static_assert(offsetof(FrameUniforms, reserved0) == 304, "FrameUniforms.reserved0: offset");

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

typedef struct VertexGpu {
    blood_f32x4 pos_u;
    blood_f32x4 norm_v;
} VertexGpu;
_Static_assert(sizeof(VertexGpu) == 32, "VertexGpu: size");
_Static_assert(_Alignof(VertexGpu) == 16, "VertexGpu: align");
_Static_assert(offsetof(VertexGpu, pos_u) == 0, "VertexGpu.pos_u: offset");
_Static_assert(offsetof(VertexGpu, norm_v) == 16, "VertexGpu.norm_v: offset");

typedef struct MeshDescriptorGpu {
    uint32_t first_vertex;
    uint32_t vertex_count;
    uint32_t first_index;
    uint32_t index_count;
    uint32_t first_cluster;
    uint32_t cluster_count;
    uint32_t material_flags;
    uint32_t pad0;
} MeshDescriptorGpu;
_Static_assert(sizeof(MeshDescriptorGpu) == 32, "MeshDescriptorGpu: size");
_Static_assert(_Alignof(MeshDescriptorGpu) == 4, "MeshDescriptorGpu: align");
_Static_assert(offsetof(MeshDescriptorGpu, first_vertex) == 0, "MeshDescriptorGpu.first_vertex: offset");
_Static_assert(offsetof(MeshDescriptorGpu, vertex_count) == 4, "MeshDescriptorGpu.vertex_count: offset");
_Static_assert(offsetof(MeshDescriptorGpu, first_index) == 8, "MeshDescriptorGpu.first_index: offset");
_Static_assert(offsetof(MeshDescriptorGpu, index_count) == 12, "MeshDescriptorGpu.index_count: offset");
_Static_assert(offsetof(MeshDescriptorGpu, first_cluster) == 16, "MeshDescriptorGpu.first_cluster: offset");
_Static_assert(offsetof(MeshDescriptorGpu, cluster_count) == 20, "MeshDescriptorGpu.cluster_count: offset");
_Static_assert(offsetof(MeshDescriptorGpu, material_flags) == 24, "MeshDescriptorGpu.material_flags: offset");
_Static_assert(offsetof(MeshDescriptorGpu, pad0) == 28, "MeshDescriptorGpu.pad0: offset");

typedef struct MeshletClusterGpu {
    blood_f32x4 bound_sphere;
    blood_f32x4 cone_axis_cutoff;
    blood_f32x4 lod_parent_sphere;
    blood_f32x4 index_lod_err;
} MeshletClusterGpu;
_Static_assert(sizeof(MeshletClusterGpu) == 64, "MeshletClusterGpu: size");
_Static_assert(_Alignof(MeshletClusterGpu) == 16, "MeshletClusterGpu: align");
_Static_assert(offsetof(MeshletClusterGpu, bound_sphere) == 0, "MeshletClusterGpu.bound_sphere: offset");
_Static_assert(offsetof(MeshletClusterGpu, cone_axis_cutoff) == 16, "MeshletClusterGpu.cone_axis_cutoff: offset");
_Static_assert(offsetof(MeshletClusterGpu, lod_parent_sphere) == 32, "MeshletClusterGpu.lod_parent_sphere: offset");
_Static_assert(offsetof(MeshletClusterGpu, index_lod_err) == 48, "MeshletClusterGpu.index_lod_err: offset");

typedef struct SvtFeedbackGpu {
    uint32_t asset_id;
    uint32_t mip_level;
    uint32_t tile_x;
    uint32_t tile_y;
} SvtFeedbackGpu;
_Static_assert(sizeof(SvtFeedbackGpu) == 16, "SvtFeedbackGpu: size");
_Static_assert(_Alignof(SvtFeedbackGpu) == 4, "SvtFeedbackGpu: align");
_Static_assert(offsetof(SvtFeedbackGpu, asset_id) == 0, "SvtFeedbackGpu.asset_id: offset");
_Static_assert(offsetof(SvtFeedbackGpu, mip_level) == 4, "SvtFeedbackGpu.mip_level: offset");
_Static_assert(offsetof(SvtFeedbackGpu, tile_x) == 8, "SvtFeedbackGpu.tile_x: offset");
_Static_assert(offsetof(SvtFeedbackGpu, tile_y) == 12, "SvtFeedbackGpu.tile_y: offset");

typedef struct ParticleGpu {
    blood_f32x4 pos_age;
    blood_f32x4 vel_life;
    blood_f32x4 color_size;
} ParticleGpu;
_Static_assert(sizeof(ParticleGpu) == 48, "ParticleGpu: size");
_Static_assert(_Alignof(ParticleGpu) == 16, "ParticleGpu: align");
_Static_assert(offsetof(ParticleGpu, pos_age) == 0, "ParticleGpu.pos_age: offset");
_Static_assert(offsetof(ParticleGpu, vel_life) == 16, "ParticleGpu.vel_life: offset");
_Static_assert(offsetof(ParticleGpu, color_size) == 32, "ParticleGpu.color_size: offset");

typedef struct ParticleEmitterGpu {
    blood_f32x4 pos_radius;
    blood_f32x4 rate_kind_vel;
} ParticleEmitterGpu;
_Static_assert(sizeof(ParticleEmitterGpu) == 32, "ParticleEmitterGpu: size");
_Static_assert(_Alignof(ParticleEmitterGpu) == 16, "ParticleEmitterGpu: align");
_Static_assert(offsetof(ParticleEmitterGpu, pos_radius) == 0, "ParticleEmitterGpu.pos_radius: offset");
_Static_assert(offsetof(ParticleEmitterGpu, rate_kind_vel) == 16, "ParticleEmitterGpu.rate_kind_vel: offset");

typedef struct SkinWeightGpu {
    uint32_t j0;
    uint32_t j1;
    uint32_t j2;
    uint32_t j3;
    blood_f32x4 weights;
} SkinWeightGpu;
_Static_assert(sizeof(SkinWeightGpu) == 32, "SkinWeightGpu: size");
_Static_assert(_Alignof(SkinWeightGpu) == 16, "SkinWeightGpu: align");
_Static_assert(offsetof(SkinWeightGpu, j0) == 0, "SkinWeightGpu.j0: offset");
_Static_assert(offsetof(SkinWeightGpu, j1) == 4, "SkinWeightGpu.j1: offset");
_Static_assert(offsetof(SkinWeightGpu, j2) == 8, "SkinWeightGpu.j2: offset");
_Static_assert(offsetof(SkinWeightGpu, j3) == 12, "SkinWeightGpu.j3: offset");
_Static_assert(offsetof(SkinWeightGpu, weights) == 16, "SkinWeightGpu.weights: offset");

typedef struct BoneMatGpu {
    blood_f32x4 row0;
    blood_f32x4 row1;
    blood_f32x4 row2;
} BoneMatGpu;
_Static_assert(sizeof(BoneMatGpu) == 48, "BoneMatGpu: size");
_Static_assert(_Alignof(BoneMatGpu) == 16, "BoneMatGpu: align");
_Static_assert(offsetof(BoneMatGpu, row0) == 0, "BoneMatGpu.row0: offset");
_Static_assert(offsetof(BoneMatGpu, row1) == 16, "BoneMatGpu.row1: offset");
_Static_assert(offsetof(BoneMatGpu, row2) == 32, "BoneMatGpu.row2: offset");

typedef struct DualQuatGpu {
    blood_f32x4 real;
    blood_f32x4 dual;
} DualQuatGpu;
_Static_assert(sizeof(DualQuatGpu) == 32, "DualQuatGpu: size");
_Static_assert(_Alignof(DualQuatGpu) == 16, "DualQuatGpu: align");
_Static_assert(offsetof(DualQuatGpu, real) == 0, "DualQuatGpu.real: offset");
_Static_assert(offsetof(DualQuatGpu, dual) == 16, "DualQuatGpu.dual: offset");

typedef struct SdfOccluderGpu {
    blood_f32x4 center_radius;
    blood_f32x4 half_extents_kind;
} SdfOccluderGpu;
_Static_assert(sizeof(SdfOccluderGpu) == 32, "SdfOccluderGpu: size");
_Static_assert(_Alignof(SdfOccluderGpu) == 16, "SdfOccluderGpu: align");
_Static_assert(offsetof(SdfOccluderGpu, center_radius) == 0, "SdfOccluderGpu.center_radius: offset");
_Static_assert(offsetof(SdfOccluderGpu, half_extents_kind) == 16, "SdfOccluderGpu.half_extents_kind: offset");

#endif
