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
    blood_f32x4 prev_vp_col0;
    blood_f32x4 prev_vp_col1;
    blood_f32x4 prev_vp_col2;
    blood_f32x4 prev_vp_col3;
    blood_f32x4 jitter_prev_jitter;
} FrameUniforms;
_Static_assert(sizeof(FrameUniforms) == 400, "FrameUniforms: size");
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
_Static_assert(offsetof(FrameUniforms, prev_vp_col0) == 320, "FrameUniforms.prev_vp_col0: offset");
_Static_assert(offsetof(FrameUniforms, prev_vp_col1) == 336, "FrameUniforms.prev_vp_col1: offset");
_Static_assert(offsetof(FrameUniforms, prev_vp_col2) == 352, "FrameUniforms.prev_vp_col2: offset");
_Static_assert(offsetof(FrameUniforms, prev_vp_col3) == 368, "FrameUniforms.prev_vp_col3: offset");
_Static_assert(offsetof(FrameUniforms, jitter_prev_jitter) == 384, "FrameUniforms.jitter_prev_jitter: offset");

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

typedef struct NaniteClusterGpu {
    blood_f32x4 cull_sphere;
    blood_f32x4 cone_axis_cutoff;
    blood_f32x4 lod_sphere_err;
    blood_f32x4 parent_sphere_err;
    uint32_t first_vertex;
    uint32_t first_tri;
    uint32_t counts_lod_page;
    uint32_t radii_f16_packed;
    uint32_t group_id;
    uint32_t material_slot_tag;
    uint32_t mesh_id;
    uint32_t cluster_flags;
} NaniteClusterGpu;
_Static_assert(sizeof(NaniteClusterGpu) == 96, "NaniteClusterGpu: size");
_Static_assert(_Alignof(NaniteClusterGpu) == 16, "NaniteClusterGpu: align");
_Static_assert(offsetof(NaniteClusterGpu, cull_sphere) == 0, "NaniteClusterGpu.cull_sphere: offset");
_Static_assert(offsetof(NaniteClusterGpu, cone_axis_cutoff) == 16, "NaniteClusterGpu.cone_axis_cutoff: offset");
_Static_assert(offsetof(NaniteClusterGpu, lod_sphere_err) == 32, "NaniteClusterGpu.lod_sphere_err: offset");
_Static_assert(offsetof(NaniteClusterGpu, parent_sphere_err) == 48, "NaniteClusterGpu.parent_sphere_err: offset");
_Static_assert(offsetof(NaniteClusterGpu, first_vertex) == 64, "NaniteClusterGpu.first_vertex: offset");
_Static_assert(offsetof(NaniteClusterGpu, first_tri) == 68, "NaniteClusterGpu.first_tri: offset");
_Static_assert(offsetof(NaniteClusterGpu, counts_lod_page) == 72, "NaniteClusterGpu.counts_lod_page: offset");
_Static_assert(offsetof(NaniteClusterGpu, radii_f16_packed) == 76, "NaniteClusterGpu.radii_f16_packed: offset");
_Static_assert(offsetof(NaniteClusterGpu, group_id) == 80, "NaniteClusterGpu.group_id: offset");
_Static_assert(offsetof(NaniteClusterGpu, material_slot_tag) == 84, "NaniteClusterGpu.material_slot_tag: offset");
_Static_assert(offsetof(NaniteClusterGpu, mesh_id) == 88, "NaniteClusterGpu.mesh_id: offset");
_Static_assert(offsetof(NaniteClusterGpu, cluster_flags) == 92, "NaniteClusterGpu.cluster_flags: offset");

typedef struct NaniteDrawTaskGpu {
    uint32_t instance_id;
    uint32_t cluster_id;
    uint32_t vis_slot_id;
    uint32_t flags_lod_mesh;
} NaniteDrawTaskGpu;
_Static_assert(sizeof(NaniteDrawTaskGpu) == 16, "NaniteDrawTaskGpu: size");
_Static_assert(_Alignof(NaniteDrawTaskGpu) == 4, "NaniteDrawTaskGpu: align");
_Static_assert(offsetof(NaniteDrawTaskGpu, instance_id) == 0, "NaniteDrawTaskGpu.instance_id: offset");
_Static_assert(offsetof(NaniteDrawTaskGpu, cluster_id) == 4, "NaniteDrawTaskGpu.cluster_id: offset");
_Static_assert(offsetof(NaniteDrawTaskGpu, vis_slot_id) == 8, "NaniteDrawTaskGpu.vis_slot_id: offset");
_Static_assert(offsetof(NaniteDrawTaskGpu, flags_lod_mesh) == 12, "NaniteDrawTaskGpu.flags_lod_mesh: offset");

typedef struct NanitePrevInstanceGpu {
    blood_f32x4 prev_pos_yaw;
    blood_f32x4 prev_scale_pad;
} NanitePrevInstanceGpu;
_Static_assert(sizeof(NanitePrevInstanceGpu) == 32, "NanitePrevInstanceGpu: size");
_Static_assert(_Alignof(NanitePrevInstanceGpu) == 16, "NanitePrevInstanceGpu: align");
_Static_assert(offsetof(NanitePrevInstanceGpu, prev_pos_yaw) == 0, "NanitePrevInstanceGpu.prev_pos_yaw: offset");
_Static_assert(offsetof(NanitePrevInstanceGpu, prev_scale_pad) == 16, "NanitePrevInstanceGpu.prev_scale_pad: offset");

typedef struct NbSvtBlockGpu {
    uint32_t albedo_ep0_ep1;
    uint32_t weights_2bpp;
    uint32_t normal_ep_i8x4;
    uint32_t pbr_mlp_meta;
} NbSvtBlockGpu;
_Static_assert(sizeof(NbSvtBlockGpu) == 16, "NbSvtBlockGpu: size");
_Static_assert(_Alignof(NbSvtBlockGpu) == 4, "NbSvtBlockGpu: align");
_Static_assert(offsetof(NbSvtBlockGpu, albedo_ep0_ep1) == 0, "NbSvtBlockGpu.albedo_ep0_ep1: offset");
_Static_assert(offsetof(NbSvtBlockGpu, weights_2bpp) == 4, "NbSvtBlockGpu.weights_2bpp: offset");
_Static_assert(offsetof(NbSvtBlockGpu, normal_ep_i8x4) == 8, "NbSvtBlockGpu.normal_ep_i8x4: offset");
_Static_assert(offsetof(NbSvtBlockGpu, pbr_mlp_meta) == 12, "NbSvtBlockGpu.pbr_mlp_meta: offset");

typedef struct NbSvtWeightsGpu {
    blood_f32x4 layer0_scale;
    blood_f32x4 layer0_bias;
    blood_f32x4 moss_tint_rough;
    blood_f32x4 wear_tint_rough;
} NbSvtWeightsGpu;
_Static_assert(sizeof(NbSvtWeightsGpu) == 64, "NbSvtWeightsGpu: size");
_Static_assert(_Alignof(NbSvtWeightsGpu) == 16, "NbSvtWeightsGpu: align");
_Static_assert(offsetof(NbSvtWeightsGpu, layer0_scale) == 0, "NbSvtWeightsGpu.layer0_scale: offset");
_Static_assert(offsetof(NbSvtWeightsGpu, layer0_bias) == 16, "NbSvtWeightsGpu.layer0_bias: offset");
_Static_assert(offsetof(NbSvtWeightsGpu, moss_tint_rough) == 32, "NbSvtWeightsGpu.moss_tint_rough: offset");
_Static_assert(offsetof(NbSvtWeightsGpu, wear_tint_rough) == 48, "NbSvtWeightsGpu.wear_tint_rough: offset");

typedef struct PcgScatterParams {
    blood_f32x4 origin_cell_seed;
    blood_f32x4 biome_water_density;
    uint32_t grid_dim;
    uint32_t base_inst_count;
    uint32_t world_seed_lo;
    uint32_t world_seed_hi;
    uint32_t reeds_mesh_id;
    uint32_t boulder_mesh_id;
    uint32_t pillar_mesh_id;
    uint32_t pcg_flags;
} PcgScatterParams;
_Static_assert(sizeof(PcgScatterParams) == 64, "PcgScatterParams: size");
_Static_assert(_Alignof(PcgScatterParams) == 16, "PcgScatterParams: align");
_Static_assert(offsetof(PcgScatterParams, origin_cell_seed) == 0, "PcgScatterParams.origin_cell_seed: offset");
_Static_assert(offsetof(PcgScatterParams, biome_water_density) == 16, "PcgScatterParams.biome_water_density: offset");
_Static_assert(offsetof(PcgScatterParams, grid_dim) == 32, "PcgScatterParams.grid_dim: offset");
_Static_assert(offsetof(PcgScatterParams, base_inst_count) == 36, "PcgScatterParams.base_inst_count: offset");
_Static_assert(offsetof(PcgScatterParams, world_seed_lo) == 40, "PcgScatterParams.world_seed_lo: offset");
_Static_assert(offsetof(PcgScatterParams, world_seed_hi) == 44, "PcgScatterParams.world_seed_hi: offset");
_Static_assert(offsetof(PcgScatterParams, reeds_mesh_id) == 48, "PcgScatterParams.reeds_mesh_id: offset");
_Static_assert(offsetof(PcgScatterParams, boulder_mesh_id) == 52, "PcgScatterParams.boulder_mesh_id: offset");
_Static_assert(offsetof(PcgScatterParams, pillar_mesh_id) == 56, "PcgScatterParams.pillar_mesh_id: offset");
_Static_assert(offsetof(PcgScatterParams, pcg_flags) == 60, "PcgScatterParams.pcg_flags: offset");

typedef struct FlatQuadGpu {
    blood_f32x4 center_half;
    blood_f32x4 turn_round;
    blood_f32x4 color;
    uint32_t art_first;
    uint32_t art_w;
    uint32_t art_h;
    uint32_t mirrored;
} FlatQuadGpu;
_Static_assert(sizeof(FlatQuadGpu) == 64, "FlatQuadGpu: size");
_Static_assert(_Alignof(FlatQuadGpu) == 16, "FlatQuadGpu: align");
_Static_assert(offsetof(FlatQuadGpu, center_half) == 0, "FlatQuadGpu.center_half: offset");
_Static_assert(offsetof(FlatQuadGpu, turn_round) == 16, "FlatQuadGpu.turn_round: offset");
_Static_assert(offsetof(FlatQuadGpu, color) == 32, "FlatQuadGpu.color: offset");
_Static_assert(offsetof(FlatQuadGpu, art_first) == 48, "FlatQuadGpu.art_first: offset");
_Static_assert(offsetof(FlatQuadGpu, art_w) == 52, "FlatQuadGpu.art_w: offset");
_Static_assert(offsetof(FlatQuadGpu, art_h) == 56, "FlatQuadGpu.art_h: offset");
_Static_assert(offsetof(FlatQuadGpu, mirrored) == 60, "FlatQuadGpu.mirrored: offset");

typedef struct LampDrawGpu {
    uint32_t tile;
    uint32_t mesh;
    uint32_t first;
    uint32_t count;
} LampDrawGpu;
_Static_assert(sizeof(LampDrawGpu) == 16, "LampDrawGpu: size");
_Static_assert(_Alignof(LampDrawGpu) == 4, "LampDrawGpu: align");
_Static_assert(offsetof(LampDrawGpu, tile) == 0, "LampDrawGpu.tile: offset");
_Static_assert(offsetof(LampDrawGpu, mesh) == 4, "LampDrawGpu.mesh: offset");
_Static_assert(offsetof(LampDrawGpu, first) == 8, "LampDrawGpu.first: offset");
_Static_assert(offsetof(LampDrawGpu, count) == 12, "LampDrawGpu.count: offset");

#endif
