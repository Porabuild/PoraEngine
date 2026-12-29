#include <metal_stdlib>
using namespace metal;

struct FrameUniforms {
    float4 vp_col0;
    float4 vp_col1;
    float4 vp_col2;
    float4 vp_col3;
    float4 sun_vp_col0;
    float4 sun_vp_col1;
    float4 sun_vp_col2;
    float4 sun_vp_col3;
    float4 camera_pos_time;
    float4 sun_dir_intensity;
    float4 sun_color_ambient;
    float4 sky_zenith_fog;
    float4 sky_horizon_exp;
    float4 ground_color_mode;
    float4 viewport_counts;
    float4 player_pos_aura;
    float4 post_params;
    float4 gi_vsm_params;
    float4 svt_params;
    float4 reserved0;
    float4 prev_vp_col0;
    float4 prev_vp_col1;
    float4 prev_vp_col2;
    float4 prev_vp_col3;
    float4 jitter_prev_jitter;
};
static_assert(sizeof(FrameUniforms) == 400, "FrameUniforms: size");
static_assert(alignof(FrameUniforms) == 16, "FrameUniforms: align");
static_assert(__builtin_offsetof(FrameUniforms, vp_col0) == 0, "FrameUniforms.vp_col0: offset");
static_assert(__builtin_offsetof(FrameUniforms, vp_col1) == 16, "FrameUniforms.vp_col1: offset");
static_assert(__builtin_offsetof(FrameUniforms, vp_col2) == 32, "FrameUniforms.vp_col2: offset");
static_assert(__builtin_offsetof(FrameUniforms, vp_col3) == 48, "FrameUniforms.vp_col3: offset");
static_assert(__builtin_offsetof(FrameUniforms, sun_vp_col0) == 64, "FrameUniforms.sun_vp_col0: offset");
static_assert(__builtin_offsetof(FrameUniforms, sun_vp_col1) == 80, "FrameUniforms.sun_vp_col1: offset");
static_assert(__builtin_offsetof(FrameUniforms, sun_vp_col2) == 96, "FrameUniforms.sun_vp_col2: offset");
static_assert(__builtin_offsetof(FrameUniforms, sun_vp_col3) == 112, "FrameUniforms.sun_vp_col3: offset");
static_assert(__builtin_offsetof(FrameUniforms, camera_pos_time) == 128, "FrameUniforms.camera_pos_time: offset");
static_assert(__builtin_offsetof(FrameUniforms, sun_dir_intensity) == 144, "FrameUniforms.sun_dir_intensity: offset");
static_assert(__builtin_offsetof(FrameUniforms, sun_color_ambient) == 160, "FrameUniforms.sun_color_ambient: offset");
static_assert(__builtin_offsetof(FrameUniforms, sky_zenith_fog) == 176, "FrameUniforms.sky_zenith_fog: offset");
static_assert(__builtin_offsetof(FrameUniforms, sky_horizon_exp) == 192, "FrameUniforms.sky_horizon_exp: offset");
static_assert(__builtin_offsetof(FrameUniforms, ground_color_mode) == 208, "FrameUniforms.ground_color_mode: offset");
static_assert(__builtin_offsetof(FrameUniforms, viewport_counts) == 224, "FrameUniforms.viewport_counts: offset");
static_assert(__builtin_offsetof(FrameUniforms, player_pos_aura) == 240, "FrameUniforms.player_pos_aura: offset");
static_assert(__builtin_offsetof(FrameUniforms, post_params) == 256, "FrameUniforms.post_params: offset");
static_assert(__builtin_offsetof(FrameUniforms, gi_vsm_params) == 272, "FrameUniforms.gi_vsm_params: offset");
static_assert(__builtin_offsetof(FrameUniforms, svt_params) == 288, "FrameUniforms.svt_params: offset");
static_assert(__builtin_offsetof(FrameUniforms, reserved0) == 304, "FrameUniforms.reserved0: offset");
static_assert(__builtin_offsetof(FrameUniforms, prev_vp_col0) == 320, "FrameUniforms.prev_vp_col0: offset");
static_assert(__builtin_offsetof(FrameUniforms, prev_vp_col1) == 336, "FrameUniforms.prev_vp_col1: offset");
static_assert(__builtin_offsetof(FrameUniforms, prev_vp_col2) == 352, "FrameUniforms.prev_vp_col2: offset");
static_assert(__builtin_offsetof(FrameUniforms, prev_vp_col3) == 368, "FrameUniforms.prev_vp_col3: offset");
static_assert(__builtin_offsetof(FrameUniforms, jitter_prev_jitter) == 384, "FrameUniforms.jitter_prev_jitter: offset");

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

struct VertexGpu {
    float4 pos_u;
    float4 norm_v;
};
static_assert(sizeof(VertexGpu) == 32, "VertexGpu: size");
static_assert(alignof(VertexGpu) == 16, "VertexGpu: align");
static_assert(__builtin_offsetof(VertexGpu, pos_u) == 0, "VertexGpu.pos_u: offset");
static_assert(__builtin_offsetof(VertexGpu, norm_v) == 16, "VertexGpu.norm_v: offset");

struct MeshDescriptorGpu {
    uint first_vertex;
    uint vertex_count;
    uint first_index;
    uint index_count;
    uint first_cluster;
    uint cluster_count;
    uint material_flags;
    uint pad0;
};
static_assert(sizeof(MeshDescriptorGpu) == 32, "MeshDescriptorGpu: size");
static_assert(alignof(MeshDescriptorGpu) == 4, "MeshDescriptorGpu: align");
static_assert(__builtin_offsetof(MeshDescriptorGpu, first_vertex) == 0, "MeshDescriptorGpu.first_vertex: offset");
static_assert(__builtin_offsetof(MeshDescriptorGpu, vertex_count) == 4, "MeshDescriptorGpu.vertex_count: offset");
static_assert(__builtin_offsetof(MeshDescriptorGpu, first_index) == 8, "MeshDescriptorGpu.first_index: offset");
static_assert(__builtin_offsetof(MeshDescriptorGpu, index_count) == 12, "MeshDescriptorGpu.index_count: offset");
static_assert(__builtin_offsetof(MeshDescriptorGpu, first_cluster) == 16, "MeshDescriptorGpu.first_cluster: offset");
static_assert(__builtin_offsetof(MeshDescriptorGpu, cluster_count) == 20, "MeshDescriptorGpu.cluster_count: offset");
static_assert(__builtin_offsetof(MeshDescriptorGpu, material_flags) == 24, "MeshDescriptorGpu.material_flags: offset");
static_assert(__builtin_offsetof(MeshDescriptorGpu, pad0) == 28, "MeshDescriptorGpu.pad0: offset");

struct MeshletClusterGpu {
    float4 bound_sphere;
    float4 cone_axis_cutoff;
    float4 lod_parent_sphere;
    float4 index_lod_err;
};
static_assert(sizeof(MeshletClusterGpu) == 64, "MeshletClusterGpu: size");
static_assert(alignof(MeshletClusterGpu) == 16, "MeshletClusterGpu: align");
static_assert(__builtin_offsetof(MeshletClusterGpu, bound_sphere) == 0, "MeshletClusterGpu.bound_sphere: offset");
static_assert(__builtin_offsetof(MeshletClusterGpu, cone_axis_cutoff) == 16, "MeshletClusterGpu.cone_axis_cutoff: offset");
static_assert(__builtin_offsetof(MeshletClusterGpu, lod_parent_sphere) == 32, "MeshletClusterGpu.lod_parent_sphere: offset");
static_assert(__builtin_offsetof(MeshletClusterGpu, index_lod_err) == 48, "MeshletClusterGpu.index_lod_err: offset");

struct SvtFeedbackGpu {
    uint asset_id;
    uint mip_level;
    uint tile_x;
    uint tile_y;
};
static_assert(sizeof(SvtFeedbackGpu) == 16, "SvtFeedbackGpu: size");
static_assert(alignof(SvtFeedbackGpu) == 4, "SvtFeedbackGpu: align");
static_assert(__builtin_offsetof(SvtFeedbackGpu, asset_id) == 0, "SvtFeedbackGpu.asset_id: offset");
static_assert(__builtin_offsetof(SvtFeedbackGpu, mip_level) == 4, "SvtFeedbackGpu.mip_level: offset");
static_assert(__builtin_offsetof(SvtFeedbackGpu, tile_x) == 8, "SvtFeedbackGpu.tile_x: offset");
static_assert(__builtin_offsetof(SvtFeedbackGpu, tile_y) == 12, "SvtFeedbackGpu.tile_y: offset");

struct ParticleGpu {
    float4 pos_age;
    float4 vel_life;
    float4 color_size;
};
static_assert(sizeof(ParticleGpu) == 48, "ParticleGpu: size");
static_assert(alignof(ParticleGpu) == 16, "ParticleGpu: align");
static_assert(__builtin_offsetof(ParticleGpu, pos_age) == 0, "ParticleGpu.pos_age: offset");
static_assert(__builtin_offsetof(ParticleGpu, vel_life) == 16, "ParticleGpu.vel_life: offset");
static_assert(__builtin_offsetof(ParticleGpu, color_size) == 32, "ParticleGpu.color_size: offset");

struct ParticleEmitterGpu {
    float4 pos_radius;
    float4 rate_kind_vel;
};
static_assert(sizeof(ParticleEmitterGpu) == 32, "ParticleEmitterGpu: size");
static_assert(alignof(ParticleEmitterGpu) == 16, "ParticleEmitterGpu: align");
static_assert(__builtin_offsetof(ParticleEmitterGpu, pos_radius) == 0, "ParticleEmitterGpu.pos_radius: offset");
static_assert(__builtin_offsetof(ParticleEmitterGpu, rate_kind_vel) == 16, "ParticleEmitterGpu.rate_kind_vel: offset");

struct SkinWeightGpu {
    uint j0;
    uint j1;
    uint j2;
    uint j3;
    float4 weights;
};
static_assert(sizeof(SkinWeightGpu) == 32, "SkinWeightGpu: size");
static_assert(alignof(SkinWeightGpu) == 16, "SkinWeightGpu: align");
static_assert(__builtin_offsetof(SkinWeightGpu, j0) == 0, "SkinWeightGpu.j0: offset");
static_assert(__builtin_offsetof(SkinWeightGpu, j1) == 4, "SkinWeightGpu.j1: offset");
static_assert(__builtin_offsetof(SkinWeightGpu, j2) == 8, "SkinWeightGpu.j2: offset");
static_assert(__builtin_offsetof(SkinWeightGpu, j3) == 12, "SkinWeightGpu.j3: offset");
static_assert(__builtin_offsetof(SkinWeightGpu, weights) == 16, "SkinWeightGpu.weights: offset");

struct BoneMatGpu {
    float4 row0;
    float4 row1;
    float4 row2;
};
static_assert(sizeof(BoneMatGpu) == 48, "BoneMatGpu: size");
static_assert(alignof(BoneMatGpu) == 16, "BoneMatGpu: align");
static_assert(__builtin_offsetof(BoneMatGpu, row0) == 0, "BoneMatGpu.row0: offset");
static_assert(__builtin_offsetof(BoneMatGpu, row1) == 16, "BoneMatGpu.row1: offset");
static_assert(__builtin_offsetof(BoneMatGpu, row2) == 32, "BoneMatGpu.row2: offset");

struct DualQuatGpu {
    float4 real;
    float4 dual;
};
static_assert(sizeof(DualQuatGpu) == 32, "DualQuatGpu: size");
static_assert(alignof(DualQuatGpu) == 16, "DualQuatGpu: align");
static_assert(__builtin_offsetof(DualQuatGpu, real) == 0, "DualQuatGpu.real: offset");
static_assert(__builtin_offsetof(DualQuatGpu, dual) == 16, "DualQuatGpu.dual: offset");

struct SdfOccluderGpu {
    float4 center_radius;
    float4 half_extents_kind;
};
static_assert(sizeof(SdfOccluderGpu) == 32, "SdfOccluderGpu: size");
static_assert(alignof(SdfOccluderGpu) == 16, "SdfOccluderGpu: align");
static_assert(__builtin_offsetof(SdfOccluderGpu, center_radius) == 0, "SdfOccluderGpu.center_radius: offset");
static_assert(__builtin_offsetof(SdfOccluderGpu, half_extents_kind) == 16, "SdfOccluderGpu.half_extents_kind: offset");

struct NaniteClusterGpu {
    float4 cull_sphere;
    float4 cone_axis_cutoff;
    float4 lod_sphere_err;
    float4 parent_sphere_err;
    uint first_vertex;
    uint first_tri;
    uint counts_lod_page;
    uint radii_f16_packed;
    uint group_id;
    uint material_slot_tag;
    uint mesh_id;
    uint cluster_flags;
};
static_assert(sizeof(NaniteClusterGpu) == 96, "NaniteClusterGpu: size");
static_assert(alignof(NaniteClusterGpu) == 16, "NaniteClusterGpu: align");
static_assert(__builtin_offsetof(NaniteClusterGpu, cull_sphere) == 0, "NaniteClusterGpu.cull_sphere: offset");
static_assert(__builtin_offsetof(NaniteClusterGpu, cone_axis_cutoff) == 16, "NaniteClusterGpu.cone_axis_cutoff: offset");
static_assert(__builtin_offsetof(NaniteClusterGpu, lod_sphere_err) == 32, "NaniteClusterGpu.lod_sphere_err: offset");
static_assert(__builtin_offsetof(NaniteClusterGpu, parent_sphere_err) == 48, "NaniteClusterGpu.parent_sphere_err: offset");
static_assert(__builtin_offsetof(NaniteClusterGpu, first_vertex) == 64, "NaniteClusterGpu.first_vertex: offset");
static_assert(__builtin_offsetof(NaniteClusterGpu, first_tri) == 68, "NaniteClusterGpu.first_tri: offset");
static_assert(__builtin_offsetof(NaniteClusterGpu, counts_lod_page) == 72, "NaniteClusterGpu.counts_lod_page: offset");
static_assert(__builtin_offsetof(NaniteClusterGpu, radii_f16_packed) == 76, "NaniteClusterGpu.radii_f16_packed: offset");
static_assert(__builtin_offsetof(NaniteClusterGpu, group_id) == 80, "NaniteClusterGpu.group_id: offset");
static_assert(__builtin_offsetof(NaniteClusterGpu, material_slot_tag) == 84, "NaniteClusterGpu.material_slot_tag: offset");
static_assert(__builtin_offsetof(NaniteClusterGpu, mesh_id) == 88, "NaniteClusterGpu.mesh_id: offset");
static_assert(__builtin_offsetof(NaniteClusterGpu, cluster_flags) == 92, "NaniteClusterGpu.cluster_flags: offset");

struct NaniteDrawTaskGpu {
    uint instance_id;
    uint cluster_id;
    uint vis_slot_id;
    uint flags_lod_mesh;
};
static_assert(sizeof(NaniteDrawTaskGpu) == 16, "NaniteDrawTaskGpu: size");
static_assert(alignof(NaniteDrawTaskGpu) == 4, "NaniteDrawTaskGpu: align");
static_assert(__builtin_offsetof(NaniteDrawTaskGpu, instance_id) == 0, "NaniteDrawTaskGpu.instance_id: offset");
static_assert(__builtin_offsetof(NaniteDrawTaskGpu, cluster_id) == 4, "NaniteDrawTaskGpu.cluster_id: offset");
static_assert(__builtin_offsetof(NaniteDrawTaskGpu, vis_slot_id) == 8, "NaniteDrawTaskGpu.vis_slot_id: offset");
static_assert(__builtin_offsetof(NaniteDrawTaskGpu, flags_lod_mesh) == 12, "NaniteDrawTaskGpu.flags_lod_mesh: offset");

struct NanitePrevInstanceGpu {
    float4 prev_pos_yaw;
    float4 prev_scale_pad;
};
static_assert(sizeof(NanitePrevInstanceGpu) == 32, "NanitePrevInstanceGpu: size");
static_assert(alignof(NanitePrevInstanceGpu) == 16, "NanitePrevInstanceGpu: align");
static_assert(__builtin_offsetof(NanitePrevInstanceGpu, prev_pos_yaw) == 0, "NanitePrevInstanceGpu.prev_pos_yaw: offset");
static_assert(__builtin_offsetof(NanitePrevInstanceGpu, prev_scale_pad) == 16, "NanitePrevInstanceGpu.prev_scale_pad: offset");

struct NbSvtBlockGpu {
    uint albedo_ep0_ep1;
    uint weights_2bpp;
    uint normal_ep_i8x4;
    uint pbr_mlp_meta;
};
static_assert(sizeof(NbSvtBlockGpu) == 16, "NbSvtBlockGpu: size");
static_assert(alignof(NbSvtBlockGpu) == 4, "NbSvtBlockGpu: align");
static_assert(__builtin_offsetof(NbSvtBlockGpu, albedo_ep0_ep1) == 0, "NbSvtBlockGpu.albedo_ep0_ep1: offset");
static_assert(__builtin_offsetof(NbSvtBlockGpu, weights_2bpp) == 4, "NbSvtBlockGpu.weights_2bpp: offset");
static_assert(__builtin_offsetof(NbSvtBlockGpu, normal_ep_i8x4) == 8, "NbSvtBlockGpu.normal_ep_i8x4: offset");
static_assert(__builtin_offsetof(NbSvtBlockGpu, pbr_mlp_meta) == 12, "NbSvtBlockGpu.pbr_mlp_meta: offset");

struct NbSvtWeightsGpu {
    float4 layer0_scale;
    float4 layer0_bias;
    float4 moss_tint_rough;
    float4 wear_tint_rough;
};
static_assert(sizeof(NbSvtWeightsGpu) == 64, "NbSvtWeightsGpu: size");
static_assert(alignof(NbSvtWeightsGpu) == 16, "NbSvtWeightsGpu: align");
static_assert(__builtin_offsetof(NbSvtWeightsGpu, layer0_scale) == 0, "NbSvtWeightsGpu.layer0_scale: offset");
static_assert(__builtin_offsetof(NbSvtWeightsGpu, layer0_bias) == 16, "NbSvtWeightsGpu.layer0_bias: offset");
static_assert(__builtin_offsetof(NbSvtWeightsGpu, moss_tint_rough) == 32, "NbSvtWeightsGpu.moss_tint_rough: offset");
static_assert(__builtin_offsetof(NbSvtWeightsGpu, wear_tint_rough) == 48, "NbSvtWeightsGpu.wear_tint_rough: offset");

struct PcgScatterParams {
    float4 origin_cell_seed;
    float4 biome_water_density;
    uint grid_dim;
    uint base_inst_count;
    uint world_seed_lo;
    uint world_seed_hi;
    uint reeds_mesh_id;
    uint boulder_mesh_id;
    uint pillar_mesh_id;
    uint pcg_flags;
};
static_assert(sizeof(PcgScatterParams) == 64, "PcgScatterParams: size");
static_assert(alignof(PcgScatterParams) == 16, "PcgScatterParams: align");
static_assert(__builtin_offsetof(PcgScatterParams, origin_cell_seed) == 0, "PcgScatterParams.origin_cell_seed: offset");
static_assert(__builtin_offsetof(PcgScatterParams, biome_water_density) == 16, "PcgScatterParams.biome_water_density: offset");
static_assert(__builtin_offsetof(PcgScatterParams, grid_dim) == 32, "PcgScatterParams.grid_dim: offset");
static_assert(__builtin_offsetof(PcgScatterParams, base_inst_count) == 36, "PcgScatterParams.base_inst_count: offset");
static_assert(__builtin_offsetof(PcgScatterParams, world_seed_lo) == 40, "PcgScatterParams.world_seed_lo: offset");
static_assert(__builtin_offsetof(PcgScatterParams, world_seed_hi) == 44, "PcgScatterParams.world_seed_hi: offset");
static_assert(__builtin_offsetof(PcgScatterParams, reeds_mesh_id) == 48, "PcgScatterParams.reeds_mesh_id: offset");
static_assert(__builtin_offsetof(PcgScatterParams, boulder_mesh_id) == 52, "PcgScatterParams.boulder_mesh_id: offset");
static_assert(__builtin_offsetof(PcgScatterParams, pillar_mesh_id) == 56, "PcgScatterParams.pillar_mesh_id: offset");
static_assert(__builtin_offsetof(PcgScatterParams, pcg_flags) == 60, "PcgScatterParams.pcg_flags: offset");

