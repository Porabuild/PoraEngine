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
    pora_f32x4 sun_vp_col0;
    pora_f32x4 sun_vp_col1;
    pora_f32x4 sun_vp_col2;
    pora_f32x4 sun_vp_col3;
    pora_f32x4 camera_pos_time;
    pora_f32x4 sun_dir_intensity;
    pora_f32x4 sun_color_ambient;
    pora_f32x4 sky_zenith_fog;
    pora_f32x4 sky_horizon_exp;
    pora_f32x4 ground_color_mode;
    pora_f32x4 viewport_counts;
    pora_f32x4 player_pos_aura;
    pora_f32x4 post_params;
    pora_f32x4 gi_vsm_params;
    pora_f32x4 svt_params;
    pora_f32x4 reserved0;
    pora_f32x4 prev_vp_col0;
    pora_f32x4 prev_vp_col1;
    pora_f32x4 prev_vp_col2;
    pora_f32x4 prev_vp_col3;
    pora_f32x4 jitter_prev_jitter;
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
    pora_f32x4 pos_u;
    pora_f32x4 norm_v;
} PoraVertexGpu;

typedef struct {
    uint32_t first_vertex;
    uint32_t vertex_count;
    uint32_t first_index;
    uint32_t index_count;
    uint32_t first_cluster;
    uint32_t cluster_count;
    uint32_t material_flags;
    uint32_t pad0;
} PoraMeshDescriptorGpu;

typedef struct {
    pora_f32x4 bound_sphere;
    pora_f32x4 cone_axis_cutoff;
    pora_f32x4 lod_parent_sphere;
    pora_f32x4 index_lod_err;
} PoraMeshletClusterGpu;

typedef struct {
    uint32_t asset_id;
    uint32_t mip_level;
    uint32_t tile_x;
    uint32_t tile_y;
} PoraSvtFeedbackGpu;

typedef struct {
    pora_f32x4 pos_age;
    pora_f32x4 vel_life;
    pora_f32x4 color_size;
} PoraParticleGpu;

typedef struct {
    pora_f32x4 pos_radius;
    pora_f32x4 rate_kind_vel;
} PoraParticleEmitterGpu;

typedef struct {
    uint32_t j0;
    uint32_t j1;
    uint32_t j2;
    uint32_t j3;
    pora_f32x4 weights;
} PoraSkinWeightGpu;

typedef struct {
    pora_f32x4 row0;
    pora_f32x4 row1;
    pora_f32x4 row2;
} PoraBoneMatGpu;

typedef struct {
    pora_f32x4 real;
    pora_f32x4 dual;
} PoraDualQuatGpu;

typedef struct {
    pora_f32x4 center_radius;
    pora_f32x4 half_extents_kind;
} PoraSdfOccluderGpu;

typedef struct {
    pora_f32x4 cull_sphere;
    pora_f32x4 cone_axis_cutoff;
    pora_f32x4 lod_sphere_err;
    pora_f32x4 parent_sphere_err;
    uint32_t first_vertex;
    uint32_t first_tri;
    uint32_t counts_lod_page;
    uint32_t radii_f16_packed;
    uint32_t group_id;
    uint32_t material_slot_tag;
    uint32_t mesh_id;
    uint32_t cluster_flags;
} PoraNaniteClusterGpu;

typedef struct {
    uint32_t instance_id;
    uint32_t cluster_id;
    uint32_t vis_slot_id;
    uint32_t flags_lod_mesh;
} PoraNaniteDrawTaskGpu;

typedef struct {
    pora_f32x4 prev_pos_yaw;
    pora_f32x4 prev_scale_pad;
} PoraNanitePrevInstanceGpu;

typedef struct {
    uint32_t albedo_ep0_ep1;
    uint32_t weights_2bpp;
    uint32_t normal_ep_i8x4;
    uint32_t pbr_mlp_meta;
} PoraNbSvtBlockGpu;

typedef struct {
    pora_f32x4 layer0_scale;
    pora_f32x4 layer0_bias;
    pora_f32x4 moss_tint_rough;
    pora_f32x4 wear_tint_rough;
} PoraNbSvtWeightsGpu;

typedef struct {
    pora_f32x4 center_half;
    pora_f32x4 turn_round;
    pora_f32x4 color;
    uint32_t art_first, art_w, art_h, mirrored;
} PoraFlatQuadGpu;

// One mesh drawn `count` times into a tile of the lamp shadows
typedef struct {
    uint32_t tile, mesh, first, count;
} PoraLampDrawGpu;

typedef struct {
    uint64_t gpu_time_us;
    uint64_t cpu_time_us;
    uint32_t instances_drawn;
    uint32_t lights_active;
    uint32_t width;
    uint32_t height;
    int32_t status;
    uint32_t pso_compiles;
    uint32_t clusters_drawn;
    uint32_t clusters_culled;
    uint32_t vsm_cache_hit_pct;
    uint32_t vram_used_kb;
    uint32_t svt_resident_pages;
    uint32_t render_flags;
    uint32_t pass_cull_us;
    uint32_t pass_vsm_us;
    uint32_t pass_hiz_us;
    uint32_t pass_restir_us;
    uint32_t pass_gi_ao_us;
    uint32_t pass_pbr_us;
    uint32_t pass_particles_us;
    uint32_t pass_post_us;
    uint32_t pass_rt_us;
    uint32_t rt_mode;
    uint32_t rt_blas_count;
    uint32_t rt_tlas_instances;
    uint32_t pass_nanite_sw_us;
    uint32_t pass_nanite_hw_us;
    uint32_t pass_tsr_us;
    uint32_t nanite_sw_clusters;
    uint32_t nanite_hw_clusters;
    uint32_t nanite_tris_drawn;
    uint32_t nb_svt_vram_kb;
    uint32_t mt_worker_threads;
    uint32_t pcg_instances_emitted;
    uint32_t pcg_pad0;
} PoraRenderStats;

_Static_assert(sizeof(PoraFrameUniforms) == 400, "FrameUniforms size must match Blood 400B v8 ABI");
_Static_assert(sizeof(PoraDrawInstance) == 64, "DrawInstance size must match Blood 64B ABI");
_Static_assert(sizeof(PoraPointLightGpu) == 32, "PointLightGpu size must match Blood 32B ABI");
_Static_assert(sizeof(PoraVertexGpu) == 32, "VertexGpu size must match Blood 32B ABI");
_Static_assert(sizeof(PoraMeshDescriptorGpu) == 32, "MeshDescriptorGpu size must match Blood 32B ABI");
_Static_assert(sizeof(PoraMeshletClusterGpu) == 64, "MeshletClusterGpu size must match Blood 64B ABI");
_Static_assert(sizeof(PoraSvtFeedbackGpu) == 16, "SvtFeedbackGpu size must match Blood 16B ABI");
_Static_assert(sizeof(PoraParticleGpu) == 48, "ParticleGpu size must match Blood 48B v5 ABI");
_Static_assert(sizeof(PoraParticleEmitterGpu) == 32, "ParticleEmitterGpu size must match Blood 32B v5 ABI");
_Static_assert(sizeof(PoraSkinWeightGpu) == 32, "SkinWeightGpu size must match Blood 32B v6 ABI");
_Static_assert(sizeof(PoraBoneMatGpu) == 48, "BoneMatGpu size must match Blood 48B v6 ABI");
_Static_assert(sizeof(PoraDualQuatGpu) == 32, "DualQuatGpu size must match Blood 32B v6 ABI");
_Static_assert(sizeof(PoraSdfOccluderGpu) == 32, "SdfOccluderGpu size must match Blood 32B v6 ABI");
_Static_assert(sizeof(PoraNaniteClusterGpu) == 96, "NaniteClusterGpu size must match Blood 96B v8 ABI");
_Static_assert(sizeof(PoraNaniteDrawTaskGpu) == 16, "NaniteDrawTaskGpu size must match Blood 16B v8 ABI");
_Static_assert(sizeof(PoraNanitePrevInstanceGpu) == 32, "NanitePrevInstanceGpu size must match Blood 32B v8 ABI");
_Static_assert(sizeof(PoraNbSvtBlockGpu) == 16, "NbSvtBlockGpu size must match Blood 16B v8 ABI");
_Static_assert(sizeof(PoraNbSvtWeightsGpu) == 64, "NbSvtWeightsGpu size must match Blood 64B v8 ABI");
_Static_assert(sizeof(PoraFlatQuadGpu) == 64, "FlatQuadGpu size must match Blood");
_Static_assert(sizeof(PoraLampDrawGpu) == 16, "LampDrawGpu size must match Blood");
_Static_assert(sizeof(PoraRenderStats) == 152, "RenderStats size must match Blood 152B v10 ABI");

void pora_metal_set_world_seed(uint32_t seed_lo, uint32_t seed_hi);

int32_t pora_metal_upload_mesh_pool(
    const PoraVertexGpu *vertices,
    size_t vertex_count,
    const uint32_t *indices,
    size_t index_count,
    const PoraMeshletClusterGpu *clusters,
    size_t cluster_count,
    const PoraMeshDescriptorGpu *meshes,
    size_t mesh_count
);

int32_t pora_metal_upload_svt_atlas(
    const uint8_t *rgba_pixels,
    size_t rgba_len,
    uint32_t atlas_width,
    uint32_t atlas_height,
    const uint8_t *indirection_rgba,
    size_t indirection_len,
    uint32_t indirection_width,
    uint32_t indirection_height
);

int32_t pora_metal_upload_svt_normal_atlas(
    const uint8_t *normal_rgba,
    size_t normal_len,
    uint32_t width,
    uint32_t height
);

int32_t pora_metal_upload_particle_emitters(
    const PoraParticleEmitterGpu *emitters,
    size_t emitter_count
);

int32_t pora_metal_upload_skin_weights(
    const PoraSkinWeightGpu *weights,
    size_t weight_count
);

int32_t pora_metal_upload_bone_palettes(
    const PoraBoneMatGpu *bones,
    size_t bone_count
);

int32_t pora_metal_upload_sdf_occluders(
    const PoraSdfOccluderGpu *occluders,
    size_t occluder_count
);

// Sprites, panels and text over every following frame. `art` may only grow: a new count means new content.
int32_t pora_metal_set_flat_layer(const PoraFlatQuadGpu *quads, size_t quad_count, const uint32_t *art, size_t art_count);

// What the lamps of every following frame with rich lighting see, sorted by tile (`packages/pora_game/lamps.blood`).
// 1 when this GPU has ray tracing hardware for the lighting of new games
int32_t pora_metal_can_trace(void);
int32_t pora_metal_use_metalfx(void);
int32_t pora_metal_upload_ray_meshes(const uint32_t *meshes, size_t count);
int32_t pora_metal_set_lamp_shadows(const PoraLampDrawGpu *draws, size_t draw_count, const PoraDrawInstance *instances, size_t instance_count);

int32_t pora_metal_upload_nanite_dag(
    const PoraNaniteClusterGpu *clusters,
    size_t cluster_count,
    const uint32_t *packed_tris,
    size_t tri_count,
    const PoraNanitePrevInstanceGpu *prev_instances,
    size_t prev_instance_count
);

int32_t pora_metal_upload_nb_svt_atlas(
    const PoraNbSvtBlockGpu *blocks,
    size_t block_count,
    uint32_t blocks_w,
    uint32_t blocks_h,
    const PoraNbSvtWeightsGpu *weights,
    size_t weight_count
);

int32_t pora_metal_verify_gpu_cloth(uint32_t steps);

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
uint64_t pora_metal_last_error(uint8_t *dst, size_t dst_len);
int32_t pora_metal_validate_shader_dir(const char *shader_dir);

typedef struct {
    float move_x;
    float move_z;
    uint32_t dash;
    uint32_t diag_mode;
    uint32_t reload_requested;
    uint32_t quit_requested;
    uint32_t width;
    uint32_t height;
    float cursor_ndc_x;
    float cursor_ndc_y;
    uint32_t buttons;
    uint32_t rpg_cmd_op;
    uint32_t rpg_cmd_arg;
    // Raw input for any game: one bit per macOS key code, set when held or tapped since the last poll
    uint32_t key_codes[4];
    float mouse_dx; // points moved since the last poll, right and down positive
    float mouse_dy;
    uint32_t pad_buttons; // first gamepad: A B X Y, up down left right, L1 R1 L2 R2, start, from the lowest bit
    float pad_sticks[4];  // left x, y, right x, y: -1 to 1, right and up positive
} PoraWindowInput;

_Static_assert(sizeof(PoraWindowInput) == 96, "WindowInput size must match Blood");

// `present` 0 draws every frame without showing it, to time the frame alone.
uint64_t pora_metal_win_open(uint32_t width, uint32_t height, const char *title, uint32_t activate_app, uint32_t present);
int32_t pora_metal_win_poll(uint64_t win_handle, PoraWindowInput *out_input);
// Hides the pointer and keeps it in place while the window is in front, for mouse look.
void pora_metal_win_capture_pointer(uint64_t win_handle, uint32_t capture);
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
