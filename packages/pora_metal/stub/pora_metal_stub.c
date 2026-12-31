#include "pora_metal.h"
#include <string.h>

void pora_metal_set_world_seed(uint32_t seed_lo, uint32_t seed_hi) {
    (void)seed_lo; (void)seed_hi;
}

int32_t pora_metal_upload_mesh_pool(
    const PoraVertexGpu *vertices,
    size_t vertex_count,
    const uint32_t *indices,
    size_t index_count,
    const PoraMeshletClusterGpu *clusters,
    size_t cluster_count,
    const PoraMeshDescriptorGpu *meshes,
    size_t mesh_count
) {
    (void)vertices; (void)vertex_count; (void)indices; (void)index_count;
    (void)clusters; (void)cluster_count; (void)meshes; (void)mesh_count;
    return -99;
}

int32_t pora_metal_upload_svt_atlas(
    const uint8_t *rgba_pixels,
    size_t rgba_len,
    uint32_t atlas_width,
    uint32_t atlas_height,
    const uint8_t *indirection_rgba,
    size_t indirection_len,
    uint32_t indirection_width,
    uint32_t indirection_height
) {
    (void)rgba_pixels; (void)rgba_len; (void)atlas_width; (void)atlas_height;
    (void)indirection_rgba; (void)indirection_len; (void)indirection_width; (void)indirection_height;
    return -99;
}

int32_t pora_metal_upload_svt_normal_atlas(
    const uint8_t *normal_rgba,
    size_t normal_len,
    uint32_t width,
    uint32_t height
) {
    (void)normal_rgba; (void)normal_len; (void)width; (void)height;
    return -99;
}

int32_t pora_metal_upload_particle_emitters(
    const PoraParticleEmitterGpu *emitters,
    size_t emitter_count
) {
    (void)emitters; (void)emitter_count;
    return -99;
}

int32_t pora_metal_upload_skin_weights(
    const PoraSkinWeightGpu *weights,
    size_t weight_count
) {
    (void)weights; (void)weight_count;
    return -99;
}

int32_t pora_metal_upload_bone_palettes(
    const PoraBoneMatGpu *bones,
    size_t bone_count
) {
    (void)bones; (void)bone_count;
    return -99;
}

int32_t pora_metal_upload_sdf_occluders(
    const PoraSdfOccluderGpu *occluders,
    size_t occluder_count
) {
    (void)occluders; (void)occluder_count;
    return -99;
}

int32_t pora_metal_upload_nanite_dag(
    const PoraNaniteClusterGpu *clusters,
    size_t cluster_count,
    const uint32_t *packed_tris,
    size_t tri_count,
    const PoraNanitePrevInstanceGpu *prev_instances,
    size_t prev_instance_count
) {
    (void)clusters; (void)cluster_count;
    (void)packed_tris; (void)tri_count;
    (void)prev_instances; (void)prev_instance_count;
    return -99;
}

int32_t pora_metal_upload_nb_svt_atlas(
    const PoraNbSvtBlockGpu *blocks,
    size_t block_count,
    uint32_t blocks_w,
    uint32_t blocks_h,
    const PoraNbSvtWeightsGpu *weights,
    size_t weight_count
) {
    (void)blocks; (void)block_count; (void)blocks_w; (void)blocks_h;
    (void)weights; (void)weight_count;
    return -99;
}

int32_t pora_metal_verify_gpu_cloth(uint32_t steps) {
    (void)steps;
    return -99;
}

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

uint64_t pora_metal_win_open(uint32_t width, uint32_t height, const char *title, uint32_t activate_app, uint32_t present) {
    (void)present;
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

void pora_metal_win_capture_pointer(uint64_t win_handle, uint32_t capture) { (void)win_handle; (void)capture; }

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

uint64_t pora_metal_last_error(uint8_t *dst, size_t dst_len) {
    const char *msg = "Metal is only available on macOS";
    size_t len = strlen(msg);
    if (len > dst_len) len = dst_len;
    if (dst && len > 0) memcpy(dst, msg, len);
    return (uint64_t)len;
}

int32_t pora_metal_validate_shader_dir(const char *shader_dir) {
    (void)shader_dir;
    return -99;
}

int32_t pora_metal_can_trace(void) { return 0; }
int32_t pora_metal_use_metalfx(void) { return 0; }
int32_t pora_metal_upload_ray_meshes(const uint32_t *meshes, size_t count) { (void)meshes; (void)count; return -99; }

int32_t pora_metal_set_lamp_shadows(const PoraLampDrawGpu *draws, size_t draw_count, const PoraDrawInstance *instances, size_t instance_count) {
    (void)draws; (void)draw_count; (void)instances; (void)instance_count;
    return -99;
}

int32_t pora_metal_set_flat_layer(const PoraFlatQuadGpu *quads, size_t quad_count, const uint32_t *art, size_t art_count) {
    (void)quads; (void)quad_count; (void)art; (void)art_count;
    return -99;
}
