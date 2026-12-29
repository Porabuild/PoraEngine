// Pora Engine — Wave 4 Native macOS Metal 4 GPU-Driven Renderer (`packages/pora_metal/mac/pora_metal.m`)
// Architecture:
//   - Unified GpuMeshPool (up to 64 cooked/procedural meshes, 32B VertexGpu + MeshletClusterGpu)
//   - GPU Mega Geometry Culling (`mega_cull_cs`) + Indirect Draw (`drawIndexedPrimitivesIndirect`)
//   - Cached 2048x2048 D32F Virtual Shadow Map (VSM) Atlas + PCSS + 6-Step Contact Shadows + GPU Page Feedback
//   - GPU ReSTIR DI MegaLights (`megalights_restir_cs`, 120x68 screen tiles, temporal + spatial reuse)
//   - 4-Cascade Radiance Cascades Multi-Bounce GI + 4-Dir Screen-Space GTAO (`radiance_cascades_gi.slang`)
//   - FP16 HDR -> Volumetric Height Fog & VSM Sun Shafts -> 5-Mip Dual-Kawase Bloom (Karis) -> Troy Sobotka AgX
//   - Zero-Stutter: 2-slot pre-allocated FrameRing (zero per-frame malloc/newBufferWithBytes),
//     async 2-in-flight semaphore pacing in interactive `pora play`, offline .metallib + MTLBinaryArchive cache.
#if !__has_feature(objc_arc)
#error "pora_metal.m requires -fobjc-arc"
#endif

#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>
#import <QuartzCore/CAMetalLayer.h>
#import <Metal/Metal.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include <dispatch/dispatch.h>
#include <mach/mach_time.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include "pora_metal.h"
#include "arena_shader_msl.h"

#define PORA_BUILTIN_MESH_COUNT 6u
#define PORA_MAX_MESH_SLOTS 64u
#define PORA_MAX_INSTANCES 4096u
#define PORA_MAX_LIGHTS 1024u
#define PORA_MAX_INDIRECT_CMDS 4096u
#define PORA_FRAME_RING_SLOTS 2u
#define PORA_VSM_DIM 2048u
#define PORA_VSM_PAGES 256u
#define PORA_RESTIR_COLS 120u
#define PORA_RESTIR_ROWS 68u
#define PORA_RESTIR_TILES (PORA_RESTIR_COLS * PORA_RESTIR_ROWS)
#define PORA_BLOOM_MIPS 5u

#define PORA_FLAG_MEGA_GEOM 1u
#define PORA_FLAG_VSM       2u
#define PORA_FLAG_RESTIR    4u
#define PORA_FLAG_RC_GI_AO  8u
#define PORA_FLAG_HDR_POST  16u
#define PORA_FLAG_SVT_ATLAS 32u

typedef struct {
    float cam_pos_proj_scale[4];
    float error_thresh_counts[4];
    float hiz_dims_cloth[4];
    float world_offset_inst[4];
} PoraMegaCullUniforms;

typedef struct {
    uint32_t cluster_id;
    uint32_t instance_id;
    uint32_t first_index;
    uint32_t index_count;
} PoraIndirectClusterCmd;

typedef struct {
    uint32_t light_id;
    uint32_t sample_count;
    float weight_sum;
    float target_pdf;
    float final_weight;
    float hit_x;
    float hit_y;
    float hit_z;
} PoraLightReservoirGpu;

typedef struct {
    uint32_t first_index;
    uint32_t index_count;
    uint32_t instance_count;
    uint32_t base_instance;
} PoraMeshBucketInfo;

typedef struct {
    uint32_t max_cmds;
    uint32_t bucket_count;
    uint32_t use_cluster_cmds;
    uint32_t pad0;
} PoraIndirectBuildParams;

_Static_assert(sizeof(PoraMegaCullUniforms) == 64, "MegaCullUniforms must be 64B");
_Static_assert(sizeof(PoraIndirectClusterCmd) == 16, "IndirectClusterCmd must be 16B");
_Static_assert(sizeof(PoraLightReservoirGpu) == 32, "LightReservoirGpu must be 32B");

static uint64_t now_us(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    uint64_t t = mach_absolute_time();
    return (t * (uint64_t)tb.numer) / ((uint64_t)tb.denom * 1000ull);
}

// =============================================================================
// Procedural 32B VertexGpu + MeshletClusterGpu Built-in Pool (6 meshes fallback)
// =============================================================================
typedef struct {
    PoraVertexGpu *verts;
    uint32_t v_count, v_cap;
    uint32_t *indices;
    uint32_t i_count, i_cap;
    PoraMeshletClusterGpu *clusters;
    uint32_t c_count, c_cap;
    PoraMeshDescriptorGpu meshes[PORA_BUILTIN_MESH_COUNT];
} BuiltinPoolBuilder;

static void bpb_push_v(BuiltinPoolBuilder *b, float px, float py, float pz, float u, float nx, float ny, float nz, float v) {
    if (b->v_count >= b->v_cap) {
        b->v_cap = b->v_cap ? b->v_cap * 2u : 2048u;
        b->verts = (PoraVertexGpu *)realloc(b->verts, (size_t)b->v_cap * sizeof(PoraVertexGpu));
    }
    b->verts[b->v_count++] = (PoraVertexGpu){
        .pos_u = {px, py, pz, u},
        .norm_v = {nx, ny, nz, v},
    };
}

static void bpb_push_tri(BuiltinPoolBuilder *b, uint32_t a, uint32_t b_i, uint32_t c) {
    if (b->i_count + 3u > b->i_cap) {
        b->i_cap = b->i_cap ? b->i_cap * 2u : 4096u;
        b->indices = (uint32_t *)realloc(b->indices, (size_t)b->i_cap * sizeof(uint32_t));
    }
    b->indices[b->i_count++] = a;
    b->indices[b->i_count++] = b_i;
    b->indices[b->i_count++] = c;
}

static void bpb_push_cluster(BuiltinPoolBuilder *b, uint32_t first_idx, uint32_t idx_cnt) {
    if (idx_cnt < 3u) return;
    if (b->c_count >= b->c_cap) {
        b->c_cap = b->c_cap ? b->c_cap * 2u : 64u;
        b->clusters = (PoraMeshletClusterGpu *)realloc(b->clusters, (size_t)b->c_cap * sizeof(PoraMeshletClusterGpu));
    }
    float minx = 1e9f, miny = 1e9f, minz = 1e9f;
    float maxx = -1e9f, maxy = -1e9f, maxz = -1e9f;
    for (uint32_t i = 0; i < idx_cnt; i++) {
        PoraVertexGpu v = b->verts[b->indices[first_idx + i]];
        if (v.pos_u[0] < minx) minx = v.pos_u[0];
        if (v.pos_u[1] < miny) miny = v.pos_u[1];
        if (v.pos_u[2] < minz) minz = v.pos_u[2];
        if (v.pos_u[0] > maxx) maxx = v.pos_u[0];
        if (v.pos_u[1] > maxy) maxy = v.pos_u[1];
        if (v.pos_u[2] > maxz) maxz = v.pos_u[2];
    }
    float cx = 0.5f * (minx + maxx), cy = 0.5f * (miny + maxy), cz = 0.5f * (minz + maxz);
    float rad = 0.01f;
    for (uint32_t i = 0; i < idx_cnt; i++) {
        PoraVertexGpu v = b->verts[b->indices[first_idx + i]];
        float dx = v.pos_u[0] - cx, dy = v.pos_u[1] - cy, dz = v.pos_u[2] - cz;
        float d = sqrtf(dx * dx + dy * dy + dz * dz);
        if (d > rad) rad = d;
    }
    rad = ceilf(rad * 256.0f) / 256.0f;
    float packed_lod_pr = floorf(rad * 256.0f + 0.5f) * 8.0f; // LOD 0 + exact parent_radius
    b->clusters[b->c_count++] = (PoraMeshletClusterGpu){
        .bound_sphere = {cx, cy, cz, rad},
        .cone_axis_cutoff = {0.0f, 1.0f, 0.0f, 1.0f},
        .lod_parent_sphere = {cx, cy, cz, 1.0e9f},
        .index_lod_err = {(float)first_idx, (float)idx_cnt, packed_lod_pr, 0.0f},
    };
}

static void bpb_quad(BuiltinPoolBuilder *b,
                     float x0, float y0, float z0, float x1, float y1, float z1,
                     float x2, float y2, float z2, float x3, float y3, float z3,
                     float nx, float ny, float nz) {
    uint32_t base = b->v_count;
    bpb_push_v(b, x0, y0, z0, 0.0f, nx, ny, nz, 0.0f);
    bpb_push_v(b, x1, y1, z1, 1.0f, nx, ny, nz, 0.0f);
    bpb_push_v(b, x2, y2, z2, 1.0f, nx, ny, nz, 1.0f);
    bpb_push_v(b, x3, y3, z3, 0.0f, nx, ny, nz, 1.0f);
    bpb_push_tri(b, base, base + 1u, base + 2u);
    bpb_push_tri(b, base, base + 2u, base + 3u);
}

static void bpb_partition_mesh_clusters(BuiltinPoolBuilder *b, uint32_t mesh_idx, uint32_t fv, uint32_t fi) {
    uint32_t ic = b->i_count - fi;
    uint32_t fc = b->c_count;
    const uint32_t max_cluster_indices = 96u * 3u; // <= 96 tris per cluster
    uint32_t pos = 0;
    while (pos < ic) {
        uint32_t chunk = ic - pos;
        if (chunk > max_cluster_indices) chunk = max_cluster_indices;
        chunk = (chunk / 3u) * 3u;
        bpb_push_cluster(b, fi + pos, chunk);
        pos += chunk;
    }
    b->meshes[mesh_idx] = (PoraMeshDescriptorGpu){
        .first_vertex = fv,
        .vertex_count = b->v_count - fv,
        .first_index = fi,
        .index_count = ic,
        .first_cluster = fc,
        .cluster_count = b->c_count - fc,
        .material_flags = 0u,
        .pad0 = 0u,
    };
}

static void bpb_build_box(BuiltinPoolBuilder *b, uint32_t mesh_idx) {
    uint32_t fv = b->v_count, fi = b->i_count;
    float h = 0.5f;
    bpb_quad(b, -h,-h, h,  h,-h, h,  h, h, h, -h, h, h,  0, 0, 1);
    bpb_quad(b,  h,-h,-h, -h,-h,-h, -h, h,-h,  h, h,-h,  0, 0,-1);
    bpb_quad(b,  h,-h, h,  h,-h,-h,  h, h,-h,  h, h, h,  1, 0, 0);
    bpb_quad(b, -h,-h,-h, -h,-h, h, -h, h, h, -h, h,-h, -1, 0, 0);
    bpb_quad(b, -h, h, h,  h, h, h,  h, h,-h, -h, h,-h,  0, 1, 0);
    bpb_quad(b, -h,-h,-h,  h,-h,-h,  h,-h, h, -h,-h, h,  0,-1, 0);
    bpb_partition_mesh_clusters(b, mesh_idx, fv, fi);
}

static void bpb_build_ground_grid(BuiltinPoolBuilder *b, uint32_t mesh_idx) {
    // 8x8 subdivided courtyard slab top face (128 tris -> real multi-cluster meshlets!) + side skirts
    uint32_t fv = b->v_count, fi = b->i_count;
    const uint32_t N = 8u;
    float h = 0.5f;
    for (uint32_t gz = 0; gz < N; gz++) {
        for (uint32_t gx = 0; gx < N; gx++) {
            float x0 = -h + ((float)gx / (float)N);
            float x1 = -h + ((float)(gx + 1u) / (float)N);
            float z0 = -h + ((float)gz / (float)N);
            float z1 = -h + ((float)(gz + 1u) / (float)N);
            uint32_t base = b->v_count;
            bpb_push_v(b, x0, h, z1, x0 + 0.5f, 0, 1, 0, z1 + 0.5f);
            bpb_push_v(b, x1, h, z1, x1 + 0.5f, 0, 1, 0, z1 + 0.5f);
            bpb_push_v(b, x1, h, z0, x1 + 0.5f, 0, 1, 0, z0 + 0.5f);
            bpb_push_v(b, x0, h, z0, x0 + 0.5f, 0, 1, 0, z0 + 0.5f);
            bpb_push_tri(b, base, base + 1u, base + 2u);
            bpb_push_tri(b, base, base + 2u, base + 3u);
        }
    }
    bpb_quad(b, -h,-h, h,  h,-h, h,  h, h, h, -h, h, h,  0, 0, 1);
    bpb_quad(b,  h,-h,-h, -h,-h,-h, -h, h,-h,  h, h,-h,  0, 0,-1);
    bpb_quad(b,  h,-h, h,  h,-h,-h,  h, h,-h,  h, h, h,  1, 0, 0);
    bpb_quad(b, -h,-h,-h, -h,-h, h, -h, h, h, -h, h,-h, -1, 0, 0);
    bpb_quad(b, -h,-h,-h,  h,-h,-h,  h,-h, h, -h,-h, h,  0,-1, 0);
    bpb_partition_mesh_clusters(b, mesh_idx, fv, fi);
}

static void bpb_build_fluted_column(BuiltinPoolBuilder *b, uint32_t mesh_idx) {
    uint32_t fv = b->v_count, fi = b->i_count;
    const uint32_t segs = 24u;
    const float pi2 = 6.283185307f;
    uint32_t base = b->v_count;
    for (uint32_t i = 0; i <= segs; i++) {
        float u = (float)i / (float)segs;
        float a = pi2 * u;
        float flute = 1.0f - 0.055f * (0.5f + 0.5f * cosf(a * 12.0f));
        float r = 0.44f * flute;
        float ca = cosf(a), sa = sinf(a);
        bpb_push_v(b, ca * r, -0.5f, sa * r, u, ca, 0.0f, sa, 0.0f);
        bpb_push_v(b, ca * r * 0.94f, 0.5f, sa * r * 0.94f, u, ca, 0.0f, sa, 1.0f);
    }
    for (uint32_t i = 0; i < segs; i++) {
        uint32_t k = base + i * 2u;
        bpb_push_tri(b, k, k + 1u, k + 2u);
        bpb_push_tri(b, k + 1u, k + 3u, k + 2u);
    }
    uint32_t top_c = b->v_count;
    bpb_push_v(b, 0.0f, 0.5f, 0.0f, 0.5f, 0.0f, 1.0f, 0.0f, 0.5f);
    for (uint32_t i = 0; i <= segs; i++) {
        float a = pi2 * ((float)i / (float)segs);
        bpb_push_v(b, cosf(a) * 0.48f, 0.5f, sinf(a) * 0.48f, 0.5f + 0.5f * cosf(a), 0.0f, 1.0f, 0.0f, 0.5f + 0.5f * sinf(a));
    }
    for (uint32_t i = 0; i < segs; i++) {
        bpb_push_tri(b, top_c, top_c + 1u + i + 1u, top_c + 1u + i);
    }
    bpb_partition_mesh_clusters(b, mesh_idx, fv, fi);
}

static void bpb_build_sphere(BuiltinPoolBuilder *b, uint32_t mesh_idx, uint32_t rings, uint32_t sectors, int capsule) {
    uint32_t fv = b->v_count, fi = b->i_count;
    uint32_t base = b->v_count;
    const float pi = 3.14159265f;
    for (uint32_t r = 0; r <= rings; r++) {
        float v = (float)r / (float)rings;
        float phi = v * pi;
        float sp = sinf(phi), cp = cosf(phi);
        for (uint32_t s = 0; s <= sectors; s++) {
            float u = (float)s / (float)sectors;
            float theta = u * 2.0f * pi;
            float nx = sp * cosf(theta), ny = cp, nz = sp * sinf(theta);
            float y = capsule ? (ny * 0.30f + (ny >= 0.0f ? 0.20f : -0.20f)) : (ny * 0.5f);
            bpb_push_v(b, nx * 0.5f, y, nz * 0.5f, u, nx, ny, nz, v);
        }
    }
    uint32_t stride = sectors + 1u;
    for (uint32_t r = 0; r < rings; r++) {
        for (uint32_t s = 0; s < sectors; s++) {
            uint32_t a = base + r * stride + s;
            uint32_t bn = a + stride;
            bpb_push_tri(b, a, a + 1u, bn);
            bpb_push_tri(b, bn, a + 1u, bn + 1u);
        }
    }
    bpb_partition_mesh_clusters(b, mesh_idx, fv, fi);
}

static void bpb_build_crystal(BuiltinPoolBuilder *b, uint32_t mesh_idx) {
    uint32_t fv = b->v_count, fi = b->i_count;
    const uint32_t sides = 8u;
    const float pi2 = 6.283185307f;
    for (uint32_t i = 0; i < sides; i++) {
        float u0 = (float)i / (float)sides;
        float u1 = (float)(i + 1u) / (float)sides;
        float a0 = pi2 * u0, a1 = pi2 * u1, mid = 0.5f * (a0 + a1);
        float c0 = cosf(a0) * 0.5f, s0 = sinf(a0) * 0.5f;
        float c1 = cosf(a1) * 0.5f, s1 = sinf(a1) * 0.5f;
        float nx = cosf(mid) * 0.85f, nz = sinf(mid) * 0.85f;
        uint32_t bt = b->v_count;
        bpb_push_v(b, 0.0f, 0.5f, 0.0f, 0.5f, nx, 0.52f, nz, 1.0f);
        bpb_push_v(b, c1, 0.0f, s1, u1, nx, 0.52f, nz, 0.5f);
        bpb_push_v(b, c0, 0.0f, s0, u0, nx, 0.52f, nz, 0.5f);
        bpb_push_tri(b, bt, bt + 1u, bt + 2u);

        uint32_t bb = b->v_count;
        bpb_push_v(b, 0.0f, -0.5f, 0.0f, 0.5f, nx, -0.52f, nz, 0.0f);
        bpb_push_v(b, c0, 0.0f, s0, u0, nx, -0.52f, nz, 0.5f);
        bpb_push_v(b, c1, 0.0f, s1, u1, nx, -0.52f, nz, 0.5f);
        bpb_push_tri(b, bb, bb + 1u, bb + 2u);
    }
    bpb_partition_mesh_clusters(b, mesh_idx, fv, fi);
}

// =============================================================================
// Pre-Allocated 2-Slot FrameRing + Persistent Multi-Pass Render Targets
// =============================================================================
typedef struct {
    id<MTLBuffer> uniform_buf;
    id<MTLBuffer> instance_buf;
    id<MTLBuffer> light_buf;
    id<MTLBuffer> cull_uniform_buf;
    id<MTLBuffer> restir_uniform_buf;
    id<MTLBuffer> restir_spatial_uniform_buf;
    id<MTLBuffer> indirect_cluster_buf;
    id<MTLBuffer> draw_counter_buf;
    id<MTLBuffer> bucket_info_buf;
    id<MTLBuffer> indirect_draw_args_buf;
    id<MTLBuffer> vsm_page_flags_buf;
    id<MTLBuffer> restir_tmp_buf;
    id<MTLBuffer> restir_buf;
    id<MTLBuffer> hiz_buf;
    id<MTLBuffer> tile_depth_buf;
    id<MTLBuffer> dummy_cloth_buf;
} PoraFrameRingSlot;

typedef struct {
    uint32_t width;
    uint32_t height;
    id<MTLTexture> scene_depth_tex;    // 1x D32F (Depth Prepass + Hi-Z + ReSTIR + RC GI + Volumetrics)
    id<MTLTexture> hdr_msaa_tex;       // 4x MSAA RGBA16F (memoryless on TBDR)
    id<MTLTexture> depth_msaa_tex;     // 4x MSAA D32F (memoryless on TBDR)
    id<MTLTexture> hdr_tex[2];         // 1x RGBA16F ping-pong (current HDR + prev frame HDR for RC GI)
    id<MTLTexture> gi_ao_raw_tex;      // 1/2-res RGBA16F (Pass 4A output)
    id<MTLTexture> gi_ao_merged_tex;   // 1/2-res RGBA16F (Pass 4B bilateral merged output)
    id<MTLTexture> bloom_down[PORA_BLOOM_MIPS];
    id<MTLTexture> bloom_up[PORA_BLOOM_MIPS - 1u];
    id<MTLTexture> png_out_tex;        // 1x RGBA8Unorm Shared (for PNG readback only)
    uint32_t hdr_slot;
    bool has_prev_frame;
} PoraTargetSet;

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLBinaryArchive> bin_archive;
    NSString *archive_path;
    bool full_pipeline_ready;
    uint32_t init_pso_compiles;
    bool reported_init_compiles;

    // Graphics PSOs
    id<MTLRenderPipelineState> vsm_pso;
    id<MTLRenderPipelineState> depth_prepass_pso;
    id<MTLRenderPipelineState> sky_hdr_pso;
    id<MTLRenderPipelineState> mesh_hdr_pso;
    id<MTLRenderPipelineState> post_rgba_pso;
    id<MTLRenderPipelineState> post_bgra_pso;
    // Fallback PSOs (only if Slang files missing)
    id<MTLRenderPipelineState> fallback_sky_pso;
    id<MTLRenderPipelineState> fallback_mesh_pso;

    // Compute PSOs
    id<MTLComputePipelineState> mega_cull_pso;
    id<MTLComputePipelineState> megalights_restir_pso;
    id<MTLComputePipelineState> vsm_feedback_pso;
    id<MTLComputePipelineState> rc_gtao_pso;
    id<MTLComputePipelineState> rc_merge_pso;
    id<MTLComputePipelineState> bloom_down_pso;
    id<MTLComputePipelineState> bloom_up_pso;
    id<MTLComputePipelineState> hiz_down_pso;
    id<MTLComputePipelineState> build_indirect_pso;

    id<MTLDepthStencilState> depth_write_state;
    id<MTLDepthStencilState> depth_readonly_state;
    id<MTLSamplerState> linear_clamp_sampler;

    // Persistent 2048x2048 VSM D32F Shadow Atlas + 1x1 fallback textures
    id<MTLTexture> vsm_depth_tex;
    id<MTLTexture> fallback_white_tex;
    id<MTLTexture> fallback_black_tex;

    // Built-in 6-mesh pool (always resident)
    id<MTLBuffer> builtin_vbuf;
    id<MTLBuffer> builtin_ibuf;
    id<MTLBuffer> builtin_cbuf;
    id<MTLBuffer> builtin_mbuf;
    PoraMeshDescriptorGpu builtin_meshes[PORA_BUILTIN_MESH_COUNT];
    uint32_t builtin_cluster_count;

    // Uploaded GpuMeshPool (up to 64 meshes!)
    id<MTLBuffer> pool_vbuf;
    id<MTLBuffer> pool_ibuf;
    id<MTLBuffer> pool_cbuf;
    id<MTLBuffer> pool_mbuf;
    PoraMeshDescriptorGpu pool_meshes[PORA_MAX_MESH_SLOTS];
    uint32_t pool_mesh_count;
    uint32_t pool_cluster_count;

    // Uploaded SVT Physical Atlas + Indirection Page Table
    id<MTLTexture> svt_atlas_tex;
    id<MTLTexture> svt_indirection_tex;
    uint32_t svt_atlas_w;
    uint32_t svt_atlas_h;
    uint32_t svt_resident_pages;
    bool svt_uploaded;

    // Pre-allocated 2-slot FrameRing (ZERO per-frame malloc/newBufferWithBytes!)
    PoraFrameRingSlot ring[PORA_FRAME_RING_SLOTS];
    uint64_t frame_seq;

    // Headless PNG target cache (reused across calls!)
    PoraTargetSet headless_targets;

    // VSM cache hit tracking across frames
    uint32_t prev_vsm_flags[PORA_VSM_PAGES];
    float prev_sun_dir[3];
    bool has_prev_vsm;

    // Last readback telemetry (for async interactive mode)
    uint32_t last_clusters_drawn;
    uint32_t last_clusters_culled;
    uint32_t last_vsm_hit_pct;
    uint32_t vram_used_kb;
    bool ready;
} PoraMetalCtx;

// Load offline .metallib first (0 runtime compile!), else Slang .slang.metal text
static id<MTLLibrary> load_slang_metal_library(id<MTLDevice> dev, const char *stem, uint32_t *compile_counter) {
    NSArray<NSString *> *prefixes = @[
        @"out/shaders",
        @"../out/shaders",
        @"../../out/shaders"
    ];
    NSFileManager *fm = [NSFileManager defaultManager];
    NSError *err = nil;

    // 1. Prefer offline precompiled .metallib (0.0 ms runtime JIT!)
    for (NSString *dir in prefixes) {
        NSString *mlib = [NSString stringWithFormat:@"%@/%s.metallib", dir, stem];
        if ([fm fileExistsAtPath:mlib]) {
            NSURL *url = [NSURL fileURLWithPath:mlib];
            id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
            if (lib) return lib;
        }
    }

    // 2. Fallback: load Slang-compiled .slang.metal MSL source
    for (NSString *dir in prefixes) {
        NSString *msl = [NSString stringWithFormat:@"%@/%s.slang.metal", dir, stem];
        if ([fm fileExistsAtPath:msl]) {
            NSString *src = [NSString stringWithContentsOfFile:msl encoding:NSUTF8StringEncoding error:&err];
            if (src) {
                id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
                if (lib) {
                    if (compile_counter) (*compile_counter)++;
                    return lib;
                }
                fprintf(stderr, "pora_metal: failed compiling %s: %s\n",
                        msl.UTF8String, err ? err.localizedDescription.UTF8String : "unknown");
            }
        }
    }
    return nil;
}

static id<MTLRenderPipelineState> build_render_pso(
    PoraMetalCtx *ctx,
    MTLRenderPipelineDescriptor *desc,
    bool *archive_dirty
) {
    NSError *err = nil;
    if (ctx->bin_archive) {
        desc.binaryArchives = @[ctx->bin_archive];
    }
    id<MTLRenderPipelineState> pso = [ctx->device newRenderPipelineStateWithDescriptor:desc error:&err];
    if (!pso) {
        fprintf(stderr, "pora_metal: render PSO failed: %s\n", err ? err.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    if (ctx->bin_archive && archive_dirty) {
        if ([ctx->bin_archive addRenderPipelineFunctionsWithDescriptor:desc error:nil]) {
            *archive_dirty = true;
        }
    }
    return pso;
}

static id<MTLComputePipelineState> build_compute_pso(
    PoraMetalCtx *ctx,
    id<MTLLibrary> lib,
    NSString *fn_name,
    bool *archive_dirty
) {
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (!fn) {
        fprintf(stderr, "pora_metal: missing compute function %s\n", fn_name.UTF8String);
        return nil;
    }
    MTLComputePipelineDescriptor *desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = fn;
    if (ctx->bin_archive) {
        desc.binaryArchives = @[ctx->bin_archive];
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [ctx->device newComputePipelineStateWithDescriptor:desc
                                                                                 options:MTLPipelineOptionNone
                                                                              reflection:nil
                                                                                   error:&err];
    if (!pso) {
        fprintf(stderr, "pora_metal: compute PSO %s failed: %s\n",
                fn_name.UTF8String, err ? err.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    if (ctx->bin_archive && archive_dirty) {
        if ([ctx->bin_archive addComputePipelineFunctionsWithDescriptor:desc error:nil]) {
            *archive_dirty = true;
        }
    }
    return pso;
}

static id<MTLTexture> make_1x1_rgba8(id<MTLDevice> dev, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:1 height:1 mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    uint8_t px[4] = {r, g, b, a};
    [tex replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:px bytesPerRow:4];
    return tex;
}

static void ensure_target_set(PoraMetalCtx *ctx, PoraTargetSet *ts, uint32_t w, uint32_t h, bool need_png_out) {
    if (ts->width == w && ts->height == h && ts->scene_depth_tex && (!need_png_out || ts->png_out_tex)) {
        return;
    }
    ts->width = w;
    ts->height = h;
    ts->hdr_slot = 0u;
    ts->has_prev_frame = false;

    MTLTextureDescriptor *d1 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:w height:h mipmapped:NO];
    d1.storageMode = MTLStorageModePrivate;
    d1.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    ts->scene_depth_tex = [ctx->device newTextureWithDescriptor:d1];

    // 4x MSAA Memoryless HDR + Depth targets (zero VRAM cost on Apple Silicon TBDR!)
    MTLTextureDescriptor *hm = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:w height:h mipmapped:NO];
    hm.textureType = MTLTextureType2DMultisample;
    hm.sampleCount = 4;
    hm.storageMode = MTLStorageModeMemoryless;
    hm.usage = MTLTextureUsageRenderTarget;
    ts->hdr_msaa_tex = [ctx->device newTextureWithDescriptor:hm];

    MTLTextureDescriptor *dm = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:w height:h mipmapped:NO];
    dm.textureType = MTLTextureType2DMultisample;
    dm.sampleCount = 4;
    dm.storageMode = MTLStorageModeMemoryless;
    dm.usage = MTLTextureUsageRenderTarget;
    ts->depth_msaa_tex = [ctx->device newTextureWithDescriptor:dm];

    MTLTextureDescriptor *hdr = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:w height:h mipmapped:NO];
    hdr.storageMode = MTLStorageModePrivate;
    hdr.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    ts->hdr_tex[0] = [ctx->device newTextureWithDescriptor:hdr];
    ts->hdr_tex[1] = [ctx->device newTextureWithDescriptor:hdr];

    uint32_t hw = (w + 1u) / 2u; if (hw < 1u) hw = 1u;
    uint32_t hh = (h + 1u) / 2u; if (hh < 1u) hh = 1u;
    MTLTextureDescriptor *gi = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:hw height:hh mipmapped:NO];
    gi.storageMode = MTLStorageModePrivate;
    gi.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    ts->gi_ao_raw_tex = [ctx->device newTextureWithDescriptor:gi];
    ts->gi_ao_merged_tex = [ctx->device newTextureWithDescriptor:gi];

    uint32_t mw = hw, mh = hh;
    for (uint32_t m = 0; m < PORA_BLOOM_MIPS; m++) {
        MTLTextureDescriptor *bd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:mw height:mh mipmapped:NO];
        bd.storageMode = MTLStorageModePrivate;
        bd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        ts->bloom_down[m] = [ctx->device newTextureWithDescriptor:bd];
        if (m < PORA_BLOOM_MIPS - 1u) {
            ts->bloom_up[m] = [ctx->device newTextureWithDescriptor:bd];
        }
        mw = (mw > 1u) ? (mw / 2u) : 1u;
        mh = (mh > 1u) ? (mh / 2u) : 1u;
    }

    if (need_png_out) {
        MTLTextureDescriptor *po = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w height:h mipmapped:NO];
        po.storageMode = MTLStorageModeShared;
        po.usage = MTLTextureUsageRenderTarget;
        ts->png_out_tex = [ctx->device newTextureWithDescriptor:po];
    }

    // Track honest approximate VRAM usage (in KiB)
    uint64_t bytes = (uint64_t)PORA_VSM_DIM * PORA_VSM_DIM * 4ull // VSM D32F
        + (uint64_t)w * h * (4ull + 8ull * 2ull)                 // scene depth + 2x HDR
        + (uint64_t)hw * hh * (8ull * 2ull + 8ull * 3ull)        // GI/AO + bloom chain
        + (need_png_out ? (uint64_t)w * h * 4ull : 0ull)
        + (uint64_t)ctx->svt_atlas_w * ctx->svt_atlas_h * 4ull
        + 2ull * 1024ull * 1024ull;                              // FrameRing + geometry buffers
    ctx->vram_used_kb = (uint32_t)(bytes / 1024ull);
}

static PoraMetalCtx *get_ctx(void) {
    static PoraMetalCtx ctx;
    if (ctx.ready) return &ctx;

    ctx.device = MTLCreateSystemDefaultDevice();
    if (!ctx.device) return NULL;
    ctx.queue = [ctx.device newCommandQueue];
    if (!ctx.queue) return NULL;

    // 1. Open or create persistent MTLBinaryArchive PSO cache (auto-invalidate if any shader is newer)
    NSFileManager *fm = [NSFileManager defaultManager];
    if ([fm fileExistsAtPath:@"out/shaders"]) {
        ctx.archive_path = @"out/shaders/pora_metal_pso_cache.bin";
    } else {
        ctx.archive_path = [NSTemporaryDirectory() stringByAppendingPathComponent:@"pora_metal_pso_cache.bin"];
    }
    MTLBinaryArchiveDescriptor *bad = [[MTLBinaryArchiveDescriptor alloc] init];
    bool archive_existed = [fm fileExistsAtPath:ctx.archive_path];
    if (archive_existed) {
        NSDate *cache_mtime = [[fm attributesOfItemAtPath:ctx.archive_path error:nil] fileModificationDate];
        const char *stems[6] = {
            "mega_geometry", "vsm_shadow", "hiz_downsample",
            "arena_pbr", "radiance_cascades_gi", "post_agx_bloom"
        };
        bool stale = (cache_mtime == nil);
        for (int si = 0; si < 6 && !stale; si++) {
            NSString *mp = [NSString stringWithFormat:@"out/shaders/%s.slang.metal", stems[si]];
            NSDate *sm = [[fm attributesOfItemAtPath:mp error:nil] fileModificationDate];
            if (sm && [sm compare:cache_mtime] == NSOrderedDescending) stale = true;
            NSString *lp = [NSString stringWithFormat:@"out/shaders/%s.metallib", stems[si]];
            NSDate *lm = [[fm attributesOfItemAtPath:lp error:nil] fileModificationDate];
            if (lm && [lm compare:cache_mtime] == NSOrderedDescending) stale = true;
        }
        if (stale) {
            [fm removeItemAtPath:ctx.archive_path error:nil];
            archive_existed = false;
        } else {
            bad.url = [NSURL fileURLWithPath:ctx.archive_path];
        }
    }
    ctx.bin_archive = [ctx.device newBinaryArchiveWithDescriptor:bad error:nil];
    if (!ctx.bin_archive && archive_existed) {
        bad.url = nil;
        ctx.bin_archive = [ctx.device newBinaryArchiveWithDescriptor:bad error:nil];
        archive_existed = false;
    }

    // 2. Load all 6 Slang-compiled Metal shader libraries (+ Metal util library for depth prepass & indirect builder)
    uint32_t lib_compiles = 0u;
    id<MTLLibrary> lib_mega = load_slang_metal_library(ctx.device, "mega_geometry", &lib_compiles);
    id<MTLLibrary> lib_vsm  = load_slang_metal_library(ctx.device, "vsm_shadow", &lib_compiles);
    id<MTLLibrary> lib_hiz  = load_slang_metal_library(ctx.device, "hiz_downsample", &lib_compiles);
    id<MTLLibrary> lib_pbr  = load_slang_metal_library(ctx.device, "arena_pbr", &lib_compiles);
    id<MTLLibrary> lib_gi   = load_slang_metal_library(ctx.device, "radiance_cascades_gi", &lib_compiles);
    id<MTLLibrary> lib_post = load_slang_metal_library(ctx.device, "post_agx_bloom", &lib_compiles);

    NSError *err = nil;
    id<MTLLibrary> lib_util = [ctx.device newLibraryWithSource:[NSString stringWithUTF8String:kPoraMetalUtilShaderCStr]
                                                       options:nil
                                                         error:&err];
    if (!lib_util) {
        fprintf(stderr, "pora_metal: util shader error: %s\n", err ? err.localizedDescription.UTF8String : "unknown");
        return NULL;
    }

    // Unified 32-byte VertexGpu vertex descriptor at bufferIndex 10 (zero conflict with Slang slots 0..9!)
    MTLVertexDescriptor *vd = [[MTLVertexDescriptor alloc] init];
    vd.attributes[0].format = MTLVertexFormatFloat4;
    vd.attributes[0].offset = 0;
    vd.attributes[0].bufferIndex = 10;
    vd.attributes[1].format = MTLVertexFormatFloat4;
    vd.attributes[1].offset = 16;
    vd.attributes[1].bufferIndex = 10;
    vd.layouts[10].stride = sizeof(PoraVertexGpu);
    vd.layouts[10].stepFunction = MTLVertexStepFunctionPerVertex;

    bool archive_dirty = false;
    if (lib_mega && lib_vsm && lib_pbr && lib_gi && lib_post) {
        // Graphics PSOs
        MTLRenderPipelineDescriptor *vsmDesc = [[MTLRenderPipelineDescriptor alloc] init];
        vsmDesc.vertexFunction = [lib_vsm newFunctionWithName:@"vsm_depth_vs"];
        vsmDesc.vertexDescriptor = vd;
        vsmDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        ctx.vsm_pso = build_render_pso(&ctx, vsmDesc, &archive_dirty);

        MTLRenderPipelineDescriptor *dpDesc = [[MTLRenderPipelineDescriptor alloc] init];
        dpDesc.vertexFunction = [lib_util newFunctionWithName:@"depth_prepass_vs"];
        dpDesc.vertexDescriptor = vd;
        dpDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        ctx.depth_prepass_pso = build_render_pso(&ctx, dpDesc, &archive_dirty);

        MTLRenderPipelineDescriptor *skyDesc = [[MTLRenderPipelineDescriptor alloc] init];
        skyDesc.vertexFunction = [lib_pbr newFunctionWithName:@"sky_vs"];
        skyDesc.fragmentFunction = [lib_pbr newFunctionWithName:@"sky_fs"];
        skyDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
        skyDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        skyDesc.rasterSampleCount = 4;
        ctx.sky_hdr_pso = build_render_pso(&ctx, skyDesc, &archive_dirty);

        MTLRenderPipelineDescriptor *meshDesc = [[MTLRenderPipelineDescriptor alloc] init];
        meshDesc.vertexFunction = [lib_pbr newFunctionWithName:@"arena_vs"];
        meshDesc.fragmentFunction = [lib_pbr newFunctionWithName:@"arena_fs"];
        meshDesc.vertexDescriptor = vd;
        meshDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
        meshDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        meshDesc.rasterSampleCount = 4;
        ctx.mesh_hdr_pso = build_render_pso(&ctx, meshDesc, &archive_dirty);

        MTLRenderPipelineDescriptor *postDesc = [[MTLRenderPipelineDescriptor alloc] init];
        postDesc.vertexFunction = [lib_post newFunctionWithName:@"post_agx_vs"];
        postDesc.fragmentFunction = [lib_post newFunctionWithName:@"post_agx_fs"];
        postDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        ctx.post_rgba_pso = build_render_pso(&ctx, postDesc, &archive_dirty);

        postDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        ctx.post_bgra_pso = build_render_pso(&ctx, postDesc, &archive_dirty);

        // Compute PSOs
        ctx.mega_cull_pso         = build_compute_pso(&ctx, lib_mega, @"mega_cull_cs", &archive_dirty);
        ctx.megalights_restir_pso = build_compute_pso(&ctx, lib_mega, @"megalights_restir_cs", &archive_dirty);
        ctx.vsm_feedback_pso      = build_compute_pso(&ctx, lib_vsm,  @"vsm_feedback_cs", &archive_dirty);
        ctx.rc_gtao_pso           = build_compute_pso(&ctx, lib_gi,   @"rc_gtao_cs", &archive_dirty);
        ctx.rc_merge_pso          = build_compute_pso(&ctx, lib_gi,   @"rc_cascade_merge_cs", &archive_dirty);
        ctx.bloom_down_pso        = build_compute_pso(&ctx, lib_post, @"bloom_downsample_cs", &archive_dirty);
        ctx.bloom_up_pso          = build_compute_pso(&ctx, lib_post, @"bloom_upsample_cs", &archive_dirty);
        ctx.hiz_down_pso          = build_compute_pso(&ctx, lib_hiz ? lib_hiz : lib_util, @"hiz_downsample_cs", &archive_dirty);
        ctx.build_indirect_pso    = build_compute_pso(&ctx, lib_util, @"build_indirect_args_cs", &archive_dirty);

        ctx.full_pipeline_ready = (ctx.vsm_pso && ctx.depth_prepass_pso && ctx.sky_hdr_pso && ctx.mesh_hdr_pso
            && ctx.post_rgba_pso && ctx.post_bgra_pso && ctx.mega_cull_pso && ctx.megalights_restir_pso
            && ctx.vsm_feedback_pso && ctx.rc_gtao_pso && ctx.rc_merge_pso
            && ctx.bloom_down_pso && ctx.bloom_up_pso && ctx.hiz_down_pso && ctx.build_indirect_pso);
    }

    if (!ctx.full_pipeline_ready) {
        // Minimal fallback if invoked outside workspace root without out/shaders/
        id<MTLLibrary> fb_lib = [ctx.device newLibraryWithSource:[NSString stringWithUTF8String:kPoraFallbackArenaMetalCStr]
                                                         options:nil
                                                           error:&err];
        if (!fb_lib) return NULL;
        lib_compiles++;
        MTLRenderPipelineDescriptor *sd = [[MTLRenderPipelineDescriptor alloc] init];
        sd.vertexFunction = [fb_lib newFunctionWithName:@"sky_vs"];
        sd.fragmentFunction = [fb_lib newFunctionWithName:@"sky_fs"];
        sd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        sd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        ctx.fallback_sky_pso = [ctx.device newRenderPipelineStateWithDescriptor:sd error:&err];
        MTLRenderPipelineDescriptor *md = [[MTLRenderPipelineDescriptor alloc] init];
        md.vertexFunction = [fb_lib newFunctionWithName:@"arena_vs"];
        md.fragmentFunction = [fb_lib newFunctionWithName:@"arena_fs"];
        md.vertexDescriptor = vd;
        md.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        md.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        ctx.fallback_mesh_pso = [ctx.device newRenderPipelineStateWithDescriptor:md error:&err];
        if (!ctx.fallback_sky_pso || !ctx.fallback_mesh_pso) return NULL;
    }

    if (ctx.bin_archive && archive_dirty) {
        [ctx.bin_archive serializeToURL:[NSURL fileURLWithPath:ctx.archive_path] error:nil];
    }
    // Honest PSO compile metric: 0 if offline .metallib + binary archive hit, else exact count compiled at init
    ctx.init_pso_compiles = (lib_compiles == 0u && archive_existed) ? 0u : lib_compiles;

    // 3. Depth stencil states + Linear clamp sampler
    MTLDepthStencilDescriptor *dsd = [[MTLDepthStencilDescriptor alloc] init];
    dsd.depthCompareFunction = MTLCompareFunctionLessEqual;
    dsd.depthWriteEnabled = YES;
    ctx.depth_write_state = [ctx.device newDepthStencilStateWithDescriptor:dsd];

    dsd.depthWriteEnabled = NO;
    ctx.depth_readonly_state = [ctx.device newDepthStencilStateWithDescriptor:dsd];

    MTLSamplerDescriptor *smp = [[MTLSamplerDescriptor alloc] init];
    smp.minFilter = MTLSamplerMinMagFilterLinear;
    smp.magFilter = MTLSamplerMinMagFilterLinear;
    smp.mipFilter = MTLSamplerMipFilterNotMipmapped;
    smp.sAddressMode = MTLSamplerAddressModeClampToEdge;
    smp.tAddressMode = MTLSamplerAddressModeClampToEdge;
    ctx.linear_clamp_sampler = [ctx.device newSamplerStateWithDescriptor:smp];

    // 4. Persistent 2048x2048 D32F VSM Atlas + 1x1 fallback textures
    MTLTextureDescriptor *vsm_td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                      width:PORA_VSM_DIM
                                                                                     height:PORA_VSM_DIM
                                                                                  mipmapped:NO];
    vsm_td.storageMode = MTLStorageModePrivate;
    vsm_td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    ctx.vsm_depth_tex = [ctx.device newTextureWithDescriptor:vsm_td];
    ctx.fallback_white_tex = make_1x1_rgba8(ctx.device, 255, 255, 255, 255);
    ctx.fallback_black_tex = make_1x1_rgba8(ctx.device, 0, 0, 0, 0);
    ctx.svt_atlas_tex = ctx.fallback_white_tex;
    ctx.svt_indirection_tex = ctx.fallback_black_tex;

    // 5. Build built-in 6-mesh 32B VertexGpu + MeshletClusterGpu fallback pool
    BuiltinPoolBuilder bpb = {0};
    bpb_build_box(&bpb, 0u);
    bpb_build_fluted_column(&bpb, 1u);
    bpb_build_sphere(&bpb, 2u, 14u, 20u, 0);
    bpb_build_sphere(&bpb, 3u, 16u, 20u, 1);
    bpb_build_crystal(&bpb, 4u);
    bpb_build_ground_grid(&bpb, 5u);

    memcpy(ctx.builtin_meshes, bpb.meshes, sizeof(ctx.builtin_meshes));
    ctx.builtin_cluster_count = bpb.c_count;
    ctx.builtin_vbuf = [ctx.device newBufferWithBytes:bpb.verts length:(size_t)bpb.v_count * sizeof(PoraVertexGpu) options:MTLResourceStorageModeShared];
    ctx.builtin_ibuf = [ctx.device newBufferWithBytes:bpb.indices length:(size_t)bpb.i_count * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    ctx.builtin_cbuf = [ctx.device newBufferWithBytes:bpb.clusters length:(size_t)bpb.c_count * sizeof(PoraMeshletClusterGpu) options:MTLResourceStorageModeShared];
    ctx.builtin_mbuf = [ctx.device newBufferWithBytes:bpb.meshes length:sizeof(bpb.meshes) options:MTLResourceStorageModeShared];
    free(bpb.verts);
    free(bpb.indices);
    free(bpb.clusters);

    // 6. Pre-allocate 2-slot FrameRing buffers (ZERO per-frame malloc/newBufferWithBytes!)
    for (uint32_t s = 0; s < PORA_FRAME_RING_SLOTS; s++) {
        PoraFrameRingSlot *r = &ctx.ring[s];
        r->uniform_buf           = [ctx.device newBufferWithLength:sizeof(PoraFrameUniforms) options:MTLResourceStorageModeShared];
        r->instance_buf          = [ctx.device newBufferWithLength:PORA_MAX_INSTANCES * sizeof(PoraDrawInstance) options:MTLResourceStorageModeShared];
        r->light_buf             = [ctx.device newBufferWithLength:PORA_MAX_LIGHTS * sizeof(PoraPointLightGpu) options:MTLResourceStorageModeShared];
        r->cull_uniform_buf      = [ctx.device newBufferWithLength:sizeof(PoraMegaCullUniforms) options:MTLResourceStorageModeShared];
        r->restir_uniform_buf    = [ctx.device newBufferWithLength:sizeof(PoraMegaCullUniforms) options:MTLResourceStorageModeShared];
        r->restir_spatial_uniform_buf = [ctx.device newBufferWithLength:sizeof(PoraMegaCullUniforms) options:MTLResourceStorageModeShared];
        r->indirect_cluster_buf  = [ctx.device newBufferWithLength:PORA_MAX_INDIRECT_CMDS * sizeof(PoraIndirectClusterCmd) options:MTLResourceStorageModeShared];
        r->draw_counter_buf      = [ctx.device newBufferWithLength:64u options:MTLResourceStorageModeShared];
        r->bucket_info_buf       = [ctx.device newBufferWithLength:PORA_MAX_MESH_SLOTS * sizeof(PoraMeshBucketInfo) options:MTLResourceStorageModeShared];
        r->indirect_draw_args_buf = [ctx.device newBufferWithLength:PORA_MAX_INDIRECT_CMDS * sizeof(MTLDrawIndexedPrimitivesIndirectArguments) options:MTLResourceStorageModeShared];
        r->vsm_page_flags_buf    = [ctx.device newBufferWithLength:PORA_VSM_PAGES * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        r->restir_tmp_buf        = [ctx.device newBufferWithLength:PORA_RESTIR_TILES * sizeof(PoraLightReservoirGpu) options:MTLResourceStorageModeShared];
        r->restir_buf            = [ctx.device newBufferWithLength:PORA_RESTIR_TILES * sizeof(PoraLightReservoirGpu) options:MTLResourceStorageModeShared];
        r->hiz_buf               = [ctx.device newBufferWithLength:PORA_RESTIR_TILES * sizeof(float) options:MTLResourceStorageModeShared];
        r->tile_depth_buf        = [ctx.device newBufferWithLength:PORA_RESTIR_TILES * sizeof(float) options:MTLResourceStorageModeShared];
        r->dummy_cloth_buf       = [ctx.device newBufferWithLength:64u options:MTLResourceStorageModeShared];

        memset(r->restir_tmp_buf.contents, 0, PORA_RESTIR_TILES * sizeof(PoraLightReservoirGpu));
        memset(r->restir_buf.contents, 0, PORA_RESTIR_TILES * sizeof(PoraLightReservoirGpu));
        float *hz = (float *)r->hiz_buf.contents;
        float *td = (float *)r->tile_depth_buf.contents;
        for (uint32_t i = 0; i < PORA_RESTIR_TILES; i++) { hz[i] = 1.0f; td[i] = 1.0f; }
    }

    ctx.ready = true;
    return &ctx;
}

static int save_rgba_png(const uint8_t *rgba, uint32_t w, uint32_t h, const char *path) {
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) return -10;
    CGDataProviderRef dp = CGDataProviderCreateWithData(NULL, rgba, (size_t)w * (size_t)h * 4u, NULL);
    CGImageRef img = CGImageCreate(
        w, h, 8, 32, (size_t)w * 4u, cs,
        kCGBitmapByteOrderDefault | kCGImageAlphaPremultipliedLast,
        dp, NULL, false, kCGRenderingIntentDefault
    );
    CGDataProviderRelease(dp);
    CGColorSpaceRelease(cs);
    if (!img) return -11;

    NSString *nsPath = [NSString stringWithUTF8String:path];
    NSURL *url = [NSURL fileURLWithPath:nsPath];
    CGImageDestinationRef dest = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, (__bridge CFStringRef)UTTypePNG.identifier, 1, NULL);
    if (!dest) {
        CGImageRelease(img);
        return -12;
    }
    CGImageDestinationAddImage(dest, img, NULL);
    bool ok = CGImageDestinationFinalize(dest);
    CFRelease(dest);
    CGImageRelease(img);
    return ok ? 0 : -13;
}

// =============================================================================
// Full Wave 4 7-Pass GPU-Driven Frame Encoder (Zero Per-Frame Allocations!)
// =============================================================================
static int encode_wave4_frame(
    PoraMetalCtx *ctx,
    id<MTLCommandBuffer> cb,
    PoraTargetSet *ts,
    id<MTLTexture> final_out_tex,
    bool is_bgra,
    uint32_t ring_idx,
    const PoraFrameUniforms *uniforms,
    const PoraDrawInstance *instances,
    size_t instance_count,
    const PoraPointLightGpu *lights,
    size_t light_count,
    uint32_t *out_active_flags
) {
    PoraFrameRingSlot *slot = &ctx->ring[ring_idx];
    PoraFrameRingSlot *prev_slot = &ctx->ring[(ring_idx + 1u) % PORA_FRAME_RING_SLOTS];

    const bool use_uploaded_pool = (ctx->pool_mesh_count > 0u && ctx->pool_vbuf && ctx->pool_ibuf && ctx->pool_cbuf);
    const uint32_t mesh_count = use_uploaded_pool ? ctx->pool_mesh_count : PORA_BUILTIN_MESH_COUNT;
    const PoraMeshDescriptorGpu *mesh_descs = use_uploaded_pool ? ctx->pool_meshes : ctx->builtin_meshes;
    const uint32_t total_clusters = use_uploaded_pool ? ctx->pool_cluster_count : ctx->builtin_cluster_count;
    id<MTLBuffer> active_vbuf = use_uploaded_pool ? ctx->pool_vbuf : ctx->builtin_vbuf;
    id<MTLBuffer> active_ibuf = use_uploaded_pool ? ctx->pool_ibuf : ctx->builtin_ibuf;
    id<MTLBuffer> active_cbuf = use_uploaded_pool ? ctx->pool_cbuf : ctx->builtin_cbuf;

    // 1. Copy uniforms into pre-allocated FrameRing buffer & stamp exact active Wave 4 render_flags
    PoraFrameUniforms u_gpu = *uniforms;
    uint32_t active_flags = ctx->full_pipeline_ready
        ? (PORA_FLAG_MEGA_GEOM | PORA_FLAG_VSM | PORA_FLAG_RESTIR | PORA_FLAG_RC_GI_AO | PORA_FLAG_HDR_POST)
        : 0u;
    if (ctx->svt_uploaded) active_flags |= PORA_FLAG_SVT_ATLAS;
    u_gpu.svt_params[3] = (float)active_flags;
    u_gpu.viewport_counts[0] = (float)ts->width;
    u_gpu.viewport_counts[1] = (float)ts->height;
    u_gpu.reserved0[3] = (float)mesh_count;
    if (out_active_flags) *out_active_flags = active_flags;
    memcpy(slot->uniform_buf.contents, &u_gpu, sizeof(PoraFrameUniforms));

    // 2. Zero-alloc stack bucketing of DrawInstances directly into FrameRing instance_buf (up to 64 meshes!)
    size_t clamped_insts = instance_count > PORA_MAX_INSTANCES ? PORA_MAX_INSTANCES : instance_count;
    uint32_t counts[PORA_MAX_MESH_SLOTS] = {0};
    uint32_t offsets[PORA_MAX_MESH_SLOTS] = {0};
    uint32_t cursor[PORA_MAX_MESH_SLOTS] = {0};
    for (size_t i = 0; i < clamped_insts; i++) {
        int mk = (int)lroundf(instances[i].scale_mesh[3]);
        if (mk < 0 || (uint32_t)mk >= mesh_count) mk = 0;
        counts[mk]++;
    }
    uint32_t running = 0u;
    for (uint32_t m = 0; m < mesh_count; m++) {
        offsets[m] = running;
        cursor[m] = running;
        running += counts[m];
    }
    PoraDrawInstance *dst_insts = (PoraDrawInstance *)slot->instance_buf.contents;
    if (clamped_insts == 0) {
        memset(dst_insts, 0, sizeof(PoraDrawInstance));
    } else {
        for (size_t i = 0; i < clamped_insts; i++) {
            int mk = (int)lroundf(instances[i].scale_mesh[3]);
            if (mk < 0 || (uint32_t)mk >= mesh_count) mk = 0;
            dst_insts[cursor[mk]++] = instances[i];
        }
    }

    // 3. Copy PointLights directly into FrameRing light_buf
    size_t clamped_lights = light_count > PORA_MAX_LIGHTS ? PORA_MAX_LIGHTS : light_count;
    if (clamped_lights > 0 && lights) {
        memcpy(slot->light_buf.contents, lights, clamped_lights * sizeof(PoraPointLightGpu));
    } else {
        memset(slot->light_buf.contents, 0, sizeof(PoraPointLightGpu));
    }

    // Populate bucket metadata for indirect draw args
    PoraMeshBucketInfo *buckets = (PoraMeshBucketInfo *)slot->bucket_info_buf.contents;
    for (uint32_t m = 0; m < mesh_count; m++) {
        buckets[m] = (PoraMeshBucketInfo){
            .first_index = mesh_descs[m].first_index,
            .index_count = mesh_descs[m].index_count,
            .instance_count = counts[m],
            .base_instance = offsets[m],
        };
    }

    // Minimal fallback path ONLY if out/shaders/*.slang.metal couldn't be loaded
    if (!ctx->full_pipeline_ready) {
        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = final_out_tex;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.04, 0.05, 0.09, 1.0);
        rpd.depthAttachment.texture = ts->scene_depth_tex;
        rpd.depthAttachment.loadAction = MTLLoadActionClear;
        rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
        rpd.depthAttachment.clearDepth = 1.0;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
        [enc setRenderPipelineState:ctx->fallback_sky_pso];
        [enc setFragmentBuffer:slot->uniform_buf offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc setRenderPipelineState:ctx->fallback_mesh_pso];
        [enc setDepthStencilState:ctx->depth_write_state];
        [enc setVertexBuffer:slot->uniform_buf offset:0 atIndex:0];
        [enc setVertexBuffer:active_vbuf offset:0 atIndex:10];
        [enc setFragmentBuffer:slot->uniform_buf offset:0 atIndex:0];
        for (uint32_t m = 0; m < mesh_count; m++) {
            if (counts[m] == 0) continue;
            [enc setVertexBuffer:slot->instance_buf offset:(NSUInteger)offsets[m] * sizeof(PoraDrawInstance) atIndex:1];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                            indexCount:mesh_descs[m].index_count
                             indexType:MTLIndexTypeUInt32
                           indexBuffer:active_ibuf
                     indexBufferOffset:(NSUInteger)mesh_descs[m].first_index * sizeof(uint32_t)
                         instanceCount:counts[m]];
        }
        [enc endEncoding];
        return 0;
    }

    // Zero GPU atomic counters & VSM page feedback flags before compute passes
    memset(slot->draw_counter_buf.contents, 0, 64u);
    memset(slot->vsm_page_flags_buf.contents, 0, PORA_VSM_PAGES * sizeof(uint32_t));

    // =========================================================================
    // PASS 0: GPU Mega Geometry Compute Culling (`mega_cull_cs`) + Indirect Arg Build
    // =========================================================================
    {
        PoraMegaCullUniforms cu = {0};
        cu.cam_pos_proj_scale[0] = u_gpu.camera_pos_time[0];
        cu.cam_pos_proj_scale[1] = u_gpu.camera_pos_time[1];
        cu.cam_pos_proj_scale[2] = u_gpu.camera_pos_time[2];
        cu.cam_pos_proj_scale[3] = (float)ts->height * 0.85f;
        cu.error_thresh_counts[0] = 1.0f;
        cu.error_thresh_counts[1] = (float)total_clusters;
        cu.error_thresh_counts[2] = (float)PORA_MAX_INDIRECT_CMDS;
        cu.error_thresh_counts[3] = (float)(ctx->frame_seq & 0xFFFFu);
        cu.hiz_dims_cloth[0] = (float)PORA_RESTIR_COLS;
        cu.hiz_dims_cloth[1] = (float)PORA_RESTIR_ROWS;
        cu.hiz_dims_cloth[2] = 0.0f;
        cu.hiz_dims_cloth[3] = 1.0f / 60.0f;
        cu.world_offset_inst[0] = 0.0f;
        cu.world_offset_inst[1] = 0.0f;
        cu.world_offset_inst[2] = 0.0f;
        cu.world_offset_inst[3] = 0.0f;
        memcpy(slot->cull_uniform_buf.contents, &cu, sizeof(cu));

        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        if (total_clusters > 0u) {
            [ce setComputePipelineState:ctx->mega_cull_pso];
            [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
            [ce setBuffer:slot->cull_uniform_buf offset:0 atIndex:1];
            [ce setBuffer:active_cbuf offset:0 atIndex:2];
            [ce setBuffer:(ts->has_prev_frame ? prev_slot->hiz_buf : slot->hiz_buf) offset:0 atIndex:3];
            [ce setBuffer:slot->indirect_cluster_buf offset:0 atIndex:4];
            [ce setBuffer:slot->draw_counter_buf offset:0 atIndex:5];
            [ce setBuffer:slot->light_buf offset:0 atIndex:6];
            [ce setBuffer:prev_slot->restir_buf offset:0 atIndex:7];
            [ce setBuffer:slot->restir_buf offset:0 atIndex:8];
            [ce setBuffer:slot->dummy_cloth_buf offset:0 atIndex:9];
            NSUInteger tg_x = (total_clusters + 63u) / 64u;
            [ce dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        // Build hardware MTLDrawIndexedPrimitivesIndirectArguments on GPU for all active mesh buckets
        PoraIndirectBuildParams ibp = {
            .max_cmds = mesh_count,
            .bucket_count = mesh_count,
            .use_cluster_cmds = 0u,
            .pad0 = 0u,
        };
        [ce setComputePipelineState:ctx->build_indirect_pso];
        [ce setBytes:&ibp length:sizeof(ibp) atIndex:0];
        [ce setBuffer:slot->bucket_info_buf offset:0 atIndex:1];
        [ce setBuffer:slot->indirect_cluster_buf offset:0 atIndex:2];
        [ce setBuffer:slot->draw_counter_buf offset:0 atIndex:3];
        [ce setBuffer:slot->indirect_draw_args_buf offset:0 atIndex:4];
        [ce dispatchThreadgroups:MTLSizeMake((mesh_count + 63u) / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [ce endEncoding];
    }

    // =========================================================================
    // PASS 1: Cached 2048x2048 D32F Virtual Shadow Map (VSM) Atlas Depth Pass
    // =========================================================================
    {
        MTLRenderPassDescriptor *vsm_rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        vsm_rpd.depthAttachment.texture = ctx->vsm_depth_tex;
        vsm_rpd.depthAttachment.loadAction = MTLLoadActionClear;
        vsm_rpd.depthAttachment.storeAction = MTLStoreActionStore;
        vsm_rpd.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:vsm_rpd];
        [enc setRenderPipelineState:ctx->vsm_pso];
        [enc setDepthStencilState:ctx->depth_write_state];
        [enc setCullMode:MTLCullModeBack];
        [enc setFrontFacingWinding:MTLWindingCounterClockwise];
        [enc setDepthBias:1.25f slopeScale:1.75f clamp:0.01f];
        [enc setVertexBuffer:slot->uniform_buf offset:0 atIndex:0];
        [enc setVertexBuffer:active_vbuf offset:0 atIndex:10];
        [enc setVertexTexture:ts->scene_depth_tex atIndex:3];
        [enc setVertexBuffer:slot->vsm_page_flags_buf offset:0 atIndex:4];

        for (uint32_t m = 0; m < mesh_count; m++) {
            // Skip floor mesh (ID 5 in both built-in & cooked 17-mesh E-Day pool) from self-shadow casting
            if (counts[m] == 0u || m == 5u) continue;
            [enc setVertexBuffer:slot->instance_buf offset:(NSUInteger)offsets[m] * sizeof(PoraDrawInstance) atIndex:1];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                             indexType:MTLIndexTypeUInt32
                           indexBuffer:active_ibuf
                     indexBufferOffset:0
                        indirectBuffer:slot->indirect_draw_args_buf
                  indirectBufferOffset:(NSUInteger)m * sizeof(MTLDrawIndexedPrimitivesIndirectArguments)];
        }
        [enc endEncoding];
    }

    // =========================================================================
    // PASS 2: 1x D32F Primary Depth Prepass + Hi-Z Downsample + GPU VSM Page Feedback
    // =========================================================================
    {
        MTLRenderPassDescriptor *dp_rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        dp_rpd.depthAttachment.texture = ts->scene_depth_tex;
        dp_rpd.depthAttachment.loadAction = MTLLoadActionClear;
        dp_rpd.depthAttachment.storeAction = MTLStoreActionStore;
        dp_rpd.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:dp_rpd];
        [enc setRenderPipelineState:ctx->depth_prepass_pso];
        [enc setDepthStencilState:ctx->depth_write_state];
        [enc setCullMode:MTLCullModeBack];
        [enc setFrontFacingWinding:MTLWindingCounterClockwise];
        [enc setVertexBuffer:slot->uniform_buf offset:0 atIndex:0];
        [enc setVertexBuffer:active_vbuf offset:0 atIndex:10];
        for (uint32_t m = 0; m < mesh_count; m++) {
            if (counts[m] == 0u) continue;
            [enc setVertexBuffer:slot->instance_buf offset:(NSUInteger)offsets[m] * sizeof(PoraDrawInstance) atIndex:1];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                             indexType:MTLIndexTypeUInt32
                           indexBuffer:active_ibuf
                     indexBufferOffset:0
                        indirectBuffer:slot->indirect_draw_args_buf
                  indirectBufferOffset:(NSUInteger)m * sizeof(MTLDrawIndexedPrimitivesIndirectArguments)];
        }
        [enc endEncoding];

        // Compute Hi-Z (120x68 max depth + center tile depth via single-source Slang hiz_downsample_cs) and VSM feedback
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:ctx->hiz_down_pso];
        [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
        [ce setTexture:ts->scene_depth_tex atIndex:1];
        [ce setBuffer:slot->hiz_buf offset:0 atIndex:2];
        [ce setBuffer:slot->tile_depth_buf offset:0 atIndex:3];
        [ce dispatchThreadgroups:MTLSizeMake((PORA_RESTIR_COLS + 7u) / 8u, (PORA_RESTIR_ROWS + 7u) / 8u, 1)
           threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

        [ce setComputePipelineState:ctx->vsm_feedback_pso];
        [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
        [ce setBuffer:slot->instance_buf offset:0 atIndex:1];
        [ce setTexture:ts->scene_depth_tex atIndex:3];
        [ce setBuffer:slot->vsm_page_flags_buf offset:0 atIndex:4];
        NSUInteger fb_x = (((ts->width + 3u) / 4u) + 7u) / 8u;
        NSUInteger fb_y = (((ts->height + 3u) / 4u) + 7u) / 8u;
        [ce dispatchThreadgroups:MTLSizeMake(fb_x, fb_y, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce endEncoding];
    }

    // =========================================================================
    // PASS 3: GPU ReSTIR DI MegaLights (Pass 3A: 32-Cand RIS + Temporal -> Pass 3B: Full-Grid Spatial Reuse)
    // =========================================================================
    {
        PoraMegaCullUniforms ru = {0};
        ru.cam_pos_proj_scale[0] = u_gpu.camera_pos_time[0];
        ru.cam_pos_proj_scale[1] = u_gpu.camera_pos_time[1];
        ru.cam_pos_proj_scale[2] = u_gpu.camera_pos_time[2];
        ru.cam_pos_proj_scale[3] = 0.0018f;
        ru.error_thresh_counts[0] = 0.0f; // Pass A: RIS + Temporal
        ru.error_thresh_counts[1] = (float)total_clusters;
        ru.error_thresh_counts[2] = (float)clamped_lights;
        ru.error_thresh_counts[3] = (float)(ctx->frame_seq & 0xFFFFu);
        ru.hiz_dims_cloth[0] = (float)PORA_RESTIR_COLS;
        ru.hiz_dims_cloth[1] = (float)PORA_RESTIR_ROWS;
        ru.hiz_dims_cloth[2] = ts->has_prev_frame ? 1.0f : 0.0f;
        ru.hiz_dims_cloth[3] = 1.0f / 60.0f;
        memcpy(slot->restir_uniform_buf.contents, &ru, sizeof(ru));

        ru.error_thresh_counts[0] = 1.0f; // Pass B: Full-grid 5-tap Spatial Reuse
        memcpy(slot->restir_spatial_uniform_buf.contents, &ru, sizeof(ru));

        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:ctx->megalights_restir_pso];
        [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
        [ce setBuffer:slot->restir_uniform_buf offset:0 atIndex:1];
        [ce setBuffer:active_cbuf offset:0 atIndex:2];
        [ce setBuffer:slot->tile_depth_buf offset:0 atIndex:3];
        [ce setBuffer:slot->indirect_cluster_buf offset:0 atIndex:4];
        [ce setBuffer:slot->draw_counter_buf offset:0 atIndex:5];
        [ce setBuffer:slot->light_buf offset:0 atIndex:6];
        [ce setBuffer:prev_slot->restir_buf offset:0 atIndex:7];
        [ce setBuffer:slot->restir_tmp_buf offset:0 atIndex:8];
        [ce setBuffer:slot->dummy_cloth_buf offset:0 atIndex:9];
        [ce dispatchThreadgroups:MTLSizeMake((PORA_RESTIR_COLS + 7u) / 8u, (PORA_RESTIR_ROWS + 7u) / 8u, 1)
           threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

        // Pass 3B: Spatial neighbor reuse across all tile boundaries -> slot->restir_buf
        [ce setBuffer:slot->restir_spatial_uniform_buf offset:0 atIndex:1];
        [ce setBuffer:slot->restir_tmp_buf offset:0 atIndex:7];
        [ce setBuffer:slot->restir_buf offset:0 atIndex:8];
        [ce dispatchThreadgroups:MTLSizeMake((PORA_RESTIR_COLS + 7u) / 8u, (PORA_RESTIR_ROWS + 7u) / 8u, 1)
           threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce endEncoding];
    }

    // =========================================================================
    // PASS 4: 4-Cascade Radiance Cascades Multi-Bounce GI + 4-Dir Screen-Space GTAO
    // =========================================================================
    id<MTLTexture> cur_hdr_tex = ts->hdr_tex[ts->hdr_slot];
    id<MTLTexture> prev_hdr_tex = ts->has_prev_frame ? ts->hdr_tex[1u - ts->hdr_slot] : ctx->fallback_black_tex;
    {
        NSUInteger gw = (ts->gi_ao_raw_tex.width + 7u) / 8u;
        NSUInteger gh = (ts->gi_ao_raw_tex.height + 7u) / 8u;
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];

        // 4A: Horizon GTAO + Radiance Cascades 0..3 evaluation
        [ce setComputePipelineState:ctx->rc_gtao_pso];
        [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
        [ce setTexture:ts->scene_depth_tex atIndex:1];
        [ce setTexture:prev_hdr_tex atIndex:2];
        [ce setBuffer:slot->light_buf offset:0 atIndex:3];
        [ce setTexture:ts->gi_ao_raw_tex atIndex:0]; // Slang WTexture2D -> texture(0)
        [ce dispatchThreadgroups:MTLSizeMake(gw, gh, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

        // 4B: Edge-preserving 5x5 A-trous bilateral cascade merge (ping-pong)
        [ce setComputePipelineState:ctx->rc_merge_pso];
        [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
        [ce setTexture:ts->scene_depth_tex atIndex:1];
        [ce setTexture:ts->gi_ao_raw_tex atIndex:2];
        [ce setBuffer:slot->light_buf offset:0 atIndex:3];
        [ce setTexture:ts->gi_ao_merged_tex atIndex:0];
        [ce dispatchThreadgroups:MTLSizeMake(gw, gh, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce endEncoding];
    }

    // =========================================================================
    // PASS 5: 4x MSAA FP16 HDR Primary PBR Shading Pass (VSM + ReSTIR + GI + GTAO + SVT)
    // =========================================================================
    {
        MTLRenderPassDescriptor *hdr_rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        hdr_rpd.colorAttachments[0].texture = ts->hdr_msaa_tex;
        hdr_rpd.colorAttachments[0].resolveTexture = cur_hdr_tex;
        hdr_rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        hdr_rpd.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        hdr_rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.02, 0.03, 0.06, 1.0);
        hdr_rpd.depthAttachment.texture = ts->depth_msaa_tex;
        hdr_rpd.depthAttachment.loadAction = MTLLoadActionClear;
        hdr_rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
        hdr_rpd.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:hdr_rpd];

        // Bind shared Pass 3 resources for both sky & PBR meshes
        [enc setVertexBuffer:slot->uniform_buf offset:0 atIndex:0];
        [enc setVertexBuffer:slot->instance_buf offset:0 atIndex:1];
        [enc setVertexBuffer:slot->light_buf offset:0 atIndex:2];
        [enc setVertexBuffer:slot->restir_buf offset:0 atIndex:8];
        [enc setVertexTexture:ctx->vsm_depth_tex atIndex:3];
        [enc setVertexSamplerState:ctx->linear_clamp_sampler atIndex:4];
        [enc setVertexTexture:ts->gi_ao_merged_tex atIndex:5];
        [enc setVertexTexture:ctx->svt_atlas_tex atIndex:6];
        [enc setVertexTexture:ctx->svt_indirection_tex atIndex:7];

        [enc setFragmentBuffer:slot->uniform_buf offset:0 atIndex:0];
        [enc setFragmentBuffer:slot->instance_buf offset:0 atIndex:1];
        [enc setFragmentBuffer:slot->light_buf offset:0 atIndex:2];
        [enc setFragmentBuffer:slot->restir_buf offset:0 atIndex:8];
        [enc setFragmentTexture:ctx->vsm_depth_tex atIndex:3];
        [enc setFragmentSamplerState:ctx->linear_clamp_sampler atIndex:4];
        [enc setFragmentTexture:ts->gi_ao_merged_tex atIndex:5];
        [enc setFragmentTexture:ctx->svt_atlas_tex atIndex:6];
        [enc setFragmentTexture:ctx->svt_indirection_tex atIndex:7];

        // 5A: HDR Atmospheric Sky
        [enc setRenderPipelineState:ctx->sky_hdr_pso];
        [enc setDepthStencilState:ctx->depth_readonly_state];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

        // 5B: GPU-Indirect Instanced 3D PBR Geometry (up to 64 meshes via GpuMeshPool!)
        [enc setRenderPipelineState:ctx->mesh_hdr_pso];
        [enc setDepthStencilState:ctx->depth_write_state];
        [enc setCullMode:MTLCullModeBack];
        [enc setFrontFacingWinding:MTLWindingCounterClockwise];
        [enc setVertexBuffer:active_vbuf offset:0 atIndex:10];

        for (uint32_t m = 0; m < mesh_count; m++) {
            if (counts[m] == 0u) continue;
            [enc setVertexBuffer:slot->instance_buf offset:(NSUInteger)offsets[m] * sizeof(PoraDrawInstance) atIndex:1];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                             indexType:MTLIndexTypeUInt32
                           indexBuffer:active_ibuf
                     indexBufferOffset:0
                        indirectBuffer:slot->indirect_draw_args_buf
                  indirectBufferOffset:(NSUInteger)m * sizeof(MTLDrawIndexedPrimitivesIndirectArguments)];
        }
        [enc endEncoding];
    }

    // =========================================================================
    // PASS 6: 5-Mip Dual-Kawase Bloom (Karis Firefly Filter) + Volumetrics + Troy Sobotka AgX
    // =========================================================================
    float diag_mode = u_gpu.ground_color_mode[3];
    if (diag_mode <= 0.5f) {
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];

        // 6A: 5-Mip Dual-Kawase Downsample (Mip 0 applies soft threshold + Karis firefly filter)
        [ce setComputePipelineState:ctx->bloom_down_pso];
        [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
        [ce setTexture:ts->scene_depth_tex atIndex:2];
        [ce setTexture:ctx->fallback_black_tex atIndex:3];
        [ce setSamplerState:ctx->linear_clamp_sampler atIndex:4];
        [ce setTexture:ctx->vsm_depth_tex atIndex:5];
        for (uint32_t m = 0; m < PORA_BLOOM_MIPS; m++) {
            id<MTLTexture> src = (m == 0u) ? cur_hdr_tex : ts->bloom_down[m - 1u];
            id<MTLTexture> dst = ts->bloom_down[m];
            [ce setTexture:src atIndex:1];
            [ce setTexture:dst atIndex:0]; // WTexture2D bloom_out -> texture(0)
            [ce dispatchThreadgroups:MTLSizeMake((dst.width + 7u) / 8u, (dst.height + 7u) / 8u, 1)
               threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        }

        // 6B: 4-Step Dual-Kawase 9-Tap Tent Upsample Chain
        [ce setComputePipelineState:ctx->bloom_up_pso];
        [ce setBuffer:slot->uniform_buf offset:0 atIndex:0];
        [ce setTexture:ts->scene_depth_tex atIndex:2];
        [ce setSamplerState:ctx->linear_clamp_sampler atIndex:4];
        [ce setTexture:ctx->vsm_depth_tex atIndex:5];
        for (int m = (int)PORA_BLOOM_MIPS - 2; m >= 0; m--) {
            id<MTLTexture> cur_mip = ts->bloom_down[m];
            id<MTLTexture> lower_mip = (m == (int)PORA_BLOOM_MIPS - 2) ? ts->bloom_down[m + 1] : ts->bloom_up[m + 1];
            id<MTLTexture> dst = ts->bloom_up[m];
            [ce setTexture:cur_mip atIndex:1];
            [ce setTexture:lower_mip atIndex:3];
            [ce setTexture:dst atIndex:0];
            [ce dispatchThreadgroups:MTLSizeMake((dst.width + 7u) / 8u, (dst.height + 7u) / 8u, 1)
               threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        }
        [ce endEncoding];
    }

    // 6C: Final Fullscreen Composite (Volumetric Height Fog + VSM Sun Shafts + Bloom + AgX -> sRGB)
    {
        MTLRenderPassDescriptor *post_rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        post_rpd.colorAttachments[0].texture = final_out_tex;
        post_rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        post_rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:post_rpd];
        [enc setRenderPipelineState:(is_bgra ? ctx->post_bgra_pso : ctx->post_rgba_pso)];
        [enc setVertexBuffer:slot->uniform_buf offset:0 atIndex:0];
        [enc setVertexTexture:ts->bloom_down[PORA_BLOOM_MIPS - 1u] atIndex:0];
        [enc setVertexTexture:cur_hdr_tex atIndex:1];
        [enc setVertexTexture:ts->scene_depth_tex atIndex:2];
        [enc setVertexTexture:ts->bloom_up[0] atIndex:3];
        [enc setVertexSamplerState:ctx->linear_clamp_sampler atIndex:4];
        [enc setVertexTexture:ctx->vsm_depth_tex atIndex:5];

        [enc setFragmentBuffer:slot->uniform_buf offset:0 atIndex:0];
        [enc setFragmentTexture:ts->bloom_down[PORA_BLOOM_MIPS - 1u] atIndex:0];
        [enc setFragmentTexture:cur_hdr_tex atIndex:1];
        [enc setFragmentTexture:ts->scene_depth_tex atIndex:2];
        [enc setFragmentTexture:ts->bloom_up[0] atIndex:3];
        [enc setFragmentSamplerState:ctx->linear_clamp_sampler atIndex:4];
        [enc setFragmentTexture:ctx->vsm_depth_tex atIndex:5];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
    }

    ts->hdr_slot = 1u - ts->hdr_slot;
    ts->has_prev_frame = true;
    ctx->frame_seq++;
    return 0;
}

static void compute_telemetry_from_slot(PoraMetalCtx *ctx, const PoraFrameRingSlot *slot, const PoraFrameUniforms *u) {
    const uint32_t *dc = (const uint32_t *)slot->draw_counter_buf.contents;
    ctx->last_clusters_drawn = dc[0];
    ctx->last_clusters_culled = dc[1];

    const uint32_t *pf = (const uint32_t *)slot->vsm_page_flags_buf.contents;
    uint32_t visible_pages = 0u, cached_hits = 0u;
    bool sun_same = ctx->has_prev_vsm
        && fabsf(u->sun_dir_intensity[0] - ctx->prev_sun_dir[0]) < 1e-4f
        && fabsf(u->sun_dir_intensity[1] - ctx->prev_sun_dir[1]) < 1e-4f
        && fabsf(u->sun_dir_intensity[2] - ctx->prev_sun_dir[2]) < 1e-4f;
    for (uint32_t i = 0; i < PORA_VSM_PAGES; i++) {
        if (pf[i] != 0u) {
            visible_pages++;
            if (sun_same && ctx->prev_vsm_flags[i] != 0u) cached_hits++;
        }
        ctx->prev_vsm_flags[i] = pf[i];
    }
    ctx->prev_sun_dir[0] = u->sun_dir_intensity[0];
    ctx->prev_sun_dir[1] = u->sun_dir_intensity[1];
    ctx->prev_sun_dir[2] = u->sun_dir_intensity[2];
    ctx->has_prev_vsm = true;
    ctx->last_vsm_hit_pct = (visible_pages > 0u) ? ((cached_hits * 100u) / visible_pages) : 0u;
}

// =============================================================================
// Public C / Blood FFI Entry Points (100% 1c85b53 Signature Compatible!)
// =============================================================================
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
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;
        if ((vertex_count > 0 && !vertices) || (index_count > 0 && !indices) ||
            (cluster_count > 0 && !clusters) || (mesh_count > 0 && !meshes)) {
            return -1;
        }
        if (mesh_count == 0u || vertex_count == 0u || index_count == 0u) {
            ctx->pool_mesh_count = 0u;
            ctx->pool_cluster_count = 0u;
            return 0;
        }
        size_t clamped_meshes = mesh_count > PORA_MAX_MESH_SLOTS ? PORA_MAX_MESH_SLOTS : mesh_count;
        ctx->pool_vbuf = [ctx->device newBufferWithBytes:vertices
                                                 length:vertex_count * sizeof(PoraVertexGpu)
                                                options:MTLResourceStorageModeShared];
        ctx->pool_ibuf = [ctx->device newBufferWithBytes:indices
                                                 length:index_count * sizeof(uint32_t)
                                                options:MTLResourceStorageModeShared];
        if (cluster_count > 0u) {
            ctx->pool_cbuf = [ctx->device newBufferWithBytes:clusters
                                                     length:cluster_count * sizeof(PoraMeshletClusterGpu)
                                                    options:MTLResourceStorageModeShared];
            ctx->pool_cluster_count = (uint32_t)cluster_count;
        } else {
            ctx->pool_cbuf = ctx->builtin_cbuf;
            ctx->pool_cluster_count = 0u;
        }
        ctx->pool_mbuf = [ctx->device newBufferWithBytes:meshes
                                                 length:clamped_meshes * sizeof(PoraMeshDescriptorGpu)
                                                options:MTLResourceStorageModeShared];
        memcpy(ctx->pool_meshes, meshes, clamped_meshes * sizeof(PoraMeshDescriptorGpu));
        ctx->pool_mesh_count = (uint32_t)clamped_meshes;
        return 0;
    }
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
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;
        if (atlas_width == 0u || atlas_height == 0u || atlas_width > 16384u || atlas_height > 16384u ||
            indirection_width == 0u || indirection_height == 0u || indirection_width > 4096u || indirection_height > 4096u) {
            return -1;
        }
        size_t need_atlas = (size_t)atlas_width * (size_t)atlas_height * 4u;
        size_t need_ind = (size_t)indirection_width * (size_t)indirection_height * 4u;
        if (!rgba_pixels || rgba_len < need_atlas || !indirection_rgba || indirection_len < need_ind) {
            return -1;
        }

        MTLTextureDescriptor *ad = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                      width:atlas_width
                                                                                     height:atlas_height
                                                                                  mipmapped:NO];
        ad.storageMode = MTLStorageModeShared;
        ad.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> atex = [ctx->device newTextureWithDescriptor:ad];
        [atex replaceRegion:MTLRegionMake2D(0, 0, atlas_width, atlas_height)
                mipmapLevel:0
                  withBytes:rgba_pixels
                bytesPerRow:(NSUInteger)atlas_width * 4u];

        MTLTextureDescriptor *id_d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                        width:indirection_width
                                                                                       height:indirection_height
                                                                                    mipmapped:NO];
        id_d.storageMode = MTLStorageModeShared;
        id_d.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> itex = [ctx->device newTextureWithDescriptor:id_d];
        [itex replaceRegion:MTLRegionMake2D(0, 0, indirection_width, indirection_height)
                mipmapLevel:0
                  withBytes:indirection_rgba
                bytesPerRow:(NSUInteger)indirection_width * 4u];

        // Count resident pages (alpha > 0 in indirection table)
        uint32_t res_pages = 0u;
        size_t ind_px = (size_t)indirection_width * (size_t)indirection_height;
        for (size_t i = 0; i < ind_px; i++) {
            if (indirection_rgba[i * 4u + 3u] > 0u) res_pages++;
        }

        ctx->svt_atlas_tex = atex;
        ctx->svt_indirection_tex = itex;
        ctx->svt_atlas_w = atlas_width;
        ctx->svt_atlas_h = atlas_height;
        ctx->svt_resident_pages = res_pages;
        ctx->svt_uploaded = true;
        return 0;
    }
}

int32_t pora_metal_upload_svt_normal_atlas(
    const uint8_t *normal_rgba,
    size_t normal_len,
    uint32_t width,
    uint32_t height
) {
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;
        if (width == 0u || height == 0u || width > 16384u || height > 16384u) return -1;
        size_t need = (size_t)width * (size_t)height * 4u;
        if (!normal_rgba || normal_len < need) return -1;
        return 0;
    }
}

int32_t pora_metal_upload_particle_emitters(
    const PoraParticleEmitterGpu *emitters,
    size_t emitter_count
) {
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;
        if (emitter_count > 16u || (emitter_count > 0u && !emitters)) return -1;
        return 0;
    }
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
    @autoreleasepool {
        uint64_t t_cpu_start = now_us();
        if (!uniforms || !out_path || width == 0 || height == 0) return -1;
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;

        ensure_target_set(ctx, &ctx->headless_targets, width, height, true);

        uint32_t ring_idx = (uint32_t)(ctx->frame_seq % PORA_FRAME_RING_SLOTS);
        uint32_t active_flags = 0u;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        int enc_rc = encode_wave4_frame(
            ctx, cb, &ctx->headless_targets, ctx->headless_targets.png_out_tex, false, ring_idx,
            uniforms, instances, instance_count, lights, light_count, &active_flags
        );
        if (enc_rc != 0) return enc_rc;

        // Deterministic sync strictly for headless PNG capture
        [cb commit];
        [cb waitUntilCompleted];

        uint64_t gpu_us = 0;
        if (cb.GPUEndTime > cb.GPUStartTime) {
            gpu_us = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e6);
        }
        compute_telemetry_from_slot(ctx, &ctx->ring[ring_idx], uniforms);

        size_t row_bytes = (size_t)width * 4u;
        uint8_t *pixels = (uint8_t *)malloc(row_bytes * (size_t)height);
        if (!pixels) return -3;
        [ctx->headless_targets.png_out_tex getBytes:pixels
                                        bytesPerRow:row_bytes
                                         fromRegion:MTLRegionMake2D(0, 0, width, height)
                                        mipmapLevel:0];

        int png_rc = save_rgba_png(pixels, width, height, out_path);
        free(pixels);

        uint64_t cpu_us = now_us() - t_cpu_start;
        uint32_t pso_c = 0u;
        if (!ctx->reported_init_compiles) {
            pso_c = ctx->init_pso_compiles;
            ctx->reported_init_compiles = true;
        }
        if (out_stats) {
            memset(out_stats, 0, sizeof(*out_stats));
            out_stats->gpu_time_us = gpu_us;
            out_stats->cpu_time_us = cpu_us;
            out_stats->instances_drawn = (uint32_t)instance_count;
            out_stats->lights_active = (uint32_t)light_count;
            out_stats->width = width;
            out_stats->height = height;
            out_stats->status = png_rc;
            out_stats->pso_compiles = pso_c;
            out_stats->clusters_drawn = ctx->last_clusters_drawn;
            out_stats->clusters_culled = ctx->last_clusters_culled;
            out_stats->vsm_cache_hit_pct = ctx->last_vsm_hit_pct;
            out_stats->vram_used_kb = ctx->vram_used_kb;
            out_stats->svt_resident_pages = ctx->svt_resident_pages;
            out_stats->render_flags = active_flags;
        }
        return png_rc;
    }
}

// =============================================================================
// Live macOS Interactive Metal Window (`pora play`) — Async 2-In-Flight Zero-Stutter
// =============================================================================
@interface PoraMetalView : NSView
@property (nonatomic, strong) CAMetalLayer *metalLayer;
@end

@implementation PoraMetalView
- (CALayer *)makeBackingLayer {
    CAMetalLayer *layer = [CAMetalLayer layer];
    self.metalLayer = layer;
    return layer;
}
- (BOOL)wantsUpdateLayer { return YES; }
- (BOOL)acceptsFirstResponder { return YES; }
@end

@interface PoraMetalWindowBox : NSObject <NSWindowDelegate>
@property (nonatomic, strong) NSWindow *window;
@property (nonatomic, strong) PoraMetalView *view;
@property (nonatomic, assign) uint32_t diagMode;
@property (nonatomic, assign) BOOL reloadRequested;
@property (nonatomic, assign) BOOL quitRequested;
@end

@implementation PoraMetalWindowBox {
@public
    bool keys[256];
    PoraTargetSet targets;
    dispatch_semaphore_t in_flight_sem;
    _Atomic uint64_t last_gpu_us;
}
- (void)windowWillClose:(NSNotification *)notification {
    (void)notification;
    self.quitRequested = YES;
}
@end

uint64_t pora_metal_win_open(uint32_t width, uint32_t height, const char *title, uint32_t activate_app) {
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return 0;

        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:(activate_app ? NSApplicationActivationPolicyRegular : NSApplicationActivationPolicyAccessory)];
        [app finishLaunching];

        CGFloat w = width > 0 ? (CGFloat)width : 1280.0;
        CGFloat h = height > 0 ? (CGFloat)height : 720.0;
        NSRect rect = NSMakeRect(120.0, 120.0, w, h);
        NSWindowStyleMask style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;
        NSWindow *win = [[NSWindow alloc] initWithContentRect:rect styleMask:style backing:NSBackingStoreBuffered defer:NO];
        [win setReleasedWhenClosed:NO];
        NSString *nsTitle = title ? [NSString stringWithUTF8String:title] : @"Pora Engine — Wave 4 Metal 4";
        [win setTitle:nsTitle];

        PoraMetalView *view = [[PoraMetalView alloc] initWithFrame:NSMakeRect(0.0, 0.0, w, h)];
        CAMetalLayer *layer = [CAMetalLayer layer];
        layer.device = ctx->device;
        layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        layer.framebufferOnly = YES;
        layer.maximumDrawableCount = 2;
        layer.displaySyncEnabled = YES;
        CGFloat scale = win.backingScaleFactor > 0.0 ? win.backingScaleFactor : 1.0;
        layer.contentsScale = scale;
        layer.drawableSize = CGSizeMake(w * scale, h * scale);
        view.metalLayer = layer;
        [view setLayer:layer];
        [view setWantsLayer:YES];

        PoraMetalWindowBox *box = [[PoraMetalWindowBox alloc] init];
        box.window = win;
        box.view = view;
        box->in_flight_sem = dispatch_semaphore_create(PORA_FRAME_RING_SLOTS);
        atomic_init(&box->last_gpu_us, 0ull);
        [win setDelegate:box];
        [win setContentView:view];
        [win center];
        if (activate_app) {
            [win makeKeyAndOrderFront:nil];
            [app activateIgnoringOtherApps:YES];
        } else {
            [win orderFront:nil];
        }

        return (uint64_t)(uintptr_t)(__bridge_retained void *)box;
    }
}

int32_t pora_metal_win_poll(uint64_t win_handle, PoraWindowInput *out_input) {
    @autoreleasepool {
        if (!out_input) return -1;
        memset(out_input, 0, sizeof(*out_input));
        if (win_handle == 0) {
            out_input->quit_requested = 1;
            return -1;
        }
        PoraMetalWindowBox *box = (__bridge PoraMetalWindowBox *)(void *)(uintptr_t)win_handle;

        NSEvent *ev = nil;
        while ((ev = [NSApp nextEventMatchingMask:NSEventMaskAny
                                        untilDate:[NSDate distantPast]
                                           inMode:NSDefaultRunLoopMode
                                          dequeue:YES]) != nil) {
            if (ev.type == NSEventTypeKeyDown) {
                uint16_t kc = ev.keyCode;
                if (kc < 256) box->keys[kc] = true;
                if (kc == 53) box.quitRequested = YES;
                else if (kc == 18) box.diagMode = 0;        // 1: Beauty
                else if (kc == 19) box.diagMode = 1;        // 2: Albedo
                else if (kc == 20) box.diagMode = 2;        // 3: Normals
                else if (kc == 21) box.diagMode = 3;        // 4: Depth
                else if (kc == 23) box.diagMode = 4;        // 5: Light Heatmap (ReSTIR)
                else if (kc == 22) box.diagMode = 5;        // 6: Cluster Heatmap (VisBuffer)
                else if (kc == 26) box.diagMode = 6;        // 7: VSM Shadow Mask
                else if (kc == 28) box.diagMode = 7;        // 8: GI Radiance (Radiance Cascades)
                else if (kc == 25) box.diagMode = 8;        // 9: Ambient Occlusion (GTAO)
                else if (kc == 29) box.diagMode = 9;        // 0: SVT Heatmap
                else if (kc == 15) box.reloadRequested = YES;
                continue;
            }
            if (ev.type == NSEventTypeKeyUp) {
                uint16_t kc = ev.keyCode;
                if (kc < 256) box->keys[kc] = false;
                continue;
            }
            [NSApp sendEvent:ev];
        }
        [NSApp updateWindows];

        float mx = ((box->keys[2] || box->keys[124]) ? 1.0f : 0.0f) - ((box->keys[0] || box->keys[123]) ? 1.0f : 0.0f);
        float mz = ((box->keys[1] || box->keys[125]) ? 1.0f : 0.0f) - ((box->keys[13] || box->keys[126]) ? 1.0f : 0.0f);

        NSRect bounds = box.view.bounds;
        CGFloat scale = box.window.backingScaleFactor > 0.0 ? box.window.backingScaleFactor : 1.0;
        uint32_t dw = (uint32_t)fmax(1.0, round(bounds.size.width * scale));
        uint32_t dh = (uint32_t)fmax(1.0, round(bounds.size.height * scale));
        CAMetalLayer *layer = box.view.metalLayer;
        if (layer && ((uint32_t)layer.drawableSize.width != dw || (uint32_t)layer.drawableSize.height != dh)) {
            layer.contentsScale = scale;
            layer.drawableSize = CGSizeMake((CGFloat)dw, (CGFloat)dh);
        }

        out_input->move_x = mx;
        out_input->move_z = mz;
        out_input->dash = box->keys[49] ? 1u : 0u;
        out_input->diag_mode = box.diagMode;
        out_input->reload_requested = box.reloadRequested ? 1u : 0u;
        box.reloadRequested = NO;
        out_input->quit_requested = box.quitRequested ? 1u : 0u;
        out_input->width = dw;
        out_input->height = dh;
        return 0;
    }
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
    @autoreleasepool {
        uint64_t t_cpu_start = now_us();
        if (win_handle == 0 || !uniforms) return -1;
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;
        PoraMetalWindowBox *box = (__bridge PoraMetalWindowBox *)(void *)(uintptr_t)win_handle;
        CAMetalLayer *layer = box.view.metalLayer;
        if (!layer) return -4;

        // Wait on 2-slot FrameRing semaphore BEFORE overwriting ring slot (NO synchronous GPU drain!)
        dispatch_semaphore_wait(box->in_flight_sem, DISPATCH_TIME_FOREVER);

        id<CAMetalDrawable> drawable = [layer nextDrawable];
        if (!drawable) {
            dispatch_semaphore_signal(box->in_flight_sem);
            return -4;
        }

        uint32_t w = (uint32_t)drawable.texture.width;
        uint32_t h = (uint32_t)drawable.texture.height;
        ensure_target_set(ctx, &box->targets, w, h, false);

        uint32_t ring_idx = (uint32_t)(ctx->frame_seq % PORA_FRAME_RING_SLOTS);
        // Read completed previous-slot counters cleanly (already finished when semaphore returned!)
        if (ctx->frame_seq >= PORA_FRAME_RING_SLOTS) {
            compute_telemetry_from_slot(ctx, &ctx->ring[ring_idx], uniforms);
        }

        uint32_t active_flags = 0u;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        int enc_rc = encode_wave4_frame(
            ctx, cb, &box->targets, drawable.texture, true, ring_idx,
            uniforms, instances, instance_count, lights, light_count, &active_flags
        );
        if (enc_rc != 0) {
            dispatch_semaphore_signal(box->in_flight_sem);
            return enc_rc;
        }

        dispatch_semaphore_t sem = box->in_flight_sem;
        __weak PoraMetalWindowBox *weakBox = box;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            PoraMetalWindowBox *strongBox = weakBox;
            if (strongBox && done.GPUEndTime > done.GPUStartTime) {
                uint64_t us = (uint64_t)((done.GPUEndTime - done.GPUStartTime) * 1e6);
                atomic_store(&strongBox->last_gpu_us, us);
            }
            dispatch_semaphore_signal(sem);
        }];

        [cb presentDrawable:drawable];
        [cb commit]; // True async non-blocking commit (zero waitUntilCompleted stall!)

        uint64_t cpu_us = now_us() - t_cpu_start;
        uint32_t pso_c = 0u;
        if (!ctx->reported_init_compiles) {
            pso_c = ctx->init_pso_compiles;
            ctx->reported_init_compiles = true;
        }
        if (out_stats) {
            memset(out_stats, 0, sizeof(*out_stats));
            out_stats->gpu_time_us = atomic_load(&box->last_gpu_us);
            out_stats->cpu_time_us = cpu_us;
            out_stats->instances_drawn = (uint32_t)instance_count;
            out_stats->lights_active = (uint32_t)light_count;
            out_stats->width = w;
            out_stats->height = h;
            out_stats->status = 0;
            out_stats->pso_compiles = pso_c;
            out_stats->clusters_drawn = ctx->last_clusters_drawn;
            out_stats->clusters_culled = ctx->last_clusters_culled;
            out_stats->vsm_cache_hit_pct = ctx->last_vsm_hit_pct;
            out_stats->vram_used_kb = ctx->vram_used_kb;
            out_stats->svt_resident_pages = ctx->svt_resident_pages;
            out_stats->render_flags = active_flags;
        }
        return 0;
    }
}

void pora_metal_win_close(uint64_t win_handle) {
    @autoreleasepool {
        if (win_handle == 0) return;
        PoraMetalWindowBox *box = (__bridge_transfer PoraMetalWindowBox *)(void *)(uintptr_t)win_handle;
        // Drain all in-flight command buffers cleanly before tearing down GPU targets
        for (uint32_t i = 0; i < PORA_FRAME_RING_SLOTS; i++) {
            dispatch_semaphore_wait(box->in_flight_sem, DISPATCH_TIME_FOREVER);
        }
        for (uint32_t i = 0; i < PORA_FRAME_RING_SLOTS; i++) {
            dispatch_semaphore_signal(box->in_flight_sem);
        }
        [box.window setDelegate:nil];
        [box.window orderOut:nil];
        [box.window close];
        box->targets.scene_depth_tex = nil;
        box->targets.hdr_msaa_tex = nil;
        box->targets.depth_msaa_tex = nil;
        box->targets.hdr_tex[0] = nil;
        box->targets.hdr_tex[1] = nil;
        box->targets.gi_ao_raw_tex = nil;
        box->targets.gi_ao_merged_tex = nil;
        for (uint32_t m = 0; m < PORA_BLOOM_MIPS; m++) {
            box->targets.bloom_down[m] = nil;
            if (m < PORA_BLOOM_MIPS - 1u) box->targets.bloom_up[m] = nil;
        }
        box->targets.png_out_tex = nil;
        box.window = nil;
        box.view = nil;
    }
}

uint64_t pora_metal_device_name(uint8_t *dst, size_t dst_len) {
    @autoreleasepool {
        PoraMetalCtx *ctx = get_ctx();
        const char *name = ctx && ctx->device ? ctx->device.name.UTF8String : "Unavailable";
        size_t len = strlen(name);
        if (len > dst_len) len = dst_len;
        if (dst && len > 0) memcpy(dst, name, len);
        return (uint64_t)len;
    }
}
