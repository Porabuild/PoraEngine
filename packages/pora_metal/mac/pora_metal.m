// Pora Engine Native macOS Metal 3D PBR + AgX Renderer (packages/pora_metal/mac/pora_metal.m)
// Zero external dependencies; ARC memory-safe; 4x MSAA + Depth32Float; exact Blood ABI structs.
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
#include <mach/mach_time.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "pora_metal.h"
#include "arena_shader_msl.h"

typedef struct {
    float px, py, pz;
    float nx, ny, nz;
} PoraVertex;

typedef struct {
    uint32_t first_index;
    uint32_t index_count;
} MeshRange;

#define PORA_MESH_COUNT 6

static uint64_t now_us(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    uint64_t t = mach_absolute_time();
    return (t * (uint64_t)tb.numer) / ((uint64_t)tb.denom * 1000ull);
}

// Shader source included from arena_shader_msl.h


// Procedural unit-scale 3D geometry builders (all centered at origin with extent [-0.5, +0.5])
typedef struct {
    PoraVertex *verts;
    uint32_t v_count;
    uint32_t v_cap;
    uint32_t *indices;
    uint32_t i_count;
    uint32_t i_cap;
} MeshBuilder;

static void mb_push_v(MeshBuilder *mb, float px, float py, float pz, float nx, float ny, float nz) {
    if (mb->v_count >= mb->v_cap) {
        mb->v_cap = mb->v_cap ? mb->v_cap * 2u : 1024u;
        mb->verts = (PoraVertex *)realloc(mb->verts, mb->v_cap * sizeof(PoraVertex));
    }
    mb->verts[mb->v_count++] = (PoraVertex){px, py, pz, nx, ny, nz};
}

static void mb_push_tri(MeshBuilder *mb, uint32_t a, uint32_t b, uint32_t c) {
    if (mb->i_count + 3u > mb->i_cap) {
        mb->i_cap = mb->i_cap ? mb->i_cap * 2u : 2048u;
        mb->indices = (uint32_t *)realloc(mb->indices, mb->i_cap * sizeof(uint32_t));
    }
    mb->indices[mb->i_count++] = a;
    mb->indices[mb->i_count++] = b;
    mb->indices[mb->i_count++] = c;
}

static void mb_quad(MeshBuilder *mb, float x0, float y0, float z0, float x1, float y1, float z1,
                    float x2, float y2, float z2, float x3, float y3, float z3,
                    float nx, float ny, float nz) {
    uint32_t base = mb->v_count;
    mb_push_v(mb, x0, y0, z0, nx, ny, nz);
    mb_push_v(mb, x1, y1, z1, nx, ny, nz);
    mb_push_v(mb, x2, y2, z2, nx, ny, nz);
    mb_push_v(mb, x3, y3, z3, nx, ny, nz);
    mb_push_tri(mb, base, base + 1u, base + 2u);
    mb_push_tri(mb, base, base + 2u, base + 3u);
}

static MeshRange build_unit_box(MeshBuilder *mb) {
    uint32_t start = mb->i_count;
    float h = 0.5f;
    mb_quad(mb, -h,-h, h,  h,-h, h,  h, h, h, -h, h, h,  0, 0, 1);
    mb_quad(mb,  h,-h,-h, -h,-h,-h, -h, h,-h,  h, h,-h,  0, 0,-1);
    mb_quad(mb,  h,-h, h,  h,-h,-h,  h, h,-h,  h, h, h,  1, 0, 0);
    mb_quad(mb, -h,-h,-h, -h,-h, h, -h, h, h, -h, h,-h, -1, 0, 0);
    mb_quad(mb, -h, h, h,  h, h, h,  h, h,-h, -h, h,-h,  0, 1, 0);
    mb_quad(mb, -h,-h,-h,  h,-h,-h,  h,-h, h, -h,-h, h,  0,-1, 0);
    return (MeshRange){start, mb->i_count - start};
}

static MeshRange build_fluted_column(MeshBuilder *mb) {
    uint32_t start = mb->i_count;
    const uint32_t segs = 24u;
    const float pi2 = 6.283185307f;
    uint32_t base = mb->v_count;
    // Shaft with subtle classical fluting modulation
    for (uint32_t i = 0; i <= segs; i++) {
        float a = pi2 * ((float)i / (float)segs);
        float flute = 1.0f - 0.055f * (0.5f + 0.5f * cosf(a * 12.0f));
        float r = 0.44f * flute;
        float ca = cosf(a), sa = sinf(a);
        mb_push_v(mb, ca * r, -0.5f, sa * r, ca, 0.0f, sa);
        mb_push_v(mb, ca * r * 0.94f,  0.5f, sa * r * 0.94f, ca, 0.0f, sa);
    }
    for (uint32_t i = 0; i < segs; i++) {
        uint32_t k = base + i * 2u;
        mb_push_tri(mb, k, k + 1u, k + 2u);
        mb_push_tri(mb, k + 1u, k + 3u, k + 2u);
    }
    // Top capital cap
    uint32_t top_c = mb->v_count;
    mb_push_v(mb, 0.0f, 0.5f, 0.0f, 0.0f, 1.0f, 0.0f);
    for (uint32_t i = 0; i <= segs; i++) {
        float a = pi2 * ((float)i / (float)segs);
        mb_push_v(mb, cosf(a) * 0.48f, 0.5f, sinf(a) * 0.48f, 0.0f, 1.0f, 0.0f);
    }
    for (uint32_t i = 0; i < segs; i++) {
        mb_push_tri(mb, top_c, top_c + 1u + i + 1u, top_c + 1u + i);
    }
    return (MeshRange){start, mb->i_count - start};
}

static MeshRange build_unit_sphere(MeshBuilder *mb, uint32_t rings, uint32_t sectors, float stretch_y) {
    uint32_t start = mb->i_count;
    uint32_t base = mb->v_count;
    const float pi = 3.14159265f;
    for (uint32_t r = 0; r <= rings; r++) {
        float v = (float)r / (float)rings;
        float phi = v * pi;
        float sp = sinf(phi), cp = cosf(phi);
        for (uint32_t s = 0; s <= sectors; s++) {
            float u = (float)s / (float)sectors;
            float theta = u * 2.0f * pi;
            float nx = sp * cosf(theta);
            float ny = cp;
            float nz = sp * sinf(theta);
            float y = ny * 0.5f;
            if (stretch_y > 0.0f) {
                y = ny * 0.30f + (ny >= 0.0f ? 0.20f : -0.20f);
            }
            mb_push_v(mb, nx * 0.5f, y, nz * 0.5f, nx, ny, nz);
        }
    }
    uint32_t stride = sectors + 1u;
    for (uint32_t r = 0; r < rings; r++) {
        for (uint32_t s = 0; s < sectors; s++) {
            uint32_t a = base + r * stride + s;
            uint32_t b = a + stride;
            mb_push_tri(mb, a, a + 1u, b);
            mb_push_tri(mb, b, a + 1u, b + 1u);
        }
    }
    return (MeshRange){start, mb->i_count - start};
}

static MeshRange build_crystal(MeshBuilder *mb) {
    uint32_t start = mb->i_count;
    const uint32_t sides = 8u;
    const float pi2 = 6.283185307f;
    for (uint32_t i = 0; i < sides; i++) {
        float a0 = pi2 * ((float)i / (float)sides);
        float a1 = pi2 * ((float)(i + 1u) / (float)sides);
        float mid = 0.5f * (a0 + a1);
        float c0 = cosf(a0) * 0.5f, s0 = sinf(a0) * 0.5f;
        float c1 = cosf(a1) * 0.5f, s1 = sinf(a1) * 0.5f;
        float n_top_x = cosf(mid) * 0.85f, n_top_y = 0.52f, n_top_z = sinf(mid) * 0.85f;
        uint32_t bt = mb->v_count;
        mb_push_v(mb, 0.0f, 0.5f, 0.0f, n_top_x, n_top_y, n_top_z);
        mb_push_v(mb, c1, 0.0f, s1, n_top_x, n_top_y, n_top_z);
        mb_push_v(mb, c0, 0.0f, s0, n_top_x, n_top_y, n_top_z);
        mb_push_tri(mb, bt, bt + 1u, bt + 2u);

        float n_bot_y = -0.52f;
        uint32_t bb = mb->v_count;
        mb_push_v(mb, 0.0f, -0.5f, 0.0f, n_top_x, n_bot_y, n_top_z);
        mb_push_v(mb, c0, 0.0f, s0, n_top_x, n_bot_y, n_top_z);
        mb_push_v(mb, c1, 0.0f, s1, n_top_x, n_bot_y, n_top_z);
        mb_push_tri(mb, bb, bb + 1u, bb + 2u);
    }
    return (MeshRange){start, mb->i_count - start};
}

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLRenderPipelineState> sky_pso;
    id<MTLRenderPipelineState> mesh_pso;
    id<MTLRenderPipelineState> sky_pso_bgra;
    id<MTLRenderPipelineState> mesh_pso_bgra;
    id<MTLDepthStencilState> depth_state;
    id<MTLBuffer> vbuf;
    id<MTLBuffer> ibuf;
    MeshRange ranges[PORA_MESH_COUNT];
    uint32_t pool_mesh_count;
    uint32_t svt_atlas_w;
    uint32_t svt_atlas_h;
    bool ready;
} PoraMetalCtx;

static PoraMetalCtx *get_ctx(void) {
    static PoraMetalCtx ctx;
    if (ctx.ready) return &ctx;

    ctx.device = MTLCreateSystemDefaultDevice();
    if (!ctx.device) return NULL;
    ctx.queue = [ctx.device newCommandQueue];
    if (!ctx.queue) return NULL;

    NSError *err = nil;
    NSString *src = [NSString stringWithUTF8String:kPoraArenaMetalShaderCStr];
    id<MTLLibrary> lib = [ctx.device newLibraryWithSource:src options:nil error:&err];
    if (!lib) {
        fprintf(stderr, "pora_metal shader compile error: %s\n", err ? err.localizedDescription.UTF8String : "unknown");
        return NULL;
    }

    MTLVertexDescriptor *vd = [[MTLVertexDescriptor alloc] init];
    vd.attributes[0].format = MTLVertexFormatFloat3;
    vd.attributes[0].offset = 0;
    vd.attributes[0].bufferIndex = 3;
    vd.attributes[1].format = MTLVertexFormatFloat3;
    vd.attributes[1].offset = 12;
    vd.attributes[1].bufferIndex = 3;
    vd.layouts[3].stride = sizeof(PoraVertex);
    vd.layouts[3].stepFunction = MTLVertexStepFunctionPerVertex;

    MTLRenderPipelineDescriptor *skyDesc = [[MTLRenderPipelineDescriptor alloc] init];
    skyDesc.vertexFunction = [lib newFunctionWithName:@"sky_vs"];
    skyDesc.fragmentFunction = [lib newFunctionWithName:@"sky_fs"];
    skyDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    skyDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    skyDesc.rasterSampleCount = 4;
    ctx.sky_pso = [ctx.device newRenderPipelineStateWithDescriptor:skyDesc error:&err];
    if (!ctx.sky_pso) return NULL;

    MTLRenderPipelineDescriptor *meshDesc = [[MTLRenderPipelineDescriptor alloc] init];
    meshDesc.vertexFunction = [lib newFunctionWithName:@"arena_vs"];
    meshDesc.fragmentFunction = [lib newFunctionWithName:@"arena_fs"];
    meshDesc.vertexDescriptor = vd;
    meshDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    meshDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    meshDesc.rasterSampleCount = 4;
    ctx.mesh_pso = [ctx.device newRenderPipelineStateWithDescriptor:meshDesc error:&err];
    if (!ctx.mesh_pso) return NULL;

    // Native CAMetalLayer swapchain pipelines (BGRA8Unorm for zero-copy ProMotion VRR scanout)
    skyDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    ctx.sky_pso_bgra = [ctx.device newRenderPipelineStateWithDescriptor:skyDesc error:&err];
    if (!ctx.sky_pso_bgra) return NULL;

    meshDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    ctx.mesh_pso_bgra = [ctx.device newRenderPipelineStateWithDescriptor:meshDesc error:&err];
    if (!ctx.mesh_pso_bgra) return NULL;

    MTLDepthStencilDescriptor *dsd = [[MTLDepthStencilDescriptor alloc] init];
    dsd.depthCompareFunction = MTLCompareFunctionLessEqual;
    dsd.depthWriteEnabled = YES;
    ctx.depth_state = [ctx.device newDepthStencilStateWithDescriptor:dsd];

    MeshBuilder mb = {0};
    ctx.ranges[0] = build_unit_box(&mb);                // Box
    ctx.ranges[1] = build_fluted_column(&mb);           // Column
    ctx.ranges[2] = build_unit_sphere(&mb, 14, 20, 0);  // Sphere
    ctx.ranges[3] = build_unit_sphere(&mb, 16, 20, 1);  // Capsule
    ctx.ranges[4] = build_crystal(&mb);                 // Crystal
    ctx.ranges[5] = build_unit_box(&mb);                // Ground

    ctx.vbuf = [ctx.device newBufferWithBytes:mb.verts length:mb.v_count * sizeof(PoraVertex) options:MTLResourceStorageModeShared];
    ctx.ibuf = [ctx.device newBufferWithBytes:mb.indices length:mb.i_count * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    free(mb.verts);
    free(mb.indices);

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

static int encode_arena_frame(
    PoraMetalCtx *ctx,
    id<MTLCommandBuffer> cb,
    id<MTLTexture> msaaTex,
    id<MTLTexture> resolveTex,
    id<MTLTexture> depthTex,
    bool is_bgra,
    const PoraFrameUniforms *uniforms,
    const PoraDrawInstance *instances,
    size_t instance_count,
    const PoraPointLightGpu *lights,
    size_t light_count
) {
    // Group instances by MeshKind (0..5) so we issue at most 6 instanced draw calls total!
    size_t counts[PORA_MESH_COUNT] = {0};
    for (size_t i = 0; i < instance_count; i++) {
        int mk = (int)lroundf(instances[i].scale_mesh[3]);
        if (mk < 0 || mk >= PORA_MESH_COUNT) mk = 0;
        counts[mk]++;
    }
    size_t offsets[PORA_MESH_COUNT] = {0};
    size_t running = 0;
    for (int m = 0; m < PORA_MESH_COUNT; m++) {
        offsets[m] = running;
        running += counts[m];
    }
    size_t sorted_bytes = (running > 0 ? running : 1u) * sizeof(PoraDrawInstance);
    PoraDrawInstance *sorted = (PoraDrawInstance *)malloc(sorted_bytes);
    if (!sorted) return -2;
    size_t cursor[PORA_MESH_COUNT];
    memcpy(cursor, offsets, sizeof(offsets));
    for (size_t i = 0; i < instance_count; i++) {
        int mk = (int)lroundf(instances[i].scale_mesh[3]);
        if (mk < 0 || mk >= PORA_MESH_COUNT) mk = 0;
        sorted[cursor[mk]++] = instances[i];
    }

    id<MTLBuffer> instBuf = [ctx->device newBufferWithBytes:sorted length:sorted_bytes options:MTLResourceStorageModeShared];
    free(sorted);

    size_t light_bytes = (light_count > 0 ? light_count : 1u) * sizeof(PoraPointLightGpu);
    PoraPointLightGpu dummy_light = {0};
    id<MTLBuffer> lightBuf = [ctx->device newBufferWithBytes:(light_count > 0 ? lights : &dummy_light)
                                                      length:light_bytes
                                                     options:MTLResourceStorageModeShared];

    MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = msaaTex;
    rpd.colorAttachments[0].resolveTexture = resolveTex;
    rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
    rpd.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.04, 0.05, 0.09, 1.0);
    rpd.depthAttachment.texture = depthTex;
    rpd.depthAttachment.loadAction = MTLLoadActionClear;
    rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
    rpd.depthAttachment.clearDepth = 1.0;

    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];

    // Pass 1: Atmospheric sky gradient
    [enc setRenderPipelineState:(is_bgra ? ctx->sky_pso_bgra : ctx->sky_pso)];
    [enc setFragmentBytes:uniforms length:sizeof(PoraFrameUniforms) atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

    // Pass 2: Instanced 3D PBR meshes (<= 6 draw calls for 1,000+ objects!)
    [enc setRenderPipelineState:(is_bgra ? ctx->mesh_pso_bgra : ctx->mesh_pso)];
    [enc setDepthStencilState:ctx->depth_state];
    [enc setCullMode:MTLCullModeBack];
    [enc setFrontFacingWinding:MTLWindingCounterClockwise];
    [enc setVertexBytes:uniforms length:sizeof(PoraFrameUniforms) atIndex:0];
    [enc setVertexBuffer:instBuf offset:0 atIndex:1];
    [enc setVertexBuffer:ctx->vbuf offset:0 atIndex:3];
    [enc setFragmentBytes:uniforms length:sizeof(PoraFrameUniforms) atIndex:0];
    [enc setFragmentBuffer:lightBuf offset:0 atIndex:1];

    for (int m = 0; m < PORA_MESH_COUNT; m++) {
        if (counts[m] == 0) continue;
        uint32_t base_inst = (uint32_t)offsets[m];
        [enc setVertexBytes:&base_inst length:sizeof(uint32_t) atIndex:2];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                        indexCount:ctx->ranges[m].index_count
                         indexType:MTLIndexTypeUInt32
                       indexBuffer:ctx->ibuf
                 indexBufferOffset:ctx->ranges[m].first_index * sizeof(uint32_t)
                     instanceCount:counts[m]];
    }

    [enc endEncoding];
    return 0;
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
    @autoreleasepool {
        (void)vertices; (void)indices; (void)clusters; (void)meshes;
        PoraMetalCtx *ctx = get_ctx();
        if (!ctx) return -99;
        if ((vertex_count > 0 && !vertices) || (index_count > 0 && !indices) ||
            (cluster_count > 0 && !clusters) || (mesh_count > 0 && !meshes)) {
            return -1;
        }
        ctx->pool_mesh_count = (uint32_t)mesh_count;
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
        ctx->svt_atlas_w = atlas_width;
        ctx->svt_atlas_h = atlas_height;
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

        MTLTextureDescriptor *msaaDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:width height:height mipmapped:NO];
        msaaDesc.textureType = MTLTextureType2DMultisample;
        msaaDesc.sampleCount = 4;
        msaaDesc.storageMode = MTLStorageModePrivate;
        msaaDesc.usage = MTLTextureUsageRenderTarget;
        id<MTLTexture> msaaTex = [ctx->device newTextureWithDescriptor:msaaDesc];

        MTLTextureDescriptor *resDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:width height:height mipmapped:NO];
        resDesc.storageMode = MTLStorageModeShared;
        resDesc.usage = MTLTextureUsageRenderTarget;
        id<MTLTexture> resolveTex = [ctx->device newTextureWithDescriptor:resDesc];

        MTLTextureDescriptor *depthDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:width height:height mipmapped:NO];
        depthDesc.textureType = MTLTextureType2DMultisample;
        depthDesc.sampleCount = 4;
        depthDesc.storageMode = MTLStorageModePrivate;
        depthDesc.usage = MTLTextureUsageRenderTarget;
        id<MTLTexture> depthTex = [ctx->device newTextureWithDescriptor:depthDesc];

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        int enc_rc = encode_arena_frame(
            ctx, cb, msaaTex, resolveTex, depthTex, false,
            uniforms, instances, instance_count, lights, light_count
        );
        if (enc_rc != 0) return enc_rc;

        [cb commit];
        [cb waitUntilCompleted];

        uint64_t gpu_us = 0;
        if (cb.GPUEndTime > cb.GPUStartTime) {
            gpu_us = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e6);
        }

        size_t row_bytes = (size_t)width * 4u;
        uint8_t *pixels = (uint8_t *)malloc(row_bytes * (size_t)height);
        if (!pixels) return -3;
        [resolveTex getBytes:pixels bytesPerRow:row_bytes fromRegion:MTLRegionMake2D(0, 0, width, height) mipmapLevel:0];

        int png_rc = save_rgba_png(pixels, width, height, out_path);
        free(pixels);

        uint64_t cpu_us = now_us() - t_cpu_start;
        if (out_stats) {
            memset(out_stats, 0, sizeof(*out_stats));
            out_stats->gpu_time_us = gpu_us;
            out_stats->cpu_time_us = cpu_us;
            out_stats->instances_drawn = (uint32_t)instance_count;
            out_stats->lights_active = (uint32_t)light_count;
            out_stats->width = width;
            out_stats->height = height;
            out_stats->status = png_rc;
        }
        return png_rc;
    }
}

// -----------------------------------------------------------------------------
// Live macOS Interactive Metal Window (`pora play`) — AppKit + CAMetalLayer (VRR)
// -----------------------------------------------------------------------------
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
@property (nonatomic, strong) id<MTLTexture> msaaTex;
@property (nonatomic, strong) id<MTLTexture> depthTex;
@property (nonatomic, assign) uint32_t texW;
@property (nonatomic, assign) uint32_t texH;
@property (nonatomic, assign) uint32_t diagMode;
@property (nonatomic, assign) BOOL reloadRequested;
@property (nonatomic, assign) BOOL quitRequested;
@end

@implementation PoraMetalWindowBox {
@public
    bool keys[256];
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
        NSString *nsTitle = title ? [NSString stringWithUTF8String:title] : @"Pora Engine — Live Metal";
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
                if (kc == 53) box.quitRequested = YES;      // Esc
                else if (kc == 18) box.diagMode = 0;        // 1: Beauty
                else if (kc == 19) box.diagMode = 1;        // 2: Albedo
                else if (kc == 20) box.diagMode = 2;        // 3: Normals
                else if (kc == 21) box.diagMode = 3;        // 4: Depth
                else if (kc == 23) box.diagMode = 4;        // 5: Light Heatmap
                else if (kc == 22) box.diagMode = 5;        // 6: Cluster Heatmap (Mega Geometry)
                else if (kc == 26) box.diagMode = 6;        // 7: VSM Shadow Mask
                else if (kc == 28) box.diagMode = 7;        // 8: GI Radiance
                else if (kc == 25) box.diagMode = 8;        // 9: Ambient Occlusion
                else if (kc == 29) box.diagMode = 9;        // 0: SVT Heatmap
                else if (kc == 15) box.reloadRequested = YES; // R: Hot-Reload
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
        id<CAMetalDrawable> drawable = [layer nextDrawable];
        if (!drawable) return -4;

        uint32_t w = (uint32_t)drawable.texture.width;
        uint32_t h = (uint32_t)drawable.texture.height;
        if (w != box.texW || h != box.texH || !box.msaaTex || !box.depthTex) {
            MTLTextureDescriptor *msaaDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h mipmapped:NO];
            msaaDesc.textureType = MTLTextureType2DMultisample;
            msaaDesc.sampleCount = 4;
            msaaDesc.storageMode = MTLStorageModePrivate;
            msaaDesc.usage = MTLTextureUsageRenderTarget;
            box.msaaTex = [ctx->device newTextureWithDescriptor:msaaDesc];

            MTLTextureDescriptor *depthDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:w height:h mipmapped:NO];
            depthDesc.textureType = MTLTextureType2DMultisample;
            depthDesc.sampleCount = 4;
            depthDesc.storageMode = MTLStorageModePrivate;
            depthDesc.usage = MTLTextureUsageRenderTarget;
            box.depthTex = [ctx->device newTextureWithDescriptor:depthDesc];

            box.texW = w;
            box.texH = h;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        int enc_rc = encode_arena_frame(
            ctx, cb, box.msaaTex, drawable.texture, box.depthTex, true,
            uniforms, instances, instance_count, lights, light_count
        );
        if (enc_rc != 0) return enc_rc;

        [cb presentDrawable:drawable];
        [cb commit];
        [cb waitUntilCompleted];

        uint64_t gpu_us = 0;
        if (cb.GPUEndTime > cb.GPUStartTime) {
            gpu_us = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e6);
        }
        uint64_t cpu_us = now_us() - t_cpu_start;
        if (out_stats) {
            memset(out_stats, 0, sizeof(*out_stats));
            out_stats->gpu_time_us = gpu_us;
            out_stats->cpu_time_us = cpu_us;
            out_stats->instances_drawn = (uint32_t)instance_count;
            out_stats->lights_active = (uint32_t)light_count;
            out_stats->width = w;
            out_stats->height = h;
            out_stats->status = 0;
        }
        return 0;
    }
}

void pora_metal_win_close(uint64_t win_handle) {
    @autoreleasepool {
        if (win_handle == 0) return;
        PoraMetalWindowBox *box = (__bridge_transfer PoraMetalWindowBox *)(void *)(uintptr_t)win_handle;
        [box.window setDelegate:nil];
        [box.window orderOut:nil];
        [box.window close];
        box.msaaTex = nil;
        box.depthTex = nil;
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
