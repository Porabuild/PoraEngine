// The denoiser of traced pictures: MetalFX (macOS 26) makes the full picture from a smaller one, what earlier pictures
// knew, and how everything moved. Part of `pora_metal.m`, which includes it once. The shaders are in `arena_traced.slang`.
#ifndef PORA_DENOISE_H
#define PORA_DENOISE_H

// An engine built with an older SDK works, without this denoiser
#ifndef PORA_METALFX_DENOISER
#define PORA_METALFX_DENOISER (__MAC_OS_X_VERSION_MAX_ALLOWED >= 260000)
#endif

// What a single picture collects before it is shown, so that it is as sharp as a running game
#define PORA_SMALL_FIRST 24u
#define PORA_SMALL_STEPS 32u

static float small_step(uint32_t i, uint32_t base) {
    float f = 1.0f, v = 0.0f;
    for (; i > 0u; i /= base) { f /= (float)base; v += f * (float)(i % base); }
    return v - 0.5f;
}

#if PORA_METALFX_DENOISER
static id<MTLTexture> small_picture(PoraMetalCtx *ctx, MTLPixelFormat format, uint32_t w, uint32_t h) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    if (format == MTLPixelFormatDepth32Float || format == MTLPixelFormatRGBA8Unorm_sRGB) d.usage &= ~MTLTextureUsageShaderWrite;
    return [ctx->device newTextureWithDescriptor:d];
}
#endif

// Whether this Mac has the denoiser at all
static bool small_can(PoraMetalCtx *ctx) {
#if PORA_METALFX_DENOISER
    if (@available(macOS 26.0, *)) return ctx->rays.small_pso != nil && [MTLFXTemporalDenoisedScalerDescriptor supportsDevice:ctx->device];
#endif
    (void)ctx;
    return false;
}

// Gets the denoiser ready for a picture of this size. `false` where there is none.
static bool small_ready(PoraMetalCtx *ctx, PoraTargetSet *ts) {
    PoraSmall *s = &ts->small;
    if (s->tried) return s->scaler != nil;
    s->tried = true;
    if (!small_can(ctx)) return false;
#if PORA_METALFX_DENOISER
    if (@available(macOS 26.0, *)) {
        MTLFXTemporalDenoisedScalerDescriptor *d = [MTLFXTemporalDenoisedScalerDescriptor new];
        s->w = (ts->width * 2u + 2u) / 3u;
        s->h = (ts->height * 2u + 2u) / 3u;
        d.colorTextureFormat = d.outputTextureFormat = d.normalTextureFormat = MTLPixelFormatRGBA16Float;
        d.depthTextureFormat = MTLPixelFormatDepth32Float;
        d.motionTextureFormat = MTLPixelFormatRG16Float;
        d.diffuseAlbedoTextureFormat = d.specularAlbedoTextureFormat = MTLPixelFormatRGBA8Unorm_sRGB;
        d.roughnessTextureFormat = MTLPixelFormatR8Unorm;
        d.inputWidth = s->w;
        d.inputHeight = s->h;
        d.outputWidth = ts->width;
        d.outputHeight = ts->height;
        d.requiresSynchronousInitialization = YES;
        id<MTLFXTemporalDenoisedScaler> f = [d newTemporalDenoisedScalerWithDevice:ctx->device];
        if (!f) return false;
        const MTLPixelFormat formats[PORA_SMALL_PICTURES] = { MTLPixelFormatRGBA16Float, MTLPixelFormatRG16Float, MTLPixelFormatRGBA8Unorm_sRGB, MTLPixelFormatRGBA8Unorm_sRGB, MTLPixelFormatRGBA16Float, MTLPixelFormatR8Unorm };
        for (uint32_t i = 0; i < PORA_SMALL_PICTURES; i++) if (!(s->pic[i] = small_picture(ctx, formats[i], s->w, s->h))) return false;
        s->depth = small_picture(ctx, MTLPixelFormatDepth32Float, s->w, s->h);
        if (!s->depth) return false;
        f.colorTexture = s->pic[0];
        f.motionTexture = s->pic[1];
        f.diffuseAlbedoTexture = s->pic[2];
        f.specularAlbedoTexture = s->pic[3];
        f.normalTexture = s->pic[4];
        f.roughnessTexture = s->pic[5];
        f.depthTexture = s->depth;
        f.depthReversed = NO;
        f.motionVectorScaleX = f.motionVectorScaleY = 1.0f;
        s->scaler = f;
    }
#endif
    return s->scaler != nil;
}

static float small_gap(const PoraDrawInstance *a, const PoraDrawInstance *b) {
    float x = a->pos_yaw[0] - b->pos_yaw[0], y = a->pos_yaw[1] - b->pos_yaw[1], z = a->pos_yaw[2] - b->pos_yaw[2];
    return x * x + y * y + z * z;
}

// Finds out where each thing was in the last picture. Things have no names here, but they come in nearly the same order.
static bool small_motion(PoraMetalCtx *ctx, uint32_t ring_idx, const PoraDrawInstance *now, uint32_t count, uint32_t mesh_count, const uint32_t *offsets, bool still) {
    PoraRays *r = &ctx->rays;
    if (!ray_buffer(ctx, &r->old_instances[ring_idx], PORA_MAX_INSTANCES * sizeof(PoraDrawInstance), MTLResourceStorageModeShared)
        || !ray_buffer(ctx, &r->old_bones[ring_idx], PORA_MAX_SKIN_BONES * sizeof(PoraBoneMatGpu), MTLResourceStorageModeShared)) return false;
    if (!r->was) r->was = calloc(PORA_MAX_INSTANCES, sizeof(PoraDrawInstance));
    if (!r->was_bones) r->was_bones = calloc(PORA_MAX_SKIN_BONES, sizeof(PoraBoneMatGpu));
    if (!r->was || !r->was_bones) return false;
    uint32_t bones = ctx->bone_palette_count < PORA_MAX_SKIN_BONES ? ctx->bone_palette_count : PORA_MAX_SKIN_BONES;
    if (still) {
        memcpy(r->was, now, (size_t)count * sizeof(PoraDrawInstance));
        memcpy(r->was_bones, ctx->bone_palettes, (size_t)bones * sizeof(PoraBoneMatGpu));
        r->was_count = count;
        r->was_bone_count = bones;
    }
    // A character that was not there has its pose of now; those bones follow the old ones
    PoraBoneMatGpu *old_bones = r->old_bones[ring_idx].contents;
    memcpy(old_bones, r->was_bones, (size_t)r->was_bone_count * sizeof(PoraBoneMatGpu));
    PoraDrawInstance *old = r->old_instances[ring_idx].contents;
    uint32_t cursor[PORA_MAX_MESH_SLOTS];
    memcpy(cursor, offsets, sizeof(cursor));
    int64_t shift = 0;
    for (uint32_t i = 0; i < count; i++) {
        const PoraDrawInstance *n = &now[i], *found = NULL;
        int mk = (int)lroundf(n->scale_mesh[3]);
        if (mk < 0 || (uint32_t)mk >= mesh_count) mk = 0;
        if (inst_is_skinned(n)) {
            float best = 0.36f;
            for (uint32_t k = 0; k < r->was_count; k++) {
                if (!inst_is_skinned(&r->was[k])) continue;
                float d = small_gap(n, &r->was[k]);
                if (d < best) { best = d; found = &r->was[k]; }
            }
        } else {
            #define WAS(k) ((k) >= 0 && (k) < (int64_t)r->was_count ? &r->was[k] : NULL)
            const PoraDrawInstance *same = WAS((int64_t)i + shift);
            if (same && memcmp(same, n, sizeof(*n)) == 0) found = same;
            for (int64_t k = 1; k <= 16 && !found; k++) {
                for (int64_t side = -1; side <= 1 && !found; side += 2) {
                    const PoraDrawInstance *c = WAS((int64_t)i + shift + k * side);
                    if (c && memcmp(c, n, sizeof(*n)) == 0) { found = c; shift += k * side; }
                }
            }
            if (!found && same && !inst_is_skinned(same) && same->scale_mesh[3] == n->scale_mesh[3] && small_gap(n, same) < 1.0f) found = same;
            #undef WAS
        }
        PoraDrawInstance *to = &old[cursor[mk]++];
        *to = found ? *found : *n;
        // Its own pose of now is not among the old ones, so it counts as unmoved and stiff for one picture
        if (!found && inst_is_skinned(n)) {
            uint32_t bits = (uint32_t)llroundf(n->metal_emit_flash[3]), base = ((bits >> 12u) & 0xFFFu) - 1u, own = r->was_bone_count, joints = PORA_SMALL_JOINTS;
            if (base < bones && base + joints > bones) joints = bones - base;
            if (base < bones && own + joints <= PORA_MAX_SKIN_BONES - 2u) {
                memcpy(&old_bones[own], &ctx->bone_palettes[base], (size_t)joints * sizeof(PoraBoneMatGpu));
                to->metal_emit_flash[3] = (float)((bits & 0xFFFu) | ((own + 1u) << 12u));
                r->was_bone_count = own + joints;
            }
        }
    }
    memcpy(r->was, now, (size_t)count * sizeof(PoraDrawInstance));
    memcpy(r->was_bones, ctx->bone_palettes, (size_t)bones * sizeof(PoraBoneMatGpu));
    r->was_count = count;
    r->was_bone_count = bones;
    return true;
}

static void small_encode(id<MTLCommandBuffer> cb, PoraTargetSet *ts, const PoraFrameUniforms *u, const float shake[4], id<MTLTexture> to, bool forget) {
#if PORA_METALFX_DENOISER
    if (@available(macOS 26.0, *)) {
        id<MTLFXTemporalDenoisedScaler> f = ts->small.scaler;
        // From the one matrix of the picture to the two of the denoiser
        simd_float4 rx = { u->vp_col0[0], u->vp_col1[0], u->vp_col2[0], 0 }, ry = { u->vp_col0[1], u->vp_col1[1], u->vp_col2[1], 0 }, rw = { u->vp_col0[3], u->vp_col1[3], u->vp_col2[3], 0 };
        rx = simd_normalize(rx); ry = simd_normalize(ry); rw = -simd_normalize(rw);
        simd_float4 eye = { u->camera_pos_time[0], u->camera_pos_time[1], u->camera_pos_time[2], 0 };
        rx.w = -simd_dot(rx, eye); ry.w = -simd_dot(ry, eye); rw.w = -simd_dot(rw, eye);
        simd_float4x4 view = simd_matrix_from_rows(rx, ry, rw, (simd_float4){ 0, 0, 0, 1 });
        simd_float4x4 vp;
        memcpy(&vp, &u->vp_col0, sizeof(vp));
        f.worldToViewMatrix = view;
        f.viewToClipMatrix = simd_mul(vp, simd_inverse(view));
        f.jitterOffsetX = shake[0];
        f.jitterOffsetY = shake[1];
        f.shouldResetHistory = forget;
        f.outputTexture = to;
        [f encodeToCommandBuffer:cb];
    }
#else
    (void)cb; (void)ts; (void)u; (void)shake; (void)to; (void)forget;
#endif
}

#endif
