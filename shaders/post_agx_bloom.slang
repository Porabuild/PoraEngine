// Pora Engine — Pass 5: Volumetric Height Fog + VSM Sun Shafts + 5-Mip Dual-Kawase Bloom (Karis Filter) + Troy Sobotka AgX
// Compiles cleanly via `slangc` to SPIR-V 1.6, Metal MSL, WebGPU WGSL, and DX12 HLSL SM 6.6.
// Frozen Set 0 / Space 0 / @group(0) bindings matching `docs/WAVE4_ABI_CONTRACT.md` §4 Pass 5.
#include "pora_common.slang"

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u : register(b0, space0);
[[vk::binding(1, 0)]] Texture2D<float4> hdr_scene : register(t1, space0);
[[vk::binding(2, 0)]] Texture2D<float> scene_depth : register(t2, space0);
[[vk::binding(3, 0)]] Texture2D<float4> bloom_tex : register(t3, space0);
[[vk::binding(4, 0)]] SamplerState linear_clamp : register(s4, space0);
[[vk::binding(5, 0)]] Texture2D<float> vsm_atlas : register(t5, space0);
[[vk::binding(6, 0)]] [[vk::image_format("rgba16f")]] WTexture2D<float4> bloom_out : register(u6, space0);

struct PostVSOut {
    float4 clip_pos : SV_Position;
    float2 uv : TEXCOORD0;
};

float karis_weight(float3 c) {
    float luma = dot(max(c, float3(0.0, 0.0, 0.0)), float3(0.2126, 0.7152, 0.0722));
    return 1.0 / (1.0 + luma);
}

float3 soft_bloom_prefilter(float3 c, float threshold) {
    float br = max(c.r, max(c.g, c.b));
    float knee = threshold * 0.45;
    float soft = clamp(br - threshold + knee, 0.0, 2.0 * knee);
    soft = (soft * soft) / max(4.0 * knee, 1e-4);
    float contrib = max(soft, br - threshold) / max(br, 1e-4);
    // Cap extreme fireflies while keeping plasma/braziers radiant
    return min(c * max(contrib, 0.0), float3(12.0, 12.0, 12.0));
}

// =============================================================================
// 1. Dual-Kawase / 13-Tap Bloom Downsample (with Karis Firefly Suppression on Mip 0)
//    Reads source mip from `hdr_scene` (t1) and writes downsampled mip to `bloom_out` (u6).
// =============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void bloom_downsample_cs(uint3 tid : SV_DispatchThreadID) {
    uint dst_w, dst_h;
    bloom_out.GetDimensions(dst_w, dst_h);
    if (tid.x >= dst_w || tid.y >= dst_h) return;

    uint src_w, src_h;
    hdr_scene.GetDimensions(src_w, src_h);
    float2 texel = float2(1.0 / max((float)src_w, 1.0), 1.0 / max((float)src_h, 1.0));
    float2 uv = (float2((float)tid.x + 0.5, (float)tid.y + 0.5)) / float2((float)dst_w, (float)dst_h);

    // 13-tap Jimenez / Dual-Kawase filter pattern
    float3 a = hdr_scene.SampleLevel(linear_clamp, uv + float2(-2.0,  2.0) * texel, 0.0).rgb;
    float3 b = hdr_scene.SampleLevel(linear_clamp, uv + float2( 0.0,  2.0) * texel, 0.0).rgb;
    float3 c = hdr_scene.SampleLevel(linear_clamp, uv + float2( 2.0,  2.0) * texel, 0.0).rgb;
    float3 d = hdr_scene.SampleLevel(linear_clamp, uv + float2(-2.0,  0.0) * texel, 0.0).rgb;
    float3 e = hdr_scene.SampleLevel(linear_clamp, uv,                              0.0).rgb;
    float3 f = hdr_scene.SampleLevel(linear_clamp, uv + float2( 2.0,  0.0) * texel, 0.0).rgb;
    float3 g = hdr_scene.SampleLevel(linear_clamp, uv + float2(-2.0, -2.0) * texel, 0.0).rgb;
    float3 h = hdr_scene.SampleLevel(linear_clamp, uv + float2( 0.0, -2.0) * texel, 0.0).rgb;
    float3 i = hdr_scene.SampleLevel(linear_clamp, uv + float2( 2.0, -2.0) * texel, 0.0).rgb;

    float3 j = hdr_scene.SampleLevel(linear_clamp, uv + float2(-1.0,  1.0) * texel, 0.0).rgb;
    float3 k = hdr_scene.SampleLevel(linear_clamp, uv + float2( 1.0,  1.0) * texel, 0.0).rgb;
    float3 l = hdr_scene.SampleLevel(linear_clamp, uv + float2(-1.0, -1.0) * texel, 0.0).rgb;
    float3 m = hdr_scene.SampleLevel(linear_clamp, uv + float2( 1.0, -1.0) * texel, 0.0).rgb;

    // Detect Mip 0 (source matches full viewport dimensions) -> apply soft threshold + Karis firefly filter!
    bool is_mip0 = (src_w >= (uint)max(u.viewport_counts.x - 2.0, 1.0));
    float3 res;
    if (is_mip0) {
        float thr = max(u.post_params.y, 0.65);
        a = soft_bloom_prefilter(a, thr); b = soft_bloom_prefilter(b, thr); c = soft_bloom_prefilter(c, thr);
        d = soft_bloom_prefilter(d, thr); e = soft_bloom_prefilter(e, thr); f = soft_bloom_prefilter(f, thr);
        g = soft_bloom_prefilter(g, thr); h = soft_bloom_prefilter(h, thr); i = soft_bloom_prefilter(i, thr);
        j = soft_bloom_prefilter(j, thr); k = soft_bloom_prefilter(k, thr); l = soft_bloom_prefilter(l, thr);
        m = soft_bloom_prefilter(m, thr);

        float3 g0 = (a + b + d + e) * 0.25;
        float3 g1 = (b + c + e + f) * 0.25;
        float3 g2 = (d + e + g + h) * 0.25;
        float3 g3 = (e + f + h + i) * 0.25;
        float3 g4 = (j + k + l + m) * 0.25;

        float w0 = karis_weight(g0) * 0.125;
        float w1 = karis_weight(g1) * 0.125;
        float w2 = karis_weight(g2) * 0.125;
        float w3 = karis_weight(g3) * 0.125;
        float w4 = karis_weight(g4) * 0.500;
        res = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / max(w0 + w1 + w2 + w3 + w4, 1e-5);
    } else {
        res = e * 0.125
            + (a + c + g + i) * 0.03125
            + (b + d + f + h) * 0.0625
            + (j + k + l + m) * 0.125;
    }

    bloom_out.Store(tid.xy, float4(max(res, float3(0.0, 0.0, 0.0)), 1.0));
}

// =============================================================================
// 2. Dual-Kawase 9-Tap Tent Filter Bloom Upsample
//    Blends upsampled lower mip (`bloom_tex`, t3) with current mip (`hdr_scene`, t1) into `bloom_out` (u6).
// =============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void bloom_upsample_cs(uint3 tid : SV_DispatchThreadID) {
    uint dst_w, dst_h;
    bloom_out.GetDimensions(dst_w, dst_h);
    if (tid.x >= dst_w || tid.y >= dst_h) return;

    uint lo_w, lo_h;
    bloom_tex.GetDimensions(lo_w, lo_h);
    float2 texel = float2(1.0 / max((float)lo_w, 1.0), 1.0 / max((float)lo_h, 1.0)) * 1.15;
    float2 uv = (float2((float)tid.x + 0.5, (float)tid.y + 0.5)) / float2((float)dst_w, (float)dst_h);

    float3 up =
          bloom_tex.SampleLevel(linear_clamp, uv + float2(-1.0,  1.0) * texel, 0.0).rgb * 1.0
        + bloom_tex.SampleLevel(linear_clamp, uv + float2( 0.0,  1.0) * texel, 0.0).rgb * 2.0
        + bloom_tex.SampleLevel(linear_clamp, uv + float2( 1.0,  1.0) * texel, 0.0).rgb * 1.0
        + bloom_tex.SampleLevel(linear_clamp, uv + float2(-1.0,  0.0) * texel, 0.0).rgb * 2.0
        + bloom_tex.SampleLevel(linear_clamp, uv,                              0.0).rgb * 4.0
        + bloom_tex.SampleLevel(linear_clamp, uv + float2( 1.0,  0.0) * texel, 0.0).rgb * 2.0
        + bloom_tex.SampleLevel(linear_clamp, uv + float2(-1.0, -1.0) * texel, 0.0).rgb * 1.0
        + bloom_tex.SampleLevel(linear_clamp, uv + float2( 0.0, -1.0) * texel, 0.0).rgb * 2.0
        + bloom_tex.SampleLevel(linear_clamp, uv + float2( 1.0, -1.0) * texel, 0.0).rgb * 1.0;
    up *= (1.0 / 16.0);

    float3 cur = hdr_scene.SampleLevel(linear_clamp, uv, 0.0).rgb;
    bloom_out.Store(tid.xy, float4(cur + up * 0.72, 1.0));
}

// =============================================================================
// 3. Fullscreen Post-Process: Volumetric Height Fog & VSM Sun Shafts + Bloom + Troy Sobotka AgX
// =============================================================================
[shader("vertex")]
PostVSOut post_agx_vs(uint vid : SV_VertexID) {
    float2 pos[3] = {
        float2(-1.0, -1.0),
        float2(3.0, -1.0),
        float2(-1.0, 3.0)
    };
    PostVSOut o;
    o.clip_pos = float4(pos[vid], 0.0, 1.0);
    // Flip Y so uv=(0,0) maps to top-left of sampled render target across Metal/Vulkan/DX12/WebGPU
    o.uv = float2(pos[vid].x * 0.5 + 0.5, 0.5 - pos[vid].y * 0.5);
    return o;
}

float henyey_greenstein(float cos_theta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.05);
    return (1.0 - g2) / (4.0 * 3.14159265 * denom * sqrt(denom));
}

[shader("fragment")]
float4 post_agx_fs(PostVSOut inp) : SV_Target {
    float mode = u.ground_color_mode.w;
    float4 scene_col = hdr_scene.SampleLevel(linear_clamp, inp.uv, 0.0);

    // Diagnostic modes 1..9 pass through untouched (never alter normals/depth/VSM/GI/AO/SVT/clusters!)
    if (mode > 0.5) {
        return float4(scene_col.rgb, 1.0);
    }

    float3 hdr = max(scene_col.rgb, float3(0.0, 0.0, 0.0));
    uint dw, dh;
    scene_depth.GetDimensions(dw, dh);
    int2 ddim = int2(max((int)dw, 1), max((int)dh, 1));
    int2 dpx = clamp(int2(inp.uv * float2((float)ddim.x, (float)ddim.y)), int2(0, 0), ddim - int2(1, 1));
    float depth01 = scene_depth.Load(int3(dpx, 0));

    uint vw, vh;
    vsm_atlas.GetDimensions(vw, vh);
    int2 vdim = int2(max((int)vw, 1), max((int)vh, 1));

    // 1. Volumetric Exponential Height Fog + VSM-Occluded Sun Shafts (12-step jittered raymarch)
    float4 ivp0, ivp1, ivp2, ivp3;
    invert_mat4_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, ivp0, ivp1, ivp2, ivp3);

    float3 cam_pos = u.camera_pos_time.xyz;
    float3 world_p = reconstruct_world_pos(inp.uv, min(depth01, 0.9992), ivp0, ivp1, ivp2, ivp3);
    float3 ray_vec = world_p - cam_pos;
    float ray_len = length(ray_vec);
    float3 ray_dir = ray_vec / max(ray_len, 1e-4);
    float march_dist = (depth01 >= 0.9992) ? 46.0 : min(ray_len, 52.0);

    float base_fog_d = max(u.sky_zenith_fog.w, 0.004) * 0.55;
    float height_falloff = max(u.post_params.w, 0.16);
    float3 sunL = normalize(u.sun_dir_intensity.xyz);
    float phase = henyey_greenstein(dot(ray_dir, sunL), 0.65);
    float jitter = interleaved_gradient_noise(inp.clip_pos.xy, u.svt_params.z);

    float3 fog_ambient = lerp(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, 0.58) * 0.35;
    float3 inscatter = float3(0.0, 0.0, 0.0);
    float transmittance = 1.0;

    uint flags = (uint)u.svt_params.w;
    bool has_vsm = ((flags & PORA_FLAG_VSM) != 0u);
    float step_dt = march_dist * (1.0 / 12.0);

    for (uint s = 0u; s < 12u; s++) {
        float t = ((float)s + jitter) * step_dt;
        float3 sp = cam_pos + ray_dir * t;
        // Atmospheric courtyard mist hugging low stone floor + subtle distance build-up (never washes foreground blacks!)
        float dist_fade = smoothstep(8.0, 26.0, t);
        float h_density = exp(-max(sp.y + 0.2, 0.0) * (height_falloff * 1.4));
        float sigma = base_fog_d * (0.25 + 1.15 * h_density) * (0.35 + 0.65 * dist_fade);

        float sun_lit = 1.0;
        if (has_vsm) {
            float4 sc = mul_cols(u.sun_vp_col0, u.sun_vp_col1, u.sun_vp_col2, u.sun_vp_col3, float4(sp, 1.0));
            float3 sndc = sc.xyz / max(abs(sc.w), 1e-5);
            float2 suv = float2(sndc.x * 0.5 + 0.5, 0.5 - sndc.y * 0.5);
            if (suv.x > 0.002 && suv.x < 0.998 && suv.y > 0.002 && suv.y < 0.998 && sndc.z > 0.0 && sndc.z < 1.0) {
                int2 vpx = clamp(int2(suv * float2((float)vdim.x, (float)vdim.y)), int2(0, 0), vdim - int2(1, 1));
                float vd = vsm_atlas.Load(int3(vpx, 0));
                sun_lit = (sndc.z <= vd + 0.0025) ? 1.0 : 0.02;
            }
        }

        // Volumetric golden sun shafts carving through column shadows + deep twilight atmospheric mist
        float3 step_scatter = fog_ambient
            + u.sun_color_ambient.rgb * (u.sun_dir_intensity.w * sun_lit * (0.045 + phase * 0.55));
        float step_ext = exp(-sigma * step_dt);
        inscatter += transmittance * step_scatter * (1.0 - step_ext);
        transmittance *= step_ext;
    }

    if (depth01 < 0.9992) {
        hdr = hdr * lerp(1.0, transmittance, 0.75) + inscatter * 0.45;
    } else {
        hdr = hdr + inscatter * 0.22;
    }

    // 2. Dual-Kawase Bloom Composite (soft cinematic halation on obelisk, braziers, plasma bolts & hero aura)
    float bloom_int = (u.post_params.z > 0.0) ? u.post_params.z : 0.32;
    float3 bloom = bloom_tex.SampleLevel(linear_clamp, inp.uv, 0.0).rgb;
    hdr += bloom * (bloom_int * 1.15);

    // 3. Exposure + Authentic Troy Sobotka AgX Filmic Tonemapping -> sRGB
    float exposure = (u.post_params.x > 0.01) ? u.post_params.x : max(u.sky_horizon_exp.w, 1.0);
    float3 srgb = agx_tonemap_srgb(hdr * (exposure * 1.18));

    // Subtle cinematic edge vignette (keeps center crisp, gently frames courtyard edges)
    float2 vig_v = inp.uv * 2.0 - 1.0;
    float vig = 1.0 - dot(vig_v, vig_v) * 0.065;
    srgb *= saturate(vig);

    return float4(srgb, 1.0);
}
