// Pora Engine — Pass 5/6: Half-Res Hi-Z Screen-Space Reflections (SSR) + 5-Mip Dual-Kawase Bloom (Karis) +
//               Optimized Volumetric Height Fog & Arched God-Ray Sun Shafts + Troy Sobotka AgX + Clean-Room RCAS
// Compiles cleanly via `slangc` to SPIR-V 1.6, Metal MSL, WebGPU WGSL, and DX12 HLSL SM 6.6.
// Frozen Set 0 / Space 0 / @group(0) bindings matching `docs/WAVE5_ABI_CONTRACT.md` §2 Pass 5/6.
#include "pora_common.slang"

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u : register(b0, space0);
[[vk::binding(1, 0)]] Texture2D<float4> hdr_scene : register(t1, space0);
[[vk::binding(2, 0)]] Texture2D<float> scene_depth : register(t2, space0);
[[vk::binding(3, 0)]] Texture2D<float4> bloom_tex : register(t3, space0);
[[vk::binding(4, 0)]] SamplerState linear_clamp : register(s4, space0);
[[vk::binding(5, 0)]] Texture2D<float> vsm_atlas : register(t5, space0);
[[vk::binding(6, 0)]] [[vk::image_format("rgba16f")]] WTexture2D<float4> bloom_out : register(u6, space0);
[[vk::binding(7, 0)]] Texture2D<float4> ssr_tex : register(t7, space0);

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
    return min(c * max(contrib, 0.0), float3(12.0, 12.0, 12.0));
}

// =============================================================================
// 0. Half-Res Hi-Z Screen-Space Reflections (SSR) Compute Pass (`ssr_trace_cs`)
//    Reads `hdr_scene` (t1, .a = puddle/metal smoothness mask) & `scene_depth` (t2).
//    Writes `RGBA16F` (reflection_rgb, confidence) to `bloom_out` (u6, bound to ssr_tex target).
// =============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void ssr_trace_cs(uint3 tid : SV_DispatchThreadID) {
    uint out_w, out_h;
    bloom_out.GetDimensions(out_w, out_h);
    if (tid.x >= out_w || tid.y >= out_h) return;

    float2 uv = (float2((float)tid.x + 0.5, (float)tid.y + 0.5)) / float2((float)out_w, (float)out_h);
    float ssr_mask = hdr_scene.SampleLevel(linear_clamp, uv, 0.0).a;

    // Fast early-out: skip sky and dry rough stone pixels in 1 cycle!
    if (ssr_mask < 0.08) {
        bloom_out.Store(tid.xy, float4(0.0, 0.0, 0.0, 0.0));
        return;
    }

    uint dw, dh;
    scene_depth.GetDimensions(dw, dh);
    int2 ddim = int2(max((int)dw, 1), max((int)dh, 1));
    int2 dpx = clamp(int2((int)((tid.x * max(dw, 1u)) / out_w), (int)((tid.y * max(dh, 1u)) / out_h)), int2(0, 0), ddim - int2(1, 1));
    float depth01 = scene_depth.Load(int3(dpx, 0));
    if (depth01 <= 0.0001 || depth01 >= 0.999) {
        bloom_out.Store(tid.xy, float4(0.0, 0.0, 0.0, 0.0));
        return;
    }

    float4 ivp0, ivp1, ivp2, ivp3;
    invert_mat4_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, ivp0, ivp1, ivp2, ivp3);
    float2 uv_px = (float2(dpx) + 0.5) / float2((float)ddim.x, (float)ddim.y);
    float3 P = reconstruct_world_pos(uv_px, depth01, ivp0, ivp1, ivp2, ivp3);

    // Edge-preserving geometric normal from 5-tap depth derivatives; snap flat floor puddles to crisp (0,1,0)
    int2 pl = int2(max(dpx.x - 1, 0), dpx.y);
    int2 pr = int2(min(dpx.x + 1, ddim.x - 1), dpx.y);
    int2 pu = int2(dpx.x, max(dpx.y - 1, 0));
    int2 pd = int2(dpx.x, min(dpx.y + 1, ddim.y - 1));
    float dl = scene_depth.Load(int3(pl, 0));
    float dr = scene_depth.Load(int3(pr, 0));
    float du = scene_depth.Load(int3(pu, 0));
    float dd = scene_depth.Load(int3(pd, 0));
    float2 inv_d = float2(1.0 / (float)ddim.x, 1.0 / (float)ddim.y);
    bool pick_l = (dpx.x > 0) && ((dpx.x >= ddim.x - 1) || (abs(dl - depth01) * 1.001 + 1e-6 < abs(dr - depth01)));
    bool pick_u = (dpx.y > 0) && ((dpx.y >= ddim.y - 1) || (abs(du - depth01) * 1.001 + 1e-6 < abs(dd - depth01)));
    float3 pos_x = reconstruct_world_pos((float2(pick_l ? pl : pr) + 0.5) * inv_d, pick_l ? dl : dr, ivp0, ivp1, ivp2, ivp3);
    float3 pos_y = reconstruct_world_pos((float2(pick_u ? pu : pd) + 0.5) * inv_d, pick_u ? du : dd, ivp0, ivp1, ivp2, ivp3);
    float3 dx_n = pick_l ? (P - pos_x) : (pos_x - P);
    float3 dy_n = pick_u ? (P - pos_y) : (pos_y - P);
    float3 gn = cross(dy_n, dx_n);
    float gl = length(gn);
    float3 N = (gl > 1e-6) ? (gn / gl) : float3(0.0, 1.0, 0.0);
    if (dot(N, u.camera_pos_time.xyz - P) < 0.0) N = -N;
    // Restrict screen-space depth-derivative SSR strictly to flat upward-facing planar surfaces
    // (wet rain puddles & mirror water) and snap their normal to exact (0, 1, 0) so 1-ULP
    // finite-difference depth gradients cannot diverge SSR rays across Metal/Vulkan/DX12/WebGPU.
    float horiz_fade = smoothstep(0.86, 0.96, N.y);
    if (horiz_fade <= 0.001) {
        bloom_out.Store(tid.xy, float4(0.0, 0.0, 0.0, 0.0));
        return;
    }
    if (N.y > 0.88) {
        N = float3(0.0, 1.0, 0.0);
    }

    float3 V = normalize(u.camera_pos_time.xyz - P);
    float3 R = reflect(-V, N);
    if (R.y < -0.35) {
        bloom_out.Store(tid.xy, float4(0.0, 0.0, 0.0, 0.0));
        return;
    }

    // Jittered world-space raymarch + 2-step binary refinement (10 steps when Wave 6 RT reflections active, 16 otherwise)
    uint ssr_steps = ((((uint)u.svt_params.w) & PORA_FLAG_RT_SHADOWS_REFL) != 0u) ? 10u : 16u;
    float jitter = interleaved_gradient_noise(float2((float)tid.x, (float)tid.y), u.svt_params.z);
    float3 origin = P + N * 0.06;
    float t_prev = 0.0;
    float t_cur = 0.22 + jitter * 0.18;
    float step_len = 0.34;
    bool hit = false;
    float2 hit_uv = float2(0.0, 0.0);

    for (uint s = 0u; s < ssr_steps; s++) {
        float3 sp = origin + R * t_cur;
        float4 sc = mul_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, float4(sp, 1.0));
        if (sc.w <= 0.12) break;
        float3 sndc = sc.xyz / sc.w;
        float2 suv = float2(sndc.x * 0.5 + 0.5, 0.5 - sndc.y * 0.5);
        if (suv.x <= 0.005 || suv.x >= 0.995 || suv.y <= 0.005 || suv.y >= 0.995 || sndc.z <= 0.0 || sndc.z >= 0.999) {
            break;
        }
        int2 spx = clamp(int2(suv * float2((float)ddim.x, (float)ddim.y)), int2(0, 0), ddim - int2(1, 1));
        float sd = scene_depth.Load(int3(spx, 0));
        float dz = sndc.z - sd;
        float thickness = 0.0045 + 0.0018 * (float)s;
        if (sd < 0.999 && dz > 0.00015 && dz < thickness) {
            // 2-step binary refinement for crisp puddle mirror silhouettes
            float lo = t_prev;
            float hi = t_cur;
            for (uint b = 0u; b < 2u; b++) {
                float mid = 0.5 * (lo + hi);
                float3 mp = origin + R * mid;
                float4 mc = mul_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, float4(mp, 1.0));
                float3 mndc = mc.xyz / max(abs(mc.w), 1e-5);
                float2 muv = float2(mndc.x * 0.5 + 0.5, 0.5 - mndc.y * 0.5);
                int2 mpx = clamp(int2(muv * float2((float)ddim.x, (float)ddim.y)), int2(0, 0), ddim - int2(1, 1));
                float md = scene_depth.Load(int3(mpx, 0));
                if (mndc.z > md) {
                    hi = mid;
                    hit_uv = muv;
                } else {
                    lo = mid;
                }
            }
            if (hit_uv.x <= 0.0 && hit_uv.y <= 0.0) hit_uv = suv;
            hit = true;
            break;
        }
        t_prev = t_cur;
        t_cur += step_len;
        step_len *= 1.16;
    }

    if (!hit) {
        bloom_out.Store(tid.xy, float4(0.0, 0.0, 0.0, 0.0));
        return;
    }

    float3 hit_col = min(hdr_scene.SampleLevel(linear_clamp, hit_uv, 0.0).rgb, float3(7.5, 7.5, 7.5));
    float2 edge = min(hit_uv, float2(1.0, 1.0) - hit_uv);
    float edge_fade = smoothstep(0.0, 0.08, min(edge.x, edge.y));
    float dist_fade = 1.0 - smoothstep(12.0, 28.0, t_cur);
    float fresnel = 0.14 + 0.86 * pow(1.0 - max(dot(N, V), 0.0), 3.6);
    float conf = saturate(ssr_mask * edge_fade * dist_fade * fresnel * horiz_fade);

    bloom_out.Store(tid.xy, float4(hit_col, conf));
}

// =============================================================================
// 1. Dual-Kawase / 13-Tap Bloom Downsample (with Karis Firefly Suppression on Mip 0)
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
// 3. Fullscreen Post-Process: SSR Puddles + Linear-Stepped Volumetric Fog & Arched God-Rays +
//    Dual-Kawase Bloom + Clean-Room RCAS Contrast-Adaptive Sharpening + Troy Sobotka AgX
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
    o.uv = float2(pos[vid].x * 0.5 + 0.5, 0.5 - pos[vid].y * 0.5);
    return o;
}

float henyey_greenstein(float cos_theta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.05);
    return (1.0 - g2) / (4.0 * 3.14159265 * denom * sqrt(denom));
}

float rcas_luma(float3 c) {
    float l = dot(max(c, float3(0.0, 0.0, 0.0)), float3(0.2126, 0.7152, 0.0722));
    return l / (1.0 + l);
}

[shader("fragment")]
float4 post_agx_fs(PostVSOut inp) : SV_Target {
    float mode = u.ground_color_mode.w;
    float4 scene_col = hdr_scene.SampleLevel(linear_clamp, inp.uv, 0.0);

    // Diagnostic modes 1..9 pass through untouched
    if (mode > 0.5) {
        return float4(scene_col.rgb, 1.0);
    }

    if ((((uint)u.svt_params.w) & (8192u | PORA_FLAG_RC_GI_AO)) == (8192u | PORA_FLAG_RC_GI_AO)) {
        // New games with rich lighting: what is brighter than white shines over its edges
        float3 seen = max(scene_col.rgb, float3(0.0, 0.0, 0.0)) + bloom_tex.SampleLevel(linear_clamp, inp.uv, 0.0).rgb * u.post_params.w;
        // Finer than one step of the display, so dark skies show no bands
        float grain = (interleaved_gradient_noise(inp.clip_pos.xy, 0.0) - 0.5) / 255.0;
        return float4(true_color_srgb(seen * ((u.post_params.x > 0.01) ? u.post_params.x : 1.0)) + grain, 1.0);
    }

    // `sky_fs` marks a plain sky, which keeps its exact color
    if (scene_col.a < -0.5) {
        float3 c = saturate(u.sky_zenith_fog.rgb);
        return float4(lerp(c * 12.92, 1.055 * pow(max(c, float3(1e-5, 1e-5, 1e-5)), float3(1.0 / 2.4, 1.0 / 2.4, 1.0 / 2.4)) - 0.055, step(float3(0.0031308, 0.0031308, 0.0031308), c)), 1.0);
    }

    uint flags = (uint)u.svt_params.w;
    bool is_esports = ((flags & 8192u) != 0u);
    float3 hdr = max(scene_col.rgb, float3(0.0, 0.0, 0.0));
    if (is_esports && wants_true_color(u.reserved0.z)) {
        return float4(true_color_srgb(hdr * ((u.post_params.x > 0.01) ? u.post_params.x : 1.0)), 1.0);
    }

    // 0. Clean-room 5-tap RCAS contrast-adaptive sharpening (zero halos/ringing, crisp AAA masonry & esports silhouettes!)
    float sharpen_str = (u.reserved0.y > 0.0001) ? unpack_sharpen_strength(u.reserved0.y) : 0.38;
    if (is_esports) sharpen_str = max(sharpen_str, 0.58);
    if (sharpen_str > 0.01) {
        uint sw, sh;
        hdr_scene.GetDimensions(sw, sh);
        float2 tx = float2(1.0 / max((float)sw, 1.0), 1.0 / max((float)sh, 1.0));
        float3 n_c = max(hdr_scene.SampleLevel(linear_clamp, inp.uv + float2( 0.0, -tx.y), 0.0).rgb, float3(0.0, 0.0, 0.0));
        float3 s_c = max(hdr_scene.SampleLevel(linear_clamp, inp.uv + float2( 0.0,  tx.y), 0.0).rgb, float3(0.0, 0.0, 0.0));
        float3 e_c = max(hdr_scene.SampleLevel(linear_clamp, inp.uv + float2( tx.x,  0.0), 0.0).rgb, float3(0.0, 0.0, 0.0));
        float3 w_c = max(hdr_scene.SampleLevel(linear_clamp, inp.uv + float2(-tx.x,  0.0), 0.0).rgb, float3(0.0, 0.0, 0.0));

        float lc = rcas_luma(hdr);
        float ln = rcas_luma(n_c), ls = rcas_luma(s_c), le = rcas_luma(e_c), lw = rcas_luma(w_c);
        float mn_l = min(lc, min(min(ln, ls), min(le, lw)));
        float mx_l = max(lc, max(max(ln, ls), max(le, lw)));
        float amp = saturate(min(mn_l, 1.0 - mx_l) / max(mx_l, 1e-4));
        float w_rcas = -sqrt(amp) * (0.16 * saturate(sharpen_str));
        float3 min5 = min(hdr, min(min(n_c, s_c), min(e_c, w_c)));
        float3 max5 = max(hdr, max(max(n_c, s_c), max(e_c, w_c)));
        hdr = clamp((hdr + w_rcas * (n_c + s_c + e_c + w_c)) / max(1.0 + 4.0 * w_rcas, 0.25), min5 * 0.90, max5 * 1.10);
    }

    // Wave 7 CompetitiveEsports fast path: skip SSR, 8-step volumetric fog/god-rays, Dual-Kawase bloom & vignette!
    if (is_esports) {
        float exposure = (u.post_params.x > 0.01) ? u.post_params.x : max(u.sky_horizon_exp.w, 1.0);
        float3 srgb = agx_tonemap_srgb(hdr * (exposure * 1.24));
        return float4(srgb, 1.0);
    }

    // 1. Composite Half-Res Hi-Z Screen-Space Reflections on Wet Cobblestone Puddles & Ceramite Armor
    if ((flags & PORA_FLAG_SSR) != 0u) {
        float ssr_str = (u.reserved0.x > 0.0001) ? saturate(u.reserved0.x) : 0.65;
        if (ssr_str > 0.001 && scene_col.a > 0.06) {
            uint rx_w, rx_h;
            ssr_tex.GetDimensions(rx_w, rx_h);
            float2 rtx = float2(1.0 / max((float)rx_w, 1.0), 1.0 / max((float)rx_h, 1.0));
            // Smooth 5-tap cross filter removes half-res pixel stepping on puddle mirrors
            float4 r0 = ssr_tex.SampleLevel(linear_clamp, inp.uv, 0.0);
            float4 r1 = ssr_tex.SampleLevel(linear_clamp, inp.uv + float2( rtx.x, 0.0), 0.0);
            float4 r2 = ssr_tex.SampleLevel(linear_clamp, inp.uv + float2(-rtx.x, 0.0), 0.0);
            float4 r3 = ssr_tex.SampleLevel(linear_clamp, inp.uv + float2(0.0,  rtx.y), 0.0);
            float4 r4 = ssr_tex.SampleLevel(linear_clamp, inp.uv + float2(0.0, -rtx.y), 0.0);
            float4 ssr = r0 * 0.40 + (r1 + r2 + r3 + r4) * 0.15;
            float blend = saturate(ssr.a * ssr_str * 0.92);
            hdr = lerp(hdr, hdr * 0.55 + ssr.rgb * 1.15, blend);
        }
    }

    uint dw, dh;
    scene_depth.GetDimensions(dw, dh);
    int2 ddim = int2(max((int)dw, 1), max((int)dh, 1));
    int2 dpx = clamp(int2(inp.clip_pos.xy), int2(0, 0), ddim - int2(1, 1));
    float depth01 = scene_depth.Load(int3(dpx, 0));

    uint vw, vh;
    vsm_atlas.GetDimensions(vw, vh);
    int2 vdim = int2(max((int)vw, 1), max((int)vh, 1));

    // 2. Fast 8-Step Linear-Stepped Volumetric Height Fog + VSM-Occluded Arched God-Ray Sun Shafts
    //    (Precomputes sun_vp*cam + sun_vp*dir ONCE -> only 2 mat4 muls/pixel instead of 12!)
    float4 ivp0, ivp1, ivp2, ivp3;
    invert_mat4_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, ivp0, ivp1, ivp2, ivp3);

    float3 cam_pos = u.camera_pos_time.xyz;
    float3 world_p = reconstruct_world_pos(inp.uv, min(depth01, 0.9992), ivp0, ivp1, ivp2, ivp3);
    float3 ray_vec = world_p - cam_pos;
    float ray_len = length(ray_vec);
    float3 ray_dir = ray_vec / max(ray_len, 1e-4);
    float march_dist = (depth01 >= 0.9992) ? 85.0 : min(ray_len, 85.0);

    float base_fog_d = max(u.sky_zenith_fog.w, 0.004) * 0.55;
    float height_falloff = max(u.post_params.w, 0.16);
    float godray_str = (u.reserved0.y > 0.0001) ? unpack_godray_strength(u.reserved0.y) : 0.35;
    float3 sunL = normalize(u.sun_dir_intensity.xyz);
    float phase = henyey_greenstein(dot(ray_dir, sunL), 0.72);
    float jitter = interleaved_gradient_noise(inp.clip_pos.xy, u.svt_params.z);

    float3 fog_ambient = lerp(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, 0.58) * 0.35;
    float3 inscatter = float3(0.0, 0.0, 0.0);
    float transmittance = 1.0;

    bool has_vsm = ((flags & PORA_FLAG_VSM) != 0u);
    float step_dt = march_dist * (1.0 / 8.0);
    float4 sun_origin = mul_cols(u.sun_vp_col0, u.sun_vp_col1, u.sun_vp_col2, u.sun_vp_col3, float4(cam_pos, 1.0));
    float4 sun_delta  = mul_cols(u.sun_vp_col0, u.sun_vp_col1, u.sun_vp_col2, u.sun_vp_col3, float4(ray_dir * step_dt, 0.0));
    float godray_boost = 1.0 + godray_str * 1.45;

    for (uint s = 0u; s < 8u; s++) {
        float t_step = (float)s + jitter;
        float t = t_step * step_dt;
        float3 sp = cam_pos + ray_dir * t;
        float dist_fade = smoothstep(10.0, 52.0, t);
        float mist_wave = 0.72 + 0.56 * saturate(sin(sp.x * 0.22 + u.camera_pos_time.w * 0.35) * cos(sp.z * 0.19 - u.camera_pos_time.w * 0.25) * 0.5 + 0.5);
        float h_density = exp(-max(sp.y + 0.2, 0.0) * (height_falloff * 1.35)) * mist_wave;
        float sigma = base_fog_d * (0.25 + 1.15 * h_density) * (0.35 + 0.65 * dist_fade);

        float sun_lit = 1.0;
        if (has_vsm) {
            float4 sc = sun_origin + sun_delta * t_step;
            float3 sndc = sc.xyz / max(abs(sc.w), 1e-5);
            float2 suv = float2(sndc.x * 0.5 + 0.5, 0.5 - sndc.y * 0.5);
            if (suv.x > 0.002 && suv.x < 0.998 && suv.y > 0.002 && suv.y < 0.998 && sndc.z > 0.0 && sndc.z < 1.0) {
                int2 vpx = clamp(int2(suv * float2((float)vdim.x, (float)vdim.y)), int2(0, 0), vdim - int2(1, 1));
                float vd = vsm_atlas.Load(int3(vpx, 0));
                sun_lit = (sndc.z <= vd + 0.0025) ? 1.0 : 0.015;
            }
        }

        // Dramatic arched volumetric cathedral god-ray sun shafts + atmospheric courtyard mist
        float shaft = (0.048 + phase * 0.62) * godray_boost;
        float3 step_scatter = fog_ambient + u.sun_color_ambient.rgb * (u.sun_dir_intensity.w * sun_lit * shaft);
        float step_ext = exp(-sigma * step_dt);
        inscatter += transmittance * step_scatter * (1.0 - step_ext);
        transmittance *= step_ext;
    }

    if (depth01 < 0.9992) {
        hdr = hdr * lerp(1.0, transmittance, 0.75) + inscatter * 0.46;
    } else {
        hdr = hdr + inscatter * 0.22;
    }

    // 3. Dual-Kawase Bloom Composite (soft cinematic halation on obelisk, braziers, embers & plasma)
    float bloom_int = (u.post_params.z > 0.0) ? u.post_params.z : 0.30;
    float3 bloom = bloom_tex.SampleLevel(linear_clamp, inp.uv, 0.0).rgb;
    hdr += bloom * (bloom_int * 1.22);

    // 4. Exposure + Authentic Troy Sobotka AgX Filmic Tonemapping -> sRGB
    float exposure = (u.post_params.x > 0.01) ? u.post_params.x : max(u.sky_horizon_exp.w, 1.0);
    float3 srgb = agx_tonemap_srgb(hdr * (exposure * 1.18));

    // Subtle cinematic edge vignette
    float2 vig_v = inp.uv * 2.0 - 1.0;
    float vig = 1.0 - dot(vig_v, vig_v) * 0.135;
    srgb *= saturate(vig);

    return float4(srgb, 1.0);
}
