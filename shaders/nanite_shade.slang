// Pora Engine — Pass N2: Single-Source Khronos Slang Wave 8 Deferred Visibility Buffer Material Shader +
//               Open MIT 8:1 Neural-Block SVT (`NB-SVT`) On-GPU Decoder + Per-Pixel `RGBA16F` Motion Vectors +
//               Authentic Nanite Diagnostics (Modes 5 `clusters`, 11 `tris`, 12 `nanite_rast`, 13 `motion`)
// Compiles cleanly via `slangc` to SPIR-V 1.6 (caps=[1]), Metal MSL, Core WebGPU WGSL (8/8 storage bufs, 0 warnings),
// and DX12 HLSL SM 6.6.
// Frozen Set 0 / Space 0 / @group(0) bindings matching `docs/WAVE8_ABI_CONTRACT.md` §3.2 Pass N2.
#include "pora_common.slang"

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u : register(b0, space0);
[[vk::binding(1, 0)]] ConstantBuffer<NbSvtWeightsUbo> nb_weights_u : register(b1, space0);
[[vk::binding(2, 0)]] Texture2D<uint> merged_vis_tex : register(t2, space0);
[[vk::binding(3, 0)]] Texture2D<float> vsm_depth_tex : register(t3, space0);
[[vk::binding(4, 0)]] Texture2D<float4> gi_ao_tex : register(t4, space0);
[[vk::binding(5, 0)]] Texture2D<float4> rt_shadow_refl_tex : register(t5, space0);
[[vk::binding(6, 0)]] StructuredBuffer<DrawInstance> instances : register(t6, space0);
[[vk::binding(7, 0)]] StructuredBuffer<NanitePrevInstanceGpu> prev_instances : register(t7, space0);
[[vk::binding(8, 0)]] StructuredBuffer<NaniteDrawTaskGpu> vis_tasks : register(t8, space0);
[[vk::binding(9, 0)]] StructuredBuffer<NaniteClusterGpu> nanite_clusters : register(t9, space0);
[[vk::binding(10, 0)]] StructuredBuffer<VertexGpu> vertices : register(t10, space0);
[[vk::binding(11, 0)]] StructuredBuffer<uint> nanite_packed_tris : register(t11, space0);
[[vk::binding(12, 0)]] StructuredBuffer<NbSvtBlockGpu> nb_svt_blocks : register(t12, space0);
[[vk::binding(13, 0)]] StructuredBuffer<PointLightGpu> lights : register(t13, space0);
[[vk::binding(14, 0)]] [[vk::image_format("rgba16f")]] WTexture2D<float4> hdr_out : register(u14, space0);
[[vk::binding(15, 0)]] [[vk::image_format("rgba16f")]] WTexture2D<float4> motion_out : register(u15, space0);

static const float2 kNanitePoisson12[12] = {
    float2(-0.94201624, -0.39906216), float2( 0.94558609, -0.76890725),
    float2(-0.09418410, -0.92938870), float2( 0.34495938,  0.29387760),
    float2(-0.91588581,  0.45771432), float2(-0.81544232, -0.87912464),
    float2(-0.38277543,  0.27676845), float2( 0.97484398,  0.75648379),
    float2( 0.44323325, -0.97511554), float2(-0.24188840,  0.99706507),
    float2(-0.81409955,  0.91437590), float2( 0.19984126,  0.78641367)
};

// Manual bilinear sample via `.Load()` so Pass N2 needs zero sampler bindings
float4 load_bilinear_tex4(Texture2D<float4> tex, float2 uv) {
    uint tw, th;
    tex.GetDimensions(tw, th);
    int2 dim = int2(max((int)tw, 1), max((int)th, 1));
    float2 fc = uv * float2((float)dim.x, (float)dim.y) - 0.5;
    int2 p0 = clamp(int2(floor(fc)), int2(0, 0), dim - int2(1, 1));
    int2 p1 = clamp(p0 + int2(1, 1), int2(0, 0), dim - int2(1, 1));
    float2 f = saturate(fc - floor(fc));
    float4 c00 = tex.Load(int3(p0.x, p0.y, 0));
    float4 c10 = tex.Load(int3(p1.x, p0.y, 0));
    float4 c01 = tex.Load(int3(p0.x, p1.y, 0));
    float4 c11 = tex.Load(int3(p1.x, p1.y, 0));
    return lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
}

float load_vsm_depth(float2 uv, int2 dim) {
    int2 px = clamp(int2(uv * float2((float)dim.x, (float)dim.y)), int2(0, 0), dim - int2(1, 1));
    return vsm_depth_tex.Load(int3(px, 0));
}

float nanite_pow5(float x) {
    float x2 = x * x;
    return x2 * x2 * x;
}

float3 eval_nanite_ggx_pre(
    float3 N, float3 V, float3 L, float NdotL,
    float3 albedo, float3 F0, float NdotV, float a2, float k_smith, float metallic
) {
    float3 H = normalize(V + L);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / max(3.14159265 * denom * denom, 1e-6);
    float G = (NdotV / (NdotV * (1.0 - k_smith) + k_smith)) * (NdotL / (NdotL * (1.0 - k_smith) + k_smith));
    float3 F = F0 + (float3(1.0, 1.0, 1.0) - F0) * nanite_pow5(1.0 - VdotH);
    float3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
    float3 diff = (float3(1.0, 1.0, 1.0) - F) * (1.0 - metallic) * albedo * (1.0 / 3.14159265);
    return (diff + spec) * NdotL;
}

float3 eval_nanite_spec_ibl(float3 N, float3 V, float3 F0, float NdotV, float roughness, float3 sunL) {
    float3 R = reflect(-V, N);
    float3 F = F0 + (max(float3(1.0 - roughness, 1.0 - roughness, 1.0 - roughness), F0) - F0) * nanite_pow5(1.0 - NdotV);
    float r_up = saturate(R.y);
    float3 sky_grad = lerp(
        u.sky_horizon_exp.rgb * 1.65,
        u.sky_zenith_fog.rgb * 1.35 + float3(0.045, 0.075, 0.145),
        pow(r_up, 0.45)
    );
    float3 gnd_grad = lerp(
        u.ground_color_mode.rgb * 1.15,
        u.sky_horizon_exp.rgb * 0.88,
        smoothstep(-0.55, 0.02, R.y)
    );
    float3 env = lerp(gnd_grad, sky_grad, smoothstep(-0.08, 0.18, R.y));
    float warm_key = saturate(u.sun_color_ambient.r - u.sun_color_ambient.g * 0.40);
    float3 bounce_tint = lerp(float3(0.14, 0.48, 0.44), float3(0.90, 0.50, 0.22), warm_key);
    float horiz_band = exp(-abs(R.y - 0.06) * lerp(14.0, 3.8, roughness));
    env += (u.sky_horizon_exp.rgb * 1.25 + bounce_tint * 0.55) * (horiz_band * (1.0 - roughness * 0.65));
    float sun_tight = pow(max(dot(R, sunL), 0.0), lerp(128.0, 6.0, roughness));
    float sun_broad = pow(max(dot(R, sunL), 0.0), lerp(16.0, 2.5, roughness));
    env += u.sun_color_ambient.rgb * ((sun_tight * 0.52 + sun_broad * 0.14) * u.sun_dir_intensity.w * (1.0 - roughness * 0.72));
    float3 fill_dir = normalize(float3(-sunL.x, 0.42, -sunL.z));
    float fill_lobe = pow(max(dot(R, fill_dir), 0.0), lerp(20.0, 4.0, roughness));
    env += lerp(float3(0.18, 0.30, 0.48), bounce_tint * 0.75, 0.35) * (fill_lobe * 0.42 * (1.0 - roughness * 0.60));
    float spec_atten = (1.0 - roughness * 0.68) * (1.0 - roughness * 0.42);
    return env * F * spec_atten;
}

float ns_hash21(float2 p) {
    float2 q = frac(p * float2(123.34, 456.21));
    q += dot(q, q + 45.32);
    return frac(q.x * q.y);
}

float ns_vnoise(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u_sm = f * f * (3.0 - 2.0 * f);
    float a = ns_hash21(i);
    float b = ns_hash21(i + float2(1.0, 0.0));
    float c = ns_hash21(i + float2(0.0, 1.0));
    float d = ns_hash21(i + float2(1.0, 1.0));
    return lerp(lerp(a, b, u_sm.x), lerp(c, d, u_sm.x), u_sm.y);
}

float ns_fbm2(float2 p) {
    return 0.65 * ns_vnoise(p)
         + 0.35 * ns_vnoise(float2(p.x * 0.80 - p.y * 0.60, p.x * 0.60 + p.y * 0.80) * 2.03 + float2(13.7, -9.1));
}

float ns_fbm4(float2 p) {
    float sum = 0.0;
    float amp = 0.52;
    float2 q = p;
    [unroll]
    for (uint i = 0u; i < 4u; i++) {
        sum += amp * ns_vnoise(q);
        q = float2(q.x * 0.80 - q.y * 0.60, q.x * 0.60 + q.y * 0.80) * 2.03 + float2(13.7, -9.1);
        amp *= 0.50;
    }
    return sum;
}

// Single-tap NB-SVT tile sampler (1 block load + 1 decode_nb_svt_block; keeps registers lean).
void sample_nb_svt_tile_1tap(
    float2 uv_01, uint mat_slot, uint bw, uint tile_w, uint tile_h, uint w_cnt,
    out float3 out_alb, out float out_rough, out float3 out_ts_n, out float out_cav, out float out_wear
) {
    uint slot = mat_slot & 0xFu;
    uint tile_x0 = (slot & 3u) * tile_w;
    uint tile_y0 = (slot >> 2u) * tile_h;
    NbSvtWeightsGpu mw = nb_weights_u.mats[min(slot, min(w_cnt, MAX_NB_SVT_MATERIALS) - 1u)];

    float2 uv_w = frac(uv_01);
    uv_w.x = clamp(uv_w.x, 0.0, 0.999999);
    uv_w.y = clamp(uv_w.y, 0.0, 0.999999);
    uint tx = tile_x0 + min((uint)(uv_w.x * (float)tile_w), tile_w - 1u);
    uint ty = tile_y0 + min((uint)(uv_w.y * (float)tile_h), tile_h - 1u);
    NbSvtBlockGpu blk = nb_svt_blocks[(ty >> 2u) * bw + (tx >> 2u)];
    decode_nb_svt_block(blk, mw, tx & 3u, ty & 3u, out_alb, out_rough, out_ts_n, out_cav, out_wear);
}

// Analytic cotangent normal perturbation (100% ddx/ddy-free, seam-free across cluster edges!)
float3 perturb_normal_analytic(float3 N, float3 dp1, float3 dp2, float2 duv1, float2 duv2, float3 ts_n) {
    float3 dp2perp = cross(dp2, N);
    float3 dp1perp = cross(N, dp1);
    float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invmax_sq = max(dot(T, T), dot(B, B));
    if (invmax_sq < 1e-10) {
        float3 up_r = (abs(N.y) > 0.92) ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
        T = normalize(cross(up_r, N));
        B = cross(N, T);
        return normalize(T * ts_n.x + B * ts_n.y + N * ts_n.z);
    }
    float invmax = rsqrt(invmax_sq);
    return normalize((T * invmax) * ts_n.x + (B * invmax) * ts_n.y + N * ts_n.z);
}

float eval_nanite_vsm(
    float3 world_pos, float3 N, float3 sunL, float2 screen_px, bool fast_pcf, bool is_esports,
    out float2 out_sun_uv
) {
    float ndl = dot(N, sunL);
    float3 biased_p = world_pos + N * (0.045 * (1.0 - saturate(ndl)) + 0.015);
    float4 sclip = mul_cols(u.sun_vp_col0, u.sun_vp_col1, u.sun_vp_col2, u.sun_vp_col3, float4(biased_p, 1.0));
    float3 sndc = sclip.xyz / max(abs(sclip.w), 1e-5);
    float2 suv = float2(sndc.x * 0.5 + 0.5, 0.5 - sndc.y * 0.5);
    out_sun_uv = suv;

    if (ndl <= -0.02) return 0.0;
    if (suv.x <= 0.002 || suv.x >= 0.998 || suv.y <= 0.002 || suv.y >= 0.998 || sndc.z <= 0.0 || sndc.z >= 1.0) {
        return 1.0;
    }

    uint vw, vh;
    vsm_depth_tex.GetDimensions(vw, vh);
    int2 dim = int2(max((int)vw, 1), max((int)vh, 1));
    float inv_dim = 1.0 / max(u.gi_vsm_params.x, 512.0);
    float base_bias = max(u.gi_vsm_params.y, 0.0008);
    float receiver_z = sndc.z - base_bias * (1.0 + 2.2 * (1.0 - saturate(ndl)));

    if (is_esports) {
        float2 off = float2(1.25 * inv_dim, 1.25 * inv_dim);
        float l0 = (receiver_z <= load_vsm_depth(suv + off, dim)) ? 1.0 : 0.0;
        float l1 = (receiver_z <= load_vsm_depth(suv - off, dim)) ? 1.0 : 0.0;
        return (l0 + l1) * 0.5;
    }

    float ang = interleaved_gradient_noise(screen_px, u.svt_params.z) * 6.2831853;
    float ca = cos(ang);
    float sa = sin(ang);

    if (fast_pcf) {
        float filter_r = 2.0 * inv_dim;
        float lit = 0.0;
        for (uint i = 0u; i < 4u; i++) {
            float2 p = kNanitePoisson12[i * 3u];
            float2 rp = float2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);
            lit += (receiver_z <= load_vsm_depth(suv + rp * filter_r, dim)) ? 1.0 : 0.0;
        }
        return lit * 0.25;
    }

    // PCSS Blocker Search (6 taps) + 12-tap PCF
    float blocker_sum = 0.0;
    float blocker_cnt = 0.0;
    float search_r = 5.0 * inv_dim;
    for (uint i = 0u; i < 6u; i++) {
        float2 p = kNanitePoisson12[i * 2u];
        float2 rp = float2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);
        float d = load_vsm_depth(suv + rp * search_r, dim);
        if (d < receiver_z) {
            blocker_sum += d;
            blocker_cnt += 1.0;
        }
    }
    if (blocker_cnt <= 0.5) return 1.0;
    float avg_blocker = blocker_sum / blocker_cnt;
    if (blocker_cnt >= 5.5 && (receiver_z - avg_blocker) > 0.009) return 0.0;

    float penumbra_tx = clamp(((receiver_z - avg_blocker) / max(avg_blocker, 0.05)) * 22.0, 1.15, 6.2);
    float filter_r = penumbra_tx * inv_dim;
    float lit = 0.0;
    for (uint i = 0u; i < 12u; i++) {
        float2 p = kNanitePoisson12[i];
        float2 rp = float2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);
        lit += (receiver_z <= load_vsm_depth(suv + rp * filter_r, dim)) ? 1.0 : 0.0;
    }
    return lit * (1.0 / 12.0);
}

void transform_nanite_vert_world_fast(
    VertexGpu v, float3 sc, float3 inv_s, float3 inst_pos, float s, float c,
    out float3 wpos, out float3 wnorm
) {
    float3 scaled = v.pos_u.xyz * sc;
    wpos = float3(scaled.x * c + scaled.z * s, scaled.y, -scaled.x * s + scaled.z * c) + inst_pos;
    float3 sn_raw = v.norm_v.xyz * inv_s;
    float sn_len = length(sn_raw);
    float3 sn = (sn_len > 1e-5) ? (sn_raw / sn_len) : float3(0.0, 1.0, 0.0);
    wnorm = normalize(float3(sn.x * c + sn.z * s, sn.y, -sn.x * s + sn.z * c));
}

float4 shade_sky_pixel(float2 screen_uv, float mode, uint flags, float2 sky_mv) {
    if (mode > 2.5 && mode < 3.5) return float4(1.0, 1.0, 1.0, 1.0);
    if (mode > 3.5 && mode < 4.5) return float4(0.01, 0.01, 0.03, 1.0);
    if (mode > 4.5 && mode < 5.5) return float4(0.06, 0.07, 0.10, 1.0);
    if (mode > 5.5 && mode < 6.5) return float4(0.15, 0.18, 0.22, 1.0);
    if (mode > 6.5 && mode < 7.5) return float4(linear_to_srgb(saturate(u.sky_horizon_exp.rgb * 0.45)), 1.0);
    if (mode > 7.5 && mode < 8.5) return float4(1.0, 1.0, 1.0, 1.0);
    if (mode > 8.5 && mode < 9.5) return float4(0.05, 0.08, 0.14, 1.0);
    if (mode > 9.5 && mode < 10.5) return float4(0.02, 0.04, 0.09, 1.0);
    if (mode > 10.5 && mode < 12.5) return float4(0.035, 0.045, 0.075, 1.0);
    if (mode > 12.5) {
        return float4(saturate(abs(sky_mv.x) * 40.0), saturate(abs(sky_mv.y) * 40.0), saturate(length(sky_mv) * 28.0), 1.0);
    }

    float2 sky_uv = float2(screen_uv.x, 1.0 - screen_uv.y);
    float t = saturate(sky_uv.y * 1.15);
    float3 sky = lerp(u.sky_horizon_exp.rgb * 1.32, u.sky_zenith_fog.rgb, pow(t, 0.48));
    float t_sky = u.camera_pos_time.w * 0.008;
    float warm_key = saturate(u.sun_color_ambient.r - u.sun_color_ambient.g * 0.40);
    float2 cloud_p = float2((sky_uv.x - 0.5) * 4.2, pow(max(sky_uv.y, 0.04), 0.55) * 3.1) + float2(t_sky, t_sky * 0.28);
    float c_base = ns_fbm4(cloud_p);
    float c_detail = ns_fbm4(cloud_p * 2.35 + float2(4.2, -1.7));
    float cloud_dens = smoothstep(0.38, 0.78, c_base * 0.72 + c_detail * 0.28) * smoothstep(0.02, 0.26, sky_uv.y);
    float c_lit = saturate(ns_fbm4(cloud_p + float2(0.14, 0.18)) - c_base + 0.42);
    float3 cloud_dark = u.sky_zenith_fog.rgb * 0.58 + float3(0.015, 0.022, 0.038);
    float3 cloud_rim = lerp(float3(0.16, 0.52, 0.48), float3(0.95, 0.52, 0.24), warm_key) * (0.45 + 0.85 * c_lit);
    float sun_d = length(sky_uv - float2(0.76, 0.78));
    float sun_glow = exp(-sun_d * 6.5) * 0.48 + exp(-sun_d * 28.0) * 1.35;
    float under_lit = cloud_dens * (0.25 + 0.75 * exp(-sun_d * 3.2)) * (1.0 - smoothstep(0.42, 0.92, sky_uv.y));
    float3 cloud_col = lerp(cloud_dark, cloud_rim, saturate(under_lit * 0.90 + c_lit * 0.28));
    sky = lerp(sky, cloud_col, cloud_dens * 0.82);
    sky += u.sun_color_ambient.rgb * sun_glow;
    float mist_band = exp(-abs(sky_uv.y - 0.06) * 6.8);
    sky += lerp(float3(0.08, 0.24, 0.25), float3(0.38, 0.18, 0.08), warm_key) * (mist_band * 0.52);

    if ((flags & (PORA_FLAG_HDR_POST | 8192u)) != 0u) {
        return float4(sky, 0.0);
    }
    return float4(agx_tonemap_srgb(sky * u.sky_horizon_exp.w), 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void nanite_material_shade_cs(uint3 tid : SV_DispatchThreadID) {
    uint out_w, out_h;
    hdr_out.GetDimensions(out_w, out_h);
    if (tid.x >= out_w || tid.y >= out_h) return;

    float2 vp_dim = float2(max((float)out_w, 1.0), max((float)out_h, 1.0));
    float2 screen_px = float2((float)tid.x + 0.5, (float)tid.y + 0.5);
    float2 screen_uv = screen_px / vp_dim;
    float mode = u.ground_color_mode.w;
    uint flags = (uint)u.svt_params.w;
    bool is_esports = ((flags & 8192u) != 0u);
    bool want_motion = (!is_esports && ((flags & PORA_FLAG_TSR_MOTION) != 0u || mode > 12.5));

    uint vis_word = merged_vis_tex.Load(int3((int)tid.x, (int)tid.y, 0));
    uint vis_slot_id = 0u;
    uint tri_id = 0u;
    if (!unpack_nanite_vis_word(vis_word, vis_slot_id, tri_id) || vis_slot_id >= MAX_NANITE_VIS_CLUSTERS) {
        float2 sky_mv = float2(0.0, 0.0);
        if (want_motion) {
            float4 ivp0, ivp1, ivp2, ivp3;
            invert_mat4_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, ivp0, ivp1, ivp2, ivp3);
            float3 far_w = reconstruct_world_pos(screen_uv, 0.9995, ivp0, ivp1, ivp2, ivp3);
            float4 prev_c = mul_cols(u.prev_vp_col0, u.prev_vp_col1, u.prev_vp_col2, u.prev_vp_col3, float4(far_w, 1.0));
            if (prev_c.w > 1e-4) {
                float2 prev_uv = float2((prev_c.x / prev_c.w) * 0.5 + 0.5, 0.5 - (prev_c.y / prev_c.w) * 0.5);
                sky_mv = screen_uv - prev_uv;
            }
            motion_out.Store(tid.xy, float4(sky_mv.x, sky_mv.y, 0.0, 0.0));
        }
        hdr_out.Store(tid.xy, shade_sky_pixel(screen_uv, mode, flags, sky_mv));
        return;
    }

    // 1. Decode VisBuffer -> Task, Cluster, Instance, 3 Triangle Vertices (hoist inst trig ONCE!)
    bool is_sw_pixel = is_nanite_vis_sw(vis_word);
    NaniteDrawTaskGpu task = vis_tasks[vis_slot_id];
    NaniteClusterGpu cl = nanite_clusters[task.cluster_id];
    DrawInstance inst = instances[task.instance_id];

    uint3 tv = unpack_nanite_tri(nanite_packed_tris[cl.first_tri + tri_id]);
    uint base_vert = ((task.flags_lod_mesh & 2u) != 0u)
        ? ((task.flags_lod_mesh >> 16u) << 6u)
        : cl.first_vertex;
    VertexGpu v0 = vertices[base_vert + tv.x];
    VertexGpu v1 = vertices[base_vert + tv.y];
    VertexGpu v2 = vertices[base_vert + tv.z];

    float yaw = inst.pos_yaw.w;
    float s = sin(yaw);
    float c = cos(yaw);
    float3 sc = inst.scale_mesh.xyz;
    float3 inv_s = float3(1.0, 1.0, 1.0) / max(abs(sc), float3(1e-4, 1e-4, 1e-4));
    float3 inst_pos = inst.pos_yaw.xyz;

    float3 wp0, wn0, wp1, wn1, wp2, wn2;
    transform_nanite_vert_world_fast(v0, sc, inv_s, inst_pos, s, c, wp0, wn0);
    transform_nanite_vert_world_fast(v1, sc, inv_s, inst_pos, s, c, wp1, wn1);
    transform_nanite_vert_world_fast(v2, sc, inv_s, inst_pos, s, c, wp2, wn2);

    // 2. Analytic Perspective-Correct Screen-Space Barycentrics (reuse unjittered clip -> saves 4th mat4 mul!)
    float4 u0 = mul_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, float4(wp0, 1.0));
    float4 u1 = mul_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, float4(wp1, 1.0));
    float4 u2 = mul_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, float4(wp2, 1.0));
    float2 jitter_ndc = float2(0.0, 0.0);
    if ((flags & PORA_FLAG_TSR_MOTION) != 0u && mode < 0.5) {
        jitter_ndc = float2(u.jitter_prev_jitter.x * 2.0 / vp_dim.x, -u.jitter_prev_jitter.y * 2.0 / vp_dim.y);
    }
    float4 c0 = float4(u0.x + jitter_ndc.x * u0.w, u0.y + jitter_ndc.y * u0.w, u0.z, u0.w);
    float4 c1 = float4(u1.x + jitter_ndc.x * u1.w, u1.y + jitter_ndc.y * u1.w, u1.z, u1.w);
    float4 c2 = float4(u2.x + jitter_ndc.x * u2.w, u2.y + jitter_ndc.y * u2.w, u2.z, u2.w);

    float iw0 = 1.0 / max(abs(c0.w), 1e-6);
    float iw1 = 1.0 / max(abs(c1.w), 1e-6);
    float iw2 = 1.0 / max(abs(c2.w), 1e-6);
    float2 p0 = c0.xy * iw0;
    float2 p1 = c1.xy * iw1;
    float2 p2 = c2.xy * iw2;

    float2 ndc_p = float2(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0);
    float det = (p1.x - p0.x) * (p2.y - p0.y) - (p2.x - p0.x) * (p1.y - p0.y);
    float inv_det = (abs(det) > 1e-12) ? (1.0 / det) : 0.0;

    float2 d0 = ndc_p - p0;
    float l1_s = (d0.x * (p2.y - p0.y) - d0.y * (p2.x - p0.x)) * inv_det;
    float l2_s = ((p1.x - p0.x) * d0.y - (p1.y - p0.y) * d0.x) * inv_det;
    float l0_s = 1.0 - l1_s - l2_s;

    float w0 = l0_s * iw0;
    float w1 = l1_s * iw1;
    float w2 = l2_s * iw2;
    float w_sum = w0 + w1 + w2;
    float inv_w_sum = (abs(w_sum) > 1e-12) ? (1.0 / w_sum) : 1.0;
    float3 bary = float3(w0, w1, w2) * inv_w_sum;

    float3 world_pos = wp0 * bary.x + wp1 * bary.y + wp2 * bary.z;
    float3 n_interp = wn0 * bary.x + wn1 * bary.y + wn2 * bary.z;
    float n_len = length(n_interp);
    float3 N = (n_len > 1e-5) ? (n_interp / n_len) : float3(0.0, 1.0, 0.0);
    float3 to_cam_w = u.camera_pos_time.xyz - world_pos;
    float cam_dist = length(to_cam_w);
    float3 V = (cam_dist > 1e-5) ? (to_cam_w / cam_dist) : float3(0.0, 1.0, 0.0);
    if (((cl.cluster_flags & NANITE_CLUSTER_DOUBLE_SIDED) != 0u) && dot(N, V) < 0.0) {
        N = -N;
    }

    float2 uv0 = float2(v0.pos_u.w, v0.norm_v.w);
    float2 uv1 = float2(v1.pos_u.w, v1.norm_v.w);
    float2 uv2 = float2(v2.pos_u.w, v2.norm_v.w);
    float2 surf_uv = uv0 * bary.x + uv1 * bary.y + uv2 * bary.z;

    float3 albedo = inst.albedo_rough.rgb;
    float roughness = clamp(inst.albedo_rough.w, 0.05, 0.99);
    float metallic = saturate(inst.metal_emit_flash.x);
    float emissive = inst.metal_emit_flash.y;
    float flash = saturate(inst.metal_emit_flash.z);
    float mesh_id_f = inst.scale_mesh.w;

    // 3. Per-Pixel Object + Camera Motion Vector (`RGBA16F`: mv_u, mv_v, reactive, disocclusion)
    float reactive_base = saturate(emissive * 0.25 + flash * 0.90);
    float2 mv = float2(0.0, 0.0);
    if (want_motion) {
        float4 curr_unlit_clip = u0 * bary.x + u1 * bary.y + u2 * bary.z;
        float2 curr_uv = (curr_unlit_clip.w > 1e-5)
            ? float2((curr_unlit_clip.x / curr_unlit_clip.w) * 0.5 + 0.5, 0.5 - (curr_unlit_clip.y / curr_unlit_clip.w) * 0.5)
            : screen_uv;

        NanitePrevInstanceGpu pinst = prev_instances[task.instance_id];
        float3 psc = pinst.prev_scale_pad.xyz;
        float3 prev_wpos = world_pos;
        float pose_delta = abs(pinst.prev_pos_yaw.x - inst_pos.x) + abs(pinst.prev_pos_yaw.y - inst_pos.y)
                         + abs(pinst.prev_pos_yaw.z - inst_pos.z) + abs(pinst.prev_pos_yaw.w - yaw)
                         + abs(psc.x - sc.x) + abs(psc.y - sc.y) + abs(psc.z - sc.z);
        if (pose_delta > 1e-5 && dot(psc, psc) > 1e-6) {
            float3 local_pos = v0.pos_u.xyz * bary.x + v1.pos_u.xyz * bary.y + v2.pos_u.xyz * bary.z;
            float pyaw = pinst.prev_pos_yaw.w;
            float psy = sin(pyaw);
            float pcy = cos(pyaw);
            float3 pscaled = local_pos * psc;
            prev_wpos = float3(pscaled.x * pcy + pscaled.z * psy, pscaled.y, -pscaled.x * psy + pscaled.z * pcy) + pinst.prev_pos_yaw.xyz;
        }
        float4 prev_clip = mul_cols(u.prev_vp_col0, u.prev_vp_col1, u.prev_vp_col2, u.prev_vp_col3, float4(prev_wpos, 1.0));
        float disocc = 0.0;
        if (prev_clip.w > 1e-4) {
            float2 prev_uv = float2((prev_clip.x / prev_clip.w) * 0.5 + 0.5, 0.5 - (prev_clip.y / prev_clip.w) * 0.5);
            mv = curr_uv - prev_uv;
            if (prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0) {
                disocc = 1.0;
            }
        } else {
            disocc = 1.0;
        }
        // Delay motion_out store slightly until MAT_SHADE_LOOT_BEAM flag is decoded? No: pre-tag VFX meshes too,
        // and rewrite with final reactive mask right after NB-SVT decode when shade_flags requests it!
        uint mid_mv = (uint)round(max(mesh_id_f, 0.0));
        float reactive_mv = (mid_mv == W9_MESH_ID_HERO_AURA_RUNE_RING || mid_mv == W9_MESH_ID_LOOT_DROP_RELIC || mid_mv == W9_MESH_ID_PROJECTILE_SPELL_ORB)
            ? max(reactive_base, 0.85)
            : reactive_base;
        motion_out.Store(tid.xy, float4(mv.x, mv.y, reactive_mv, disocc));
    }

    // 4. Early-Exit Authentic Wave 8 Nanite Diagnostic Modes (`5`, `11`, `12`, `13`)
    float3 sunL = normalize(u.sun_dir_intensity.xyz);
    if (mode > 12.5) {
        // Mode 13 (`motion`): per-pixel velocity field visualization
        float3 mv_vis = float3(saturate(abs(mv.x) * 40.0), saturate(abs(mv.y) * 40.0), saturate(length(mv) * 28.0));
        hdr_out.Store(tid.xy, float4(mv_vis, 1.0));
        return;
    }
    if (mode > 11.5 && mode < 12.5) {
        // Mode 12 (`nanite_rast`): SW compute micro-triangle (electric cyan) vs HW vertex-pull (warm orange)
        float3 base_c = is_sw_pixel ? float3(0.08, 0.92, 1.0) : float3(1.0, 0.45, 0.08);
        float shade = 0.42 + 0.58 * max(dot(N, sunL), 0.0);
        hdr_out.Store(tid.xy, float4(base_c * shade, 1.0));
        return;
    }
    if (mode > 10.5 && mode < 11.5) {
        // Mode 11 (`tris`): authentic per-triangle VisBuffer hash
        uint th = pcg_hash(vis_word & 0x7FFFFFFFu);
        float3 tc = float3(
            0.22 + 0.76 * ((float)(th & 255u) / 255.0),
            0.22 + 0.76 * ((float)((th >> 8u) & 255u) / 255.0),
            0.22 + 0.76 * ((float)((th >> 16u) & 255u) / 255.0)
        );
        float shade = 0.45 + 0.55 * max(dot(N, sunL), 0.0);
        hdr_out.Store(tid.xy, float4(tc * shade, 1.0));
        return;
    }
    if (mode > 4.5 && mode < 5.5) {
        // Mode 5 (`clusters`): authentic VisBuffer per-cluster hash from real (cluster_id, instance_id, lod_level)
        uint lod_lvl = (task.flags_lod_mesh >> 4u) & 0xFu;
        uint ch = pcg_hash((task.cluster_id * 1664525u) ^ (task.instance_id * 1013904223u) ^ (lod_lvl * 2246822519u));
        float3 cc = float3(
            0.25 + 0.72 * ((float)(ch & 255u) / 255.0),
            0.25 + 0.72 * ((float)((ch >> 8u) & 255u) / 255.0),
            0.25 + 0.72 * ((float)((ch >> 16u) & 255u) / 255.0)
        );
        float shade = 0.42 + 0.58 * max(dot(N, sunL), 0.0);
        hdr_out.Store(tid.xy, float4(cc * shade, 1.0));
        return;
    }

    // 5. Open MIT 8:1 Neural-Block SVT (`NB-SVT`) 4x4 16-Material 1-Tap Decoder & Per-Cluster Multi-Material PBR
    //    (ZERO extra storage buffers — stays strictly 8/8 WebGPU Core safe!)
    uint mid_u = (uint)round(max(mesh_id_f, 0.0));
    uint mat_slot = cl.material_slot_tag & 0xFu;
    bool is_terrain_mesh = (mid_u <= W9_MESH_ID_TERRAIN_MIRE_CORE);
    bool is_water_mesh = (mid_u == W9_MESH_ID_WATER_SURFACE_PLANE);
    float2 v_uv_raw = is_terrain_mesh ? (world_pos.xz * 0.19) : (is_water_mesh ? (world_pos.xz * 0.09) : surf_uv);

    float nb_svt_active = 0.0;
    uint nb_mat_diag = 0u;
    uint shade_flags = 0u;
    float3 geom_N = N;
    float3 aniso_T = float3(1.0, 0.0, 0.0);
    float3 aniso_B = float3(0.0, 0.0, 1.0);
    bool has_tangent = false;
    float3 nb_alb = float3(0.5, 0.5, 0.5);
    float nb_rough = roughness;
    float3 nb_ts_n = float3(0.0, 0.0, 1.0);
    float nb_cav = 1.0;
    float nb_wear = 0.0;
    float2 terrain_micro_grad = float2(0.0, 0.0);
    float2 terrain_bevel_xz = float2(0.0, 0.0);
    float terrain_flag_k = 0.0;
    float terrain_puddle_k = 0.0;
    bool terrain_is_mire = false;
    float3 fissure_emit = float3(0.0, 0.0, 0.0);

    if ((flags & PORA_FLAG_NB_SVT) != 0u && nb_weights_u.atlas_dims.x > 0u && nb_weights_u.atlas_dims.y > 0u) {
        uint bw = nb_weights_u.atlas_dims.x;
        uint bh = nb_weights_u.atlas_dims.y;
        uint tex_w = bw * 4u;
        uint tex_h = bh * 4u;
        uint w_cnt = max(nb_weights_u.atlas_dims.z, 1u);
        bool is_grid_16 = (w_cnt >= 16u && bw >= 4u && bh >= 4u);

        if (is_grid_16 && (is_terrain_mesh || (unpack_nb_shade_flags(nb_weights_u.mats[mat_slot].layer0_bias.w) & MAT_SHADE_TERRAIN_TRIPLANAR) != 0u)) {
            // MAT_SHADE_TERRAIN_TRIPLANAR: lean 1-tap 2-scale splatting + courtyard flagstone fast path
            uint tile_w = tex_w >> 2u;
            uint tile_h = tex_h >> 2u;
            float2 p_xz = world_pos.xz;
            bool is_catacombs = (mid_u == W9_MESH_ID_TERRAIN_MIRE_CORE && mat_slot == NB_MAT_BIOLUM_OBSIDIAN);
            bool is_mire = (mid_u == W9_MESH_ID_TERRAIN_MIRE_CORE && !is_catacombs);
            terrain_is_mire = is_mire;
            // Two non-harmonic scales: uv_macro (0.045 rotated 37 deg) & uv_detail (0.19)
            float2 uv_macro = float2(p_xz.x * 0.7986355 - p_xz.y * 0.6018150, p_xz.x * 0.6018150 + p_xz.y * 0.7986355) * 0.045;
            float2 uv_detail = p_xz * 0.19;

            float n_moss = ns_vnoise(uv_macro * 4.6 + float2(7.3, -3.1));
            float slope = 1.0 - saturate(geom_N.y);
            float wl = is_catacombs ? -0.35 : (is_mire ? 0.0 : -1.65);
            float wet_k = (1.0 - smoothstep(wl - 0.15, wl + (is_catacombs ? 0.65 : (is_mire ? 0.85 : 1.30)), world_pos.y))
                        * (is_catacombs ? 0.82 : (is_mire ? 0.90 : 0.72));

            // Winding packed-dirt & cobblestone trail (AshenHighlands) vs mossy causeway (SunkenMire) vs vaulted flagstones (ObsidianCatacombs)
            float trail_k = 0.0;
            if (is_catacombs) {
                trail_k = 1.0 - smoothstep(0.18, 0.34, slope);
            } else if (is_mire) {
                float w1 = 15.0 * sin(p_xz.y * 0.028);
                float w2 = 16.0 * cos(p_xz.x * 0.025 - 0.6);
                trail_k = 1.0 - smoothstep(2.2, 6.2, min(abs(p_xz.x - w1), abs(p_xz.y - w2)));
            } else {
                float bend_a = 14.0 * sin(p_xz.y * 0.024) + 5.5 * cos(p_xz.y * 0.061);
                float d_a = abs(p_xz.x - p_xz.y * 0.72 - bend_a);
                float bend_b = 12.0 * sin(p_xz.x * 0.027 + 1.1);
                float d_b = abs(p_xz.y + p_xz.x * 0.85 - bend_b);
                float d_main = min(d_a, d_b);
                // Direct Watch-Camp (0,0) -> Gothic viaduct (-14,-18) ridge trail
                float d_viad = abs(p_xz.x - (p_xz.y * 0.778 + 1.8 * sin(p_xz.y * 0.1745)));
                float viad_span = (1.0 - smoothstep(2.0, 6.5, p_xz.y)) * smoothstep(-52.0, -36.0, p_xz.y);
                float d_trail = min(d_main, lerp(99.0, d_viad, viad_span));
                trail_k = 1.0 - smoothstep(1.8, 5.2, d_trail + (n_moss - 0.5) * 1.15);
            }

            // Compute flag_k BEFORE decoding Grass/Rock/Mud so courtyard skips 3 NB-SVT decodes + finite-diff noise
            float dist_sanct = length(p_xz);
            float sanct_k = 1.0 - smoothstep(14.5, 25.0, dist_sanct + (n_moss - 0.5) * 6.5);
            float cause_k = smoothstep(0.25, 0.58, trail_k);
            float flat_ok = 1.0 - smoothstep(0.18, 0.36, slope);
            float flag_k = saturate((is_catacombs ? (1.0 - smoothstep(0.14, 0.30, slope)) : max(sanct_k, cause_k)) * flat_ok);
            terrain_flag_k = flag_k;

            float stone_micro_mod = 1.0;
            if (is_catacombs) {
                // Wave 10 Biome 2: Obsidian Catacombs — carved dark obsidian flagstones, columnar basalt strata,
                // and subtle bioluminescent amethyst/amber vein glow tracing recessed floor mortar seams.
                float3 obs_alb; float obs_ro; float3 obs_n; float obs_c; float obs_w;
                float wall_k = saturate(smoothstep(0.12, 0.32, slope) + smoothstep(1.8, 5.8, world_pos.y) * 0.78);
                float2 sample_uv = (wall_k > 0.45) ? (float2((abs(geom_N.x) >= abs(geom_N.z)) ? p_xz.y : p_xz.x, world_pos.y) * 0.24) : uv_detail;
                sample_nb_svt_tile_1tap(sample_uv, (wall_k > 0.45) ? NB_MAT_VOLCANIC_CRUST : NB_MAT_BIOLUM_OBSIDIAN, bw, tile_w, tile_h, w_cnt, obs_alb, obs_ro, obs_n, obs_c, obs_w);
                float strata = 1.0 - smoothstep(0.0, 0.14, abs(frac(world_pos.y * 0.72 + n_moss * 0.38) - 0.5));
                float n_vein = ns_vnoise(p_xz * 0.42 + float2(3.7, -5.1));
                float3 basalt_col = lerp(float3(0.028, 0.026, 0.036), float3(0.062, 0.056, 0.078), obs_c) * lerp(1.08, 0.56, strata);
                float3 floor_col = lerp(float3(0.022, 0.020, 0.032), obs_alb * 0.62 + float3(0.018, 0.014, 0.028), 0.55);
                nb_alb = lerp(floor_col, basalt_col, wall_k);
                nb_rough = lerp(lerp(0.28, 0.46, obs_ro), clamp(lerp(0.68, 0.88, obs_ro) + strata * 0.08, 0.62, 0.94), wall_k);
                nb_alb *= lerp(1.0, 0.58, wet_k);
                if (wet_k > 0.05) {
                    nb_rough = lerp(nb_rough, 0.08, wet_k * 0.85);
                }
                nb_ts_n = obs_n;
                nb_cav = obs_c;
                nb_wear = obs_w;
                nb_mat_diag = (wall_k > 0.45) ? NB_MAT_VOLCANIC_CRUST : NB_MAT_BIOLUM_OBSIDIAN;
                stone_micro_mod = lerp(0.84, 1.14, obs_c);
                terrain_micro_grad = float2(0.0, 0.0);

                // Subtle amethyst/amber bioluminescent cracks in recessed mortar & basalt fissures
                float crack_v = abs(sin((p_xz.x * 0.95 + p_xz.y * 0.72) + n_vein * 3.8));
                float seam_glow = (1.0 - smoothstep(0.0, 0.065, crack_v)) * (1.0 - wall_k * 0.65);
                float pulse_cat = 0.78 + 0.22 * sin(u.camera_pos_time.w * 1.9 + p_xz.x * 0.35 - p_xz.y * 0.28);
                float3 vein_tint = lerp(float3(0.56, 0.16, 0.96), float3(1.0, 0.54, 0.14), smoothstep(0.42, 0.76, n_moss));
                fissure_emit += vein_tint * (seam_glow * (0.28 + 0.42 * smoothstep(0.35, 0.85, n_vein)) * pulse_cat);
            } else if (flag_k > 0.92) {
                float3 st_alb; float st_ro; float3 st_n; float st_c; float st_w;
                sample_nb_svt_tile_1tap(uv_detail, NB_MAT_MOSSY_RUIN_STONE, bw, tile_w, tile_h, w_cnt, st_alb, st_ro, st_n, st_c, st_w);
                float st_luma = saturate(dot(st_alb, float3(0.333, 0.333, 0.334)) * 3.0);
                stone_micro_mod = lerp(0.86, 1.10, st_c) * lerp(0.92, 1.08, st_luma);
                nb_alb = st_alb * 0.45 * lerp(1.0, 0.48, wet_k);
                nb_rough = (wet_k > 0.05) ? lerp(st_ro, 0.12, wet_k * 0.85) : max(st_ro, 0.78);
                nb_ts_n = st_n;
                nb_cav = st_c;
                nb_wear = st_w;
                nb_mat_diag = NB_MAT_MOSSY_RUIN_STONE;
                terrain_micro_grad = float2(0.0, 0.0);
            } else {
                float3 tri_w = pow(max(abs(geom_N), float3(1e-4, 1e-4, 1e-4)), float3(4.0, 4.0, 4.0));
                tri_w /= max(tri_w.x + tri_w.y + tri_w.z, 1e-5);
                float2 side_p = (tri_w.x >= tri_w.z) ? world_pos.zy : world_pos.xy;
                float2 uv_side_detail = side_p * 0.21;

                float n_clump = ns_vnoise(p_xz * 1.6);
                float n_pebble = ns_vnoise(p_xz * 4.5);
                float h_micro = n_clump * 0.55 + n_pebble * 0.45;
                float hx_m = h_micro;
                float hz_m = h_micro;
                if (cam_dist <= 34.0) {
                    hx_m = ns_vnoise((p_xz + float2(0.08, 0.0)) * 1.6) * 0.55 + ns_vnoise((p_xz + float2(0.08, 0.0)) * 4.5) * 0.45;
                    hz_m = ns_vnoise((p_xz + float2(0.0, 0.08)) * 1.6) * 0.55 + ns_vnoise((p_xz + float2(0.0, 0.08)) * 4.5) * 0.45;
                }

                float rock_k = saturate(smoothstep(0.15, 0.30, slope) + smoothstep(9.5, 21.0, world_pos.y) * 0.65);
                float shore_k = 1.0 - smoothstep(wl - 0.35, wl + 1.15, world_pos.y);
                float mud_k = saturate(max(shore_k, trail_k * 0.92) * (1.0 - rock_k * 0.72));
                float grass_k = max(0.0, 1.0 - rock_k - mud_k);
                float wk_sum = max(grass_k + rock_k + mud_k, 1e-4);
                grass_k /= wk_sum; rock_k /= wk_sum; mud_k /= wk_sum;
                if (grass_k <= 0.05) grass_k = 0.0;
                if (rock_k <= 0.05) rock_k = 0.0;
                if (mud_k <= 0.05) mud_k = 0.0;
                float wk_surv = max(grass_k + rock_k + mud_k, 1e-4);
                grass_k /= wk_surv; rock_k /= wk_surv; mud_k /= wk_surv;

                float3 g_alb = float3(0.0, 0.0, 0.0); float g_ro = 0.84; float3 g_n = float3(0.0, 0.0, 1.0); float g_c = 1.0; float g_w = 0.0;
                if (grass_k > 0.0) {
                    sample_nb_svt_tile_1tap(uv_detail, NB_MAT_HIGHLAND_GRASS, bw, tile_w, tile_h, w_cnt, g_alb, g_ro, g_n, g_c, g_w);
                    float3 moss_tint = is_mire ? float3(0.048, 0.095, 0.056) : float3(0.072, 0.118, 0.048);
                    float3 dry_tint = is_mire ? float3(0.068, 0.078, 0.052) : float3(0.145, 0.112, 0.058);
                    g_alb = lerp(g_alb * 0.72, lerp(moss_tint, dry_tint, smoothstep(0.35, 0.78, n_moss)), 0.56);
                    g_alb *= lerp(0.76, 1.18, h_micro);
                    g_ro = max(g_ro, 0.78);
                }

                float3 r_alb = float3(0.0, 0.0, 0.0); float r_ro = 0.80; float3 r_n = float3(0.0, 0.0, 1.0); float r_c = 1.0; float r_w = 0.0;
                if (rock_k > 0.0) {
                    sample_nb_svt_tile_1tap(uv_side_detail, NB_MAT_CLIFF_ROCK, bw, tile_w, tile_h, w_cnt, r_alb, r_ro, r_n, r_c, r_w);
                    float strata = 1.0 - smoothstep(0.0, 0.16, abs(frac(world_pos.y * 0.58 + n_clump * 0.35) - 0.5));
                    r_alb = lerp(r_alb, float3(0.115, 0.122, 0.138), 0.48) * lerp(1.06, 0.58, strata) * lerp(0.78, 1.18, n_pebble);
                    r_ro = clamp(lerp(r_ro, 0.82, 0.40) + strata * 0.14, 0.78, 0.96);
                }

                float3 m_alb = float3(0.0, 0.0, 0.0); float m_ro = 0.80; float3 m_n = float3(0.0, 0.0, 1.0); float m_c = 1.0; float m_w = 0.0;
                if (mud_k > 0.0) {
                    sample_nb_svt_tile_1tap(uv_detail, NB_MAT_MUDDY_TRAIL, bw, tile_w, tile_h, w_cnt, m_alb, m_ro, m_n, m_c, m_w);
                    // Cobblestone pavers embedded along worn trails & mire stone causeways
                    float2 cob_uv = p_xz * (is_mire ? 0.95 : 1.15);
                    float cob_row = floor(cob_uv.y);
                    float2 cob_f = frac(float2(cob_uv.x + cob_row * 0.5, cob_uv.y));
                    float cob_edge = min(min(cob_f.x, 1.0 - cob_f.x), min(cob_f.y, 1.0 - cob_f.y));
                    float cob_id = ns_hash21(float2(floor(cob_uv.x + cob_row * 0.5), cob_row));
                    float cob_mask = smoothstep(0.05, 0.14, cob_edge) * smoothstep(0.32, 0.72, trail_k) * step(0.28, cob_id);
                    float3 dirt_col = is_mire ? float3(0.044, 0.048, 0.042) : float3(0.072, 0.064, 0.058);
                    float3 stone_col = is_mire ? float3(0.072, 0.092, 0.088) : float3(0.105, 0.114, 0.128);
                    m_alb = lerp(m_alb * 0.55, lerp(dirt_col, stone_col, cob_mask), 0.68) * lerp(0.74, 1.16, n_pebble);
                    m_ro = lerp(0.82, 0.78, cob_mask);
                }

                nb_alb = g_alb * grass_k + r_alb * rock_k + m_alb * mud_k;
                nb_rough = g_ro * grass_k + r_ro * rock_k + m_ro * mud_k;
                nb_cav = g_c * grass_k + r_c * rock_k + m_c * mud_k;
                nb_wear = g_w * grass_k + r_w * rock_k + m_w * mud_k;
                float3 n_sum = g_n * grass_k + r_n * rock_k + m_n * mud_k;
                nb_ts_n = (length(n_sum) > 1e-5) ? normalize(n_sum) : float3(0.0, 0.0, 1.0);

                // Glistening wet dark river stones near waterlines
                float3 river_stone = float3(0.042, 0.046, 0.050) * lerp(0.68, 1.35, n_pebble);
                nb_alb = lerp(nb_alb, river_stone, wet_k * 0.65);
                nb_alb *= lerp(1.0, 0.48, wet_k);
                if (wet_k > 0.05) {
                    nb_rough = lerp(nb_rough, 0.12, wet_k * 0.85);
                } else {
                    nb_rough = max(nb_rough, 0.78);
                }

                float detail_fade = 1.0 - smoothstep(16.0, 62.0, cam_dist);
                terrain_micro_grad = float2(h_micro - hx_m, h_micro - hz_m) * (lerp(0.28, 0.65, max(rock_k, wet_k)) * detail_fade);
                nb_mat_diag = (rock_k > grass_k && rock_k > mud_k) ? NB_MAT_CLIFF_ROCK : ((mud_k > grass_k) ? NB_MAT_MUDDY_TRAIL : NB_MAT_HIGHLAND_GRASS);
            }

            float terrain_mortar = 0.0;
            if (flag_k > 0.01) {
                float2 tile_uv = p_xz * float2(0.82, 1.28);
                float row_i = floor(tile_uv.y);
                float stagger = frac(row_i * 0.5) * 0.5;
                float2 stag_uv = float2(tile_uv.x + stagger, tile_uv.y);
                float2 tile_id = floor(stag_uv);
                float2 f = frac(stag_uv);
                float t_rnd = ns_hash21(tile_id);
                if (t_rnd > 0.56) {
                    tile_id += float2((f.x < 0.5) ? 0.0 : 17.3, 3.1);
                    f.x = frac(f.x * 2.0);
                    t_rnd = ns_hash21(tile_id);
                } else if (t_rnd < 0.22) {
                    tile_id += float2(5.7, (f.y < 0.5) ? 0.0 : 19.1);
                    f.y = frac(f.y * 2.0);
                    t_rnd = ns_hash21(tile_id);
                }
                float edge_d = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
                float mortar = 1.0 - smoothstep(0.018, 0.048, edge_d);
                float bevel_band = (1.0 - smoothstep(0.018, 0.145, edge_d)) * (1.0 - mortar * 0.45);
                float bx = (1.0 - smoothstep(0.018, 0.145, 1.0 - f.x)) - (1.0 - smoothstep(0.018, 0.145, f.x));
                float bz = (1.0 - smoothstep(0.018, 0.145, 1.0 - f.y)) - (1.0 - smoothstep(0.018, 0.145, f.y));
                float slab_v2 = ns_hash21(tile_id + float2(31.7, 11.3));
                float3 slate_col = float3(
                    lerp(0.055, 0.115, t_rnd),
                    lerp(0.064, 0.128, t_rnd * 0.85 + slab_v2 * 0.15),
                    lerp(0.080, 0.152, t_rnd * 0.70 + slab_v2 * 0.30)
                );
                float grain = ns_vnoise(p_xz * 3.8 + tile_id * 1.7);
                float crack_w = abs(sin((p_xz.x * 2.1 + p_xz.y * 1.7) * 2.6 + grain * 5.2 + t_rnd * 6.2831853));
                float crack = (1.0 - smoothstep(0.0, 0.055, crack_w)) * step(0.42, slab_v2) * (1.0 - mortar);
                float3 mortar_moss = lerp(float3(0.016, 0.018, 0.022), float3(0.024, 0.044, 0.028), smoothstep(0.32, 0.78, n_moss));
                float3 flag_alb = lerp(slate_col * lerp(0.82, 1.14, grain) * stone_micro_mod * (1.0 - crack * 0.52), mortar_moss, mortar);
                float flag_rough = lerp(lerp(0.44, 0.68, grain), 0.92, mortar);
                float flag_cav = lerp(1.0 - crack * 0.45, 0.38, mortar);

                nb_alb = lerp(nb_alb, flag_alb, flag_k);
                nb_rough = lerp(nb_rough, flag_rough, flag_k);
                nb_cav = lerp(nb_cav, flag_cav, flag_k);
                terrain_bevel_xz = float2(bx, bz) * (0.48 * bevel_band * flag_k * (1.0 - smoothstep(22.0, 64.0, cam_dist)));
                terrain_mortar = mortar * flag_k;
            }

            // Physically-based mirror rain puddle basins (fast 2-octave noise, gated to flagstones & Sunken Mire)
            float puddle_k = 0.0;
            if (flag_k > 0.01 || is_mire) {
                float p_n = ns_fbm2(p_xz * 0.12);
                float hollow_bias = flag_k * 0.08 + terrain_mortar * 0.09 + (is_mire ? 0.11 : 0.0);
                float flat_p = 1.0 - smoothstep(0.14, 0.32, slope);
                puddle_k = smoothstep(0.53, 0.67, p_n + hollow_bias) * flat_p * (is_mire ? 1.0 : saturate(flag_k * 1.15 + wet_k * 0.5));
            }
            terrain_puddle_k = puddle_k;

            shade_flags = MAT_SHADE_TERRAIN_TRIPLANAR | ((puddle_k > 0.15 || wet_k > 0.25) ? MAT_SHADE_CLEARCOAT_RAIN : 0u);
            albedo = nb_alb * lerp(0.62, 1.04, nb_cav) * lerp(1.0, 0.35, puddle_k);
            roughness = lerp(clamp(nb_rough, 0.06, 0.99), 0.032, puddle_k);
            metallic = lerp(0.0, 0.04, max(wet_k, puddle_k));
            nb_svt_active = 1.0;
        } else {
            if (is_grid_16) {
                uint tile_w = tex_w >> 2u;
                uint tile_h = tex_h >> 2u;
                sample_nb_svt_tile_1tap(v_uv_raw, mat_slot, bw, tile_w, tile_h, w_cnt, nb_alb, nb_rough, nb_ts_n, nb_cav, nb_wear);
                shade_flags = unpack_nb_shade_flags(nb_weights_u.mats[min(mat_slot, min(w_cnt, MAX_NB_SVT_MATERIALS) - 1u)].layer0_bias.w);
                nb_mat_diag = mat_slot;
            } else {
                float2 v_uv = frac(v_uv_raw);
                uint tx = min((uint)(v_uv.x * (float)tex_w), tex_w - 1u);
                uint ty = min((uint)(v_uv.y * (float)tex_h), tex_h - 1u);
                NbSvtBlockGpu blk = nb_svt_blocks[(ty >> 2u) * bw + (tx >> 2u)];
                uint mat_id = (blk.pbr_mlp_meta >> 24u) & 0xFu;
                NbSvtWeightsGpu mw = nb_weights_u.mats[min(mat_id, min(w_cnt, MAX_NB_SVT_MATERIALS) - 1u)];
                shade_flags = unpack_nb_shade_flags(mw.layer0_bias.w);
                decode_nb_svt_block(blk, mw, tx & 3u, ty & 3u, nb_alb, nb_rough, nb_ts_n, nb_cav, nb_wear);
                nb_mat_diag = mat_id;
            }
            nb_svt_active = 1.0;
        }

        if (!is_esports && (abs(nb_ts_n.x) + abs(nb_ts_n.y) > 0.015 || (shade_flags & MAT_SHADE_ANISO_STEEL) != 0u)) {
            float2 dl0_ndc = float2(p1.y - p2.y, p2.x - p1.x) * inv_det;
            float2 dl1_ndc = float2(p2.y - p0.y, p0.x - p2.x) * inv_det;
            float2 d_ndc_px = float2(2.0 / vp_dim.x, -2.0 / vp_dim.y);
            float3 inv_wv = float3(iw0, iw1, iw2);
            float3 dw_dx = float3(dl0_ndc.x, dl1_ndc.x, -(dl0_ndc.x + dl1_ndc.x)) * d_ndc_px.x * inv_wv;
            float3 dw_dy = float3(dl0_ndc.y, dl1_ndc.y, -(dl0_ndc.y + dl1_ndc.y)) * d_ndc_px.y * inv_wv;
            float3 dbary_dx = (dw_dx - bary * (dw_dx.x + dw_dx.y + dw_dx.z)) * inv_w_sum;
            float3 dbary_dy = (dw_dy - bary * (dw_dy.x + dw_dy.y + dw_dy.z)) * inv_w_sum;
            float3 dpdx_w = wp0 * dbary_dx.x + wp1 * dbary_dx.y + wp2 * dbary_dx.z;
            float3 dpdy_w = wp0 * dbary_dy.x + wp1 * dbary_dy.y + wp2 * dbary_dy.z;
            float2 duvdx_w = is_terrain_mesh ? (dpdx_w.xz * 0.19) : (uv0 * dbary_dx.x + uv1 * dbary_dx.y + uv2 * dbary_dx.z);
            float2 duvdy_w = is_terrain_mesh ? (dpdy_w.xz * 0.19) : (uv0 * dbary_dy.x + uv1 * dbary_dy.y + uv2 * dbary_dy.z);
            float3 dp2perp = cross(dpdy_w, N);
            float3 dp1perp = cross(N, dpdx_w);
            float3 T_raw = dp2perp * duvdx_w.x + dp1perp * duvdy_w.x;
            float3 B_raw = dp2perp * duvdx_w.y + dp1perp * duvdy_w.y;
            float invmax_sq = max(dot(T_raw, T_raw), dot(B_raw, B_raw));
            if (invmax_sq >= 1e-10) {
                float invmax = rsqrt(invmax_sq);
                aniso_T = normalize(T_raw * invmax);
                aniso_B = normalize(B_raw * invmax);
            } else {
                float3 up_r = (abs(N.y) > 0.92) ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
                aniso_T = normalize(cross(up_r, N));
                aniso_B = cross(N, aniso_T);
            }
            has_tangent = true;
            if (abs(nb_ts_n.x) + abs(nb_ts_n.y) > 0.015) {
                float3 ts_scaled = is_terrain_mesh ? float3(nb_ts_n.x * 0.34, nb_ts_n.y * 0.34, nb_ts_n.z) : nb_ts_n;
                N = normalize(aniso_T * ts_scaled.x + aniso_B * ts_scaled.y + N * ts_scaled.z);
            }
        }
        if (is_terrain_mesh) {
            if (abs(terrain_micro_grad.x) + abs(terrain_micro_grad.y) > 1e-5) {
                N = normalize(N + float3(terrain_micro_grad.x, 0.0, terrain_micro_grad.y) * 0.14);
            }
            if (abs(terrain_bevel_xz.x) + abs(terrain_bevel_xz.y) > 1e-5) {
                N = normalize(N + float3(terrain_bevel_xz.x, 0.0, terrain_bevel_xz.y));
            }
            if (terrain_puddle_k > 0.0) {
                N = normalize(lerp(N, float3(0.0, 1.0, 0.0), terrain_puddle_k * 0.96));
            }
        }
    }

    // 5B. True Per-Cluster Multi-Material PBR Decoding driven by `cl.material_slot_tag & 0xFu`
    bool is_water_shade = is_water_mesh || ((shade_flags & MAT_SHADE_WATER_MIRROR) != 0u);
    bool is_loot_beam = ((shade_flags & MAT_SHADE_LOOT_BEAM) != 0u);
    float t_now = u.camera_pos_time.w;
    if (!is_terrain_mesh && !is_water_shade) {
        float cav_mod = lerp(0.58, 1.04, nb_cav);
        if (mat_slot == NB_MAT_SPELL_VFX) {
            albedo = inst.albedo_rough.rgb;
            metallic = 0.04;
            roughness = 0.12;
        } else if (mat_slot == NB_MAT_HERO_PLATE) {
            albedo = lerp(float3(0.058, 0.068, 0.088), nb_alb * 0.38 + float3(0.035, 0.042, 0.058), 0.38) * cav_mod;
            metallic = 0.86;
            roughness = clamp(nb_rough * 0.45 + 0.18, 0.24, 0.40);
            emissive = 0.0;
            shade_flags |= MAT_SHADE_ANISO_STEEL | MAT_SHADE_CLEARCOAT_RAIN;
        } else if (mat_slot == NB_MAT_ANISO_STEEL) {
            albedo = lerp(float3(0.58, 0.61, 0.68), nb_alb * 0.86 + float3(0.28, 0.30, 0.34), 0.40) * lerp(0.76, 1.02, nb_cav);
            metallic = 0.94;
            roughness = clamp(nb_rough * 0.55 + 0.08, 0.14, 0.30);
            emissive = 0.0;
            shade_flags |= MAT_SHADE_ANISO_STEEL;
        } else if (mat_slot == NB_MAT_RUNIC_ALLOY) {
            albedo = lerp(float3(0.76, 0.53, 0.20), nb_alb * 0.88 + float3(0.28, 0.18, 0.05), 0.30) * lerp(0.72, 1.02, nb_cav);
            metallic = 0.90;
            roughness = clamp(nb_rough * 0.58 + 0.10, 0.18, 0.36);
            emissive = 0.0;
            shade_flags |= MAT_SHADE_ANISO_STEEL;
        } else if (mat_slot == NB_MAT_WOVEN_CLOAK) {
            if (mid_u == W9_MESH_ID_ENEMY_MIRE_WRAITH) {
                float rim_w = pow(1.0 - max(dot(N, V), 0.0), 2.1);
                albedo = lerp(float3(0.05, 0.11, 0.13), float3(0.14, 0.72, 0.62), rim_w) * cav_mod;
                emissive = rim_w * 0.95;
            } else {
                albedo = float3(0.145, 0.018, 0.024) * cav_mod;
                emissive = 0.0;
            }
            metallic = 0.0;
            roughness = clamp(lerp(0.84, 0.95, nb_rough), 0.84, 0.95);
            shade_flags |= MAT_SHADE_SSS_ORGANIC;
        } else if (mat_slot == NB_MAT_GNARLED_BARK) {
            albedo = lerp(float3(0.115, 0.075, 0.050), nb_alb * 0.72, 0.50) * cav_mod;
            metallic = 0.0;
            roughness = clamp(lerp(0.82, 0.95, nb_rough), 0.82, 0.95);
            emissive = 0.0;
        } else if (mat_slot == NB_MAT_MOSSY_RUIN_STONE) {
            bool is_bone_enemy = (mid_u == W9_MESH_ID_ENEMY_ASH_STALKER || mid_u == W9_MESH_ID_ENEMY_DREAD_RAVAGER || mid_u == W9_MESH_ID_ENEMY_MIRE_WRAITH);
            float3 base_s = is_bone_enemy
                ? float3(0.36, 0.32, 0.25)
                : float3(0.115, 0.128, 0.145);
            albedo = lerp(base_s, nb_alb * (is_bone_enemy ? 0.78 : 0.62), 0.38) * cav_mod;
            metallic = 0.0;
            roughness = clamp(lerp(0.68, 0.92, nb_rough), 0.68, 0.92);
            emissive = 0.0;
        } else if (mat_slot == NB_MAT_ORGANIC_FOLIAGE) {
            albedo = lerp(float3(0.022, 0.046, 0.028), nb_alb * 0.36, 0.32) * cav_mod;
            metallic = 0.0;
            roughness = clamp(lerp(0.72, 0.92, nb_rough), 0.72, 0.92);
            emissive = 0.0;
            shade_flags |= MAT_SHADE_SSS_ORGANIC;
        } else if (mat_slot == NB_MAT_CREATURE_FLESH) {
            albedo = float3(0.032, 0.028, 0.030) * cav_mod;
            metallic = 0.06;
            roughness = clamp(lerp(0.52, 0.78, nb_rough), 0.52, 0.78);
            emissive = 0.0;
            if (inst.metal_emit_flash.y > 0.5) {
                float3 e_fp = world_pos * 2.8 + float3(0.0, t_now * 0.45, 0.0);
                float e_w = abs(sin(e_fp.x + sin(e_fp.z * 1.45 + e_fp.y * 1.2)));
                float e_crack = 1.0 - smoothstep(0.0, 0.16, e_w);
                fissure_emit += float3(1.0, 0.36, 0.04) * (e_crack * 2.8);
            }
            shade_flags |= MAT_SHADE_SSS_ORGANIC;
        } else if (mat_slot == NB_MAT_CLIFF_ROCK) {
            albedo = lerp(float3(0.135, 0.132, 0.142), nb_alb * 0.92, 0.52) * cav_mod;
            metallic = 0.02;
            roughness = clamp(lerp(0.66, 0.90, nb_rough), 0.66, 0.90);
            emissive = 0.0;
        } else if (mat_slot == NB_MAT_VOLCANIC_CRUST) {
            albedo = float3(0.024, 0.024, 0.028) * lerp(0.72, 1.15, nb_cav);
            metallic = 0.24;
            roughness = 0.68;
            emissive = 0.0;
        } else if (mat_slot == NB_MAT_BIOLUM_OBSIDIAN) {
            albedo = float3(0.025, 0.034, 0.044) * lerp(0.78, 1.18, nb_cav);
            metallic = 0.18;
            roughness = 0.14;
            emissive = 0.0;
        } else if (mat_slot == NB_MAT_CAMPFIRE_EMBER) {
            float flicker = 0.80 + 0.20 * sin(t_now * 7.8 + world_pos.x * 5.3 + world_pos.z * 4.1);
            albedo = float3(0.98, 0.26, 0.02);
            metallic = 0.0;
            roughness = 0.36;
            emissive = max(emissive, 3.2 * flicker);
        } else {
            albedo = albedo * lerp(float3(1.0, 1.0, 1.0), nb_alb * 1.10, 0.45) * cav_mod;
            roughness = clamp(lerp(roughness, nb_rough, 0.45), 0.06, 0.98);
        }
    }

    // 6. Wave 9 Organic Surface Models & Character/Biome Accents (keyed to W9_MESH_ID_* & mat_slot)
    float puddle_ssr = terrain_puddle_k * 0.96;

    if (is_water_shade) {
        // MAT_SHADE_WATER_MIRROR: multi-octave animated ripples + dark wetland absorption + crisp mirror mask
        float2 p = world_pos.xz;
        float r1 = sin(p.x * 1.15 + p.y * 0.85 + t_now * 1.6);
        float r2 = cos(p.x * 1.95 - p.y * 1.55 - t_now * 2.1);
        float r3 = sin(p.x * 3.40 + p.y * 2.80 + t_now * 2.9);
        float r4 = cos(p.x * 0.55 - p.y * 0.62 + t_now * 0.9);
        N = normalize(float3(r1 * 0.022 + r2 * 0.016 + r3 * 0.010, 1.0, r2 * 0.020 - r1 * 0.014 + r4 * 0.018));
        float f_water = 0.02 + 0.98 * nanite_pow5(1.0 - max(dot(N, V), 0.0));
        albedo = lerp(float3(0.012, 0.036, 0.048), float3(0.038, 0.082, 0.105), saturate(f_water * 1.4));
        roughness = 0.042;
        metallic = 0.0;
        puddle_ssr = 0.96;
    } else if (mid_u == W9_MESH_ID_HERO_BODY) {
        if (mat_slot == NB_MAT_HERO_PLATE) {
            float hero_rel_y = world_pos.y - (u.player_pos_aura.y - 0.96);
            float visor_slit = smoothstep(1.66, 1.70, hero_rel_y) * (1.0 - smoothstep(1.73, 1.77, hero_rel_y));
            float front_face = pow(saturate(dot(N, float3(0.0, 0.15, -1.0)) * 0.65 + 0.35), 2.2);
            float slit_m = saturate(visor_slit * front_face * 1.25);
            albedo = lerp(albedo, float3(0.008, 0.010, 0.014), slit_m);
            roughness = lerp(roughness, 0.90, slit_m);
            metallic = lerp(metallic, 0.15, slit_m);
            emissive = lerp(emissive, 0.0, slit_m);
        }
    } else if (mid_u == W9_MESH_ID_LOOT_DROP_RELIC) {
        if (mat_slot == NB_MAT_SPELL_VFX || is_loot_beam) {
            float beam_h = max(sc.y * 2.8, 1.8);
            float rel_h = saturate((world_pos.y - inst_pos.y) / beam_h);
            float fade = 1.0 - smoothstep(0.05, 0.95, rel_h);
            float fres = pow(1.0 - max(dot(N, V), 0.0), 1.85);
            float pulse = 0.88 + 0.20 * sin(t_now * 3.5 + world_pos.y * 2.2);
            albedo = inst.albedo_rough.rgb * lerp(0.45, 1.25, fade);
            emissive = max(emissive, fade * (1.2 + fres * 2.6) * pulse);
            if (want_motion) {
                motion_out.Store(tid.xy, float4(mv.x, mv.y, max(reactive_base, 0.88), 0.0));
            }
        } else if (mat_slot == NB_MAT_RUNIC_ALLOY) {
            emissive = 0.15;
        }
    } else if (mid_u == W9_MESH_ID_HERO_AURA_RUNE_RING) {
        if (inst.albedo_rough.r > 0.85 && inst.albedo_rough.b < 0.25) {
            float2 fp = (world_pos.xz - inst_pos.xz) * 2.4;
            float w1 = ns_vnoise(fp + float2(t_now * 2.6, -t_now * 1.9));
            float w2 = ns_vnoise(fp * 2.2 + float2(w1 * 1.8 - t_now * 3.1, w1 * 1.4 + t_now * 2.2));
            float wisp = saturate(w1 * 0.45 + w2 * 0.55);
            float fres = pow(1.0 - max(dot(N, V), 0.0), 1.45);
            float core_k = saturate(smoothstep(0.32, 0.82, wisp) * (1.0 - fres * 0.45) + 0.18);
            albedo = lerp(float3(0.95, 0.14, 0.02), float3(1.0, 0.58, 0.12), core_k);
            emissive = max(emissive, lerp(1.8, 3.6, core_k * 0.72 + wisp * 0.28));
            roughness = 0.08;
        } else {
            float fres = pow(1.0 - max(dot(N, V), 0.0), 1.65);
            float pulse = 0.88 + 0.24 * sin(t_now * 3.5 + world_pos.y * 2.2);
            albedo = inst.albedo_rough.rgb;
            emissive = max(emissive, (0.80 + fres * 2.8) * pulse);
        }
        if (want_motion) {
            motion_out.Store(tid.xy, float4(mv.x, mv.y, max(reactive_base, 0.88), 0.0));
        }
    } else if (mid_u == W9_MESH_ID_PROJECTILE_SPELL_ORB || is_loot_beam) {
        // MAT_SHADE_LOOT_BEAM: Fresnel-boosted vertical rarity beam / spell orb emissive + TSR reactive mask
        float fres = pow(1.0 - max(dot(N, V), 0.0), 1.65);
        float pulse = 0.88 + 0.24 * sin(t_now * 3.5 + world_pos.y * 2.2);
        albedo = inst.albedo_rough.rgb;
        emissive = max(emissive, (0.80 + fres * 2.8) * pulse);
        if (want_motion) {
            motion_out.Store(tid.xy, float4(mv.x, mv.y, max(reactive_base, 0.88), 0.0));
        }
    } else if (mid_u == W9_MESH_ID_ENEMY_ASH_STALKER) {
        albedo *= lerp(0.80, 1.08, saturate(N.y * 0.5 + 0.5));
    } else if (mid_u == W9_MESH_ID_BOSS_BRIMSTONE_COLOSSUS) {
        if (mat_slot == NB_MAT_CAMPFIRE_EMBER) {
            float pulse_c = 0.88 + 0.12 * sin(t_now * 4.5 + world_pos.y * 2.0);
            albedo = float3(0.98, 0.26, 0.02);
            metallic = 0.0;
            roughness = 0.30;
            emissive = max(emissive, 3.2 * pulse_c);
        } else if (mat_slot == NB_MAT_VOLCANIC_CRUST || mat_slot == NB_MAT_CREATURE_FLESH) {
            float3 fp = world_pos * 1.65 + float3(0.0, t_now * 0.18, 0.0);
            float w1 = sin(fp.x + sin(fp.z * 1.35 + fp.y * 1.1)) + 0.45 * cos(fp.y * 1.65 - fp.z * 1.2);
            float crack = 1.0 - smoothstep(0.0, 0.11, abs(w1));
            albedo = lerp(float3(0.024, 0.024, 0.028), float3(0.98, 0.28, 0.03), crack);
            roughness = lerp(0.68, 0.26, crack);
            metallic = lerp(0.24, 0.04, crack);
            emissive = max(emissive, crack * 1.8);
        }
    } else if (mid_u == W9_MESH_ID_BIOLUM_MONOLITH) {
        if (mat_slot == NB_MAT_BIOLUM_OBSIDIAN) {
            float rune_band = 1.0 - smoothstep(0.0, 0.08, abs(sin(world_pos.y * 2.8 + world_pos.x * 2.2 + world_pos.z * 2.0)));
            float pulse = 0.85 + 0.15 * sin(t_now * 2.4 + world_pos.y * 1.3);
            float jade = saturate(rune_band * pulse);
            albedo = lerp(float3(0.025, 0.034, 0.044), float3(0.08, 0.88, 0.66), jade);
            roughness = lerp(0.14, 0.09, jade);
            metallic = lerp(0.18, 0.08, jade);
            emissive = max(emissive, jade * 2.2);
        } else if (mat_slot == NB_MAT_SPELL_VFX) {
            float pulse = 0.88 + 0.12 * sin(t_now * 2.6 + world_pos.y * 1.7);
            albedo = float3(0.10, 0.92, 0.72);
            roughness = 0.10;
            metallic = 0.06;
            emissive = max(emissive, 2.8 * pulse);
        }
    }

    // MAT_SHADE_CLEARCOAT_RAIN: wet clearcoat darkening on rain-exposed upward surfaces
    bool has_clearcoat = ((shade_flags & MAT_SHADE_CLEARCOAT_RAIN) != 0u) && !is_water_shade;
    if (has_clearcoat) {
        float rain_up = smoothstep(0.35, 0.90, N.y) * (1.0 - terrain_puddle_k);
        albedo *= lerp(1.0, 0.78, rain_up * 0.65);
        roughness = lerp(roughness, 0.14, rain_up * 0.35);
    }

    if (mode > 0.5 && mode < 1.5) {
        hdr_out.Store(tid.xy, float4(linear_to_srgb(saturate(albedo)), 1.0));
        return;
    }
    if (mode > 1.5 && mode < 2.5) {
        hdr_out.Store(tid.xy, float4(N * 0.5 + 0.5, 1.0));
        return;
    }
    if (mode > 2.5 && mode < 3.5) {
        float d = saturate(length(u.camera_pos_time.xyz - world_pos) / 48.0);
        hdr_out.Store(tid.xy, float4(1.0 - d, 1.0 - d, 1.0 - d, 1.0));
        return;
    }

    // 7. VSM Shadows + Radiance Cascades GI/GTAO + HW/SW RT Reflections & Shadows
    float2 sun_uv = float2(0.0, 0.0);
    float shadow_vis = 1.0;
    if ((flags & PORA_FLAG_VSM) != 0u) {
        bool fast_pcf = ((flags & PORA_FLAG_HW_RT_ACTIVE) != 0u) && (mode < 5.5);
        shadow_vis = eval_nanite_vsm(world_pos, N, sunL, screen_px, fast_pcf, is_esports && mode < 5.5, sun_uv);
    }
    if (mode > 5.5 && mode < 6.5) {
        float2 pg = frac(sun_uv * 16.0);
        float page_border = 1.0 - smoothstep(0.0, 0.018, min(min(pg.x, 1.0 - pg.x), min(pg.y, 1.0 - pg.y)));
        float3 sc = float3(shadow_vis, shadow_vis, shadow_vis);
        if (sun_uv.x > 0.0 && sun_uv.x < 1.0 && sun_uv.y > 0.0 && sun_uv.y < 1.0) {
            sc = lerp(sc, float3(0.18, 0.82, 0.52), page_border * 0.42);
        }
        hdr_out.Store(tid.xy, float4(sc, 1.0));
        return;
    }

    float3 indirect_gi;
    float gtao = 1.0;
    if (!is_esports && (flags & PORA_FLAG_RC_GI_AO) != 0u) {
        float4 gi_ao = load_bilinear_tex4(gi_ao_tex, screen_uv);
        indirect_gi = gi_ao.rgb;
        gtao = saturate(gi_ao.a);
    } else {
        float hemi = N.y * 0.5 + 0.5;
        indirect_gi = lerp(u.ground_color_mode.rgb, lerp(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, 0.55), hemi) * (0.5 + u.sun_color_ambient.w);
    }

    if (mode > 6.5 && mode < 7.5) {
        hdr_out.Store(tid.xy, float4(linear_to_srgb(saturate(indirect_gi * 1.65)), 1.0));
        return;
    }
    if (mode > 7.5 && mode < 8.5) {
        hdr_out.Store(tid.xy, float4(gtao, gtao, gtao, 1.0));
        return;
    }
    if (mode > 8.5 && mode < 9.5) {
        float3 svt_col = (nb_svt_active > 0.5)
            ? float3(0.15 + 0.12 * (float)(nb_mat_diag & 3u), 0.85, 0.42 + 0.12 * (float)((nb_mat_diag >> 2u) & 3u))
            : float3(0.12, 0.45, 0.95);
        float2 pgrid = frac(v_uv_raw * 8.0);
        float line_m = 1.0 - smoothstep(0.0, 0.025, min(min(pgrid.x, 1.0 - pgrid.x), min(pgrid.y, 1.0 - pgrid.y)));
        hdr_out.Store(tid.xy, float4(lerp(svt_col, float3(1.0, 1.0, 1.0), line_m * 0.22), 1.0));
        return;
    }

    float NdotV = max(dot(N, V), 1e-4);
    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float a_ggx = max(roughness * roughness, 0.002);
    float a2 = a_ggx * a_ggx;
    float k_smith = (roughness + 1.0) * (roughness + 1.0) * 0.125;

    bool has_rt = (!is_esports && (flags & PORA_FLAG_RT_SHADOWS_REFL) != 0u);
    float4 rt_sr = float4(0.0, 0.0, 0.0, 1.0);
    if (has_rt) {
        if (puddle_ssr > 0.04 || roughness < 0.42 || mode > 9.5) {
            rt_sr = load_bilinear_tex4(rt_shadow_refl_tex, screen_uv);
        } else {
            uint rw, rh;
            rt_shadow_refl_tex.GetDimensions(rw, rh);
            int2 rdim = int2(max((int)rw, 1), max((int)rh, 1));
            int2 rpx = clamp(int2((int)(tid.x >> 1u), (int)(tid.y >> 1u)), int2(0, 0), rdim - int2(1, 1));
            rt_sr = rt_shadow_refl_tex.Load(int3(rpx, 0));
        }
    }
    if (mode > 9.5 && mode < 10.5) {
        float3 rt_rgb = has_rt ? rt_sr.rgb : eval_nanite_spec_ibl(N, V, F0, NdotV, roughness, sunL);
        float rt_vis = has_rt ? saturate(rt_sr.a) : shadow_vis;
        float gloss = saturate(max(puddle_ssr, (1.0 - roughness) * (0.45 + 0.55 * metallic)));
        float3 vis = lerp(rt_rgb * (0.30 + 0.70 * rt_vis), rt_rgb * 1.38, 0.35 + 0.65 * gloss);
        vis = lerp(vis * 0.32 + float3(0.015, 0.035, 0.075), vis, rt_vis);
        hdr_out.Store(tid.xy, float4(agx_tonemap_srgb(vis * 1.28), 1.0));
        return;
    }

    // 8. Combine Direct Sun PBR (SSS / Anisotropic GGX / Rain Clearcoat) + GI/GTAO + RT/IBL + MegaLights
    float combined_shadow = has_rt ? min(shadow_vis, lerp(1.0, saturate(rt_sr.a), 0.85)) : shadow_vis;
    float sun_ndl_raw = dot(N, sunL);
    float sun_ndl = max(sun_ndl_raw, 0.0);
    float3 direct = float3(0.0, 0.0, 0.0);
    if (sun_ndl > 0.0 && combined_shadow > 1e-4) {
        direct = eval_nanite_ggx_pre(N, V, sunL, sun_ndl, albedo, F0, NdotV, a2, k_smith, metallic)
               * (u.sun_color_ambient.rgb * u.sun_dir_intensity.w * combined_shadow);
        // MAT_SHADE_ANISO_STEEL: anisotropic GGX lobe along analytical VisBuffer tangent frame (T, B)
        if ((shade_flags & MAT_SHADE_ANISO_STEEL) != 0u && has_tangent) {
            float3 H = normalize(V + sunL);
            float NdotH = max(dot(N, H), 0.0);
            float TdotH = dot(aniso_T, H);
            float BdotH = dot(aniso_B, H);
            float ax = max(a_ggx * 0.45, 0.02);
            float ay = max(a_ggx * 1.95, 0.06);
            float d_an = (TdotH * TdotH) / (ax * ax) + (BdotH * BdotH) / (ay * ay) + NdotH * NdotH;
            float D_aniso = 1.0 / max(3.14159265 * ax * ay * d_an * d_an, 1e-5);
            direct += F0 * (D_aniso * 0.14 * sun_ndl) * u.sun_color_ambient.rgb * u.sun_dir_intensity.w * combined_shadow;
        }
        // MAT_SHADE_CLEARCOAT_RAIN: secondary dielectric GGX clearcoat (F0 = 0.04, roughness = 0.075)
        if (has_clearcoat) {
            float cc_rain = smoothstep(0.35, 0.90, N.y);
            float3 Hc = normalize(V + sunL);
            float ndh = max(dot(N, Hc), 0.0);
            float cc_a2 = 0.0056 * 0.0056;
            float cd = ndh * ndh * (cc_a2 - 1.0) + 1.0;
            float cc_D = cc_a2 / max(3.14159265 * cd * cd, 1e-5);
            float cc_F = 0.04 + 0.96 * nanite_pow5(1.0 - max(dot(V, Hc), 0.0));
            direct += u.sun_color_ambient.rgb * (u.sun_dir_intensity.w * combined_shadow * cc_D * cc_F * 0.22 * cc_rain * sun_ndl);
        }
    }
    // Single broad soft Gothic moonlight / stained-glass window patch on the NW courtyard
    if (is_terrain_mesh && !terrain_is_mire && terrain_flag_k > 0.05 && combined_shadow > 0.01 && u.svt_params.z > 0.5) {
        float2 rel_w = world_pos.xz - float2(-4.5, -5.0);
        float2 rot_w = float2(rel_w.x * 0.86 - rel_w.y * 0.51, rel_w.x * 0.51 + rel_w.y * 0.86);
        float env_w = exp(-dot(rel_w * float2(0.24, 0.30), rel_w * float2(0.24, 0.30)));
        if (env_w > 0.05) {
            float rib_v = lerp(0.72, 1.0, smoothstep(0.10, 0.42, abs(rot_w.x)));
            float rib_h = lerp(0.78, 1.0, smoothstep(0.12, 0.46, abs(rot_w.y)));
            float3 glass_col = lerp(float3(0.40, 0.64, 0.98), float3(0.86, 0.62, 0.32), smoothstep(-2.4, 2.4, rot_w.x) * 0.42);
            direct += glass_col * (env_w * rib_v * rib_h * terrain_flag_k * (0.35 + 0.30 * terrain_puddle_k) * combined_shadow * u.sun_dir_intensity.w * 0.14);
        }
    }
    // MAT_SHADE_SSS_ORGANIC: wrapped diffuse + backlit translucency
    if ((shade_flags & MAT_SHADE_SSS_ORGANIC) != 0u) {
        float wrap = saturate((sun_ndl_raw + 0.35) / 1.35);
        float back = pow(saturate(dot(V, normalize(-sunL + N * 0.35))), 3.0);
        bool is_fol_sss = (mid_u == W9_MESH_ID_SWAYING_GRASS_REEDS || mid_u == W9_MESH_ID_GNARLED_PINE_TREE || mid_u == W9_MESH_ID_SWAMP_CYPRESS_TREE);
        float3 sss_tint = is_fol_sss
            ? lerp(albedo, float3(0.22, 0.38, 0.16), 0.45)
            : lerp(albedo, float3(0.22, 0.06, 0.04), 0.18);
        direct += sss_tint * u.sun_color_ambient.rgb * (u.sun_dir_intensity.w * (wrap * 0.14 + back * 0.38) * lerp(0.35, 1.0, combined_shadow));
    }
    float3 ambient = indirect_gi * albedo * (1.0 - metallic * 0.65) * gtao;
    float3 spec_ibl = eval_nanite_spec_ibl(N, V, F0, NdotV, roughness, sunL) * (0.38 + 0.62 * gtao);
    if (has_rt) {
        float rt_refl_str = unpack_rt_refl_strength(u.reserved0.w);
        float3 F_rt = is_water_shade
            ? float3(0.02 + 0.98 * nanite_pow5(1.0 - NdotV), 0.02 + 0.98 * nanite_pow5(1.0 - NdotV), 0.02 + 0.98 * nanite_pow5(1.0 - NdotV))
            : (F0 + (max(float3(1.0 - roughness, 1.0 - roughness, 1.0 - roughness), F0) - F0) * nanite_pow5(1.0 - NdotV));
        float smooth_rt = (1.0 - roughness) * (1.0 - roughness);
        float rt_blend = saturate(max(puddle_ssr * (is_water_shade ? 1.0 : 0.92), smooth_rt) * (is_water_shade ? 1.0 : rt_refl_str));
        float3 rt_spec = rt_sr.rgb * F_rt * (is_water_shade ? 1.08 : (0.45 + 0.55 * gtao));
        spec_ibl = lerp(spec_ibl, rt_spec, rt_blend);
    }
    float fresnel_base = 1.0 - NdotV;
    float fresnel_rim = (fresnel_base * fresnel_base * fresnel_base) * (0.14 + metallic * 0.48);
    ambient += spec_ibl + lerp(u.sky_horizon_exp.rgb, float3(0.35, 0.55, 0.85), 0.4) * fresnel_rim * 0.14 * gtao;

    // Local point lights (early distance + normal cull before sqrt/GGX; bounded budget!)
    uint light_count = min((uint)u.viewport_counts.z, 1024u);
    float3 pt_total = float3(0.0, 0.0, 0.0);
    float heat = 0.0;
    uint max_eval = min(light_count, is_esports ? 4u : 12u);
    uint l_stride = max(1u, light_count / max(max_eval, 1u));
    float l_scale = (float)l_stride;
    for (uint li = 0u; li < light_count; li += l_stride) {
        PointLightGpu l = lights[li];
        if (is_terrain_mesh && l.color_intensity.r > 0.92 && l.color_intensity.g < 0.38 && l.color_intensity.b < 0.12 && l.color_intensity.w > 22.0) {
            float2 d_vec = world_pos.xz - l.pos_radius.xz;
            float d_xz = length(d_vec);
            if (d_xz < 7.5) {
                float rad_fade = 1.0 - smoothstep(1.2, 7.5, d_xz);
                float ang_f = atan2(d_vec.y, (abs(d_vec.x) < 1e-4 && abs(d_vec.y) < 1e-4) ? 1e-4 : d_vec.x);
                float warp = (ns_vnoise(world_pos.xz * 1.15) - 0.5) * 1.35 + (ns_vnoise(world_pos.xz * 2.8 + float2(4.1, -2.3)) - 0.5) * 0.45;
                float spoke1 = abs(sin((ang_f + warp * 0.28) * 5.0 + d_xz * 0.42));
                float spoke2 = abs(sin((ang_f - warp * 0.42) * 9.0 - d_xz * 0.85 + 1.3));
                float ring_cr = abs(sin(d_xz * 1.65 + warp * 2.1));
                float w_cut = lerp(0.18, 0.055, saturate(d_xz / 7.5));
                float vein1 = 1.0 - smoothstep(0.0, w_cut, spoke1);
                float vein2 = (1.0 - smoothstep(0.0, w_cut * 0.68, spoke2)) * smoothstep(0.8, 3.8, d_xz);
                float vein3 = (1.0 - smoothstep(0.0, w_cut * 0.72, ring_cr)) * (1.0 - smoothstep(2.5, 6.2, d_xz));
                float core_pool = 1.0 - smoothstep(0.4, 2.2, d_xz + warp * 0.45);
                float pulse_m = 0.86 + 0.14 * sin(t_now * 4.2 + d_xz * 1.4);
                float fis = saturate(max(max(vein1, vein2 * 0.78), max(vein3 * 0.70, core_pool * 0.92))) * rad_fade * pulse_m;
                float hot_core = smoothstep(0.55, 0.95, fis);
                float3 fis_col = lerp(float3(1.0, 0.30, 0.03), float3(1.0, 0.88, 0.45), hot_core);
                fissure_emit += fis_col * (fis * 5.8);
            }
        }
        float3 toL = l.pos_radius.xyz - world_pos;
        float dist2 = dot(toL, toL);
        float radius = max(l.pos_radius.w, 0.1);
        float r2 = radius * radius;
        if (dist2 < r2) {
            float ndl_raw = dot(N, toL);
            if (ndl_raw > 0.0) {
                float ratio = dist2 / r2;
                float inv_d = rsqrt(max(dist2, 1e-4));
                float win_t = saturate(1.0 - ratio * ratio);
                float win = win_t * win_t;
                float atten = (l.color_intensity.w * win * l_scale) / (dist2 + 0.55);
                pt_total += eval_nanite_ggx_pre(N, V, toL * inv_d, ndl_raw * inv_d, albedo, F0, NdotV, a2, k_smith, metallic)
                          * (l.color_intensity.rgb * atten);
                heat += win;
            }
        }
    }
    pt_total *= lerp(0.32, 1.0, gtao);

    if (mode > 3.5 && mode < 4.5) {
        float h = saturate(pow(saturate(heat / 2.6), 0.72));
        float3 col = lerp(
            float3(0.04, 0.10, 0.42),
            lerp(float3(0.08, 0.88, 0.44), float3(1.0, 0.24, 0.06), saturate((h - 0.45) * 2.0)),
            saturate(h * 2.0)
        );
        hdr_out.Store(tid.xy, float4(col, 1.0));
        return;
    }

    float flash_rim = fresnel_base * fresnel_base * fresnel_base;
    float3 hdr = direct + ambient + pt_total
        + albedo * emissive
        + fissure_emit
        + float3(0.95, 0.24, 0.08) * (flash * flash_rim * 0.65);

    if ((flags & (PORA_FLAG_HDR_POST | 8192u)) != 0u) {
        float smoothness = saturate((0.46 - roughness) * 2.6);
        float ssr_mask = saturate(max(puddle_ssr * 0.95, smoothness * (0.28 + 0.72 * metallic)));
        hdr_out.Store(tid.xy, float4(max(hdr, float3(0.0, 0.0, 0.0)), ssr_mask));
        return;
    }

    float fog = 1.0 - exp(-length(u.camera_pos_time.xyz - world_pos) * u.sky_zenith_fog.w);
    hdr = lerp(hdr, lerp(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, 0.5), saturate(fog * 0.52));
    hdr_out.Store(tid.xy, float4(agx_tonemap_srgb(hdr * u.sky_horizon_exp.w), 1.0));
}
