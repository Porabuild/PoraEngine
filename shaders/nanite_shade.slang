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
    float sky_t = saturate(R.y * 0.65 + 0.35);
    float3 env = lerp(
        u.ground_color_mode.rgb * 1.4,
        lerp(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, sky_t),
        smoothstep(-0.15, 0.45, R.y)
    );
    float sun_glint = pow(max(dot(R, sunL), 0.0), lerp(64.0, 4.0, roughness));
    env += u.sun_color_ambient.rgb * (sun_glint * u.sun_dir_intensity.w * 0.32 * (1.0 - roughness * 0.75));
    float horiz = exp(-abs(R.y) * 5.5);
    env += float3(0.28, 0.12, 0.06) * horiz * 0.35;
    float spec_atten = (1.0 - roughness * 0.72) * (1.0 - roughness * 0.52);
    return env * F * spec_atten;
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
    float3 sky = lerp(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, pow(t, 0.52));
    float storm_band = sin(sky_uv.x * 7.5 + sky_uv.y * 4.0) * cos(sky_uv.x * 3.2 - sky_uv.y * 6.5) * 0.5 + 0.5;
    sky *= lerp(0.82, 1.16, storm_band);
    float d = length(sky_uv - float2(0.78, 0.86));
    sky += u.sun_color_ambient.rgb * (exp(-d * 7.5) * 0.42 + exp(-d * 26.0) * 1.15);
    sky += float3(0.32, 0.11, 0.04) * exp(-abs(sky_uv.y - 0.12) * 8.5) * 0.42;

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
    float3 V = normalize(u.camera_pos_time.xyz - world_pos);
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
        float reactive = saturate(emissive * 0.25 + flash * 0.90);
        motion_out.Store(tid.xy, float4(mv.x, mv.y, reactive, disocc));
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

    // 5. Open MIT 8:1 Neural-Block SVT (`NB-SVT`) On-GPU Micro-MLP Decoder (`PORA_FLAG_NB_SVT`)
    bool is_floor_mesh = (mesh_id_f > 4.5 && mesh_id_f < 5.5);
    float2 v_uv_raw = is_floor_mesh ? (world_pos.xz * 0.125) : surf_uv;

    float nb_svt_active = 0.0;
    uint nb_mat_diag = 0u;
    if ((flags & PORA_FLAG_NB_SVT) != 0u && nb_weights_u.atlas_dims.x > 0u && nb_weights_u.atlas_dims.y > 0u) {
        uint bw = nb_weights_u.atlas_dims.x;
        uint bh = nb_weights_u.atlas_dims.y;
        uint tex_w = bw * 4u;
        uint tex_h = bh * 4u;
        float2 v_uv = frac(v_uv_raw + float2(1e-4, 1e-4));
        uint tx = min((uint)(v_uv.x * (float)tex_w), tex_w - 1u);
        uint ty = min((uint)(v_uv.y * (float)tex_h), tex_h - 1u);
        NbSvtBlockGpu blk = nb_svt_blocks[(ty >> 2u) * bw + (tx >> 2u)];
        uint mat_id = (blk.pbr_mlp_meta >> 24u) & 0xFu;
        uint w_cnt = max(nb_weights_u.atlas_dims.z, 1u);
        NbSvtWeightsGpu mw = nb_weights_u.mats[min(mat_id, min(w_cnt, MAX_NB_SVT_MATERIALS) - 1u)];
        float3 nb_alb;
        float nb_rough;
        float3 nb_ts_n;
        float nb_cav;
        float nb_wear;
        decode_nb_svt_block(blk, mw, tx & 3u, ty & 3u, nb_alb, nb_rough, nb_ts_n, nb_cav, nb_wear);

        albedo = albedo * lerp(float3(1.0, 1.0, 1.0), nb_alb * 1.15, 0.42);
        albedo *= lerp(0.58, 1.0, nb_cav);
        roughness = clamp(lerp(roughness, nb_rough, 0.38), 0.05, 0.99);
        if (!is_esports && abs(nb_ts_n.x) + abs(nb_ts_n.y) > 0.015) {
            // Lazy analytic partial derivatives (only computed when NB-SVT micro-normal perturbs N -> halves VGPRs!)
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
            float2 duvdx_w = is_floor_mesh ? (dpdx_w.xz * 0.125) : (uv0 * dbary_dx.x + uv1 * dbary_dx.y + uv2 * dbary_dx.z);
            float2 duvdy_w = is_floor_mesh ? (dpdy_w.xz * 0.125) : (uv0 * dbary_dy.x + uv1 * dbary_dy.y + uv2 * dbary_dy.z);
            N = perturb_normal_analytic(N, dpdx_w, dpdy_w, duvdx_w, duvdy_w, nb_ts_n);
        }
        nb_svt_active = 1.0;
        nb_mat_diag = mat_id;
    }

    // 6. Procedural E-Day / Sunken Crypt Architectural & Combatant Surface Micro-Detail (1:1 with `arena_fs`)
    float floor_emissive = 0.0;
    float3 floor_emit_col = float3(0.0, 0.0, 0.0);
    float puddle_ssr = 0.0;

    if (mesh_id_f > 4.5 && mesh_id_f < 5.5) {
        float edge_m = max(abs(world_pos.x), abs(world_pos.z));
        if (edge_m > 23.85) {
            float ash_n = sin(world_pos.x * 0.35 + cos(world_pos.z * 0.28)) * 0.5 + 0.5;
            albedo = lerp(float3(0.032, 0.035, 0.044), float3(0.062, 0.058, 0.064), ash_n);
            roughness = lerp(0.76, 0.92, ash_n);
            metallic = 0.04;
        } else {
            float2 stone_uv = world_pos.xz * 0.55;
            float row_idx = floor(stone_uv.y);
            stone_uv.x += fmod(abs(row_idx), 2.0) * 0.5;
            float2 f = frac(stone_uv);
            float dx_b = smoothstep(0.0, 0.08, f.x) - (1.0 - smoothstep(0.92, 1.0, f.x));
            float dz_b = smoothstep(0.0, 0.08, f.y) - (1.0 - smoothstep(0.92, 1.0, f.y));
            float seam = smoothstep(0.018, 0.052, min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)));
            float2 tid_f = floor(stone_uv);
            uint th = pcg_hash((uint)((int)tid_f.x * 73856093 ^ (int)tid_f.y * 19349663));
            float tile_var = 0.80 + 0.34 * ((float)(th & 255u) / 255.0);
            float micro = sin(world_pos.x * 3.7 + cos(world_pos.z * 4.1)) * 0.5 + 0.5;
            albedo = albedo * tile_var * lerp(0.86, 1.12, micro) * lerp(0.32, 1.0, seam);

            float p_wave = sin(world_pos.x * 0.27 + sin(world_pos.z * 0.23) * 1.6)
                         * cos(world_pos.z * 0.29 - cos(world_pos.x * 0.21) * 1.4);
            float puddle = smoothstep(0.24, 0.58, p_wave * 0.5 + 0.5) * seam;
            puddle_ssr = puddle;

            float bevel_scale = (1.0 - puddle * 0.92) * 0.22;
            N = normalize(N + float3(-dx_b * bevel_scale, 0.0, -dz_b * bevel_scale));
            albedo *= lerp(1.0, 0.58, puddle);
            float dry_r = roughness * (0.85 + 0.28 * ((float)((th >> 8u) & 255u) / 255.0));
            roughness = clamp(lerp(lerp(0.92, dry_r, seam), 0.06, puddle), 0.05, 0.98);
            metallic = lerp(metallic, 0.16, puddle);

            float r_dist = length(world_pos.xz);
            float ring = exp(-pow((r_dist - 8.4) * 7.0, 2.0)) + exp(-pow((r_dist - 15.6) * 6.0, 2.0));
            float3 ring_col = (inst.albedo_rough.g > inst.albedo_rough.r * 2.0) ? float3(0.18, 0.56, 0.48) : float3(0.56, 0.41, 0.20);
            albedo = lerp(albedo, ring_col, ring * 0.68);
            metallic = lerp(metallic, 0.86, ring * 0.68);
            roughness = lerp(roughness, 0.24, ring * 0.68);
            puddle_ssr = max(puddle_ssr, ring * 0.45);

            float hd = length(world_pos.xz - u.player_pos_aura.xz);
            float aura = exp(-pow((hd - u.player_pos_aura.w) * 5.2, 2.0));
            floor_emissive = aura * 1.15;
            floor_emit_col = float3(0.14, 0.80, 1.0);
        }
    } else if (mesh_id_f > 0.5 && mesh_id_f < 1.5) {
        float vein = sin(world_pos.y * 2.8 + sin(world_pos.x * 3.5 + world_pos.z * 3.5) * 1.4) * 0.5 + 0.5;
        float course = smoothstep(0.03, 0.09, abs(frac(world_pos.y * 0.85) - 0.5));
        albedo *= lerp(0.82, 1.06, vein) * lerp(0.66, 1.0, course);
        float base_grime = smoothstep(0.0, 1.65, world_pos.y);
        albedo *= lerp(0.56, 1.0, base_grime);
        roughness = lerp(0.88, roughness, base_grime);
    } else if (mesh_id_f > 2.5 && mesh_id_f < 3.5) {
        float visor_slit = smoothstep(1.66, 1.71, world_pos.y) * (1.0 - smoothstep(1.75, 1.80, world_pos.y));
        float chest_slit = smoothstep(1.15, 1.20, world_pos.y) * (1.0 - smoothstep(1.24, 1.29, world_pos.y));
        float front_face = pow(saturate(dot(N, float3(0.0, 0.18, 1.0)) * 0.65 + 0.35), 2.4);
        float accent = saturate(visor_slit * 1.15 + chest_slit * 0.65) * front_face;
        albedo = lerp(albedo * 0.68, float3(0.14, 0.92, 1.0), accent * 0.92);
        roughness = lerp(roughness, 0.10, accent);
        emissive = lerp(0.02, 3.6, accent);
    } else if (mesh_id_f > 3.5 && mesh_id_f < 4.5) {
        float edge = pow(1.0 - max(dot(N, V), 0.0), 1.85);
        float band = 1.0 - smoothstep(0.0, 0.24, abs(sin(world_pos.y * 5.2 + sin(surf_uv.x * 12.566) * 0.45)));
        float energy = saturate(band * 0.78 + edge * 0.58);
        albedo = lerp(float3(0.05, 0.17, 0.28), float3(0.16, 0.88, 1.0), energy);
        roughness = lerp(0.18, 0.07, energy);
        emissive = 0.35 + energy * 2.55;
    } else if (mesh_id_f > 5.5 && mesh_id_f < 6.5) {
        float chitin = smoothstep(0.22, 0.82, abs(sin(world_pos.y * 9.5 + surf_uv.x * 10.0)));
        albedo = lerp(float3(0.09, 0.035, 0.042), float3(0.30, 0.062, 0.072), chitin);
        roughness = lerp(0.26, 0.44, chitin);
        metallic = 0.24;
        emissive = (1.0 - chitin) * 0.16;
    } else if (mesh_id_f > 6.5 && mesh_id_f < 7.5) {
        float3 fp = world_pos * 2.65 + float3(0.0, u.camera_pos_time.w * 0.22, 0.0);
        float w1 = sin(fp.x + sin(fp.z * 1.45 + fp.y * 1.2)) + 0.45 * cos(fp.y * 1.85 - fp.z * 1.3);
        float w2 = cos(fp.z * 1.25 - sin(fp.x * 1.6 - fp.y * 1.1)) + 0.35 * sin(fp.x * 1.9 + fp.y * 1.4);
        float crack1 = 1.0 - smoothstep(0.0, 0.19, abs(w1));
        float crack2 = 1.0 - smoothstep(0.0, 0.14, abs(w2));
        float core_band = smoothstep(0.55, 1.20, world_pos.y) * (1.0 - smoothstep(1.22, 1.88, world_pos.y));
        float rim_f = pow(1.0 - max(dot(N, V), 0.0), 2.1);
        float magma_mask = saturate(max(crack1, crack2 * 0.80) * 0.88 + core_band * rim_f * 0.48);
        albedo = lerp(float3(0.095, 0.062, 0.058), float3(1.0, 0.36, 0.05), magma_mask);
        roughness = lerp(0.50, 0.16, magma_mask);
        metallic = lerp(0.36, 0.05, magma_mask);
        emissive = emissive * magma_mask * 0.68;
    } else if (mesh_id_f > 7.5 && mesh_id_f < 10.5) {
        float streak = sin(world_pos.x * 2.4 + world_pos.z * 2.4) * 0.5 + 0.5;
        float course = smoothstep(0.03, 0.08, abs(frac(world_pos.y * 0.72) - 0.5));
        float grime = smoothstep(0.0, 2.2, world_pos.y);
        albedo *= lerp(0.58, 1.02, grime) * lerp(0.84, 1.08, streak) * lerp(0.72, 1.0, course);
        roughness = clamp(lerp(0.90, roughness, grime), 0.25, 0.98);
    } else if (mesh_id_f > 10.5 && mesh_id_f < 11.5) {
        float bowl = smoothstep(1.05, 1.38, world_pos.y) * smoothstep(0.05, 0.45, N.y);
        float3 bowl_col = (inst.albedo_rough.g > inst.albedo_rough.r) ? float3(0.14, 0.96, 0.74) : float3(1.0, 0.40, 0.08);
        albedo = lerp(albedo, bowl_col, bowl);
        metallic = lerp(metallic, 0.04, bowl);
        roughness = lerp(roughness, 0.22, bowl);
        emissive = emissive + bowl * 4.8;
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
        uint gw, gh;
        gi_ao_tex.GetDimensions(gw, gh);
        int2 gpx = clamp(int2(tid.xy >> 1u), int2(0, 0), int2(max((int)gw, 1) - 1, max((int)gh, 1) - 1));
        float4 gi_ao = gi_ao_tex.Load(int3(gpx, 0));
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
            int2 rpx = clamp(int2(tid.xy >> 1u), int2(0, 0), int2(max((int)rw, 1) - 1, max((int)rh, 1) - 1));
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

    // 8. Combine Direct Sun PBR + GI/GTAO + RT/Procedural Specular IBL + Active MegaLights
    float combined_shadow = has_rt ? min(shadow_vis, lerp(1.0, saturate(rt_sr.a), 0.85)) : shadow_vis;
    float sun_ndl = max(dot(N, sunL), 0.0);
    float3 direct = (sun_ndl > 0.0 && combined_shadow > 1e-4)
        ? eval_nanite_ggx_pre(N, V, sunL, sun_ndl, albedo, F0, NdotV, a2, k_smith, metallic)
          * (u.sun_color_ambient.rgb * u.sun_dir_intensity.w * combined_shadow)
        : float3(0.0, 0.0, 0.0);
    float3 ambient = indirect_gi * albedo * (1.0 - metallic * 0.65) * gtao;
    float3 spec_ibl = eval_nanite_spec_ibl(N, V, F0, NdotV, roughness, sunL) * (0.38 + 0.62 * gtao);
    if (has_rt) {
        float rt_refl_str = unpack_rt_refl_strength(u.reserved0.w);
        float3 F_rt = F0 + (max(float3(1.0 - roughness, 1.0 - roughness, 1.0 - roughness), F0) - F0) * nanite_pow5(1.0 - NdotV);
        float smooth_rt = (1.0 - roughness) * (1.0 - roughness);
        float rt_blend = saturate(max(puddle_ssr * 0.92, smooth_rt) * rt_refl_str);
        float3 rt_spec = rt_sr.rgb * F_rt * (0.45 + 0.55 * gtao);
        spec_ibl = lerp(spec_ibl, rt_spec, rt_blend);
    }
    float fresnel_base = 1.0 - NdotV;
    float fresnel_rim = (fresnel_base * fresnel_base * fresnel_base) * (0.14 + metallic * 0.48);
    ambient += spec_ibl + lerp(u.sky_horizon_exp.rgb, float3(0.35, 0.55, 0.85), 0.4) * fresnel_rim * 0.36 * gtao;

    // Local point lights (early distance + normal cull before sqrt/GGX; bounded budget!)
    uint light_count = min((uint)u.viewport_counts.z, 1024u);
    float3 pt_total = float3(0.0, 0.0, 0.0);
    float heat = 0.0;
    uint max_eval = min(light_count, is_esports ? 4u : 12u);
    uint l_stride = max(1u, light_count / max(max_eval, 1u));
    float l_scale = (float)l_stride;
    for (uint li = 0u; li < light_count; li += l_stride) {
        PointLightGpu l = lights[li];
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

    float flash_rim = 0.10 + 0.90 * (fresnel_base * fresnel_base);
    float3 hdr = direct + ambient + pt_total
        + albedo * emissive
        + floor_emit_col * floor_emissive
        + float3(0.65, 0.92, 1.0) * (flash * flash_rim * 1.45);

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
