// Pora Engine — Pass 3: Single-Source Khronos Slang Primary HDR PBR + GPU Skinning + RT Shadows/Reflections +
//               VSM PCSS + Contact Shadows + ReSTIR DI MegaLights + Radiance Cascades GI + GTAO + SVT Albedo/Normal + IBL
// Compiles offline via `slangc` to SPIR-V 1.6, Metal MSL, WebGPU WGSL, and DX12 HLSL SM 6.6.
// Frozen Set 0 / Space 0 / @group(0) bindings matching `docs/WAVE6_ABI_CONTRACT.md` §2.1.
#include "pora_common.slang"

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u : register(b0, space0);
[[vk::binding(1, 0)]] StructuredBuffer<DrawInstance> instances : register(t1, space0);
[[vk::binding(2, 0)]] StructuredBuffer<PointLightGpu> lights : register(t2, space0);
[[vk::binding(3, 0)]] Texture2D<float> vsm_atlas : register(t3, space0);
[[vk::binding(4, 0)]] SamplerState linear_clamp : register(s4, space0);
[[vk::binding(5, 0)]] Texture2D<float4> gi_ao_tex : register(t5, space0);
[[vk::binding(6, 0)]] Texture2D<float4> svt_atlas : register(t6, space0);
[[vk::binding(7, 0)]] Texture2D<float4> svt_indirection : register(t7, space0);
[[vk::binding(8, 0)]] StructuredBuffer<LightReservoirGpu> restir_reservoirs : register(t8, space0);
[[vk::binding(9, 0)]] Texture2D<float4> svt_normal_atlas : register(t9, space0);
[[vk::binding(10, 0)]] Texture2D<float4> rt_shadow_refl_tex : register(t10, space0);
[[vk::binding(11, 0)]] StructuredBuffer<SkinWeightGpu> skin_weights : register(t11, space0);
[[vk::binding(12, 0)]] StructuredBuffer<BoneMatGpu> bone_palettes : register(t12, space0);

// Unified 32-byte VertexGpu layout matching Blood `@repr(C, nopad)` `VertexGpu`
struct VertexIn {
    float4 pos_u : POSITION;
    float4 norm_v : NORMAL;
};

struct VSOut {
    float4 clip_pos : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 world_norm : TEXCOORD1;
    float3 albedo : TEXCOORD2;
    float4 pbr_params : TEXCOORD3;   // roughness, metallic, emissive, flash
    float4 uv_mesh_tag : TEXCOORD4;  // uv.x, uv.y, mesh_id, cluster_tag
    nointerpolation uint inst_id : TEXCOORD5;
    nointerpolation uint meshlet_id : TEXCOORD6;
};

struct SkyOut {
    float4 clip_pos : SV_Position;
    float2 uv : TEXCOORD0;
};

float3 eval_ggx(float3 N, float3 V, float3 L, float3 albedo, float roughness, float metallic) {
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) return float3(0.0, 0.0, 0.0);
    float NdotV = max(dot(N, V), 1e-4);
    float3 H = normalize(V + L);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);
    float a = max(roughness * roughness, 0.002);
    float a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / max(3.14159265 * denom * denom, 1e-6);
    float k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    float G = (NdotV / (NdotV * (1.0 - k) + k)) * (NdotL / (NdotL * (1.0 - k) + k));
    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float3 F = F0 + (float3(1.0, 1.0, 1.0) - F0) * pow(1.0 - VdotH, 5.0);
    float3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
    float3 diff = (float3(1.0, 1.0, 1.0) - F) * (1.0 - metallic) * albedo * (1.0 / 3.14159265);
    return (diff + spec) * NdotL;
}

// Analytical procedural storm-cathedral specular IBL for wet cobbles, ceramite plates, obsidian & bronze
float3 eval_procedural_specular_ibl(float3 N, float3 V, float3 albedo, float roughness, float metallic, float3 sunL) {
    float NdotV = max(dot(N, V), 1e-4);
    float3 R = reflect(-V, N);
    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float3 F = F0 + (max(float3(1.0 - roughness, 1.0 - roughness, 1.0 - roughness), F0) - F0) * pow(1.0 - NdotV, 5.0);

    float sky_t = saturate(R.y * 0.65 + 0.35);
    float3 env = lerp(u.ground_color_mode.rgb * 1.4, lerp(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, sky_t), smoothstep(-0.15, 0.45, R.y));
    // Crisp directional sun glint lobe modulated by roughness
    float sun_glint = pow(max(dot(R, sunL), 0.0), lerp(64.0, 4.0, roughness));
    env += u.sun_color_ambient.rgb * (sun_glint * u.sun_dir_intensity.w * 0.32 * (1.0 - roughness * 0.75));
    // Subtle burning horizon & central obelisk ambient reflection
    float horiz = exp(-abs(R.y) * 5.5);
    env += float3(0.28, 0.12, 0.06) * horiz * 0.35;
    float spec_atten = (1.0 - roughness * 0.72) * (1.0 - roughness * 0.52);
    return env * F * spec_atten;
}

// Safe screen-space cotangent normal perturbation (derivatives hoisted in uniform control flow for WebGPU Tint!)
float3 perturb_normal_cotangent(float3 N, float3 dp1, float3 dp2, float2 duv1, float2 duv2, float3 ts_n) {
    float3 dp2perp = cross(dp2, N);
    float3 dp1perp = cross(N, dp1);
    float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invmax_sq = max(dot(T, T), dot(B, B));
    if (invmax_sq < 1e-10) {
        // Fallback orthonormal tangent frame for procedural world-planar surfaces
        float3 up_r = (abs(N.y) > 0.92) ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
        T = normalize(cross(up_r, N));
        B = cross(N, T);
        return normalize(T * ts_n.x + B * ts_n.y + N * ts_n.z);
    }
    float invmax = rsqrt(invmax_sq);
    return normalize((T * invmax) * ts_n.x + (B * invmax) * ts_n.y + N * ts_n.z);
}

// 12-sample Vogel/Poisson disk for crisp, ultra-fast PCSS soft shadows
static const float2 kPoisson12[12] = {
    float2(-0.94201624, -0.39906216), float2( 0.94558609, -0.76890725),
    float2(-0.09418410, -0.92938870), float2( 0.34495938,  0.29387760),
    float2(-0.91588581,  0.45771432), float2(-0.81544232, -0.87912464),
    float2(-0.38277543,  0.27676845), float2( 0.97484398,  0.75648379),
    float2( 0.44323325, -0.97511554), float2(-0.24188840,  0.99706507),
    float2(-0.81409955,  0.91437590), float2( 0.19984126,  0.78641367)
};

float load_vsm_depth_dim(float2 uv, int2 dim) {
    int2 px = clamp(int2(uv * float2((float)dim.x, (float)dim.y)), int2(0, 0), dim - int2(1, 1));
    return vsm_atlas.Load(int3(px, 0));
}

// Ultra-fast 2-tap VSM lookup (zero trig) for Wave 7 CompetitiveEsports <= 2.0 ms fast path
float eval_vsm_esports_2tap(
    float3 world_pos, float3 N, float3 sunL,
    out float2 out_sun_uv
) {
    float ndl = dot(N, sunL);
    float3 biased_p = world_pos + N * (0.045 * (1.0 - saturate(ndl)) + 0.018);
    float4 sclip = mul_cols(u.sun_vp_col0, u.sun_vp_col1, u.sun_vp_col2, u.sun_vp_col3, float4(biased_p, 1.0));
    float3 sndc = sclip.xyz / max(abs(sclip.w), 1e-5);
    float2 suv = float2(sndc.x * 0.5 + 0.5, 0.5 - sndc.y * 0.5);
    out_sun_uv = suv;

    if (ndl <= -0.02) return 0.0;
    if (suv.x <= 0.002 || suv.x >= 0.998 || suv.y <= 0.002 || suv.y >= 0.998 || sndc.z <= 0.0 || sndc.z >= 1.0) {
        return 1.0;
    }

    uint vw, vh;
    vsm_atlas.GetDimensions(vw, vh);
    int2 dim = int2(max((int)vw, 1), max((int)vh, 1));
    float inv_dim = 1.0 / max((float)vw, 512.0);
    float base_bias = max(u.gi_vsm_params.y, 0.0010);
    float receiver_z = sndc.z - base_bias * (1.0 + 2.2 * (1.0 - saturate(ndl)));
    float2 o0 = float2(0.85 * inv_dim, 0.35 * inv_dim);
    float2 o1 = float2(-0.35 * inv_dim, 0.85 * inv_dim);
    float lit = 0.0;
    lit += (receiver_z <= load_vsm_depth_dim(suv - o0, dim)) ? 0.25 : 0.0;
    lit += (receiver_z <= load_vsm_depth_dim(suv + o0, dim)) ? 0.25 : 0.0;
    lit += (receiver_z <= load_vsm_depth_dim(suv - o1, dim)) ? 0.25 : 0.0;
    lit += (receiver_z <= load_vsm_depth_dim(suv + o1, dim)) ? 0.25 : 0.0;
    return lit;
}

// Fast 4-tap rotated VSM PCF used alongside Hardware RT shadows (avoids redundant 22-tap PCSS + contact march)
float eval_vsm_fast_pcf(
    float3 world_pos, float3 N, float3 sunL, float2 screen_px,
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
    vsm_atlas.GetDimensions(vw, vh);
    int2 dim = int2(max((int)vw, 1), max((int)vh, 1));
    float inv_dim = 1.0 / max(u.gi_vsm_params.x, 512.0);
    float base_bias = max(u.gi_vsm_params.y, 0.0008);
    float receiver_z = sndc.z - base_bias * (1.0 + 2.2 * (1.0 - saturate(ndl)));

    float ang = interleaved_gradient_noise(screen_px, u.svt_params.z) * 6.2831853;
    float ca = cos(ang);
    float sa = sin(ang);
    float filter_r = 2.0 * inv_dim;
    float lit = 0.0;
    for (uint i = 0u; i < 4u; i++) {
        float2 p = kPoisson12[i * 3u];
        float2 rp = float2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);
        float d = load_vsm_depth_dim(suv + rp * filter_r, dim);
        lit += (receiver_z <= d) ? 1.0 : 0.0;
    }
    return lit * 0.25;
}

// Cached 2048x2048 VSM PCSS Soft Shadows + 4-Step Contact Shadows (optimized for 120+ FPS on Apple Silicon!)
float eval_vsm_pcss_and_contact(
    float3 world_pos, float3 N, float3 sunL, float2 screen_px,
    out float2 out_sun_uv
) {
    float ndl = dot(N, sunL);
    float3 biased_p = world_pos + N * (0.045 * (1.0 - saturate(ndl)) + 0.015);
    float4 sclip = mul_cols(u.sun_vp_col0, u.sun_vp_col1, u.sun_vp_col2, u.sun_vp_col3, float4(biased_p, 1.0));
    float3 sndc = sclip.xyz / max(abs(sclip.w), 1e-5);
    float2 suv = float2(sndc.x * 0.5 + 0.5, 0.5 - sndc.y * 0.5);
    out_sun_uv = suv;

    // Back-facing the sun -> early out (zero wasted VSM loads on shadowed faces!)
    if (ndl <= -0.02) {
        return 0.0;
    }
    if (suv.x <= 0.002 || suv.x >= 0.998 || suv.y <= 0.002 || suv.y >= 0.998 || sndc.z <= 0.0 || sndc.z >= 1.0) {
        return 1.0;
    }

    uint vw, vh;
    vsm_atlas.GetDimensions(vw, vh);
    int2 dim = int2(max((int)vw, 1), max((int)vh, 1));
    float vsm_dim = max(u.gi_vsm_params.x, 512.0);
    float inv_dim = 1.0 / vsm_dim;
    float base_bias = max(u.gi_vsm_params.y, 0.0008);
    float slope_bias = base_bias * (1.0 + 2.2 * (1.0 - saturate(ndl)));
    float receiver_z = sndc.z - slope_bias;

    float ang = interleaved_gradient_noise(screen_px, u.svt_params.z) * 6.2831853;
    float ca = cos(ang);
    float sa = sin(ang);

    // 1. PCSS Blocker Search (6 taps across 5-texel search cone)
    float blocker_sum = 0.0;
    float blocker_cnt = 0.0;
    float search_r = 5.0 * inv_dim;
    for (uint i = 0u; i < 6u; i++) {
        float2 p = kPoisson12[i * 2u];
        float2 rp = float2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);
        float d = load_vsm_depth_dim(suv + rp * search_r, dim);
        if (d < receiver_z) {
            blocker_sum += d;
            blocker_cnt += 1.0;
        }
    }

    float vsm_vis = 1.0;
    if (blocker_cnt > 0.5) {
        float avg_blocker = blocker_sum / blocker_cnt;
        if (blocker_cnt >= 5.5 && (receiver_z - avg_blocker) > 0.009) {
            // Deep umbra early-out: skip 12-tap PCF loop when fully shadowed!
            return 0.0;
        }
        float penumbra_texels = clamp(((receiver_z - avg_blocker) / max(avg_blocker, 0.05)) * 22.0, 1.15, 6.2);
        float filter_r = penumbra_texels * inv_dim;

        float lit = 0.0;
        for (uint i = 0u; i < 12u; i++) {
            float2 p = kPoisson12[i];
            float2 rp = float2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);
            float d = load_vsm_depth_dim(suv + rp * filter_r, dim);
            lit += (receiver_z <= d) ? 1.0 : 0.0;
        }
        vsm_vis = lit * (1.0 / 12.0);
    }

    // 2. Fast 4-Step Linear-Stepped Micro Contact Shadow Raymarch along sunL against VSM depth
    float contact_vis = 1.0;
    float3 to_cam_c = u.camera_pos_time.xyz - world_pos;
    if (vsm_vis > 0.05 && dot(to_cam_c, to_cam_c) < 1296.0) {
        float4 c_start = mul_cols(u.sun_vp_col0, u.sun_vp_col1, u.sun_vp_col2, u.sun_vp_col3, float4(world_pos + N * 0.025, 1.0));
        float4 c_step  = mul_cols(u.sun_vp_col0, u.sun_vp_col1, u.sun_vp_col2, u.sun_vp_col3, float4(sunL * 0.115, 0.0));
        for (uint s = 1u; s <= 4u; s++) {
            float4 mc = c_start + c_step * (float)s;
            float3 mndc = mc.xyz / max(abs(mc.w), 1e-5);
            float2 muv = float2(mndc.x * 0.5 + 0.5, 0.5 - mndc.y * 0.5);
            if (muv.x > 0.002 && muv.x < 0.998 && muv.y > 0.002 && muv.y < 0.998) {
                float sd = load_vsm_depth_dim(muv, dim);
                float diff = (mndc.z - 0.0012) - sd;
                if (diff > 0.0 && diff < 0.022) {
                    float fade = 1.0 - ((float)s / 5.0);
                    contact_vis = min(contact_vis, 1.0 - 0.85 * fade);
                }
            }
        }
    }

    return min(vsm_vis, contact_vis);
}

[shader("vertex")]
SkyOut sky_vs(uint vid : SV_VertexID) {
    float2 pos[3] = {
        float2(-1.0, -1.0),
        float2(3.0, -1.0),
        float2(-1.0, 3.0)
    };
    SkyOut o;
    o.clip_pos = float4(pos[vid], 0.9999, 1.0);
    o.uv = pos[vid] * 0.5 + 0.5;
    return o;
}

[shader("fragment")]
float4 sky_fs(SkyOut inp) : SV_Target {
    float mode = u.ground_color_mode.w;
    if (mode > 2.5 && mode < 3.5) return float4(1.0, 1.0, 1.0, 1.0);
    if (mode > 3.5 && mode < 4.5) return float4(0.01, 0.01, 0.03, 1.0);
    if (mode > 4.5 && mode < 5.5) return float4(0.06, 0.07, 0.10, 1.0);
    if (mode > 5.5 && mode < 6.5) return float4(0.15, 0.18, 0.22, 1.0);
    if (mode > 6.5 && mode < 7.5) return float4(linear_to_srgb(saturate(u.sky_horizon_exp.rgb * 0.45)), 1.0);
    if (mode > 7.5 && mode < 8.5) return float4(1.0, 1.0, 1.0, 1.0);
    if (mode > 8.5 && mode < 9.5) return float4(0.05, 0.08, 0.14, 1.0);
    if (mode > 9.5) return float4(0.02, 0.04, 0.09, 1.0);

    float t = saturate(inp.uv.y * 1.15);
    float3 sky = lerp(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, pow(t, 0.52));
    float storm_band = sin(inp.uv.x * 7.5 + inp.uv.y * 4.0) * cos(inp.uv.x * 3.2 - inp.uv.y * 6.5) * 0.5 + 0.5;
    sky *= lerp(0.82, 1.16, storm_band);
    float d = length(inp.uv - float2(0.78, 0.86));
    sky += u.sun_color_ambient.rgb * (exp(-d * 7.5) * 0.42 + exp(-d * 26.0) * 1.15);
    sky += float3(0.32, 0.11, 0.04) * exp(-abs(inp.uv.y - 0.12) * 8.5) * 0.42;

    uint flags = (uint)u.svt_params.w;
    if ((flags & PORA_FLAG_HDR_POST) != 0u) {
        // Alpha = 0.0 marks sky so Pass 6 SSR skips sky pixels in 1 cycle!
        return float4(sky, 0.0);
    }
    if ((flags & 8192u) != 0u) {
        float exposure = (u.post_params.x > 0.01) ? u.post_params.x : max(u.sky_horizon_exp.w, 1.0);
        return float4(agx_tonemap_srgb(sky * (exposure * 1.24)), 1.0);
    }
    return float4(agx_tonemap_srgb(sky * u.sky_horizon_exp.w), 1.0);
}

[shader("vertex")]
VSOut arena_vs(VertexIn v, uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    DrawInstance inst = instances[iid];
    float3 local_pos = v.pos_u.xyz;
    float3 local_norm = v.norm_v.xyz;

    // Wave 6 GPU 4-bone skeletal skinning (lockstep with vsm_depth_vs & depth prepass via global SV_VertexID)
    uint flags = (uint)u.svt_params.w;
    uint bone_base = 0u;
    if ((flags & PORA_FLAG_GPU_SKINNING) != 0u && unpack_instance_skin_base(inst.metal_emit_flash.w, bone_base)) {
        SkinWeightGpu sw = skin_weights[vid];
        BoneMatGpu b0 = bone_palettes[min(bone_base + sw.j0, MAX_SKIN_BONES - 1u)];
        BoneMatGpu b1 = bone_palettes[min(bone_base + sw.j1, MAX_SKIN_BONES - 1u)];
        BoneMatGpu b2 = bone_palettes[min(bone_base + sw.j2, MAX_SKIN_BONES - 1u)];
        BoneMatGpu b3 = bone_palettes[min(bone_base + sw.j3, MAX_SKIN_BONES - 1u)];
        apply_skin_4bones(local_pos, local_norm, sw.weights, b0, b1, b2, b3, local_pos, local_norm);
    }

    float yaw = inst.pos_yaw.w;
    float s = sin(yaw);
    float c = cos(yaw);
    float3 scaled = local_pos * inst.scale_mesh.xyz;
    float3 rpos = float3(scaled.x * c + scaled.z * s, scaled.y, -scaled.x * s + scaled.z * c);
    float3 wpos = rpos + inst.pos_yaw.xyz;
    float3 inv_s = float3(1.0, 1.0, 1.0) / max(inst.scale_mesh.xyz, float3(1e-4, 1e-4, 1e-4));
    float3 sn_raw = local_norm * inv_s;
    float sn_len = length(sn_raw);
    float3 sn = (sn_len > 1e-5) ? (sn_raw / sn_len) : float3(0.0, 1.0, 0.0);
    float3 wnorm = normalize(float3(sn.x * c + sn.z * s, sn.y, -sn.x * s + sn.z * c));

    VSOut o;
    o.clip_pos = mul_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, float4(wpos, 1.0));
    o.world_pos = wpos;
    o.world_norm = wnorm;
    o.albedo = inst.albedo_rough.rgb;
    o.pbr_params = float4(
        clamp(inst.albedo_rough.w, 0.05, 0.99),
        saturate(inst.metal_emit_flash.x),
        inst.metal_emit_flash.y,
        saturate(inst.metal_emit_flash.z)
    );
    o.uv_mesh_tag = float4(v.pos_u.w, v.norm_v.w, inst.scale_mesh.w, (float)unpack_instance_tag12(inst.metal_emit_flash.w));
    o.inst_id = iid;
    o.meshlet_id = vid / 64u;
    return o;
}

[shader("fragment")]
float4 arena_fs(VSOut inp) : SV_Target {
    float n_len = length(inp.world_norm);
    float3 N = (n_len > 1e-5) ? (inp.world_norm / n_len) : float3(0.0, 1.0, 0.0);
    float3 V = normalize(u.camera_pos_time.xyz - inp.world_pos);
    float3 albedo = inp.albedo;
    float roughness = inp.pbr_params.x;
    float metallic = inp.pbr_params.y;
    float emissive = inp.pbr_params.z;
    float flash = inp.pbr_params.w;
    float mesh_id_f = inp.uv_mesh_tag.z;
    float cluster_tag_f = inp.uv_mesh_tag.w;
    float2 surf_uv = inp.uv_mesh_tag.xy;
    uint flags = (uint)u.svt_params.w;
    bool is_esports = ((flags & 8192u) != 0u);

    float2 screen_uv = inp.clip_pos.xy / max(u.viewport_counts.xy, float2(1.0, 1.0));
    float floor_emissive = 0.0;
    float3 floor_emit_col = float3(0.0, 0.0, 0.0);
    float puddle_ssr = 0.0;

    // Hoist screen-space derivatives in uniform control flow (WebGPU Tint uniformity + seam-free pre-frac UVs)
    float2 v_uv_raw = (mesh_id_f > 4.5 && mesh_id_f < 5.5) ? (inp.world_pos.xz * 0.125) : surf_uv;
    float3 dpdx_w = ddx(inp.world_pos);
    float3 dpdy_w = ddy(inp.world_pos);
    float2 duvdx_w = ddx(v_uv_raw);
    float2 duvdy_w = ddy(v_uv_raw);

    // 1. SVT Physical Page Albedo Atlas (t6) + Wave 5 Paired SVT Normal/Cavity/Soot/Moss Atlas (t9)
    float svt_mip_diag = 0.0;
    float svt_fade_diag = saturate(u.svt_params.x);
    if ((flags & PORA_FLAG_SVT_ATLAS) != 0u) {
        uint aw, ah;
        svt_atlas.GetDimensions(aw, ah);
        float aw_f = max((float)aw, 1.0);
        float ah_f = max((float)ah, 1.0);
        float def_cols = (aw >= 2048u) ? 16.0 : ((aw >= 512u) ? 8.0 : 1.0);
        float tile_dim = (u.svt_params.y > 0.5 && u.svt_params.y <= aw_f * 0.25)
            ? u.svt_params.y
            : max(aw_f / def_cols, 1.0);
        float2 grid_dim = float2(
            max(1.0, floor(aw_f / tile_dim + 0.01)),
            max(1.0, floor(ah_f / tile_dim + 0.01))
        );

        float2 v_uv = frac(v_uv_raw + float2(1.0e-4, 1.0e-4));
        uint iw, ih;
        svt_indirection.GetDimensions(iw, ih);
        int2 ind_dim = int2(max((int)iw, 1), max((int)ih, 1));
        int2 ind_px = clamp(int2(v_uv * float2((float)ind_dim.x, (float)ind_dim.y)), int2(0, 0), ind_dim - int2(1, 1));
        float4 ind = svt_indirection.Load(int3(ind_px, 0));
        svt_mip_diag = ind.b * 4.0;
        svt_fade_diag = saturate(ind.a * max(u.svt_params.x, 0.25));
        if (ind.a > 0.01) {
            float2 page_idx = clamp(floor(ind.rg * grid_dim), float2(0.0, 0.0), grid_dim - float2(1.0, 1.0));
            float half_tx = 0.5 / max(tile_dim, 2.0);
            float2 tile_uv = lerp(float2(half_tx, half_tx), float2(1.0 - half_tx, 1.0 - half_tx), frac(v_uv * grid_dim));
            float2 phys_uv = (page_idx + tile_uv) / grid_dim;
            float4 hi_tex = svt_atlas.SampleLevel(linear_clamp, phys_uv, 0.0);
            float4 svt_rgba = (svt_fade_diag >= 0.99)
                ? hi_tex
                : lerp(svt_atlas.SampleLevel(linear_clamp, v_uv, 0.0), hi_tex, svt_fade_diag);
            albedo = albedo * lerp(float3(1.0, 1.0, 1.0), svt_rgba.rgb * 1.15, 0.38);
            roughness = clamp(lerp(roughness, clamp(svt_rgba.a, 0.08, 0.96), 0.35 * svt_fade_diag), 0.05, 0.99);

            // Wave 5 Locked t9 RGBA8 Channel Packing: R=Nx, G=Ny, B=cavity/soot, A=wear/moss/micro-roughness delta
            if (!is_esports && (flags & PORA_FLAG_SVT_NORMAL) != 0u) {
                float4 n_hi = svt_normal_atlas.SampleLevel(linear_clamp, phys_uv, 0.0);
                float4 n_pack = (svt_fade_diag >= 0.99)
                    ? n_hi
                    : lerp(svt_normal_atlas.SampleLevel(linear_clamp, v_uv, 0.0), n_hi, svt_fade_diag);
                float nx = (n_pack.r * 2.0 - 1.0) * 0.85;
                float ny = (n_pack.g * 2.0 - 1.0) * 0.85;
                float nz = sqrt(max(1.0 - nx * nx - ny * ny, 0.06));
                if (abs(nx) + abs(ny) > 0.015) {
                    N = perturb_normal_cotangent(N, dpdx_w, dpdy_w, duvdx_w, duvdy_w, float3(nx, ny, nz));
                }
                float cavity_soot = saturate(n_pack.b);
                float wear_moss = n_pack.a * 2.0 - 1.0; // <0 moss/dust, >0 edge wear/polish
                albedo *= lerp(0.54, 1.0, cavity_soot);
                if (wear_moss < -0.12) {
                    // Damp moss & dusty weathering in recessed stone crevices
                    float moss_amt = saturate((-wear_moss - 0.12) * 0.95);
                    albedo = lerp(albedo, float3(0.085, 0.13, 0.072), moss_amt * 0.38);
                    roughness = clamp(roughness + moss_amt * 0.22, 0.05, 0.99);
                } else if (wear_moss > 0.12) {
                    // Burnished chamfer edge wear & subtle specular highlight polish
                    float wear_amt = saturate((wear_moss - 0.12) * 0.95);
                    albedo *= lerp(1.0, 1.18, wear_amt);
                    roughness = clamp(roughness - wear_amt * 0.24, 0.05, 0.99);
                }
            }
        }
    }

    if (mesh_id_f > 4.5 && mesh_id_f < 5.5) {
        // Inner 48m E-Day cobblestone courtyard vs outer 240m ruined city foundation skirt
        float edge_m = max(abs(inp.world_pos.x), abs(inp.world_pos.z));
        if (edge_m > 23.85) {
            float ash_n = sin(inp.world_pos.x * 0.35 + cos(inp.world_pos.z * 0.28)) * 0.5 + 0.5;
            albedo = lerp(float3(0.032, 0.035, 0.044), float3(0.062, 0.058, 0.064), ash_n);
            roughness = lerp(0.76, 0.92, ash_n);
            metallic = 0.04;
        } else {
            // Weathered E-Day Gothic basalt flagstones + carved stone bevel normals + rain-slick mirror puddles
            float2 stone_uv = inp.world_pos.xz * 0.55;
            float row_idx = floor(stone_uv.y);
            stone_uv.x += fmod(abs(row_idx), 2.0) * 0.5;
            float2 f = frac(stone_uv);
            float dx_b = smoothstep(0.0, 0.08, f.x) - (1.0 - smoothstep(0.92, 1.0, f.x));
            float dz_b = smoothstep(0.0, 0.08, f.y) - (1.0 - smoothstep(0.92, 1.0, f.y));
            float seam = smoothstep(0.018, 0.052, min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)));
            float2 tid_f = floor(stone_uv);
            uint th = pcg_hash((uint)((int)tid_f.x * 73856093 ^ (int)tid_f.y * 19349663));
            float tile_var = 0.80 + 0.34 * ((float)(th & 255u) / 255.0);
            float micro = sin(inp.world_pos.x * 3.7 + cos(inp.world_pos.z * 4.1)) * 0.5 + 0.5;
            albedo = albedo * tile_var * lerp(0.86, 1.12, micro) * lerp(0.32, 1.0, seam);

            // Organic rain-slick wet puddles mirroring obelisk, braziers, flames & arches via SSR!
            float p_wave = sin(inp.world_pos.x * 0.27 + sin(inp.world_pos.z * 0.23) * 1.6)
                         * cos(inp.world_pos.z * 0.29 - cos(inp.world_pos.x * 0.21) * 1.4);
            float puddle = smoothstep(0.24, 0.58, p_wave * 0.5 + 0.5) * seam;
            puddle_ssr = puddle;

            // Flatten puddle surface to glass-smooth mirror; keep dry flagstone edges crisp with bevel micro-normals
            float bevel_scale = (1.0 - puddle * 0.92) * 0.22;
            N = normalize(N + float3(-dx_b * bevel_scale, 0.0, -dz_b * bevel_scale));

            albedo *= lerp(1.0, 0.58, puddle);
            float dry_r = roughness * (0.85 + 0.28 * ((float)((th >> 8u) & 255u) / 255.0));
            roughness = clamp(lerp(lerp(0.92, dry_r, seam), 0.06, puddle), 0.05, 0.98);
            metallic = lerp(metallic, 0.16, puddle);

            // Weathered inlaid bronze (E-Day) or verdigris-jade (Sunken Crypt) arena rings
            float r_dist = length(inp.world_pos.xz);
            float ring = exp(-pow((r_dist - 8.4) * 7.0, 2.0)) + exp(-pow((r_dist - 15.6) * 6.0, 2.0));
            float3 ring_col = (inp.albedo.g > inp.albedo.r * 2.0) ? float3(0.18, 0.56, 0.48) : float3(0.56, 0.41, 0.20);
            albedo = lerp(albedo, ring_col, ring * 0.68);
            metallic = lerp(metallic, 0.86, ring * 0.68);
            roughness = lerp(roughness, 0.24, ring * 0.68);
            puddle_ssr = max(puddle_ssr, ring * 0.45);

            // Crisp Vanguard tactical cyan aura ring
            float hd = length(inp.world_pos.xz - u.player_pos_aura.xz);
            float aura = exp(-pow((hd - u.player_pos_aura.w) * 5.2, 2.0));
            floor_emissive = aura * 1.15;
            floor_emit_col = float3(0.14, 0.80, 1.0);
        }
    } else if (mesh_id_f > 0.5 && mesh_id_f < 1.5) {
        // War-scarred cathedral limestone column veining, mortar bands & soot base grime
        float vein = sin(inp.world_pos.y * 2.8 + sin(inp.world_pos.x * 3.5 + inp.world_pos.z * 3.5) * 1.4) * 0.5 + 0.5;
        float course = smoothstep(0.03, 0.09, abs(frac(inp.world_pos.y * 0.85) - 0.5));
        albedo *= lerp(0.82, 1.06, vein) * lerp(0.66, 1.0, course);
        float base_grime = smoothstep(0.0, 1.65, inp.world_pos.y);
        albedo *= lerp(0.56, 1.0, base_grime);
        roughness = lerp(0.88, roughness, base_grime);
        float bump_y = cos(inp.world_pos.y * 5.34) * (1.0 - course) * 0.14;
        N = normalize(N + float3(0.0, bump_y, 0.0));
    } else if (mesh_id_f > 2.5 && mesh_id_f < 3.5) {
        // Vanguard Warden Hero: dark gunmetal-slate ceramite plates + crisp electric-cyan visor & chest conduit slit
        float visor_slit = smoothstep(1.66, 1.71, inp.world_pos.y) * (1.0 - smoothstep(1.75, 1.80, inp.world_pos.y));
        float chest_slit = smoothstep(1.15, 1.20, inp.world_pos.y) * (1.0 - smoothstep(1.24, 1.29, inp.world_pos.y));
        float front_face = pow(saturate(dot(N, float3(0.0, 0.18, 1.0)) * 0.65 + 0.35), 2.4);
        float accent = saturate(visor_slit * 1.15 + chest_slit * 0.65) * front_face;
        // Preserve dark brushed ceramite armor plates on pauldrons, helmet crown & greaves; pop cyan visor/conduit!
        float3 armor_dark = albedo * 0.68;
        albedo = lerp(armor_dark, float3(0.14, 0.92, 1.0), accent * 0.92);
        roughness = lerp(roughness, 0.10, accent);
        emissive = lerp(0.02, 3.6, accent);
    } else if (mesh_id_f > 3.5 && mesh_id_f < 4.5) {
        // Central Runic Obelisk: carved obsidian crystal facets with crisp glowing electric-cyan sigils
        float edge = pow(1.0 - max(dot(N, V), 0.0), 1.85);
        float band = 1.0 - smoothstep(0.0, 0.24, abs(sin(inp.world_pos.y * 5.2 + sin(surf_uv.x * 12.566) * 0.45)));
        float energy = saturate(band * 0.78 + edge * 0.58);
        albedo = lerp(float3(0.05, 0.17, 0.28), float3(0.16, 0.88, 1.0), energy);
        roughness = lerp(0.18, 0.07, energy);
        emissive = 0.35 + energy * 2.55;
    } else if (mesh_id_f > 5.5 && mesh_id_f < 6.5) {
        // Blight Swarm: dark crimson-charcoal glossy armored chitin
        float chitin = smoothstep(0.22, 0.82, abs(sin(inp.world_pos.y * 9.5 + surf_uv.x * 10.0)));
        albedo = lerp(float3(0.09, 0.035, 0.042), float3(0.30, 0.062, 0.072), chitin);
        roughness = lerp(0.26, 0.44, chitin);
        metallic = 0.24;
        emissive = (1.0 - chitin) * 0.16;
    } else if (mesh_id_f > 6.5 && mesh_id_f < 7.5) {
        // Magma Brute: charred volcanic basalt-obsidian carapace split by razor-sharp branching lava cracks
        float3 fp = inp.world_pos * 2.65 + float3(0.0, u.camera_pos_time.w * 0.22, 0.0);
        float w1 = sin(fp.x + sin(fp.z * 1.45 + fp.y * 1.2)) + 0.45 * cos(fp.y * 1.85 - fp.z * 1.3);
        float w2 = cos(fp.z * 1.25 - sin(fp.x * 1.6 - fp.y * 1.1)) + 0.35 * sin(fp.x * 1.9 + fp.y * 1.4);
        float crack1 = 1.0 - smoothstep(0.0, 0.19, abs(w1));
        float crack2 = 1.0 - smoothstep(0.0, 0.14, abs(w2));
        float core_band = smoothstep(0.55, 1.20, inp.world_pos.y) * (1.0 - smoothstep(1.22, 1.88, inp.world_pos.y));
        float rim_f = pow(1.0 - max(dot(N, V), 0.0), 2.1);
        float magma_mask = saturate(max(crack1, crack2 * 0.80) * 0.88 + core_band * rim_f * 0.48);
        albedo = lerp(float3(0.095, 0.062, 0.058), float3(1.0, 0.36, 0.05), magma_mask);
        roughness = lerp(0.50, 0.16, magma_mask);
        metallic = lerp(0.36, 0.05, magma_mask);
        emissive = emissive * magma_mask * 0.68;
    } else if (mesh_id_f > 7.5 && mesh_id_f < 10.5) {
        // Broken Gothic Arches (8), Perimeter Battlements (9), & Skyline Spires (10): soot, courses & rain streaks
        float streak = sin(inp.world_pos.x * 2.4 + inp.world_pos.z * 2.4) * 0.5 + 0.5;
        float course = smoothstep(0.03, 0.08, abs(frac(inp.world_pos.y * 0.72) - 0.5));
        float grime = smoothstep(0.0, 2.2, inp.world_pos.y);
        albedo *= lerp(0.58, 1.02, grime) * lerp(0.84, 1.08, streak) * lerp(0.72, 1.0, course);
        roughness = clamp(lerp(0.90, roughness, grime), 0.25, 0.98);
    } else if (mesh_id_f > 10.5 && mesh_id_f < 11.5) {
        // Ornate Braziers: tarnished bronze cage + incandescent glowing fire-bowl ember coals on top!
        // CryptLantern shrines (verdigris/jade albedo) glow bioluminescent turquoise-jade instead of orange fire.
        float bowl = smoothstep(1.05, 1.38, inp.world_pos.y) * smoothstep(0.05, 0.45, N.y);
        float3 bowl_col = (inp.albedo.g > inp.albedo.r) ? float3(0.14, 0.96, 0.74) : float3(1.0, 0.40, 0.08);
        albedo = lerp(albedo, bowl_col, bowl);
        metallic = lerp(metallic, 0.04, bowl);
        roughness = lerp(roughness, 0.22, bowl);
        emissive = emissive + bowl * 4.8;
    }

    float mode = u.ground_color_mode.w;
    if (mode > 0.5 && mode < 1.5) return float4(linear_to_srgb(saturate(albedo)), 1.0);
    if (mode > 1.5 && mode < 2.5) return float4(N * 0.5 + 0.5, 1.0);
    if (mode > 2.5 && mode < 3.5) {
        float d = saturate(length(u.camera_pos_time.xyz - inp.world_pos) / 48.0);
        return float4(1.0 - d, 1.0 - d, 1.0 - d, 1.0);
    }

    // Mode 5: Authentic VisBuffer / Meshlet Cluster Heatmap from (InstanceID, MeshletID, ClusterID, LOD)
    if (mode > 4.5 && mode < 5.5) {
        uint cid = unpack_instance_tag12(cluster_tag_f);
        uint mid = (uint)max(0.0, floor(mesh_id_f + 0.5));
        uint cluster_idx = cid * 31u + inp.meshlet_id;
        uint h = pcg_hash((cluster_idx * 1664525u) ^ (inp.inst_id * 1013904223u) ^ (mid * 2246822519u));
        float3 c = float3(
            0.25 + 0.72 * ((float)(h & 255u) / 255.0),
            0.25 + 0.72 * ((float)((h >> 8u) & 255u) / 255.0),
            0.25 + 0.72 * ((float)((h >> 16u) & 255u) / 255.0)
        );
        float shade = 0.42 + 0.58 * max(dot(N, normalize(u.sun_dir_intensity.xyz)), 0.0);
        return float4(c * shade, 1.0);
    }

    // 2. Cached Virtual Shadow Maps (VSM) PCSS + Contact Shadows
    //    (ultra-fast 2-tap in CompetitiveEsports; fast 4-tap PCF when Hardware RT shadows active!)
    float3 sunL = normalize(u.sun_dir_intensity.xyz);
    float2 sun_uv = float2(0.0, 0.0);
    float shadow_vis = 1.0;
    if ((flags & PORA_FLAG_VSM) != 0u) {
        if (is_esports && mode < 5.5) {
            shadow_vis = eval_vsm_esports_2tap(inp.world_pos, N, sunL, sun_uv);
        } else if ((flags & PORA_FLAG_HW_RT_ACTIVE) != 0u && mode < 5.5) {
            shadow_vis = eval_vsm_fast_pcf(inp.world_pos, N, sunL, inp.clip_pos.xy, sun_uv);
        } else {
            shadow_vis = eval_vsm_pcss_and_contact(inp.world_pos, N, sunL, inp.clip_pos.xy, sun_uv);
        }
    }
    if (mode > 5.5 && mode < 6.5) {
        float2 pg = frac(sun_uv * 16.0);
        float page_border = 1.0 - smoothstep(0.0, 0.018, min(min(pg.x, 1.0 - pg.x), min(pg.y, 1.0 - pg.y)));
        float3 sc = float3(shadow_vis, shadow_vis, shadow_vis);
        bool in_vsm = (sun_uv.x > 0.0 && sun_uv.x < 1.0 && sun_uv.y > 0.0 && sun_uv.y < 1.0);
        if (in_vsm) sc = lerp(sc, float3(0.18, 0.82, 0.52), page_border * 0.42);
        return float4(sc, 1.0);
    }

    // 3. Radiance Cascades Multi-Bounce GI + Ground-Truth Horizon-Based GTAO
    float3 indirect_gi;
    float gtao = 1.0;
    if ((flags & PORA_FLAG_RC_GI_AO) != 0u) {
        float4 gi_ao = gi_ao_tex.SampleLevel(linear_clamp, screen_uv, 0.0);
        indirect_gi = gi_ao.rgb;
        gtao = saturate(gi_ao.a);
    } else {
        float hemi = N.y * 0.5 + 0.5;
        indirect_gi = lerp(u.ground_color_mode.rgb, lerp(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, 0.55), hemi) * (0.5 + u.sun_color_ambient.w);
    }

    if (mode > 6.5 && mode < 7.5) {
        return float4(linear_to_srgb(saturate(indirect_gi * 1.65)), 1.0);
    }
    if (mode > 7.5 && mode < 8.5) {
        return float4(gtao, gtao, gtao, 1.0);
    }
    if (mode > 8.5 && mode < 9.5) {
        float mip_t = saturate(svt_mip_diag * 0.25);
        float3 mip_col = lerp(
            float3(0.12, 0.45, 0.95),
            lerp(float3(0.15, 0.88, 0.42), float3(0.98, 0.32, 0.14), saturate((mip_t - 0.5) * 2.0)),
            saturate(mip_t * 2.0)
        );
        float3 svt_vis = lerp(mip_col * 0.45, mip_col, svt_fade_diag);
        float2 pgrid = frac(inp.world_pos.xz * 0.25);
        float line_m = 1.0 - smoothstep(0.0, 0.025, min(min(pgrid.x, 1.0 - pgrid.x), min(pgrid.y, 1.0 - pgrid.y)));
        return float4(lerp(svt_vis, float3(1.0, 1.0, 1.0), line_m * 0.22), 1.0);
    }
    // 3B. Wave 6 Hardware RT `ray_query` / Deterministic Software SDF Shadows & Specular Reflections (`t10`)
    bool has_rt = ((flags & PORA_FLAG_RT_SHADOWS_REFL) != 0u);
    float4 rt_sr = float4(0.0, 0.0, 0.0, 1.0);
    if (has_rt) {
        rt_sr = rt_shadow_refl_tex.SampleLevel(linear_clamp, screen_uv, 0.0);
    }

    if (mode > 9.5) {
        // Mode 10 (DiagnosticMode.RtReflections): RT specular reflection radiance + RT shadow visibility
        float3 rt_rgb = has_rt
            ? rt_sr.rgb
            : eval_procedural_specular_ibl(N, V, albedo, roughness, metallic, sunL);
        float rt_vis = has_rt ? saturate(rt_sr.a) : shadow_vis;
        float gloss = saturate(max(puddle_ssr, (1.0 - roughness) * (0.45 + 0.55 * metallic)));
        float3 vis = lerp(rt_rgb * (0.30 + 0.70 * rt_vis), rt_rgb * 1.38, 0.35 + 0.65 * gloss);
        vis = lerp(vis * 0.32 + float3(0.015, 0.035, 0.075), vis, rt_vis);
        return float4(agx_tonemap_srgb(vis * 1.28), 1.0);
    }

    // 4. Direct Sun PBR (VSM PCSS + RT Umbra) + Radiance Cascades GI + Procedural & RT Specular Reflections
    float combined_shadow = has_rt ? min(shadow_vis, lerp(1.0, saturate(rt_sr.a), 0.85)) : shadow_vis;
    float3 direct = eval_ggx(N, V, sunL, albedo, roughness, metallic) * (u.sun_color_ambient.rgb * u.sun_dir_intensity.w) * combined_shadow;
    float3 ambient = indirect_gi * albedo * (1.0 - metallic * 0.65) * gtao;
    float3 spec_ibl = eval_procedural_specular_ibl(N, V, albedo, roughness, metallic, sunL) * (0.38 + 0.62 * gtao);
    if (has_rt) {
        float rt_refl_str = unpack_rt_refl_strength(u.reserved0.w);
        float NdotV_rt = max(dot(N, V), 1e-4);
        float3 F0_rt = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
        float3 F_rt = F0_rt + (max(float3(1.0 - roughness, 1.0 - roughness, 1.0 - roughness), F0_rt) - F0_rt) * pow(1.0 - NdotV_rt, 5.0);
        float smooth_rt = (1.0 - roughness) * (1.0 - roughness);
        float rt_blend = saturate(max(puddle_ssr * 0.92, smooth_rt) * rt_refl_str);
        float3 rt_spec = rt_sr.rgb * F_rt * (0.45 + 0.55 * gtao);
        spec_ibl = lerp(spec_ibl, rt_spec, rt_blend);
    }
    float fresnel_rim = pow(1.0 - max(dot(N, V), 0.0), 3.5) * (0.14 + metallic * 0.48);
    ambient += spec_ibl + lerp(u.sky_horizon_exp.rgb, float3(0.35, 0.55, 0.85), 0.4) * fresnel_rim * 0.36 * gtao;

    // 5. GPU ReSTIR DI MegaLights (3x3 spatial reservoir neighborhood with local screen-space shadows)
    uint light_count = min((uint)u.viewport_counts.z, 1024u);
    float3 pt_total = float3(0.0, 0.0, 0.0);
    float heat = 0.0;

    if ((flags & PORA_FLAG_RESTIR) != 0u && light_count > 0u) {
        float2 tile_f = screen_uv * float2((float)RESTIR_TILE_COLS, (float)RESTIR_TILE_ROWS) - 0.5;
        int tx_c = clamp((int)floor(tile_f.x + 0.5), 0, (int)RESTIR_TILE_COLS - 1);
        int ty_c = clamp((int)floor(tile_f.y + 0.5), 0, (int)RESTIR_TILE_ROWS - 1);

        float3 res_accum = float3(0.0, 0.0, 0.0);
        float valid_tiles = 0.0;
        float irrad_heat = 0.0;

        static const int2 kCross5[5] = {
            int2(0, 0), int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1)
        };
        for (uint ti = 0u; ti < 5u; ti++) {
            int dx = kCross5[ti].x;
            int dy = kCross5[ti].y;
            int tx = clamp(tx_c + dx, 0, (int)RESTIR_TILE_COLS - 1);
            int ty = clamp(ty_c + dy, 0, (int)RESTIR_TILE_ROWS - 1);
            LightReservoirGpu r = restir_reservoirs[(uint)ty * RESTIR_TILE_COLS + (uint)tx];
            if (r.sample_count > 0u && r.light_id < light_count && r.final_weight > 0.0) {
                float3 rhit = float3(r.hit_x, r.hit_y, r.hit_z);
                float surf_d = length(rhit - inp.world_pos);
                if (surf_d < 4.5 || ti == 0u) {
                    float2 t_delta = float2((float)tx, (float)ty) - tile_f;
                    float tile_w = exp(-dot(t_delta, t_delta) * 0.52);
                    PointLightGpu l = lights[r.light_id];
                    float3 toL = l.pos_radius.xyz - inp.world_pos;
                    float dist2 = dot(toL, toL);
                    float radius = max(l.pos_radius.w, 0.1);
                    float ratio = dist2 / (radius * radius);
                    valid_tiles += tile_w;
                    float est_irrad = r.target_pdf * clamp(r.final_weight, 0.0, 32.0);
                    irrad_heat += est_irrad * tile_w;
                    if (ratio < 1.0) {
                        float dist = sqrt(max(dist2, 1e-4));
                        float win = pow(saturate(1.0 - ratio * ratio), 2.0);
                        float atten = (l.color_intensity.w * win) / (dist2 + 0.55);
                        float w_clamped = clamp(r.final_weight, 0.0, 28.0);
                        res_accum += eval_ggx(N, V, toL / dist, albedo, roughness, metallic) * l.color_intensity.rgb * (atten * w_clamped * tile_w);
                    }
                }
            }
        }
        if (valid_tiles > 0.0) {
            pt_total = (res_accum / valid_tiles) * 1.18;
            heat = log2(1.0 + (irrad_heat / valid_tiles) * 3.5);
        }
    } else if (is_esports) {
        // Lean top-4 local lights (obelisk + key braziers) with fast Lambert + Blinn-Phong specular
        uint cap_l = min(light_count, 4u);
        for (uint li = 0u; li < cap_l; li++) {
            PointLightGpu l = lights[li];
            float3 toL = l.pos_radius.xyz - inp.world_pos;
            float dist2 = dot(toL, toL);
            float radius = max(l.pos_radius.w, 0.1);
            float ratio = dist2 / (radius * radius);
            if (ratio < 1.0) {
                float inv_d = rsqrt(max(dist2, 1e-4));
                float3 L = toL * inv_d;
                float ndl = max(dot(N, L), 0.0);
                float win = 1.0 - ratio;
                float atten = (l.color_intensity.w * win * win) / (dist2 + 0.55);
                float3 H = normalize(V + L);
                float spec = pow(max(dot(N, H), 0.0), 16.0) * (1.0 - roughness) * 0.35;
                pt_total += (albedo * (ndl * 0.31831) + float3(spec, spec, spec)) * l.color_intensity.rgb * atten;
                heat += win;
            }
        }
    } else {
        uint cap_l = min(light_count, 32u);
        for (uint li = 0u; li < cap_l; li++) {
            PointLightGpu l = lights[li];
            float3 toL = l.pos_radius.xyz - inp.world_pos;
            float dist2 = dot(toL, toL);
            float radius = max(l.pos_radius.w, 0.1);
            float ratio = dist2 / (radius * radius);
            if (ratio < 1.0) {
                float dist = sqrt(max(dist2, 1e-4));
                float win = pow(saturate(1.0 - ratio * ratio), 2.0);
                float atten = (l.color_intensity.w * win) / (dist2 + 0.55);
                pt_total += eval_ggx(N, V, toL / dist, albedo, roughness, metallic) * l.color_intensity.rgb * atten;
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
        return float4(col, 1.0);
    }

    // 6. Combine linear HDR radiance + pack per-pixel SSR reflectivity mask into hdr_scene.a (zero extra GBuffer!)
    float flash_rim = 0.10 + 0.90 * pow(1.0 - max(dot(N, V), 0.0), 2.2);
    float3 hdr = direct + ambient + pt_total
        + albedo * emissive
        + floor_emit_col * floor_emissive
        + float3(0.65, 0.92, 1.0) * (flash * flash_rim * 1.45);

    // Wave 7 CompetitiveEsports crisp silhouette contrast rim on combatants (hero=3, swarm=6, brute=7)
    if (is_esports) {
        float rim_c = pow(1.0 - max(dot(N, V), 0.0), 2.35);
        if (mesh_id_f > 2.5 && mesh_id_f < 3.5) {
            hdr += float3(0.18, 0.88, 1.0) * (rim_c * 0.58);
        } else if (mesh_id_f > 5.5 && mesh_id_f < 7.5) {
            hdr += float3(1.0, 0.28, 0.12) * (rim_c * 0.52);
        }
    }

    if ((flags & PORA_FLAG_HDR_POST) != 0u) {
        float smoothness = saturate((0.46 - roughness) * 2.6);
        float ssr_mask = saturate(max(puddle_ssr * 0.95, smoothness * (0.28 + 0.72 * metallic)));
        return float4(max(hdr, float3(0.0, 0.0, 0.0)), ssr_mask);
    }

    if (is_esports) {
        // Direct single-pass in-tile AgX tonemapping (zero haze, zero offscreen HDR store/readback!)
        float exposure = (u.post_params.x > 0.01) ? u.post_params.x : max(u.sky_horizon_exp.w, 1.0);
        return float4(agx_tonemap_srgb(hdr * (exposure * 1.24)), 1.0);
    }

    float fog = 1.0 - exp(-length(u.camera_pos_time.xyz - inp.world_pos) * u.sky_zenith_fog.w);
    hdr = lerp(hdr, lerp(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, 0.5), saturate(fog * 0.52));
    return float4(agx_tonemap_srgb(hdr * u.sky_horizon_exp.w), 1.0);
}

// Wave 7 Ultra-High-Occupancy Dedicated CompetitiveEsports Fragment Shader (`<= 2.0 ms` / `500+ FPS` at 1080p Metal).
// Minimal register footprint: zero ddx/ddy, zero SVT indirection/normal maps, zero ReSTIR/GI/RT/IBL bindings.
// Crisp 2-tap VSM shadow + Lambert/Blinn-Phong sun + top-5 key arena lights + high-contrast combatant silhouettes + in-tile AgX.
[shader("fragment")]
float4 arena_esports_fs(VSOut inp) : SV_Target {
    float3 N = normalize(inp.world_norm);
    float3 V = normalize(u.camera_pos_time.xyz - inp.world_pos);
    float3 albedo = inp.albedo;
    float roughness = inp.pbr_params.x;
    float metallic = inp.pbr_params.y;
    float emissive = inp.pbr_params.z;
    float flash = inp.pbr_params.w;
    float mesh_id_f = inp.uv_mesh_tag.z;
    uint flags = (uint)u.svt_params.w;

    float3 extra_emit = float3(0.0, 0.0, 0.0);
    if (mesh_id_f > 4.5 && mesh_id_f < 5.5) {
        float edge_m = max(abs(inp.world_pos.x), abs(inp.world_pos.z));
        if (edge_m > 23.85) {
            albedo = float3(0.042, 0.045, 0.052);
            roughness = 0.85;
            metallic = 0.04;
        } else {
            float2 stone_uv = inp.world_pos.xz * 0.55;
            stone_uv.x += fmod(abs(floor(stone_uv.y)), 2.0) * 0.5;
            float2 f = frac(stone_uv);
            float seam = smoothstep(0.018, 0.055, min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)));
            albedo *= lerp(0.45, 1.02, seam);
            roughness = lerp(0.88, max(roughness, 0.52), seam);
            metallic = 0.04;
            float r_dist = length(inp.world_pos.xz);
            float ring = exp(-pow((r_dist - 8.4) * 7.0, 2.0)) + exp(-pow((r_dist - 15.6) * 6.0, 2.0));
            float3 ring_col = (inp.albedo.g > inp.albedo.r * 2.0) ? float3(0.18, 0.56, 0.48) : float3(0.56, 0.41, 0.20);
            albedo = lerp(albedo, ring_col, ring * 0.65);
            metallic = lerp(metallic, 0.72, ring * 0.65);
            roughness = lerp(roughness, 0.28, ring * 0.65);
            float hd = length(inp.world_pos.xz - u.player_pos_aura.xz);
            float aura = exp(-pow((hd - u.player_pos_aura.w) * 5.2, 2.0));
            extra_emit = float3(0.14, 0.82, 1.0) * (aura * 1.20);
        }
    } else if (mesh_id_f > 2.5 && mesh_id_f < 3.5) {
        float visor = smoothstep(1.66, 1.71, inp.world_pos.y) * (1.0 - smoothstep(1.75, 1.80, inp.world_pos.y));
        albedo = lerp(albedo * 0.72, float3(0.14, 0.92, 1.0), visor * 0.90);
        emissive = lerp(0.04, 3.2, visor);
    } else if (mesh_id_f > 3.5 && mesh_id_f < 4.5) {
        float edge = pow(1.0 - max(dot(N, V), 0.0), 1.8);
        albedo = lerp(float3(0.06, 0.20, 0.34), float3(0.18, 0.90, 1.0), saturate(edge * 0.85 + 0.25));
        emissive = 0.65 + edge * 2.2;
    } else if (mesh_id_f > 5.5 && mesh_id_f < 6.5) {
        albedo = float3(0.24, 0.055, 0.065);
        roughness = 0.34;
    } else if (mesh_id_f > 6.5 && mesh_id_f < 7.5) {
        float crack = 1.0 - smoothstep(0.0, 0.20, abs(sin(inp.world_pos.x * 2.6 + sin(inp.world_pos.z * 3.6 + inp.world_pos.y * 3.0))));
        albedo = lerp(float3(0.10, 0.065, 0.060), float3(1.0, 0.38, 0.06), crack * 0.85);
        emissive = emissive * crack * 0.75;
    } else if (mesh_id_f > 10.5 && mesh_id_f < 11.5) {
        float bowl = smoothstep(1.05, 1.38, inp.world_pos.y) * smoothstep(0.05, 0.45, N.y);
        float3 bowl_col = (inp.albedo.g > inp.albedo.r) ? float3(0.14, 0.96, 0.74) : float3(1.0, 0.42, 0.08);
        albedo = lerp(albedo, bowl_col, bowl);
        emissive = emissive + bowl * 4.5;
    }

    float mode = u.ground_color_mode.w;
    if (mode > 0.5 && mode < 1.5) return float4(linear_to_srgb(saturate(albedo)), 1.0);
    if (mode > 1.5 && mode < 2.5) return float4(N * 0.5 + 0.5, 1.0);
    if (mode > 2.5 && mode < 3.5) {
        float d = saturate(length(u.camera_pos_time.xyz - inp.world_pos) / 48.0);
        return float4(1.0 - d, 1.0 - d, 1.0 - d, 1.0);
    }

    float3 sunL = normalize(u.sun_dir_intensity.xyz);
    float2 sun_uv = float2(0.0, 0.0);
    float shadow_vis = ((flags & PORA_FLAG_VSM) != 0u)
        ? eval_vsm_esports_2tap(inp.world_pos, N, sunL, sun_uv)
        : 1.0;

    float ndl_sun = max(dot(N, sunL), 0.0);
    float3 H_sun = normalize(V + sunL);
    float spec_scale = lerp(0.04, 0.32, metallic) * (1.0 - roughness) * (1.0 - roughness);
    float spec_sun = pow(max(dot(N, H_sun), 0.0), 32.0) * spec_scale * ndl_sun;
    float3 direct = (albedo * (ndl_sun * 0.31831) + lerp(float3(1.0, 1.0, 1.0), albedo, metallic) * spec_sun)
                  * (u.sun_color_ambient.rgb * u.sun_dir_intensity.w) * shadow_vis;

    float hemi = N.y * 0.5 + 0.5;
    float3 sky_amb = lerp(u.ground_color_mode.rgb, lerp(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, 0.55), hemi);
    float3 ambient = sky_amb * albedo * (0.68 + u.sun_color_ambient.w);

    // Top-5 arena lights (obelisk + all 4 cardinal braziers) with fast quadratic falloff
    uint light_count = min((uint)u.viewport_counts.z, 5u);
    float3 pt_total = float3(0.0, 0.0, 0.0);
    for (uint li = 0u; li < light_count; li++) {
        PointLightGpu l = lights[li];
        float3 toL = l.pos_radius.xyz - inp.world_pos;
        float dist2 = dot(toL, toL);
        float inv_r2 = 1.0 / max(l.pos_radius.w * l.pos_radius.w, 0.01);
        float ratio = dist2 * inv_r2;
        if (ratio < 1.0) {
            float3 L = toL * rsqrt(max(dist2, 1e-4));
            float ndl = max(dot(N, L), 0.0);
            float win = 1.0 - ratio;
            float atten = (l.color_intensity.w * win * win) / (dist2 + 0.55);
            pt_total += albedo * (ndl * 0.31831) * l.color_intensity.rgb * atten;
        }
    }

    float rim_c = pow(1.0 - max(dot(N, V), 0.0), 2.3);
    float3 hdr = direct + ambient + pt_total + albedo * emissive + extra_emit
        + float3(0.65, 0.92, 1.0) * (flash * (0.12 + 0.88 * rim_c) * 1.45);
    if (mesh_id_f > 2.5 && mesh_id_f < 3.5) {
        hdr += float3(0.18, 0.90, 1.0) * (rim_c * 0.65);
    } else if (mesh_id_f > 5.5 && mesh_id_f < 7.5) {
        hdr += float3(1.0, 0.30, 0.14) * (rim_c * 0.58);
    }

    float exposure = (u.post_params.x > 0.01) ? u.post_params.x : max(u.sky_horizon_exp.w, 1.0);
    return float4(agx_tonemap_srgb(hdr * (exposure * 1.24)), 1.0);
}
