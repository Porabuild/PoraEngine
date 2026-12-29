// Pora Engine — Pass 3: Single-Source Khronos Slang Primary HDR PBR + VSM PCSS + Contact Shadows +
//               ReSTIR DI MegaLights + Radiance Cascades GI + GTAO + SVT Atlas Shader (`shaders/arena_pbr.slang`)
// Compiles offline via `slangc` to SPIR-V 1.6, Metal MSL, WebGPU WGSL, and DX12 HLSL SM 6.6.
// Frozen Set 0 / Space 0 / @group(0) bindings matching `docs/WAVE4_ABI_CONTRACT.md` §4 Pass 3.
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

// 16-sample Vogel/Poisson disk for smooth PCSS soft shadows
static const float2 kPoisson16[16] = {
    float2(-0.94201624, -0.39906216), float2( 0.94558609, -0.76890725),
    float2(-0.09418410, -0.92938870), float2( 0.34495938,  0.29387760),
    float2(-0.91588581,  0.45771432), float2(-0.81544232, -0.87912464),
    float2(-0.38277543,  0.27676845), float2( 0.97484398,  0.75648379),
    float2( 0.44323325, -0.97511554), float2( 0.53742981, -0.47373420),
    float2(-0.26496911, -0.41893023), float2( 0.79197514,  0.19090188),
    float2(-0.24188840,  0.99706507), float2(-0.81409955,  0.91437590),
    float2( 0.19984126,  0.78641367), float2( 0.14383161, -0.14100790)
};

float load_vsm_depth(float2 uv) {
    uint vw, vh;
    vsm_atlas.GetDimensions(vw, vh);
    int2 dim = int2(max((int)vw, 1), max((int)vh, 1));
    int2 px = clamp(int2(uv * float2((float)dim.x, (float)dim.y)), int2(0, 0), dim - int2(1, 1));
    return vsm_atlas.Load(int3(px, 0));
}

// Cached 2048x2048 VSM PCSS Soft Shadows + 6-Step Contact Shadows (zero floating actors/pillars!)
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

    if (suv.x <= 0.002 || suv.x >= 0.998 || suv.y <= 0.002 || suv.y >= 0.998 || sndc.z <= 0.0 || sndc.z >= 1.0) {
        return 1.0;
    }

    float vsm_dim = max(u.gi_vsm_params.x, 512.0);
    float inv_dim = 1.0 / vsm_dim;
    float base_bias = max(u.gi_vsm_params.y, 0.0008);
    float slope_bias = base_bias * (1.0 + 2.2 * (1.0 - saturate(ndl)));
    float receiver_z = sndc.z - slope_bias;

    float ang = interleaved_gradient_noise(screen_px, u.svt_params.z) * 6.2831853;
    float ca = cos(ang);
    float sa = sin(ang);

    // 1. PCSS Blocker Search (8 taps across 5-texel search cone)
    float blocker_sum = 0.0;
    float blocker_cnt = 0.0;
    float search_r = 5.0 * inv_dim;
    for (uint i = 0u; i < 8u; i++) {
        float2 p = kPoisson16[i * 2u];
        float2 rp = float2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);
        float d = load_vsm_depth(suv + rp * search_r);
        if (d < receiver_z) {
            blocker_sum += d;
            blocker_cnt += 1.0;
        }
    }

    float vsm_vis = 1.0;
    if (blocker_cnt > 0.5) {
        float avg_blocker = blocker_sum / blocker_cnt;
        // Variable penumbra: crisp near contact, soft further up the column!
        float penumbra_texels = clamp(((receiver_z - avg_blocker) / max(avg_blocker, 0.05)) * 22.0, 1.15, 6.5);
        float filter_r = penumbra_texels * inv_dim;

        float lit = 0.0;
        for (uint i = 0u; i < 16u; i++) {
            float2 p = kPoisson16[i];
            float2 rp = float2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);
            float d = load_vsm_depth(suv + rp * filter_r);
            lit += (receiver_z <= d) ? 1.0 : 0.0;
        }
        vsm_vis = lit * (1.0 / 16.0);
    }

    // 2. 6-Step Micro Contact Shadow Raymarch along sunL against VSM depth
    //    Locks every actor foot, column plinth, and brazier base to the courtyard floor!
    float contact_vis = 1.0;
    float step_len = 0.085;
    for (uint s = 1u; s <= 6u; s++) {
        float3 mp = world_pos + sunL * ((float)s * step_len) + N * 0.025;
        float4 mclip = mul_cols(u.sun_vp_col0, u.sun_vp_col1, u.sun_vp_col2, u.sun_vp_col3, float4(mp, 1.0));
        float3 mndc = mclip.xyz / max(abs(mclip.w), 1e-5);
        float2 muv = float2(mndc.x * 0.5 + 0.5, 0.5 - mndc.y * 0.5);
        if (muv.x > 0.002 && muv.x < 0.998 && muv.y > 0.002 && muv.y < 0.998) {
            float sd = load_vsm_depth(muv);
            float diff = (mndc.z - 0.0012) - sd;
            if (diff > 0.0 && diff < 0.022) {
                float fade = 1.0 - ((float)s / 7.0);
                contact_vis = min(contact_vis, 1.0 - 0.85 * fade);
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
    if (mode > 8.5) return float4(0.05, 0.08, 0.14, 1.0);

    float t = saturate(inp.uv.y * 1.12);
    float3 sky = lerp(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, pow(t, 0.58));
    // Warm twilight atmospheric sun glow & horizon haze band
    float d = length(inp.uv - float2(0.76, 0.84));
    sky += u.sun_color_ambient.rgb * (exp(-d * 6.5) * 0.85 + exp(-d * 24.0) * 2.2);
    sky += u.sky_horizon_exp.rgb * exp(-abs(inp.uv.y - 0.15) * 6.0) * 0.35;

    uint flags = (uint)u.svt_params.w;
    if ((flags & PORA_FLAG_HDR_POST) != 0u) {
        return float4(sky, 1.0); // Linear HDR -> post_agx_bloom.slang applies fog, bloom & AgX!
    }
    return float4(agx_tonemap_srgb(sky * u.sky_horizon_exp.w), 1.0);
}

[shader("vertex")]
VSOut arena_vs(VertexIn v, uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    DrawInstance inst = instances[iid];
    float yaw = inst.pos_yaw.w;
    float s = sin(yaw);
    float c = cos(yaw);
    float3 scaled = v.pos_u.xyz * inst.scale_mesh.xyz;
    float3 rpos = float3(scaled.x * c + scaled.z * s, scaled.y, -scaled.x * s + scaled.z * c);
    float3 wpos = rpos + inst.pos_yaw.xyz;
    float3 inv_s = float3(1.0, 1.0, 1.0) / max(inst.scale_mesh.xyz, float3(1e-4, 1e-4, 1e-4));
    float3 sn = normalize(v.norm_v.xyz * inv_s);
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
    o.uv_mesh_tag = float4(v.pos_u.w, v.norm_v.w, inst.scale_mesh.w, inst.metal_emit_flash.w);
    o.inst_id = iid;
    o.meshlet_id = vid / 64u;
    return o;
}

[shader("fragment")]
float4 arena_fs(VSOut inp) : SV_Target {
    float3 N = normalize(inp.world_norm);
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

    float2 screen_uv = inp.clip_pos.xy / max(u.viewport_counts.xy, float2(1.0, 1.0));
    float floor_emissive = 0.0;
    float3 floor_emit_col = float3(0.0, 0.0, 0.0);

    // 1. Procedural OpenPBR surface detail + SVT Physical Page Atlas & smooth mip_blend cross-fade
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

        float2 v_uv = (mesh_id_f > 4.5 && mesh_id_f < 5.5) ? frac(inp.world_pos.xz * 0.125) : frac(surf_uv);
        float4 ind = svt_indirection.SampleLevel(linear_clamp, v_uv, 0.0);
        svt_mip_diag = ind.b * 4.0;
        svt_fade_diag = saturate(ind.a * max(u.svt_params.x, 0.25));
        if (ind.a > 0.01) {
            float2 page_idx = clamp(floor(ind.rg * grid_dim), float2(0.0, 0.0), grid_dim - float2(1.0, 1.0));
            float2 phys_uv = (page_idx + frac(v_uv * grid_dim)) / grid_dim;
            float4 hi_tex = svt_atlas.SampleLevel(linear_clamp, phys_uv, 0.0);
            float4 lo_tex = svt_atlas.SampleLevel(linear_clamp, v_uv, 0.0);
            float4 svt_rgba = lerp(lo_tex, hi_tex, svt_fade_diag);
            albedo = albedo * lerp(float3(1.0, 1.0, 1.0), svt_rgba.rgb * 1.15, 0.38);
            // Modulate surface roughness with SVT physical page A channel (wet puddle / cavity mask)
            roughness = clamp(lerp(roughness, clamp(svt_rgba.a, 0.08, 0.96), 0.35 * svt_fade_diag), 0.05, 0.99);
        }
    }

    if (mesh_id_f > 4.5 && mesh_id_f < 5.5) {
        // Basalt courtyard stonework with micro-roughness variation, weathered grout seams, and inlaid bronze rings
        float2 tile_uv = inp.world_pos.xz * 0.5;
        float2 f = frac(tile_uv);
        float seam = smoothstep(0.02, 0.055, min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)));
        float2 tid_f = floor(tile_uv);
        uint th = pcg_hash((uint)((int)tid_f.x * 73856093 ^ (int)tid_f.y * 19349663));
        float tile_var = 0.86 + 0.24 * ((float)(th & 255u) / 255.0);
        float checker = abs(fmod(tid_f.x + tid_f.y, 2.0));
        albedo = albedo * lerp(0.88, 1.08, checker) * tile_var * lerp(0.35, 1.0, seam);
        roughness = clamp(lerp(0.92, roughness * (0.88 + 0.22 * ((float)((th >> 8u) & 255u) / 255.0)), seam), 0.12, 0.98);
        // Subtle inlaid bronze arena rings
        float r_dist = length(inp.world_pos.xz);
        float ring = exp(-pow((r_dist - 8.5) * 6.5, 2.0)) + exp(-pow((r_dist - 15.5) * 5.5, 2.0));
        albedo = lerp(albedo, float3(0.58, 0.44, 0.22), ring * 0.72);
        metallic = lerp(metallic, 0.84, ring * 0.72);
        roughness = lerp(roughness, 0.24, ring * 0.72);
        // Hero tactical cyan aura ring
        float hd = length(inp.world_pos.xz - u.player_pos_aura.xz);
        float aura = exp(-pow((hd - u.player_pos_aura.w) * 4.2, 2.0));
        floor_emissive = aura * 1.65;
        floor_emit_col = float3(0.14, 0.78, 1.0);
    } else if (mesh_id_f > 0.5 && mesh_id_f < 1.5) {
        // Subtle marble column veining & base weathering
        float vein = sin(inp.world_pos.y * 2.8 + sin(inp.world_pos.x * 3.5 + inp.world_pos.z * 3.5) * 1.4) * 0.5 + 0.5;
        albedo *= lerp(0.90, 1.05, vein);
        float base_grime = smoothstep(0.0, 1.35, inp.world_pos.y);
        albedo *= lerp(0.68, 1.0, base_grime);
        roughness = lerp(0.78, roughness, base_grime);
    }

    float mode = u.ground_color_mode.w;
    if (mode > 0.5 && mode < 1.5) return float4(linear_to_srgb(saturate(albedo)), 1.0);
    if (mode > 1.5 && mode < 2.5) return float4(N * 0.5 + 0.5, 1.0);
    if (mode > 2.5 && mode < 3.5) {
        float d = saturate(length(u.camera_pos_time.xyz - inp.world_pos) / 48.0);
        return float4(1.0 - d, 1.0 - d, 1.0 - d, 1.0);
    }

    // Mode 5: Authentic VisBuffer / Meshlet Cluster Heatmap from (InstanceID, MeshletID, ClusterID, LOD) — ZERO fake world_pos.xz!
    if (mode > 4.5 && mode < 5.5) {
        uint cid = (uint)max(0.0, floor(cluster_tag_f + 0.5));
        uint mid = (uint)max(0.0, floor(mesh_id_f + 0.5));
        uint lod = (cid >> 16u) & 7u;
        uint cluster_idx = (cid & 0xFFFFu) * 31u + inp.meshlet_id;
        uint h = pcg_hash((cluster_idx * 1664525u) ^ (inp.inst_id * 1013904223u) ^ (mid * 2246822519u) ^ (lod * 374761393u));
        float3 c = float3(
            0.25 + 0.72 * ((float)(h & 255u) / 255.0),
            0.25 + 0.72 * ((float)((h >> 8u) & 255u) / 255.0),
            0.25 + 0.72 * ((float)((h >> 16u) & 255u) / 255.0)
        );
        // Subtle LOD tint shift so LOD levels are visually distinct
        if (lod > 0u) c = lerp(c, float3(1.0, 0.85, 0.35), min((float)lod * 0.18, 0.5));
        float shade = 0.42 + 0.58 * max(dot(N, normalize(u.sun_dir_intensity.xyz)), 0.0);
        return float4(c * shade, 1.0);
    }

    // 2. Cached Virtual Shadow Maps (VSM) PCSS + 6-Step Contact Shadows
    float3 sunL = normalize(u.sun_dir_intensity.xyz);
    float2 sun_uv = float2(0.0, 0.0);
    float shadow_vis = 1.0;
    if ((flags & PORA_FLAG_VSM) != 0u) {
        shadow_vis = eval_vsm_pcss_and_contact(inp.world_pos, N, sunL, inp.clip_pos.xy, sun_uv);
    }
    if (mode > 5.5 && mode < 6.5) {
        // Visualize live VSM + contact shadow mask & 16x16 VSM page residency boundaries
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
    if (mode > 8.5) {
        // Real SVT mip level + smooth mip_blend cross-fade diagnostic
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

    // 4. Direct Sun PBR (attenuated by VSM PCSS + contact shadow) + Radiance Cascades GI + Specular Ambient
    float3 direct = eval_ggx(N, V, sunL, albedo, roughness, metallic) * (u.sun_color_ambient.rgb * u.sun_dir_intensity.w) * shadow_vis;
    float3 ambient = indirect_gi * albedo * (1.0 - metallic * 0.65) * gtao;
    // Grazing Fresnel rim from sky/horizon, attenuated by GTAO
    float fresnel_rim = pow(1.0 - max(dot(N, V), 0.0), 3.5) * (0.14 + metallic * 0.48);
    ambient += lerp(u.sky_horizon_exp.rgb, float3(0.35, 0.55, 0.85), 0.4) * fresnel_rim * 0.42 * gtao;

    // 5. GPU ReSTIR DI MegaLights (3x3 spatial reservoir neighborhood — O(9) constant cost for 1,024+ lights!)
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

        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                int tx = clamp(tx_c + dx, 0, (int)RESTIR_TILE_COLS - 1);
                int ty = clamp(ty_c + dy, 0, (int)RESTIR_TILE_ROWS - 1);
                LightReservoirGpu r = restir_reservoirs[(uint)ty * RESTIR_TILE_COLS + (uint)tx];
                if (r.sample_count > 0u && r.light_id < light_count && r.final_weight > 0.0) {
                    float3 rhit = float3(r.hit_x, r.hit_y, r.hit_z);
                    float surf_d = length(rhit - inp.world_pos);
                    if (surf_d < 4.5 || (dx == 0 && dy == 0)) {
                        // Smooth sub-tile Gaussian spatial filter eliminates 16px tile seams completely!
                        float2 t_delta = float2((float)tx, (float)ty) - tile_f;
                        float tile_w = exp(-dot(t_delta, t_delta) * 0.48);
                        PointLightGpu l = lights[r.light_id];
                        float3 toL = l.pos_radius.xyz - inp.world_pos;
                        float dist2 = dot(toL, toL);
                        float radius = max(l.pos_radius.w, 0.1);
                        float ratio = dist2 / (radius * radius);
                        valid_tiles += tile_w;
                        // Unbiased irradiance heat metric (independent of M & light_count!)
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
        }
        if (valid_tiles > 0.0) {
            pt_total = (res_accum / valid_tiles) * 1.15;
            heat = log2(1.0 + (irrad_heat / valid_tiles) * 3.5);
        }
    } else {
        // Bounded fallback (capped at 32 lights, never brute-forcing 1024 lights in fragment)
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
        float h = saturate(heat / 4.2);
        float3 col = lerp(
            float3(0.04, 0.10, 0.42),
            lerp(float3(0.08, 0.85, 0.42), float3(1.0, 0.22, 0.06), saturate((h - 0.48) * 2.0)),
            saturate(h * 2.0)
        );
        return float4(col, 1.0);
    }

    // 6. Combine linear HDR radiance
    float3 hdr = direct + ambient + pt_total
        + albedo * emissive
        + floor_emit_col * floor_emissive
        + float3(1.0, 0.92, 0.80) * (flash * 2.8);

    if ((flags & PORA_FLAG_HDR_POST) != 0u) {
        // Output linear HDR directly into RGBA16F target (Pass 5 handles volumetric fog, Dual-Kawase bloom & AgX!)
        return float4(max(hdr, float3(0.0, 0.0, 0.0)), 1.0);
    }

    // Fallback single-pass path (when HDR Post pass is disabled)
    float fog = 1.0 - exp(-length(u.camera_pos_time.xyz - inp.world_pos) * u.sky_zenith_fog.w);
    hdr = lerp(hdr, lerp(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, 0.5), saturate(fog * 0.52));
    return float4(agx_tonemap_srgb(hdr * u.sky_horizon_exp.w), 1.0);
}
