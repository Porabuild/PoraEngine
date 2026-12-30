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
    // Figures and solids with a surface: the place in the T-pose or in the solid, so patterns stick to the body, and the surface kind + 1 (0: plain)
    float4 figure : TEXCOORD7;
    // Half size of a box with a surface, and 1; 0 for everything else
    nointerpolation float4 box : TEXCOORD8;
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

static const uint FLAT_LIGHTS_MAX = 32u;

// Light through a crack of one texel, as between two blocks of a wall, is a third of the full light at most. On dry
// ground nobody sees it, but water would mirror it as bright squares.
float without_cracks(float lit) { return saturate((lit - 0.34) / 0.66); }

// Smooth shadow edges for the flat lighting: a 3x3 filter whose weights follow the position between the texels, so
// the edge shows no steps. 16 loads.
float eval_vsm_smooth(float3 world_pos, float3 N, float3 sunL) {
    float ndl = dot(N, sunL);
    if (ndl <= 0.0) return 0.0;
    float3 biased_p = world_pos + N * (0.07 * (1.0 - saturate(ndl)) + 0.02);
    float4 sclip = mul_cols(u.sun_vp_col0, u.sun_vp_col1, u.sun_vp_col2, u.sun_vp_col3, float4(biased_p, 1.0));
    float3 sndc = sclip.xyz / max(abs(sclip.w), 1e-5);
    float2 suv = float2(sndc.x * 0.5 + 0.5, 0.5 - sndc.y * 0.5);
    if (suv.x <= 0.004 || suv.x >= 0.996 || suv.y <= 0.004 || suv.y >= 0.996 || sndc.z <= 0.0 || sndc.z >= 1.0) return 1.0;

    uint vw, vh;
    vsm_atlas.GetDimensions(vw, vh);
    float receiver_z = sndc.z - max(u.gi_vsm_params.y, 0.0010) * (1.0 + 2.2 * (1.0 - ndl));
    // The picture may go on below with the lamps
    float2 t = suv * (float)vw - 0.5;
    float2 f = frac(t);
    int2 base = int2(floor(t)) - int2(1, 1);
    float lit = 0.0;
    for (int y = 0; y < 4; y++) {
        float wy = (y == 0) ? 1.0 - f.y : ((y == 3) ? f.y : 1.0);
        for (int x = 0; x < 4; x++) {
            float wx = (x == 0) ? 1.0 - f.x : ((x == 3) ? f.x : 1.0);
            lit += (receiver_z <= vsm_atlas.Load(int3(base + int2(x, y), 0))) ? wx * wy : 0.0;
        }
    }
    return without_cracks(lit / 9.0);
}

bool has_rich_light() { return ((uint)u.svt_params.w & PORA_FLAG_RC_GI_AO) != 0u; }

// One number out of 4x4 places in a lamp's tile, `gap` texels apart: the lit part, or with `blockers` the mean distance
// of what stands in front of it (0 for nothing). It changes evenly with `t`, so shadows have neither steps nor grain.
float lamp_filter(int2 corner, float2 t, float gap, float receiver, float radius, bool blockers) {
    float2 g = t / gap - 0.5, f = frac(g);
    int2 base = int2(floor(g)) - int2(1, 1);
    float sum = 0.0, weights = 0.0;
    for (int y = 0; y < 4; y++) {
        float wy = (y == 0) ? 1.0 - f.y : ((y == 3) ? f.y : 1.0);
        for (int x = 0; x < 4; x++) {
            float w = wy * ((x == 0) ? 1.0 - f.x : ((x == 3) ? f.x : 1.0));
            int2 at = clamp(int2((float2(base + int2(x, y)) + 0.5) * gap), int2(0, 0), int2(LAMP_TILE_PX - 1, LAMP_TILE_PX - 1));
            float z = vsm_atlas.Load(int3(corner + at, 0));
            if (blockers) {
                if (z < receiver) { sum += lamp_ahead(z, radius) * w; weights += w; }
            } else sum += (receiver <= z) ? w : 0.0;
        }
    }
    return blockers ? ((weights > 0.0) ? sum / weights : 0.0) : sum / 9.0;
}

// How wide a flame is
static const float LAMP_SIZE_M = 0.10;

// How much of lamp `li` reaches a point. The edge of a shadow is sharp where things touch and wider farther from them.
float lamp_reaches(uint li, PointLightGpu l, float3 world_pos, float3 N) {
    if (!has_rich_light() || li >= min((uint)u.gi_vsm_params.z, SHADOW_LAMPS) || l.color_intensity.w <= 0.0) return 1.0;
    float3 from = world_pos - l.pos_radius.xyz;
    float3 size = abs(from);
    // A texel covers more the farther it is
    float texel = max(size.x, max(size.y, size.z));
    float3 d = from + N * (0.02 + 0.008 * texel);
    size = abs(d);
    uint side = (size.x >= size.y && size.x >= size.z) ? ((d.x > 0.0) ? 0u : 1u) : ((size.y >= size.z) ? ((d.y > 0.0) ? 2u : 3u) : ((d.z > 0.0) ? 4u : 5u));
    uint tile = li * 6u + side;
    int2 corner = int2((int)(tile % 4u) * LAMP_TILE_PX, SUN_SHADOW_PX + (int)(tile / 4u) * LAMP_TILE_PX);
    #define ON_TILE(v) ((float2(v.across.x, -v.across.y) * (LAMP_ZOOM / max(v.ahead, 1e-4)) * 0.5 + 0.5) * (float)LAMP_TILE_PX)
    // From where the widest filter looks, so it knows all that the filter may meet
    LampView v = lamp_view(d + N * (0.028 * texel), side);
    float block = lamp_filter(corner, ON_TILE(v), 8.0, lamp_depth(v.ahead * 0.97 - 0.02, l.pos_radius.w), l.pos_radius.w, true);
    // The width of the edge in texels; the filter covers three gaps
    float wide = (block > 0.0) ? LAMP_SIZE_M * 2.0 * max(v.ahead - block, 0.0) / (block * v.ahead) * LAMP_ZOOM * 0.5 * (float)LAMP_TILE_PX : 0.0;
    float level = log2(clamp(wide / 3.0, 1.0, 8.0));
    float gap = exp2(floor(level)), part = frac(level);
    float lit = 0.0;
    for (int i = 0; i < 2; i++) {
        // A wider filter looks at more of a slanted surface
        LampView w = lamp_view(d + N * (0.004 * texel * (gap - 1.0)), side);
        float share = (i == 0) ? 1.0 - part : part;
        if (share > 0.0) lit += share * lamp_filter(corner, ON_TILE(w), gap, lamp_depth(w.ahead * 0.994 - 0.01, l.pos_radius.w), l.pos_radius.w, false);
        gap *= 2.0;
    }
    return lerp(1.0, without_cracks(lit), l.color_intensity.w);
}

// How open the surroundings are, and in `light` what bounces off them, from the smaller picture of `occlusion_blur_cs`:
// the neighbours at the same distance
float surroundings_open(VSOut inp, out float3 light) {
    light = float3(0.0, 0.0, 0.0);
    if (!has_rich_light()) return 1.0;
    uint w, h;
    gi_ao_tex.GetDimensions(w, h);
    float own = dot(float3(u.vp_col0.w, u.vp_col1.w, u.vp_col2.w), inp.world_pos) + u.vp_col3.w;
    float2 t = inp.clip_pos.xy * 0.5 - 0.25;
    int2 base = int2(floor(t));
    float2 f = t - floor(t);
    float sum = 0.0, weights = 0.0;
    for (int i = 0; i < 4; i++) {
        int2 o = int2(i & 1, i >> 1);
        float4 v = gi_ao_tex.Load(int3(clamp(base + o, int2(0, 0), int2((int)w, (int)h) - 1), 0));
        float k = ((o.x == 1) ? f.x : 1.0 - f.x) * ((o.y == 1) ? f.y : 1.0 - f.y) + 0.01;
        k /= 0.02 + abs(v.w - own) / own;
        sum += v.x * k;
        light += unpack_bounce(v.yz) * k;
        weights += k;
    }
    light /= weights;
    return sum / weights;
}

// Light between bright walls bounces, so their corners stay brighter and keep the color; a fit by Jimenez et al. 2016
float3 bounced(float open, float3 albedo) {
    float3 a = 2.0404 * albedo - 0.3324, b = -4.7951 * albedo + 0.6417, c = 2.7552 * albedo + 0.6903;
    return max(float3(open, open, open), ((open * a + b) * open + c) * open);
}

float4 scaled_noise(float3 p, float3 often, float height) {
    float4 n = body_noise(p * often);
    return float4(n.xyz * often, n.w - 0.5) * height;
}

// Fine structure of a surface: pores, folds and threads, grain, hammer marks. Height in metres (w) and slope (xyz).
// `px` is the size of a pixel there, so nothing smaller than that is drawn.
float4 surface_pattern(uint kind, float3 p, float px) {
    float small = saturate(1.6 - px * 500.0);
    if (kind == 1u) return scaled_noise(p, float3(420.0, 420.0, 420.0), 0.0007 * small) + scaled_noise(p, float3(130.0, 130.0, 130.0), 0.0012);
    if (kind == 2u) {
        float4 n = scaled_noise(p, float3(110.0, 110.0, 110.0), 0.0026);
        float thread = saturate(1.5 - px * 2200.0);
        if (thread > 0.0) {
            float2 w = float2(p.y, p.x + p.z) * 1800.0;
            n += float4(cos(w.y) * sin(w.x), cos(w.x) * sin(w.y), cos(w.y) * sin(w.x), 0.0) * (0.35 * thread);
            n.w += sin(w.x) * sin(w.y) * 0.0006 * thread;
        }
        return n;
    }
    if (kind == 3u) {
        float4 n = scaled_noise(p, float3(230.0, 230.0, 230.0), 0.0022 * small);
        return ((n.w < 0.0) ? -n : n) + scaled_noise(p, float3(60.0, 60.0, 60.0), 0.0030);
    }
    if (kind == 4u) return scaled_noise(p, float3(420.0, 420.0, 60.0), 0.0004 * small) + scaled_noise(p, float3(46.0, 46.0, 46.0), 0.0022);
    if (kind == 5u) return scaled_noise(p, float3(330.0, 60.0, 330.0), 0.0060 * small) + scaled_noise(p, float3(90.0, 30.0, 90.0), 0.0100);
    if (kind == 6u) return scaled_noise(p, float3(150.0, 40.0, 150.0), 0.0035);
    return float4(0.0, 0.0, 0.0, 0.0);
}

float4 surface_structure(uint kind, float3 p, float px) {
    // Turned away from the axes of the body, or flat parts would show the grid of the noise
    const float3 ax = float3(0.80, 0.36, -0.48), ay = float3(-0.60, 0.48, -0.64), az = float3(0.0, 0.80, 0.60);
    float4 st = surface_pattern(kind, float3(dot(ax, p), dot(ay, p), dot(az, p)), px);
    return float4(ax * st.x + ay * st.y + az * st.z, st.w);
}

float4 rock_octave(float3 p, float often, float height, float px) {
    float seen = saturate(1.6 - px * often * 1.3);
    return (seen > 0.0) ? scaled_noise(p, float3(often, often, often), height * seen) : float4(0.0, 0.0, 0.0, 0.0);
}

// Stone, wood and earth of things as large as houses. Slope (xyz), and in w how much lighter or darker it is.
float4 ground_structure(uint kind, float3 q, float px) {
    const float3 ax = float3(0.80, 0.36, -0.48), ay = float3(-0.60, 0.48, -0.64), az = float3(0.0, 0.80, 0.60);
    float3 p = float3(dot(ax, q), dot(ay, q), dot(az, q));
    if (kind == 8u) {
        // Grain runs along the longest side, which `figure_light` turned to y
        float3 g = float3(q.x + body_noise(q * float3(3.0, 0.7, 3.0)).w * 0.06, q.y, q.z);
        float seen = saturate(1.6 - px * 90.0);
        float4 n = scaled_noise(g, float3(28.0, 1.6, 28.0), 0.010);
        float4 f = scaled_noise(g, float3(150.0, 5.0, 150.0), 0.0022 * seen);
        return float4(n.xyz + f.xyz, n.w * 45.0 + f.w * 150.0);
    }
    float4 broad = body_noise(p * 1.7);
    float4 a = rock_octave(p, 7.0, 0.030, px);
    float4 b = rock_octave(p, 23.0, 0.0075, px);
    float4 c = rock_octave(p, 90.0, 0.0020, px);
    float4 st = float4(a.xyz + b.xyz + c.xyz, (broad.w - 0.5) * 0.7 + a.w * 11.0 + b.w * 48.0 + c.w * 150.0);
    if (kind == 7u) {
        // Thin cracks where a slow noise passes its middle, only in some places
        float4 k = body_noise(p * 2.6 + 11.3);
        float width = 0.012 + px * 2.0;
        float crack = saturate(1.0 - abs(k.w - 0.5) / width) * smoothstep(0.50, 0.62, body_noise(p * 0.9 + 3.7).w);
        st.w -= crack * 0.55;
    } else {
        st.xyz *= 1.5;
        st.w += (saturate(b.w * 320.0 - 0.6)) * 0.5;
    }
    return float4(ax * st.x + ay * st.y + az * st.z, st.w);
}

// The rim of something that was just hit, nearly white, so it does not look like fire
static const float3 HIT_COLOR = float3(0.42, 0.36, 0.30);

// Light on a figure: real reflections, light through skin, soft cloth, and the fine structure of its surface
float3 figure_light(VSOut inp, float3 dpx, float3 dpy, float3 wx, float3 wy) {
    uint kind = (uint)round(inp.figure.w) - 1u;
    float3 N = normalize(inp.world_norm);
    float3 to_eye = u.camera_pos_time.xyz - inp.world_pos;
    float far = length(to_eye);
    float3 V = to_eye / max(far, 1e-4);
    float3 sunL = normalize(u.sun_dir_intensity.xyz);
    float3 bounce;
    float near_open = surroundings_open(inp, bounce);
    float open = min(inp.uv_mesh_tag.x, near_open);
    float3 albedo = inp.albedo;
    float roughness = inp.pbr_params.x;
    float metallic = inp.pbr_params.y;
    float shadow = (((uint)u.svt_params.w & PORA_FLAG_VSM) != 0u) ? eval_vsm_smooth(inp.world_pos, N, sunL) : 1.0;

    if (kind >= 7u && kind <= 9u) {
        float3 p = inp.figure.xyz;
        float px = max(length(dpx), length(dpy));
        // From a slope in the solid to one in the world
        float3 r1 = cross(wy, N), r2 = cross(N, wx);
        float det = dot(wx, r1);
        float inv = (abs(det) > 1e-12) ? 1.0 / det : 0.0;
        // Every block is cut from another place; sculpted things have a color of their own at every point
        float3 cut = p + ((inp.box.w < -0.5) ? float3(0.0, 0.0, 0.0) : frac(float3(dot(inp.box.xyz, float3(3.1, 5.7, 7.3)), dot(inp.albedo, float3(91.0, 57.0, 33.0)), dot(inp.albedo, float3(37.0, 77.0, 119.0)))) * 40.0);
        if (kind == 8u && inp.box.x > max(inp.box.y, inp.box.z)) cut = cut.yxz;
        else if (kind == 8u && inp.box.z > inp.box.y) cut = cut.xzy;
        float4 st = ground_structure(kind, cut, px);
        if (kind == 8u && inp.box.x > max(inp.box.y, inp.box.z)) st.xyz = st.yxz;
        else if (kind == 8u && inp.box.z > inp.box.y) st.xyz = st.xzy;
        float3 slope = st.xyz;
        float shade = st.w;
        if (inp.box.w > 0.5) {
            // Edges are round and worn, more in some places than in others
            float rough_edge = body_noise(cut * 13.0).w;
            float limit = 0.45 * min(inp.box.x, min(inp.box.y, inp.box.z));
            float r = max(min((kind == 7u) ? 0.012 + 0.055 * rough_edge * rough_edge : 0.012, limit), px * 0.75);
            float3 d = max(inp.box.xyz - abs(p), float3(0.0, 0.0, 0.0));
            // The side that is looked at has no distance to itself
            float3 on = step(d, min(d.x, min(d.y, d.z)) + 1e-6);
            float3 t = (float3(1.0, 1.0, 1.0) - on) * saturate(1.0 - d / r);
            slope -= sign(p) * t * t * 0.9;
            shade += dot(t, t) * 0.35;
        }
        float sx = dot(slope, dpx), sy = dot(slope, dpy);
        N = normalize(N - (r1 * sx + r2 * sy) * inv);
        albedo *= max(1.0 + shade * 0.75, 0.25);
        roughness = saturate(roughness - shade * 0.12);
        // Rain: everything gets darker and shinier, and water stands in the low places
        float wet = saturate(u.post_params.z);
        if (wet > 0.0) {
            float3 flat_n = normalize(inp.world_norm);
            float3 ground = float3(inp.world_pos.x, 0.0, inp.world_pos.z);
            float low = body_noise(ground * 0.55).w * 0.62 + body_noise(ground * 1.7 + 5.3).w * 0.28 - shade * 0.10;
            float edge = 0.66 - 0.32 * wet;
            float water = smoothstep(edge, edge + 0.07, low) * smoothstep(0.90, 0.98, flat_n.y);
            albedo *= lerp(1.0 - 0.38 * wet, 0.30, water);
            roughness = lerp(lerp(roughness, 0.42, wet * 0.75), 0.10, water);
            N = normalize(lerp(N, flat_n, water * 0.96));
        }
    }
    // The structure fades before it gets smaller than a pixel
    float zoom = length(float3(u.vp_col0.y, u.vp_col1.y, u.vp_col2.y));
    float px = far * 2.0 / max(u.viewport_counts.y * zoom, 1.0);
    float fine = saturate(1.5 - px * 160.0);
    // Light shines through thin leaves
    float through = (kind == 10u) ? 0.55 : 0.0;
    if (kind > 0u && kind < 7u && fine > 0.0) {
        float4 st = surface_structure(kind, inp.figure.xyz, px) * fine;
        N = normalize(N - (st.xyz - N * dot(st.xyz, N)));
        float h = clamp(st.w * 400.0, -0.5, 0.5);
        albedo *= 1.0 + h * 0.30;
        roughness = saturate(roughness + h * 0.12);
    }
    roughness = max(roughness, 0.06);

    float3 sun_c = u.sun_color_ambient.rgb * (u.sun_dir_intensity.w * shadow);
    float3 lit = eval_ggx(N, V, sunL, albedo, roughness, metallic) * sun_c;
    if (kind == 1u) {
        float wrapped = saturate((dot(N, sunL) + 0.35) / 1.35) - saturate(dot(N, sunL));
        lit += albedo * float3(0.9, 0.28, 0.16) * sun_c * (max(wrapped, 0.0) * 0.31831 * open);
    }
    lit += albedo * sun_c * (through * saturate(-dot(N, sunL)) * 0.31831 * open);
    float graze = 1.0 - saturate(dot(N, V));

    float3 sky_c = u.sky_zenith_fog.rgb;
    float3 tint = lerp(float3(1.0, 1.0, 1.0), sky_c / max(dot(sky_c, float3(0.2126, 0.7152, 0.0722)), 1e-3), 0.3);
    float3 around = tint * u.sun_color_ambient.w;
    lit += albedo * (1.0 - metallic) * around * (lerp(0.45, 1.0, N.y * 0.5 + 0.5) * open);
    lit += albedo * (1.0 - metallic) * bounce * open;
    // What the surface mirrors: bright sky, a brighter horizon and dark ground, blurred on rough surfaces
    float3 R = reflect(-V, N);
    float blur = 0.12 + roughness * 0.75;
    float sky_part = smoothstep(-blur, blur, R.y + 0.05);
    float band = exp(-R.y * R.y * (14.0 - 11.0 * roughness)) * 0.8;
    float3 mirrored = around * (lerp(0.22, 1.25, sky_part) + band * sky_part);
    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float3 F = F0 + (max(float3(1.0, 1.0, 1.0) * (1.0 - roughness), F0) - F0) * pow(graze, 5.0);
    lit += mirrored * F * (open * open);
    if (kind == 2u || kind == 5u) lit += albedo * around * (graze * graze * graze * 0.5 * open);

    uint light_count = min((uint)u.viewport_counts.z, FLAT_LIGHTS_MAX);
    for (uint li = 0u; li < light_count; li++) {
        PointLightGpu l = lights[li];
        float3 toL = l.pos_radius.xyz - inp.world_pos;
        float dist2 = dot(toL, toL);
        float ratio = dist2 / max(l.pos_radius.w * l.pos_radius.w, 0.01);
        if (ratio < 1.0) {
            float win = 1.0 - ratio;
            float3 L = toL * rsqrt(max(dist2, 1e-4));
            if (dot(N, L) > 0.0) lit += eval_ggx(N, V, L, albedo, roughness, metallic) * l.color_intensity.rgb * (win * win / (dist2 + 0.55) * lerp(open, 1.0, 0.5) * lamp_reaches(li, l, inp.world_pos, normalize(inp.world_norm)));
            if (through > 0.0) lit += albedo * l.color_intensity.rgb * (through * saturate(-dot(N, L)) * 0.31831 * win * win / (dist2 + 0.55));
        }
    }
    return lit + albedo * inp.pbr_params.z + HIT_COLOR * (inp.pbr_params.w * graze * graze * graze);
}

// Light on a plain solid
float3 plain_light(VSOut inp) {
    float3 N = normalize(inp.world_norm);
    float3 V = normalize(u.camera_pos_time.xyz - inp.world_pos);
    float3 sunL = normalize(u.sun_dir_intensity.xyz);
    float3 albedo = inp.albedo;
    float ndl = max(dot(N, sunL), 0.0);
    float shadow = (((uint)u.svt_params.w & PORA_FLAG_VSM) != 0u) ? eval_vsm_smooth(inp.world_pos, N, sunL) : 1.0;
    float3 light = u.sun_color_ambient.rgb * (u.sun_dir_intensity.w * ndl * 0.31831 * shadow);

    // `ambient` is the strength alone and the sky only tints it, so shadows do not turn blue
    float3 bounce;
    float open = surroundings_open(inp, bounce);
    float3 sky_c = u.sky_zenith_fog.rgb;
    float3 tint = sky_c / max(dot(sky_c, float3(0.2126, 0.7152, 0.0722)), 1e-3);
    light += lerp(float3(1.0, 1.0, 1.0), tint, 0.3) * (u.sun_color_ambient.w * lerp(0.6, 1.0, N.y * 0.5 + 0.5)) * bounced(open, albedo) + bounce * open;

    uint light_count = min((uint)u.viewport_counts.z, FLAT_LIGHTS_MAX);
    for (uint li = 0u; li < light_count; li++) {
        PointLightGpu l = lights[li];
        float3 toL = l.pos_radius.xyz - inp.world_pos;
        float dist2 = dot(toL, toL);
        float ratio = dist2 / max(l.pos_radius.w * l.pos_radius.w, 0.01);
        if (ratio < 1.0) {
            float win = 1.0 - ratio;
            float facing = max(dot(N, toL) * rsqrt(max(dist2, 1e-4)), 0.0);
            if (facing > 0.0) light += l.color_intensity.rgb * (win * win * facing * 0.31831 / (dist2 + 0.55) * lamp_reaches(li, l, inp.world_pos, N));
        }
    }
    float edge = 1.0 - max(dot(N, V), 0.0);
    return albedo * (light + inp.pbr_params.z) + HIT_COLOR * (inp.pbr_params.w * edge * edge * edge);
}

// The light of games made with `pora new`, the same in the direct pass (Metal) and the pass with a separate tone
// mapper (browser, Vulkan, DX12). A white surface that faces the sun comes out at about 1.
float3 flat_light(VSOut inp) {
    // Browsers want these before any branch that differs between pixels
    float3 dpx = ddx(inp.figure.xyz), dpy = ddy(inp.figure.xyz), wx = ddx(inp.world_pos), wy = ddy(inp.world_pos);
    float3 lit;
    if (inp.figure.w > 0.5) lit = figure_light(inp, dpx, dpy, wx, wy);
    else lit = plain_light(inp);
    if (u.sky_zenith_fog.w <= 0.0) return lit;
    return lerp(u.sky_zenith_fog.rgb, lit, exp(-length(u.camera_pos_time.xyz - inp.world_pos) * u.sky_zenith_fog.w));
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

float sky_hash21(float2 p) {
    float2 q = frac(p * float2(127.1, 311.7));
    q += dot(q, q + 34.23);
    return frac(q.x * q.y);
}

float sky_vnoise(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u_sm = f * f * (3.0 - 2.0 * f);
    float a = sky_hash21(i);
    float b = sky_hash21(i + float2(1.0, 0.0));
    float c = sky_hash21(i + float2(0.0, 1.0));
    float d = sky_hash21(i + float2(1.0, 1.0));
    return lerp(lerp(a, b, u_sm.x), lerp(c, d, u_sm.x), u_sm.y);
}

float sky_fbm4(float2 p) {
    float sum = 0.0;
    float amp = 0.52;
    float2 q = p;
    [unroll]
    for (uint i = 0u; i < 4u; i++) {
        sum += amp * sky_vnoise(q);
        q = float2(q.x * 0.80 - q.y * 0.60, q.x * 0.60 + q.y * 0.80) * 2.04 + float2(11.3, -7.9);
        amp *= 0.50;
    }
    return sum;
}

// The sky of new 3D games in direction `d`: the sun or moon where the light comes from, clouds, and stars when it is dark.
// At the horizon it has the color that `fog` fades to.
float3 world_sky(float3 d, float px) {
    float3 base = u.sky_zenith_fog.rgb;
    float3 sunL = normalize(u.sun_dir_intensity.xyz);
    float3 sun_c = u.sun_color_ambient.rgb * u.sun_dir_intensity.w;
    float up = max(d.y, 0.0);
    float night = saturate(1.0 - dot(base, float3(0.2126, 0.7152, 0.0722)) * 10.0);
    float3 sky = base * lerp(1.0, lerp(0.60, 0.45, night), sqrt(up));

    float toward = dot(d, sunL);
    float size = lerp(0.016, 0.034, night);
    float off = acos(clamp(toward, -1.0, 1.0));
    float disc = saturate((size - off) / px + 0.5);
    float3 face = float3(1.0, 1.0, 1.0);
    if (disc > 0.0) face *= lerp(1.0, 0.55 + 0.9 * body_noise((d - sunL) * 75.0 + 3.1).w * body_noise((d - sunL) * 190.0).w * 2.0, night);
    float halo = exp(-off * 26.0) * 0.16 + exp(-off * 5.0) * 0.035;

    if (night > 0.0 && d.y > 0.0) {
        // At most one star in each cell of a grid in space
        float3 g = d * 95.0;
        float3 cell = floor(g);
        float h = sky_hash21(cell.xy + cell.z * 17.13), h2 = sky_hash21(cell.yz * 1.7 + cell.x * 3.7);
        if (h > 0.955) {
            float3 at = normalize(cell + 0.25 + 0.5 * float3(h2, frac(h2 * 7.3), frac(h2 * 13.7)));
            float spot = saturate(1.3 - length(d - at) / px);
            sky += float3(0.80, 0.88, 1.0) * (spot * night * (0.08 + 0.9 * pow(frac(h * 57.0), 5.0)) * (1.0 - disc) * smoothstep(0.02, 0.25, d.y));
        }
    }
    sky += sun_c * face * (disc * lerp(6.0, 0.55, night));

    float2 p = d.xz / (up + 0.22) * 1.15 + 5.0;
    float a = sky_fbm4(p), b = sky_fbm4(p * 3.1 + float2(4.2, -1.7));
    float cloud = smoothstep(0.40, 0.74, a * 0.76 + b * 0.26) * smoothstep(0.0, 0.22, d.y);
    // Thin edges let the light through, most of all near the sun
    float thin = 1.0 - cloud * 0.8;
    float3 lit = base * lerp(1.4, 0.75, night) + sun_c * ((lerp(0.16, 0.006, night) + 0.10 * exp(-off * 4.5)) * thin * (0.4 + b));
    sky = lerp(sky, lit, cloud * 0.92);
    return sky + sun_c * (halo * lerp(1.0, 0.35, cloud));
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

    uint flags = (uint)u.svt_params.w;
    if (u.player_pos_aura.w < 0.0) {
        // Plain sky in an exact color. The mark in alpha tells the HDR post pass to leave it alone
        if ((flags & PORA_FLAG_HDR_POST) != 0u) return float4(u.sky_zenith_fog.rgb, -1.0);
        return float4(linear_to_srgb(saturate(u.sky_zenith_fog.rgb)), 1.0);
    }

    float3 ahead = float3(u.vp_col0.w, u.vp_col1.w, u.vp_col2.w);
    if (wants_true_color(u.reserved0.z) && dot(ahead, ahead) > 0.25) {
        float3 right = float3(u.vp_col0.x, u.vp_col1.x, u.vp_col2.x), over = float3(u.vp_col0.y, u.vp_col1.y, u.vp_col2.y);
        float2 ndc = inp.uv * 2.0 - 1.0;
        float3 d = normalize(ahead + right * (ndc.x / dot(right, right)) + over * (ndc.y / dot(over, over)));
        float3 c = world_sky(d, 2.0 / (length(over) * max(u.viewport_counts.y, 1.0)));
        if ((flags & PORA_FLAG_HDR_POST) != 0u) return float4(c, -1.0);
        return float4(linear_to_srgb(saturate(c)), 1.0);
    }

    float2 sky_uv = inp.uv;
    float t = saturate(sky_uv.y * 1.15);
    float3 sky = lerp(u.sky_horizon_exp.rgb * 1.32, u.sky_zenith_fog.rgb, pow(t, 0.48));
    float t_sky = u.camera_pos_time.w * 0.008;
    float warm_key = saturate(u.sun_color_ambient.r - u.sun_color_ambient.g * 0.40);
    float2 cloud_p = float2((sky_uv.x - 0.5) * 4.2, pow(max(sky_uv.y, 0.04), 0.55) * 3.1) + float2(t_sky, t_sky * 0.28);
    float c_base = sky_fbm4(cloud_p);
    float c_detail = sky_fbm4(cloud_p * 2.35 + float2(4.2, -1.7));
    float cloud_dens = smoothstep(0.38, 0.78, c_base * 0.72 + c_detail * 0.28) * smoothstep(0.02, 0.26, sky_uv.y);
    float c_lit = saturate(sky_fbm4(cloud_p + float2(0.14, 0.18)) - c_base + 0.42);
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

    if ((flags & PORA_FLAG_HDR_POST) != 0u) {
        // Alpha = 0.0 marks sky so Pass 6 SSR skips sky pixels in 1 cycle!
        return float4(sky, 0.0);
    }
    if ((flags & 8192u) != 0u) {
        float exposure = (u.post_params.x > 0.01) ? u.post_params.x : max(u.sky_horizon_exp.w, 1.0);
        if (wants_true_color(u.reserved0.z)) return float4(true_color_srgb(sky * exposure), 1.0);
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
    bool skinned = false;
    if ((flags & PORA_FLAG_GPU_SKINNING) != 0u && unpack_instance_skin_base(inst.metal_emit_flash.w, bone_base)) {
        SkinWeightGpu sw = skin_weights[vid];
        BoneMatGpu b0 = bone_palettes[min(bone_base + sw.j0, MAX_SKIN_BONES - 1u)];
        BoneMatGpu b1 = bone_palettes[min(bone_base + sw.j1, MAX_SKIN_BONES - 1u)];
        BoneMatGpu b2 = bone_palettes[min(bone_base + sw.j2, MAX_SKIN_BONES - 1u)];
        BoneMatGpu b3 = bone_palettes[min(bone_base + sw.j3, MAX_SKIN_BONES - 1u)];
        apply_skin_4bones(local_pos, local_norm, sw.weights, b0, b1, b2, b3, local_pos, local_norm);
        skinned = true;
    }

    InstanceTurn turn = instance_turn(inst.pos_yaw.w, inst.metal_emit_flash.w);
    float3 scaled = local_pos * inst.scale_mesh.xyz;
    float3 rpos = turned(turn, scaled);
    float3 wpos = rpos + inst.pos_yaw.xyz;
    float3 inv_s = float3(1.0, 1.0, 1.0) / max(inst.scale_mesh.xyz, float3(1e-4, 1e-4, 1e-4));
    float3 sn_raw = local_norm * inv_s;
    float sn_len = length(sn_raw);
    float3 sn = (sn_len > 1e-5) ? (sn_raw / sn_len) : float3(0.0, 1.0, 0.0);
    float3 wnorm = normalize(turned(turn, sn));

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
    o.figure = float4(0.0, 0.0, 0.0, 0.0);
    o.box = float4(0.0, 0.0, 0.0, 0.0);
    if (!skinned && inst.albedo_rough.w >= 1.0 && wants_true_color(u.reserved0.z)) {
        // The whole part of the roughness names the surface
        o.pbr_params.x = max(frac(inst.albedo_rough.w), 0.05);
        o.uv_mesh_tag.x = 1.0;
        o.figure = float4(scaled, floor(inst.albedo_rough.w) + 1.0);
        // Mesh 40 is the box, see `RESERVED_MESH_SLOTS` in `packages/pora_game/scene.blood`
        o.box = float4(inst.scale_mesh.xyz * 0.5, (abs(inst.scale_mesh.w - 40.0) < 0.5) ? 1.0 : 0.0);
    }
    // 15 marks a sculpted thing: painted like a figure, but without joints
    if ((skinned || inst.albedo_rough.w >= 15.0) && wants_true_color(u.reserved0.z)) {
        PaintedVertex pv = painted_vertex(v.pos_u.w, v.norm_v.w);
        o.albedo = pv.color * inst.albedo_rough.rgb;
        o.pbr_params = float4(max(pv.roughness, 0.05), pv.metal, pv.glow * 1.8 + inst.metal_emit_flash.y, saturate(inst.metal_emit_flash.z));
        o.uv_mesh_tag.x = pv.open;
        o.figure = float4(skinned ? v.pos_u.xyz : scaled, pv.kind + 1.0);
        o.box = float4(0.0, 0.0, 0.0, -1.0);
    }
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
    float terrain_flag_k = 0.0;
    float terrain_puddle_k = 0.0;
    bool terrain_is_mire = false;
    float t_now = u.camera_pos_time.w;

    // Hoist screen-space derivatives in uniform control flow (WebGPU Tint uniformity + seam-free pre-frac UVs)
    uint mesh_id_u = (uint)(mesh_id_f + 0.5);
    bool is_terrain_m = (mesh_id_u <= W9_MESH_ID_TERRAIN_MIRE_CORE);
    bool is_water_m = (mesh_id_u == W9_MESH_ID_WATER_SURFACE_PLANE);
    float2 v_uv_raw = (is_terrain_m || is_water_m) ? (inp.world_pos.xz * 0.0625) : surf_uv;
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

    if (is_terrain_m) {
        // Wave 9 Rolling Open-World Terrain: matte grass/rock/earth + carved Gothic ashlar flagstones + mirror rain puddles
        float2 p_xz = inp.world_pos.xz;
        bool is_mire = (mesh_id_u == W9_MESH_ID_TERRAIN_MIRE_CORE);
        terrain_is_mire = is_mire;
        float slope = saturate(1.0 - N.y);
        float high_rock = smoothstep(10.5, 22.0, inp.world_pos.y);
        float rock_w = saturate(smoothstep(0.14, 0.40, slope) + high_rock * 0.65);
        float wl = is_mire ? 0.0 : -1.65;
        float n_moss = sky_vnoise(p_xz * 0.16 + float2(7.3, -3.1));
        float trail_k = 0.0;
        if (is_mire) {
            float w1 = 15.0 * sin(p_xz.y * 0.028);
            float w2 = 16.0 * cos(p_xz.x * 0.025 - 0.6);
            trail_k = 1.0 - smoothstep(2.2, 6.2, min(abs(p_xz.x - w1), abs(p_xz.y - w2)));
        } else {
            float bend_a = 14.0 * sin(p_xz.y * 0.024) + 5.5 * cos(p_xz.y * 0.061);
            float d_a = abs(p_xz.x - p_xz.y * 0.72 - bend_a);
            float bend_b = 12.0 * sin(p_xz.x * 0.027 + 1.1);
            float d_b = abs(p_xz.y + p_xz.x * 0.85 - bend_b);
            float d_main = min(d_a, d_b);
            float d_viad = abs(p_xz.x - (p_xz.y * 0.778 + 1.8 * sin(p_xz.y * 0.1745)));
            float viad_span = (1.0 - smoothstep(2.0, 6.5, p_xz.y)) * smoothstep(-52.0, -36.0, p_xz.y);
            float d_trail = min(d_main, lerp(99.0, d_viad, viad_span));
            trail_k = 1.0 - smoothstep(1.8, 5.2, d_trail + (n_moss - 0.5) * 1.15);
        }
        float shore_mud = 1.0 - smoothstep(wl - 0.15, wl + 1.15, inp.world_pos.y);
        float wet_k = (1.0 - smoothstep(wl - 0.15, wl + (is_mire ? 0.85 : 1.30), inp.world_pos.y)) * (is_mire ? 0.90 : 0.72);
        float3 grass_c = is_mire ? float3(0.032, 0.088, 0.048) : float3(0.048, 0.112, 0.040);
        float3 rock_c = float3(0.115, 0.122, 0.138);
        float3 mud_c = is_mire ? float3(0.038, 0.044, 0.038) : float3(0.072, 0.064, 0.052);
        float micro = sky_vnoise(p_xz * 1.4);
        albedo = lerp(grass_c, mud_c, max(shore_mud, trail_k * 0.85) * 0.72);
        albedo = lerp(albedo, rock_c, rock_w) * lerp(0.84, 1.14, micro);
        roughness = (wet_k > 0.05) ? lerp(0.82, 0.12, wet_k * 0.85) : 0.84;
        metallic = lerp(0.0, 0.04, wet_k);

        float dist_sanct = length(p_xz);
        float sanct_k = 1.0 - smoothstep(3.2, 9.5, dist_sanct + (n_moss - 0.5) * 3.8);
        float cause_k = smoothstep(0.30, 0.64, trail_k) * (is_mire ? 0.58 : 0.68);
        float flat_ok = 1.0 - smoothstep(0.18, 0.36, slope);
        float flag_k = saturate(max(sanct_k, cause_k) * flat_ok);
        terrain_flag_k = flag_k;

        float terrain_mortar = 0.0;
        if (flag_k > 0.01) {
            float2 tile_uv = p_xz * float2(0.82, 1.28);
            float row_i = floor(tile_uv.y);
            float2 stag_uv = float2(tile_uv.x + frac(row_i * 0.5) * 0.5, tile_uv.y);
            float2 tile_id = floor(stag_uv);
            float2 f = frac(stag_uv);
            float t_rnd = sky_hash21(tile_id);
            if (t_rnd > 0.56) {
                tile_id += float2((f.x < 0.5) ? 0.0 : 17.3, 3.1);
                f.x = frac(f.x * 2.0);
                t_rnd = sky_hash21(tile_id);
            } else if (t_rnd < 0.22) {
                tile_id += float2(5.7, (f.y < 0.5) ? 0.0 : 19.1);
                f.y = frac(f.y * 2.0);
                t_rnd = sky_hash21(tile_id);
            }
            float edge_d = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
            float mortar = 1.0 - smoothstep(0.018, 0.048, edge_d);
            float bevel_band = (1.0 - smoothstep(0.018, 0.145, edge_d)) * (1.0 - mortar * 0.45);
            float bx = (1.0 - smoothstep(0.018, 0.145, 1.0 - f.x)) - (1.0 - smoothstep(0.018, 0.145, f.x));
            float bz = (1.0 - smoothstep(0.018, 0.145, 1.0 - f.y)) - (1.0 - smoothstep(0.018, 0.145, f.y));
            float slab_v2 = sky_hash21(tile_id + float2(31.7, 11.3));
            float3 slate_col = float3(
                lerp(0.055, 0.115, t_rnd),
                lerp(0.064, 0.128, t_rnd * 0.85 + slab_v2 * 0.15),
                lerp(0.080, 0.152, t_rnd * 0.70 + slab_v2 * 0.30)
            );
            float grain = sky_vnoise(p_xz * 3.8 + tile_id * 1.7);
            float crack_w = abs(sin((p_xz.x * 2.1 + p_xz.y * 1.7) * 2.6 + grain * 5.2 + t_rnd * 6.2831853));
            float crack = (1.0 - smoothstep(0.0, 0.045, crack_w)) * step(0.68, slab_v2) * (1.0 - mortar) * smoothstep(0.45, 0.85, grain);
            float3 mortar_moss = lerp(float3(0.016, 0.018, 0.022), float3(0.024, 0.044, 0.028), smoothstep(0.32, 0.78, n_moss));
            float3 flag_alb = lerp(slate_col * lerp(0.82, 1.14, grain) * (1.0 - crack * 0.24), mortar_moss, mortar);
            float flag_rough = lerp(lerp(0.44, 0.68, grain), 0.92, mortar);
            albedo = lerp(albedo, flag_alb, flag_k);
            roughness = lerp(roughness, flag_rough, flag_k);
            N = normalize(N + float3(bx, 0.0, bz) * (0.48 * bevel_band * flag_k));
            terrain_mortar = mortar * flag_k;
        }

        if (flag_k > 0.01 || is_mire) {
            float p_n = sky_fbm4(p_xz * 0.12);
            float hollow_bias = flag_k * 0.08 + terrain_mortar * 0.09 + (is_mire ? 0.11 : 0.0);
            float flat_p = 1.0 - smoothstep(0.14, 0.32, slope);
            terrain_puddle_k = smoothstep(0.53, 0.67, p_n + hollow_bias) * flat_p * (is_mire ? 1.0 : saturate(flag_k * 1.15 + wet_k * 0.5));
        }
        if (terrain_puddle_k > 0.0) {
            N = normalize(lerp(N, float3(0.0, 1.0, 0.0), terrain_puddle_k * 0.96));
            albedo *= lerp(1.0, 0.35, terrain_puddle_k);
            roughness = lerp(roughness, 0.032, terrain_puddle_k);
            puddle_ssr = max(puddle_ssr, terrain_puddle_k * 0.96);
        }
    } else if (is_water_m) {
        // Wave 9 Rippled Mirror Water surface
        float wt = u.camera_pos_time.w;
        float rx = sin(inp.world_pos.x * 1.1 + wt * 1.8) * 0.035 + cos(inp.world_pos.z * 2.3 - wt * 1.4) * 0.02;
        float rz = cos(inp.world_pos.z * 1.3 + wt * 1.6) * 0.035 + sin(inp.world_pos.x * 2.1 + wt * 1.2) * 0.02;
        N = normalize(float3(rx, 1.0, rz));
        float fres = pow(1.0 - max(dot(N, V), 0.0), 4.0);
        albedo = lerp(float3(0.004, 0.012, 0.018), float3(0.018, 0.042, 0.056), fres);
        roughness = 0.048;
        metallic = 0.18;
        puddle_ssr = 0.96;
    } else if (mesh_id_u == W9_MESH_ID_HERO_BODY || mesh_id_u == W9_MESH_ID_HERO_ARMOR_HEAVY_OVERLAY) {
        albedo = lerp(float3(0.058, 0.068, 0.088), albedo * 0.38 + float3(0.035, 0.042, 0.058), 0.38);
        metallic = 0.86;
        roughness = clamp(roughness * 0.45 + 0.18, 0.24, 0.40);
        if (mesh_id_u == W9_MESH_ID_HERO_BODY) {
            float hero_rel_y = inp.world_pos.y - (u.player_pos_aura.y - 0.96);
            float visor_slit = smoothstep(1.66, 1.70, hero_rel_y) * (1.0 - smoothstep(1.73, 1.77, hero_rel_y));
            float front_face = pow(saturate(dot(N, float3(0.0, 0.15, -1.0)) * 0.65 + 0.35), 2.2);
            float slit_m = saturate(visor_slit * front_face * 1.25);
            albedo = lerp(albedo, float3(0.008, 0.010, 0.014), slit_m);
            roughness = lerp(roughness, 0.90, slit_m);
            metallic = lerp(metallic, 0.15, slit_m);
            emissive = lerp(emissive, 0.0, slit_m);
        }
    } else if (mesh_id_u == W9_MESH_ID_HERO_CAPE_XPBD) {
        albedo = float3(0.145, 0.018, 0.024);
        roughness = 0.88;
        metallic = 0.0;
    } else if (mesh_id_u >= W9_MESH_ID_WEAPON_GREATSWORD && mesh_id_u <= W9_MESH_ID_WEAPON_WAR_HAMMER) {
        metallic = (mesh_id_u == W9_MESH_ID_WEAPON_ARCANE_STAFF) ? 0.32 : 0.92;
        roughness = (mesh_id_u == W9_MESH_ID_WEAPON_ARCANE_STAFF) ? 0.34 : 0.22;
        if (mesh_id_u == W9_MESH_ID_WEAPON_ARCANE_STAFF) emissive = max(emissive, 0.85);
    } else if (mesh_id_u == W9_MESH_ID_LOOT_DROP_RELIC) {
        float rel_h = saturate(inp.uv_mesh_tag.y);
        float fade = 1.0 - smoothstep(0.05, 0.95, rel_h);
        float fres = pow(1.0 - max(dot(N, V), 0.0), 1.85);
        albedo = inp.albedo * lerp(0.45, 1.25, fade);
        emissive = max(emissive, fade * (1.2 + fres * 2.6));
        roughness = 0.10;
    } else if (mesh_id_u == W9_MESH_ID_HERO_AURA_RUNE_RING) {
        if (inp.albedo.r > 0.85 && inp.albedo.b < 0.25) {
            float2 fp = inp.world_pos.xz * 2.4;
            float w1 = sky_vnoise(fp + float2(t_now * 2.6, -t_now * 1.9));
            float w2 = sky_vnoise(fp * 2.2 + float2(w1 * 1.8 - t_now * 3.1, w1 * 1.4 + t_now * 2.2));
            float wisp = saturate(w1 * 0.45 + w2 * 0.55);
            float fres = pow(1.0 - max(dot(N, V), 0.0), 1.45);
            float core_k = saturate(smoothstep(0.32, 0.82, wisp) * (1.0 - fres * 0.45) + 0.18);
            albedo = lerp(float3(0.95, 0.14, 0.02), float3(1.0, 0.58, 0.12), core_k);
            emissive = max(emissive, lerp(1.8, 3.6, core_k * 0.72 + wisp * 0.28));
            roughness = 0.08;
        } else {
            float edge = pow(1.0 - max(dot(N, V), 0.0), 1.6);
            emissive = max(emissive, 1.85 + edge * 2.4);
            roughness = 0.10;
        }
    } else if (mesh_id_u == W9_MESH_ID_PROJECTILE_SPELL_ORB) {
        float edge = pow(1.0 - max(dot(N, V), 0.0), 1.6);
        emissive = max(emissive, 0.50 + edge * 1.65);
        roughness = 0.10;
    } else if (mesh_id_u == W9_MESH_ID_ENEMY_ASH_STALKER) {
        albedo = lerp(float3(0.032, 0.028, 0.030), float3(0.36, 0.32, 0.25), smoothstep(0.45, 0.85, N.y) * 0.35);
        roughness = 0.62;
        metallic = 0.06;
        if (emissive > 0.5) {
            float e_crack = 1.0 - smoothstep(0.0, 0.16, abs(sin(inp.world_pos.x * 2.8 + sin(inp.world_pos.z * 4.0 + inp.world_pos.y * 3.3))));
            floor_emit_col += float3(1.0, 0.36, 0.04) * (e_crack * 2.8);
            floor_emissive = 1.0;
        }
    } else if (mesh_id_u == W9_MESH_ID_ENEMY_DREAD_RAVAGER) {
        albedo = lerp(float3(0.032, 0.028, 0.030), float3(0.36, 0.32, 0.25), smoothstep(0.35, 0.82, N.y) * 0.52);
        roughness = 0.58;
        metallic = 0.18;
        if (emissive > 0.5) {
            float e_crack = 1.0 - smoothstep(0.0, 0.16, abs(sin(inp.world_pos.x * 2.8 + sin(inp.world_pos.z * 4.0 + inp.world_pos.y * 3.3))));
            floor_emit_col += float3(1.0, 0.36, 0.04) * (e_crack * 2.8);
            floor_emissive = 1.0;
        }
    } else if (mesh_id_u == W9_MESH_ID_BOSS_BRIMSTONE_COLOSSUS) {
        float3 fp = inp.world_pos * 1.65 + float3(0.0, u.camera_pos_time.w * 0.18, 0.0);
        float crack = 1.0 - smoothstep(0.0, 0.11, abs(sin(fp.x + sin(fp.z * 1.4 + fp.y * 1.1))));
        albedo = lerp(float3(0.024, 0.024, 0.028), float3(0.98, 0.28, 0.03), crack);
        roughness = lerp(0.68, 0.26, crack);
        metallic = lerp(0.24, 0.04, crack);
        emissive = max(emissive, crack * 1.8);
    } else if (mesh_id_u == W9_MESH_ID_ENEMY_MIRE_WRAITH) {
        float rim_w = pow(1.0 - max(dot(N, V), 0.0), 1.9);
        albedo = lerp(float3(0.06, 0.12, 0.14), float3(0.18, 0.86, 0.72), rim_w);
        emissive = max(emissive, rim_w * 1.6);
        roughness = 0.45;
    } else if (mesh_id_u == W9_MESH_ID_GNARLED_PINE_TREE || mesh_id_u == W9_MESH_ID_SWAMP_CYPRESS_TREE || mesh_id_u == W9_MESH_ID_SWAYING_GRASS_REEDS) {
        albedo = float3(0.022, 0.046, 0.028);
        roughness = 0.84;
        metallic = 0.0;
    } else if (mesh_id_u == W9_MESH_ID_CAMPFIRE_HEARTH) {
        float ember = smoothstep(0.0, 0.45, N.y) * saturate(0.65 + 0.35 * sin(u.camera_pos_time.w * 7.0 + inp.world_pos.x * 5.0));
        albedo = lerp(albedo, float3(0.98, 0.26, 0.02), ember * 0.85);
        emissive = max(emissive, ember * 3.2);
    } else if (mesh_id_u == W9_MESH_ID_BIOLUM_MONOLITH) {
        float band = 1.0 - smoothstep(0.0, 0.08, abs(sin(inp.world_pos.y * 2.8 + inp.world_pos.x * 2.2 + inp.world_pos.z * 2.0)));
        albedo = lerp(float3(0.025, 0.034, 0.044), float3(0.08, 0.88, 0.66), band);
        roughness = lerp(0.14, 0.09, band);
        metallic = lerp(0.18, 0.08, band);
        emissive = max(emissive, band * 2.2);
    } else if (mesh_id_u == W9_MESH_ID_ERODED_AQUEDUCT_ARCH || mesh_id_u == W9_MESH_ID_RUINED_SHRINE_PILLAR) {
        float course = smoothstep(0.03, 0.08, abs(frac(inp.world_pos.y * 0.72) - 0.5));
        albedo = float3(0.115, 0.128, 0.145) * lerp(0.72, 1.02, course);
        roughness = clamp(lerp(0.90, roughness, course), 0.68, 0.96);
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

    if (mode < 0.5 && wants_true_color(u.reserved0.z)) {
        float3 lit = flat_light(inp);
        if ((flags & PORA_FLAG_HDR_POST) != 0u) return float4(lit, 0.0);
        return float4(true_color_srgb(lit * ((u.post_params.x > 0.01) ? u.post_params.x : 1.0)), 1.0);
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
    if (is_terrain_m && !terrain_is_mire && terrain_flag_k > 0.05 && combined_shadow > 0.01 && u.svt_params.z > 0.5) {
        float2 rel_w = inp.world_pos.xz - float2(-4.5, -5.0);
        float2 rot_w = float2(rel_w.x * 0.86 - rel_w.y * 0.51, rel_w.x * 0.51 + rel_w.y * 0.86);
        float env_w = exp(-dot(rel_w * float2(0.24, 0.30), rel_w * float2(0.24, 0.30)));
        if (env_w > 0.05) {
            float rib_v = lerp(0.72, 1.0, smoothstep(0.10, 0.42, abs(rot_w.x)));
            float rib_h = lerp(0.78, 1.0, smoothstep(0.12, 0.46, abs(rot_w.y)));
            float3 glass_col = lerp(float3(0.40, 0.64, 0.98), float3(0.86, 0.62, 0.32), smoothstep(-2.4, 2.4, rot_w.x) * 0.42);
            direct += glass_col * (env_w * rib_v * rib_h * terrain_flag_k * (0.35 + 0.30 * terrain_puddle_k) * combined_shadow * u.sun_dir_intensity.w * 0.14);
        }
    }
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
    ambient += spec_ibl + lerp(u.sky_horizon_exp.rgb, float3(0.35, 0.55, 0.85), 0.4) * fresnel_rim * 0.14 * gtao;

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
        float3 fis_best = float3(0.0, 0.0, 0.0);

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
                    if (is_terrain_m && light_cracks_ground(l)) {
                        float2 d_vec = inp.world_pos.xz - l.pos_radius.xz;
                        float d_xz = length(d_vec);
                        if (d_xz < 7.5) {
                            float rad_fade = 1.0 - smoothstep(1.2, 7.5, d_xz);
                            float ang_f = atan2(d_vec.y, (abs(d_vec.x) < 1e-4 && abs(d_vec.y) < 1e-4) ? 1e-4 : d_vec.x);
                            float warp = (sky_vnoise(inp.world_pos.xz * 1.15) - 0.5) * 1.35 + (sky_vnoise(inp.world_pos.xz * 2.8 + float2(4.1, -2.3)) - 0.5) * 0.45;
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
                            fis_best = max(fis_best, lerp(float3(1.0, 0.30, 0.03), float3(1.0, 0.88, 0.45), hot_core) * (fis * 5.8));
                        }
                    }
                    float3 toL = l.pos_radius.xyz - inp.world_pos;
                    float dist2 = dot(toL, toL);
                    float radius = max(light_radius(l), 0.1);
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
        floor_emit_col += fis_best;
        if (dot(fis_best, fis_best) > 0.0) floor_emissive = 1.0;
        if (valid_tiles > 0.0) {
            pt_total = (res_accum / valid_tiles) * 1.18;
            heat = log2(1.0 + (irrad_heat / valid_tiles) * 3.5);
        }
    } else if (is_esports) {
        // Few lights with fast Lambert + Blinn-Phong specular
        uint cap_l = min(light_count, SHADED_LIGHTS_ESPORTS);
        for (uint li = 0u; li < cap_l; li++) {
            PointLightGpu l = lights[li];
            float3 toL = l.pos_radius.xyz - inp.world_pos;
            float dist2 = dot(toL, toL);
            float radius = max(light_radius(l), 0.1);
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
        uint cap_l = min(light_count, SHADED_LIGHTS_MAX);
        for (uint li = 0u; li < cap_l; li++) {
            PointLightGpu l = lights[li];
            if (is_terrain_m && light_cracks_ground(l)) {
                float2 d_vec = inp.world_pos.xz - l.pos_radius.xz;
                float d_xz = length(d_vec);
                if (d_xz < 7.5) {
                    float rad_fade = 1.0 - smoothstep(1.2, 7.5, d_xz);
                    float ang_f = atan2(d_vec.y, (abs(d_vec.x) < 1e-4 && abs(d_vec.y) < 1e-4) ? 1e-4 : d_vec.x);
                    float warp = (sky_vnoise(inp.world_pos.xz * 1.15) - 0.5) * 1.35 + (sky_vnoise(inp.world_pos.xz * 2.8 + float2(4.1, -2.3)) - 0.5) * 0.45;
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
                    floor_emit_col += lerp(float3(1.0, 0.30, 0.03), float3(1.0, 0.88, 0.45), hot_core) * (fis * 5.8);
                    floor_emissive = 1.0;
                }
            }
            float3 toL = l.pos_radius.xyz - inp.world_pos;
            float dist2 = dot(toL, toL);
            float radius = max(light_radius(l), 0.1);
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

    pt_total *= lerp(0.32, 1.0, gtao);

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
    float fres_hit = 1.0 - max(dot(N, V), 0.0);
    float flash_rim = fres_hit * fres_hit * fres_hit;
    float3 hdr = direct + ambient + pt_total
        + albedo * emissive
        + floor_emit_col * floor_emissive
        + float3(0.95, 0.24, 0.08) * (flash * flash_rim * 0.65);

    // Wave 7 CompetitiveEsports crisp silhouette contrast rim on Wave 9 combatants
    uint es_mid = (uint)(mesh_id_f + 0.5);
    if (is_esports) {
        float rim_c = pow(1.0 - max(dot(N, V), 0.0), 2.35);
        if (es_mid == W9_MESH_ID_HERO_BODY || es_mid == W9_MESH_ID_HERO_ARMOR_HEAVY_OVERLAY) {
            hdr += float3(0.24, 0.88, 1.0) * (rim_c * 0.58);
        } else if (es_mid >= W9_MESH_ID_ENEMY_ASH_STALKER && es_mid <= W9_MESH_ID_ENEMY_MIRE_WRAITH) {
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
    if (u.ground_color_mode.w < 0.5 && wants_true_color(u.reserved0.z)) {
        if (has_rich_light()) return float4(flat_light(inp), 0.0);
        return float4(true_color_srgb(flat_light(inp) * ((u.post_params.x > 0.01) ? u.post_params.x : 1.0)), 1.0);
    }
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
    uint m_id = (uint)(mesh_id_f + 0.5);
    if (m_id <= W9_MESH_ID_TERRAIN_MIRE_CORE) {
        float slope = saturate(1.0 - N.y);
        float rock_w = smoothstep(0.16, 0.42, slope);
        float3 grass_c = (m_id == W9_MESH_ID_TERRAIN_MIRE_CORE) ? float3(0.075, 0.125, 0.078) : float3(0.12, 0.155, 0.082);
        albedo = lerp(grass_c, float3(0.15, 0.15, 0.16), rock_w);
        roughness = 0.82;
        metallic = 0.02;
    } else if (m_id == W9_MESH_ID_WATER_SURFACE_PLANE) {
        float fres = pow(1.0 - max(dot(N, V), 0.0), 3.5);
        albedo = lerp(float3(0.02, 0.06, 0.07), float3(0.10, 0.22, 0.28), fres);
        roughness = 0.06;
        metallic = 0.25;
    } else if (m_id == W9_MESH_ID_HERO_BODY || m_id == W9_MESH_ID_HERO_ARMOR_HEAVY_OVERLAY) {
        albedo = lerp(albedo * 0.82, float3(0.75, 0.82, 0.92), 0.22);
        metallic = 0.86;
        roughness = 0.28;
    } else if (m_id >= W9_MESH_ID_WEAPON_GREATSWORD && m_id <= W9_MESH_ID_WEAPON_WAR_HAMMER) {
        metallic = (m_id == W9_MESH_ID_WEAPON_ARCANE_STAFF) ? 0.30 : 0.92;
        roughness = 0.24;
        if (m_id == W9_MESH_ID_WEAPON_ARCANE_STAFF) emissive = 1.2;
    } else if (m_id == W9_MESH_ID_BOSS_BRIMSTONE_COLOSSUS) {
        float crack = 1.0 - smoothstep(0.0, 0.11, abs(sin(inp.world_pos.x * 1.65 + sin(inp.world_pos.z * 2.1 + inp.world_pos.y * 1.6))));
        albedo = lerp(float3(0.024, 0.024, 0.028), float3(0.98, 0.28, 0.03), crack);
        roughness = lerp(0.68, 0.26, crack);
        metallic = lerp(0.24, 0.04, crack);
        emissive = max(emissive, crack * 1.8);
    } else if (m_id >= W9_MESH_ID_ENEMY_ASH_STALKER && m_id <= W9_MESH_ID_ENEMY_MIRE_WRAITH) {
        albedo = (m_id == W9_MESH_ID_ENEMY_MIRE_WRAITH) ? float3(0.10, 0.36, 0.34) : float3(0.28, 0.08, 0.075);
        roughness = 0.38;
    } else if (m_id == W9_MESH_ID_CAMPFIRE_HEARTH) {
        float ember = smoothstep(0.0, 0.45, N.y);
        albedo = lerp(albedo, float3(0.98, 0.26, 0.02), ember);
        emissive = max(emissive, ember * 3.2);
    } else if (m_id == W9_MESH_ID_BIOLUM_MONOLITH) {
        float band = 1.0 - smoothstep(0.0, 0.08, abs(sin(inp.world_pos.y * 2.8 + inp.world_pos.x * 2.2 + inp.world_pos.z * 2.0)));
        albedo = lerp(float3(0.025, 0.034, 0.044), float3(0.08, 0.88, 0.66), band);
        roughness = lerp(0.14, 0.09, band);
        metallic = lerp(0.18, 0.08, band);
        emissive = max(emissive, band * 2.2);
    } else if (m_id == W9_MESH_ID_HERO_AURA_RUNE_RING || m_id == W9_MESH_ID_LOOT_DROP_RELIC || m_id == W9_MESH_ID_PROJECTILE_SPELL_ORB) {
        emissive = max(emissive, 2.2);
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

    // The five lights that reach the view best, with fast quadratic falloff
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

    float fres_e = 1.0 - max(dot(N, V), 0.0);
    float rim_c = pow(fres_e, 2.3);
    float flash_rim_e = fres_e * fres_e * fres_e;
    float3 hdr = direct + ambient + pt_total + albedo * emissive + extra_emit
        + float3(0.95, 0.24, 0.08) * (flash * flash_rim_e * 0.65);
    if (m_id == W9_MESH_ID_HERO_BODY || m_id == W9_MESH_ID_HERO_ARMOR_HEAVY_OVERLAY) {
        hdr += float3(0.24, 0.90, 1.0) * (rim_c * 0.65);
    } else if (m_id >= W9_MESH_ID_ENEMY_ASH_STALKER && m_id <= W9_MESH_ID_ENEMY_MIRE_WRAITH) {
        hdr += float3(1.0, 0.30, 0.14) * (rim_c * 0.58);
    }

    float exposure = (u.post_params.x > 0.01) ? u.post_params.x : max(u.sky_horizon_exp.w, 1.0);
    return float4(agx_tonemap_srgb(hdr * (exposure * 1.24)), 1.0);
}
