// Pora Engine — Single-Source Khronos Slang 3D PBR + Filmic Shader (`shaders/arena_pbr.slang`)
// Compiles offline via `slangc` to:
//   - Metal Shading Language (MSL -> .metallib) for macOS / iOS
//   - WebGPU Shading Language (WGSL) for Browser WASM32 + WebGPU
//   - Vulkan SPIR-V 1.6 (.spv) for Linux / Windows / Android
//   - DirectX 12 HLSL SM 6.6+ (.hlsl / .dxil) for Windows
//
// Byte-aligned 1:1 with Blood `@repr(C, nopad) @derive(abi.C, abi.Metal, abi.Wgsl, abi.Hlsl)` PODs.

struct FrameUniforms {
    float4 vp_col0;
    float4 vp_col1;
    float4 vp_col2;
    float4 vp_col3;
    float4 sun_vp_col0;
    float4 sun_vp_col1;
    float4 sun_vp_col2;
    float4 sun_vp_col3;
    float4 camera_pos_time;
    float4 sun_dir_intensity;
    float4 sun_color_ambient;
    float4 sky_zenith_fog;
    float4 sky_horizon_exp;
    float4 ground_color_mode;
    float4 viewport_counts;
    float4 player_pos_aura;
    float4 post_params;
    float4 gi_vsm_params;
    float4 svt_params;
    float4 reserved0;
};

struct DrawInstance {
    float4 pos_yaw;
    float4 scale_mesh;
    float4 albedo_rough;
    float4 metal_emit_flash;
};

struct PointLightGpu {
    float4 pos_radius;
    float4 color_intensity;
};

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u : register(b0, space0);
[[vk::binding(1, 0)]] StructuredBuffer<DrawInstance> instances : register(t1, space0);
[[vk::binding(2, 0)]] StructuredBuffer<PointLightGpu> lights : register(t2, space0);

struct VertexIn {
    float3 pos : POSITION;
    float3 norm : NORMAL;
};

struct VSOut {
    float4 clip_pos : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 world_norm : TEXCOORD1;
    float3 albedo : TEXCOORD2;
    float4 pbr_params : TEXCOORD3; // roughness, metallic, emissive, flash
    float2 mesh_cluster : TEXCOORD4; // mesh_id, cluster_tag
};

struct SkyOut {
    float4 clip_pos : SV_Position;
    float2 uv : TEXCOORD0;
};

float3 filmic_tonemap(float3 col_in) {
    float3 x = max(col_in, float3(0.0, 0.0, 0.0));
    float luma = dot(x, float3(0.2126, 0.7152, 0.0722));
    x = lerp(x, float3(luma, luma, luma), saturate((luma - 2.5) * 0.10));
    float3 num = x * (2.51 * x + 0.03);
    float3 den = x * (2.43 * x + 0.59) + 0.14;
    return saturate(num / max(den, float3(1e-5, 1e-5, 1e-5)));
}

float3 linear_to_srgb(float3 c) {
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(max(c, float3(0.0, 0.0, 0.0)), float3(1.0 / 2.4, 1.0 / 2.4, 1.0 / 2.4)) - 0.055;
    return float3(
        c.x <= 0.0031308 ? lo.x : hi.x,
        c.y <= 0.0031308 ? lo.y : hi.y,
        c.z <= 0.0031308 ? lo.z : hi.z
    );
}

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
    if (mode > 4.5) return float4(0.06, 0.07, 0.10, 1.0);
    float t = saturate(inp.uv.y * 1.1);
    float3 sky = lerp(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, pow(t, 0.6));
    float d = length(inp.uv - float2(0.76, 0.84));
    sky += u.sun_color_ambient.rgb * exp(-d * 7.5) * 0.55;
    return float4(linear_to_srgb(filmic_tonemap(sky * u.sky_horizon_exp.w)), 1.0);
}

[shader("vertex")]
VSOut arena_vs(VertexIn v, uint iid : SV_InstanceID) {
    DrawInstance inst = instances[iid];
    float yaw = inst.pos_yaw.w;
    float s = sin(yaw);
    float c = cos(yaw);
    float3 scaled = v.pos * inst.scale_mesh.xyz;
    float3 rpos = float3(scaled.x * c + scaled.z * s, scaled.y, -scaled.x * s + scaled.z * c);
    float3 wpos = rpos + inst.pos_yaw.xyz;
    float3 inv_s = float3(1.0, 1.0, 1.0) / max(inst.scale_mesh.xyz, float3(1e-4, 1e-4, 1e-4));
    float3 sn = normalize(v.norm * inv_s);
    float3 wnorm = normalize(float3(sn.x * c + sn.z * s, sn.y, -sn.x * s + sn.z * c));

    // Column-major matrix-vector multiply matching Blood Mat4
    float4 clip = u.vp_col0 * wpos.x + u.vp_col1 * wpos.y + u.vp_col2 * wpos.z + u.vp_col3;

    VSOut o;
    o.clip_pos = clip;
    o.world_pos = wpos;
    o.world_norm = wnorm;
    o.albedo = inst.albedo_rough.rgb;
    o.pbr_params = float4(
        clamp(inst.albedo_rough.w, 0.05, 0.99),
        saturate(inst.metal_emit_flash.x),
        inst.metal_emit_flash.y,
        saturate(inst.metal_emit_flash.z)
    );
    o.mesh_cluster = float2(inst.scale_mesh.w, inst.metal_emit_flash.w);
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
    float floor_emissive = 0.0;
    float3 floor_emit_col = float3(0.0, 0.0, 0.0);

    if (inp.mesh_cluster.x > 4.5) {
        float2 tile_uv = inp.world_pos.xz * 0.5;
        float2 f = frac(tile_uv);
        float seam = smoothstep(0.02, 0.05, min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)));
        float checker = abs(fmod(floor(tile_uv.x) + floor(tile_uv.y), 2.0));
        albedo = albedo * lerp(0.84, 1.12, checker) * lerp(0.40, 1.0, seam);
        roughness = lerp(0.85, roughness, seam);
        float r_dist = length(inp.world_pos.xz);
        float ring = exp(-pow((r_dist - 8.5) * 6.5, 2.0)) + exp(-pow((r_dist - 15.5) * 5.5, 2.0));
        albedo = lerp(albedo, float3(0.55, 0.42, 0.22), ring * 0.65);
        metallic = lerp(metallic, 0.80, ring * 0.65);
        roughness = lerp(roughness, 0.26, ring * 0.65);
        float cd = length(inp.world_pos.xz);
        albedo *= lerp(0.45, 1.0, smoothstep(1.2, 2.8, cd));
        float hd = length(inp.world_pos.xz - u.player_pos_aura.xz);
        albedo *= lerp(0.38, 1.0, smoothstep(0.32, 1.05, hd));
        floor_emissive = exp(-pow((hd - u.player_pos_aura.w) * 4.0, 2.0)) * 1.15;
        floor_emit_col = float3(0.14, 0.72, 1.0);
    }

    float mode = u.ground_color_mode.w;
    if (mode > 0.5 && mode < 1.5) return float4(linear_to_srgb(saturate(albedo)), 1.0);
    if (mode > 1.5 && mode < 2.5) return float4(N * 0.5 + 0.5, 1.0);
    if (mode > 2.5 && mode < 3.5) {
        float d = saturate(length(u.camera_pos_time.xyz - inp.world_pos) / 48.0);
        return float4(1.0 - d, 1.0 - d, 1.0 - d, 1.0);
    }
    if (mode > 4.5 && mode < 5.5) {
        uint cid = (uint)max(0.0, floor(inp.mesh_cluster.y + 0.5)) * 977u + (uint)max(0.0, floor(inp.mesh_cluster.x + 0.5)) * 131u;
        int cx = (int)floor(inp.world_pos.x * 0.5);
        int cz = (int)floor(inp.world_pos.z * 0.5);
        uint h = (cid ^ ((uint)(cx * 73856093) ^ (uint)(cz * 19349663))) * 747796405u + 2891336453u;
        h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
        h = (h >> 22u) ^ h;
        float3 c = float3(0.28 + 0.68 * (float)(h & 255u) / 255.0, 0.28 + 0.68 * (float)((h >> 8u) & 255u) / 255.0, 0.28 + 0.68 * (float)((h >> 16u) & 255u) / 255.0);
        float shade = 0.45 + 0.55 * max(dot(N, normalize(u.sun_dir_intensity.xyz)), 0.0);
        return float4(c * shade, 1.0);
    }
    if (mode > 5.5 && mode < 6.5) {
        float ndl = max(dot(N, normalize(u.sun_dir_intensity.xyz)), 0.0);
        return float4(ndl, ndl, ndl, 1.0);
    }
    if (mode > 6.5 && mode < 7.5) {
        float hemi_gi = N.y * 0.5 + 0.5;
        float3 gi_col = lerp(u.ground_color_mode.rgb, u.sky_horizon_exp.rgb, hemi_gi);
        return float4(linear_to_srgb(saturate(gi_col)), 1.0);
    }
    if (mode > 7.5 && mode < 8.5) {
        float ao_v = saturate(0.45 + 0.55 * (N.y * 0.5 + 0.5));
        return float4(ao_v, ao_v, ao_v, 1.0);
    }
    if (mode > 8.5) {
        float mb = saturate(u.svt_params.x);
        return float4(1.0 - mb, mb, 0.25, 1.0);
    }

    float3 sunL = normalize(u.sun_dir_intensity.xyz);
    float3 direct = eval_ggx(N, V, sunL, albedo, roughness, metallic) * (u.sun_color_ambient.rgb * u.sun_dir_intensity.w);
    float hemi = N.y * 0.5 + 0.5;
    float3 sky_col = lerp(u.ground_color_mode.rgb, lerp(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, 0.55), hemi);
    float3 ambient = sky_col * albedo * (1.0 - metallic * 0.65) * u.sun_color_ambient.w * 1.6;
    ambient += lerp(u.sky_horizon_exp.rgb, float3(0.35, 0.55, 0.85), 0.4) * (pow(1.0 - max(dot(N, V), 0.0), 3.5) * (0.16 + metallic * 0.45)) * 0.5;

    uint light_count = min((uint)u.viewport_counts.z, 1024u);
    float3 pt_total = float3(0.0, 0.0, 0.0);
    float heat = 0.0;
    for (uint li = 0u; li < light_count; li++) {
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

    if (mode > 3.5 && mode < 4.5) {
        float h = saturate(heat / 8.0);
        float3 col = lerp(float3(0.05, 0.12, 0.45), lerp(float3(0.1, 0.85, 0.4), float3(1.0, 0.2, 0.08), saturate((h - 0.5) * 2.0)), saturate(h * 2.0));
        return float4(col, 1.0);
    }

    float3 hdr = direct + ambient + pt_total + albedo * emissive + floor_emit_col * floor_emissive + float3(1.0, 0.92, 0.80) * (flash * 2.8);
    float fog = 1.0 - exp(-length(u.camera_pos_time.xyz - inp.world_pos) * u.sky_zenith_fog.w);
    hdr = lerp(hdr, lerp(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, 0.5), saturate(fog * 0.52));
    return float4(linear_to_srgb(filmic_tonemap(hdr * u.sky_horizon_exp.w)), 1.0);
}
