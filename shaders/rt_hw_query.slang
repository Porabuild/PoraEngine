// Pora Engine — Pass 4B (Isolated Hardware RT): Cross-Vendor Inline Ray Tracing (`RayQuery`)
// Compiled EXCLUSIVELY to:
//   1. `out/shaders/rt_hw_query.spv` (Vulkan 1.4 `VK_KHR_acceleration_structure` + `VK_KHR_ray_query`, `-capability spvRayQueryKHR`)
//   2. `out/shaders/rt_hw_query_cs.hlsl` -> `out/shaders/rt_hw_query_cs.dxil` (DirectX 12 DXR 1.1+/1.2 `sm_6_6`)
// ISOLATED from the 8 core Lavapipe/WARP/WebGPU modules so core `.spv` stays strictly `{1, 50, 4427}`!
// Frozen Set 0 / Space 0 binding table matching `docs/WAVE7_ABI_CONTRACT.md` §2.2:
//   b0: u, t1: scene_depth, t2: prev_hdr, t3: tlas, t4: lights, u5: rt_out (RGBA16F),
//   t6: instances, t7: vertices, t8: indices, t9: meshes, t10: tlas_inst_map.
// Output contract: rgb = linear HDR glossy reflection radiance [0..10], a = RT directional sun shadow visibility [0..1].
#include "pora_common.slang"

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u : register(b0, space0);
[[vk::binding(1, 0)]] Texture2D<float> scene_depth : register(t1, space0);
[[vk::binding(2, 0)]] Texture2D<float4> prev_hdr : register(t2, space0);
[[vk::binding(3, 0)]] RaytracingAccelerationStructure tlas : register(t3, space0);
[[vk::binding(4, 0)]] StructuredBuffer<PointLightGpu> lights : register(t4, space0);
[[vk::binding(5, 0)]] [[vk::image_format("rgba16f")]] WTexture2D<float4> rt_out : register(u5, space0);
[[vk::binding(6, 0)]] StructuredBuffer<DrawInstance> instances : register(t6, space0);
[[vk::binding(7, 0)]] StructuredBuffer<VertexGpu> vertices : register(t7, space0);
[[vk::binding(8, 0)]] StructuredBuffer<uint> indices : register(t8, space0);
[[vk::binding(9, 0)]] StructuredBuffer<MeshDescriptorGpu> meshes : register(t9, space0);
[[vk::binding(10, 0)]] StructuredBuffer<uint> tlas_inst_map : register(t10, space0);

float3 eval_hw_rt_sky(float3 dir, float3 sunL) {
    float sky_t = saturate(dir.y * 0.65 + 0.35);
    float3 env = lerp(
        u.ground_color_mode.rgb * 1.35,
        lerp(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, sky_t),
        smoothstep(-0.15, 0.45, dir.y)
    );
    float sun_glint = pow(max(dot(dir, sunL), 0.0), 42.0);
    env += u.sun_color_ambient.rgb * (sun_glint * u.sun_dir_intensity.w * 0.48);
    float horiz = exp(-abs(dir.y) * 5.2);
    env += float3(0.30, 0.12, 0.05) * horiz * 0.38;
    return env;
}

float3 reconstruct_hw_rt_normal(
    int2 full_px, int2 full_dim, float center_d, float3 center_p,
    float4 ivp0, float4 ivp1, float4 ivp2, float4 ivp3
) {
    float2 inv_dim = float2(1.0 / (float)full_dim.x, 1.0 / (float)full_dim.y);
    int2 pl = int2(max(full_px.x - 1, 0), full_px.y);
    int2 pr = int2(min(full_px.x + 1, full_dim.x - 1), full_px.y);
    int2 pu = int2(full_px.x, max(full_px.y - 1, 0));
    int2 pd = int2(full_px.x, min(full_px.y + 1, full_dim.y - 1));

    float dl = scene_depth.Load(int3(pl, 0));
    float dr = scene_depth.Load(int3(pr, 0));
    float du = scene_depth.Load(int3(pu, 0));
    float dd = scene_depth.Load(int3(pd, 0));

    bool pick_l = (full_px.x > 0) && ((full_px.x >= full_dim.x - 1) || (abs(dl - center_d) * 1.001 + 1e-6 < abs(dr - center_d)));
    bool pick_u = (full_px.y > 0) && ((full_px.y >= full_dim.y - 1) || (abs(du - center_d) * 1.001 + 1e-6 < abs(dd - center_d)));

    float3 pos_x = reconstruct_world_pos((float2(pick_l ? pl : pr) + 0.5) * inv_dim, pick_l ? dl : dr, ivp0, ivp1, ivp2, ivp3);
    float3 pos_y = reconstruct_world_pos((float2(pick_u ? pu : pd) + 0.5) * inv_dim, pick_u ? du : dd, ivp0, ivp1, ivp2, ivp3);
    float3 dx = pick_l ? (center_p - pos_x) : (pos_x - center_p);
    float3 dy = pick_u ? (center_p - pos_y) : (pos_y - center_p);

    float3 N = cross(dy, dx);
    float nlen = length(N);
    N = (nlen > 1e-6) ? (N / nlen) : float3(0.0, 1.0, 0.0);
    if (dot(N, u.camera_pos_time.xyz - center_p) < 0.0) N = -N;
    return N;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void rt_hw_query_cs(uint3 tid : SV_DispatchThreadID) {
    uint out_w, out_h;
    rt_out.GetDimensions(out_w, out_h);
    if (tid.x >= out_w || tid.y >= out_h) return;

    uint full_w = max((uint)u.viewport_counts.x, 1u);
    uint full_h = max((uint)u.viewport_counts.y, 1u);
    int2 full_dim = int2((int)full_w, (int)full_h);
    int2 full_px = clamp(int2((int)((tid.x * full_w) / out_w), (int)((tid.y * full_h) / out_h)), int2(0, 0), full_dim - int2(1, 1));
    float2 uv = (float2(full_px) + 0.5) / float2((float)full_w, (float)full_h);

    float3 sunL = normalize(u.sun_dir_intensity.xyz);
    float depth01 = scene_depth.Load(int3(full_px, 0));
    if (depth01 <= 0.0001 || depth01 >= 0.9994) {
        rt_out.Store(tid.xy, float4(eval_hw_rt_sky(float3(0.0, 0.6, 0.8), sunL), 1.0));
        return;
    }

    float4 ivp0, ivp1, ivp2, ivp3;
    invert_mat4_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, ivp0, ivp1, ivp2, ivp3);
    float3 P = reconstruct_world_pos(uv, depth01, ivp0, ivp1, ivp2, ivp3);
    float3 N = reconstruct_hw_rt_normal(full_px, full_dim, depth01, P, ivp0, ivp1, ivp2, ivp3);
    float3 V = normalize(u.camera_pos_time.xyz - P);

    // 1. Hardware Inline RayQuery Soft Sun Shadow (checkerboard-jittered ray, mask 0x2 skips floor!)
    float rt_shadow = 1.0;
    if (dot(N, sunL) <= -0.25) {
        rt_shadow = 0.0;
    } else {
        float3 sun_up = (abs(sunL.y) > 0.9) ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
        float3 sun_t = normalize(cross(sun_up, sunL));
        float3 sun_b = cross(sunL, sun_t);
        float jx = (((tid.x ^ tid.y) & 1u) != 0u) ? 0.011 : -0.011;
        float jy = ((tid.x & 1u) != 0u) ? 0.008 : -0.008;
        float3 s_dir = normalize(sunL + sun_t * jx + sun_b * jy);

        RayDesc s_ray;
        s_ray.Origin = P + N * 0.07 + sunL * 0.04;
        s_ray.TMin = 0.06;
        s_ray.Direction = s_dir;
        s_ray.TMax = 48.0;

        RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> sq;
        sq.TraceRayInline(tlas, RAY_FLAG_NONE, 0x2u, s_ray);
        sq.Proceed();
        rt_shadow = (sq.CommittedStatus() == COMMITTED_NOTHING) ? 1.0 : 0.0;
    }

    // 2. Hardware Inline RayQuery Glossy Specular Reflection Ray (mask 0x3 hits all geometry!)
    float3 R = reflect(-V, N);
    float3 sky_col = eval_hw_rt_sky(R, sunL);
    float3 rt_refl = sky_col;
    float hit_t = 84.0;
    uint light_count = min((uint)u.viewport_counts.z, 1024u);
    uint mesh_pool_cnt = max(unpack_mesh_pool_count(u.reserved0.w), 1u);

    RayDesc r_ray;
    r_ray.Origin = P + N * 0.07;
    r_ray.TMin = 0.08;
    r_ray.Direction = R;
    r_ray.TMax = 84.0;

    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> rq;
    rq.TraceRayInline(tlas, RAY_FLAG_NONE, 0x3u, r_ray);
    rq.Proceed();

    if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        hit_t = rq.CommittedRayT();
        float3 hit_p = r_ray.Origin + r_ray.Direction * hit_t;
        uint inst_idx = tlas_inst_map[rq.CommittedInstanceID()];
        DrawInstance hinst = instances[inst_idx];
        uint mid = min((uint)max(0.0, round(hinst.scale_mesh.w)), mesh_pool_cnt - 1u);
        MeshDescriptorGpu md = meshes[mid];
        uint prim_id = rq.CommittedPrimitiveIndex();

        float3 hit_n = float3(0.0, 1.0, 0.0);
        if (prim_id * 3u + 2u < md.index_count) {
            uint ib = md.first_index + prim_id * 3u;
            float3 n0 = vertices[indices[ib + 0u]].norm_v.xyz;
            float3 n1 = vertices[indices[ib + 1u]].norm_v.xyz;
            float3 n2 = vertices[indices[ib + 2u]].norm_v.xyz;
            float2 bc = rq.CommittedTriangleBarycentrics();
            float3 ln = n0 * (1.0 - bc.x - bc.y) + n1 * bc.x + n2 * bc.y;
            float3 inv_s = float3(1.0, 1.0, 1.0) / max(hinst.scale_mesh.xyz, float3(1e-4, 1e-4, 1e-4));
            float3 sn = ln * inv_s;
            float sl = length(sn);
            sn = (sl > 1e-5) ? (sn / sl) : float3(0.0, 1.0, 0.0);
            float sy = sin(hinst.pos_yaw.w);
            float cy = cos(hinst.pos_yaw.w);
            hit_n = normalize(float3(sn.x * cy + sn.z * sy, sn.y, -sn.x * sy + sn.z * cy));
        }
        if (dot(hit_n, -R) < 0.0) hit_n = -hit_n;

        float3 hit_albedo = hinst.albedo_rough.rgb;
        float3 hit_emit = hit_albedo * hinst.metal_emit_flash.y;
        if (mid == W9_MESH_ID_TERRAIN_HIGHLANDS_CORE || mid == W9_MESH_ID_TERRAIN_MIRE_CORE) {
            hit_albedo *= 0.72;
        } else if (mid == W9_MESH_ID_WATER_SURFACE_PLANE) {
            hit_albedo = float3(0.03, 0.07, 0.09);
        } else if (mid == W9_MESH_ID_BOSS_BRIMSTONE_COLOSSUS) {
            hit_emit += float3(1.0, 0.34, 0.06) * 0.85;
        } else if (mid == W9_MESH_ID_CAMPFIRE_HEARTH) {
            hit_emit += float3(1.0, 0.42, 0.08) * 3.2;
        } else if (mid == W9_MESH_ID_BIOLUM_MONOLITH) {
            hit_albedo = float3(0.06, 0.28, 0.24);
            hit_emit += float3(0.12, 0.92, 0.74) * 2.2;
        } else if (mid == W9_MESH_ID_HERO_AURA_RUNE_RING || mid == W9_MESH_ID_LOOT_DROP_RELIC || mid == W9_MESH_ID_PROJECTILE_SPELL_ORB) {
            hit_emit += hit_albedo * 2.1;
        }

        float ndl = max(dot(hit_n, sunL), 0.0);
        float hemi = hit_n.y * 0.5 + 0.5;
        float3 hit_amb = lerp(u.ground_color_mode.rgb, lerp(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, 0.5), hemi)
            * (0.35 + u.sun_color_ambient.w);
        float3 hit_rad = hit_albedo * (u.sun_color_ambient.rgb * (u.sun_dir_intensity.w * ndl * 0.85) + hit_amb) + hit_emit;

        uint lcap = min(light_count, 4u);
        uint lstride = max(1u, light_count / max(lcap, 1u));
        for (uint li = 0u; li < light_count; li += lstride) {
            PointLightGpu l = lights[li];
            float3 toL = l.pos_radius.xyz - hit_p;
            float d2 = dot(toL, toL);
            float lr = max(l.pos_radius.w, 0.5);
            if (d2 < lr * lr) {
                float win = 1.0 - d2 / (lr * lr);
                float dist = sqrt(max(d2, 0.1));
                float wrap = saturate(dot(hit_n, toL / dist) * 0.65 + 0.35);
                hit_rad += hit_albedo * l.color_intensity.rgb * ((l.color_intensity.w * win * win * wrap) / (d2 + 1.2));
            }
        }

        uint pw, ph;
        prev_hdr.GetDimensions(pw, ph);
        if (pw > 4u && ph > 4u) {
            float4 hclip = mul_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, float4(hit_p, 1.0));
            if (hclip.w > 0.2) {
                float3 hndc = hclip.xyz / hclip.w;
                float2 huv = float2(hndc.x * 0.5 + 0.5, 0.5 - hndc.y * 0.5);
                if (huv.x > 0.01 && huv.x < 0.99 && huv.y > 0.01 && huv.y < 0.99 && hndc.z > 0.0 && hndc.z < 0.999) {
                    int2 hpx = clamp(int2(huv * float2((float)pw, (float)ph)), int2(0, 0), int2((int)pw - 1, (int)ph - 1));
                    float3 prev_col = min(prev_hdr.Load(int3(hpx, 0)).rgb, float3(6.0, 6.0, 6.0));
                    hit_rad = lerp(hit_rad, prev_col, 0.55);
                }
            }
        }

        float fog_t = saturate(1.0 - exp(-hit_t * 0.012));
        rt_refl = lerp(hit_rad, sky_col, fog_t);
    }

    if (hit_t > 1.5 && light_count > 0u) {
        uint gcap = min(light_count, 4u);
        uint gstride = max(1u, light_count / max(gcap, 1u));
        for (uint li = 0u; li < light_count; li += gstride) {
            PointLightGpu l = lights[li];
            float3 toL = l.pos_radius.xyz - r_ray.Origin;
            float proj = dot(toL, R);
            if (proj > 0.15 && proj < hit_t) {
                float3 perp = toL - R * proj;
                float r = max(l.pos_radius.w * 0.28, 0.35);
                float glow = exp(-dot(perp, perp) / max(r * r * 0.45, 0.08)) / (1.0 + proj * 0.12);
                rt_refl += l.color_intensity.rgb * (l.color_intensity.w * glow * 0.10);
            }
        }
    }

    rt_out.Store(tid.xy, float4(clamp(rt_refl, float3(0.0, 0.0, 0.0), float3(10.0, 10.0, 10.0)), saturate(rt_shadow)));
}
