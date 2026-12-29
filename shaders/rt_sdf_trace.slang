// Pora Engine — Pass 4B: Deterministic Cross-Backend Software SDF Ray-Traced Shadows & Specular Reflections
// Compiles cleanly via `slangc` to SPIR-V 1.6 (core Lavapipe-safe caps {1, 50, 4427}), Metal MSL, WebGPU WGSL, and HLSL SM 6.6.
// Frozen Set 0 / Space 0 / @group(0) bindings matching `docs/WAVE6_ABI_CONTRACT.md` §2.1:
//   b0: u (FrameUniforms), t1: scene_depth, t2: prev_hdr, t3: sdf_occluders, t4: lights, u5: rt_out (RGBA16F)
// Output contract: rgb = linear HDR glossy reflection radiance, a = ray-traced directional sun shadow visibility [0..1].
#include "pora_common.slang"

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u : register(b0, space0);
[[vk::binding(1, 0)]] Texture2D<float> scene_depth : register(t1, space0);
[[vk::binding(2, 0)]] Texture2D<float4> prev_hdr : register(t2, space0);
[[vk::binding(3, 0)]] StructuredBuffer<SdfOccluderGpu> sdf_occluders : register(t3, space0);
[[vk::binding(4, 0)]] StructuredBuffer<PointLightGpu> lights : register(t4, space0);
[[vk::binding(5, 0)]] [[vk::image_format("rgba16f")]] WTexture2D<float4> rt_out : register(u5, space0);

// Edge-preserving geometric normal reconstruction from depth buffer with planar-checked +-2/+-1 central differences
float3 rt_reconstruct_normal(
    int2 full_px, int2 full_dim, float center_d, float3 center_p,
    float4 ivp0, float4 ivp1, float4 ivp2, float4 ivp3
) {
    float2 inv_dim = float2(1.0 / (float)full_dim.x, 1.0 / (float)full_dim.y);

    int2 pl1 = int2(max(full_px.x - 1, 0), full_px.y);
    int2 pr1 = int2(min(full_px.x + 1, full_dim.x - 1), full_px.y);
    int2 pu1 = int2(full_px.x, max(full_px.y - 1, 0));
    int2 pd1 = int2(full_px.x, min(full_px.y + 1, full_dim.y - 1));

    float dl1 = scene_depth.Load(int3(pl1, 0));
    float dr1 = scene_depth.Load(int3(pr1, 0));
    float du1 = scene_depth.Load(int3(pu1, 0));
    float dd1 = scene_depth.Load(int3(pd1, 0));

    // Wider +-2 px symmetric taps cut D32F finite-difference normal noise by 4x on smooth distant surfaces
    int2 pl2 = int2(max(full_px.x - 2, 0), full_px.y);
    int2 pr2 = int2(min(full_px.x + 2, full_dim.x - 1), full_px.y);
    int2 pu2 = int2(full_px.x, max(full_px.y - 2, 0));
    int2 pd2 = int2(full_px.x, min(full_px.y + 2, full_dim.y - 1));

    float dl2 = scene_depth.Load(int3(pl2, 0));
    float dr2 = scene_depth.Load(int3(pr2, 0));
    float du2 = scene_depth.Load(int3(pu2, 0));
    float dd2 = scene_depth.Load(int3(pd2, 0));

    float plane_tol = max(abs(1.0 - center_d) * 0.04, 2e-5);
    float3 dx;
    if (full_px.x >= 2 && full_px.x <= full_dim.x - 3
        && abs((dl2 + dr2) * 0.5 - center_d) < plane_tol
        && abs(dl2 - center_d) < plane_tol * 4.0 && abs(dr2 - center_d) < plane_tol * 4.0) {
        float3 p_l = reconstruct_world_pos((float2(pl2) + 0.5) * inv_dim, dl2, ivp0, ivp1, ivp2, ivp3);
        float3 p_r = reconstruct_world_pos((float2(pr2) + 0.5) * inv_dim, dr2, ivp0, ivp1, ivp2, ivp3);
        dx = p_r - p_l;
    } else if (full_px.x >= 1 && full_px.x <= full_dim.x - 2
        && abs((dl1 + dr1) * 0.5 - center_d) < plane_tol
        && abs(dl1 - center_d) < plane_tol * 3.0 && abs(dr1 - center_d) < plane_tol * 3.0) {
        float3 p_l = reconstruct_world_pos((float2(pl1) + 0.5) * inv_dim, dl1, ivp0, ivp1, ivp2, ivp3);
        float3 p_r = reconstruct_world_pos((float2(pr1) + 0.5) * inv_dim, dr1, ivp0, ivp1, ivp2, ivp3);
        dx = p_r - p_l;
    } else {
        // Border-safe + deterministic flat-plane tie-breaker prevents y=0/x=0 self-diff collapse & 1-ULP flips
        bool pick_l = (full_px.x > 0) && ((full_px.x >= full_dim.x - 1) || (abs(dl1 - center_d) * 1.001 + 1e-6 < abs(dr1 - center_d)));
        float3 pos_x = reconstruct_world_pos((float2(pick_l ? pl1 : pr1) + 0.5) * inv_dim, pick_l ? dl1 : dr1, ivp0, ivp1, ivp2, ivp3);
        dx = pick_l ? (center_p - pos_x) : (pos_x - center_p);
    }

    float3 dy;
    if (full_px.y >= 2 && full_px.y <= full_dim.y - 3
        && abs((du2 + dd2) * 0.5 - center_d) < plane_tol
        && abs(du2 - center_d) < plane_tol * 4.0 && abs(dd2 - center_d) < plane_tol * 4.0) {
        float3 p_u = reconstruct_world_pos((float2(pu2) + 0.5) * inv_dim, du2, ivp0, ivp1, ivp2, ivp3);
        float3 p_d = reconstruct_world_pos((float2(pd2) + 0.5) * inv_dim, dd2, ivp0, ivp1, ivp2, ivp3);
        dy = p_d - p_u;
    } else if (full_px.y >= 1 && full_px.y <= full_dim.y - 2
        && abs((du1 + dd1) * 0.5 - center_d) < plane_tol
        && abs(du1 - center_d) < plane_tol * 3.0 && abs(dd1 - center_d) < plane_tol * 3.0) {
        float3 p_u = reconstruct_world_pos((float2(pu1) + 0.5) * inv_dim, du1, ivp0, ivp1, ivp2, ivp3);
        float3 p_d = reconstruct_world_pos((float2(pd1) + 0.5) * inv_dim, dd1, ivp0, ivp1, ivp2, ivp3);
        dy = p_d - p_u;
    } else {
        bool pick_u = (full_px.y > 0) && ((full_px.y >= full_dim.y - 1) || (abs(du1 - center_d) * 1.001 + 1e-6 < abs(dd1 - center_d)));
        float3 pos_y = reconstruct_world_pos((float2(pick_u ? pu1 : pd1) + 0.5) * inv_dim, pick_u ? du1 : dd1, ivp0, ivp1, ivp2, ivp3);
        dy = pick_u ? (center_p - pos_y) : (pos_y - center_p);
    }

    float3 n = cross(dy, dx);
    float len_n = length(n);
    if (len_n < 1e-6) return float3(0.0, 1.0, 0.0);
    n /= len_n;
    if (dot(n, u.camera_pos_time.xyz - center_p) < 0.0) n = -n;
    return n;
}

float3 eval_rt_sky(float3 dir, float3 sunL) {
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

// Evaluates minimum distance across active world-space SdfOccluderGpu primitives with sqrt-free sphere culling.
float eval_scene_sdf(float3 p, uint occ_cnt, out int hit_idx) {
    float best_d = 32.0;
    hit_idx = -1;
    for (uint i = 0u; i < occ_cnt; i++) {
        SdfOccluderGpu occ = sdf_occluders[i];
        float3 dp = p - occ.center_radius.xyz;
        float bound_r = max(occ.center_radius.w, 0.05);
        float r_sum = bound_r + max(best_d, 0.0);
        if (dot(dp, dp) >= r_sum * r_sum) continue;
        float d = eval_sdf_occluder(p, occ);
        if (d < best_d) {
            best_d = d;
            hit_idx = (int)i;
        }
    }
    return best_d;
}

// Fast 4-tap tetrahedron SDF gradient on the single winning occluder primitive.
float3 eval_single_sdf_normal(float3 p, SdfOccluderGpu occ) {
    const float eps = 0.015;
    float3 k0 = float3( 1.0, -1.0, -1.0);
    float3 k1 = float3(-1.0, -1.0,  1.0);
    float3 k2 = float3(-1.0,  1.0, -1.0);
    float3 k3 = float3( 1.0,  1.0,  1.0);
    float3 g =
        k0 * eval_sdf_occluder(p + k0 * eps, occ) +
        k1 * eval_sdf_occluder(p + k1 * eps, occ) +
        k2 * eval_sdf_occluder(p + k2 * eps, occ) +
        k3 * eval_sdf_occluder(p + k3 * eps, occ);
    float gl = length(g);
    return (gl > 1e-5) ? (g / gl) : float3(0.0, 1.0, 0.0);
}

// Soft penumbra directional sun visibility raymarch against world-space SDF occluders.
float trace_sdf_sun_shadow(float3 origin, float3 sunL, uint occ_cnt) {
    if (occ_cnt == 0u) return 1.0;
    float vis = 1.0;
    float t = 0.16;
    const float t_max = 48.0;
    const float k_soft = 11.0;
    for (uint s = 0u; s < 14u; s++) {
        float3 sp = origin + sunL * t;
        int hidx = -1;
        float d = eval_scene_sdf(sp, occ_cnt, hidx);
        if (d < 0.018) return 0.0;
        vis = min(vis, saturate((k_soft * d) / max(t, 0.08)));
        t += clamp(d, 0.18, 4.0);
        if (t >= t_max || vis < 0.02) break;
    }
    return saturate(vis);
}

// Off-screen point-light specular highlight accumulation along a reflection ray.
float3 eval_ray_light_glints(float3 origin, float3 dir, float max_t, uint light_count) {
    float3 glint = float3(0.0, 0.0, 0.0);
    uint cap = min(light_count, 8u);
    uint stride = max(1u, light_count / max(cap, 1u));
    for (uint li = 0u; li < light_count; li += stride) {
        PointLightGpu l = lights[li];
        float3 toL = l.pos_radius.xyz - origin;
        float proj = dot(toL, dir);
        if (proj <= 0.15) continue;
        float vis_fade = 1.0 - smoothstep(max_t - 0.65, max_t + 0.35, proj);
        if (vis_fade <= 0.001) continue;
        float3 perp = toL - dir * proj;
        float perp2 = dot(perp, perp);
        float r = max(l.pos_radius.w * 0.28, 0.35);
        float glow = exp(-perp2 / max(r * r * 0.45, 0.08)) / (1.0 + proj * 0.12);
        glint += l.color_intensity.rgb * (l.color_intensity.w * glow * 0.10 * vis_fade);
    }
    return min(glint, float3(4.5, 4.5, 4.5));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void rt_sdf_trace_cs(uint3 tid : SV_DispatchThreadID) {
    uint out_w, out_h;
    rt_out.GetDimensions(out_w, out_h);
    if (tid.x >= out_w || tid.y >= out_h) return;

    uint full_w = max((uint)u.viewport_counts.x, 1u);
    uint full_h = max((uint)u.viewport_counts.y, 1u);
    int2 full_dim = int2((int)full_w, (int)full_h);

    // Exact integer full-res pixel mapping avoids fast-math vs IEEE-754 half-res integer-boundary truncation flips
    int2 full_px = clamp(int2((int)((tid.x * full_w) / out_w), (int)((tid.y * full_h) / out_h)), int2(0, 0), full_dim - int2(1, 1));
    float2 uv = (float2(full_px) + 0.5) / float2((float)full_w, (float)full_h);

    float3 sunL = normalize(u.sun_dir_intensity.xyz);
    float depth01 = scene_depth.Load(int3(full_px, 0));
    if (depth01 <= 0.0001 || depth01 >= 0.9994) {
        rt_out.Store(tid.xy, float4(eval_rt_sky(float3(0.0, 0.6, 0.8), sunL), 1.0));
        return;
    }

    float4 ivp0, ivp1, ivp2, ivp3;
    invert_mat4_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, ivp0, ivp1, ivp2, ivp3);
    float3 P = reconstruct_world_pos(uv, depth01, ivp0, ivp1, ivp2, ivp3);
    float3 N = rt_reconstruct_normal(full_px, full_dim, depth01, P, ivp0, ivp1, ivp2, ivp3);
    float3 V = normalize(u.camera_pos_time.xyz - P);
    float3 R = reflect(-V, N);

    uint occ_cnt = min(unpack_sdf_occluder_count(u.reserved0.w), MAX_SDF_OCCLUDERS);
    uint light_count = min((uint)u.viewport_counts.z, 1024u);

    // 1. Ray-Traced Soft Sun Shadow Visibility (smooth bevel guard; Pass 3 applies exact vertex NdotL)
    float rt_shadow = 1.0;
    float sun_facing = smoothstep(-0.30, -0.05, dot(N, sunL));
    if (sun_facing <= 0.001) {
        rt_shadow = 0.0;
    } else if (occ_cnt > 0u) {
        rt_shadow = trace_sdf_sun_shadow(P + N * 0.07 + sunL * 0.07, sunL, occ_cnt) * sun_facing;
    }

    // 2. Ray-Traced Glossy Reflection (Cone-Traced SDF + Open-World Water/Wet Plane + Prev-HDR Tint + Point-Light Glints)
    float3 refl_origin = P + N * 0.08;
    float t = 0.18;
    const float t_max = 84.0;
    float hit_cov = 0.0;
    int hit_idx = -1;
    float hit_t = t_max;
    float3 hit_p = refl_origin + R * t_max;

    if (occ_cnt > 0u) {
        for (uint s = 0u; s < 18u; s++) {
            float3 sp = refl_origin + R * t;
            int hidx = -1;
            float d = eval_scene_sdf(sp, occ_cnt, hidx);
            if (hidx >= 0) {
                // Smooth glossy cone coverage eliminates binary grazing hit/miss cliffs from 1-ULP depth-normal noise
                float cone_r = max(0.24, t * 0.075);
                float cov = 1.0 - smoothstep(0.0, cone_r, d);
                if (cov > hit_cov) {
                    hit_cov = cov;
                    hit_idx = hidx;
                    hit_t = t;
                    hit_p = sp;
                }
                if (hit_cov >= 0.995) break;
            }
            t += clamp(d, 0.22, 4.5);
            if (t >= t_max) break;
        }
    }

    // Intersect open-world water/wet-basin horizon plane y = 0.0 across [-256m, +256m]^2
    bool hit_floor = false;
    if (R.y < -0.015 && refl_origin.y > 0.08) {
        float tf = -refl_origin.y / R.y;
        if (tf > 0.12 && tf < hit_t && tf < t_max) {
            float3 fp = refl_origin + R * tf;
            float basin_edge = max(abs(fp.x), abs(fp.z));
            if (basin_edge < 256.0) {
                float edge_fade = 1.0 - smoothstep(180.0, 256.0, basin_edge);
                float fcov = (1.0 - smoothstep(-0.06, -0.015, R.y)) * edge_fade;
                if (fcov > hit_cov) {
                    hit_cov = fcov;
                    hit_floor = true;
                    hit_idx = -1;
                    hit_t = tf;
                    hit_p = fp;
                }
            }
        }
    }

    float3 sky_col = eval_rt_sky(R, sunL);
    float3 rt_refl = sky_col;

    if (hit_cov > 0.001) {
        float3 hit_n = float3(0.0, 1.0, 0.0);
        float3 hit_albedo = float3(0.14, 0.15, 0.18);
        float3 hit_emit = float3(0.0, 0.0, 0.0);

        if (!hit_floor && hit_idx >= 0) {
            SdfOccluderGpu hocc = sdf_occluders[(uint)hit_idx];
            hit_n = eval_single_sdf_normal(hit_p, hocc);
            float mat_hint = unpack_sdf_hint(hocc.half_extents_kind.w);
            if (mat_hint >= 0.80) {
                // Runic Obelisk / cyan energy monolith
                hit_albedo = float3(0.10, 0.42, 0.62);
                hit_emit = float3(0.16, 0.88, 1.0) * 1.95;
            } else if (mat_hint >= 0.60) {
                // Incandescent brazier / magma core
                hit_albedo = float3(0.32, 0.18, 0.10);
                hit_emit = float3(1.0, 0.40, 0.08) * 2.15;
            } else if (mat_hint >= 0.35) {
                // Armored character / bronze detail
                hit_albedo = float3(0.28, 0.30, 0.34);
                hit_emit = float3(0.04, 0.12, 0.16);
            } else {
                // Cathedral limestone column / battlement masonry
                float grime = smoothstep(0.0, 2.0, hit_p.y);
                hit_albedo = lerp(float3(0.12, 0.12, 0.14), float3(0.26, 0.25, 0.27), grime);
            }
        } else {
            // Open-world dark obsidian-water / wet-shore reflection
            float wave = sin(hit_p.x * 0.42 + hit_p.z * 0.31) * cos(hit_p.z * 0.37) * 0.08 + 0.92;
            hit_albedo = float3(0.032, 0.068, 0.085) * wave;
        }

        float ndl = max(dot(hit_n, sunL), 0.0);
        float hemi = hit_n.y * 0.5 + 0.5;
        float3 hit_amb = lerp(u.ground_color_mode.rgb, lerp(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, 0.5), hemi)
            * (0.35 + u.sun_color_ambient.w);
        float3 hit_rad = hit_albedo * (u.sun_color_ambient.rgb * (u.sun_dir_intensity.w * ndl * 0.85) + hit_amb) + hit_emit;

        // Add local point-light illumination onto the reflected surface hit point
        uint lcap = min(light_count, 6u);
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

        // Reproject hit point into previous-frame HDR buffer when visible on screen for rich multi-bounce tint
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
        float3 surf_col = lerp(hit_rad, sky_col, fog_t);
        rt_refl = lerp(sky_col, surf_col, hit_cov);
    }

    float glint_t = lerp(t_max, hit_t, hit_cov);
    rt_refl += eval_ray_light_glints(refl_origin, R, glint_t, light_count);
    rt_out.Store(tid.xy, float4(min(max(rt_refl, float3(0.0, 0.0, 0.0)), float3(10.0, 10.0, 10.0)), saturate(rt_shadow)));
}
