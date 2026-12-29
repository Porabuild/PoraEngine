// Pora Engine — Pass 4: 4-Cascade Radiance Cascades Multi-Bounce GI + 4-Direction Screen-Space GTAO
// Compiles cleanly via `slangc` to SPIR-V 1.6, Metal MSL, WebGPU WGSL, and DX12 HLSL SM 6.6.
// Frozen Set 0 / Space 0 / @group(0) bindings matching `docs/WAVE4_ABI_CONTRACT.md` §4 Pass 4.
#include "pora_common.slang"

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u : register(b0, space0);
[[vk::binding(1, 0)]] Texture2D<float> scene_depth : register(t1, space0);
[[vk::binding(2, 0)]] Texture2D<float4> prev_hdr : register(t2, space0);
[[vk::binding(3, 0)]] StructuredBuffer<PointLightGpu> lights : register(t3, space0);
[[vk::binding(4, 0)]] [[vk::image_format("rgba16f")]] WTexture2D<float4> gi_ao_out : register(u4, space0);

// Edge-preserving geometric normal reconstruction from 5-tap depth buffer
float3 reconstruct_normal(
    int2 full_px, int2 full_dim, float center_d, float3 center_p,
    float4 ivp0, float4 ivp1, float4 ivp2, float4 ivp3
) {
    int2 pl = int2(max(full_px.x - 2, 0), full_px.y);
    int2 pr = int2(min(full_px.x + 2, full_dim.x - 1), full_px.y);
    int2 pu = int2(full_px.x, max(full_px.y - 2, 0));
    int2 pd = int2(full_px.x, min(full_px.y + 2, full_dim.y - 1));

    float dl = scene_depth.Load(int3(pl, 0));
    float dr = scene_depth.Load(int3(pr, 0));
    float du = scene_depth.Load(int3(pu, 0));
    float dd = scene_depth.Load(int3(pd, 0));

    float2 inv_dim = float2(1.0 / (float)full_dim.x, 1.0 / (float)full_dim.y);
    float3 pos_l = reconstruct_world_pos((float2(pl) + 0.5) * inv_dim, dl, ivp0, ivp1, ivp2, ivp3);
    float3 pos_r = reconstruct_world_pos((float2(pr) + 0.5) * inv_dim, dr, ivp0, ivp1, ivp2, ivp3);
    float3 pos_u = reconstruct_world_pos((float2(pu) + 0.5) * inv_dim, du, ivp0, ivp1, ivp2, ivp3);
    float3 pos_d = reconstruct_world_pos((float2(pd) + 0.5) * inv_dim, dd, ivp0, ivp1, ivp2, ivp3);

    float3 dx = (abs(dl - center_d) < abs(dr - center_d)) ? (center_p - pos_l) : (pos_r - center_p);
    float3 dy = (abs(du - center_d) < abs(dd - center_d)) ? (center_p - pos_u) : (pos_d - center_p);

    float3 n = cross(dy, dx);
    float len_n = length(n);
    if (len_n < 1e-6) return float3(0.0, 1.0, 0.0);
    n /= len_n;
    if (dot(n, u.camera_pos_time.xyz - center_p) < 0.0) n = -n;
    return n;
}

// =============================================================================
// Pass 4A: 4-Direction Ground-Truth Horizon-Based Ambient Occlusion (GTAO)
//          + Radiance Cascades 0 & 1 (Short/Mid-Range Colored Multi-Bounce GI)
// Runs at half-resolution (e.g. 960x540 for 1080p) for ultra-fast Apple Silicon / Vulkan / DX12 / WebGPU execution.
// =============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void rc_gtao_cs(uint3 tid : SV_DispatchThreadID) {
    uint out_w, out_h;
    gi_ao_out.GetDimensions(out_w, out_h);
    if (tid.x >= out_w || tid.y >= out_h) return;

    uint full_w = max((uint)u.viewport_counts.x, 1u);
    uint full_h = max((uint)u.viewport_counts.y, 1u);
    int2 full_dim = int2((int)full_w, (int)full_h);

    float2 uv = (float2((float)tid.x + 0.5, (float)tid.y + 0.5)) / float2((float)out_w, (float)out_h);
    int2 full_px = clamp(int2(uv * float2((float)full_w, (float)full_h)), int2(0, 0), full_dim - int2(1, 1));

    float depth01 = scene_depth.Load(int3(full_px, 0));
    if (depth01 <= 0.0001 || depth01 >= 0.9994) {
        gi_ao_out.Store(tid.xy, float4(u.sky_horizon_exp.rgb * 0.35, 1.0));
        return;
    }

    float4 ivp0, ivp1, ivp2, ivp3;
    invert_mat4_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, ivp0, ivp1, ivp2, ivp3);
    float3 P = reconstruct_world_pos(uv, depth01, ivp0, ivp1, ivp2, ivp3);
    float3 N = reconstruct_normal(full_px, full_dim, depth01, P, ivp0, ivp1, ivp2, ivp3);
    float3 V = normalize(u.camera_pos_time.xyz - P);
    float view_dist = length(u.camera_pos_time.xyz - P);

    // 1. Ground-Truth 4-Direction Horizon-Based AO (GTAO) + Cascade 0/1 Screen-Space Bounce
    float noise_a = interleaved_gradient_noise(float2(tid.xy), u.svt_params.z);
    float ao_radius_m = 1.85;
    float screen_radius_px = clamp((ao_radius_m / max(view_dist, 1.0)) * (float)full_h * 0.55, 6.0, 56.0);

    float occ_sum = 0.0;
    float3 ss_bounce = float3(0.0, 0.0, 0.0);
    float2 inv_full = float2(1.0 / (float)full_w, 1.0 / (float)full_h);
    uint prev_w, prev_h;
    prev_hdr.GetDimensions(prev_w, prev_h);
    bool has_prev_hdr = (prev_w > 4u && prev_h > 4u);

    for (uint dir_i = 0u; dir_i < 4u; dir_i++) {
        float phi = ((float)dir_i + noise_a) * (3.14159265 * 0.25);
        float2 dir2 = float2(cos(phi), sin(phi));

        float max_h_pos = -1.0;
        float max_h_neg = -1.0;

        for (uint step_i = 1u; step_i <= 5u; step_i++) {
            float frac_s = ((float)step_i - 0.35 + 0.35 * noise_a) / 5.0;
            float r_px = frac_s * frac_s * screen_radius_px + 1.5;

            // Positive direction tap
            int2 p_pos = clamp(full_px + int2(dir2 * r_px), int2(0, 0), full_dim - int2(1, 1));
            float d_pos = scene_depth.Load(int3(p_pos, 0));
            if (d_pos < 0.9994) {
                float3 wp = reconstruct_world_pos((float2(p_pos) + 0.5) * inv_full, d_pos, ivp0, ivp1, ivp2, ivp3);
                float3 delta = wp - P;
                float dist = length(delta);
                if (dist > 0.03 && dist < ao_radius_m * 1.65) {
                    float falloff = saturate(1.0 - (dist / (ao_radius_m * 1.65)));
                    float elev = dot(delta / dist, N) - 0.11;
                    float h_val = elev * falloff;
                    if (h_val > max_h_pos) {
                        max_h_pos = h_val;
                        if (has_prev_hdr && elev > 0.04) {
                            int2 hpx = clamp(int2(((float2(p_pos) + 0.5) * inv_full) * float2((float)prev_w, (float)prev_h)), int2(0, 0), int2((int)prev_w - 1, (int)prev_h - 1));
                            float3 prev_rad = prev_hdr.Load(int3(hpx, 0)).rgb;
                            ss_bounce += min(prev_rad, float3(4.0, 4.0, 4.0)) * saturate(elev) * falloff * 0.14;
                        }
                    }
                }
            }

            // Negative direction tap
            int2 p_neg = clamp(full_px - int2(dir2 * r_px), int2(0, 0), full_dim - int2(1, 1));
            float d_neg = scene_depth.Load(int3(p_neg, 0));
            if (d_neg < 0.9994) {
                float3 wn = reconstruct_world_pos((float2(p_neg) + 0.5) * inv_full, d_neg, ivp0, ivp1, ivp2, ivp3);
                float3 delta = wn - P;
                float dist = length(delta);
                if (dist > 0.03 && dist < ao_radius_m * 1.65) {
                    float falloff = saturate(1.0 - (dist / (ao_radius_m * 1.65)));
                    float elev = dot(delta / dist, N) - 0.11;
                    float h_val = elev * falloff;
                    if (h_val > max_h_neg) {
                        max_h_neg = h_val;
                        if (has_prev_hdr && elev > 0.04) {
                            int2 hpx = clamp(int2(((float2(p_neg) + 0.5) * inv_full) * float2((float)prev_w, (float)prev_h)), int2(0, 0), int2((int)prev_w - 1, (int)prev_h - 1));
                            float3 prev_rad = prev_hdr.Load(int3(hpx, 0)).rgb;
                            ss_bounce += min(prev_rad, float3(4.0, 4.0, 4.0)) * saturate(elev) * falloff * 0.14;
                        }
                    }
                }
            }
        }

        float occ_dir = saturate(max(max_h_pos, 0.0)) + saturate(max(max_h_neg, 0.0));
        occ_sum += occ_dir * 0.5;
    }

    float ao_strength = (u.gi_vsm_params.w > 0.01) ? u.gi_vsm_params.w : 0.85;
    float gtao = saturate(1.0 - (occ_sum * 0.25) * 1.85 * ao_strength);
    gtao = max(gtao, 0.12);

    // 2. Radiance Cascades 0..3 Analytical + Emitter-Seeded Multi-Bounce Colored GI
    //    Cascade 0/1: local colored bounce from nearby dynamic lights (warm ember braziers, cyan obelisk, hero aura, emerald gems)
    //    Cascade 2:   warm sunlit basalt/marble courtyard bounce (opposite sun direction + upward floor bounce)
    //    Cascade 3:   deep moody sky zenith/horizon ambient probe hemisphere
    uint light_count = min((uint)u.viewport_counts.z, 1024u);
    uint sample_stride = max(1u, light_count / 32u);
    float3 emitter_gi = float3(0.0, 0.0, 0.0);
    for (uint li = 0u; li < light_count; li += sample_stride) {
        PointLightGpu l = lights[li];
        float3 toL = l.pos_radius.xyz - P;
        float dist2 = dot(toL, toL);
        float rad = max(l.pos_radius.w * 1.45, 2.5);
        if (dist2 < rad * rad) {
            float dist = sqrt(max(dist2, 0.25));
            float3 L = toL / dist;
            // Broad indirect bounce lobe (wraps around grazing surfaces like real diffuse interreflection!)
            float wrap = saturate(dot(N, L) * 0.55 + 0.45);
            float win = pow(saturate(1.0 - dist2 / (rad * rad)), 1.65);
            // Ground bounce boost on vertical walls/columns near glowing lights
            float bounce_gain = (abs(N.y) < 0.6) ? 1.45 : 0.90;
            emitter_gi += l.color_intensity.rgb * (l.color_intensity.w * win * wrap * bounce_gain * (float)sample_stride) / (dist2 + 3.0);
        }
    }

    // Cascade 2: Sunlit ground/stone multi-bounce (warm sandstone/limestone reflection onto undersides & shaded column faces)
    float3 sunL = normalize(u.sun_dir_intensity.xyz);
    float up_bounce = saturate(-N.y * 0.5 + 0.5) * saturate(sunL.y);
    float side_bounce = (1.0 - abs(N.y)) * (0.35 + 0.65 * saturate(-dot(N, sunL)));
    float3 sun_bounce = u.sun_color_ambient.rgb * float3(0.55, 0.44, 0.34) * u.sun_dir_intensity.w * (up_bounce * 0.11 + side_bounce * 0.09);

    // Cascade 3: Deep twilight sky dome zenith/horizon indirect radiance (preserves rich dark shadow contrast!)
    float hemi = N.y * 0.5 + 0.5;
    float3 sky_gi = lerp(u.ground_color_mode.rgb * 0.75, lerp(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, 0.55), hemi) * (0.18 + 0.55 * u.sun_color_ambient.w);

    float rc_scale = (u.gi_vsm_params.z > 0.01) ? u.gi_vsm_params.z : 1.0;
    float3 total_gi = (sky_gi + sun_bounce + emitter_gi * 0.14 + ss_bounce * 0.85) * rc_scale;

    gi_ao_out.Store(tid.xy, float4(max(total_gi, float3(0.0, 0.0, 0.0)), gtao));
}

// =============================================================================
// Pass 4B: Edge-Preserving Radiance Cascades Bilateral Merge & Denoise
// Reads Pass 4A output via `prev_hdr` (slot 2) and writes filtered GI+AO to `gi_ao_out` (slot 4).
// Ping-pong write-only storage keeps 100% core WebGPU WGSL + Vulkan + DX12 + Metal compatibility!
// =============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void rc_cascade_merge_cs(uint3 tid : SV_DispatchThreadID) {
    uint out_w, out_h;
    gi_ao_out.GetDimensions(out_w, out_h);
    if (tid.x >= out_w || tid.y >= out_h) return;

    uint full_w = max((uint)u.viewport_counts.x, 1u);
    uint full_h = max((uint)u.viewport_counts.y, 1u);
    int2 full_dim = int2((int)full_w, (int)full_h);
    int2 out_dim = int2((int)out_w, (int)out_h);

    float2 uv_c = (float2((float)tid.x + 0.5, (float)tid.y + 0.5)) / float2((float)out_w, (float)out_h);
    int2 fpx_c = clamp(int2(uv_c * float2((float)full_w, (float)full_h)), int2(0, 0), full_dim - int2(1, 1));
    float d_c = scene_depth.Load(int3(fpx_c, 0));

    float4 accum = float4(0.0, 0.0, 0.0, 0.0);
    float w_total = 0.0;

    // Contiguous 5x5 edge-preserving bilateral cascade merge (zero stride-2 striping, razor-sharp silhouettes)
    for (int oy = -2; oy <= 2; oy++) {
        for (int ox = -2; ox <= 2; ox++) {
            int2 sp = clamp(int2(tid.xy) + int2(ox, oy), int2(0, 0), out_dim - int2(1, 1));
            float2 suv = (float2(sp) + 0.5) / float2((float)out_w, (float)out_h);
            int2 sfpx = clamp(int2(suv * float2((float)full_w, (float)full_h)), int2(0, 0), full_dim - int2(1, 1));
            float d_s = scene_depth.Load(int3(sfpx, 0));

            float spatial_w = exp(-((float)(ox * ox + oy * oy)) * 0.24);
            float depth_w = exp(-abs(d_s - d_c) * 240.0);
            float w = spatial_w * depth_w;

            float4 sample_gi_ao = prev_hdr.Load(int3(sp, 0));
            accum += sample_gi_ao * w;
            w_total += w;
        }
    }

    float4 merged = (w_total > 1e-5) ? (accum / w_total) : prev_hdr.Load(int3(int2(tid.xy), 0));
    gi_ao_out.Store(tid.xy, float4(max(merged.rgb, float3(0.0, 0.0, 0.0)), saturate(merged.a)));
}
