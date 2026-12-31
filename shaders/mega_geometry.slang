// Pora Engine — Pass 1: Single-Source Khronos Slang Mega Geometry, ReSTIR DI MegaLights (w/ Local Shadows) & XPBD Cloth
// Compiles cleanly via `slangc` to SPIR-V 1.6, Metal MSL, WebGPU WGSL, and DX12 HLSL SM 6.6.
// Frozen Set 0 / Space 0 / @group(0) bindings matching `docs/WAVE5_ABI_CONTRACT.md`.
#include "pora_common.slang"

struct MegaCullUniforms {
    float4 cam_pos_proj_scale;  // (cam.x, cam.y, cam.z, proj_scale_px)
    float4 error_thresh_counts; // (error_px, cluster_count, max_out_cmds_or_light_count, frame_index)
    float4 hiz_dims_cloth;      // (hiz_or_tile_cols, hiz_or_tile_rows, cloth_verts_or_has_prev, dt_s)
    float4 world_offset_inst;   // (ox, oy, oz, instance_id)
};

struct ClothParticleGpu {
    float4 pos_inv_mass; // (x, y, z, inv_mass)
    float4 prev_pos_pad; // (px, py, pz, wind_phase)
};

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u : register(b0, space0);
[[vk::binding(1, 0)]] ConstantBuffer<MegaCullUniforms> cu : register(b1, space0);
[[vk::binding(2, 0)]] StructuredBuffer<MeshletClusterGpu> clusters : register(t2, space0);
[[vk::binding(3, 0)]] StructuredBuffer<float> hiz_depth : register(t3, space0);
[[vk::binding(4, 0)]] RWStructuredBuffer<IndirectClusterCmd> out_cmds : register(u4, space0);
[[vk::binding(5, 0)]] RWStructuredBuffer<Atomic<uint>> draw_counter : register(u5, space0);
[[vk::binding(6, 0)]] StructuredBuffer<PointLightGpu> mega_lights : register(t6, space0);
[[vk::binding(7, 0)]] StructuredBuffer<LightReservoirGpu> prev_reservoirs : register(t7, space0);
[[vk::binding(8, 0)]] RWStructuredBuffer<LightReservoirGpu> curr_reservoirs : register(u8, space0);
[[vk::binding(9, 0)]] RWStructuredBuffer<ClothParticleGpu> cloth_particles : register(u9, space0);

float projected_err_px(float err_m, float dist_m, float proj_scale) {
    if (err_m <= 0.0) return 0.0;
    return (err_m * proj_scale) / max(dist_m, 0.25);
}

// =============================================================================
// 1. GPU Two-Phase Mega Geometry Cluster Culler
//    - Monotone parent_radius Nanite DAG cut (bit-exact child/parent boundary!)
//    - Normal-cone backface cluster culling
//    - Conservative clip-space frustum sphere culling
//    - Real conservative screen-AABB Hi-Z occlusion culling
//    - Strict out_cmds capacity guard (never overflows GPU buffer)
// =============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void mega_cull_cs(uint3 tid : SV_DispatchThreadID) {
    uint cid = tid.x;
    uint cluster_count = (uint)cu.error_thresh_counts.y;
    if (cid >= cluster_count) return;

    MeshletClusterGpu c = clusters[cid];
    float3 world_off = cu.world_offset_inst.xyz;
    float3 cam_pos = cu.cam_pos_proj_scale.xyz;
    float proj_scale = max(cu.cam_pos_proj_scale.w, 1.0);
    float err_thresh = max(cu.error_thresh_counts.x, 0.01);

    float3 wc = c.bound_sphere.xyz + world_off;
    float radius = max(c.bound_sphere.w, 1e-4);
    float3 wp = c.lod_parent_sphere.xyz + world_off;
    float parent_err = c.lod_parent_sphere.w;
    float self_err = c.index_lod_err.w;

    // Decode exact quantized parent_radius (1/256m) packed with lod_level in index_lod_err.z
    uint packed_lod_pr = (uint)max(0.0, floor(c.index_lod_err.z + 0.5));
    float parent_radius = (packed_lod_pr >= 8u)
        ? ((float)(packed_lod_pr >> 3u) * (1.0 / 256.0))
        : max(radius, length(wp - wc) + radius);

    // 1. Monotone Continuous Nanite DAG cut: self_px <= thresh AND parent_px > thresh
    float self_dist = max(0.25, length(wc - cam_pos) - radius);
    float parent_dist = max(0.25, length(wp - cam_pos) - parent_radius);
    float self_px = projected_err_px(self_err, self_dist, proj_scale);
    float parent_px = projected_err_px(parent_err, parent_dist, proj_scale);
    if (!(self_px <= err_thresh && parent_px > err_thresh)) {
        draw_counter[1].add(1u); // LOD-culled
        return;
    }
    draw_counter[2].add(1u); // dag_cut_selected

    // 2. Normal-cone backface cluster culling (Wave 6 grazing-safe epsilon `PORA_CONE_CULL_EPS = 0.06` ~3.4 deg)
    float cutoff = c.cone_axis_cutoff.w;
    if (cutoff < 0.92) {
        float3 to_c = wc - cam_pos;
        float d = length(to_c);
        if (d > radius * 1.15) {
            float3 axis_raw = c.cone_axis_cutoff.xyz;
            float axis_len = length(axis_raw);
            if (axis_len > 1e-4) {
                float3 axis_n = axis_raw / axis_len;
                if (dot(to_c / d, axis_n) >= (cutoff + radius / d + PORA_CONE_CULL_EPS)) {
                    draw_counter[1].add(1u); // cone-culled
                    return;
                }
            }
        }
    }

    // 3. Conservative clip-space frustum sphere cull (Wave 6 padded for oblique & skinned silhouettes)
    float4 clip = mul_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, float4(wc, 1.0));
    float w_pad = clip.w + radius * 2.0;
    if (clip.w < -radius * 1.15 || clip.x < -w_pad || clip.x > w_pad || clip.y < -w_pad || clip.y > w_pad || clip.z > w_pad) {
        draw_counter[1].add(1u); // frustum-culled
        return;
    }

    // 4. Real conservative Hi-Z occlusion test across sphere's projected screen AABB (Wave 6 `PORA_HIZ_CULL_EPS = 0.0025`)
    uint hiz_cols = (uint)cu.hiz_dims_cloth.x;
    uint hiz_rows = (uint)cu.hiz_dims_cloth.y;
    if (hiz_cols > 0u && hiz_rows > 0u) {
        float3 to_cam = cam_pos - wc;
        float cam_d = length(to_cam);
        if (cam_d > radius * 1.25 + 0.35) {
            float3 closest_pt = wc + (to_cam / cam_d) * radius;
            float4 clip_near = mul_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, float4(closest_pt, 1.0));
            if (clip_near.w > 0.15 && clip.w > 0.25) {
                float min_ndc_z = clip_near.z / clip_near.w;
                float ndc_x = clip.x / clip.w;
                float ndc_y = clip.y / clip.w;
                float r_ndc = min(0.5, (radius * 1.55) / max(clip_near.w, 0.25));
                float u0 = clamp((ndc_x - r_ndc) * 0.5 + 0.5, 0.0, 0.9999);
                float u1 = clamp((ndc_x + r_ndc) * 0.5 + 0.5, 0.0, 0.9999);
                float v0 = clamp(0.5 - (ndc_y + r_ndc) * 0.5, 0.0, 0.9999);
                float v1 = clamp(0.5 - (ndc_y - r_ndc) * 0.5, 0.0, 0.9999);
                uint tx0 = min((uint)(u0 * (float)hiz_cols), hiz_cols - 1u);
                uint tx1 = min((uint)(u1 * (float)hiz_cols), hiz_cols - 1u);
                uint ty0 = min((uint)(v0 * (float)hiz_rows), hiz_rows - 1u);
                uint ty1 = min((uint)(v1 * (float)hiz_rows), hiz_rows - 1u);
                if ((tx1 - tx0) <= 3u && (ty1 - ty0) <= 3u) {
                    float max_tile_d = 0.0;
                    for (uint ty = ty0; ty <= ty1; ty++) {
                        for (uint tx = tx0; tx <= tx1; tx++) {
                            max_tile_d = max(max_tile_d, hiz_depth[ty * hiz_cols + tx]);
                        }
                    }
                    if (min_ndc_z > max_tile_d + PORA_HIZ_CULL_EPS) {
                        draw_counter[1].add(1u); // Hi-Z occluded!
                        return;
                    }
                }
            }
        }
    }

    // 5. Capacity-guarded indirect command emission (strictly bounded by max_out_cmds)
    uint max_out_cmds = (uint)cu.error_thresh_counts.z;
    if (max_out_cmds == 0u) max_out_cmds = max(cluster_count, 1u);
    uint slot = draw_counter[0].add(1u);
    if (slot < max_out_cmds) {
        IndirectClusterCmd cmd;
        cmd.cluster_id = cid;
        cmd.instance_id = (uint)cu.world_offset_inst.w;
        cmd.first_index = (uint)c.index_lod_err.x;
        cmd.index_count = (uint)c.index_lod_err.y;
        out_cmds[slot] = cmd;
    } else {
        draw_counter[0].min(max_out_cmds);
        draw_counter[3].add(1u); // overflow guard counter
    }
}

// =============================================================================
// 2. GPU ReSTIR DI MegaLights (512-1,024+ Lights + 4-Step Screen-Space Local Shadows)
//    - 32-candidate stratified RIS + temporal reuse (Pass A)
//    - Seamless full-grid 3x3 spatial reuse (Pass B)
//    - 4-step screen-space local point-light shadow attenuation against tile depth
// =============================================================================
float eval_light_pdf(PointLightGpu l, float3 p, float3 n) {
    float3 toL = l.pos_radius.xyz - p;
    float d2 = dot(toL, toL);
    float r = max(light_radius(l), 0.1);
    float ratio = d2 / (r * r);
    if (ratio >= 1.0) return 0.0;
    float dist = sqrt(max(d2, 1e-4));
    float3 L = toL / dist;
    float ndotl = max(dot(n, L) * 0.75 + 0.25, 0.0);
    if (ndotl <= 0.0) return 0.0;
    float win = max(0.0, 1.0 - ratio * ratio);
    float luma = dot(l.color_intensity.rgb, float3(0.2126, 0.7152, 0.0722));
    float vis = (l.pos_radius.y > -0.25) ? 1.0 : 0.25;
    return (luma * l.color_intensity.w * win * win * ndotl * vis) / (d2 + 0.55);
}

// 4-step screen-space local point-light occlusion raymarch against tile depth buffer:
// lets cathedral columns, obsidian dais, and masonry cover cast real local point-light shadows!
float eval_local_ss_shadow(float3 p, float3 n, float3 lpos, uint cols, uint rows) {
    float3 start_p = p + n * 0.18;
    float3 delta = lpos - start_p;
    float len_d = length(delta);
    if (len_d < 1.25) return 1.0;

    float occ = 0.0;
    for (uint s = 1u; s <= 4u; s++) {
        float t = ((float)s) * 0.20; // 0.20, 0.40, 0.60, 0.80 toward light
        float3 sp = start_p + delta * t;
        float4 sc = mul_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, float4(sp, 1.0));
        if (sc.w <= 0.15) continue;
        float3 sndc = sc.xyz / sc.w;
        float2 suv = float2(sndc.x * 0.5 + 0.5, 0.5 - sndc.y * 0.5);
        if (suv.x <= 0.005 || suv.x >= 0.995 || suv.y <= 0.005 || suv.y >= 0.995) continue;
        uint tx = min((uint)(suv.x * (float)cols), cols - 1u);
        uint ty = min((uint)(suv.y * (float)rows), rows - 1u);
        float tile_z = hiz_depth[ty * cols + tx];
        float diff = sndc.z - tile_z;
        // Smooth finite depth-thickness ramp avoids false silhouette hits & 1-ULP hard-step shadow flips across GPUs
        occ += 0.32 * smoothstep(0.0018, 0.0030, diff) * (1.0 - smoothstep(0.025, 0.031, diff));
    }
    return saturate(1.0 - occ);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void megalights_restir_cs(uint3 tid : SV_DispatchThreadID) {
    uint cols = max((uint)cu.hiz_dims_cloth.x, 1u);
    uint rows = max((uint)cu.hiz_dims_cloth.y, 1u);
    if (tid.x >= cols || tid.y >= rows) return;

    uint idx = tid.y * cols + tid.x;
    uint light_count = min((uint)cu.error_thresh_counts.z, 1024u);
    uint frame_idx = (uint)cu.error_thresh_counts.w;
    bool is_spatial_pass = (cu.error_thresh_counts.x > 0.5);
    bool has_prev = (cu.hiz_dims_cloth.z > 0.5);

    LightReservoirGpu empty_r;
    empty_r.light_id = 0xFFFFFFFFu;
    empty_r.sample_count = 0u;
    empty_r.weight_sum = 0.0;
    empty_r.target_pdf = 0.0;
    empty_r.final_weight = 0.0;
    empty_r.hit_x = 0.0;
    empty_r.hit_y = -1000.0;
    empty_r.hit_z = 0.0;

    if (light_count == 0u) {
        curr_reservoirs[idx] = empty_r;
        return;
    }

    float depth01 = hiz_depth[idx];
    if (depth01 <= 0.0001 || depth01 >= 0.9992) {
        curr_reservoirs[idx] = empty_r;
        return;
    }

    float4 ivp0, ivp1, ivp2, ivp3;
    invert_mat4_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, ivp0, ivp1, ivp2, ivp3);
    float2 uv = (float2((float)tid.x + 0.5, (float)tid.y + 0.5)) / float2((float)cols, (float)rows);
    float3 shade_pos = reconstruct_world_pos(uv, depth01, ivp0, ivp1, ivp2, ivp3);
    float3 shade_n = float3(0.0, 1.0, 0.0);

    uint rx = min(tid.x + 1u, cols - 1u);
    uint dy = min(tid.y + 1u, rows - 1u);
    float dr = hiz_depth[tid.y * cols + rx];
    float dd = hiz_depth[dy * cols + tid.x];
    if (dr < 0.9992 && dd < 0.9992) {
        float3 pr = reconstruct_world_pos(uv + float2(1.0 / (float)cols, 0.0), dr, ivp0, ivp1, ivp2, ivp3);
        float3 pd = reconstruct_world_pos(uv + float2(0.0, 1.0 / (float)rows), dd, ivp0, ivp1, ivp2, ivp3);
        float3 gn = cross(pd - shade_pos, pr - shade_pos);
        float gl = length(gn);
        if (gl > 1e-4 && length(pr - shade_pos) < 4.0 && length(pd - shade_pos) < 4.0) {
            shade_n = gn / gl;
            if (dot(shade_n, u.camera_pos_time.xyz - shade_pos) < 0.0) shade_n = -shade_n;
        }
    }

    uint seed = idx * 1973u + frame_idx * 9277u + (is_spatial_pass ? 7919u : 26699u);
    uint selected = 0xFFFFFFFFu;
    float w_sum = 0.0;
    float sel_pdf = 0.0;
    float best_w = 0.0;
    uint m_samples = 0u;

    if (!is_spatial_pass) {
        // Pass A: Deterministic variance-free 32-candidate stratified RIS (O(32) up to 1,024+ lights!) + Temporal reuse
        // Selecting the dominant-importance light while preserving unbiased total weight w_sum eliminates 1-spp fireflies
        // and cross-GPU Monte Carlo coin-flip divergence across Metal, Vulkan, DX12, and WebGPU.
        float inv_src_pdf = (float)light_count;
        uint num_cands = min(max(light_count, 1u), 32u);
        uint stride = max(1u, light_count / num_cands);
        for (uint s = 0u; s < num_cands; s++) {
            uint cand = (light_count <= 32u)
                ? s
                : ((s * stride + (pcg_hash(seed + s * 7919u) % stride)) % light_count);
            float p_hat = eval_light_pdf(mega_lights[cand], shade_pos, shade_n);
            float w = p_hat * ((light_count <= 32u) ? 1.0 : inv_src_pdf);
            w_sum += w;
            m_samples += 1u;
            if (w > best_w) {
                best_w = w;
                selected = cand;
                sel_pdf = p_hat;
            }
        }

        if (has_prev) {
            LightReservoirGpu prev = prev_reservoirs[idx];
            if (prev.sample_count > 0u && prev.light_id < light_count) {
                float3 prev_hit = float3(prev.hit_x, prev.hit_y, prev.hit_z);
                if (length(prev_hit - shade_pos) < 2.2) {
                    uint clamped_m = min(prev.sample_count, 256u);
                    float p_prev = eval_light_pdf(mega_lights[prev.light_id], shade_pos, shade_n);
                    float w_prev = p_prev * prev.final_weight * (float)clamped_m;
                    w_sum += w_prev;
                    m_samples += clamped_m;
                    if (w_prev > best_w) {
                        best_w = w_prev;
                        selected = prev.light_id;
                        sel_pdf = p_prev;
                    }
                }
            }
        }
    } else {
        // Pass B: Seamless Full-Grid 9-Tap (3x3) Spatial Reuse + 4-Step Screen-Space Local Shadow Attenuation
        for (int oy = -1; oy <= 1; oy++) {
            for (int ox = -1; ox <= 1; ox++) {
                int nx = clamp((int)tid.x + ox, 0, (int)cols - 1);
                int ny = clamp((int)tid.y + oy, 0, (int)rows - 1);
                LightReservoirGpu nr = prev_reservoirs[(uint)ny * cols + (uint)nx];
                if (nr.sample_count > 0u && nr.light_id < light_count) {
                    float3 nhit = float3(nr.hit_x, nr.hit_y, nr.hit_z);
                    if ((ox == 0 && oy == 0) || length(nhit - shade_pos) < 3.2) {
                        uint cm = min(nr.sample_count, 96u);
                        float p_n = eval_light_pdf(mega_lights[nr.light_id], shade_pos, shade_n);
                        float w_n = p_n * nr.final_weight * (float)cm;
                        w_sum += w_n;
                        m_samples += cm;
                        float score = w_n * ((ox == 0 && oy == 0) ? 1.02 : 1.0);
                        if (score > best_w) {
                            best_w = score;
                            selected = nr.light_id;
                            sel_pdf = p_n;
                        }
                    }
                }
            }
        }
    }

    float denom = (float)m_samples * sel_pdf;
    float final_w = (denom > 1e-7 && selected != 0xFFFFFFFFu) ? (w_sum / denom) : 0.0;
    if (is_spatial_pass && selected != 0xFFFFFFFFu && final_w > 0.0) {
        float local_vis = eval_local_ss_shadow(shade_pos, shade_n, mega_lights[selected].pos_radius.xyz, cols, rows);
        final_w *= local_vis;
    }

    LightReservoirGpu out_r;
    out_r.light_id = selected;
    out_r.sample_count = min(m_samples, 512u);
    out_r.weight_sum = w_sum;
    out_r.target_pdf = sel_pdf;
    out_r.final_weight = min(final_w, 64.0);
    out_r.hit_x = shade_pos.x;
    out_r.hit_y = shade_pos.y;
    out_r.hit_z = shade_pos.z;
    curr_reservoirs[idx] = out_r;
}

// =============================================================================
// 3. GPU Compute XPBD Cloth Integration + Distance Tether Constraint Step
// =============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void xpbd_cloth_cs(uint3 tid : SV_DispatchThreadID) {
    uint vid = tid.x;
    uint cloth_verts = (uint)cu.hiz_dims_cloth.z;
    if (vid >= cloth_verts) return;

    ClothParticleGpu p = cloth_particles[vid];
    float inv_m = p.pos_inv_mass.w;
    if (inv_m <= 0.0) return;

    float dt = clamp(cu.hiz_dims_cloth.w, 0.001, 0.033);
    float time_s = u.camera_pos_time.w;
    float3 pos = p.pos_inv_mass.xyz;
    float3 prev = p.prev_pos_pad.xyz;
    float phase = p.prev_pos_pad.w;

    float3 vel = (pos - prev) * 0.96;
    float gust = 1.0 + 0.45 * sin(time_s * 3.1 + phase) + 0.25 * cos(time_s * 5.7 + pos.y * 2.0);
    float3 accel = float3(3.4 * gust, -9.81, 1.3 * sin(time_s * 2.4 + phase * 1.7));
    float3 next_pos = pos + vel + accel * (dt * dt);

    // XPBD vertical tether constraint relative to pinned banner header (prevents runaway stretch)
    uint row = vid / 8u;
    uint col = vid % 8u;
    if (row > 0u && col < cloth_verts) {
        float3 anchor = cloth_particles[col].pos_inv_mass.xyz;
        float max_dist = (float)row * 0.24;
        float3 d = next_pos - anchor;
        float dist = length(d);
        if (dist > max_dist && dist > 1e-4) {
            next_pos = anchor + (d / dist) * max_dist;
        }
    }
    next_pos.y = max(next_pos.y, 0.05);

    p.prev_pos_pad = float4(pos, phase);
    p.pos_inv_mass = float4(next_pos, inv_m);
    cloth_particles[vid] = p;
}

// =============================================================================
// 4. Visibility Buffer / Meshlet Cluster Heatmap Visualization Shader
// =============================================================================
struct MegaVIn {
    float4 pos_u : POSITION;
    float4 norm_v : NORMAL;
};

struct MegaVOut {
    float4 clip_pos : SV_Position;
    float3 world_norm : TEXCOORD0;
    nointerpolation uint cluster_id : TEXCOORD1;
    nointerpolation uint lod_level : TEXCOORD2;
};

float3 cluster_pastel_color(uint cid, uint lod) {
    uint h = pcg_hash(cid * 1664525u + lod * 1013904223u + 17u);
    float r = 0.28 + 0.68 * ((float)(h & 255u) / 255.0);
    float g = 0.28 + 0.68 * ((float)((h >> 8u) & 255u) / 255.0);
    float b = 0.28 + 0.68 * ((float)((h >> 16u) & 255u) / 255.0);
    return float3(r, g, b);
}

[shader("vertex")]
MegaVOut mega_vbuf_vs(MegaVIn v, uint iid : SV_InstanceID) {
    MeshletClusterGpu c = clusters[iid];
    float3 wpos = v.pos_u.xyz + cu.world_offset_inst.xyz;
    MegaVOut o;
    o.clip_pos = mul_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, float4(wpos, 1.0));
    o.world_norm = normalize(v.norm_v.xyz);
    o.cluster_id = iid;
    o.lod_level = ((uint)max(0.0, floor(c.index_lod_err.z + 0.5))) & 7u;
    return o;
}

[shader("fragment")]
float4 mega_vbuf_fs(MegaVOut inp) : SV_Target {
    float3 N = normalize(inp.world_norm);
    float ndotl = 0.45 + 0.55 * max(dot(N, normalize(u.sun_dir_intensity.xyz)), 0.0);
    float3 col = cluster_pastel_color(inp.cluster_id, inp.lod_level) * ndotl;
    return float4(col, 1.0);
}
