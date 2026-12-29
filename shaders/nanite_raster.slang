// Pora Engine — Pass N1: Single-Source Khronos Slang Wave 8 Hybrid SW/HW GPU Visibility Buffer Rasterizer
//   - Non-Indexed Vertex-Pull HW VisBuffer (`nanite_hw_vis_vs` / `nanite_hw_vis_fs`): ZERO SV_PrimitiveID,
//     ZERO stage_in Metal buffer(10) collision, single `drawIndirect({372, hw_cnt, 0, 0})`.
//   - 2-Pass 32-Bit Atomic SW Micro-Triangle Compute Rasterizer (`nanite_sw_clear_cs` -> `nanite_sw_depth_cs`
//     -> `nanite_sw_vis_cs`): ZERO u64 atomics, ZERO spinlocks, deterministic bit-exact full 32-bit D32F depth!
//   - Depth-Accurate Merge (`nanite_vis_merge_cs`): merges HW `R32_UINT`+`D32F` with SW `vis_sw_depth`+`vis_sw_id`
//     into canonical `merged_vis_out (R32_UINT, bit 31 = NANITE_VIS_SW_BIT)` + `merged_depth_out (R32_FLOAT)`.
// Frozen Set 0 / Space 0 / @group(0) bindings matching `docs/WAVE8_ABI_CONTRACT.md` §3.2 Pass N1.
#include "pora_common.slang"

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u : register(b0, space0);
[[vk::binding(1, 0)]] StructuredBuffer<DrawInstance> instances : register(t1, space0);
[[vk::binding(2, 0)]] StructuredBuffer<NaniteClusterGpu> nanite_clusters : register(t2, space0);
[[vk::binding(3, 0)]] StructuredBuffer<NaniteDrawTaskGpu> vis_tasks : register(t3, space0);
[[vk::binding(4, 0)]] StructuredBuffer<uint> queues_packed : register(t4, space0);
[[vk::binding(5, 0)]] StructuredBuffer<VertexGpu> vertices : register(t5, space0);
[[vk::binding(6, 0)]] StructuredBuffer<uint> nanite_packed_tris : register(t6, space0);
[[vk::binding(7, 0)]] RWStructuredBuffer<Atomic<uint>> vis_sw_depth : register(u7, space0);
[[vk::binding(8, 0)]] RWStructuredBuffer<Atomic<uint>> vis_sw_id : register(u8, space0);
[[vk::binding(9, 0)]] Texture2D<uint> hw_vis_tex : register(t9, space0);
[[vk::binding(10, 0)]] Texture2D<float> hw_depth_tex : register(t10, space0);
[[vk::binding(11, 0)]] [[vk::image_format("r32ui")]] WTexture2D<uint> merged_vis_out : register(u11, space0);
[[vk::binding(12, 0)]] [[vk::image_format("r32f")]] WTexture2D<float> merged_depth_out : register(u12, space0);

struct NaniteHwVSOut {
    float4 clip_pos : SV_Position;
    nointerpolation uint vis_word : TEXCOORD0;
};

float4 transform_nanite_vertex_clip(float3 local_pos, DrawInstance inst) {
    float yaw = inst.pos_yaw.w;
    float s = sin(yaw);
    float c = cos(yaw);
    float3 scaled = local_pos * inst.scale_mesh.xyz;
    float3 wpos = float3(scaled.x * c + scaled.z * s, scaled.y, -scaled.x * s + scaled.z * c) + inst.pos_yaw.xyz;
    float4 clip_pos = mul_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, float4(wpos, 1.0));

    // Apply Halton sub-pixel TSR jitter identically across HW raster, SW raster, and Deferred Shade
    uint flags = (uint)u.svt_params.w;
    if ((flags & PORA_FLAG_TSR_MOTION) != 0u && u.ground_color_mode.w < 0.5) {
        float2 jitter_px = u.jitter_prev_jitter.xy;
        if (abs(jitter_px.x) + abs(jitter_px.y) > 1e-6) {
            float2 vp_dim = max(u.viewport_counts.xy, float2(1.0, 1.0));
            clip_pos.x += (jitter_px.x * 2.0 / vp_dim.x) * clip_pos.w;
            clip_pos.y -= (jitter_px.y * 2.0 / vp_dim.y) * clip_pos.w;
        }
    }
    return clip_pos;
}

// =============================================================================
// 1. Hardware Non-Indexed Vertex-Pull Visibility Buffer Rasterizer
//    Dispatched via `1x drawIndirect({372, hw_cnt, 0, 0})`.
//    Active bindings: 0 (1 UBO), 1..6 (6/8 Storage Buffers).
// =============================================================================
[shader("vertex")]
NaniteHwVSOut nanite_hw_vis_vs(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    NaniteHwVSOut o;
    o.clip_pos = float4(0.0, 0.0, 2.0, 1.0);
    o.vis_word = 0u;

    uint vis_slot_id = queues_packed[iid];
    if (vis_slot_id >= MAX_NANITE_VIS_CLUSTERS) return o;

    NaniteDrawTaskGpu task = vis_tasks[vis_slot_id];
    NaniteClusterGpu cl = nanite_clusters[task.cluster_id];
    uint tri_count = min(cl.counts_lod_page & 0xFFu, MAX_NANITE_TRIS_PER_CLUSTER);
    uint tri_id = vid / 3u;
    if (tri_id >= tri_count) return o;

    uint corner = vid - tri_id * 3u;
    uint3 tri_v = unpack_nanite_tri(nanite_packed_tris[cl.first_tri + tri_id]);
    uint local_v = (corner == 0u) ? tri_v.x : ((corner == 1u) ? tri_v.y : tri_v.z);
    uint base_vert = ((task.flags_lod_mesh & 2u) != 0u)
        ? ((task.flags_lod_mesh >> 16u) << 6u)
        : cl.first_vertex;

    VertexGpu v = vertices[base_vert + local_v];
    DrawInstance inst = instances[task.instance_id];
    o.clip_pos = transform_nanite_vertex_clip(v.pos_u.xyz, inst);
    o.vis_word = pack_nanite_vis_word(vis_slot_id, tri_id);
    return o;
}

[shader("fragment")]
uint nanite_hw_vis_fs(NaniteHwVSOut inp) : SV_Target {
    return inp.vis_word;
}

// =============================================================================
// 2. SW Visibility Buffer Clear (`nanite_sw_clear_cs`)
//    Initializes `vis_sw_depth` to `0x3F800000u` (`1.0f`) and `vis_sw_id` to `0u`.
//    Active bindings: 0 (1 UBO), 7..8 (2/8 Storage Buffers).
// =============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void nanite_sw_clear_cs(uint3 tid : SV_DispatchThreadID) {
    uint vp_w = max((uint)u.viewport_counts.x, 1u);
    uint vp_h = max((uint)u.viewport_counts.y, 1u);
    if (tid.x >= vp_w || tid.y >= vp_h) return;
    uint idx = tid.y * vp_w + tid.x;
    vis_sw_depth[idx].store(0x3F800000u);
    vis_sw_id[idx].store(0u);
}

// CCW-positive edge function in Y-down screen pixel space:
// matches hardware CCW front-facing winding (`perspective_rh_zo`) identically!
float sw_edge_ccw(float2 a, float2 b, float2 p) {
    return (b.x - a.x) * (a.y - p.y) - (a.y - b.y) * (p.x - a.x);
}

bool sw_is_top_left(float2 a, float2 b) {
    return (b.y > a.y) || (a.y == b.y && b.x < a.x);
}

float4 transform_nanite_vertex_clip_fast(
    float3 local_pos, float3 scale, float3 inst_pos, float s, float c, float2 jitter_ndc
) {
    float3 scaled = local_pos * scale;
    float3 wpos = float3(scaled.x * c + scaled.z * s, scaled.y, -scaled.x * s + scaled.z * c) + inst_pos;
    float4 clip_pos = mul_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, float4(wpos, 1.0));
    clip_pos.x += jitter_ndc.x * clip_pos.w;
    clip_pos.y += jitter_ndc.y * clip_pos.w;
    return clip_pos;
}

float2 get_nanite_jitter_ndc(float2 vp_dim) {
    uint flags = (uint)u.svt_params.w;
    if ((flags & PORA_FLAG_TSR_MOTION) != 0u && u.ground_color_mode.w < 0.5) {
        float2 jitter_px = u.jitter_prev_jitter.xy;
        if (abs(jitter_px.x) + abs(jitter_px.y) > 1e-6) {
            return float2(jitter_px.x * 2.0 / vp_dim.x, -jitter_px.y * 2.0 / vp_dim.y);
        }
    }
    return float2(0.0, 0.0);
}

// =============================================================================
// 3. SW Micro-Triangle Compute Rasterizer — Subpass 1: Atomic Min 32-Bit Depth
//    Dispatched via `dispatchIndirect(sw_cnt, 1, 1)` (1 workgroup = 1 SW cluster).
//    Active bindings: 0 (1 UBO), 1..7 (7/8 Storage Buffers).
// =============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void nanite_sw_depth_cs(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint vis_slot_id = queues_packed[MAX_NANITE_VIS_CLUSTERS + gid.x];
    if (vis_slot_id >= MAX_NANITE_VIS_CLUSTERS) return;

    NaniteDrawTaskGpu task = vis_tasks[vis_slot_id];
    NaniteClusterGpu cl = nanite_clusters[task.cluster_id];
    DrawInstance inst = instances[task.instance_id];
    uint base_vert = ((task.flags_lod_mesh & 2u) != 0u)
        ? ((task.flags_lod_mesh >> 16u) << 6u)
        : cl.first_vertex;

    uint vp_w = max((uint)u.viewport_counts.x, 1u);
    uint vp_h = max((uint)u.viewport_counts.y, 1u);
    float vp_wf = (float)vp_w;
    float vp_hf = (float)vp_h;
    float yaw = inst.pos_yaw.w;
    float s = sin(yaw);
    float c = cos(yaw);
    float3 inst_sc = inst.scale_mesh.xyz;
    float3 inst_pos = inst.pos_yaw.xyz;
    float2 jitter_ndc = get_nanite_jitter_ndc(float2(vp_wf, vp_hf));
    uint tri_count = min(cl.counts_lod_page & 0xFFu, MAX_NANITE_TRIS_PER_CLUSTER);
    bool double_sided = ((cl.cluster_flags & NANITE_CLUSTER_DOUBLE_SIDED) != 0u);

    for (uint tri_id = lid.x; tri_id < tri_count; tri_id += 64u) {
        uint3 tv = unpack_nanite_tri(nanite_packed_tris[cl.first_tri + tri_id]);
        float4 c0 = transform_nanite_vertex_clip_fast(vertices[base_vert + tv.x].pos_u.xyz, inst_sc, inst_pos, s, c, jitter_ndc);
        float4 c1 = transform_nanite_vertex_clip_fast(vertices[base_vert + tv.y].pos_u.xyz, inst_sc, inst_pos, s, c, jitter_ndc);
        float4 c2 = transform_nanite_vertex_clip_fast(vertices[base_vert + tv.z].pos_u.xyz, inst_sc, inst_pos, s, c, jitter_ndc);
        if (c0.w <= 1e-4 || c1.w <= 1e-4 || c2.w <= 1e-4) continue;

        float iw0 = 1.0 / c0.w;
        float iw1 = 1.0 / c1.w;
        float iw2 = 1.0 / c2.w;
        float2 p0 = float2((c0.x * iw0 * 0.5 + 0.5) * vp_wf, (0.5 - c0.y * iw0 * 0.5) * vp_hf);
        float2 p1 = float2((c1.x * iw1 * 0.5 + 0.5) * vp_wf, (0.5 - c1.y * iw1 * 0.5) * vp_hf);
        float2 p2 = float2((c2.x * iw2 * 0.5 + 0.5) * vp_wf, (0.5 - c2.y * iw2 * 0.5) * vp_hf);
        float z0 = c0.z * iw0;
        float z1 = c1.z * iw1;
        float z2 = c2.z * iw2;

        float area = sw_edge_ccw(p0, p1, p2);
        if (area < 0.0 && double_sided) {
            float2 tp = p1; p1 = p2; p2 = tp;
            float tz = z1; z1 = z2; z2 = tz;
            area = -area;
        }
        if (area <= 1e-6) continue;

        int min_x = max(0, (int)ceil(min(p0.x, min(p1.x, p2.x)) - 0.5));
        int max_x = min((int)vp_w - 1, (int)floor(max(p0.x, max(p1.x, p2.x)) - 0.5));
        int min_y = max(0, (int)ceil(min(p0.y, min(p1.y, p2.y)) - 0.5));
        int max_y = min((int)vp_h - 1, (int)floor(max(p0.y, max(p1.y, p2.y)) - 0.5));
        if (min_x > max_x || min_y > max_y) continue;
        // Safety bound against degenerate oversized SW bbox
        if ((max_x - min_x + 1) * (max_y - min_y + 1) > 16384) continue;

        float inv_area = 1.0 / area;
        bool tl0 = sw_is_top_left(p1, p2);
        bool tl1 = sw_is_top_left(p2, p0);
        bool tl2 = sw_is_top_left(p0, p1);

        for (int py = min_y; py <= max_y; py++) {
            for (int px = min_x; px <= max_x; px++) {
                float2 p = float2((float)px + 0.5, (float)py + 0.5);
                float e0 = sw_edge_ccw(p1, p2, p);
                float e1 = sw_edge_ccw(p2, p0, p);
                float e2 = sw_edge_ccw(p0, p1, p);
                bool inside = ((e0 > 0.0) || (e0 == 0.0 && tl0))
                           && ((e1 > 0.0) || (e1 == 0.0 && tl1))
                           && ((e2 > 0.0) || (e2 == 0.0 && tl2));
                if (inside) {
                    float b0 = e0 * inv_area;
                    float b1 = e1 * inv_area;
                    float b2 = 1.0 - b0 - b1;
                    float z = b0 * z0 + b1 * z1 + b2 * z2;
                    if (z > 0.0 && z < 1.0) {
                        uint idx = (uint)py * vp_w + (uint)px;
                        vis_sw_depth[idx].min(asuint(z));
                    }
                }
            }
        }
    }
}

// =============================================================================
// 4. SW Micro-Triangle Compute Rasterizer — Subpass 2: Deterministic Atomic Max VisID
//    Run after UAV barrier on `vis_sw_depth`. Writes `vis_word | NANITE_VIS_SW_BIT`.
//    Active bindings: 0 (1 UBO), 1..8 (8/8 Storage Buffers — Core WebGPU SAFE!).
// =============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void nanite_sw_vis_cs(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint vis_slot_id = queues_packed[MAX_NANITE_VIS_CLUSTERS + gid.x];
    if (vis_slot_id >= MAX_NANITE_VIS_CLUSTERS) return;

    NaniteDrawTaskGpu task = vis_tasks[vis_slot_id];
    NaniteClusterGpu cl = nanite_clusters[task.cluster_id];
    DrawInstance inst = instances[task.instance_id];
    uint base_vert = ((task.flags_lod_mesh & 2u) != 0u)
        ? ((task.flags_lod_mesh >> 16u) << 6u)
        : cl.first_vertex;

    uint vp_w = max((uint)u.viewport_counts.x, 1u);
    uint vp_h = max((uint)u.viewport_counts.y, 1u);
    float vp_wf = (float)vp_w;
    float vp_hf = (float)vp_h;
    float yaw = inst.pos_yaw.w;
    float s = sin(yaw);
    float c = cos(yaw);
    float3 inst_sc = inst.scale_mesh.xyz;
    float3 inst_pos = inst.pos_yaw.xyz;
    float2 jitter_ndc = get_nanite_jitter_ndc(float2(vp_wf, vp_hf));
    uint tri_count = min(cl.counts_lod_page & 0xFFu, MAX_NANITE_TRIS_PER_CLUSTER);
    bool double_sided = ((cl.cluster_flags & NANITE_CLUSTER_DOUBLE_SIDED) != 0u);

    for (uint tri_id = lid.x; tri_id < tri_count; tri_id += 64u) {
        uint3 tv = unpack_nanite_tri(nanite_packed_tris[cl.first_tri + tri_id]);
        float4 c0 = transform_nanite_vertex_clip_fast(vertices[base_vert + tv.x].pos_u.xyz, inst_sc, inst_pos, s, c, jitter_ndc);
        float4 c1 = transform_nanite_vertex_clip_fast(vertices[base_vert + tv.y].pos_u.xyz, inst_sc, inst_pos, s, c, jitter_ndc);
        float4 c2 = transform_nanite_vertex_clip_fast(vertices[base_vert + tv.z].pos_u.xyz, inst_sc, inst_pos, s, c, jitter_ndc);
        if (c0.w <= 1e-4 || c1.w <= 1e-4 || c2.w <= 1e-4) continue;

        float iw0 = 1.0 / c0.w;
        float iw1 = 1.0 / c1.w;
        float iw2 = 1.0 / c2.w;
        float2 p0 = float2((c0.x * iw0 * 0.5 + 0.5) * vp_wf, (0.5 - c0.y * iw0 * 0.5) * vp_hf);
        float2 p1 = float2((c1.x * iw1 * 0.5 + 0.5) * vp_wf, (0.5 - c1.y * iw1 * 0.5) * vp_hf);
        float2 p2 = float2((c2.x * iw2 * 0.5 + 0.5) * vp_wf, (0.5 - c2.y * iw2 * 0.5) * vp_hf);
        float z0 = c0.z * iw0;
        float z1 = c1.z * iw1;
        float z2 = c2.z * iw2;

        float area = sw_edge_ccw(p0, p1, p2);
        if (area < 0.0 && double_sided) {
            float2 tp = p1; p1 = p2; p2 = tp;
            float tz = z1; z1 = z2; z2 = tz;
            area = -area;
        }
        if (area <= 1e-6) continue;

        int min_x = max(0, (int)ceil(min(p0.x, min(p1.x, p2.x)) - 0.5));
        int max_x = min((int)vp_w - 1, (int)floor(max(p0.x, max(p1.x, p2.x)) - 0.5));
        int min_y = max(0, (int)ceil(min(p0.y, min(p1.y, p2.y)) - 0.5));
        int max_y = min((int)vp_h - 1, (int)floor(max(p0.y, max(p1.y, p2.y)) - 0.5));
        if (min_x > max_x || min_y > max_y) continue;
        if ((max_x - min_x + 1) * (max_y - min_y + 1) > 16384) continue;

        float inv_area = 1.0 / area;
        bool tl0 = sw_is_top_left(p1, p2);
        bool tl1 = sw_is_top_left(p2, p0);
        bool tl2 = sw_is_top_left(p0, p1);
        uint vis_word_sw = pack_nanite_vis_word_sw(vis_slot_id, tri_id);

        for (int py = min_y; py <= max_y; py++) {
            for (int px = min_x; px <= max_x; px++) {
                float2 p = float2((float)px + 0.5, (float)py + 0.5);
                float e0 = sw_edge_ccw(p1, p2, p);
                float e1 = sw_edge_ccw(p2, p0, p);
                float e2 = sw_edge_ccw(p0, p1, p);
                bool inside = ((e0 > 0.0) || (e0 == 0.0 && tl0))
                           && ((e1 > 0.0) || (e1 == 0.0 && tl1))
                           && ((e2 > 0.0) || (e2 == 0.0 && tl2));
                if (inside) {
                    float b0 = e0 * inv_area;
                    float b1 = e1 * inv_area;
                    float b2 = 1.0 - b0 - b1;
                    float z = b0 * z0 + b1 * z1 + b2 * z2;
                    if (z > 0.0 && z < 1.0) {
                        uint idx = (uint)py * vp_w + (uint)px;
                        if (asuint(z) == vis_sw_depth[idx].load()) {
                            vis_sw_id[idx].max(vis_word_sw);
                        }
                    }
                }
            }
        }
    }
}

// =============================================================================
// 5. Depth-Accurate HW + SW Visibility Buffer Merge (`nanite_vis_merge_cs`)
//    Compares `hw_depth_tex` (D32F) vs `asfloat(vis_sw_depth[px])` and writes winning
//    `(vis_word, min_depth)` into canonical `merged_vis_out (R32_UINT)` + `merged_depth_out (R32_FLOAT)`.
//    Active bindings: 0 (1 UBO), 7..8 (2/8 Storage Buffers), 9..12 (4 Textures).
// =============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void nanite_vis_merge_cs(uint3 tid : SV_DispatchThreadID) {
    uint out_w, out_h;
    merged_vis_out.GetDimensions(out_w, out_h);
    if (tid.x >= out_w || tid.y >= out_h) return;

    uint hw_vis = hw_vis_tex.Load(int3((int)tid.x, (int)tid.y, 0));
    float hw_d = hw_depth_tex.Load(int3((int)tid.x, (int)tid.y, 0));

    uint vp_w = max((uint)u.viewport_counts.x, 1u);
    uint flat_idx = tid.y * vp_w + tid.x;
    uint sw_d_u = vis_sw_depth[flat_idx].load();
    // Skip `vis_sw_id` load completely on 98%+ pixels with no SW micro-triangle (saves 8 MB/frame!)
    bool sw_valid = false;
    uint sw_vis = 0u;
    float sw_d = 1.0;
    if (sw_d_u < 0x3F800000u) {
        sw_d = asfloat(sw_d_u);
        sw_vis = vis_sw_id[flat_idx].load();
        sw_valid = ((sw_vis & 0x7FFFFFFFu) != 0u) && (sw_d < 1.0);
    }
    bool hw_valid = (hw_vis != 0u) && (hw_d < 1.0);

    uint out_vis = 0u;
    float out_d = 1.0;
    if (sw_valid && (!hw_valid || sw_d <= hw_d)) {
        out_vis = sw_vis;
        out_d = sw_d;
    } else if (hw_valid) {
        out_vis = hw_vis;
        out_d = hw_d;
    }

    merged_vis_out.Store(tid.xy, out_vis);
    merged_depth_out.Store(tid.xy, out_d);
}
