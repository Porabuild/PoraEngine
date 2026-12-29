// Pora Engine — Pass N0: Single-Source Khronos Slang Wave 8 Nanite Continuous Cut Culler & Pre-Skinner
// Compiles cleanly via `slangc` to SPIR-V 1.6 (caps=[1]), Metal MSL, Core WebGPU WGSL (<= 8 storage bufs/stage),
// and DX12 HLSL SM 6.6.
// Frozen Set 0 / Space 0 / @group(0) bindings matching `docs/WAVE8_ABI_CONTRACT.md` §3.2 Pass N0.
#include "pora_common.slang"

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u : register(b0, space0);
[[vk::binding(1, 0)]] ConstantBuffer<NaniteCullParams> cull_u : register(b1, space0);
[[vk::binding(2, 0)]] Texture2D<float> hiz_depth : register(t2, space0);
[[vk::binding(3, 0)]] StructuredBuffer<DrawInstance> instances : register(t3, space0);
[[vk::binding(4, 0)]] StructuredBuffer<MeshDescriptorGpu> meshes : register(t4, space0);
[[vk::binding(5, 0)]] StructuredBuffer<NaniteClusterGpu> nanite_clusters : register(t5, space0);
[[vk::binding(6, 0)]] RWStructuredBuffer<NaniteDrawTaskGpu> vis_tasks : register(u6, space0);
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> queues_packed : register(u7, space0);
[[vk::binding(8, 0)]] RWStructuredBuffer<Atomic<uint>> counters_and_args : register(u8, space0);
[[vk::binding(9, 0)]] StructuredBuffer<SkinWeightGpu> skin_weights : register(t9, space0);
[[vk::binding(10, 0)]] StructuredBuffer<BoneMatGpu> bone_palettes : register(t10, space0);
[[vk::binding(11, 0)]] RWStructuredBuffer<VertexGpu> vertices : register(u11, space0);

// Reserved tail inside `counters_and_args` (`[2048..3071]`) maps each allocated 64-vertex skinning scratch slot
// directly back to its `vis_slot_id` without exceeding Core WebGPU's 8-storage-buffer ceiling!
static const uint NANITE_SKIN_TASK_OFFSET = 256u;
static const uint NANITE_MAX_SKIN_SLOTS   = 8192u;

float eval_nanite_proj_err(float3 world_c, float world_r, float err_m, float3 eye, float proj_y) {
    if (err_m <= 0.0) return 0.0;
    if (err_m >= 1.0e7) return 1.0e9;
    float dist = max(length(world_c - eye) - world_r, 0.05);
    return (err_m * proj_y) / dist;
}

// =============================================================================
// 1. Nanite Continuous Screen-Space Error DAG Cut + Frustum + Normal Cone +
//    Hi-Z Occlusion + Hybrid SW/HW Split + GPU Indirect Draw/Dispatch Args
//    Active bindings: 0,1 (2 UBO), 2 (1 Tex), 3..8 (6/8 Storage Buffers).
// =============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void nanite_cull_cs(uint3 tid : SV_DispatchThreadID) {
    uint inst_count = cull_u.counts_flags.x;
    uint mesh_count = cull_u.counts_flags.y;
    uint total_clusters = cull_u.counts_flags.z;
    if (inst_count == 0u || mesh_count == 0u || total_clusters == 0u) return;

    uint inst_offset = (uint)max(cull_u.reserved_pad.x, 0.0);
    uint cl_stride_ovr = (uint)max(cull_u.reserved_pad.y, 0.0);
    uint total_pairs = (uint)max(cull_u.proj_err_sw_total.w, 0.0);
    uint cl_stride = (cl_stride_ovr > 0u)
        ? cl_stride_ovr
        : ((total_pairs >= inst_count) ? (total_pairs / inst_count) : total_clusters);
    if (cl_stride == 0u) cl_stride = total_clusters;
    uint pair_limit = inst_count * cl_stride;
    if (tid.x >= pair_limit) return;

    uint local_inst = tid.x / cl_stride;
    uint local_cl = tid.x - local_inst * cl_stride;
    if (local_inst >= inst_count) return;
    uint inst_id = inst_offset + local_inst;

    DrawInstance inst = instances[inst_id];
    // Skip culled fixed-slot PCG scatter cells (`scale_mesh == 0`) immediately without touching cluster data.
    if (max(max(abs(inst.scale_mesh.x), abs(inst.scale_mesh.y)), abs(inst.scale_mesh.z)) <= 1e-5) return;
    uint mesh_id = min((uint)round(max(inst.scale_mesh.w, 0.0)), mesh_count - 1u);
    MeshDescriptorGpu md = meshes[mesh_id];
    uint first_cl = md.pad0 & 0xFFFFu;
    uint cl_cnt = (md.pad0 >> 16u) & 0xFFFFu;

    uint cid = 0u;
    if (cl_cnt > 0u) {
        if (local_cl >= cl_cnt) return;
        cid = first_cl + local_cl;
    } else {
        // Fallback for direct `upload_nanite_dag` callers that did not pack `MeshDescriptorGpu.pad0`.
        if (local_cl >= total_clusters) return;
        if (nanite_clusters[local_cl].mesh_id != mesh_id) return;
        cid = local_cl;
    }
    if (cid >= total_clusters) return;

    NaniteClusterGpu cl = nanite_clusters[cid];
    uint tri_count = cl.counts_lod_page & 0xFFu;
    uint vert_count = (cl.counts_lod_page >> 8u) & 0xFFu;
    uint lod_level = (cl.counts_lod_page >> 16u) & 0xFu;
    uint page_id = (cl.counts_lod_page >> 20u) & 0xFFFu;
    if (tri_count == 0u || vert_count == 0u) return;
    if (tri_count > MAX_NANITE_TRIS_PER_CLUSTER) tri_count = MAX_NANITE_TRIS_PER_CLUSTER;
    if (vert_count > MAX_NANITE_VERTS_PER_CLUSTER) vert_count = MAX_NANITE_VERTS_PER_CLUSTER;

    float lod_r_local = unpack_f16_bits(cl.radii_f16_packed & 0xFFFFu);
    float parent_r_local = unpack_f16_bits((cl.radii_f16_packed >> 16u) & 0xFFFFu);

    float yaw = inst.pos_yaw.w;
    float sy = sin(yaw);
    float cy = cos(yaw);
    float3 sc = inst.scale_mesh.xyz;
    float3 abs_sc = max(abs(sc), float3(1e-4, 1e-4, 1e-4));
    float max_s = max(max(abs_sc.x, abs_sc.y), abs_sc.z);
    float min_s = min(min(abs_sc.x, abs_sc.y), abs_sc.z);

    uint bone_base = 0u;
    uint rflags = (uint)u.svt_params.w;
    bool inst_skinned = ((rflags & PORA_FLAG_GPU_SKINNING) != 0u)
        && ((cl.cluster_flags & NANITE_CLUSTER_SKINNED) != 0u)
        && unpack_instance_skin_base(inst.metal_emit_flash.w, bone_base);
    float skin_pad = inst_skinned ? 1.35 : 1.0;

    // Transform tight cull sphere + monotone shared-group LOD & parent spheres into world space.
    float3 cs_l = cl.cull_sphere.xyz * sc;
    float3 world_cull_c = float3(cs_l.x * cy + cs_l.z * sy, cs_l.y, -cs_l.x * sy + cs_l.z * cy) + inst.pos_yaw.xyz;
    float world_cull_r = max(cl.cull_sphere.w * max_s * skin_pad, 0.01);

    float3 ls_l = cl.lod_sphere_err.xyz * sc;
    float3 world_lod_c = float3(ls_l.x * cy + ls_l.z * sy, ls_l.y, -ls_l.x * sy + ls_l.z * cy) + inst.pos_yaw.xyz;
    float world_lod_r = max(lod_r_local * max_s * skin_pad, 0.0);

    float3 ps_l = cl.parent_sphere_err.xyz * sc;
    float3 world_par_c = float3(ps_l.x * cy + ps_l.z * sy, ps_l.y, -ps_l.x * sy + ps_l.z * cy) + inst.pos_yaw.xyz;
    float world_par_r = max(parent_r_local * max_s * skin_pad, world_lod_r);

    // 1. Exact Monotone Continuous Nanite DAG Cut: self_px <= tau_px && parent_px > tau_px
    float3 eye = u.camera_pos_time.xyz;
    float proj_y = max(cull_u.proj_err_sw_total.x, 1.0);
    float err_thresh_px = max(cull_u.proj_err_sw_total.y, 0.01);
    float self_err_w = (cl.lod_sphere_err.w <= 0.0) ? 0.0 : (cl.lod_sphere_err.w * max_s);
    float par_err_w = (((cl.cluster_flags & NANITE_CLUSTER_ROOT) != 0u) || cl.parent_sphere_err.w >= 1.0e7)
        ? 1.0e9
        : (cl.parent_sphere_err.w * max_s);

    float self_px = eval_nanite_proj_err(world_lod_c, world_lod_r, self_err_w, eye, proj_y);
    float parent_px = eval_nanite_proj_err(world_par_c, world_par_r, par_err_w, eye, proj_y);
    if (!(self_px <= err_thresh_px && parent_px > err_thresh_px)) {
        counters_and_args[3].add(1u);
        return;
    }

    // 2. Normal-Cone Backface Cluster Culling (grazing-safe epsilon `PORA_CONE_CULL_EPS`)
    float cutoff = cl.cone_axis_cutoff.w;
    bool double_sided = ((cl.cluster_flags & NANITE_CLUSTER_DOUBLE_SIDED) != 0u);
    if (!double_sided && !inst_skinned && cutoff < 0.92 && min_s >= max_s * 0.15) {
        float3 to_c = world_cull_c - eye;
        float d = length(to_c);
        if (d > world_cull_r * 1.15) {
            float3 ax_raw = cl.cone_axis_cutoff.xyz / abs_sc;
            float ax_len = length(ax_raw);
            if (ax_len > 1e-4) {
                float3 ax_n = ax_raw / ax_len;
                float3 wax = normalize(float3(ax_n.x * cy + ax_n.z * sy, ax_n.y, -ax_n.x * sy + ax_n.z * cy));
                float aniso_pad = (min_s < max_s * 0.72) ? ((1.0 - min_s / max_s) * 0.10) : 0.0;
                if (dot(to_c / d, wax) >= (cutoff + aniso_pad + world_cull_r / d + PORA_CONE_CULL_EPS)) {
                    counters_and_args[3].add(1u);
                    return;
                }
            }
        }
    }

    // 3. Conservative Clip-Space Frustum Sphere Culling
    float4 clip_c = mul_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, float4(world_cull_c, 1.0));
    float w_pad = clip_c.w + world_cull_r * 2.15;
    if (clip_c.w < -world_cull_r * 1.25
        || clip_c.x < -w_pad || clip_c.x > w_pad
        || clip_c.y < -w_pad || clip_c.y > w_pad
        || clip_c.z > w_pad) {
        counters_and_args[3].add(1u);
        return;
    }

    // 4. Conservative Previous-Frame Hi-Z Occlusion Culling (`hiz_depth` t2)
    uint hiz_w = cull_u.dims_limits.x;
    uint hiz_h = cull_u.dims_limits.y;
    bool enable_hiz = ((cull_u.counts_flags.w & 1u) != 0u) && (hiz_w > 1u) && (hiz_h > 1u);
    float3 to_cam = eye - world_cull_c;
    float cam_dist = length(to_cam);
    if (enable_hiz && cam_dist > world_cull_r * 1.35 + 0.35 && clip_c.w > 0.25) {
        float3 closest_pt = world_cull_c + (to_cam / cam_dist) * world_cull_r;
        float4 clip_near = mul_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, float4(closest_pt, 1.0));
        if (clip_near.w > 0.15) {
            float min_ndc_z = clip_near.z / clip_near.w;
            float ndc_x = clip_c.x / clip_c.w;
            float ndc_y = clip_c.y / clip_c.w;
            float r_ndc = min(0.5, (world_cull_r * 1.6) / max(clip_near.w, 0.25));
            float u0 = clamp((ndc_x - r_ndc) * 0.5 + 0.5, 0.0, 0.9999);
            float u1 = clamp((ndc_x + r_ndc) * 0.5 + 0.5, 0.0, 0.9999);
            float v0 = clamp(0.5 - (ndc_y + r_ndc) * 0.5, 0.0, 0.9999);
            float v1 = clamp(0.5 - (ndc_y - r_ndc) * 0.5, 0.0, 0.9999);
            uint tx0 = min((uint)(u0 * (float)hiz_w), hiz_w - 1u);
            uint tx1 = min((uint)(u1 * (float)hiz_w), hiz_w - 1u);
            uint ty0 = min((uint)(v0 * (float)hiz_h), hiz_h - 1u);
            uint ty1 = min((uint)(v1 * (float)hiz_h), hiz_h - 1u);
            if ((tx1 - tx0) <= 3u && (ty1 - ty0) <= 3u) {
                float max_d = 0.0;
                for (uint ty = ty0; ty <= ty1; ty++) {
                    for (uint tx = tx0; tx <= tx1; tx++) {
                        max_d = max(max_d, hiz_depth.Load(int3((int)tx, (int)ty, 0)));
                    }
                }
                if (min_ndc_z > max_d + PORA_HIZ_CULL_EPS) {
                    counters_and_args[3].add(1u);
                    return;
                }
            }
        }
    }

    // 5. Sub-pixel/tiny non-terrain cull + allocate unified `vis_tasks[]` slot + record GPU page residency request bit
    float eff_dist = max(cam_dist - world_cull_r, 0.10);
    float proj_diam_px = (2.0 * world_cull_r * proj_y) / eff_dist;
    if (mesh_id > W9_MESH_ID_WATER_SURFACE_PLANE && proj_diam_px < 2.4) {
        counters_and_args[3].add(1u);
        return;
    }

    uint max_vis = min(max(cull_u.dims_limits.z, 1u), MAX_NANITE_VIS_CLUSTERS);
    uint vis_slot = counters_and_args[0].add(1u);
    if (vis_slot >= max_vis) {
        counters_and_args[0].min(max_vis);
        counters_and_args[3].add(1u);
        return;
    }

    // Pack 4096-page residency bitset into counters_and_args[16..143]
    counters_and_args[16u + (page_id >> 5u)].or(1u << (page_id & 31u));

    // 6. Hybrid SW vs HW Rasterizer Classification:
    //    Small or dense micropolygon clusters (`proj_diam_px <= sw_thresh` OR `avg_tri_px2 <= 16`)
    //    route to the 2-pass 32-bit atomic SW Compute Rasterizer; large or near-plane clusters
    //    route to the non-indexed vertex-pull HW VisBuffer!
    float approx_area_px2 = 0.78539816 * proj_diam_px * proj_diam_px;
    float avg_tri_px2 = approx_area_px2 / max((float)tri_count, 1.0);
    float sw_thresh_px = (cull_u.proj_err_sw_total.z > 0.5) ? cull_u.proj_err_sw_total.z : 32.0;

    bool force_hw = ((cull_u.counts_flags.w & 2u) != 0u);
    bool force_sw = ((cull_u.counts_flags.w & 4u) != 0u);
    bool near_clipped = (clip_c.w <= world_cull_r * 1.15 + 0.25);
    bool route_sw = (!force_hw) && (!near_clipped) && (
        force_sw
        || (proj_diam_px <= sw_thresh_px)
        || (avg_tri_px2 <= 16.0 && proj_diam_px <= 140.0)
    );

    // 7. Allocate pre-skinned vertex scratch slice for visible `NANITE_CLUSTER_SKINNED` tasks
    uint skin_flag = 0u;
    uint abs_skin_slot64 = 0u;
    if (inst_skinned) {
        uint skin_slot = counters_and_args[5].add(1u);
        if (skin_slot < NANITE_MAX_SKIN_SLOTS) {
            uint static_base_64 = (cull_u.dims_limits.w + 63u) >> 6u;
            uint cand_abs = static_base_64 + skin_slot;
            if (cand_abs <= 0xFFFFu) {
                abs_skin_slot64 = cand_abs;
                skin_flag = 2u;
                counters_and_args[NANITE_SKIN_TASK_OFFSET + skin_slot].store(vis_slot);
                counters_and_args[6].max(1u);
                counters_and_args[7].max(1u);
            } else {
                counters_and_args[5].min(skin_slot);
            }
        } else {
            counters_and_args[5].min(NANITE_MAX_SKIN_SLOTS);
        }
    }

    NaniteDrawTaskGpu task;
    task.instance_id = inst_id;
    task.cluster_id = cid;
    task.vis_slot_id = vis_slot;
    task.flags_lod_mesh = (route_sw ? 1u : 0u)
        | skin_flag
        | ((lod_level & 0xFu) << 4u)
        | ((mesh_id & 0xFFu) << 8u)
        | ((abs_skin_slot64 & 0xFFFFu) << 16u);
    vis_tasks[vis_slot] = task;

    // Emit into SW or HW indirect queue + update GPU DrawIndirect / DispatchIndirect args
    if (route_sw) {
        uint sw_idx = counters_and_args[2].add(1u);
        if (sw_idx < max_vis) {
            queues_packed[MAX_NANITE_VIS_CLUSTERS + sw_idx] = vis_slot;
            counters_and_args[12].max(sw_idx + 1u);
            counters_and_args[13].max(1u);
            counters_and_args[14].max(1u);
            counters_and_args[4].add(tri_count);
        } else {
            counters_and_args[2].min(max_vis);
        }
    } else {
        uint hw_idx = counters_and_args[1].add(1u);
        if (hw_idx < max_vis) {
            queues_packed[hw_idx] = vis_slot;
            counters_and_args[8].max(MAX_NANITE_TRIS_PER_CLUSTER * 3u);
            counters_and_args[9].max(hw_idx + 1u);
            counters_and_args[4].add(tri_count);
        } else {
            counters_and_args[1].min(max_vis);
        }
    }
}

// =============================================================================
// 2. Nanite Pre-Skinning Compute Pass (`nanite_skin_verts_cs`)
//    Dispatched via `dispatchIndirect(counters_and_args, offset=20)` (`[5,6,7]` = `(skin_slots,1,1)`).
//    Evaluates 4-bone skinning ONCE per visible skinned cluster into `vertices[abs_skin_slot64*64..]`,
//    so BOTH SW & HW Nanite rasterizers and Deferred Shade pull already-skinned vertices cleanly!
//    Active bindings: 0,1 (2 UBO), 3,5,6,8,9,10,11 (7/8 Storage Buffers — Core WebGPU SAFE!).
// =============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void nanite_skin_verts_cs(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID) {
    uint skin_count = min(counters_and_args[5].load(), NANITE_MAX_SKIN_SLOTS);
    if (gid.x >= skin_count) return;

    uint vis_slot = counters_and_args[NANITE_SKIN_TASK_OFFSET + gid.x].load();
    uint max_vis = min(max(cull_u.dims_limits.z, 1u), MAX_NANITE_VIS_CLUSTERS);
    if (vis_slot >= max_vis) return;

    NaniteDrawTaskGpu task = vis_tasks[vis_slot];
    if ((task.flags_lod_mesh & 2u) == 0u) return;

    NaniteClusterGpu cl = nanite_clusters[task.cluster_id];
    uint vert_count = min((cl.counts_lod_page >> 8u) & 0xFFu, MAX_NANITE_VERTS_PER_CLUSTER);
    if (lid.x >= vert_count) return;

    uint src_idx = cl.first_vertex + lid.x;
    uint dst_idx = ((task.flags_lod_mesh >> 16u) << 6u) + lid.x;
    VertexGpu v = vertices[src_idx];

    DrawInstance inst = instances[task.instance_id];
    float3 out_pos = v.pos_u.xyz;
    float3 out_norm = v.norm_v.xyz;

    uint bone_base = 0u;
    if (unpack_instance_skin_base(inst.metal_emit_flash.w, bone_base)) {
        SkinWeightGpu sw = skin_weights[src_idx];
        BoneMatGpu b0 = bone_palettes[min(bone_base + sw.j0, MAX_SKIN_BONES - 1u)];
        BoneMatGpu b1 = bone_palettes[min(bone_base + sw.j1, MAX_SKIN_BONES - 1u)];
        BoneMatGpu b2 = bone_palettes[min(bone_base + sw.j2, MAX_SKIN_BONES - 1u)];
        BoneMatGpu b3 = bone_palettes[min(bone_base + sw.j3, MAX_SKIN_BONES - 1u)];
        apply_skin_4bones(out_pos, out_norm, sw.weights, b0, b1, b2, b3, out_pos, out_norm);
    }

    VertexGpu out_v;
    out_v.pos_u = float4(out_pos, v.pos_u.w);
    out_v.norm_v = float4(out_norm, v.norm_v.w);
    vertices[dst_idx] = out_v;
}
