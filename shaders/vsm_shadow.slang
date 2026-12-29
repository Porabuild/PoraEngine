// Pora Engine — Pass 2: Cached 2048x2048 Virtual Shadow Map (VSM) Atlas Depth & Page Feedback (Wave 6 Skinned)
// Compiles cleanly via `slangc` to SPIR-V 1.6, Metal MSL, WebGPU WGSL, and DX12 HLSL SM 6.6.
// Frozen Set 0 / Space 0 / @group(0) bindings matching `docs/WAVE6_ABI_CONTRACT.md` §2.1.
#include "pora_common.slang"

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u : register(b0, space0);
[[vk::binding(1, 0)]] StructuredBuffer<DrawInstance> instances : register(t1, space0);
[[vk::binding(2, 0)]] StructuredBuffer<MeshDescriptorGpu> meshes : register(t2, space0);
[[vk::binding(3, 0)]] Texture2D<float> scene_depth : register(t3, space0);
[[vk::binding(4, 0)]] RWStructuredBuffer<Atomic<uint>> vsm_page_flags : register(u4, space0);
[[vk::binding(11, 0)]] StructuredBuffer<SkinWeightGpu> skin_weights : register(t11, space0);
[[vk::binding(12, 0)]] StructuredBuffer<BoneMatGpu> bone_palettes : register(t12, space0);

struct VsmVertexIn {
    float4 pos_u : POSITION;
    float4 norm_v : NORMAL;
};

struct VsmVSOut {
    float4 clip_pos : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
VsmVSOut vsm_depth_vs(VsmVertexIn v, uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    DrawInstance inst = instances[iid];
    float3 local_pos = v.pos_u.xyz;
    float3 local_norm = v.norm_v.xyz;

    // Wave 6 GPU 4-bone skeletal skinning (lockstep with depth prepass & arena_vs via global SV_VertexID)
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
    // Subtle normal-offset slope bias eliminates self-shadowing acne on fluted columns & angled faces
    float3 sunL = normalize(u.sun_dir_intensity.xyz);
    float ndl = saturate(dot(wnorm, sunL));
    float3 biased_pos = wpos - wnorm * (0.032 * (1.0 - ndl) + 0.008);

    VsmVSOut o;
    o.clip_pos = mul_cols(u.sun_vp_col0, u.sun_vp_col1, u.sun_vp_col2, u.sun_vp_col3, float4(biased_pos, 1.0));
    o.uv = float2(v.pos_u.w, v.norm_v.w);
    return o;
}

// Depth-only pass fragment (optional color attachment unused; writes depth via rasterizer)
[shader("fragment")]
float4 vsm_depth_fs(VsmVSOut inp) : SV_Target {
    return float4(inp.clip_pos.z, inp.uv.x, inp.uv.y, 1.0);
}

// GPU VSM Page Residency Feedback Pass (16x16 grid of 128px pages = 256 virtual pages covering 2048x2048 atlas)
// Also builds coarse Hi-Z depth tile buffer or tags visible pages for zero-stutter static VSM page caching.
[shader("compute")]
[numthreads(8, 8, 1)]
void vsm_feedback_cs(uint3 tid : SV_DispatchThreadID) {
    uint w = max((uint)u.viewport_counts.x, 1u);
    uint h = max((uint)u.viewport_counts.y, 1u);
    // Subsample screen at 4x4 pixel stride for fast GPU page discovery
    uint px = tid.x * 4u + 2u;
    uint py = tid.y * 4u + 2u;
    if (px >= w || py >= h) return;

    float d = scene_depth.Load(int3((int)px, (int)py, 0));
    if (d <= 0.0001 || d >= 0.9995) return;

    float4 ivp0, ivp1, ivp2, ivp3;
    invert_mat4_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, ivp0, ivp1, ivp2, ivp3);
    float2 uv = float2(((float)px + 0.5) / (float)w, ((float)py + 0.5) / (float)h);
    float3 wpos = reconstruct_world_pos(uv, d, ivp0, ivp1, ivp2, ivp3);

    float4 sclip = mul_cols(u.sun_vp_col0, u.sun_vp_col1, u.sun_vp_col2, u.sun_vp_col3, float4(wpos, 1.0));
    float3 sndc = sclip.xyz / max(abs(sclip.w), 1e-5);
    float2 suv = float2(sndc.x * 0.5 + 0.5, 0.5 - sndc.y * 0.5);
    if (suv.x >= 0.0 && suv.x < 1.0 && suv.y >= 0.0 && suv.y < 1.0 && sndc.z >= 0.0 && sndc.z <= 1.0) {
        uint page_x = min((uint)(suv.x * 16.0), 15u);
        uint page_y = min((uint)(suv.y * 16.0), 15u);
        vsm_page_flags[page_y * 16u + page_x].or(1u);
    }
}
