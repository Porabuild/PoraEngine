// The picture of a new game whose light was traced (`scene_traced.slang`): `arena_pbr.slang` without shadow maps.
#define PORA_TRACED 1
#define PORA_BAKED_NOISE 1
#include "arena_pbr.slang"

// For the denoiser, which makes a sharp picture out of several small ones (`pora_traced.h`). Each of those looks through
// slightly different points; `shake.xy` is that step in pixels.
[[vk::binding(13, 0)]] StructuredBuffer<DrawInstance> old_instances : register(t13, space0);
[[vk::binding(14, 0)]] StructuredBuffer<BoneMatGpu> old_bones : register(t14, space0);
struct Shake { float4 shake; };
[[vk::binding(15, 0)]] ConstantBuffer<Shake> now : register(b15, space0);

struct SmallOut {
    VSOut seen;
    // Where the point is and was on the screen, without the step
    float4 at : TEXCOORD9;
    float4 was : TEXCOORD10;
};

struct SmallPicture {
    float4 color : SV_Target0;
    float2 motion : SV_Target1; // in pixels, to where this was in the last picture
    float4 diffuse : SV_Target2;
    float4 shine : SV_Target3;
    float4 side : SV_Target4;
    float rough : SV_Target5;
};

float2 motion_of(float4 at, float4 was) {
    if (was.w < 0.01) return float2(0.0, 0.0);
    return (was.xy / was.w - at.xy / at.w) * float2(0.5, -0.5) * u.viewport_counts.xy;
}

[shader("vertex")]
SmallOut small_vs(VertexIn v, uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    SmallOut o;
    o.seen = arena_point(v, vid, iid);
    DrawInstance old = old_instances[iid];
    float3 p = v.pos_u.xyz, n = v.norm_v.xyz;
    uint b = 0u;
    if (unpack_instance_skin_base(old.metal_emit_flash.w, b)) {
        SkinWeightGpu sw = skin_weights[vid];
        apply_skin_4bones(p, n, sw.weights, old_bones[min(b + sw.j0, MAX_SKIN_BONES - 1u)], old_bones[min(b + sw.j1, MAX_SKIN_BONES - 1u)],
            old_bones[min(b + sw.j2, MAX_SKIN_BONES - 1u)], old_bones[min(b + sw.j3, MAX_SKIN_BONES - 1u)], p, n);
    }
    p = turned(instance_turn(old.pos_yaw.w, old.metal_emit_flash.w), p * old.scale_mesh.xyz) + old.pos_yaw.xyz;
    o.at = o.seen.clip_pos;
    o.was = mul_cols(u.prev_vp_col0, u.prev_vp_col1, u.prev_vp_col2, u.prev_vp_col3, float4(p, 1.0));
    o.seen.clip_pos.xy += now.shake.xy * float2(2.0, -2.0) / u.viewport_counts.xy * o.at.w;
    return o;
}

[shader("fragment")]
SmallPicture small_fs(SmallOut inp) {
    SmallPicture o;
    Look look;
    o.color = float4(flat_light(inp.seen, look), 0.0);
    o.motion = motion_of(inp.at, inp.was);
    o.diffuse = float4(saturate(look.diffuse), 1.0);
    o.shine = float4(saturate(look.shine), 1.0);
    o.side = float4(look.side, 0.0);
    o.rough = look.rough;
    return o;
}

[shader("fragment")]
SmallPicture small_sky_fs(SkyOut inp) {
    SmallPicture o;
    inp.uv -= now.shake.xy * float2(1.0, -1.0) / u.viewport_counts.xy;
    o.color = sky_color(inp);
    float2 ndc = inp.uv * 2.0 - 1.0;
    float3 right = float3(u.vp_col0.x, u.vp_col1.x, u.vp_col2.x), up = float3(u.vp_col0.y, u.vp_col1.y, u.vp_col2.y);
    float3 d = float3(u.vp_col0.w, u.vp_col1.w, u.vp_col2.w) + right * (ndc.x / dot(right, right)) + up * (ndc.y / dot(up, up));
    o.motion = motion_of(float4(ndc, 0.0, 1.0), mul_cols(u.prev_vp_col0, u.prev_vp_col1, u.prev_vp_col2, u.prev_vp_col3, float4(d, 0.0)));
    o.diffuse = float4(0.0, 0.0, 0.0, 1.0);
    o.shine = o.diffuse;
    o.side = float4(0.0, 1.0, 0.0, 0.0);
    o.rough = 1.0;
    return o;
}
