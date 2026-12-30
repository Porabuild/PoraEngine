// The rich lighting of new games: the shadow pictures of lamps and the darkness in corners (`packages/pora_game/lamps.blood`).
#include "pora_common.slang"

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u : register(b0, space0);
[[vk::binding(1, 0)]] StructuredBuffer<DrawInstance> instances : register(t1, space0);
[[vk::binding(2, 0)]] StructuredBuffer<PointLightGpu> lights : register(t2, space0);
[[vk::binding(3, 0)]] Texture2D<float> scene_depth : register(t3, space0);
[[vk::binding(4, 0)]] Texture2D<float4> raw_open : register(t4, space0);
[[vk::binding(5, 0)]] [[vk::image_format("rgba16f")]] WTexture2D<float4> open_out : register(u5, space0);
[[vk::binding(11, 0)]] StructuredBuffer<SkinWeightGpu> skin_weights : register(t11, space0);
[[vk::binding(12, 0)]] StructuredBuffer<BoneMatGpu> bone_palettes : register(t12, space0);

struct LampVertexIn {
    float4 pos_u : POSITION;
    float4 norm_v : NORMAL;
};

// One side of the cube that a lamp sees through. Its number stands where other passes read the mesh.
[shader("vertex")]
float4 lamp_vs(LampVertexIn v, uint vid : SV_VertexID, uint iid : SV_InstanceID) : SV_Position {
    DrawInstance inst = instances[iid];
    float3 p = v.pos_u.xyz, n = v.norm_v.xyz;
    uint bone_base = 0u;
    if (unpack_instance_skin_base(inst.metal_emit_flash.w, bone_base)) {
        SkinWeightGpu sw = skin_weights[vid];
        apply_skin_4bones(p, n, sw.weights,
            bone_palettes[min(bone_base + sw.j0, MAX_SKIN_BONES - 1u)], bone_palettes[min(bone_base + sw.j1, MAX_SKIN_BONES - 1u)],
            bone_palettes[min(bone_base + sw.j2, MAX_SKIN_BONES - 1u)], bone_palettes[min(bone_base + sw.j3, MAX_SKIN_BONES - 1u)], p, n);
    }
    InstanceTurn turn = instance_turn(inst.pos_yaw.w, inst.metal_emit_flash.w);
    uint tile = (uint)(inst.scale_mesh.w + 0.5);
    float4 lamp = lights[tile / 6u].pos_radius;
    float3 d = turned(turn, p * inst.scale_mesh.xyz) + inst.pos_yaw.xyz - lamp.xyz;
    LampView at = lamp_view(d, tile % 6u);
    return float4(at.across * LAMP_ZOOM, lamp_depth(at.ahead, lamp.w) * at.ahead, at.ahead);
}

static const float REACH_M = 1.4;
static const uint SLICES = 2u;
static const uint STEPS = 4u;

// How much of the sky each point sees past what stands around it on the screen: ground truth ambient occlusion after
// Jimenez et al. 2016. Half the size of the picture; the directions repeat in a 4x4 pattern that `occlusion_blur_cs` removes.
[shader("compute")]
[numthreads(8, 8, 1)]
void occlusion_cs(uint3 tid : SV_DispatchThreadID) {
    uint out_w, out_h;
    open_out.GetDimensions(out_w, out_h);
    if (tid.x >= out_w || tid.y >= out_h) return;
    int2 full = int2(u.viewport_counts.xy);
    int2 px = min(int2(tid.xy) * 2, full - 1);
    // The steps of `view_distance` that are the same for every pixel; rich lighting always has a perspective camera
    float slope = length(float3(u.vp_col0.z, u.vp_col1.z, u.vp_col2.z)), shift_z = u.vp_col3.z - slope * u.vp_col3.w;
    #define AHEAD(q) (shift_z / min(scene_depth.Load(int3(q, 0)) - slope, -1e-7))
    float far = AHEAD(px);
    if (scene_depth.Load(int3(px, 0)) >= 0.99999) { open_out.Store(tid.xy, float4(1.0, 0.0, 0.0, 60000.0)); return; }

    // The camera looks along `ahead`; a step of one pixel is a step of `per_px` at one metre
    float3 right = float3(u.vp_col0.x, u.vp_col1.x, u.vp_col2.x), up = float3(u.vp_col0.y, u.vp_col1.y, u.vp_col2.y);
    float zoom_x = length(right), zoom_y = length(up);
    right /= zoom_x; up /= zoom_y;
    float2 per_px = float2(2.0 / (zoom_x * (float)full.x), -2.0 / (zoom_y * (float)full.y));
    float2 half_px = float2(full) * 0.5;
    // Everything in view space: x right, y up, z towards the eye
    #define VIEW(q, z) float3((float2(q) + 0.5 - half_px) * per_px * (z), -(z))
    float3 P = VIEW(px, far);

    // The side of each pair that belongs to the same surface
    float zl = AHEAD(int2(max(px.x - 1, 0), px.y)), zr = AHEAD(int2(min(px.x + 1, full.x - 1), px.y));
    float zu = AHEAD(int2(px.x, max(px.y - 1, 0))), zd = AHEAD(int2(px.x, min(px.y + 1, full.y - 1)));
    float3 dx = (px.x > 0 && (px.x == full.x - 1 || abs(zl - far) < abs(zr - far))) ? P - VIEW(px - int2(1, 0), zl) : VIEW(px + int2(1, 0), zr) - P;
    float3 dy = (px.y > 0 && (px.y == full.y - 1 || abs(zu - far) < abs(zd - far))) ? P - VIEW(px - int2(0, 1), zu) : VIEW(px + int2(0, 1), zd) - P;
    float3 N = normalize(cross(dy, dx));
    float3 V = normalize(-P);
    if (dot(N, V) < 0.0) N = -N;

    uint cell = (tid.x & 3u) + (tid.y & 3u) * 4u;
    float turn = (float)((cell * 7u) & 15u) / 16.0, shift = ((float)((cell * 11u + 5u) & 15u) + 0.5) / 16.0;
    float reach_px = clamp(REACH_M / (far * abs(per_px.y)), 4.0, (float)full.y * 0.25);
    float open = 0.0;
    for (uint s = 0u; s < SLICES; s++) {
        float phi = ((float)s + turn) * 3.14159265 / (float)SLICES;
        float2 dir = float2(cos(phi), sin(phi));
        float3 D = float3(dir.x, -dir.y, 0.0);
        float3 axis = normalize(cross(D, V));
        float3 flat_n = N - axis * dot(N, axis);
        float weight = max(length(flat_n), 1e-4);
        float3 along = D - V * dot(D, V);
        float n = sign(dot(along, flat_n)) * acos(clamp(dot(flat_n, V) / weight, -1.0, 1.0));
        float low_a = cos(n + 1.5707963), low_b = cos(n - 1.5707963);
        float top_a = low_a, top_b = low_b;
        for (uint k = 0u; k < STEPS; k++) {
            float t = ((float)k + shift) / (float)STEPS;
            int2 off = int2(round(dir * (t * t * reach_px + 1.0)));
            int2 a = clamp(px + off, int2(0, 0), full - 1), b = clamp(px - off, int2(0, 0), full - 1);
            float3 da = VIEW(a, AHEAD(a)) - P, db = VIEW(b, AHEAD(b)) - P;
            float la = dot(da, da), lb = dot(db, db);
            top_a = max(top_a, lerp(low_a, dot(da, V) * rsqrt(max(la, 1e-8)), saturate(1.2 - 1.2 * la / (REACH_M * REACH_M))));
            top_b = max(top_b, lerp(low_b, dot(db, V) * rsqrt(max(lb, 1e-8)), saturate(1.2 - 1.2 * lb / (REACH_M * REACH_M))));
        }
        float ha = n + min(acos(clamp(top_a, -1.0, 1.0)) - n, 1.5707963), hb = n + max(-acos(clamp(top_b, -1.0, 1.0)) - n, -1.5707963);
        float base = cos(n), lean = sin(n);
        open += weight * 0.25 * ((base + 2.0 * ha * lean - cos(2.0 * ha - n)) + (base + 2.0 * hb * lean - cos(2.0 * hb - n)));
    }
    open_out.Store(tid.xy, float4(saturate(open / (float)SLICES), 0.0, 0.0, far));
}

// The mean of the 4x4 pattern, over points at about the same distance
[shader("compute")]
[numthreads(8, 8, 1)]
void occlusion_blur_cs(uint3 tid : SV_DispatchThreadID) {
    uint out_w, out_h;
    open_out.GetDimensions(out_w, out_h);
    if (tid.x >= out_w || tid.y >= out_h) return;
    float4 mid = raw_open.Load(int3(int2(tid.xy), 0));
    float sum = 0.0, weights = 0.0;
    for (int y = -2; y <= 2; y++) {
        for (int x = -2; x <= 2; x++) {
            int2 at = clamp(int2(tid.xy) + int2(x, y), int2(0, 0), int2((int)out_w, (int)out_h) - 1);
            float4 v = raw_open.Load(int3(at, 0));
            float w = ((abs(x) == 2) ? 0.5 : 1.0) * ((abs(y) == 2) ? 0.5 : 1.0) * saturate(1.0 - abs(v.w - mid.w) / (0.03 * mid.w + 0.02));
            sum += v.x * w;
            weights += w;
        }
    }
    open_out.Store(tid.xy, float4((weights > 0.0) ? sum / weights : mid.x, 0.0, 0.0, mid.w));
}
