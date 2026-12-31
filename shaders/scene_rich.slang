// The rich lighting of new games: the shadow pictures of lamps, the darkness in corners and the light that bounces off
// what lamps and the sun or moon shine on (`packages/pora_game/lamps.blood`).
#include "pora_common.slang"

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u : register(b0, space0);
[[vk::binding(1, 0)]] StructuredBuffer<DrawInstance> instances : register(t1, space0);
[[vk::binding(2, 0)]] StructuredBuffer<PointLightGpu> lights : register(t2, space0);
[[vk::binding(3, 0)]] Texture2D<float> scene_depth : register(t3, space0);
[[vk::binding(4, 0)]] Texture2D<float4> raw_open : register(t4, space0);
[[vk::binding(5, 0)]] [[vk::image_format("rgba16f")]] WTexture2D<float4> open_out : register(u5, space0);
[[vk::binding(6, 0)]] Texture2D<float> shadow_atlas : register(t6, space0);

static const int BOUNCE_CELLS = 4;
struct BouncePoint {
    float4 pos_area;
    float4 normal;
    float4 light;
};
// Behind the tiles of the lamps: the near and the far half of 16x16 squares of the sun's shadow picture
static const uint LAMP_TILES = SHADOW_LAMPS * 6u;
static const uint SUN_TILES = 32u;
static const int SUN_CELL_PX = 128;
[[vk::binding(7, 0)]] RWStructuredBuffer<BouncePoint> bounce_out : register(u7, space0);
[[vk::binding(8, 0)]] StructuredBuffer<BouncePoint> bounce_points : register(t8, space0);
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

// Where the ray through a texel of a lamp's tile ends, seen from the lamp, and how far ahead that is; 0 if it hits nothing
float3 lamp_hit(int2 corner, int2 at, uint side, float radius, out float ahead) {
    float z = shadow_atlas.Load(int3(corner + clamp(at, int2(0, 0), int2(LAMP_TILE_PX - 1, LAMP_TILE_PX - 1)), 0));
    ahead = (z >= 0.99999) ? 0.0 : lamp_ahead(z, radius);
    float2 across = float2(((float)at.x + 0.5) / (float)LAMP_TILE_PX * 2.0 - 1.0, 1.0 - ((float)at.y + 0.5) / (float)LAMP_TILE_PX * 2.0) / LAMP_ZOOM;
    return lamp_ray(across, side) * ahead;
}

// Where the sun's ray through a texel of its shadow picture ends; w is its depth, 1 if it hits nothing
float4 sun_hit(int2 at) {
    float z = shadow_atlas.Load(int3(clamp(at, int2(0, 0), int2(SUN_SHADOW_PX - 1, SUN_SHADOW_PX - 1)), 0));
    float3 right = float3(u.sun_vp_col0.x, u.sun_vp_col1.x, u.sun_vp_col2.x), up = float3(u.sun_vp_col0.y, u.sun_vp_col1.y, u.sun_vp_col2.y);
    float3 away = float3(u.sun_vp_col0.z, u.sun_vp_col1.z, u.sun_vp_col2.z);
    float2 ndc = float2(((float)at.x + 0.5) * 2.0 / (float)SUN_SHADOW_PX - 1.0, 1.0 - ((float)at.y + 0.5) * 2.0 / (float)SUN_SHADOW_PX);
    return float4(right * ((ndc.x - u.sun_vp_col3.x) / dot(right, right)) + up * ((ndc.y - u.sun_vp_col3.y) / dot(up, up))
        + away * ((z - u.sun_vp_col3.z) / dot(away, away)), z);
}

// 64 places in a square, spread so that no straight edge passes many of them at once
int2 sun_tap(int i) { return int2(i * 2 + 1, (int)(frac(((float)i + 0.5) * 0.618034) * (float)SUN_CELL_PX)); }

// The step along the lit surface, taken on the side that belongs to it
float3 sun_step(float4 p, int2 at, int2 way) {
    float4 a = sun_hit(at + way) - p, b = p - sun_hit(at - way);
    return (abs(a.w) < abs(b.w)) ? a.xyz : b.xyz;
}

// The sun or moon lights whatever its shadow picture shows. Each square of 3 m shines back from two places: the mean of
// what is nearer to the sun than the middle of its depths, such as the top of a wall, and of what is farther, such as
// the ground beside it. The squares stay in place in the world when the camera moves; at the edge of the picture they fade.
BouncePoint sun_point(uint tile, uint part) {
    BouncePoint b;
    b.pos_area = float4(0.0, 0.0, 0.0, 1.0);
    b.normal = float4(0.0, 1.0, 0.0, 0.0);
    b.light = float4(0.0, 0.0, 0.0, 0.0);
    if (u.sun_dir_intensity.w <= 0.0) return b;
    int2 cell = int2((int)((tile & 3u) * 4u + (part & 3u)), (int)(((tile >> 2u) & 3u) * 4u + (part >> 2u)));
    // The same squares as in `Scene.finish_sun`
    float2 zero = floor(float2(u.sun_vp_col3.x, -u.sun_vp_col3.y) * (float)(SUN_SHADOW_PX / 2) + (float)(SUN_SHADOW_PX / 2) + 0.5);
    zero -= floor(zero / (float)SUN_CELL_PX + 0.5) * (float)SUN_CELL_PX;
    int2 corner = int2(zero) + cell * SUN_CELL_PX;
    float first = 1.0, last = 0.0;
    for (int i = 0; i < 64; i++) {
        int2 at = corner + sun_tap(i);
        if (any(at < int2(0, 0)) || any(at >= int2(SUN_SHADOW_PX, SUN_SHADOW_PX))) continue;
        float z = shadow_atlas.Load(int3(at, 0));
        if (z < 0.99999) { first = min(first, z); last = max(last, z); }
    }
    if (last <= 0.0) return b;
    float middle = (first + last) * 0.5;
    float3 L = normalize(u.sun_dir_intensity.xyz), pos = float3(0.0, 0.0, 0.0), side = float3(0.0, 0.0, 0.0);
    float own = 0.0;
    float3 at_tap[64], side_tap[64];
    int taps = 0;
    for (int i = 0; i < 64; i++) {
        int2 at = corner + sun_tap(i);
        if (any(at < int2(0, 0)) || any(at >= int2(SUN_SHADOW_PX, SUN_SHADOW_PX))) continue;
        float4 p = sun_hit(at);
        if (p.w >= 0.99999 || (p.w > middle) != (tile >= SUN_TILES / 2u)) continue;
        float3 m = normalize(cross(sun_step(p, at, int2(3, 0)), sun_step(p, at, int2(0, 3))));
        if (dot(m, L) < 0.0) m = -m;
        side += m;
        pos += p.xyz;
        at_tap[taps] = p.xyz;
        side_tap[taps] = m;
        taps++;
        own += 1.0;
    }
    if (own <= 0.0) return b;
    float wide = 2.0 * (float)SUN_CELL_PX / (float)SUN_SHADOW_PX / length(float3(u.sun_vp_col0.x, u.sun_vp_col1.x, u.sun_vp_col2.x));
    float area = wide * wide * own / 64.0;
    float2 off = abs(float2(corner) + (float)(SUN_CELL_PX / 2) - (float)(SUN_SHADOW_PX / 2)) / (float)(SUN_SHADOW_PX / 2);
    uint color = (uint)u.viewport_counts.z + min((uint)u.gi_vsm_params.z, SHADOW_LAMPS) * 24u + (tile * 16u + part) / 2u;
    float3 albedo = ((part & 1u) == 0u) ? lights[color].pos_radius.rgb : lights[color].color_intensity.rgb;
    side /= own;
    pos /= own;
    // The middle of an outer edge, such as a roof and the wall below it, lies inside the solid: out of it again
    float inside = 0.0;
    for (int i = 0; i < taps; i++) inside = max(inside, dot(side_tap[i], at_tap[i] - pos));
    pos += normalize(side) * inside;
    b.pos_area = float4(pos, area / max(dot(side, L), 0.2) * 0.31831 + 0.05);
    b.normal = float4(side, 0.0);
    // Every point asks one of the 16 parts
    b.light = float4(u.sun_color_ambient.rgb * albedo * (u.sun_dir_intensity.w * area * saturate((0.94 - max(off.x, off.y)) * 8.0) * 0.31831 * 0.31831 * 16.0), 1.0);
    return b;
}

// Light after one bounce. The shadow picture of a lamp knows what the lamp shines on; each side is split into 4x4 parts
// that shine back in the color of what stands there. They are found once for each picture. Nothing is kept between
// pictures, so nothing trails or flickers.
[shader("compute")]
[numthreads(16, 1, 1)]
void bounce_points_cs(uint3 tid : SV_DispatchThreadID) {
    uint tile = tid.y, part = tid.x, side = tile % 6u;
    if (tile >= LAMP_TILES) { bounce_out[tile * 16u + part] = sun_point(tile - LAMP_TILES, part); return; }
    BouncePoint b;
    b.pos_area = float4(0.0, 0.0, 0.0, 1.0);
    b.normal = float4(0.0, 1.0, 0.0, 0.0);
    b.light = float4(0.0, 0.0, 0.0, 0.0);
    PointLightGpu l = lights[tile / 6u];
    if (tile < min((uint)u.gi_vsm_params.z, SHADOW_LAMPS) * 6u && l.color_intensity.w > 0.0) {
        int step_px = LAMP_TILE_PX / BOUNCE_CELLS;
        int2 at = int2((int)(part & 3u), (int)(part >> 2u)) * step_px + step_px / 2;
        int2 corner = int2((int)(tile % 4u) * LAMP_TILE_PX, SUN_SHADOW_PX + (int)(tile / 4u) * LAMP_TILE_PX);
        float ahead, ax, ay;
        float3 d = lamp_hit(corner, at, side, l.pos_radius.w, ahead);
        if (ahead > 0.0) {
            float3 dx = lamp_hit(corner, at + int2(3, 0), side, l.pos_radius.w, ax) - d, dy = lamp_hit(corner, at + int2(0, 3), side, l.pos_radius.w, ay) - d;
            float far2 = max(dot(d, d), 1e-6);
            float3 back = -d * rsqrt(far2);
            float3 m = cross(dx, dy);
            // An edge has no side to shine from; it shines back to the lamp
            m = (ax <= 0.0 || ay <= 0.0 || max(abs(ax - ahead), abs(ay - ahead)) > 0.1 * ahead) ? back : normalize(m);
            if (dot(m, back) < 0.0) m = -m;
            float win = saturate(1.0 - far2 / (l.pos_radius.w * l.pos_radius.w));
            // The part of a full turn that this piece of the side covers
            float turn = ahead * ahead * ahead / (far2 * sqrt(far2)) * 4.0 / (float)(BOUNCE_CELLS * BOUNCE_CELLS);
            uint color = (uint)u.viewport_counts.z + tile * 4u + (part & 2u) / 2u + (part >> 3u) * 2u;
            b.pos_area = float4(l.pos_radius.xyz + d, turn * far2 / max(dot(m, back), 0.2) * 0.31831 + 0.05);
            b.normal = float4(m, 0.0);
            // Every point asks one of the 16 parts
            b.light = float4(l.color_intensity.rgb * lights[color].color_intensity.rgb
                * (l.color_intensity.w * win * win * turn * far2 / (far2 + 0.55) * 0.31831 * 0.31831 * 16.0), 1.0);
        }
    }
    bounce_out[tile * 16u + part] = b;
}

float3 bounce_from(uint tile, float3 p, float3 n, uint cell) {
    BouncePoint b = bounce_points[tile * 16u + ((cell + tile * 5u) & 15u)];
    float3 to = b.pos_area.xyz - p;
    float r2 = dot(to, to);
    return b.light.rgb * (max(dot(n, to), 0.0) * max(-dot(b.normal.xyz, to), 0.0) / (max(r2, 1e-6) * (r2 + b.pos_area.w)));
}

// Asks one part of each tile; `occlusion_blur_cs` gathers all 16
float3 bounce(float3 p, float3 n, uint cell) {
    float3 sum = float3(0.0, 0.0, 0.0);
    uint tiles = min((uint)u.gi_vsm_params.z, SHADOW_LAMPS) * 6u;
    for (uint tile = 0u; tile < tiles; tile++) sum += bounce_from(tile, p, n, cell);
    if (u.sun_dir_intensity.w > 0.0) {
        for (uint tile = LAMP_TILES; tile < LAMP_TILES + SUN_TILES; tile++) sum += bounce_from(tile, p, n, cell);
    }
    return sum;
}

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
    float3 ahead_dir = normalize(cross(up, right));
    float3 world_n = right * N.x + up * N.y - ahead_dir * N.z;
    float3 world_p = u.camera_pos_time.xyz + right * P.x + up * P.y - ahead_dir * P.z;
    float2 light = pack_bounce(bounce(world_p + world_n * 0.02, world_n, cell), tid.xy);
    open_out.Store(tid.xy, float4(saturate(open / (float)SLICES), light, far));
}

// The mean of the 4x4 pattern, over points at about the same distance
[shader("compute")]
[numthreads(8, 8, 1)]
void occlusion_blur_cs(uint3 tid : SV_DispatchThreadID) {
    uint out_w, out_h;
    open_out.GetDimensions(out_w, out_h);
    if (tid.x >= out_w || tid.y >= out_h) return;
    float4 mid = raw_open.Load(int3(int2(tid.xy), 0));
    // One over the distance changes evenly along a flat surface, however slanted it is
    int2 last = int2((int)out_w, (int)out_h) - 1, p = int2(tid.xy);
    float own = 1.0 / mid.w;
    #define NEAR(o) (1.0 / raw_open.Load(int3(clamp(p + (o), int2(0, 0), last), 0)).w)
    float l = own - NEAR(int2(-1, 0)), r = NEAR(int2(1, 0)) - own, a = own - NEAR(int2(0, -1)), b = NEAR(int2(0, 1)) - own;
    float2 slope = float2((abs(l) < abs(r)) ? l : r, (abs(a) < abs(b)) ? a : b);
    float sum = 0.0, weights = 0.0;
    float3 light = float3(0.0, 0.0, 0.0);
    for (int y = -2; y <= 2; y++) {
        for (int x = -2; x <= 2; x++) {
            int2 at = clamp(int2(tid.xy) + int2(x, y), int2(0, 0), int2((int)out_w, (int)out_h) - 1);
            float4 v = raw_open.Load(int3(at, 0));
            float w = ((abs(x) == 2) ? 0.5 : 1.0) * ((abs(y) == 2) ? 0.5 : 1.0) * saturate(1.0 - abs(1.0 / v.w - own - dot(slope, float2((float)x, (float)y))) / (own * 0.03));
            sum += v.x * w;
            light += unpack_bounce(v.yz) * w;
            weights += w;
        }
    }
    if (weights <= 0.0) { open_out.Store(tid.xy, mid); return; }
    open_out.Store(tid.xy, float4(sum / weights, pack_bounce(light / weights, tid.xy), mid.w));
}
