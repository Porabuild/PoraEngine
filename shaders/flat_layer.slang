// Sprites, panels and text of a new game (`packages/pora_game/flat.blood`), drawn over the finished picture, and before
// them the see-through shapes in the world (`packages/pora_game/effects.blood`).
#include "pora_common.slang"

struct FlatQuadGpu {
    float4 center_half; // centre and half size in pixels, Y down
    float4 turn_round;  // cosine and sine of the turn, corner radius in pixels, 0
    float4 color;       // sRGB and opacity
    uint4 art;          // first pixel in `art_pixels`, width, height (0 = plain color), 1 = mirrored, 4 = a smooth letter
    // (`packages/pora_game/carved.blood`): the opacity of its pixels is the distance to its edge, 0.5 at the edge
    // With 2 in the last number it is an effect: the first three fields hold its corners a, b, c and, in their last
    // values, d. `art` is then color and shine (4 x 8 bits), opacity (8 bits) and softness in mm (16) - of
    // a sheet the opacity at its four corners -, time,
    // and 2 + 4 * kind.
};

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u : register(b0, space0);
[[vk::binding(1, 0)]] StructuredBuffer<FlatQuadGpu> quads : register(t1, space0);
[[vk::binding(2, 0)]] StructuredBuffer<uint> art_pixels : register(t2, space0); // sRGB, red in the lowest byte
[[vk::binding(3, 0)]] Texture2D<float> scene_depth : register(t3, space0);

struct FlatOut {
    float4 pos : SV_Position;
    float2 local : TEXCOORD0; // pixels from the centre, before turning
    nointerpolation float2 half_size : TEXCOORD1;
    nointerpolation uint quad : TEXCOORD2;
    float far : TEXCOORD3; // effects: distance along the view
};

static const float2 CORNERS[6] = { float2(-1, -1), float2(1, -1), float2(1, 1), float2(-1, -1), float2(1, 1), float2(-1, 1) };

// Level quads end on whole pixels, so neighbouring tiles meet without a seam or an overlap.
bool ends_on_pixels(FlatQuadGpu q) { return q.turn_round.y == 0.0 && q.turn_round.z == 0.0; }

float far_of(float depth) { return view_distance(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, depth); }

FlatOut flat_point(uint vid, uint iid) {
    FlatQuadGpu q = quads[iid];
    if ((q.art.w & 2u) != 0u) {
        FlatOut e;
        e.local = CORNERS[vid];
        float3 p = (vid == 0u || vid == 3u) ? q.center_half.xyz : (vid == 1u) ? q.turn_round.xyz : (vid == 5u) ? float3(q.center_half.w, q.turn_round.w, q.color.w) : q.color.xyz;
        e.pos = mul_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, float4(p, 1.0));
        e.half_size = float2(1.0, 1.0);
        e.quad = iid;
        e.far = far_of(e.pos.z / max(e.pos.w, 1e-4));
        if (length(float3(u.vp_col0.w, u.vp_col1.w, u.vp_col2.w)) > 0.5) e.far = e.pos.w;
        return e;
    }
    float2 center = q.center_half.xy, half_size = q.center_half.zw;
    float grow = 1.0;
    if (ends_on_pixels(q)) {
        float2 lo = floor(center - half_size + 0.5), hi = floor(center + half_size + 0.5);
        center = (lo + hi) * 0.5;
        half_size = (hi - lo) * 0.5;
        grow = 0.0;
    }
    FlatOut o;
    o.local = CORNERS[vid] * (half_size + grow);
    float2 p = center + float2(o.local.x * q.turn_round.x - o.local.y * q.turn_round.y, o.local.x * q.turn_round.y + o.local.y * q.turn_round.x);
    float2 ndc = p / u.viewport_counts.xy * 2.0 - 1.0;
    o.pos = float4(ndc.x, -ndc.y, 0.0, 1.0);
    o.half_size = half_size;
    o.quad = iid;
    o.far = 0.0;
    return o;
}

[shader("vertex")]
FlatOut flat_vs(uint vid : SV_VertexID, uint iid : SV_InstanceID) { return flat_point(vid, iid); }

float4 art_pixel(uint4 art, int2 at) {
    int2 p = clamp(at, int2(0, 0), int2(art.yz) - 1);
    uint c = art_pixels[art.x + (uint)p.y * art.y + (uint)p.x];
    float4 v = float4(float(c & 255u), float((c >> 8u) & 255u), float((c >> 16u) & 255u), float(c >> 24u)) / 255.0;
    return float4(v.rgb * v.a, v.a);
}

// The denoiser enlarges a smaller picture, whose depth is as small and shifted by a step (`flat_traced.slang`)
#ifdef PORA_SMALL_DEPTH
int2 depth_texel(float2 at) {
    uint w, h;
    scene_depth.GetDimensions(w, h);
    float2 size = float2((float)w, (float)h);
    return int2(clamp(at * size / u.viewport_counts.xy + now.shake.xy, float2(0.0, 0.0), size - 1.0));
}
#else
int2 depth_texel(float2 at) { return int2(at); }
#endif

float4 effect_color(FlatOut inp, FlatQuadGpu q) {
    float3 color = float3((float)(q.art.x & 255u), (float)((q.art.x >> 8u) & 255u), (float)((q.art.x >> 16u) & 255u)) / 255.0;
    float shine = (float)(q.art.x >> 24u) / 255.0;
    float2 at = inp.local;
    float4 corners = float4((float)(q.art.y & 255u), (float)((q.art.y >> 8u) & 255u), (float)((q.art.y >> 16u) & 255u), (float)(q.art.y >> 24u)) / 255.0;
    float a = corners.x;
    float soft = (float)(q.art.y >> 16u) * 0.001;
    float time = asfloat(q.art.z);
    uint kind = q.art.w >> 2u;
    if (kind == 0u) soft = 0.03;
    float seen = saturate((far_of(scene_depth.Load(int3(depth_texel(inp.pos.xy), 0))) - inp.far) / max(soft, 0.001) + ((kind == 0u) ? 1.0 : 0.0));
    // It fades out before the eye goes through it
    seen *= (length(float3(u.vp_col0.w, u.vp_col1.w, u.vp_col2.w)) < 0.5) ? 1.0 : saturate(inp.far * 2.0 - 0.3);
    // Much of the mist is behind a wall
    if (seen <= 0.0 || ((kind == 1u || kind == 2u) && dot(at, at) >= 1.0)) return float4(0.0, 0.0, 0.0, 0.0);
    if (kind == 0u) {
        a = lerp(lerp(corners.x, corners.y, at.x * 0.5 + 0.5), lerp(corners.w, corners.z, at.x * 0.5 + 0.5), at.y * 0.5 + 0.5);
    } else if (kind == 1u) {
        float d = saturate(1.0 - dot(at, at));
        a *= d * d * d;
    } else if (kind == 2u) {
        float d = saturate(1.0 - dot(at, at));
        float n = body_noise(float3(at * 1.6, time * 0.35)).w * 0.6 + body_noise(float3(at * 3.7 + 5.2, time * 0.6)).w * 0.4;
        a *= smoothstep(0.0, 0.75, d * (0.35 + n * 1.1) - 0.10);
    } else if (kind == 3u) {
        // `at.x` is the width of the quad, which is as wide as high. Candles are small and burn calmly.
        float high = length(float3(q.center_half.w, q.turn_round.w, q.color.w) - q.center_half.xyz);
        float wild = smoothstep(0.12, 0.45, high);
        float y = at.y * 0.5 + 0.5;
        // Slow bends of the whole fire, then quick ones that tear its edge
        float bend = body_noise(float3(1.3, y * 1.5 - time * 1.6, time * 0.7)).w - 0.5;
        float curl = body_noise(float3(at.x * 2.6 + 4.1, y * 3.2 - time * 2.9, time * 0.9)).w - 0.5;
        float2 p = float2(at.x + bend * y * lerp(0.35, 0.80, wild) + curl * lerp(0.10, 0.62, wild) * smoothstep(0.0, 0.5, y), y);
        // Tongues: high ridges of noise that stand upright and run upwards
        float r1 = 1.0 - abs(body_noise(float3(p.x * 4.2, y * 1.5 - time * 2.3, time * 0.8)).w * 2.0 - 1.0);
        float r2 = 1.0 - abs(body_noise(float3(p.x * 9.0 + 7.7, y * 3.6 - time * 4.4, time * 1.4)).w * 2.0 - 1.0);
        float tongue = r1 * 0.68 + r2 * 0.32;
        float wide = lerp(0.36, 0.60, wild) * pow(saturate(1.0 - y), lerp(0.62, 0.80, wild)) * smoothstep(-0.06, 0.16, y);
        float body = 1.0 - abs(p.x) / max(wide, 1e-3);
        float eaten = (1.0 - tongue) * lerp(0.35 + 0.9 * y, 0.45 + 1.9 * y, wild);
        float heat = saturate(body * 1.25 - eaten + lerp(0.25, 0.30, wild) * (1.0 - y * 0.5));
        // Hot at the foot and inside, red and thin at the tips
        float3 core = (((uint)u.svt_params.w & PORA_FLAG_RC_GI_AO) != 0u) ? float3(1.0, 0.86, 0.48) : float3(1.0, 0.95, 0.75);
        float glow = smoothstep(0.25, 0.95, heat) * lerp(1.0, saturate(1.25 - y * 0.95), wild);
        color = lerp(color * float3(0.80, 0.55, 0.45), lerp(color, core, 0.75), glow);
        a *= smoothstep(0.02, lerp(0.40, 0.55, wild), heat);
    }
    a *= seen;
    if (((uint)u.svt_params.w & PORA_FLAG_RC_GI_AO) != 0u) {
        // Into the picture before its tone mapping, where a flame is brighter than white
        float strength = (kind == 3u) ? 3.5 : 1.6;
        return float4(lerp(srgb_to_linear(color) * a, srgb_to_linear(color * a) * strength, shine), a * (1.0 - shine));
    }
    return float4(color * a, a * (1.0 - shine));
}

[shader("fragment")]
float4 flat_fs(FlatOut inp) : SV_Target {
    FlatQuadGpu q = quads[inp.quad];
    if ((q.art.w & 2u) != 0u) return effect_color(inp, q);
    float4 c = float4(q.color.rgb, 1.0);
    if (q.art.z > 0u) {
        float2 size = float2(q.art.yz);
        float2 per_pixel = size / max(inp.half_size * 2.0, float2(1e-3, 1e-3));
        float2 at = (inp.local + inp.half_size) * per_pixel;
        if ((q.art.w & 1u) != 0u) at.x = size.x - at.x;
        if ((q.art.w & 4u) != 0u) {
            float2 lp = at - 0.5;
            int2 li = int2(floor(lp));
            float2 lf = lp - floor(lp);
            float edge = lerp(lerp(art_pixel(q.art, li).a, art_pixel(q.art, li + int2(1, 0)).a, lf.x), lerp(art_pixel(q.art, li + int2(0, 1)).a, art_pixel(q.art, li + int2(1, 1)).a, lf.x), lf.y);
            // 6 pixels of the picture on both sides of the edge, turned into pixels of the screen
            float inside = (edge - 0.5) * 12.0 / max(per_pixel.x, 1e-3);
            float ink = saturate(inside + 0.5);
            // A dark edge around it, at most as wide as the picture keeps distances
            float shade = saturate(edge * 2.4 - 0.2) * 0.62;
            return float4(q.color.rgb * ink, ink + shade * (1.0 - ink)) * q.color.a;
        }
        // Hard pixel edges, softened over one screen pixel
        float2 p = at - 0.5;
        int2 i = int2(floor(p));
        float2 f = saturate((p - floor(p) - 0.5) / per_pixel + 0.5);
        float4 top = lerp(art_pixel(q.art, i), art_pixel(q.art, i + int2(1, 0)), f.x);
        float4 low = lerp(art_pixel(q.art, i + int2(0, 1)), art_pixel(q.art, i + int2(1, 1)), f.x);
        c = lerp(top, low, f.y);
        c.rgb *= q.color.rgb;
    }
    float cover = 1.0;
    if (!ends_on_pixels(q)) {
        float2 d = abs(inp.local) - inp.half_size + q.turn_round.z;
        cover = saturate(0.5 - (length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - q.turn_round.z));
    }
    return c * (q.color.a * cover);
}
