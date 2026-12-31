// What the surfaces of new games are made of. The picture and the rays that reflect it (`scene_traced.slang`) ask the same
// functions, so a puddle mirrors the stone that stands there.
#ifndef PORA_SURFACE
#define PORA_SURFACE
#include "pora_common.slang"

float4 scaled_noise(float3 p, float3 often, float height) {
    float4 n = body_noise(p * often);
    return float4(n.xyz * often, n.w - 0.5) * height;
}

// Fine structure of a surface: pores, folds and threads, grain, hammer marks. Height in metres (w) and slope (xyz).
// `px` is the size of a pixel there, so nothing smaller than that is drawn.
float4 surface_pattern(uint kind, float3 p, float px) {
    float small = saturate(1.6 - px * 500.0);
    if (kind == 1u) return scaled_noise(p, float3(420.0, 420.0, 420.0), 0.0007 * small) + scaled_noise(p, float3(130.0, 130.0, 130.0), 0.0012);
    if (kind == 2u) {
        float4 n = scaled_noise(p, float3(110.0, 110.0, 110.0), 0.0026);
        float thread = saturate(1.5 - px * 2200.0);
        if (thread > 0.0) {
            float2 w = float2(p.y, p.x + p.z) * 1800.0;
            n += float4(cos(w.y) * sin(w.x), cos(w.x) * sin(w.y), cos(w.y) * sin(w.x), 0.0) * (0.35 * thread);
            n.w += sin(w.x) * sin(w.y) * 0.0006 * thread;
        }
        return n;
    }
    if (kind == 3u) {
        float4 n = scaled_noise(p, float3(230.0, 230.0, 230.0), 0.0022 * small);
        return ((n.w < 0.0) ? -n : n) + scaled_noise(p, float3(60.0, 60.0, 60.0), 0.0030);
    }
    if (kind == 4u) return scaled_noise(p, float3(420.0, 420.0, 60.0), 0.0004 * small) + scaled_noise(p, float3(46.0, 46.0, 46.0), 0.0022);
    if (kind == 5u) return scaled_noise(p, float3(330.0, 60.0, 330.0), 0.0060 * small) + scaled_noise(p, float3(90.0, 30.0, 90.0), 0.0100);
    if (kind == 6u) return scaled_noise(p, float3(150.0, 40.0, 150.0), 0.0035);
    return float4(0.0, 0.0, 0.0, 0.0);
}

float4 surface_structure(uint kind, float3 p, float px) {
    // Turned away from the axes of the body, or flat parts would show the grid of the noise
    const float3 ax = float3(0.80, 0.36, -0.48), ay = float3(-0.60, 0.48, -0.64), az = float3(0.0, 0.80, 0.60);
    float4 st = surface_pattern(kind, float3(dot(ax, p), dot(ay, p), dot(az, p)), px);
    return float4(ax * st.x + ay * st.y + az * st.z, st.w);
}

float4 rock_octave(float3 p, float often, float height, float px) {
    float seen = saturate(1.6 - px * often * 1.3);
    return (seen > 0.0) ? scaled_noise(p, float3(often, often, often), height * seen) : float4(0.0, 0.0, 0.0, 0.0);
}

// Stone, wood and earth of things as large as houses. Slope (xyz), and in w how much lighter or darker it is.
float4 ground_structure(uint kind, float3 q, float px) {
    const float3 ax = float3(0.80, 0.36, -0.48), ay = float3(-0.60, 0.48, -0.64), az = float3(0.0, 0.80, 0.60);
    float3 p = float3(dot(ax, q), dot(ay, q), dot(az, q));
    if (kind == 8u) {
        // Grain runs along the longest side, which `figure_light` turned to y
        float3 g = float3(q.x + body_noise(q * float3(3.0, 0.7, 3.0)).w * 0.06, q.y, q.z);
        float seen = saturate(1.6 - px * 90.0);
        float4 n = scaled_noise(g, float3(28.0, 1.6, 28.0), 0.010);
        float4 f = scaled_noise(g, float3(150.0, 5.0, 150.0), 0.0022 * seen);
        return float4(n.xyz + f.xyz, n.w * 45.0 + f.w * 150.0);
    }
    float4 broad = body_noise(p * 1.7);
    float4 a = rock_octave(p, 7.0, 0.030, px);
    float4 b = rock_octave(p, 23.0, 0.0075, px);
    float4 c = rock_octave(p, 90.0, 0.0020, px);
    float4 st = float4(a.xyz + b.xyz + c.xyz, (broad.w - 0.5) * 0.7 + a.w * 11.0 + b.w * 48.0 + c.w * 150.0);
    if (kind == 7u) {
        // Thin cracks where a slow noise passes its middle, only in some places
        float some = smoothstep(0.50, 0.62, body_noise(p * 0.9 + 3.7).w);
        if (some > 0.0) st.w -= saturate(1.0 - abs(body_noise(p * 2.6 + 11.3).w - 0.5) / (0.012 + px * 2.0)) * some * 0.55;
    } else {
        st.xyz *= 1.5;
        st.w += (saturate(b.w * 320.0 - 0.6)) * 0.5;
    }
    return float4(ax * st.x + ay * st.y + az * st.z, st.w);
}

// Rougher things than this mirror only the light of the surroundings, not single things
static const float TRACED_ROUGHNESS = 0.55;

// Bright sky, a brighter horizon and dark ground, as a surface sees them in a direction that rises by `up`
float sky_mirror(float up, float roughness) {
    float blur = 0.12 + roughness * 0.75;
    float sky_part = smoothstep(-blur, blur, up + 0.05);
    return lerp(0.22, 1.25, sky_part) + exp(-up * up * (14.0 - 11.0 * roughness)) * 0.8 * sky_part;
}

struct SolidSurface {
    float3 albedo;
    float roughness;
    // Slope of the surface in the frame of the solid
    float3 slope;
    // How much water stands there
    float water;
};

// Stone, wood and earth (kinds 7 to 9) at `p` in a solid; `box` holds its half size and 1, or -1 for sculpted things.
// `px` is the size of a pixel there.
SolidSurface solid_surface(uint kind, float3 p, float4 box, float3 world_pos, float3 flat_n, float3 base, float base_roughness, float px, float wet) {
    SolidSurface o;
    // Every block is cut from another place; sculpted things have a color of their own at every point
    float3 cut = p + ((box.w < -0.5) ? float3(0.0, 0.0, 0.0) : frac(float3(dot(box.xyz, float3(3.1, 5.7, 7.3)), dot(base, float3(91.0, 57.0, 33.0)), dot(base, float3(37.0, 77.0, 119.0)))) * 40.0);
    if (kind == 8u && box.x > max(box.y, box.z)) cut = cut.yxz;
    else if (kind == 8u && box.z > box.y) cut = cut.xzy;
    float4 st = ground_structure(kind, cut, px);
    if (kind == 8u && box.x > max(box.y, box.z)) st.xyz = st.yxz;
    else if (kind == 8u && box.z > box.y) st.xyz = st.xzy;
    float3 slope = st.xyz;
    float shade = st.w;
    if (box.w > 0.5) {
        // Edges are round and worn, more in some places than in others
        float limit = 0.45 * min(box.x, min(box.y, box.z));
        float3 d = max(box.xyz - abs(p), float3(0.0, 0.0, 0.0));
        // The side that is looked at has no distance to itself
        float nearest = min(d.x, min(d.y, d.z)) + 1e-6;
        float3 on = step(d, nearest), others = d + on * 1000.0;
        // Most places are further from an edge than any of them is worn
        if (min(others.x, min(others.y, others.z)) < max(0.178, px * 0.75)) {
            float r = 0.012;
            if (kind == 7u) {
                float rough_edge = body_noise(cut * 13.0).w;
                // Here and there a whole piece has broken off
                r += 0.055 * rough_edge * rough_edge + 0.11 * smoothstep(0.58, 0.72, body_noise(cut * 3.1 + 8.3).w);
            }
            float3 t = (float3(1.0, 1.0, 1.0) - on) * saturate(1.0 - d / max(min(r, limit), px * 0.75));
            slope -= sign(p) * t * t * 0.9;
            shade += dot(t, t) * 0.35;
        }
    }
    float3 albedo = base * max(1.0 + shade * 0.75, 0.25);
    float roughness = saturate(base_roughness - shade * 0.12);
    // Rain: everything gets darker and shinier, and water stands in the low places
    if (kind == 7u) {
        // Warm and cold veins in the stone, and dark lines where water has run down the walls for a long time
        albedo *= lerp(float3(1.12, 1.0, 0.86), float3(0.88, 0.98, 1.10), smoothstep(0.38, 0.62, body_noise(cut * 0.9 + 2.1).w));
        float upright = 1.0 - abs(flat_n.y);
        if (upright > 0.02) albedo *= 1.0 - (0.25 + 0.25 * wet) * upright * smoothstep(0.52, 0.70, body_noise(float3(world_pos.x * 2.6, world_pos.y * 0.25, world_pos.z * 2.6)).w);
        // Moss lives where it is damp: near the ground, on ledges and in the hollows
        float home = (wet > 0.0) ? body_noise(world_pos * 0.8 + 17.0).w * 0.7 - shade * 0.05 + upright * 0.16 * exp(-max(world_pos.y, 0.0) * 1.1) : 0.0;
        if (home > 0.20) {
            float moss = wet * smoothstep(0.50, 0.60, home + body_noise(world_pos * 6.0).w * 0.3);
            albedo = lerp(albedo, float3(0.040, 0.062, 0.016) * (1.0 + shade * 0.5), moss * 0.75);
            roughness = lerp(roughness, 0.95, moss);
        }
    }
    o.water = 0.0;
    if (wet > 0.0) {
        if (flat_n.y > 0.90) {
            float3 ground = float3(world_pos.x, 0.0, world_pos.z);
            float low = body_noise(ground * 0.55).w * 0.62 + body_noise(ground * 1.7 + 5.3).w * 0.28 - shade * 0.10;
            float edge = 0.66 - 0.32 * wet;
            o.water = smoothstep(edge, edge + 0.07, low) * smoothstep(0.90, 0.98, flat_n.y);
        }
        albedo *= lerp(1.0 - 0.38 * wet, 0.30, o.water);
        roughness = lerp(lerp(roughness, 0.42, wet * 0.75), 0.10, o.water);
    }
    o.albedo = albedo;
    o.roughness = roughness;
    o.slope = slope;
    return o;
}

#endif
