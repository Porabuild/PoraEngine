// The ray traced lighting of new games, on GPUs with ray tracing hardware (Apple M3 and newer): soft shadows of the sun
// and every lamp, light that bounces any number of times and never through a wall, light of glowing things, and
// reflections of what is off the screen in its real material. Half the size of the picture; `arena_pbr.slang` spreads it
// over the full one. Everything else lights with `scene_rich.slang`.
#define PORA_BAKED_NOISE 1
#include "pora_common.slang"
#include "pora_surface.slang"

struct TracedParams {
    // Number of the picture, 1 while the first picture is collected, how many emitters, and which part of the probes to renew (`RENEWALS`: all)
    uint4 turn;
    // The lowest corner of each grid of probes, in steps of `PROBE_M`
    int4 corner[2];
};
struct Posed { float4 pos; float4 norm; };
// `x` instance, `y` what to add to a vertex number in `posed`, `z` 1 posed | 2 emitter, `w` first index
struct Traced { uint4 at; };
struct Emitter { float4 pos_radius; float4 light; };
// What a white surface at a place would get if it faced +x, -x, +y, -y, +z or -z. `side[0].w` names the place.
struct Probe { float4 side[6]; };

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u : register(b0, space0);
[[vk::binding(1, 0)]] StructuredBuffer<DrawInstance> instances : register(t1, space0);
[[vk::binding(2, 0)]] StructuredBuffer<PointLightGpu> lights : register(t2, space0);
[[vk::binding(3, 0)]] RaytracingAccelerationStructure world : register(t3, space0);
[[vk::binding(4, 0)]] StructuredBuffer<VertexGpu> vertices : register(t4, space0);
[[vk::binding(5, 0)]] StructuredBuffer<uint> indices : register(t5, space0);
[[vk::binding(6, 0)]] StructuredBuffer<Posed> posed : register(t6, space0);
[[vk::binding(7, 0)]] StructuredBuffer<Traced> traced : register(t7, space0);
[[vk::binding(8, 0)]] StructuredBuffer<Emitter> emitters : register(t8, space0);
[[vk::binding(9, 0)]] StructuredBuffer<Probe> probes : register(t9, space0);
[[vk::binding(10, 0)]] RWStructuredBuffer<Probe> probes_out : register(u10, space0);
[[vk::binding(11, 0)]] StructuredBuffer<SkinWeightGpu> skin_weights : register(t11, space0);
[[vk::binding(12, 0)]] StructuredBuffer<BoneMatGpu> bone_palettes : register(t12, space0);
[[vk::binding(13, 0)]] ConstantBuffer<TracedParams> par : register(b13, space0);
[[vk::binding(14, 0)]] RWStructuredBuffer<Posed> posed_out : register(u14, space0);
// First vertex, count, first bone, and what to add
[[vk::binding(15, 0)]] ConstantBuffer<uint4> pose_job : register(b15, space0);

// Bounced light and openness | light left of lamps 0 to 3 | light left of the sun and of the other lamps, distance, side |
// mirrored light and 1 where there is any | roughness, how far away the mirrored thing is, for how many pictures it is known
[[vk::binding(20, 0)]] [[vk::image_format("rgba16f")]] WTexture2D<float4> out_bounce : register(u20, space0);
[[vk::binding(21, 0)]] [[vk::image_format("rgba16f")]] WTexture2D<float4> out_lamps : register(u21, space0);
[[vk::binding(22, 0)]] [[vk::image_format("rgba16f")]] WTexture2D<float4> out_guide : register(u22, space0);
[[vk::binding(23, 0)]] [[vk::image_format("rgba16f")]] WTexture2D<float4> out_mirror : register(u23, space0);
[[vk::binding(24, 0)]] [[vk::image_format("rgba16f")]] WTexture2D<float4> out_extra : register(u24, space0);
[[vk::binding(36, 0)]] [[vk::image_format("rgba8_snorm")]] WTexture3D<float4> out_noise : register(u36, space0);
[[vk::binding(25, 0)]] Texture2D<float4> in_bounce : register(t25, space0);
[[vk::binding(26, 0)]] Texture2D<float4> in_lamps : register(t26, space0);
[[vk::binding(27, 0)]] Texture2D<float4> in_guide : register(t27, space0);
[[vk::binding(28, 0)]] Texture2D<float4> in_mirror : register(t28, space0);
[[vk::binding(29, 0)]] Texture2D<float4> in_extra : register(t29, space0);
[[vk::binding(30, 0)]] Texture2D<float4> old_bounce : register(t30, space0);
[[vk::binding(31, 0)]] Texture2D<float4> old_lamps : register(t31, space0);
[[vk::binding(32, 0)]] Texture2D<float4> old_guide : register(t32, space0);
[[vk::binding(33, 0)]] Texture2D<float4> old_mirror : register(t33, space0);
[[vk::binding(34, 0)]] Texture2D<float4> old_extra : register(t34, space0);

static const float PI = 3.14159265;
static const float FAR_M = 200.0;
// Things that shine by themselves are lamps, not walls in front of one
static const uint SOLID = 1u, ALL = 3u;
static const uint LIGHTS_MAX = 32u;
static const float LAMP_SIZE_M = 0.10;
// Light on white below this is too weak to see its shadow
static const float WEAK_LAMP = 0.006;
// Tangent of the angle at which the sun or moon is seen, a little larger than the real one
static const float SUN_SIZE = 0.012;
// Darkness in corners looks this far, as `occlusion_cs` does
static const float REACH_M = 1.4;
static const int3 PROBES = int3(32, 12, 32);
// Two grids of them: the fine one where the game is looked at, the coarse one around it. Light that passes from one to
// the next gains what the grid gets wrong each time: 1.25 m made a white room 20% too bright, 0.8 m makes it 3%.
static const float PROBE_M[2] = { 0.8, 2.0 };
static const uint GRID = 32u * 12u * 32u;
// Every probe is renewed once in so many pictures
static const uint RENEWALS = 16u;
// Floors and walls stand at round numbers, and a probe in a wall sees nothing
static const float3 PROBE_AT = float3(0.37, 0.32, 0.43);
static const uint PROBE_RAYS = 48u;
// An emitter that covers less than this part of the view of a point is aimed at; a larger one is found by chance
static const float SMALL_EMITTER = 0.04;

// ---------------------------------------------------------------------------------------------------------------------
// Chance

uint scramble(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
float chance(inout uint seed) { seed = scramble(seed); return (float)(seed >> 8u) / 16777216.0; }

// Two numbers that are spread evenly over neighbouring pixels and over the pictures that follow
float2 spread(uint2 px, uint what) {
    float2 p = float2(px);
    uint n = par.turn.x & 1023u;
    return frac(float2(dot(p, float2(0.7548777, 0.5698403)), dot(p, float2(0.8191725, 0.6710436)))
        + float2((float)what * 0.3819660 + (float)n * 0.7548777, (float)what * 0.2360680 + (float)n * 0.5698403));
}

void frame_around(float3 n, out float3 a, out float3 b) {
    float s = (n.z >= 0.0) ? 1.0 : -1.0;
    float k = -1.0 / (s + n.z), m = n.x * n.y * k;
    a = float3(1.0 + s * n.x * n.x * k, s * m, -s * n.x);
    b = float3(m, s + n.y * n.y * k, -n.y);
}

float3 cosine_around(float3 n, float2 r) {
    float3 a, b;
    frame_around(n, a, b);
    float d = sqrt(r.x), t = r.y * 2.0 * PI;
    return normalize(a * (d * cos(t)) + b * (d * sin(t)) + n * sqrt(max(1.0 - r.x, 0.0)));
}

float3 on_disc(float3 n, float2 r) {
    float3 a, b;
    frame_around(n, a, b);
    float d = sqrt(r.x), t = r.y * 2.0 * PI;
    return a * (d * cos(t)) + b * (d * sin(t));
}

float luma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

// ---------------------------------------------------------------------------------------------------------------------
// Rays

// Apple's GPUs sort and trace the rays of an `intersector` in hardware; for a ray query, which is what Slang makes of
// `RayQuery`, they do neither. DirectX has only the query for this. The answers: distance, instance (12 bits)
// and triangle (20 bits), and the two numbers of the place in it.
uint4 nearest_hit(RaytracingAccelerationStructure all, float3 from, float3 way, float far, uint who) {
    __target_switch {
    case hlsl: {
        RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
        RayDesc ray = { from, 0.001, way, far };
        q.TraceRayInline(all, RAY_FLAG_NONE, who, ray);
        q.Proceed();
        if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return uint4(0xFFFFFFFFu);
        return uint4(asuint(q.CommittedRayT()), (q.CommittedInstanceIndex() << 20) | q.CommittedPrimitiveIndex(), asuint(q.CommittedTriangleBarycentrics()));
    }
    case metal:
        __requirePrelude(R"(
static uint4 pora_nearest_hit(metal::raytracing::instance_acceleration_structure all, float3 from, float3 way, float far, uint who) {
    metal::raytracing::intersector<metal::raytracing::triangle_data, metal::raytracing::instancing> i;
    i.assume_geometry_type(metal::raytracing::geometry_type::triangle);
    i.force_opacity(metal::raytracing::forced_opacity::opaque);
    auto h = i.intersect(metal::raytracing::ray(from, way, 0.001f, far), all, who);
    if (h.type == metal::raytracing::intersection_type::none) return uint4(0xFFFFFFFFu);
    return uint4(as_type<uint>(h.distance), (h.instance_id << 20u) | h.primitive_id, as_type<uint2>(float2(h.triangle_barycentric_coord)));
}
static bool pora_any_hit(metal::raytracing::instance_acceleration_structure all, float3 from, float3 way, float far, uint who) {
    metal::raytracing::intersector<metal::raytracing::instancing> i;
    i.assume_geometry_type(metal::raytracing::geometry_type::triangle);
    i.force_opacity(metal::raytracing::forced_opacity::opaque);
    i.accept_any_intersection(true);
    return i.intersect(metal::raytracing::ray(from, way, 0.001f, far), all, who).type != metal::raytracing::intersection_type::none;
}
)");
        __intrinsic_asm "pora_nearest_hit($0, $1, $2, $3, $4)";
    }
}
bool any_hit(RaytracingAccelerationStructure all, float3 from, float3 way, float far, uint who) {
    __target_switch {
    case hlsl: {
        RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
        RayDesc ray = { from, 0.001, way, far };
        q.TraceRayInline(all, RAY_FLAG_NONE, who, ray);
        q.Proceed();
        return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    }
    case metal: __intrinsic_asm "pora_any_hit($0, $1, $2, $3, $4)";
    }
}

bool blocked(float3 from, float3 way, float far) { return any_hit(world, from, way, far, SOLID); }

struct Hit {
    float far;       // below 0: nothing
    float3 pos;      // where shadow rays may start, on the outside of what the flat triangle cuts off
    float3 flat_n;   // side of the triangle
    float3 n;        // smooth side
    float3 albedo;
    float roughness;
    float metal;
    float glow;
    float flash;
    float open;
    uint kind;       // surface kind + 1, 0 for plain
    float3 local;    // place in the solid or in the T-pose
    float4 box;
    InstanceTurn turn;
    bool aimed;      // one of `emitters`
    bool inside;     // seen from its inner side
    float radius;    // of an emitter
    float3 middle;
};

float emitter_radius(DrawInstance i) {
    float3 s = i.scale_mesh.xyz;
    // A ball with the same surface
    if (abs(i.scale_mesh.w - 40.0) < 0.5) return sqrt((s.x * s.y + s.y * s.z + s.z * s.x) * 0.5 / PI);
    return (s.x + s.y + s.z) / 6.0;
}

Hit trace(float3 from, float3 way, uint who) {
    Hit h;
    h.far = -1.0;
    h.pos = from; h.flat_n = -way; h.n = -way; h.albedo = float3(0.0, 0.0, 0.0); h.roughness = 1.0; h.metal = 0.0; h.glow = 0.0; h.flash = 0.0; h.open = 1.0;
    h.kind = 0u; h.local = float3(0.0, 0.0, 0.0); h.box = float4(0.0, 0.0, 0.0, 0.0); h.aimed = false; h.inside = false; h.radius = 0.0; h.middle = from;
    h.turn = instance_turn(0.0, 0.0);
    uint4 q = nearest_hit(world, from, way, FAR_M, who);
    if (q.y == 0xFFFFFFFFu) return h;
    h.far = asfloat(q.x);
    uint4 t = traced[q.y >> 20u].at;
    DrawInstance i = instances[t.x];
    float2 bc = asfloat(q.zw);
    float3 part = float3(1.0 - bc.x - bc.y, bc.x, bc.y);
    uint first = t.w + (q.y & 0xFFFFFu) * 3u;
    uint3 v = uint3(indices[first], indices[first + 1u], indices[first + 2u]);
    float3 rest[3], pos[3], norm[3], paint[3];
    float surface[3], shape = 0.0, metal = 0.0, open = 0.0, glow = 0.0;
    h.turn = instance_turn(i.pos_yaw.w, i.metal_emit_flash.w);
    bool painted = i.albedo_rough.w >= 15.0 || (t.z & 1u) != 0u;
    float3 size = i.scale_mesh.xyz, thin = 1.0 / max(size, float3(1e-4, 1e-4, 1e-4));
    float3 color = float3(0.0, 0.0, 0.0);
    float roughness = 0.0;
    for (int k = 0; k < 3; k++) {
        VertexGpu g = vertices[v[k]];
        rest[k] = g.pos_u.xyz;
        pos[k] = g.pos_u.xyz;
        norm[k] = g.norm_v.xyz;
        if ((t.z & 1u) != 0u) { Posed p = posed[v[k] + t.y]; pos[k] = p.pos.xyz; norm[k] = p.norm.xyz; }
        pos[k] = turned(h.turn, pos[k] * size) + i.pos_yaw.xyz;
        norm[k] = turned(h.turn, normalize(norm[k] * thin));
        if (painted) {
            PaintedVertex pv = painted_vertex(g.pos_u.w, g.norm_v.w);
            color += pv.color * part[k];
            roughness += pv.roughness * part[k];
            metal += pv.metal * part[k];
            open += pv.open * part[k];
            glow += pv.glow * part[k];
            shape = pv.kind;
        }
    }
    float3 hit = pos[0] * part.x + pos[1] * part.y + pos[2] * part.z;
    float3 side = cross(pos[1] - pos[0], pos[2] - pos[0]);
    float3 smooth_n = norm[0] * part.x + norm[1] * part.y + norm[2] * part.z;
    h.n = normalize(smooth_n);
    h.flat_n = normalize((dot(side, h.n) < 0.0) ? -side : side);
    h.inside = dot(h.flat_n, way) > 0.0;
    // A round thing of flat triangles would shade itself in steps: start on the round surface instead (Hanika 2021)
    float3 lift = float3(0.0, 0.0, 0.0);
    for (int k = 0; k < 3; k++) lift += norm[k] * (max(dot(pos[k] - hit, norm[k]), 0.0) * part[k]);
    h.pos = hit + lift + h.flat_n * (0.002 + 0.0006 * h.far);
    h.local = rest[0] * part.x + rest[1] * part.y + rest[2] * part.z;
    h.flash = saturate(i.metal_emit_flash.z);
    if (painted) {
        h.albedo = color * i.albedo_rough.rgb;
        h.roughness = max(roughness, 0.05);
        h.metal = metal;
        h.open = open;
        h.glow = glow * 1.8 + i.metal_emit_flash.y;
        if ((t.z & 1u) == 0u) h.local *= size;
        h.kind = (uint)(shape + 1.5);
        h.box = float4(0.0, 0.0, 0.0, -1.0);
    } else {
        h.albedo = i.albedo_rough.rgb;
        h.roughness = clamp(i.albedo_rough.w, 0.05, 0.99);
        h.metal = saturate(i.metal_emit_flash.x);
        h.glow = i.metal_emit_flash.y;
        if (i.albedo_rough.w >= 1.0) {
            h.roughness = max(frac(i.albedo_rough.w), 0.05);
            h.kind = (uint)(floor(i.albedo_rough.w) + 1.5);
            h.local *= size;
            h.box = float4(size * 0.5, (abs(i.scale_mesh.w - 40.0) < 0.5) ? 1.0 : 0.0);
        }
    }
    h.aimed = (t.z & 2u) != 0u;
    if (h.aimed) { h.radius = emitter_radius(i); h.middle = i.pos_yaw.xyz; }
    return h;
}

// The real surface of what a ray met; `px` is how wide the ray is there
void find_surface(inout Hit h, float px) {
    uint kind = h.kind - 1u;
    if (h.kind >= 8u && h.kind <= 10u) {
        SolidSurface s = solid_surface(kind, h.local, h.box, h.pos, h.n, h.albedo, h.roughness, px, saturate(u.post_params.z));
        float3 slope = turned(h.turn, s.slope);
        float3 flat_n = h.n;
        h.n = normalize(h.n - (slope - h.n * dot(slope, h.n)));
        h.n = normalize(lerp(h.n, flat_n, s.water * 0.96));
        h.albedo = s.albedo;
        h.roughness = s.roughness;
    } else if (h.kind >= 2u && h.kind <= 7u) {
        float fine = saturate(1.5 - px * 160.0);
        if (fine > 0.0) {
            float4 st = surface_structure(kind, h.local, px) * fine;
            h.n = normalize(h.n - (st.xyz - h.n * dot(st.xyz, h.n)));
            float up = clamp(st.w * 400.0, -0.5, 0.5);
            h.albedo *= 1.0 + up * 0.30;
            h.roughness = saturate(h.roughness + up * 0.12);
        }
    }
    h.roughness = max(h.roughness, 0.06);
}

// Whether a look at the real surface could find it smooth enough: only puddles make rough stone, wood and earth mirror
bool may_mirror(Hit h) {
    if (h.kind == 0u) return false;
    if (h.kind < 8u || h.kind > 10u) return h.roughness - 0.06 < TRACED_ROUGHNESS && h.roughness - 0.06 < 0.30 + h.metal;
    return h.metal > 0.2 || h.roughness < 0.45 || (h.flat_n.y > 0.90 && u.post_params.z > 0.0);
}

// Its mean, for light that comes from everywhere: rain makes solid ground darker
float3 mean_albedo(Hit h) {
    return h.albedo * ((h.kind >= 8u && h.kind <= 10u) ? 1.0 - 0.38 * saturate(u.post_params.z) : 1.0);
}

// ---------------------------------------------------------------------------------------------------------------------
// Light

// What a white surface at `p` gets from lamp `l` without shadows, as `plain_light` in `arena_pbr.slang` has it
float3 lamp_light(PointLightGpu l, float3 p, float3 n) {
    float3 to = l.pos_radius.xyz - p;
    float d2 = dot(to, to), ratio = d2 / max(l.pos_radius.w * l.pos_radius.w, 0.01);
    if (ratio >= 1.0) return float3(0.0, 0.0, 0.0);
    float win = 1.0 - ratio;
    return l.color_intensity.rgb * (win * win * max(dot(n, to) * rsqrt(max(d2, 1e-4)), 0.0) / (PI * (d2 + 0.55)));
}

bool lamp_blocked(PointLightGpu l, float3 p, float2 r) {
    float3 to = l.pos_radius.xyz - p;
    float far = max(length(to), 1e-4);
    float3 way = to / far;
    to += on_disc(way, r) * LAMP_SIZE_M;
    // What holds the flame does not hide it
    return blocked(p, normalize(to), max(far - LAMP_SIZE_M - 0.02, 0.0));
}

uint light_count() { return min((uint)u.viewport_counts.z, LIGHTS_MAX); }

// Sun and lamps on a white surface: one of them by its share of the light, and one shadow ray
float3 direct_by_chance(float3 p, float3 n, inout uint seed) {
    float3 L = normalize(u.sun_dir_intensity.xyz), light = u.sun_color_ambient.rgb * (max(u.sun_dir_intensity.w, 0.0) * max(dot(n, L), 0.0) / PI);
    float all = luma(light), own = all, r = chance(seed);
    uint pick = LIGHTS_MAX;
    for (uint i = 0u; i < light_count(); i++) {
        float3 c = lamp_light(lights[i], p, n);
        float w = luma(c);
        if (w <= 0.0) continue;
        all += w;
        float part = w / all;
        if (r < part) { pick = i; own = w; light = c; r /= part; } else r = (r - part) / max(1.0 - part, 1e-6);
    }
    if (own <= 0.0) return float3(0.0, 0.0, 0.0);
    // One call for both kinds of light, so that threads that trace together do not wait for each other
    float3 way = L;
    float far = FAR_M, size = SUN_SIZE;
    if (pick < LIGHTS_MAX) {
        way = lights[pick].pos_radius.xyz - p;
        far = max(length(way), 1e-4);
        way /= far;
        size = LAMP_SIZE_M / far;
        far = max(far - LAMP_SIZE_M - 0.02, 0.0);
    }
    return blocked(p, normalize(way + on_disc(way, float2(chance(seed), chance(seed))) * size), far) ? float3(0.0, 0.0, 0.0) : light * (all / own);
}

// The same without chance, for the probes: they must not flicker
float3 direct_exact(float3 p, float3 n) {
    float3 sum = float3(0.0, 0.0, 0.0), L = normalize(u.sun_dir_intensity.xyz);
    float facing = dot(n, L);
    if (u.sun_dir_intensity.w > 0.0 && facing > 0.0 && !blocked(p, L, FAR_M)) sum += u.sun_color_ambient.rgb * (u.sun_dir_intensity.w * facing / PI);
    for (uint i = 0u; i < light_count(); i++) {
        float3 c = lamp_light(lights[i], p, n);
        if (luma(c) > 0.0005 && !lamp_blocked(lights[i], p, float2(0.0, 0.0))) sum += c;
    }
    return sum;
}

bool too_small(float radius, float3 middle, float3 p) {
    float3 to = middle - p;
    return radius * radius < SMALL_EMITTER * dot(to, to);
}

float3 emitter_light(Emitter e, float3 p, float3 n) {
    if (!too_small(e.pos_radius.w, e.pos_radius.xyz, p)) return float3(0.0, 0.0, 0.0);
    float3 to = e.pos_radius.xyz - p;
    float d2 = max(dot(to, to), 1e-4);
    return e.light.rgb * (max(dot(n, to) * rsqrt(d2), 0.0) * e.pos_radius.w * e.pos_radius.w / d2);
}

bool emitter_blocked(Emitter e, float3 p, float2 r) {
    float3 to = e.pos_radius.xyz - p;
    to += on_disc(normalize(to), r) * e.pos_radius.w * 0.8;
    float far = length(to);
    return blocked(p, to / far, far);
}

// Small glowing things on a white surface
float3 glow_by_chance(float3 p, float3 n, inout uint seed) {
    float all = 0.0, own = 0.0, r = chance(seed);
    uint pick = 0u;
    float3 light = float3(0.0, 0.0, 0.0);
    for (uint i = 0u; i < par.turn.z; i++) {
        float3 c = emitter_light(emitters[i], p, n);
        float w = luma(c);
        if (w <= 0.0) continue;
        all += w;
        float part = w / all;
        if (r < part) { pick = i; own = w; light = c; r /= part; } else r = (r - part) / max(1.0 - part, 1e-6);
    }
    if (own <= 0.0 || emitter_blocked(emitters[pick], p, float2(chance(seed), chance(seed)))) return float3(0.0, 0.0, 0.0);
    return light * (all / own);
}

uint probe_slot(int3 cell, uint grid) {
    int3 m = ((cell % PROBES) + PROBES) % PROBES;
    return (uint)(m.x + PROBES.x * (m.y + PROBES.y * m.z)) + grid * GRID;
}

float probe_name(int3 cell) { return (float)((((uint)(cell.x + 512) & 1023u) * 1024u + ((uint)(cell.z + 512) & 1023u)) * 8u + ((uint)(cell.y / PROBES.y + 4) & 7u)) + 1.0; }
float3 probe_place(int3 cell, uint grid) { return (float3(cell) + PROBE_AT) * PROBE_M[grid]; }

// Everything that reaches a white surface at `p` except straight from the sun and the lamps. One of the eight probes
// around it answers, one that a ray can reach: so nothing comes through a wall. The fine grid, and where it ends the
// coarse one.
float3 far_light(float3 p, float3 n, inout uint seed) {
    if (par.turn.y == 2u && par.turn.x == 0u && par.turn.w == RENEWALS) return float3(0.0, 0.0, 0.0);
    // Between the probes just in front of the surface: fewer of them stand behind it
    float3 g = p / PROBE_M[0] - PROBE_AT + n * 0.1, in_grid = g - float3(par.corner[0].xyz);
    // The last two steps change over little by little, so there is no line between them
    float3 rim = min(in_grid, float3(PROBES - 1) - in_grid);
    uint grid = (min(rim.x, min(rim.y, rim.z)) > chance(seed) * 2.0) ? 0u : 1u;
    for (; grid < 2u; grid++) {
        if (grid == 1u) g = p / PROBE_M[1] - PROBE_AT + n * 0.1;
        int3 base = int3(floor(g));
        float3 f = g - float3(base);
        if (any(base < par.corner[grid].xyz) || any(base + 1 >= par.corner[grid].xyz + PROBES)) continue;
        float w[8], all = 0.0;
        uint slot[8];
        for (int i = 0; i < 8; i++) {
            int3 o = int3(i & 1, (i >> 1) & 1, i >> 2);
            float3 to = probe_place(base + o, grid) - p;
            float face = saturate(dot(normalize(to + n * 0.01), n) * 0.5 + 0.5);
            slot[i] = probe_slot(base + o, grid);
            w[i] = ((o.x == 1) ? f.x : 1.0 - f.x) * ((o.y == 1) ? f.y : 1.0 - f.y) * ((o.z == 1) ? f.z : 1.0 - f.z) * (face * face + 0.02) + 1e-5;
            if (abs(probes[slot[i]].side[0].w - probe_name(base + o)) > 0.5) w[i] = 0.0;
            all += w[i];
        }
        // Not renewed yet since the grid moved here
        if (all <= 1e-7) continue;
        for (int t = 0; t < 3 && all > 1e-7; t++) {
            float r = chance(seed) * all;
            int k = 0;
            while (k < 7 && r >= w[k]) { r -= w[k]; k++; }
            float3 to = probe_place(base + int3(k & 1, (k >> 1) & 1, k >> 2), grid) - p;
            float far = length(to);
            if (w[k] > 0.0 && !blocked(p, to / max(far, 1e-4), far)) {
                Probe b = probes[slot[k]];
                float3 part = n * n;
                return b.side[(n.x < 0.0) ? 1 : 0].rgb * part.x + b.side[(n.y < 0.0) ? 3 : 2].rgb * part.y + b.side[(n.z < 0.0) ? 5 : 4].rgb * part.z;
            }
            all -= w[k];
            w[k] = 0.0;
        }
        return float3(0.0, 0.0, 0.0);
    }
    return float3(0.0, 0.0, 0.0);
}

float3 surroundings() {
    float3 sky_c = u.sky_zenith_fog.rgb;
    return lerp(float3(1.0, 1.0, 1.0), sky_c / max(luma(sky_c), 1e-3), 0.3) * u.sun_color_ambient.w;
}

float opens(float far) { return (far < 0.0) ? 1.0 : 1.0 - saturate(1.2 - 1.2 * far * far / (REACH_M * REACH_M)); }

// ---------------------------------------------------------------------------------------------------------------------
// Programs

// Once: the noise of `pora_common.slang`, which repeats
[shader("compute")]
[numthreads(4, 4, 4)]
void noise_cs(uint3 tid : SV_DispatchThreadID) {
    float4 n = body_noise_exact(float3(tid) * (NOISE_CELLS / NOISE_BAKED));
    out_noise.Store(tid, float4(n.xyz / NOISE_STEEPEST, n.w));
}

// Bends the points of one character into its pose, so that rays meet it as it stands now
[shader("compute")]
[numthreads(64, 1, 1)]
void pose_cs(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pose_job.y) return;
    uint i = pose_job.x + tid.x, b = pose_job.z;
    VertexGpu v = vertices[i];
    float3 p = v.pos_u.xyz, n = v.norm_v.xyz;
    SkinWeightGpu sw = skin_weights[i];
    apply_skin_4bones(p, n, sw.weights,
        bone_palettes[min(b + sw.j0, MAX_SKIN_BONES - 1u)], bone_palettes[min(b + sw.j1, MAX_SKIN_BONES - 1u)],
        bone_palettes[min(b + sw.j2, MAX_SKIN_BONES - 1u)], bone_palettes[min(b + sw.j3, MAX_SKIN_BONES - 1u)], p, n);
    Posed o;
    o.pos = float4(p, 1.0);
    o.norm = float4(n, 0.0);
    posed_out[i + pose_job.w] = o;
}

// Asks what light arrives at each probe. Always the same directions and every lamp, so still light stays still.
[shader("compute")]
[numthreads(8, 1, 1)]
void probe_cs(uint3 tid : SV_DispatchThreadID) {
    uint count = GRID * 2u, slot = tid.x;
    if (slot >= count) return;
    if (par.turn.w < RENEWALS) {
        // The first threads renew, the others hand over what is known
        if (slot >= count / RENEWALS) {
            uint rest = slot - count / RENEWALS, k = rest % (RENEWALS - 1u);
            slot = rest / (RENEWALS - 1u) * RENEWALS + k + ((k >= par.turn.w) ? 1u : 0u);
            probes_out[slot] = probes[slot];
            return;
        }
        slot = slot * RENEWALS + par.turn.w;
    }
    uint grid = slot / GRID;
    int at = (int)(slot % GRID);
    int3 m = int3(at % PROBES.x, (at / PROBES.x) % PROBES.y, at / (PROBES.x * PROBES.y)), corner = par.corner[grid].xyz;
    int3 cell = corner + (((m - corner) % PROBES) + PROBES) % PROBES;
    float3 p = probe_place(cell, grid);
    uint seed = scramble(slot + 77u);
    float3 sum[6];
    float full[6];
    for (int k = 0; k < 6; k++) { sum[k] = float3(0.0, 0.0, 0.0); full[k] = 0.0; }
    for (uint i = 0u; i < PROBE_RAYS; i++) {
        float up = 1.0 - (2.0 * (float)i + 1.0) / (float)PROBE_RAYS, a = (float)i * 2.3999632;
        float3 d = float3(cos(a) * sqrt(1.0 - up * up), up, sin(a) * sqrt(1.0 - up * up)), c = float3(0.0, 0.0, 0.0);
        Hit h = trace(p, d, ALL);
        if (h.far >= 0.0 && !h.inside) {
            if (!(h.aimed && too_small(h.radius, h.middle, p))) c += h.albedo * h.glow;
            c += mean_albedo(h) * (direct_exact(h.pos, h.n) + far_light(h.pos, h.n, seed));
        }
        for (int k = 0; k < 6; k++) { float f = max(((k & 1) == 0) ? d[k >> 1] : -d[k >> 1], 0.0); sum[k] += c * f; full[k] += f; }
    }
    for (int k = 0; k < 6; k++) sum[k] /= full[k];
    for (uint i = 0u; i < par.turn.z; i++) {
        Emitter e = emitters[i];
        if (!too_small(e.pos_radius.w, e.pos_radius.xyz, p) || emitter_blocked(e, p, float2(0.0, 0.0))) continue;
        float3 to = e.pos_radius.xyz - p;
        float d2 = max(dot(to, to), 1e-4);
        float3 c = e.light.rgb * (e.pos_radius.w * e.pos_radius.w / d2), d = to * rsqrt(d2);
        for (int k = 0; k < 6; k++) sum[k] += c * max(((k & 1) == 0) ? d[k >> 1] : -d[k >> 1], 0.0);
    }
    Probe o = probes[slot];
    float name = probe_name(cell);
    float k = (abs(o.side[0].w - name) > 0.5 || par.turn.y != 0u) ? 1.0 : 0.5;
    for (int s = 0; s < 6; s++) o.side[s] = float4(lerp(o.side[s].rgb, sum[s], k), name);
    probes_out[slot] = o;
}

struct Lens { float3 right; float3 up; float3 ahead; float2 per_px; float2 half_px; };

Lens lens() {
    Lens l;
    float3 r = float3(u.vp_col0.x, u.vp_col1.x, u.vp_col2.x), up = float3(u.vp_col0.y, u.vp_col1.y, u.vp_col2.y);
    float zx = length(r), zy = length(up);
    l.right = r / zx;
    l.up = up / zy;
    l.ahead = normalize(float3(u.vp_col0.w, u.vp_col1.w, u.vp_col2.w));
    l.per_px = float2(2.0 / (zx * u.viewport_counts.x), -2.0 / (zy * u.viewport_counts.y));
    l.half_px = u.viewport_counts.xy * 0.5;
    return l;
}

// Through the middle of the first of the 2x2 pixels that share a texel; its length is 1 along the view
float3 ray_through(Lens l, int2 at) {
    float2 q = (float2(at) * 2.0 + 0.5 - l.half_px) * l.per_px;
    return l.ahead + l.right * q.x + l.up * q.y;
}

// What the camera sees in a texel
struct Seen { Hit h; float3 way; float3 n; float ahead; float px; };

Seen see(uint2 px) {
    Seen s;
    Lens cam = lens();
    float3 ray = ray_through(cam, int2(px));
    float longer = length(ray);
    s.way = ray / longer;
    s.h = trace(u.camera_pos_time.xyz + ray * 0.05, s.way, ALL);
    s.ahead = 0.05 + s.h.far / longer;
    s.px = s.h.far * cam.per_px.x;
    s.n = s.h.n;
    if (dot(s.n, s.way) > 0.0 && dot(s.h.flat_n, s.way) < 0.0) s.n = normalize(s.n - s.way * (dot(s.n, s.way) * 1.02));
    return s;
}

uint first_seed(uint2 px, uint what) { return scramble(px.x + scramble(px.y + scramble(par.turn.x * 4u + what))); }

// Half of the texels ask for light from all sides and the other half for mirrored light, like the fields of a chess board
// that change color with every picture; the first picture asks for both everywhere. Each of the two has a program of its
// own over a picture half as wide, so that threads that run together do the same work.
bool asked_around(uint2 px) { return par.turn.y != 0u || ((px.x + px.y + par.turn.x) & 1u) == 0u; }
bool asked_mirror(uint2 px) { return par.turn.y != 0u || ((px.x + px.y + par.turn.x) & 1u) != 0u; }
uint2 field(uint2 t, uint what) { return (par.turn.y != 0u) ? t : uint2(t.x * 2u + ((t.y + par.turn.x + what) & 1u), t.y); }

// Shadows of the sun and the lamps
[shader("compute")]
[numthreads(8, 8, 1)]
void trace_cs(uint3 tid : SV_DispatchThreadID) {
    uint w, hh;
    out_guide.GetDimensions(w, hh);
    if (tid.x >= w || tid.y >= hh) return;
    uint2 px = tid.xy;
    Seen s = see(px);
    if (s.h.far < 0.0) {
        out_lamps.Store(px, float4(1.0, 1.0, 1.0, 1.0));
        out_guide.Store(px, float4(1.0, 1.0, 60000.0, 0.0));
        return;
    }
    float3 p = s.h.pos, n = s.n, L = normalize(u.sun_dir_intensity.xyz);
    uint seed = first_seed(px, 0u);
    float sun = 1.0;
    if (u.sun_dir_intensity.w > 0.0) sun = (dot(n, L) <= 0.0 || blocked(p, normalize(L + on_disc(L, spread(px, 1u)) * SUN_SIZE), FAR_M)) ? 0.0 : 1.0;
    float4 lamps = float4(1.0, 1.0, 1.0, 1.0);
    uint count = light_count();
    float all = 0.0, r = chance(seed);
    uint pick = 4u;
    for (uint i = 0u; i < count; i++) {
        float c = luma(lamp_light(lights[i], p, n));
        if (i < 4u) { if (c > WEAK_LAMP) lamps[i] = lamp_blocked(lights[i], p, spread(px, 2u + i)) ? 0.0 : 1.0; continue; }
        if (c <= 0.0) continue;
        all += c;
        float part = c / all;
        if (r < part) { pick = i; r /= part; } else r = (r - part) / max(1.0 - part, 1e-6);
    }
    // One of the others, chosen by its light: on average that is the part of their light that arrives
    float others = (all > WEAK_LAMP && lamp_blocked(lights[pick], p, spread(px, 6u))) ? 0.0 : 1.0;
    out_lamps.Store(px, lamps);
    out_guide.Store(px, float4(sun, others, s.ahead, pack_side(s.h.flat_n)));
}

// Light from everywhere else
[shader("compute")]
[numthreads(8, 8, 1)]
void around_cs(uint3 tid : SV_DispatchThreadID) {
    uint w, hh;
    out_bounce.GetDimensions(w, hh);
    uint2 px = field(tid.xy, 0u);
    if (px.x >= w || px.y >= hh) return;
    Seen s = see(px);
    if (s.h.far < 0.0) { out_bounce.Store(px, float4(0.0, 0.0, 0.0, 1.0)); return; }
    float3 p = s.h.pos;
    uint seed = first_seed(px, 1u);
    float3 bounce = glow_by_chance(p, s.n, seed);
    Hit g = trace(p, cosine_around(s.n, spread(px, 7u)), ALL);
    if (g.far >= 0.0 && !g.inside) {
        if (!(g.aimed && too_small(g.radius, g.middle, p))) bounce += g.albedo * g.glow;
        bounce += mean_albedo(g) * (direct_by_chance(g.pos, g.n, seed) + far_light(g.pos, g.n, seed));
    }
    out_bounce.Store(px, float4(min(bounce, float3(60.0, 60.0, 60.0)), opens(g.far)));
}

// What shiny things mirror
[shader("compute")]
[numthreads(8, 8, 1)]
void mirror_cs(uint3 tid : SV_DispatchThreadID) {
    uint w, hh;
    out_mirror.GetDimensions(w, hh);
    uint2 px = field(tid.xy, 1u);
    if (px.x >= w || px.y >= hh) return;
    Seen s = see(px);
    Hit h = s.h;
    float4 mirror = float4(0.0, 0.0, 0.0, 0.0);
    float2 shape = float2(1.0, 0.0);
    if (h.far >= 0.0 && may_mirror(h)) {
        find_surface(h, s.px);
        shape.x = h.roughness;
        if (h.roughness < TRACED_ROUGHNESS && h.roughness < 0.30 + h.metal) {
            uint seed = first_seed(px, 2u);
            float a = h.roughness * h.roughness;
            float2 c = spread(px, 8u);
            float c2 = (1.0 - c.x * 0.9) / (1.0 + (a * a - 1.0) * c.x * 0.9), t = c.y * 2.0 * PI, sn = sqrt(max(1.0 - c2, 0.0));
            float3 ta, tb;
            frame_around(h.n, ta, tb);
            float3 m = ta * (sn * cos(t)) + tb * (sn * sin(t)) + h.n * sqrt(c2);
            float3 out_way = reflect(s.way, m);
            if (dot(out_way, h.flat_n) < 0.02) out_way = normalize(out_way + h.flat_n * (0.02 - dot(out_way, h.flat_n)));
            Hit o = trace(h.pos, out_way, ALL);
            shape.y = (o.far < 0.0) ? FAR_M : o.far;
            float3 around = surroundings();
            if (o.far < 0.0) mirror = float4(around * sky_mirror(out_way.y, h.roughness), 1.0);
            else {
                find_surface(o, s.px + o.far * (s.px / max(h.far, 0.01) + a));
                float3 light = o.albedo * (direct_by_chance(o.pos, o.n, seed) + far_light(o.pos, o.n, seed) + glow_by_chance(o.pos, o.n, seed));
                // Metal shows its surroundings, about as bright as everything here
                light += o.albedo * around * lerp(0.45, 1.0, o.n.y * 0.5 + 0.5) * o.open + o.albedo * o.glow;
                if (u.sky_zenith_fog.w > 0.0) light = lerp(u.sky_zenith_fog.rgb, light, exp(-o.far * u.sky_zenith_fog.w));
                // One very bright point in a rough surface would jump about
                mirror = float4(light * min(1.0, 8.0 / max(luma(light), 1e-4)), 1.0);
            }
        }
    }
    out_mirror.Store(px, mirror);
    out_extra.Store(px, float4(shape, 0.0, 0.0));
}

// How many pictures the memory reaches back. Longer is no smoother in motion, where it lags behind things that move.
static const float LONG_BOUNCE = 16.0, LONG_SHADOW = 5.0, LONG_MIRROR = 12.0;

struct Old { float4 bounce; float4 lamps; float4 guide; float4 mirror; float2 shape; float age; float weight; };

// What the last picture knew about a place, from the four texels around it that saw the same surface
Old remember(float3 place, float3 side, int2 size) {
    Old o;
    o.bounce = float4(0.0, 0.0, 0.0, 0.0); o.lamps = o.bounce; o.guide = o.bounce; o.mirror = o.bounce; o.shape = float2(0.0, 0.0); o.age = 0.0; o.weight = 0.0;
    float4 c = mul_cols(u.prev_vp_col0, u.prev_vp_col1, u.prev_vp_col2, u.prev_vp_col3, float4(place, 1.0));
    if (c.w < 0.05) return o;
    float2 at = (float2(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5) * u.viewport_counts.xy - 0.5) * 0.5;
    int2 base = int2(floor(at));
    float2 f = at - float2(base);
    for (int i = 0; i < 4; i++) {
        int2 q = base + int2(i & 1, i >> 1);
        if (any(q < int2(0, 0)) || any(q >= size)) continue;
        float4 g = old_guide.Load(int3(q, 0));
        if (abs(g.z - c.w) > 0.02 * c.w + 0.03 || dot(unpack_side(g.w), side) < 0.7) continue;
        float w = (((i & 1) == 1) ? f.x : 1.0 - f.x) * ((i >= 2) ? f.y : 1.0 - f.y) + 1e-4;
        o.bounce += old_bounce.Load(int3(q, 0)) * w;
        o.lamps += old_lamps.Load(int3(q, 0)) * w;
        o.guide += g * w;
        o.mirror += old_mirror.Load(int3(q, 0)) * w;
        float4 e = old_extra.Load(int3(q, 0));
        o.shape += e.xy * w;
        o.age += e.z * w;
        o.weight += w;
    }
    if (o.weight > 0.02) { float k = 1.0 / o.weight; o.bounce *= k; o.lamps *= k; o.guide *= k; o.mirror *= k; o.shape *= k; o.age *= k; } else o.weight = 0.0;
    return o;
}

// Adds this picture to what earlier ones found. Shadows and mirrored light that no longer fit what the neighbours see now
// are forgotten, so nothing trails behind things that move. Bounced light must not be: most of it often comes from one
// small bright place that few rays find, and holding it to those that missed took away half of the light in a sunny room.
[shader("compute")]
[numthreads(8, 8, 1)]
void remember_cs(uint3 tid : SV_DispatchThreadID) {
    uint w, hh;
    out_guide.GetDimensions(w, hh);
    if (tid.x >= w || tid.y >= hh) return;
    int2 px = int2(tid.xy), size = int2((int)w, (int)hh);
    float4 bounce = in_bounce.Load(int3(px, 0)), lamps = in_lamps.Load(int3(px, 0)), guide = in_guide.Load(int3(px, 0)), mirror = in_mirror.Load(int3(px, 0)), extra = in_extra.Load(int3(px, 0));
    float age = 1.0;
    if (guide.z < 50000.0) {
        float3 side = unpack_side(guide.w), ray = ray_through(lens(), px), place = u.camera_pos_time.xyz + ray * guide.z;
        Old o, m;
        bool collecting = par.turn.y != 0u, around = asked_around(tid.xy), mirrors = asked_mirror(tid.xy);
        if (collecting) {
            o.bounce = old_bounce.Load(int3(px, 0)); o.lamps = old_lamps.Load(int3(px, 0)); o.guide = old_guide.Load(int3(px, 0)); o.mirror = old_mirror.Load(int3(px, 0)); o.shape = extra.xy; o.age = old_extra.Load(int3(px, 0)).z;
            o.weight = (par.turn.y > 1u) ? 1.0 : 0.0;
            m = o;
        } else {
            o = remember(place, side, size);
            m = o;
            if (!mirrors && o.weight > 0.0) { extra.xy = o.shape; }
            // A mirrored thing moves over the picture as if it stood behind the surface
            if ((mirror.w > 0.0 || (!mirrors && o.mirror.w > 0.0)) && extra.x < 0.35) {
                float4 c = mul_cols(u.prev_vp_col0, u.prev_vp_col1, u.prev_vp_col2, u.prev_vp_col3, float4(place + normalize(ray) * extra.y, 1.0));
                float2 at = (float2(c.x / max(c.w, 0.01) * 0.5 + 0.5, 0.5 - c.y / max(c.w, 0.01) * 0.5) * u.viewport_counts.xy - 0.5) * 0.5;
                int2 base = int2(floor(at));
                float2 f = at - float2(base);
                float4 sum = float4(0.0, 0.0, 0.0, 0.0);
                float ws = 0.0;
                for (int i = 0; i < 4; i++) {
                    int2 q = base + int2(i & 1, i >> 1);
                    if (any(q < int2(0, 0)) || any(q >= size)) continue;
                    if (dot(unpack_side(old_guide.Load(int3(q, 0)).w), side) < 0.7) continue;
                    float4 s = old_mirror.Load(int3(q, 0));
                    if (s.w <= 0.0) continue;
                    float k = (((i & 1) == 1) ? f.x : 1.0 - f.x) * ((i >= 2) ? f.y : 1.0 - f.y) + 1e-4;
                    sum += s * k;
                    ws += k;
                }
                if (ws > 0.02) { m.mirror = sum / ws; m.weight = 1.0; } else m.weight = 0.0;
            }
        }
        if (!collecting) {
            half4 a1 = (half4)0.0h, b1 = a1, b2 = a1, c1 = a1, c2 = a1;
            half2 s1 = half2(0.0h, 0.0h), s2 = s1;
            half n = 0.0h, na = 0.0h, nr = 0.0h, nm = 0.0h;
            half3 side_h = (half3)side;
            for (int y = -1; y <= 1; y++) {
                for (int x = -1; x <= 1; x++) {
                    int2 q = px + int2(x, y);
                    if (any(q < int2(0, 0)) || any(q >= size)) continue;
                    float4 g = in_guide.Load(int3(q, 0));
                    if (abs(g.z - guide.z) > 0.06 * guide.z || dot((half3)unpack_side(g.w), side_h) < 0.7h) continue;
                    half4 l = (half4)in_lamps.Load(int3(q, 0));
                    half2 s = (half2)g.xy;
                    b1 += l; b2 += l * l; s1 += s; s2 += s * s;
                    n += 1.0h;
                    if ((((x + y) & 1) == 0) == around) {
                        a1 += (half4)in_bounce.Load(int3(q, 0));
                        na += 1.0h;
                    } else {
                        half4 r = (half4)in_mirror.Load(int3(q, 0));
                        nr += 1.0h;
                        if (r.w > 0.0h) { c1 += r; c2 += r * r; nm += 1.0h; }
                    }
                }
            }
            n = max(n, 1.0h);
            a1 /= max(na, 1.0h); b1 /= n; s1 /= n;
            half4 db = sqrt(max(b2 / n - b1 * b1, 0.0h)) * 0.8h + 0.01h;
            half2 ds = sqrt(max(s2 / n - s1 * s1, 0.0h)) * 0.8h + 0.01h;

            // What this texel did not ask for, its neighbours know
            if (!around) bounce = (na > 0.0h) ? (float4)a1 : o.bounce;
            o.lamps = clamp(o.lamps, (float4)(b1 - db), (float4)(b1 + db));
            o.guide.xy = clamp(o.guide.xy, (float2)(s1 - ds), (float2)(s1 + ds));
            if (nm > 0.0h) {
                c1 /= nm;
                half4 dc = sqrt(max(c2 / nm - c1 * c1, 0.0h)) * 1.25h + 0.03h * c1;
                m.mirror = clamp(m.mirror, (float4)(c1 - dc), (float4)(c1 + dc));
            }
            if (!mirrors) mirror = (nm * 2.0h > nr) ? float4((float3)c1.rgb, 1.0) : float4(0.0, 0.0, 0.0, 0.0);
        }
        if (o.weight > 0.0) {
            age = min(o.age + 1.0, collecting ? 256.0 : LONG_BOUNCE);
            float slow = 1.0 / age, quick = collecting ? slow : max(slow, 1.0 / LONG_SHADOW);
            // Every second picture brings something new for it, which then counts twice
            bounce = lerp(o.bounce, bounce, collecting ? slow : around ? min(2.0 * slow, 1.0) : 0.0);
            lamps = lerp(o.lamps, lamps, quick);
            guide.xy = lerp(o.guide.xy, guide.xy, quick);
        }
        if (mirror.w > 0.0 && m.weight > 0.0 && m.mirror.w > 0.0) {
            float k = collecting ? 1.0 / max(age, 1.0) : mirrors ? min(max(2.0 / age, 2.0 / LONG_MIRROR), 1.0) : 0.0;
            mirror = float4(lerp(m.mirror.rgb, mirror.rgb, k), 1.0);
        }
    }
    // Storing 16 bits rounds down, which would make still light darker with every picture: half a step on average
    out_bounce.Store(tid.xy, bounce * 1.00035);
    out_lamps.Store(tid.xy, lamps);
    out_guide.Store(tid.xy, guide);
    out_mirror.Store(tid.xy, float4(mirror.rgb * 1.00035, mirror.w));
    out_extra.Store(tid.xy, float4(extra.xy, age, 0.0));
}

// Smooths what is left of the grain over the same surface. The step grows from pass to pass; shadows, corners and
// mirrors only take part in the first, so they stay sharp.
[shader("compute")]
[numthreads(8, 8, 1)]
void smooth_cs(uint3 tid : SV_DispatchThreadID) {
    uint w, hh;
    out_bounce.GetDimensions(w, hh);
    if (tid.x >= w || tid.y >= hh) return;
    int2 px = int2(tid.xy), size = int2((int)w, (int)hh);
    int gap = (int)pose_job.x;
    half4 bounce = (half4)in_bounce.Load(int3(px, 0));
    float4 guide = in_guide.Load(int3(px, 0));
    bool first = gap == 1;
    half4 lamps = half4(1.0h, 1.0h, 1.0h, 1.0h), mirror = half4(0.0h, 0.0h, 0.0h, 0.0h);
    half2 sun = half2(1.0h, 1.0h);
    if (guide.z < 50000.0) {
        Lens cam = lens();
        float3 side = unpack_side(guide.w), ray = ray_through(cam, px);
        half3 side_h = (half3)side;
        // On the plane of this texel the ray of a neighbour is so long
        float plane = dot(ray, side) * guide.z, right = dot(cam.right, side) * cam.per_px.x * 2.0 * (float)gap, down = dot(cam.up, side) * cam.per_px.y * 2.0 * (float)gap, here = dot(ray, side);
        float close = 1.0 / (0.006 * guide.z + 0.01);
        half rough = first ? (half)in_extra.Load(int3(px, 0)).x : 1.0h;
        half spread_m = 1.0h / (0.35h + saturate(rough * 2.5h) * 3.0h);
        half near_m = exp(-spread_m * spread_m);
        bool shiny = false;
        // The texel itself counts fully
        half4 total = bounce;
        half sum = 1.0h, sum_m = 0.0h, sum_s = 1.0h;
        if (first) {
            lamps = (half4)in_lamps.Load(int3(px, 0));
            sun = (half2)guide.xy;
            mirror = (half4)in_mirror.Load(int3(px, 0));
            sum_m = mirror.w;
            shiny = mirror.w > 0.0h;
        }
        for (int k = 0; k < 8; k++) {
            int2 o = int2((k < 3) ? k - 1 : (k < 5) ? (k - 3) * 2 - 1 : k - 6, (k < 3) ? -1 : (k < 5) ? 0 : 1), q = px + o * gap;
            if (any(q < int2(0, 0)) || any(q >= size)) continue;
            float4 g = in_guide.Load(int3(q, 0));
            half off = (half)min(abs((here + right * (float)o.x + down * (float)o.y) * g.z - plane) * close, 1.0);
            half same = (1.0h - off) * saturate(dot((half3)unpack_side(g.w), side_h) * 4.0h - 2.8h);
            if (same <= 0.0h) continue;
            bool corner = o.x != 0 && o.y != 0;
            half f = same * (corner ? 0.497h : 0.705h);
            total += (half4)in_bounce.Load(int3(q, 0)) * f;
            sum += f;
            if (first) {
                half s = same * (corner ? 0.333h : 0.577h);
                lamps += (half4)in_lamps.Load(int3(q, 0)) * s;
                sun += (half2)g.xy * s;
                sum_s += s;
                if (shiny) {
                    half4 m = (half4)in_mirror.Load(int3(q, 0));
                    half km = (corner ? near_m * near_m : near_m) * same * saturate(1.0h - abs((half)in_extra.Load(int3(q, 0)).x - rough) * 5.0h) * m.w;
                    mirror += m * km;
                    sum_m += km;
                }
            }
        }
        bounce = half4(total.rgb / sum, first ? total.a / sum : bounce.a);
        if (first) {
            lamps /= sum_s;
            sun /= sum_s;
            if (sum_m > 0.0h) mirror /= sum_m;
        }
    }
    out_bounce.Store(tid.xy, (float4)bounce);
    if (first) {
        out_lamps.Store(tid.xy, (float4)lamps);
        out_guide.Store(tid.xy, float4((float2)sun, guide.zw));
        out_mirror.Store(tid.xy, (float4)mirror);
    }
}
