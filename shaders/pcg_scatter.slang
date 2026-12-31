// Pora Engine — Pass N-1: Single-Source Khronos Slang Wave 10 Deterministic GPU PCG Scatter
// Compiles cleanly via `slangc` to SPIR-V 1.6 (caps=[1] ONLY), Metal MSL, Core WebGPU WGSL (3/8 storage bufs, 0 warnings),
// and DX12 HLSL SM 6.6.
//
// Invariants:
//   - Fixed-slot 24 x 24 = 576 grid (`slot = base_inst_count + tid.x`) — ZERO `atomicAdd` slot reordering!
//   - Pure integer `pcg_hash` RNG (ZERO `sin`/`cos` in RNG!).
//   - ZERO `f16` / `u64` types (`uint2` SplitMix64 helper matches `dungeon_wfc.blood` bit-exact for Biome 2).
//   - Writes identical `prev_instances_rw[slot]` for stationary ground cover so TSR motion vectors stay zero-ghost.
//   - Atomically increments `counters_rw[144]` (`W10_PCG_COUNTER_SLOT`) strictly for telemetry (`pcg_instances_emitted`).
//
// Frozen Set 0 / Space 0 / @group(0) bindings:
//   @group(0) @binding(0) uniform PcgScatterParams (64 B)
//   @group(0) @binding(1) storage read_write DrawInstance[] (instances_rw)
//   @group(0) @binding(2) storage read_write NanitePrevInstanceGpu[] (prev_instances_rw)
//   @group(0) @binding(3) storage read_write Atomic<uint>[] (counters_rw)
#include "pora_common.slang"

[[vk::binding(0, 0)]] ConstantBuffer<PcgScatterParams> pcg_u : register(b0, space0);
[[vk::binding(1, 0)]] RWStructuredBuffer<DrawInstance> instances_rw : register(u1, space0);
[[vk::binding(2, 0)]] RWStructuredBuffer<NanitePrevInstanceGpu> prev_instances_rw : register(u2, space0);
[[vk::binding(3, 0)]] RWStructuredBuffer<Atomic<uint>> counters_rw : register(u3, space0);

static const uint PCG_BIOME_ASHEN_HIGHLANDS    = 0u;
static const uint PCG_BIOME_SUNKEN_MIRE        = 1u;
static const uint PCG_BIOME_OBSIDIAN_CATACOMBS = 2u;
static const uint PCG_DEFAULT_SEED_LO          = 2026u;
static const float PCG_BASIN_HALF_M            = 245.0;
static const float PCG_CAMP_CLEAR_R_M          = 9.5;
static const float PCG_TWO_PI                  = 6.2831853;

float pcg_smoothstep_asc(float e0, float e1, float x) {
    float span = max(e1 - e0, 1.0e-5);
    float t = clamp((x - e0) / span, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Pure 32-bit `uint2` (`x=lo, y=hi`) arithmetic emulating `u64` SplitMix64 without `u64` capability.
uint2 pcg_u64_add(uint2 a, uint2 b) {
    uint lo = a.x + b.x;
    uint carry = (lo < a.x) ? 1u : 0u;
    uint hi = a.y + b.y + carry;
    return uint2(lo, hi);
}

uint2 pcg_u64_shr(uint2 a, uint s) {
    if (s == 0u) return a;
    if (s < 32u) return uint2((a.x >> s) | (a.y << (32u - s)), a.y >> s);
    return uint2(a.y >> (s - 32u), 0u);
}

uint2 pcg_mul32_64(uint a, uint b) {
    uint a0 = a & 0xFFFFu;
    uint a1 = a >> 16u;
    uint b0 = b & 0xFFFFu;
    uint b1 = b >> 16u;

    uint p00 = a0 * b0;
    uint p01 = a0 * b1;
    uint p10 = a1 * b0;
    uint p11 = a1 * b1;

    uint mid = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    uint lo = (p00 & 0xFFFFu) | ((mid & 0xFFFFu) << 16u);
    uint hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return uint2(lo, hi);
}

uint2 pcg_u64_mul(uint2 a, uint2 b) {
    uint2 p = pcg_mul32_64(a.x, b.x);
    p.y = p.y + a.x * b.y + a.y * b.x;
    return p;
}

uint2 pcg_wfc_mix64(uint2 x_in) {
    uint2 x = pcg_u64_add(x_in, uint2(0x7F4A7C15u, 0x9E3779B9u));
    x = pcg_u64_mul(x ^ pcg_u64_shr(x, 30u), uint2(0x1CE4E5B9u, 0xBF58476Du));
    x = pcg_u64_mul(x ^ pcg_u64_shr(x, 27u), uint2(0x133111EBu, 0x94D049BBu));
    return x ^ pcg_u64_shr(x, 31u);
}

// Mirrors `pora_math.wfc_anchor_coords` & `wfc_cell_center_xz` bit-exact in pure 32-bit math.
void pcg_catacombs_anchors(
    uint seed_lo,
    uint seed_hi,
    out float2 out_spawn,
    out float2 out_boss,
    out float2 out_wing
) {
    uint eff_lo = (seed_lo == 0u && seed_hi == 0u) ? PCG_DEFAULT_SEED_LO : seed_lo;
    uint eff_hi = seed_hi;
    uint2 h0 = pcg_wfc_mix64(uint2(eff_lo ^ 0x00000001u, eff_hi ^ 0xCA7AC00Bu));
    uint2 h1 = pcg_wfc_mix64(h0);

    int spawn_gx = 8;
    int spawn_gz = 8;
    uint bx_sel = h0.x & 3u;
    int boss_dx = (bx_sel == 0u) ? 1 : ((bx_sel == 1u) ? -1 : ((bx_sel == 2u) ? 2 : -2));
    uint bz_sel = (h0.x >> 4u) & 3u;
    int boss_dz = (bz_sel == 0u) ? -1 : ((bz_sel == 1u) ? -2 : ((bz_sel == 2u) ? 1 : -1));
    int boss_gx = spawn_gx + boss_dx;
    int boss_gz = spawn_gz + boss_dz;

    int wing_step_x = 2 + (int)(h1.x & 1u);
    int wing_dx = (boss_dx > 0) ? -wing_step_x : wing_step_x;
    int wing_step_z = 2 + (int)((h1.x >> 2u) & 1u);
    int wing_dz = (boss_dz < 0) ? wing_step_z : -wing_step_z;
    int wing_gx = clamp(spawn_gx + wing_dx, 2, 13);
    int wing_gz = clamp(spawn_gz + wing_dz, 2, 13);

    out_spawn = float2((float)(spawn_gx - 8) * 32.0, (float)(spawn_gz - 8) * 32.0);
    out_boss  = float2((float)(boss_gx - 8) * 32.0,  (float)(boss_gz - 8) * 32.0);
    out_wing  = float2((float)(wing_gx - 8) * 32.0,  (float)(wing_gz - 8) * 32.0);
}

// Mirrors `pora_math.terrain_field.seed_delta_u32` / `seed_ofs_f32` bit-exact.
uint pcg_seed_delta_u32(uint seed_lo, uint seed_hi) {
    if ((seed_lo == PCG_DEFAULT_SEED_LO && seed_hi == 0u) || (seed_lo == 0u && seed_hi == 0u)) {
        return 0u;
    }
    uint h = seed_lo ^ (seed_hi * 2246822519u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

float pcg_seed_ofs_f32(uint seed_lo, uint seed_hi, float mult) {
    uint sd = pcg_seed_delta_u32(seed_lo, seed_hi);
    return (sd == 0u) ? 0.0 : (((float)(sd & 0x0FFFu) - 2048.0) * mult);
}

uint pcg_hash2_i32(int ix, int iz, uint seed) {
    uint h = (asuint(ix) * 374761393u) ^ (asuint(iz) * 668265263u) ^ (seed * 2246822519u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

float pcg_value_noise_2d(float x, float z, uint seed) {
    float fx = floor(x);
    float fz = floor(z);
    int ix = (int)fx;
    int iz = (int)fz;
    float tx = x - fx;
    float tz = z - fz;
    float ux = tx * tx * (3.0 - 2.0 * tx);
    float uz = tz * tz * (3.0 - 2.0 * tz);

    float inv = 1.0 / 16777215.0;
    float v00 = (float)(pcg_hash2_i32(ix,     iz,     seed) & 0x00FFFFFFu) * inv;
    float v10 = (float)(pcg_hash2_i32(ix + 1, iz,     seed) & 0x00FFFFFFu) * inv;
    float v01 = (float)(pcg_hash2_i32(ix,     iz + 1, seed) & 0x00FFFFFFu) * inv;
    float v11 = (float)(pcg_hash2_i32(ix + 1, iz + 1, seed) & 0x00FFFFFFu) * inv;

    float a = lerp(v00, v10, ux);
    float b = lerp(v01, v11, ux);
    return lerp(a, b, uz) * 2.0 - 1.0;
}

float pcg_fbm4(float x, float z, uint seed) {
    float sum = 0.0;
    float amp = 0.52;
    float px = x;
    float pz = z;
    for (uint oct = 0u; oct < 4u; oct++) {
        sum += amp * pcg_value_noise_2d(px, pz, seed + oct * 97u);
        float nx = (px * 0.80 - pz * 0.60) * 2.03 + 13.7;
        float nz = (px * 0.60 + pz * 0.80) * 2.03 - 9.1;
        px = nx;
        pz = nz;
        amp *= 0.50;
    }
    return sum;
}

float pcg_ridged3(float x, float z, uint seed) {
    float sum = 0.0;
    float amp = 0.58;
    float px = x;
    float pz = z;
    for (uint oct = 0u; oct < 3u; oct++) {
        float r = 1.0 - abs(pcg_value_noise_2d(px, pz, seed + oct * 131u));
        sum += amp * r * r;
        float nx = (px * 0.80 + pz * 0.60) * 2.08 - 5.3;
        float nz = (-px * 0.60 + pz * 0.80) * 2.08 + 11.9;
        px = nx;
        pz = nz;
        amp *= 0.48;
    }
    return clamp(sum, 0.0, 1.25);
}

float pcg_highlands_trail_mask(float x, float z) {
    float bend_a = 14.0 * sin(z * 0.024) + 5.5 * cos(z * 0.061);
    float d_a = abs(x - z * 0.72 - bend_a);
    float bend_b = 12.0 * sin(x * 0.027 + 1.1);
    float d_b = abs(z + x * 0.85 - bend_b);
    return 1.0 - pcg_smoothstep_asc(2.6, 8.8, min(d_a, d_b));
}

float pcg_highlands_stream_mask(float x, float z) {
    float cx = -32.0 + 22.0 * sin(z * 0.019 + 0.5) + 7.0 * cos(z * 0.053);
    float d = abs(x - cx);
    float camp_protect = pcg_smoothstep_asc(12.0, 26.0, sqrt(x * x + z * z));
    return (1.0 - pcg_smoothstep_asc(3.5, 13.5, d)) * camp_protect;
}

float pcg_mire_causeway_mask(float x, float z) {
    float w1 = 15.0 * sin(z * 0.028);
    float d1 = abs(x - w1);
    float w2 = 16.0 * cos(x * 0.025 - 0.6);
    float d2 = abs(z - w2);
    return 1.0 - pcg_smoothstep_asc(3.8, 11.5, min(d1, d2));
}

float pcg_seg_dist(float2 p, float2 a, float2 b) {
    float2 v = b - a;
    float len2 = dot(v, v);
    float t = (len2 > 1.0e-5) ? clamp(dot(p - a, v) / len2, 0.0, 1.0) : 0.0;
    return length(p - (a + v * t));
}

// Exact mirror of `pora_math.terrain_height_seeded` across all 3 Wave 10 biomes.
float pcg_terrain_height(uint biome_id, uint seed_lo, uint seed_hi, float x_in, float z_in) {
    float x = clamp(x_in, -100000.0, 100000.0);
    float z = clamp(z_in, -100000.0, 100000.0);
    float r = sqrt(x * x + z * z);
    uint sd = pcg_seed_delta_u32(seed_lo, seed_hi);
    float ox = (sd == 0u) ? 0.0 : pcg_seed_ofs_f32(seed_lo, seed_hi, 0.045);
    float oz = (sd == 0u) ? 0.0 : pcg_seed_ofs_f32(seed_lo ^ 0x55AA33CCu, seed_hi, 0.045);

    if (biome_id == PCG_BIOME_OBSIDIAN_CATACOMBS) {
        float2 sp, bo, wi;
        pcg_catacombs_anchors(seed_lo, seed_hi, sp, bo, wi);
        float2 p = float2(x, z);
        float ds = length(p - sp);
        float db = length(p - bo);
        float dw = length(p - wi);
        float dc_sw = pcg_seg_dist(p, sp, wi);
        float dc_wb = pcg_seg_dist(p, wi, bo);
        float dc_sb = pcg_seg_dist(p, sp, bo);

        float room_spawn = 1.0 - pcg_smoothstep_asc(14.0, 23.0, ds);
        float room_boss  = 1.0 - pcg_smoothstep_asc(16.0, 25.0, db);
        float room_wing  = 1.0 - pcg_smoothstep_asc(12.0, 21.0, dw);
        float path_k     = 1.0 - pcg_smoothstep_asc(7.5, 14.5, min(dc_sw, min(dc_wb, dc_sb)));
        float open_k     = clamp(max(max(room_spawn, room_boss), max(room_wing, path_k)), 0.0, 1.0);

        float pool_n = pcg_fbm4(x * 0.055 + ox, z * 0.055 + oz, 2089u ^ sd);
        float moat_ring = 1.0 - pcg_smoothstep_asc(2.5, 7.5, abs(ds - (17.5 + pool_n * 5.5)));
        float moat = moat_ring * pcg_smoothstep_asc(-0.20, 0.35, -pool_n);
        float carved_floor = 0.25 + pcg_fbm4(x * 0.04 + ox, z * 0.04 + oz, 2003u ^ sd) * 0.24 - moat * 0.85;
        float basalt_wall = 9.5 + pcg_ridged3(x * 0.015 + ox * 0.2, z * 0.015 + oz * 0.2, 2333u ^ sd) * 14.0;
        float outer_k = pcg_smoothstep_asc(180.0, 265.0, r);
        float h_cat = lerp(basalt_wall, carved_floor, open_k);
        float camp_k = 1.0 - pcg_smoothstep_asc(5.5, 10.5, r);
        return lerp(h_cat, 0.30, camp_k) + outer_k * 18.0;
    }

    if (biome_id == PCG_BIOME_SUNKEN_MIRE) {
        float macro_h = pcg_fbm4(x * 0.0115 + ox, z * 0.0115 + oz, 701u ^ sd) * 3.10;
        float hummock = pcg_fbm4(x * 0.036 + 4.2 + ox, z * 0.036 - 2.7 + oz, 919u ^ sd) * 1.15;
        float micro = pcg_value_noise_2d(x * 0.14, z * 0.14, 1201u ^ sd) * 0.14;
        float base_h = 0.05 + macro_h + hummock + micro;

        float causeway = pcg_mire_causeway_mask(x + ox * 4.0, z + oz * 4.0);
        float h_walk = base_h + causeway * (0.95 - min(base_h, 0.95)) * 0.72;
        float spawn_k = 1.0 - pcg_smoothstep_asc(8.0, 22.0, r);
        float h_spawn = lerp(h_walk, 0.92 + micro * 0.45, spawn_k);
        float rim_k = pcg_smoothstep_asc(196.0, 280.0, r);
        float rim_h = rim_k * (16.5 + pcg_ridged3(x * 0.0085, z * 0.0085, 1453u ^ sd) * 18.0);
        return h_spawn + rim_h;
    }

    float hills = pcg_fbm4(x * 0.0095 + ox, z * 0.0095 + oz, 103u ^ sd) * 6.80;
    float ridges = pcg_ridged3(x * 0.017 + 2.1 + ox, z * 0.017 - 3.4 + oz, 311u ^ sd) * 3.40;
    float detail = pcg_fbm4(x * 0.052, z * 0.052, 521u ^ sd) * 0.65;
    float valley_bowl = pcg_smoothstep_asc(20.0, 210.0, r) * 3.20;
    float h0 = 1.65 + hills + ridges + detail + valley_bowl;

    float trail = pcg_highlands_trail_mask(x + ox * 5.0, z + oz * 5.0);
    float h_trail = lerp(h0, 1.85 + hills * 0.48 + detail * 0.25, trail * 0.62);
    float stream = pcg_highlands_stream_mask(x + ox * 6.0, z + oz * 6.0);
    float h_stream = lerp(h_trail, -2.15 + detail * 0.18, stream * 0.88);
    float camp_k = 1.0 - pcg_smoothstep_asc(10.0, 26.0, r);
    float h_camp = lerp(h_stream, 1.55 + detail * 0.18, camp_k);
    float outer_k = pcg_smoothstep_asc(192.0, 284.0, r);
    float outer_h = outer_k * (22.0 + pcg_ridged3(x * 0.0075, z * 0.0075, 643u ^ sd) * 24.0);
    return h_camp + outer_h;
}

float3 pcg_terrain_normal(uint biome_id, uint seed_lo, uint seed_hi, float x, float z) {
    float eps = 0.15;
    float hx0 = pcg_terrain_height(biome_id, seed_lo, seed_hi, x - eps, z);
    float hx1 = pcg_terrain_height(biome_id, seed_lo, seed_hi, x + eps, z);
    float hz0 = pcg_terrain_height(biome_id, seed_lo, seed_hi, x, z - eps);
    float hz1 = pcg_terrain_height(biome_id, seed_lo, seed_hi, x, z + eps);
    float dx = (hx1 - hx0) / (2.0 * eps);
    float dz = (hz1 - hz0) / (2.0 * eps);
    float3 n = normalize(float3(-dx, 1.0, -dz));
    return (n.y > 0.0) ? n : float3(0.0, 1.0, 0.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void pcg_scatter_cs(uint3 tid : SV_DispatchThreadID) {
    uint grid_dim = pcg_u.grid_counts.x;
    if (grid_dim == 0u || grid_dim > W10_PCG_GRID_DIM) return;
    uint total_cells = grid_dim * grid_dim;
    if (tid.x >= total_cells) return;

    uint slot = pcg_u.grid_counts.y + tid.x;

    DrawInstance out_inst;
    out_inst.pos_yaw = float4(0.0, 0.0, 0.0, 0.0);
    out_inst.scale_mesh = float4(0.0, 0.0, 0.0, 0.0);
    out_inst.albedo_rough = float4(0.0, 0.0, 0.0, 1.0);
    out_inst.metal_emit_flash = float4(0.0, 0.0, 0.0, 0.0);

    NanitePrevInstanceGpu out_prev;
    out_prev.prev_pos_yaw = float4(0.0, 0.0, 0.0, 0.0);
    out_prev.prev_scale_pad = float4(0.0, 0.0, 0.0, 0.0);

    uint gz = tid.x / grid_dim;
    uint gx = tid.x - gz * grid_dim;
    float half_g = 0.5 * (float)grid_dim;
    float cell_m = max(pcg_u.origin_cell_seed.z, 0.5);
    float wx_c = pcg_u.origin_cell_seed.x + ((float)gx - half_g + 0.5) * cell_m;
    float wz_c = pcg_u.origin_cell_seed.y + ((float)gz - half_g + 0.5) * cell_m;

    int ix = (int)floor(wx_c / cell_m);
    int iz = (int)floor(wz_c / cell_m);
    uint seed_lo = pcg_u.grid_counts.z;
    uint seed_hi = pcg_u.grid_counts.w;
    uint rng = pcg_hash((asuint(ix) * 73856093u) ^ (asuint(iz) * 19349663u) ^ seed_lo ^ (seed_hi * 83492791u) ^ 0x9E3779B9u);

    float jx = (rand01(rng) - 0.5) * 0.84 * cell_m;
    float jz = (rand01(rng) - 0.5) * 0.84 * cell_m;
    float wx = wx_c + jx;
    float wz = wz_c + jz;

    float density_01 = clamp(pcg_u.biome_water_density.z, 0.0, 1.0);
    float roll_d = rand01(rng);
    float camp_r2 = wx * wx + wz * wz;

    bool culled = ((pcg_u.mesh_ids.w & 2u) != 0u)
        || (roll_d > density_01)
        || (abs(wx) > PCG_BASIN_HALF_M)
        || (abs(wz) > PCG_BASIN_HALF_M)
        || (camp_r2 < (PCG_CAMP_CLEAR_R_M * PCG_CAMP_CLEAR_R_M));

    if (!culled) {
        uint biome_id = min((uint)round(max(pcg_u.biome_water_density.x, 0.0)), PCG_BIOME_OBSIDIAN_CATACOMBS);
        float water_y = pcg_u.biome_water_density.y;
        float max_slope_ny = clamp(pcg_u.biome_water_density.w, 0.0, 1.0);

        float wy = pcg_terrain_height(biome_id, seed_lo, seed_hi, wx, wz);
        float3 n = pcg_terrain_normal(biome_id, seed_lo, seed_hi, wx, wz);
        float min_ground_y = (biome_id == PCG_BIOME_SUNKEN_MIRE) ? (water_y - 0.14) : (water_y + 0.02);

        if (n.y >= max_slope_ny && wy >= min_ground_y) {
            float yaw = rand01(rng) * PCG_TWO_PI;
            float kind_r = rand01(rng);
            float sz_r = rand01(rng);
            float sy_r = rand01(rng);
            float tint_r = rand01(rng);

            uint reeds_id = pcg_u.mesh_ids.x;
            uint boulder_id = pcg_u.mesh_ids.y;
            uint pillar_id = pcg_u.mesh_ids.z;

            uint mesh_id = reeds_id;
            float3 scale_v = float3(1.0, 1.0, 1.0);
            float y_off = -0.04;
            float3 alb = float3(0.10, 0.14, 0.07);
            float rough = 0.84;
            float metal = 0.0;

            if (biome_id == PCG_BIOME_OBSIDIAN_CATACOMBS) {
                // Dark fantasy subterranean scatter: obsidian rubble & weathered crypt pillars (no green reeds!)
                if (kind_r < 0.72) {
                    mesh_id = boulder_id;
                    float s_xz = 0.55 + sz_r * 0.72;
                    float s_y = s_xz * (0.62 + sy_r * 0.42);
                    scale_v = float3(s_xz, s_y, s_xz * (0.85 + tint_r * 0.30));
                    y_off = -0.14 * s_y;
                    alb = lerp(float3(0.032, 0.028, 0.044), float3(0.068, 0.056, 0.088), tint_r);
                    rough = 0.38;
                    metal = 0.16;
                } else {
                    mesh_id = pillar_id;
                    float s_xz = 0.56 + sz_r * 0.34;
                    float s_y = 0.65 + sy_r * 0.72;
                    scale_v = float3(s_xz, s_y, s_xz);
                    y_off = -0.10;
                    alb = lerp(float3(0.042, 0.038, 0.058), float3(0.082, 0.070, 0.105), tint_r);
                    rough = 0.46;
                    metal = 0.12;
                }
            } else if (biome_id == PCG_BIOME_SUNKEN_MIRE) {
                if (kind_r < 0.64) {
                    mesh_id = reeds_id;
                    float s_xz = 0.78 + sz_r * 0.62;
                    float s_y = 0.72 + sy_r * 0.68;
                    scale_v = float3(s_xz, s_y, s_xz);
                    y_off = -0.05;
                    alb = lerp(float3(0.042, 0.092, 0.062), float3(0.078, 0.118, 0.074), tint_r);
                    rough = 0.78;
                } else if (kind_r < 0.88) {
                    mesh_id = boulder_id;
                    float s_xz = 0.58 + sz_r * 0.78;
                    float s_y = s_xz * (0.60 + sy_r * 0.38);
                    scale_v = float3(s_xz, s_y, s_xz * (0.86 + tint_r * 0.28));
                    y_off = -0.16 * s_y;
                    alb = lerp(float3(0.062, 0.074, 0.072), float3(0.102, 0.112, 0.104), tint_r);
                    rough = 0.66;
                } else {
                    mesh_id = pillar_id;
                    float s_xz = 0.54 + sz_r * 0.32;
                    float s_y = 0.62 + sy_r * 0.66;
                    scale_v = float3(s_xz, s_y, s_xz);
                    y_off = -0.12;
                    alb = lerp(float3(0.078, 0.092, 0.088), float3(0.122, 0.132, 0.126), tint_r);
                    rough = 0.74;
                }
            } else {
                // Ashen Highlands: dry sage/golden reeds, slate boulders, occasional ruined shrine pillars
                if (kind_r < 0.56) {
                    mesh_id = reeds_id;
                    float s_xz = 0.75 + sz_r * 0.65;
                    float s_y = 0.70 + sy_r * 0.62;
                    scale_v = float3(s_xz, s_y, s_xz);
                    y_off = -0.04;
                    alb = lerp(float3(0.076, 0.112, 0.052), float3(0.138, 0.116, 0.064), tint_r);
                    rough = 0.82;
                } else if (kind_r < 0.88) {
                    mesh_id = boulder_id;
                    float s_xz = 0.52 + sz_r * 0.76;
                    float s_y = s_xz * (0.64 + sy_r * 0.38);
                    scale_v = float3(s_xz, s_y, s_xz * (0.85 + tint_r * 0.30));
                    y_off = -0.14 * s_y;
                    alb = lerp(float3(0.105, 0.110, 0.124), float3(0.165, 0.162, 0.172), tint_r);
                    rough = 0.78;
                } else {
                    mesh_id = pillar_id;
                    float s_xz = 0.55 + sz_r * 0.35;
                    float s_y = 0.68 + sy_r * 0.75;
                    scale_v = float3(s_xz, s_y, s_xz);
                    y_off = -0.10;
                    alb = lerp(float3(0.115, 0.124, 0.138), float3(0.168, 0.172, 0.184), tint_r);
                    rough = 0.80;
                }
            }

            // Unskinned tag12 in `[3000..3575]` (`< 4096` -> `bone_offset` slot 0 = static, zero skin scratch!)
            float tag_f = (float)(3000u + (tid.x & 0x3FFu));
            out_inst.pos_yaw = float4(wx, wy + y_off, wz, yaw);
            out_inst.scale_mesh = float4(scale_v.x, scale_v.y, scale_v.z, (float)mesh_id);
            out_inst.albedo_rough = float4(alb.x, alb.y, alb.z, rough);
            out_inst.metal_emit_flash = float4(metal, 0.0, 0.0, tag_f);

            // Stationary cover -> identical previous pose so TSR motion vectors stay zero-ghost.
            out_prev.prev_pos_yaw = out_inst.pos_yaw;
            out_prev.prev_scale_pad = out_inst.scale_mesh;

            counters_rw[W10_PCG_COUNTER_SLOT].add(1u);
        }
    }

    instances_rw[slot] = out_inst;
    prev_instances_rw[slot] = out_prev;
}
