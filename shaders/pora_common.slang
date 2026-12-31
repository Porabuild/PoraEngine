// Pora Engine — Shared Single-Source Khronos Slang ABI Structs & Math (`shaders/pora_common.slang`)
// Byte-aligned 1:1 with Blood `@repr(C, nopad) @derive(abi.C, abi.Metal, abi.Wgsl, abi.Hlsl)` PODs
// in `packages/pora_rhi/rhi.blood` and `packages/pora_geometry/mega_geometry.blood`.

#ifndef PORA_COMMON_SLANG
#define PORA_COMMON_SLANG

struct FrameUniforms {
    float4 vp_col0;
    float4 vp_col1;
    float4 vp_col2;
    float4 vp_col3;
    float4 sun_vp_col0;
    float4 sun_vp_col1;
    float4 sun_vp_col2;
    float4 sun_vp_col3;
    float4 camera_pos_time;
    float4 sun_dir_intensity;
    float4 sun_color_ambient;
    float4 sky_zenith_fog;
    float4 sky_horizon_exp;
    float4 ground_color_mode;
    float4 viewport_counts;
    float4 player_pos_aura;
    float4 post_params;
    float4 gi_vsm_params;
    float4 svt_params;
    float4 reserved0;
    float4 prev_vp_col0;
    float4 prev_vp_col1;
    float4 prev_vp_col2;
    float4 prev_vp_col3;
    float4 jitter_prev_jitter;
};

struct DrawInstance {
    float4 pos_yaw;
    float4 scale_mesh;
    float4 albedo_rough;
    float4 metal_emit_flash;
};

struct PointLightGpu {
    float4 pos_radius;
    float4 color_intensity;
};

// `ArenaGame.order_lights` puts the lights that reach the view first, so a pass that evaluates the first N drops only the
// least important ones. Never skip through the list: a skipped light goes dark and its neighbour has to be faked brighter.
static const uint SHADED_LIGHTS_MAX = 48u;
static const uint SHADED_LIGHTS_ESPORTS = 12u;
static const uint REFLECTED_LIGHTS_MAX = 8u;

float light_radius(PointLightGpu l) { return abs(l.pos_radius.w); }
// A light with a negative radius also cracks the ground under it open (`PointLightGpu.cracks_ground`).
bool light_cracks_ground(PointLightGpu l) { return l.pos_radius.w < 0.0; }

struct VertexGpu {
    float4 pos_u;
    float4 norm_v;
};

struct MeshDescriptorGpu {
    uint first_vertex;
    uint vertex_count;
    uint first_index;
    uint index_count;
    uint first_cluster;
    uint cluster_count;
    uint material_flags;
    uint pad0;
};

struct MeshletClusterGpu {
    float4 bound_sphere;      // (cx, cy, cz, radius_m)
    float4 cone_axis_cutoff;  // (ax, ay, az, cone_cutoff)
    float4 lod_parent_sphere; // (pcx, pcy, pcz, parent_error_m)
    float4 index_lod_err;     // (first_index, index_count, packed_lod_parent_r, self_error_m)
};

struct IndirectClusterCmd {
    uint cluster_id;
    uint instance_id;
    uint first_index;
    uint index_count;
};

struct LightReservoirGpu {
    uint light_id;
    uint sample_count;
    float weight_sum;
    float target_pdf;
    float final_weight;
    float hit_x;
    float hit_y;
    float hit_z;
};

struct ParticleGpu {
    float4 pos_age;    // (world_x, world_y, world_z, age_s)
    float4 vel_life;   // (vel_x, vel_y, vel_z, lifetime_s)
    float4 color_size; // (linear_r, linear_g, linear_b, packed_size_kind)
};

struct ParticleEmitterGpu {
    float4 pos_radius;    // (world_x, world_y, world_z, spawn_radius_m)
    float4 rate_kind_vel; // (spawn_rate_hz, kind_f32, init_speed_mps, spread_rad)
};

// Wave 6 GPU Skinning & Software/Hardware RT PODs (exact 1:1 with Blood `@repr(C, nopad)`)
struct SkinWeightGpu {
    uint j0;
    uint j1;
    uint j2;
    uint j3;
    float4 weights;
};

struct BoneMatGpu {
    float4 row0;
    float4 row1;
    float4 row2;
};

struct DualQuatGpu {
    float4 real;
    float4 dual;
};

struct SdfOccluderGpu {
    float4 center_radius;     // (world_cx, world_cy, world_cz, bound_radius_m)
    float4 half_extents_kind; // (hx, hy, hz, kind + mat_hint)
};

// Wave 8 Nanite-Class Visibility Buffer + NB-SVT + TSR PODs (exact 1:1 with Blood `@repr(C, nopad)`)
struct NaniteClusterGpu {
    float4 cull_sphere;       // (cx, cy, cz, cull_radius_m)
    float4 cone_axis_cutoff;  // (ax, ay, az, backface_cone_cutoff)
    float4 lod_sphere_err;    // (lod_cx, lod_cy, lod_cz, self_error_m)
    float4 parent_sphere_err; // (parent_cx, parent_cy, parent_cz, parent_error_m)
    uint first_vertex;
    uint first_tri;
    uint counts_lod_page;     // tri_count[7:0] | vert_count[15:8] | lod[19:16] | page_id[31:20]
    uint radii_f16_packed;    // lod_r_f16[15:0] | parent_r_f16[31:16]
    uint group_id;
    uint material_slot_tag;
    uint mesh_id;
    uint cluster_flags;
};

struct NaniteDrawTaskGpu {
    uint instance_id;
    uint cluster_id;
    uint vis_slot_id;
    uint flags_lod_mesh;
};

struct NanitePrevInstanceGpu {
    float4 prev_pos_yaw;
    float4 prev_scale_pad;
};

struct NbSvtBlockGpu {
    uint albedo_ep0_ep1;
    uint weights_2bpp;
    uint normal_ep_i8x4;
    uint pbr_mlp_meta;
};

struct NbSvtWeightsGpu {
    float4 layer0_scale;
    float4 layer0_bias;
    float4 moss_tint_rough;
    float4 wear_tint_rough;
};

static const uint PORA_FLAG_MEGA_GEOM           = 1u;
static const uint PORA_FLAG_VSM                 = 2u;
static const uint PORA_FLAG_RESTIR              = 4u;
static const uint PORA_FLAG_RC_GI_AO            = 8u;
static const uint PORA_FLAG_HDR_POST            = 16u;
static const uint PORA_FLAG_SVT_ATLAS           = 32u;
static const uint PORA_FLAG_SVT_NORMAL          = 64u;
static const uint PORA_FLAG_GPU_PARTICLES       = 128u;
static const uint PORA_FLAG_SSR                 = 256u;
static const uint PORA_FLAG_CLUSTER_INDIRECT    = 512u;
static const uint PORA_FLAG_GPU_SKINNING        = 1024u;
static const uint PORA_FLAG_RT_SHADOWS_REFL     = 2048u;
static const uint PORA_FLAG_HW_RT_ACTIVE        = 4096u;
static const uint PORA_FLAG_COMPETITIVE_ESPORTS = 8192u;
static const uint PORA_FLAG_NANITE_VISBUF       = 16384u;
static const uint PORA_FLAG_NB_SVT              = 32768u;
static const uint PORA_FLAG_TSR_MOTION          = 65536u;
static const uint PORA_FLAG_GPU_PCG             = 131072u;
static const uint PORA_FLAG_WAVE5_ALL           = 1023u;
static const uint PORA_FLAG_WAVE6_SW_ALL        = 4095u;
static const uint PORA_FLAG_WAVE6_HW_ALL        = 8191u;
static const uint PORA_FLAG_WAVE8_SW_ALL        = 118783u;
static const uint PORA_FLAG_WAVE8_HW_ALL        = 122879u;
static const uint PORA_FLAG_WAVE10_SW_ALL       = 249855u;
static const uint PORA_FLAG_WAVE10_HW_ALL       = 253951u;
static const uint W10_PCG_GRID_DIM              = 24u;
static const uint W10_PCG_MAX_INSTANCES         = 576u;
static const uint W10_PCG_COUNTER_SLOT          = 144u;

static const uint MAX_NANITE_VIS_CLUSTERS       = 16384u;
static const uint MAX_NANITE_VERTS_PER_CLUSTER  = 64u;
static const uint MAX_NANITE_TRIS_PER_CLUSTER   = 124u;
static const uint MAX_NB_SVT_MATERIALS          = 16u;
static const uint NANITE_CLUSTER_LEAF           = 1u;
static const uint NANITE_CLUSTER_ROOT           = 2u;
static const uint NANITE_CLUSTER_SKINNED        = 4u;
static const uint NANITE_CLUSTER_DOUBLE_SIDED   = 8u;
static const uint NANITE_VIS_SW_BIT             = 0x80000000u;

// Wave 9 Frozen 27 Organic Mesh IDs, 16 NB-SVT Material Slots & Shading-Model Bit Flags (0 extra storage buffers!).
static const uint W9_MESH_ID_TERRAIN_HIGHLANDS_CORE    = 0u;
static const uint W9_MESH_ID_TERRAIN_HIGHLANDS_OUTER   = 1u;
static const uint W9_MESH_ID_TERRAIN_MIRE_CORE         = 2u;
static const uint W9_MESH_ID_WATER_SURFACE_PLANE       = 3u;
static const uint W9_MESH_ID_HERO_BODY                 = 4u;
static const uint W9_MESH_ID_HERO_CAPE_XPBD            = 5u;
static const uint W9_MESH_ID_WEAPON_GREATSWORD         = 6u;
static const uint W9_MESH_ID_WEAPON_TWIN_DAGGERS       = 7u;
static const uint W9_MESH_ID_WEAPON_ARCANE_STAFF       = 8u;
static const uint W9_MESH_ID_WEAPON_WAR_HAMMER         = 9u;
static const uint W9_MESH_ID_HERO_ARMOR_HEAVY_OVERLAY  = 10u;
static const uint W9_MESH_ID_HERO_AURA_RUNE_RING       = 11u;
static const uint W9_MESH_ID_ENEMY_ASH_STALKER         = 12u;
static const uint W9_MESH_ID_ENEMY_DREAD_RAVAGER       = 13u;
static const uint W9_MESH_ID_BOSS_BRIMSTONE_COLOSSUS   = 14u;
static const uint W9_MESH_ID_ENEMY_MIRE_WRAITH         = 15u;
static const uint W9_MESH_ID_CLIFF_CRAG_LARGE          = 16u;
static const uint W9_MESH_ID_BOULDER_CLUSTER           = 17u;
static const uint W9_MESH_ID_GNARLED_PINE_TREE         = 18u;
static const uint W9_MESH_ID_SWAMP_CYPRESS_TREE        = 19u;
static const uint W9_MESH_ID_SWAYING_GRASS_REEDS       = 20u;
static const uint W9_MESH_ID_ERODED_AQUEDUCT_ARCH      = 21u;
static const uint W9_MESH_ID_RUINED_SHRINE_PILLAR      = 22u;
static const uint W9_MESH_ID_CAMPFIRE_HEARTH           = 23u;
static const uint W9_MESH_ID_BIOLUM_MONOLITH           = 24u;
static const uint W9_MESH_ID_LOOT_DROP_RELIC           = 25u;
static const uint W9_MESH_ID_PROJECTILE_SPELL_ORB      = 26u;
static const uint W9_MESH_ASSET_COUNT                  = 27u;

static const uint NB_MAT_HIGHLAND_GRASS                = 0u;
static const uint NB_MAT_CLIFF_ROCK                    = 1u;
static const uint NB_MAT_MUDDY_TRAIL                   = 2u;
static const uint NB_MAT_MIRROR_WATER                  = 3u;
static const uint NB_MAT_MOSSY_RUIN_STONE              = 4u;
static const uint NB_MAT_GNARLED_BARK                  = 5u;
static const uint NB_MAT_ORGANIC_FOLIAGE               = 6u;
static const uint NB_MAT_ANISO_STEEL                   = 7u;
static const uint NB_MAT_HERO_PLATE                    = 8u;
static const uint NB_MAT_WOVEN_CLOAK                   = 9u;
static const uint NB_MAT_CREATURE_FLESH                = 10u;
static const uint NB_MAT_VOLCANIC_CRUST                = 11u;
static const uint NB_MAT_BIOLUM_OBSIDIAN               = 12u;
static const uint NB_MAT_CAMPFIRE_EMBER                = 13u;
static const uint NB_MAT_RUNIC_ALLOY                   = 14u;
static const uint NB_MAT_SPELL_VFX                     = 15u;

static const uint MAT_SHADE_TERRAIN_TRIPLANAR          = 1u;
static const uint MAT_SHADE_SSS_ORGANIC                = 2u;
static const uint MAT_SHADE_ANISO_STEEL                = 4u;
static const uint MAT_SHADE_CLEARCOAT_RAIN             = 8u;
static const uint MAT_SHADE_WATER_MIRROR               = 16u;
static const uint MAT_SHADE_LOOT_BEAM                  = 32u;

static const uint WEAPON_KIND_GREATSWORD               = 0u;
static const uint WEAPON_KIND_TWIN_DAGGERS             = 1u;
static const uint WEAPON_KIND_ARCANE_STAFF             = 2u;
static const uint WEAPON_KIND_WAR_HAMMER               = 3u;

static const uint ACTION_TAG_LOCOMOTION                = 0u;
static const uint ACTION_TAG_DODGE                     = 1u;
static const uint ACTION_TAG_COMBO_1                   = 2u;
static const uint ACTION_TAG_COMBO_2                   = 3u;
static const uint ACTION_TAG_COMBO_3                   = 4u;
static const uint ACTION_TAG_HEAVY_RMB                 = 5u;
static const uint ACTION_TAG_SKILL_DASH                = 6u;
static const uint ACTION_TAG_SKILL_FROST_NOVA          = 7u;
static const uint ACTION_TAG_SKILL_METEOR              = 8u;
static const uint ACTION_TAG_SKILL_WARCRY              = 9u;
static const uint ACTION_TAG_HIT_FLINCH                = 10u;
static const uint ACTION_TAG_REVIVE                    = 11u;
static const uint ACTION_TAG_DEATH                     = 12u;

// Pass N0 (`shaders/nanite_cull.slang`) frozen 64B uniform block (`b1, space0`).
struct NaniteCullParams {
    float4 proj_err_sw_total; // (proj_y, err_thresh_px, sw_px_thresh, total_pairs_f)
    uint4  dims_limits;       // (hiz_w, hiz_h, max_vis_clusters, static_vert_count)
    uint4  counts_flags;      // (instance_count, mesh_count, cluster_count, cull_flags)
    float4 reserved_pad;      // (inst_offset, cl_stride_override, 0.0, 0.0)
};

// Wave 10 Pass N-1 (`shaders/pcg_scatter.slang`) frozen 64B uniform block.
struct PcgScatterParams {
    float4 origin_cell_seed;    // (cam_snap_x, cam_snap_z, cell_size_m, world_seed_lo_f32)
    float4 biome_water_density; // (biome_id_f32, water_level_m, density_01, max_slope_ny)
    uint4  grid_counts;         // (grid_dim, base_inst_count, world_seed_lo, world_seed_hi)
    uint4  mesh_ids;            // (reeds_mesh_id, boulder_mesh_id, pillar_mesh_id, flags)
};

// Pass N2 (`shaders/nanite_shade.slang`) frozen 1040B uniform block (`b1, space0`): 16 x 64B + 16B = 1040B.
struct NbSvtWeightsUbo {
    NbSvtWeightsGpu mats[MAX_NB_SVT_MATERIALS];
    uint4 atlas_dims;         // (blocks_w, blocks_h, weight_count, flags)
};

static const uint RT_MODE_OFF                = 0u;
static const uint RT_MODE_SW_SDF             = 1u;
static const uint RT_MODE_HW_METAL           = 2u;
static const uint RT_MODE_HW_VULKAN          = 3u;
static const uint RT_MODE_HW_DXR             = 4u;

static const uint RT_POLICY_AUTO             = 0u;
static const uint RT_POLICY_FORCE_SW_SDF     = 1u;
static const uint RT_POLICY_FORCE_HW_RT      = 2u;
static const uint RT_POLICY_OFF              = 3u;

static const uint SDF_KIND_BOX               = 0u;
static const uint SDF_KIND_CYLINDER_Y        = 1u;
static const uint SDF_KIND_SPHERE            = 2u;
static const uint SDF_KIND_CAPSULE_Y         = 3u;

static const uint MAX_GPU_PARTICLES          = 4096u;
static const uint MAX_PARTICLE_EMITTERS      = 16u;
static const uint MAX_BONES_PER_SKELETON     = 64u;
static const uint MAX_SKIN_BONES             = 4096u;
static const uint MAX_SDF_OCCLUDERS          = 128u;
static const uint RESTIR_TILE_COLS           = 120u;
static const uint RESTIR_TILE_ROWS           = 68u;
static const float PORA_CONE_CULL_EPS        = 0.06;
static const float PORA_HIZ_CULL_EPS         = 0.0025;

float unpack_godray_strength(float packed) {
    return floor(max(packed, 0.0)) / 256.0;
}

float unpack_sharpen_strength(float packed) {
    return frac(max(packed, 0.0));
}

uint unpack_rt_policy(float packed) {
    uint pol = (uint)floor(max(packed, 0.0));
    return (pol <= RT_POLICY_OFF) ? pol : RT_POLICY_AUTO;
}

float unpack_dt_s(float packed) {
    return frac(max(packed, 0.0));
}

uint unpack_mesh_pool_count(float packed) {
    return ((uint)round(max(packed, 0.0))) & 0xFFu;
}

uint unpack_sdf_occluder_count(float packed) {
    return (((uint)round(max(packed, 0.0))) >> 8u) & 0xFFu;
}

float unpack_rt_refl_strength(float packed) {
    uint rq = (((uint)round(max(packed, 0.0))) >> 16u) & 0xFFu;
    return (rq > 0u) ? ((float)rq / 255.0) : 0.72;
}

// Rotation of an instance: where its own X, Y and Z axes point. `packed` is `metal_emit_flash.w`: below zero it holds a
// tilt instead of a tag, written by `DrawInstance.turned` (same maths as `pora_turn.h`).
struct InstanceTurn {
    float3 x;
    float3 y;
    float3 z;
};

InstanceTurn instance_turn(float yaw, float packed) {
    float s = sin(yaw);
    float c = cos(yaw);
    InstanceTurn t;
    t.x = float3(c, 0.0, -s);
    t.y = float3(0.0, 1.0, 0.0);
    t.z = float3(s, 0.0, c);
    if (packed < 0.0) {
        uint bits = asuint(packed) - 0x80800000u;
        float2 a = (float2(float(bits / 45001u), float(bits % 45001u)) - 22500.0) / 22500.0;
        float len = length(a);
        if (len > 1e-6) {
            float st = sin(len * 3.14159265);
            float ct = cos(len * 3.14159265);
            float k = 1.0 - ct;
            a /= len;
            float3 rx = float3(ct + a.x * a.x * k, a.y * st, a.x * a.y * k);
            float3 ry = float3(-a.y * st, ct, a.x * st);
            float3 rz = float3(a.x * a.y * k, -a.x * st, ct + a.y * a.y * k);
            t.x = rx * c - rz * s;
            t.y = ry;
            t.z = rx * s + rz * c;
        }
    }
    return t;
}

float3 turned(InstanceTurn t, float3 v) { return t.x * v.x + t.y * v.y + t.z * v.z; }

uint unpack_instance_tag12(float packed) {
    return ((uint)round(max(packed, 0.0))) & 0xFFFu;
}

bool unpack_instance_skin_base(float packed, out uint bone_base) {
    uint p = (uint)round(max(packed, 0.0));
    uint slot = (p >> 12u) & 0xFFFu;
    if (slot == 0u) {
        bone_base = 0u;
        return false;
    }
    bone_base = slot - 1u;
    return true;
}

BoneMatGpu dual_quat_to_bone_mat(DualQuatGpu dq) {
    float n2 = dot(dq.real, dq.real);
    BoneMatGpu bm;
    if (n2 < 1e-12) {
        bm.row0 = float4(1.0, 0.0, 0.0, 0.0);
        bm.row1 = float4(0.0, 1.0, 0.0, 0.0);
        bm.row2 = float4(0.0, 0.0, 1.0, 0.0);
        return bm;
    }
    float inv = rsqrt(n2);
    float4 r = dq.real * inv;
    float4 d = dq.dual * inv;
    d -= r * dot(r, d);

    float tx = 2.0 * (r.w * d.x - d.w * r.x + r.y * d.z - r.z * d.y);
    float ty = 2.0 * (r.w * d.y - d.w * r.y + r.z * d.x - r.x * d.z);
    float tz = 2.0 * (r.w * d.z - d.w * r.z + r.x * d.y - r.y * d.x);

    float xx = r.x * r.x, yy = r.y * r.y, zz = r.z * r.z;
    float xy = r.x * r.y, xz = r.x * r.z, yz = r.y * r.z;
    float wx = r.w * r.x, wy = r.w * r.y, wz = r.w * r.z;

    bm.row0 = float4(1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy),       tx);
    bm.row1 = float4(2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),       ty);
    bm.row2 = float4(2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy), tz);
    return bm;
}

// Canonical 4-bone linear-blend skinning helper shared 1:1 by vsm_depth_vs, depth_prepass_vs, and arena_vs!
void apply_skin_4bones(
    float3 local_pos,
    float3 local_norm,
    float4 w,
    BoneMatGpu b0,
    BoneMatGpu b1,
    BoneMatGpu b2,
    BoneMatGpu b3,
    out float3 out_pos,
    out float3 out_norm
) {
    float wsum = w.x + w.y + w.z + w.w;
    if (wsum <= 1e-4) {
        out_pos = local_pos;
        out_norm = local_norm;
        return;
    }
    float4 wn = w / wsum;
    float4 r0 = b0.row0 * wn.x + b1.row0 * wn.y + b2.row0 * wn.z + b3.row0 * wn.w;
    float4 r1 = b0.row1 * wn.x + b1.row1 * wn.y + b2.row1 * wn.z + b3.row1 * wn.w;
    float4 r2 = b0.row2 * wn.x + b1.row2 * wn.y + b2.row2 * wn.z + b3.row2 * wn.w;
    float4 p4 = float4(local_pos, 1.0);
    out_pos = float3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
    float3 sn = float3(dot(r0.xyz, local_norm), dot(r1.xyz, local_norm), dot(r2.xyz, local_norm));
    float sn_len = length(sn);
    out_norm = (sn_len > 1e-5) ? (sn / sn_len) : local_norm;
}

uint unpack_sdf_kind(float packed) {
    return ((uint)floor(max(packed, 0.0))) & 3u;
}

float unpack_sdf_hint(float packed) {
    return frac(max(packed, 0.0));
}

// Deterministic signed distance to a world-space SdfOccluderGpu (box, Y-cylinder, sphere, Y-capsule).
float eval_sdf_occluder(float3 p, SdfOccluderGpu occ) {
    float3 d = p - occ.center_radius.xyz;
    float3 h = max(occ.half_extents_kind.xyz, float3(0.01, 0.01, 0.01));
    uint kind = unpack_sdf_kind(occ.half_extents_kind.w);
    if (kind == SDF_KIND_CYLINDER_Y) {
        float2 q = abs(float2(length(d.xz), d.y)) - float2(h.x, h.y);
        return min(max(q.x, q.y), 0.0) + length(max(q, float2(0.0, 0.0)));
    }
    if (kind == SDF_KIND_SPHERE) {
        return length(d) - h.x;
    }
    if (kind == SDF_KIND_CAPSULE_Y) {
        float seg = max(h.y - h.x, 0.0);
        float3 dc = float3(d.x, d.y - clamp(d.y, -seg, seg), d.z);
        return length(dc) - h.x;
    }
    float3 qb = abs(d) - h;
    return length(max(qb, float3(0.0, 0.0, 0.0))) + min(max(qb.x, max(qb.y, qb.z)), 0.0);
}

uint pcg_hash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float rand01(inout uint seed) {
    seed = pcg_hash(seed);
    return (float)(seed & 0x00FFFFFFu) / 16777216.0;
}

float interleaved_gradient_noise(float2 px, float frame_f) {
    float2 p = px + float2(frame_f * 5.588238, frame_f * 5.588238);
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

float4 mul_cols(float4 c0, float4 c1, float4 c2, float4 c3, float4 v) {
    return c0 * v.x + c1 * v.y + c2 * v.z + c3 * v.w;
}

// Analytical 4x4 matrix inverse from column vectors (exact across Metal/Vulkan/DX12/WebGPU).
void invert_mat4_cols(
    float4 c0, float4 c1, float4 c2, float4 c3,
    out float4 o0, out float4 o1, out float4 o2, out float4 o3
) {
    float a00 = c0.x, a01 = c1.x, a02 = c2.x, a03 = c3.x;
    float a10 = c0.y, a11 = c1.y, a12 = c2.y, a13 = c3.y;
    float a20 = c0.z, a21 = c1.z, a22 = c2.z, a23 = c3.z;
    float a30 = c0.w, a31 = c1.w, a32 = c2.w, a33 = c3.w;

    float b00 = a00 * a11 - a01 * a10;
    float b01 = a00 * a12 - a02 * a10;
    float b02 = a00 * a13 - a03 * a10;
    float b03 = a01 * a12 - a02 * a11;
    float b04 = a01 * a13 - a03 * a11;
    float b05 = a02 * a13 - a03 * a12;
    float b06 = a20 * a31 - a21 * a30;
    float b07 = a20 * a32 - a22 * a30;
    float b08 = a20 * a33 - a23 * a30;
    float b09 = a21 * a32 - a22 * a31;
    float b10 = a21 * a33 - a23 * a31;
    float b11 = a22 * a33 - a23 * a32;

    float det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    float inv_det = (abs(det) > 1e-12) ? (1.0 / det) : 0.0;

    // Columns of inverse matrix:
    o0 = float4(
        ( a11 * b11 - a12 * b10 + a13 * b09) * inv_det,
        (-a10 * b11 + a12 * b08 - a13 * b07) * inv_det,
        ( a10 * b10 - a11 * b08 + a13 * b06) * inv_det,
        (-a10 * b09 + a11 * b07 - a12 * b06) * inv_det
    );
    o1 = float4(
        (-a01 * b11 + a02 * b10 - a03 * b09) * inv_det,
        ( a00 * b11 - a02 * b08 + a03 * b07) * inv_det,
        (-a00 * b10 + a01 * b08 - a03 * b06) * inv_det,
        ( a00 * b09 - a01 * b07 + a02 * b06) * inv_det
    );
    o2 = float4(
        ( a31 * b05 - a32 * b04 + a33 * b03) * inv_det,
        (-a30 * b05 + a32 * b02 - a33 * b01) * inv_det,
        ( a30 * b04 - a31 * b02 + a33 * b00) * inv_det,
        (-a30 * b03 + a31 * b01 - a32 * b00) * inv_det
    );
    o3 = float4(
        (-a21 * b05 + a22 * b04 - a23 * b03) * inv_det,
        ( a20 * b05 - a22 * b02 + a23 * b01) * inv_det,
        (-a20 * b04 + a21 * b02 - a23 * b00) * inv_det,
        ( a20 * b03 - a21 * b01 + a22 * b00) * inv_det
    );
}

float3 reconstruct_world_pos(
    float2 uv,
    float depth01,
    float4 ivp0, float4 ivp1, float4 ivp2, float4 ivp3
) {
    float ndc_x = uv.x * 2.0 - 1.0;
    float ndc_y = 1.0 - uv.y * 2.0;
    float4 wh = mul_cols(ivp0, ivp1, ivp2, ivp3, float4(ndc_x, ndc_y, depth01, 1.0));
    float inv_w = (abs(wh.w) > 1e-6) ? (1.0 / wh.w) : 1.0;
    return wh.xyz * inv_w;
}

float3 linear_to_srgb(float3 c) {
    float3 cl = max(c, float3(0.0, 0.0, 0.0));
    float3 lo = cl * 12.92;
    float3 hi = 1.055 * pow(cl, float3(1.0 / 2.4, 1.0 / 2.4, 1.0 / 2.4)) - 0.055;
    return float3(
        cl.x <= 0.0031308 ? lo.x : hi.x,
        cl.y <= 0.0031308 ? lo.y : hi.y,
        cl.z <= 0.0031308 ? lo.z : hi.z
    );
}

// Troy Sobotka AgX Filmic Tonemapping (Blender 4.0 / Benjamin Wrensch 6th-order polynomial)
// Explicit dot-product inset/outset matrices guarantee zero row/col transpose drift across all 4 targets.
float3 agx_inset(float3 v) {
    return float3(
        0.842479062253094  * v.x + 0.0784335999999992 * v.y + 0.0792237451477643 * v.z,
        0.0423282422610123 * v.x + 0.878468636469772  * v.y + 0.0791661274605434 * v.z,
        0.0423756549057051 * v.x + 0.0784336          * v.y + 0.879142973793104  * v.z
    );
}

float3 agx_outset(float3 v) {
    return float3(
         1.19687900512017  * v.x - 0.0980208811401368 * v.y - 0.0990297440797205 * v.z,
        -0.0528968517574562 * v.x + 1.15190312990417   * v.y - 0.0989611768448433 * v.z,
        -0.0529716355144438 * v.x - 0.0980434501171241 * v.y + 1.15107367264116   * v.z
    );
}

float3 agx_default_contrast(float3 x) {
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return  15.5     * x4 * x2
          - 40.14    * x4 * x
          + 31.96    * x4
          - 6.868    * x2 * x
          + 0.4298   * x2
          + 0.1191   * x
          - 0.00232;
}

// Outputs display-encoded sRGB [0, 1] directly (AgX polynomial includes display OETF).
float3 agx_tonemap_srgb(float3 hdr_linear) {
    float3 val = max(hdr_linear, float3(1e-6, 1e-6, 1e-6));
    val = agx_inset(val);
    val = clamp(log2(max(val, float3(1e-6, 1e-6, 1e-6))), -12.47393, 4.026069);
    val = (val - (-12.47393)) / (4.026069 - (-12.47393));
    val = agx_default_contrast(val);
    val = saturate(agx_outset(val));
    // Authentic Blender AgX Punchy look (crisp contrast + rich saturation computed AFTER contrast power!)
    val = pow(max(val, float3(0.0, 0.0, 0.0)), float3(1.28, 1.28, 1.28));
    float luma = dot(val, float3(0.2126, 0.7152, 0.0722));
    val = lerp(float3(luma, luma, luma), val, 1.22);
    return saturate(val);
}

// The noise repeats after so many cells, which lets `scene_traced.slang` bake it into a picture
static const float NOISE_CELLS = 16.0;

// Random numbers of the four corners at height `z` of a cell: `sum` and `product` of the numbers of x and y there
float4 body_corners(float4 sum, float4 product, float z) {
    float4 d = product + z * sum + 33.33 * (sum + z);
    return frac((sum + 2.0 * d) * (z + d));
}

// Smooth random height (w) and its slope (xyz)
float4 body_noise_exact(float3 p) {
    float3 i = floor(p);
    float3 f = p - i;
    float3 s = f * f * (3.0 - 2.0 * f);
    float3 ds = 6.0 * f * (1.0 - f);
    const float3 step = float3(0.1031, 0.1130, 0.0973);
    i -= NOISE_CELLS * floor(i / NOISE_CELLS);
    float3 j = i + 1.0;
    j -= NOISE_CELLS * floor(j / NOISE_CELLS);
    float3 q0 = frac(i * step), q1 = frac(j * step);
    float4 x = float4(q0.x, q1.x, q0.x, q1.x), y = float4(q0.y, q0.y, q1.y, q1.y), sum = x + y, product = x * y;
    float4 low = body_corners(sum, product, q0.z), high = body_corners(sum, product, q1.z);
    float a = low.x, b = low.y, c = low.z, d = low.w, e = high.x, g = high.y, h = high.z, k = high.w;
    float k1 = b - a, k2 = c - a, k3 = e - a, k4 = a - b - c + d, k5 = a - c - e + h, k6 = a - b - e + g, k7 = -a + b + c - d + e - g - h + k;
    return float4(
        ds * float3(k1 + k4 * s.y + k6 * s.z + k7 * s.y * s.z, k2 + k5 * s.z + k4 * s.x + k7 * s.z * s.x, k3 + k6 * s.x + k5 * s.y + k7 * s.x * s.y),
        a + k1 * s.x + k2 * s.y + k3 * s.z + k4 * s.x * s.y + k5 * s.y * s.z + k6 * s.z * s.x + k7 * s.x * s.y * s.z);
}

// One look at a picture of it costs a fraction of working it out, where the programs that define this bind one
#ifdef PORA_BAKED_NOISE
static const float NOISE_BAKED = 64.0;
// Slopes are steeper than 1 and the picture holds numbers up to 1
static const float NOISE_STEEPEST = 2.0;
[[vk::binding(35, 0)]] Texture3D<float4> noise_picture : register(t35, space0);
[[vk::binding(5, 0)]] SamplerState noise_sampler : register(s5, space0);
float4 body_noise(float3 p) {
    float4 n = noise_picture.SampleLevel(noise_sampler, p / NOISE_CELLS + 0.5 / NOISE_BAKED, 0.0);
    return float4(n.xyz * NOISE_STEEPEST, n.w);
}
#else
float4 body_noise(float3 p) { return body_noise_exact(p); }
#endif

// Games made with `pora new` ask for this in bit 3 of the quality policy: a surface in full light keeps the color
// that the game gave it. AgX trades that for a film look.
// A point of a figure made with `pora_actor.Figure`: its two spare values hold a color of 3 x 8 bits, stored as square
// roots, and roughness 6 bits, metal 4, light in hollows 6, surface kind 4, glow 4.
struct PaintedVertex {
    float3 color;
    float roughness;
    float metal;
    float open;
    float kind;
    float glow;
};

PaintedVertex painted_vertex(float color_bits, float surface_bits) {
    uint c = (uint)round(max(color_bits, 0.0));
    uint s = (uint)round(max(surface_bits, 0.0));
    PaintedVertex p;
    float3 root = float3((float)((c >> 16u) & 255u), (float)((c >> 8u) & 255u), (float)(c & 255u)) / 255.0;
    p.color = root * root;
    p.roughness = (float)((s >> 18u) & 63u) / 63.0;
    p.metal = (float)((s >> 14u) & 15u) / 15.0;
    p.open = (float)((s >> 8u) & 63u) / 63.0;
    p.kind = (float)((s >> 4u) & 15u);
    p.glow = (float)(s & 15u) / 15.0;
    return p;
}

bool wants_true_color(float quality_policy) {
    return (((uint)max(quality_policy, 0.0)) & 8u) != 0u;
}

// Metres along the view from the value in the depth buffer; in a side view only differences count.
float view_distance(float4 c0, float4 c1, float4 c2, float4 c3, float depth) {
    float slope = length(float3(c0.z, c1.z, c2.z));
    if (length(float3(c0.w, c1.w, c2.w)) < 0.5) return depth / max(slope, 1e-6);
    return (c3.z - slope * c3.w) / min(depth - slope, -1e-7);
}

float3 srgb_to_linear(float3 c) {
    return lerp(c / 12.92, pow(max((c + 0.055) / 1.055, float3(0.0, 0.0, 0.0)), float3(2.4, 2.4, 2.4)), step(float3(0.04045, 0.04045, 0.04045), c));
}

// Shadows of lamps, below the sun's in the same picture. The numbers are those of `packages/pora_game/lamps.blood`.
static const uint SHADOW_LAMPS = 4u;
static const int LAMP_TILE_PX = 512;
static const int SUN_SHADOW_PX = 2048;
static const float LAMP_NEAR = 0.05;
// A little less than the whole tile, so a soft edge finds its neighbours
static const float LAMP_ZOOM = 0.975;

struct LampView {
    float2 across;
    float ahead;
};

// `d` from the lamp, seen through side +X, -X, +Y, -Y, +Z or -Z of a cube
LampView lamp_view(float3 d, uint side) {
    LampView v;
    float3 turned_d = (side < 2u) ? d : ((side < 4u) ? d.yzx : d.zxy);
    v.across = turned_d.yz;
    v.ahead = ((side & 1u) == 0u) ? turned_d.x : -turned_d.x;
    return v;
}

float lamp_depth(float ahead, float radius) {
    float far = max(radius, 0.1);
    return far * (ahead - LAMP_NEAR) / ((far - LAMP_NEAR) * ((abs(ahead) > 1e-6) ? ahead : 1e-6));
}

// Back from `lamp_depth` to metres, and from a place in a tile to the direction with length 1 along the side
float lamp_ahead(float z, float radius) {
    float far = max(radius, 0.1);
    return far * LAMP_NEAR / max(far - z * (far - LAMP_NEAR), 1e-6);
}

float3 lamp_ray(float2 across, uint side) {
    float ahead = ((side & 1u) == 0u) ? 1.0 : -1.0;
    return (side < 2u) ? float3(ahead, across.x, across.y) : ((side < 4u) ? float3(across.y, ahead, across.x) : float3(across.x, across.y, ahead));
}

// A direction in one whole number below 1024, exact in a half float
float pack_side(float3 n) {
    float3 m = n / (abs(n.x) + abs(n.y) + abs(n.z));
    float2 e = (m.z >= 0.0) ? m.xy : (1.0 - abs(m.yx)) * float2((m.x >= 0.0) ? 1.0 : -1.0, (m.y >= 0.0) ? 1.0 : -1.0);
    float2 s = round(saturate(e * 0.5 + 0.5) * 31.0);
    return s.x * 32.0 + s.y;
}

float3 unpack_side(float v) {
    float x = floor(v / 32.0);
    float2 e = float2(x, v - x * 32.0) / 31.0 * 2.0 - 1.0;
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-n.z);
    n.x += (n.x >= 0.0) ? -t : t;
    n.y += (n.y >= 0.0) ? -t : t;
    return normalize(n);
}

// A color in two numbers of 16 bits: the sum of its parts, and 45 steps of red and blue in it, exact in a half float.
// The rounding differs between the pixels `at` of a 4x4 pattern, so that their mean has no steps.
float2 pack_bounce(float3 c, uint2 at) {
    uint cell = (at.x & 3u) + (at.y & 3u) * 4u;
    float up = ((float)((cell * 7u + (at.y & 3u) * 2u) & 15u) + 0.5) / 16.0;
    float all = c.x + c.y + c.z;
    if (all <= 1e-5) return float2(0.0, 0.0);
    return float2(all, floor(c.x / all * 43.999 + up) * 45.0 + floor(c.z / all * 43.999 + 1.0 - up));
}

float3 unpack_bounce(float2 v) {
    float red = floor(v.y / 45.0);
    float blue = v.y - red * 45.0;
    return float3(red, max(44.0 - red - blue, 0.0), blue) * (v.x / 44.0);
}

// Follows the Khronos PBR Neutral tone mapper: colors below 0.76 stay as they are and brighter ones roll off to
// white. Its toe is left out, because it makes up for a reflection that the flat lighting does not add.
float3 true_color_srgb(float3 hdr_linear) {
    float3 c = max(hdr_linear, float3(0.0, 0.0, 0.0));
    float peak = max(c.x, max(c.y, c.z));
    const float start = 0.76;
    if (peak > start) {
        float d = 1.0 - start;
        float new_peak = 1.0 - d * d / (peak + d - start);
        c *= new_peak / peak;
        float g = 1.0 - 1.0 / (0.15 * (peak - new_peak) + 1.0);
        c = lerp(c, float3(new_peak, new_peak, new_peak), g);
    }
    return linear_to_srgb(saturate(c));
}

// =============================================================================
// Wave 8 Portable Helpers (SPIR-V caps=[1], Zero f16/u64 Extensions Required!)
// =============================================================================

// Pure-bitwise IEEE-754 binary16 -> float32 decoder (matches Blood `unpack_f16_u16` 1:1).
float unpack_f16_bits(uint h_in) {
    uint h = h_in & 0xFFFFu;
    uint sign = (h & 0x8000u) << 16u;
    uint exp = (h >> 10u) & 0x1Fu;
    uint mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return asfloat(sign);
        uint e = 113u;
        uint m = mant;
        [unroll]
        for (uint k = 0u; k < 10u; k++) {
            if ((m & 0x0400u) != 0u) break;
            m <<= 1u;
            e -= 1u;
        }
        return asfloat(sign | (e << 23u) | ((m & 0x03FFu) << 13u));
    }
    if (exp == 31u) {
        return asfloat(sign | 0x7F800000u | (mant << 13u));
    }
    return asfloat(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

// Packs `(vis_slot_id [0..16383], tri_id [0..123])` into a non-zero 32-bit Visibility Buffer word (`0` = sky).
uint pack_nanite_vis_word(uint vis_slot_id, uint tri_id) {
    return ((vis_slot_id + 1u) << 7u) | (tri_id & 0x7Fu);
}

// Packs a SW-rasterized Visibility Buffer word with bit 31 (`NANITE_VIS_SW_BIT`) set for Mode 12 (`nanite_rast`).
uint pack_nanite_vis_word_sw(uint vis_slot_id, uint tri_id) {
    return NANITE_VIS_SW_BIT | pack_nanite_vis_word(vis_slot_id, tri_id);
}

bool is_nanite_vis_sw(uint vis_word) {
    return (vis_word & NANITE_VIS_SW_BIT) != 0u;
}

// Unpacks `vis_slot_id` and `tri_id`, safely masking off bit 31 (`NANITE_VIS_SW_BIT`) so SW pixels never OOB!
bool unpack_nanite_vis_word(uint vis_word, out uint vis_slot_id, out uint tri_id) {
    uint w = vis_word & 0x7FFFFFFFu;
    if (w == 0u) {
        vis_slot_id = 0u;
        tri_id = 0u;
        return false;
    }
    vis_slot_id = (w >> 7u) - 1u;
    tri_id = w & 0x7Fu;
    return true;
}

// Unpacks 3 cluster-local vertex indices (`0..63`) from one `nanite_packed_tris[]` word.
uint3 unpack_nanite_tri(uint packed_tri) {
    return uint3(packed_tri & 0x3Fu, (packed_tri >> 6u) & 0x3Fu, (packed_tri >> 12u) & 0x3Fu);
}

float3 unpack_rgb565_f3(uint c) {
    return float3(
        (float)((c >> 11u) & 0x1Fu) / 31.0,
        (float)((c >> 5u) & 0x3Fu) / 63.0,
        (float)(c & 0x1Fu) / 31.0
    );
}

float unpack_snorm8_byte(uint b) {
    uint u = b & 0xFFu;
    int s = (u >= 128u) ? ((int)u - 256) : (int)u;
    return clamp((float)s / 127.0, -1.0, 1.0);
}

// Unpacks Wave 9 `MAT_SHADE_*` bitmask (`0..63`) from `NbSvtWeightsGpu.layer0_bias.w`.
uint unpack_nb_shade_flags(float packed_w) {
    return (packed_w < 0.5) ? 0u : (((uint)floor(packed_w)) & 0x3Fu);
}

// Unpacks micro-MLP `bias_w` (`[-0.18, +0.18]`) from `NbSvtWeightsGpu.layer0_bias.w` (bit-exact 0.0 for Wave 8).
float unpack_nb_bias_w(float packed_w) {
    return (packed_w < 0.5)
        ? clamp(packed_w, -0.18, 0.18)
        : clamp((packed_w - floor(packed_w)) - 0.25, -0.18, 0.18);
}

// Open MIT 8:1 Neural-Block SVT (`NB-SVT`) On-GPU 4x4 Block Micro-MLP Decoder (12 ALU ops, zero f16/tensor reqs).
void decode_nb_svt_block(
    NbSvtBlockGpu blk,
    NbSvtWeightsGpu mw,
    uint lx,
    uint ly,
    out float3 out_albedo,
    out float out_rough,
    out float3 out_ts_norm,
    out float out_cavity,
    out float out_wear
) {
    uint tidx = ((ly & 3u) << 2u) | (lx & 3u);
    float w = (float)((blk.weights_2bpp >> (tidx * 2u)) & 3u) * (1.0 / 3.0);
    float3 ep0 = unpack_rgb565_f3(blk.albedo_ep0_ep1 & 0xFFFFu);
    float3 ep1 = unpack_rgb565_f3((blk.albedo_ep0_ep1 >> 16u) & 0xFFFFu);

    uint meta = blk.pbr_mlp_meta;
    float r_lo = 0.04 + (float)(meta & 0xFu) * (0.95 / 15.0);
    float r_hi = 0.04 + (float)((meta >> 4u) & 0xFu) * (0.95 / 15.0);
    float c_lo = (float)((meta >> 8u) & 0xFu) * (1.0 / 15.0);
    float c_hi = (float)((meta >> 12u) & 0xFu) * (1.0 / 15.0);
    float w_lo = (float)((meta >> 16u) & 0xFu) * (1.0 / 15.0);
    float w_hi = (float)((meta >> 20u) & 0xFu) * (1.0 / 15.0);
    float freq = 0.5 + (float)((meta >> 28u) & 0xFu) * 0.25;

    // 2-channel spatial micro-MLP non-linearity (`h = tanh-approx(freq * (lx,ly) + latent w)`)
    float phase = ((float)(lx & 3u) * 0.785398 + (float)(ly & 3u) * 1.178097) * freq + w * 3.14159265;
    float h0 = sin(phase) * (0.5 - abs(w - 0.5));
    float4 bias4 = float4(mw.layer0_bias.xyz, unpack_nb_bias_w(mw.layer0_bias.w));
    float4 nl = clamp(mw.layer0_scale * h0 + bias4, float4(-0.18, -0.18, -0.18, -0.18), float4(0.18, 0.18, 0.18, 0.18));

    float3 base_alb = lerp(ep0, ep1, w);
    float rough = clamp(lerp(r_lo, r_hi, w) + nl.y, 0.04, 0.99);
    float cavity = saturate(lerp(c_lo, c_hi, w) + nl.z);
    float wear = saturate(lerp(w_lo, w_hi, w) + nl.w);

    // Blend subtle moss/soot in deep cavities & edge-wear highlight tint from per-material MLP weights
    float3 alb = saturate(base_alb * (1.0 + nl.x));
    float moss_k = saturate((0.35 - cavity) * 1.6);
    alb = lerp(alb, mw.moss_tint_rough.rgb, moss_k * 0.35);
    rough = lerp(rough, mw.moss_tint_rough.w, moss_k * 0.35);
    alb = lerp(alb, mw.wear_tint_rough.rgb, wear * 0.28);
    rough = lerp(rough, mw.wear_tint_rough.w, wear * 0.28);

    float2 n0 = float2(unpack_snorm8_byte(blk.normal_ep_i8x4), unpack_snorm8_byte(blk.normal_ep_i8x4 >> 8u));
    float2 n1 = float2(unpack_snorm8_byte(blk.normal_ep_i8x4 >> 16u), unpack_snorm8_byte(blk.normal_ep_i8x4 >> 24u));
    float2 nxy = lerp(n0, n1, w);
    float nz = sqrt(max(1.0 - dot(nxy, nxy), 0.04));

    out_albedo = alb;
    out_rough = rough;
    out_ts_norm = normalize(float3(nxy, nz));
    out_cavity = cavity;
    out_wear = wear;
}

#endif
