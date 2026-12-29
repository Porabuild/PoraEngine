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

static const uint PORA_FLAG_MEGA_GEOM        = 1u;
static const uint PORA_FLAG_VSM              = 2u;
static const uint PORA_FLAG_RESTIR           = 4u;
static const uint PORA_FLAG_RC_GI_AO         = 8u;
static const uint PORA_FLAG_HDR_POST         = 16u;
static const uint PORA_FLAG_SVT_ATLAS        = 32u;
static const uint PORA_FLAG_SVT_NORMAL       = 64u;
static const uint PORA_FLAG_GPU_PARTICLES    = 128u;
static const uint PORA_FLAG_SSR              = 256u;
static const uint PORA_FLAG_CLUSTER_INDIRECT = 512u;
static const uint PORA_FLAG_GPU_SKINNING     = 1024u;
static const uint PORA_FLAG_RT_SHADOWS_REFL  = 2048u;
static const uint PORA_FLAG_HW_RT_ACTIVE     = 4096u;
static const uint PORA_FLAG_WAVE5_ALL        = 1023u;
static const uint PORA_FLAG_WAVE6_SW_ALL     = 4095u;
static const uint PORA_FLAG_WAVE6_HW_ALL     = 8191u;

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
    return ((uint)max(0.0, floor(packed + 0.5))) & 0xFFu;
}

uint unpack_sdf_occluder_count(float packed) {
    return (((uint)max(0.0, floor(packed + 0.5))) >> 8u) & 0xFFu;
}

float unpack_rt_refl_strength(float packed) {
    uint rq = (((uint)max(0.0, floor(packed + 0.5))) >> 16u) & 0xFFu;
    return (rq > 0u) ? ((float)rq / 255.0) : 0.72;
}

uint unpack_instance_tag12(float packed) {
    return ((uint)max(0.0, floor(packed + 0.5))) & 0xFFFu;
}

bool unpack_instance_skin_base(float packed, out uint bone_base) {
    uint p = (uint)max(0.0, floor(packed + 0.5));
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

#endif
