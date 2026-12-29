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

static const uint MAX_GPU_PARTICLES          = 4096u;
static const uint MAX_PARTICLE_EMITTERS      = 16u;
static const uint RESTIR_TILE_COLS           = 120u;
static const uint RESTIR_TILE_ROWS           = 68u;

float unpack_godray_strength(float packed) {
    return floor(max(packed, 0.0)) / 256.0;
}

float unpack_sharpen_strength(float packed) {
    return frac(max(packed, 0.0));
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
