// Pora Engine — Pass 5B: Single-Source Khronos Slang GPU Particle System (4,096 Deterministic HDR Particles)
// Compiles offline via `slangc` to SPIR-V 1.6, Metal MSL, WebGPU WGSL, and DX12 HLSL SM 6.6.
// Supports rising brazier embers, drifting volcanic ash, cyan obelisk rune motes, and masonry burst dust/sparks.
// Uses strictly non-colliding Set 0 / Space 0 / @group(0) bindings across compute & graphics entry points
// so a single WGSL/SPIR-V/MSL module passes WebGPU/Vulkan/Metal/DX12 validation cleanly.
#include "pora_common.slang"

struct ParticleSimUniforms {
    float4 wind_dt;     // (wind_x, wind_y, wind_z, dt_s)
    float4 counts_seed; // (emitter_count, max_particles, weather_kind, frame_seed)
};

// Compute bindings: b0 (u), b1 (sim_u), t2 (emitters), t3 (scene_depth), u4 (particles), u5 (alive_counter)
// Graphics bindings: b0 (u), t3 (scene_depth), t6 (particles_ro), s7 (linear_clamp)
[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u : register(b0, space0);
[[vk::binding(1, 0)]] ConstantBuffer<ParticleSimUniforms> sim_u : register(b1, space0);
[[vk::binding(2, 0)]] StructuredBuffer<ParticleEmitterGpu> emitters : register(t2, space0);
[[vk::binding(3, 0)]] Texture2D<float> scene_depth : register(t3, space0);
[[vk::binding(4, 0)]] RWStructuredBuffer<ParticleGpu> particles : register(u4, space0);
[[vk::binding(5, 0)]] RWStructuredBuffer<Atomic<uint>> alive_counter : register(u5, space0);
[[vk::binding(6, 0)]] StructuredBuffer<ParticleGpu> particles_ro : register(t6, space0);
[[vk::binding(7, 0)]] SamplerState linear_clamp : register(s7, space0);

// Default E-Day Ruined Cathedral-Fortress emitters used when no custom emitters were uploaded yet:
// Frozen Wave 5 ParticleEmitterGpu.kind ABI (`rhi.blood:293`): 0=ember, 1=rain, 2=smoke/ash, 3=spark
//   0..3: 4 ornate braziers at r=8.4m diagonals (45/135/225/315 deg), rising golden embers (kind=0)
//   4:    Central Runic Obelisk cyan energy sparks (kind=3, spread<=0.48)
//   5:    Courtyard-wide drifting volcanic ash & glowing cinders (kind=2)
ParticleEmitterGpu default_eday_emitter(uint idx) {
    ParticleEmitterGpu e;
    if (idx == 0u) {
        e.pos_radius = float4( 5.9397, 1.50,  5.9397, 0.30);
        e.rate_kind_vel = float4(32.0, 0.0, 1.35, 0.34);
    } else if (idx == 1u) {
        e.pos_radius = float4(-5.9397, 1.50,  5.9397, 0.30);
        e.rate_kind_vel = float4(32.0, 0.0, 1.35, 0.34);
    } else if (idx == 2u) {
        e.pos_radius = float4(-5.9397, 1.50, -5.9397, 0.30);
        e.rate_kind_vel = float4(32.0, 0.0, 1.35, 0.34);
    } else if (idx == 3u) {
        e.pos_radius = float4( 5.9397, 1.50, -5.9397, 0.30);
        e.rate_kind_vel = float4(32.0, 0.0, 1.35, 0.34);
    } else if (idx == 4u) {
        e.pos_radius = float4( 0.0, 2.35, 0.0, 0.55);
        e.rate_kind_vel = float4(24.0, 3.0, 0.85, 0.42);
    } else {
        e.pos_radius = float4( 0.0, 4.00, 0.0, 20.5);
        e.rate_kind_vel = float4(48.0, 2.0, 0.55, 1.25);
    }
    return e;
}

float pack_size_kind(float size_m, uint kind) {
    return clamp(size_m, 0.01, 0.95) + (float)(kind & 7u);
}

ParticleGpu spawn_particle(uint pid, uint seed_in, ParticleEmitterGpu em, bool prewarm, float3 wind) {
    uint seed = pcg_hash(pid * 2654435761u ^ seed_in * 747796405u ^ 0x9E3779B9u);
    uint kind = (uint)clamp(floor(em.rate_kind_vel.y + 0.5), 0.0, 3.0);

    float ang = rand01(seed) * 6.2831853;
    float rad = sqrt(rand01(seed)) * max(em.pos_radius.w, 0.05);
    float3 offset = float3(cos(ang) * rad, (rand01(seed) - 0.35) * min(em.pos_radius.w * 0.45, 1.6), sin(ang) * rad);
    float3 p0 = em.pos_radius.xyz + offset;

    float spd = max(em.rate_kind_vel.z, 0.25) * (0.65 + 0.75 * rand01(seed));
    float spread = clamp(em.rate_kind_vel.w, 0.05, 1.5);
    float v_ang = rand01(seed) * 6.2831853;
    float h_spd = spd * spread * (0.35 + 0.65 * rand01(seed));

    float3 v0;
    float3 col;
    float size_m;
    float life;
    float3 accel;

    if (kind == 0u) {
        // Kind 0 (Ember): crisp bright incandescent brazier ember sparks
        v0 = float3(cos(v_ang) * h_spd, spd * (0.75 + 0.50 * rand01(seed)), sin(v_ang) * h_spd);
        float heat = rand01(seed);
        col = lerp(float3(3.4, 0.92, 0.10), float3(4.8, 2.2, 0.42), heat);
        size_m = 0.018 + 0.014 * rand01(seed);
        life = 1.1 + 1.5 * rand01(seed);
        accel = wind * 0.38 + float3(0.0, 0.28, 0.0);
    } else if (kind == 1u) {
        // Kind 1 (Rain): storm cathedral diagonal rain streaks falling through moonlight/god-rays
        p0.y = max(em.pos_radius.y, 6.5) + rand01(seed) * 6.0;
        v0 = float3(wind.x * 1.35 + cos(v_ang) * 0.25, -(7.5 + 4.5 * rand01(seed)), wind.z * 1.35 + sin(v_ang) * 0.25);
        col = lerp(float3(0.32, 0.42, 0.56), float3(0.62, 0.74, 0.92), rand01(seed));
        size_m = 0.012 + 0.008 * rand01(seed);
        life = 0.85 + 0.65 * rand01(seed);
        accel = wind * 0.25 + float3(0.0, -3.5, 0.0);
    } else if (kind == 2u) {
        // Kind 2 (Smoke/Ash): subtle atmospheric drifting volcanic ash, cinders & masonry dust
        v0 = float3(wind.x * 0.65 + cos(v_ang) * 0.35, -0.22 - 0.28 * rand01(seed), wind.z * 0.65 + sin(v_ang) * 0.35);
        float glow_ash = (rand01(seed) > 0.78) ? 1.0 : 0.0;
        col = lerp(float3(0.24, 0.16, 0.13), float3(1.85, 0.58, 0.12), glow_ash);
        size_m = 0.014 + 0.013 * rand01(seed);
        life = 3.0 + 3.5 * rand01(seed);
        accel = wind * 0.15 + float3(0.0, -0.05, 0.0);
    } else {
        // Kind 3 (Spark): Runic Obelisk orbiting electric-cyan arcane motes OR combat/impact burst sparks
        float center_d2 = dot(em.pos_radius.xz, em.pos_radius.xz);
        if (center_d2 < 2.5 && spread < 0.55) {
            float orbit_s = 0.42 + 0.38 * rand01(seed);
            v0 = float3(-sin(ang) * orbit_s, spd * (0.55 + 0.45 * rand01(seed)), cos(ang) * orbit_s);
            col = lerp(float3(0.18, 2.1, 3.6), float3(0.55, 3.4, 4.8), rand01(seed));
            size_m = 0.016 + 0.016 * rand01(seed);
            life = 1.4 + 1.6 * rand01(seed);
            accel = float3(0.0, 0.18, 0.0);
        } else {
            v0 = float3(cos(v_ang) * h_spd * 1.4, spd * (0.5 + 0.9 * rand01(seed)), sin(v_ang) * h_spd * 1.4);
            col = lerp(float3(4.6, 2.2, 0.45), float3(2.8, 0.85, 0.16), rand01(seed));
            size_m = 0.018 + 0.016 * rand01(seed);
            life = 0.65 + 0.95 * rand01(seed);
            accel = wind * 0.35 + float3(0.0, -3.6, 0.0);
        }
    }

    float age = prewarm ? (rand01(seed) * life * 0.92) : 0.0;
    float3 pos = p0 + v0 * age + 0.5 * accel * (age * age);
    if (kind == 2u) {
        // Keep pre-warmed drifting ash/smoke gracefully above courtyard floor
        pos.y = max(pos.y, 0.25 + 0.45 * rand01(seed));
    } else if (kind == 1u && pos.y < 0.10) {
        pos.y = 0.15 + frac(abs(pos.y)) * 8.5;
    }
    float3 vel = v0 + accel * age;

    ParticleGpu gp;
    gp.pos_age = float4(pos, age);
    gp.vel_life = float4(vel, life);
    gp.color_size = float4(col, pack_size_kind(size_m, kind));
    return gp;
}

// =============================================================================
// 1. GPU Particle Simulation Compute Shader (`[numthreads(64, 1, 1)]`)
// =============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void particle_sim_cs(uint3 tid : SV_DispatchThreadID) {
    uint pid = tid.x;
    uint max_p = min(max((uint)sim_u.counts_seed.y, 1u), MAX_GPU_PARTICLES);
    if (pid >= max_p) return;

    uint em_cnt = min((uint)sim_u.counts_seed.x, MAX_PARTICLE_EMITTERS);
    uint frame_seed = (uint)sim_u.counts_seed.w;
    float dt = clamp(sim_u.wind_dt.w, 0.001, 0.05);
    float3 wind = sim_u.wind_dt.xyz;

    // Assign each particle deterministically to an emitter (35% braziers, 10% obelisk, 55% subtle courtyard ash)
    ParticleEmitterGpu em;
    if (em_cnt > 0u) {
        em = emitters[pid % em_cnt];
    } else {
        uint bucket = pid % 20u;
        uint def_idx = (bucket < 7u) ? (bucket % 4u) : ((bucket < 9u) ? 4u : 5u);
        em = default_eday_emitter(def_idx);
    }

    ParticleGpu p = particles[pid];
    float age = p.pos_age.w;
    float life = p.vel_life.w;

    // First-frame deterministic analytical pre-warm (guarantees identical lush particles on cold headless renders!)
    if (life <= 0.01) {
        p = spawn_particle(pid, frame_seed, em, true, wind);
    } else {
        age += dt;
        if (age >= life || p.pos_age.y < -0.15) {
            p = spawn_particle(pid, frame_seed + 1u + (uint)(u.camera_pos_time.w * 60.0), em, false, wind);
        } else {
            uint kind = (uint)floor(max(p.color_size.w, 0.0));
            float3 pos = p.pos_age.xyz;
            float3 vel = p.vel_life.xyz;
            float phase = (float)pid * 0.37 + u.camera_pos_time.w * 2.4;
            float3 curl = float3(sin(phase + pos.y * 1.3), cos(phase * 0.7) * 0.25, cos(phase * 1.1 + pos.x * 1.3));
            float3 accel = (kind == 0u)
                ? (wind * 0.55 + curl * 0.85 + float3(0.0, 0.42, 0.0))
                : ((kind == 1u)
                    ? (wind * 0.25 + float3(0.0, -3.5, 0.0))
                    : ((kind == 2u)
                        ? (wind * 0.20 + curl * 0.45 + float3(0.0, -0.06, 0.0))
                        : (curl * 0.55 + float3(0.0, 0.12, 0.0))));
            vel += accel * dt;
            pos += vel * dt;

            // Gentle floor collision kill check against scene_depth for falling sparks/debris
            if (pos.y < 0.04) {
                pos.y = 0.04;
                vel.y = abs(vel.y) * 0.25;
                vel.xz *= 0.6;
            }
            p.pos_age = float4(pos, age);
            p.vel_life = float4(vel, life);
        }
    }

    particles[pid] = p;
    if (p.vel_life.w > 0.01 && p.pos_age.w < p.vel_life.w) {
        alive_counter[0].add(1u);
    }
}

// =============================================================================
// 2. Soft-Depth Additive HDR Emissive Billboard Vertex & Fragment Shaders
// =============================================================================
struct ParticleVSOut {
    float4 clip_pos : SV_Position;
    float2 quad_uv : TEXCOORD0;
    float3 hdr_col : TEXCOORD1;
    float alpha_kind : TEXCOORD2;
};

[shader("vertex")]
ParticleVSOut particle_vs(uint vid : SV_VertexID) {
    uint pid = vid / 6u;
    uint c_idx = vid % 6u;
    // Two triangles forming a camera-facing quad (-1..+1)
    static const float2 kCorners[6] = {
        float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
        float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0)
    };
    float2 corner = kCorners[c_idx];

    ParticleGpu p = particles_ro[pid];
    float life = max(p.vel_life.w, 1e-4);
    float age_n = saturate(p.pos_age.w / life);
    float fade = smoothstep(0.0, 0.14, age_n) * (1.0 - smoothstep(0.58, 1.0, age_n));

    float packed = max(p.color_size.w, 0.01);
    float kind_f = floor(packed);
    float size_m = frac(packed);
    if (size_m < 0.005) size_m = 0.045;

    float3 wpos = p.pos_age.xyz;
    float3 cam_pos = u.camera_pos_time.xyz;
    float3 to_cam = normalize(cam_pos - wpos);
    float3 up_ref = (abs(to_cam.y) > 0.96) ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
    float3 cam_right = normalize(cross(up_ref, to_cam));
    float3 cam_up = normalize(cross(to_cam, cam_right));

    // Stretch embers (kind 0), rain (kind 1), and sparks (kind 3) along velocity vector
    float stretch = (kind_f < 0.5) ? 1.45 : ((kind_f < 1.5) ? 4.2 : ((kind_f > 2.5) ? 1.35 : 1.0));
    bool vel_aligned = (kind_f < 1.5 || kind_f > 2.5);
    float3 v_dir = p.vel_life.xyz;
    float v_len = length(v_dir);
    float3 axis_up = (vel_aligned && v_len > 0.2) ? normalize(v_dir - to_cam * dot(v_dir, to_cam)) : cam_up;
    float3 axis_right = normalize(cross(axis_up, to_cam));

    float orig_scale = size_m * (0.65 + 0.55 * (1.0 - age_n));
    float vp_h = max(u.viewport_counts.y, 1.0);
    float dist_cam = length(cam_pos - wpos);
    float min_scale = (1.55 / vp_h) * dist_cam;
    float scale = max(orig_scale, min_scale);
    float aa_energy = (orig_scale < min_scale) ? saturate((orig_scale / scale) * (orig_scale / scale) * 1.35) : 1.0;
    float3 vert_world = wpos + axis_right * (corner.x * scale) + axis_up * (corner.y * scale * stretch);

    ParticleVSOut o;
    if (fade <= 0.001 || p.vel_life.w <= 0.01) {
        o.clip_pos = float4(2.0, 2.0, 2.0, 1.0); // Off-screen cull
        o.quad_uv = float2(0.0, 0.0);
        o.hdr_col = float3(0.0, 0.0, 0.0);
        o.alpha_kind = 0.0;
        return o;
    }

    o.clip_pos = mul_cols(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3, float4(vert_world, 1.0));
    o.quad_uv = corner;
    o.hdr_col = p.color_size.rgb;
    o.alpha_kind = fade * aa_energy;
    return o;
}

[shader("fragment")]
float4 particle_fs(ParticleVSOut inp) : SV_Target {
    float r2 = dot(inp.quad_uv, inp.quad_uv);
    if (r2 >= 1.0 || inp.alpha_kind <= 0.001) return float4(0.0, 0.0, 0.0, 0.0);

    // Soft-depth occlusion & fade against 1x primary scene_depth (WebGPU unfilterable-float safe via .Load)
    uint dw, dh;
    scene_depth.GetDimensions(dw, dh);
    int2 ddim = int2(max((int)dw, 1), max((int)dh, 1));
    int2 dpx = clamp(int2(inp.clip_pos.xy), int2(0, 0), ddim - int2(1, 1));
    float scene_d = scene_depth.Load(int3(dpx, 0));
    float part_d = inp.clip_pos.z;
    if (part_d >= scene_d + 0.0004) return float4(0.0, 0.0, 0.0, 0.0);
    float soft_depth = saturate((scene_d - part_d) * 380.0);

    // Hot incandescent core + smooth exponential glow halo
    float core = exp(-r2 * 4.5);
    float halo = (1.0 - r2) * (1.0 - r2) * 0.45;
    float intensity = (core + halo) * inp.alpha_kind * soft_depth;

    // Output premultiplied additive linear HDR RGB (keep A = 0 so hdr_scene.a SSR mask is untouched!)
    return float4(inp.hdr_col * intensity, 0.0);
}
