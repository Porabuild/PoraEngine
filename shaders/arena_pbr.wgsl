// Pora Engine — WebGPU WGSL 3D PBR + Filmic Shader (byte-aligned with Blood @derive(abi.Wgsl) structs
// and tuned 1:1 with macOS Metal `arena_shader_msl.h` and Khronos Slang `arena_pbr.slang`).

struct FrameUniforms {
    vp_col0: vec4<f32>,
    vp_col1: vec4<f32>,
    vp_col2: vec4<f32>,
    vp_col3: vec4<f32>,
    sun_vp_col0: vec4<f32>,
    sun_vp_col1: vec4<f32>,
    sun_vp_col2: vec4<f32>,
    sun_vp_col3: vec4<f32>,
    camera_pos_time: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_ambient: vec4<f32>,
    sky_zenith_fog: vec4<f32>,
    sky_horizon_exp: vec4<f32>,
    ground_color_mode: vec4<f32>,
    viewport_counts: vec4<f32>,
    player_pos_aura: vec4<f32>,
    post_params: vec4<f32>,
    gi_vsm_params: vec4<f32>,
    svt_params: vec4<f32>,
    reserved0: vec4<f32>,
    prev_vp_col0: vec4<f32>,
    prev_vp_col1: vec4<f32>,
    prev_vp_col2: vec4<f32>,
    prev_vp_col3: vec4<f32>,
    jitter_prev_jitter: vec4<f32>,
};

struct DrawInstance {
    pos_yaw: vec4<f32>,
    scale_mesh: vec4<f32>,
    albedo_rough: vec4<f32>,
    metal_emit_flash: vec4<f32>,
};

struct PointLightGpu {
    pos_radius: vec4<f32>,
    color_intensity: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> instances: array<DrawInstance>;
@group(0) @binding(2) var<storage, read> lights: array<PointLightGpu>;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) norm: vec3<f32>,
};

struct VSOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_norm: vec3<f32>,
    @location(2) albedo: vec3<f32>,
    @location(3) pbr_params: vec4<f32>, // roughness, metallic, emissive, flash
    @location(4) mesh_cluster: vec2<f32>, // mesh_id, cluster_tag
};

struct SkyOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

fn filmic_tonemap(col_in: vec3<f32>) -> vec3<f32> {
    var x = max(col_in, vec3<f32>(0.0));
    let luma = dot(x, vec3<f32>(0.2126, 0.7152, 0.0722));
    x = mix(x, vec3<f32>(luma), clamp((luma - 2.5) * 0.10, 0.0, 1.0));
    let num = x * (2.51 * x + 0.03);
    let den = x * (2.43 * x + 0.59) + 0.14;
    return clamp(num / max(den, vec3<f32>(1e-5)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn eval_ggx(N: vec3<f32>, V: vec3<f32>, L: vec3<f32>, albedo: vec3<f32>, roughness: f32, metallic: f32) -> vec3<f32> {
    let NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) { return vec3<f32>(0.0); }
    let NdotV = max(dot(N, V), 1e-4);
    let H = normalize(V + L);
    let NdotH = max(dot(N, H), 0.0);
    let VdotH = max(dot(V, H), 0.0);
    let a = max(roughness * roughness, 0.002);
    let a2 = a * a;
    let denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    let D = a2 / max(3.14159265 * denom * denom, 1e-6);
    let k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    let G = (NdotV / (NdotV * (1.0 - k) + k)) * (NdotL / (NdotL * (1.0 - k) + k));
    let F0 = mix(vec3<f32>(0.04), albedo, metallic);
    let F = F0 + (vec3<f32>(1.0) - F0) * pow(1.0 - VdotH, 5.0);
    let spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
    let diff = (vec3<f32>(1.0) - F) * (1.0 - metallic) * albedo * (1.0 / 3.14159265);
    return (diff + spec) * NdotL;
}

@vertex
fn sky_vs(@builtin(vertex_index) vid: u32) -> SkyOut {
    var pos = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var o: SkyOut;
    o.clip_pos = vec4<f32>(pos[vid], 0.9999, 1.0);
    o.uv = pos[vid] * 0.5 + 0.5;
    return o;
}

@fragment
fn sky_fs(in: SkyOut) -> @location(0) vec4<f32> {
    let mode = u.ground_color_mode.w;
    if (mode > 2.5 && mode < 3.5) { return vec4<f32>(1.0, 1.0, 1.0, 1.0); }
    if (mode > 3.5 && mode < 4.5) { return vec4<f32>(0.01, 0.01, 0.03, 1.0); }
    if (mode > 4.5) { return vec4<f32>(0.06, 0.07, 0.10, 1.0); }
    let t = clamp(in.uv.y * 1.1, 0.0, 1.0);
    var sky = mix(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, pow(t, 0.6));
    let d = length(in.uv - vec2<f32>(0.76, 0.84));
    sky += u.sun_color_ambient.rgb * exp(-d * 7.5) * 0.55;
    return vec4<f32>(linear_to_srgb(filmic_tonemap(sky * u.sky_horizon_exp.w)), 1.0);
}

@vertex
fn arena_vs(v: VertexIn, @builtin(instance_index) iid: u32) -> VSOut {
    let inst = instances[iid];
    let yaw = inst.pos_yaw.w;
    let s = sin(yaw);
    let c = cos(yaw);
    let scaled = v.pos * inst.scale_mesh.xyz;
    let rpos = vec3<f32>(scaled.x * c + scaled.z * s, scaled.y, -scaled.x * s + scaled.z * c);
    let wpos = rpos + inst.pos_yaw.xyz;
    let inv_s = vec3<f32>(1.0) / max(inst.scale_mesh.xyz, vec3<f32>(1e-4));
    let sn = normalize(v.norm * inv_s);
    let wnorm = normalize(vec3<f32>(sn.x * c + sn.z * s, sn.y, -sn.x * s + sn.z * c));
    let vp = mat4x4<f32>(u.vp_col0, u.vp_col1, u.vp_col2, u.vp_col3);

    var o: VSOut;
    o.clip_pos = vp * vec4<f32>(wpos, 1.0);
    o.world_pos = wpos;
    o.world_norm = wnorm;
    o.albedo = inst.albedo_rough.rgb;
    o.pbr_params = vec4<f32>(
        clamp(inst.albedo_rough.w, 0.05, 0.99),
        clamp(inst.metal_emit_flash.x, 0.0, 1.0),
        inst.metal_emit_flash.y,
        clamp(inst.metal_emit_flash.z, 0.0, 1.0)
    );
    o.mesh_cluster = vec2<f32>(inst.scale_mesh.w, inst.metal_emit_flash.w);
    return o;
}

@fragment
fn arena_fs(in: VSOut) -> @location(0) vec4<f32> {
    let N = normalize(in.world_norm);
    let V = normalize(u.camera_pos_time.xyz - in.world_pos);
    var albedo = in.albedo;
    var roughness = in.pbr_params.x;
    var metallic = in.pbr_params.y;
    let emissive = in.pbr_params.z;
    let flash = in.pbr_params.w;
    var floor_emissive = 0.0;
    var floor_emit_col = vec3<f32>(0.0);

    if (in.mesh_cluster.x > 4.5) {
        let tile_uv = in.world_pos.xz * 0.5;
        let f = fract(tile_uv);
        let seam = smoothstep(0.02, 0.05, min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)));
        let checker = abs((floor(tile_uv.x) + floor(tile_uv.y)) % 2.0);
        albedo = albedo * mix(0.84, 1.12, checker) * mix(0.40, 1.0, seam);
        roughness = mix(0.85, roughness, seam);
        // Subtle inlaid bronze arena rings
        let r_dist = length(in.world_pos.xz);
        let ring = exp(-pow((r_dist - 8.5) * 6.5, 2.0)) + exp(-pow((r_dist - 15.5) * 5.5, 2.0));
        albedo = mix(albedo, vec3<f32>(0.55, 0.42, 0.22), ring * 0.65);
        metallic = mix(metallic, 0.80, ring * 0.65);
        roughness = mix(roughness, 0.26, ring * 0.65);
        // Soft ground contact AO under center dais & hero + subtle cyan tactical aura ring
        let cd = length(in.world_pos.xz);
        albedo *= mix(0.45, 1.0, smoothstep(1.2, 2.8, cd));
        let hd = length(in.world_pos.xz - u.player_pos_aura.xz);
        albedo *= mix(0.38, 1.0, smoothstep(0.32, 1.05, hd));
        let aura = exp(-pow((hd - u.player_pos_aura.w) * 4.0, 2.0));
        floor_emissive = aura * 1.15;
        floor_emit_col = vec3<f32>(0.14, 0.72, 1.0);
    }

    let mode = u.ground_color_mode.w;
    if (mode > 0.5 && mode < 1.5) { return vec4<f32>(linear_to_srgb(clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0))), 1.0); }
    if (mode > 1.5 && mode < 2.5) { return vec4<f32>(N * 0.5 + 0.5, 1.0); }
    if (mode > 2.5 && mode < 3.5) {
        let d = clamp(length(u.camera_pos_time.xyz - in.world_pos) / 48.0, 0.0, 1.0);
        return vec4<f32>(vec3<f32>(1.0 - d), 1.0);
    }
    if (mode > 4.5 && mode < 5.5) {
        let cid = u32(max(0.0, floor(in.mesh_cluster.y + 0.5))) * 977u + u32(max(0.0, floor(in.mesh_cluster.x + 0.5))) * 131u;
        let cx = i32(floor(in.world_pos.x * 0.5));
        let cz = i32(floor(in.world_pos.z * 0.5));
        var h = (cid ^ (bitcast<u32>(cx * 73856093) ^ bitcast<u32>(cz * 19349663))) * 747796405u + 2891336453u;
        h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
        h = (h >> 22u) ^ h;
        let c = vec3<f32>(0.28 + 0.68 * f32(h & 255u) / 255.0, 0.28 + 0.68 * f32((h >> 8u) & 255u) / 255.0, 0.28 + 0.68 * f32((h >> 16u) & 255u) / 255.0);
        let shade = 0.45 + 0.55 * max(dot(N, normalize(u.sun_dir_intensity.xyz)), 0.0);
        return vec4<f32>(c * shade, 1.0);
    }
    if (mode > 5.5 && mode < 6.5) {
        let ndl = max(dot(N, normalize(u.sun_dir_intensity.xyz)), 0.0);
        return vec4<f32>(vec3<f32>(ndl), 1.0);
    }
    if (mode > 6.5 && mode < 7.5) {
        let hemi_gi = N.y * 0.5 + 0.5;
        let gi_col = mix(u.ground_color_mode.rgb, u.sky_horizon_exp.rgb, hemi_gi);
        return vec4<f32>(linear_to_srgb(clamp(gi_col, vec3<f32>(0.0), vec3<f32>(1.0))), 1.0);
    }
    if (mode > 7.5 && mode < 8.5) {
        let ao_v = clamp(0.45 + 0.55 * (N.y * 0.5 + 0.5), 0.0, 1.0);
        return vec4<f32>(vec3<f32>(ao_v), 1.0);
    }
    if (mode > 8.5) {
        let mb = clamp(u.svt_params.x, 0.0, 1.0);
        return vec4<f32>(1.0 - mb, mb, 0.25, 1.0);
    }

    let sunL = normalize(u.sun_dir_intensity.xyz);
    let direct = eval_ggx(N, V, sunL, albedo, roughness, metallic) * (u.sun_color_ambient.rgb * u.sun_dir_intensity.w);
    let hemi = N.y * 0.5 + 0.5;
    let sky_col = mix(u.ground_color_mode.rgb, mix(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, 0.55), hemi);
    var ambient = sky_col * albedo * (1.0 - metallic * 0.65) * u.sun_color_ambient.w * 1.6;
    ambient += mix(u.sky_horizon_exp.rgb, vec3<f32>(0.35, 0.55, 0.85), 0.4) * (pow(1.0 - max(dot(N, V), 0.0), 3.5) * (0.16 + metallic * 0.45)) * 0.5;

    let light_count = min(u32(u.viewport_counts.z), 1024u);
    var pt_total = vec3<f32>(0.0);
    var heat = 0.0;
    for (var li: u32 = 0u; li < light_count; li = li + 1u) {
        let l = lights[li];
        let toL = l.pos_radius.xyz - in.world_pos;
        let dist2 = dot(toL, toL);
        let radius = max(l.pos_radius.w, 0.1);
        let ratio = dist2 / (radius * radius);
        if (ratio < 1.0) {
            let dist = sqrt(max(dist2, 1e-4));
            let win = pow(clamp(1.0 - ratio * ratio, 0.0, 1.0), 2.0);
            let atten = (l.color_intensity.w * win) / (dist2 + 0.55);
            pt_total += eval_ggx(N, V, toL / dist, albedo, roughness, metallic) * l.color_intensity.rgb * atten;
            heat += win;
        }
    }

    if (mode > 3.5 && mode < 4.5) {
        let h = clamp(heat / 8.0, 0.0, 1.0);
        let col = mix(vec3<f32>(0.05, 0.12, 0.45), mix(vec3<f32>(0.1, 0.85, 0.4), vec3<f32>(1.0, 0.2, 0.08), clamp((h - 0.5) * 2.0, 0.0, 1.0)), clamp(h * 2.0, 0.0, 1.0));
        return vec4<f32>(col, 1.0);
    }

    var hdr = direct + ambient + pt_total + albedo * emissive + floor_emit_col * floor_emissive + vec3<f32>(1.0, 0.92, 0.80) * (flash * 2.8);
    let fog = 1.0 - exp(-length(u.camera_pos_time.xyz - in.world_pos) * u.sky_zenith_fog.w);
    hdr = mix(hdr, mix(u.sky_horizon_exp.rgb, u.sky_zenith_fog.rgb, 0.5), clamp(fog * 0.52, 0.0, 1.0));
    return vec4<f32>(linear_to_srgb(filmic_tonemap(hdr * u.sky_horizon_exp.w)), 1.0);
}
