#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=== 0. Ensure vendored MIT / MIT-0 dependencies (JoltC + miniaudio) ==="
if [ ! -f packages/pora_physics_jolt/vendor/lib/libjoltc.a ] || [ ! -f packages/pora_physics_jolt/vendor/lib/libJolt.a ]; then
  bash scripts/build_joltc.sh
fi
bash scripts/fetch_miniaudio.sh

echo "=== 1. Wave 10 Khronos Slang single-source 4-target + isolated HW RT shader compile (15 core + rt_hw_query, 41 entry points) ==="
bash scripts/compile_shaders.sh
for mod in \
  mega_geometry vsm_shadow hiz_downsample arena_pbr radiance_cascades_gi rt_sdf_trace gpu_particles post_agx_bloom \
  nanite_cull nanite_raster nanite_shade nanite_tsr pcg_scatter; do
  test -s "out/shaders/${mod}.spv"
  test -s "out/shaders/${mod}.slang.metal"
  test -s "out/shaders/${mod}.slang.wgsl"
done
test -s "out/shaders/rt_hw_query.spv"
test -s "out/shaders/rt_hw_query_cs.hlsl"

echo "=== 2. Blood check, strict 0-finding lint, guarded native tests & TSan race check ==="
node scripts/prove_gates.mjs --match
blood check --all-errors
LINT_OUT="$(blood lint)"
echo "$LINT_OUT"
echo "$LINT_OUT" | grep -q 'ok: 0 lint findings'
blood test --guard --skip-tag vm_fuzz
if [ "$(uname -s)" = "Linux" ] && command -v setarch >/dev/null 2>&1; then
  setarch "$(uname -m)" -R blood test pora_jobs --tsan
else
  blood test pora_jobs --tsan
fi

cmp packages/pora_metal/mac/pora_shader_dir.h packages/pora_vulkan/linux/pora_shader_dir.h
cmp packages/pora_metal/mac/pora_shader_dir.h packages/pora_dx12/win/pora_shader_dir.h
cmp packages/pora_metal/mac/pora_turn.h packages/pora_vulkan/linux/pora_turn.h
cmp packages/pora_metal/mac/pora_turn.h packages/pora_dx12/win/pora_turn.h
cmp packages/pora_metal/mac/pora_rays.h packages/pora_dx12/win/pora_rays.h

echo "=== 3. Blood VM deterministic tape fuzzing (23 sim_fuzz suites x 40 cases = 920 VM runs) ==="
blood test --tag vm_fuzz --engine vm --fuzz 40

echo "=== 4. Build --export-rt pora CLI (release), cook web/wave9_assets.ppak & verify zero-drift Wave 9 GPU + Mega Geometry ABI headers ==="
mkdir -p out
rm -rf out/motion
mkdir -p out/motion
blood build pora_cli.main --export-rt --release -o out/pora
./out/pora cook-web-assets web/wave9_assets.ppak
test -s web/wave9_assets.ppak
./out/pora emit-abi shaders
cmp -s shaders/pora_abi_gen.h packages/pora_vulkan/linux/pora_abi_gen.h
cmp -s shaders/pora_abi_gen.h packages/pora_dx12/win/pora_abi_gen.h
cmp -s packages/pora_vulkan/linux/pora_png_geom.h packages/pora_dx12/win/pora_png_geom.h
test -s shaders/pora_mega_geometry_abi.h
./out/pora lint
./out/pora playtest 300 260
SHADER_CHECK_JSON="$(./out/pora shader-check)"
node -e '
  const sc = JSON.parse(process.argv[1]);
  if (!sc.ok || sc.error_count !== 0 || sc.checked_count < 50) {
    console.error("pora shader-check gate failed:", sc);
    process.exit(1);
  }
  console.log(`SHADER_CHECK_PASS: checked=${sc.checked_count} passed=${sc.passed_count} errors=${sc.error_count}`);
' "$SHADER_CHECK_JSON"
./out/pora query-spatial radius 18 all >/dev/null
./out/pora net-inspect ASHN-5555 90 100 20 12 webrtc >/dev/null

echo "=== 5. State-preserving live hot-reload (blood build --dev --emit dylib --state-type) ==="
./out/pora reload 30

echo "=== 6. Native Wave 10 GPU 1080p Nanite VisBuffer + GPU PCG + 513 KiB 16-mat NB-SVT + TSR + 3 Biomes + 4T MT Jobs renders ==="
if [ "$(uname -s)" = "Darwin" ]; then
  BEAUTY_JSON="$(./out/pora render out/arena_1080p_beauty.png 1920 1080 beauty 90 metal)"
  echo "$BEAUTY_JSON"
  node -e '
    const r = JSON.parse(process.argv[1]);
    const hwOk = r.rt_mode === 2 && r.render_flags > 0 && r.rt_blas_count > 0 && r.rt_tlas_instances > 0;
    const swOk = r.rt_mode === 1 && r.render_flags > 0 && r.mesh_count > 0;
    const naniteOk = (r.nanite_sw_clusters||0) > 0 && (r.nanite_hw_clusters||0) > 0 && (r.nanite_tris_drawn||0) > 0 && (r.pcg_instances_emitted||0) > 0 && r.nb_svt_vram_kb > 0 && (r.mt_worker_threads||0) >= 2 && (r.foot_ik_err_m ?? 1) <= 0.01 && (r.world_ppak_hits||0) > 0;
    if (!r.ok || r.biome !== "ashen_highlands" || r.location !== "ashen_highlands" || !(hwOk || swOk) || !naniteOk || r.clusters_culled <= 0 || (r.pass_rt_us||0) <= 0) {
      console.error("Wave 10 Metal Ashen Highlands Nanite+PCG beauty gate failed:", r);
      process.exit(1);
    }
    console.log(`WAVE10_METAL_HIGHLANDS_PASS: flags=${r.render_flags} pcg=${r.pcg_instances_emitted} rt_mode=${r.rt_mode} blas=${r.rt_blas_count} sw_cl=${r.nanite_sw_clusters} hw_cl=${r.nanite_hw_clusters} tris=${r.nanite_tris_drawn} nb_svt=${r.nb_svt_vram_kb}KB ik=${r.foot_ik_err_m} ppak=${r.world_ppak_hits} mt=${r.mt_worker_threads}T`);
  ' "$BEAUTY_JSON"

  SW_JSON="$(PORA_RT_POLICY=sw_sdf ./out/pora render out/arena_1080p_beauty_sw_sdf.png 1920 1080 beauty 90 metal)"
  echo "$SW_JSON"
  node -e '
    const r = JSON.parse(process.argv[1]);
    if (!r.ok || r.location !== "ashen_highlands" || r.render_flags <= 0 || r.rt_mode !== 1 || !(r.mesh_count > 0) || (r.pcg_instances_emitted||0) <= 0 || (r.pass_rt_us||0) <= 0 || (r.nanite_tris_drawn||0) <= 0 || r.nb_svt_vram_kb <= 0 || (r.foot_ik_err_m ?? 1) > 0.01 || (r.world_ppak_hits||0) <= 0) {
      console.error("Wave 10 Metal deterministic SW SDF Nanite+PCG gate failed:", r);
      process.exit(1);
    }
  ' "$SW_JSON"

  MIRE_JSON="$(./out/pora render out/arena_1080p_sunken_mire.png 1920 1080 beauty 90 metal --location sunken_mire)"
  echo "$MIRE_JSON"
  node -e '
    const r = JSON.parse(process.argv[1]);
    const hwOk = r.rt_mode === 2 && r.render_flags > 0 && r.rt_blas_count > 0 && r.rt_tlas_instances > 0;
    const swOk = r.rt_mode === 1 && r.render_flags > 0 && r.mesh_count > 0;
    if (!r.ok || r.biome !== "sunken_mire" || r.location !== "sunken_mire" || !(hwOk || swOk) || (r.pcg_instances_emitted||0) <= 0 || r.nb_svt_vram_kb <= 0 || (r.foot_ik_err_m ?? 1) > 0.01 || (r.world_ppak_hits||0) <= 0 || (r.pass_rt_us||0) <= 0 || (r.nanite_tris_drawn||0) <= 0) {
      console.error("Wave 10 Metal Sunken Mire Nanite+PCG render gate failed:", r);
      process.exit(1);
    }
    console.log(`WAVE10_METAL_MIRE_PASS: loc=${r.location} flags=${r.render_flags} pcg=${r.pcg_instances_emitted} rt_mode=${r.rt_mode} blas=${r.rt_blas_count} tris=${r.nanite_tris_drawn}`);
  ' "$MIRE_JSON"

  CAT_A_JSON="$(./out/pora render out/arena_1080p_catacombs_2026.png 1920 1080 beauty 90 metal --location obsidian_catacombs --seed 2026)"
  echo "$CAT_A_JSON"
  CAT_B_JSON="$(./out/pora render out/arena_1080p_catacombs_9001.png 1920 1080 beauty 90 metal --location obsidian_catacombs --seed 9001)"
  echo "$CAT_B_JSON"
  node -e '
    const a = JSON.parse(process.argv[1]), b = JSON.parse(process.argv[2]);
    for (const r of [a, b]) {
      const okFlags = (r.rt_mode === 2 && r.render_flags > 0) || (r.rt_mode === 1 && r.render_flags > 0);
      if (!r.ok || r.biome !== "obsidian_catacombs" || !okFlags || !(r.mesh_count > 0) || r.nb_svt_vram_kb <= 0 || (r.foot_ik_err_m ?? 1) > 0.01 || (r.world_ppak_hits||0) <= 0) {
        console.error("Wave 10 Obsidian Catacombs gate failed:", r);
        process.exit(1);
      }
    }
    console.log(`WAVE10_CATACOMBS_MULTI_SEED_PASS: seeds=[${a.seed},${b.seed}] pcg=[${a.pcg_instances_emitted},${b.pcg_instances_emitted}]`);
  ' "$CAT_A_JSON" "$CAT_B_JSON"
  if cmp -s out/arena_1080p_catacombs_2026.png out/arena_1080p_catacombs_9001.png; then
    echo "ERROR: Obsidian Catacombs seeds 2026 and 9001 rendered identical PNGs!" >&2
    exit 1
  fi

  COMP_JSON="$(./out/pora render out/arena_1080p_competitive.png 1920 1080 beauty 90 metal --preset competitive)"
  echo "$COMP_JSON"
  node -e '
    const r = JSON.parse(process.argv[1]);
    if (!r.ok || r.preset !== "competitive_esports" || r.rt_mode !== 0 || r.pass_rt_us !== 0 || (r.render_flags & 8192) === 0 || (r.pcg_instances_emitted||0) !== 0 || !(r.mesh_count > 0) || r.nb_svt_vram_kb <= 0) {
      console.error("Wave 10 Metal CompetitiveEsports render gate failed:", r);
      process.exit(1);
    }
    console.log(`WAVE10_METAL_ESPORTS_RENDER_PASS: preset=${r.preset} flags=${r.render_flags} pcg=${r.pcg_instances_emitted} pass_pbr_us=${r.pass_pbr_us}`);
  ' "$COMP_JSON"

  for dspec in "rt:10" "clusters:5" "tris:11" "nanite_rast:12" "motion:13"; do
    dname="${dspec%%:*}"
    did="${dspec##*:}"
    DIAG_JSON="$(./out/pora render "out/arena_1080p_${dname}.png" 1920 1080 "$dname" 90 metal)"
    echo "$DIAG_JSON"
    node -e '
      const r = JSON.parse(process.argv[1]);
      const expName = process.argv[2], expId = Number(process.argv[3]);
      if (!r.ok || r.mode !== expName || r.mode_id !== expId || r.render_flags <= 0 || !(r.mesh_count > 0) || r.nb_svt_vram_kb <= 0 || (r.nanite_tris_drawn||0) <= 0) {
        console.error(`Wave 10 Mode ${expId} (${expName}) render gate failed:`, r);
        process.exit(1);
      }
    ' "$DIAG_JSON" "$dname" "$did"
  done

  echo "=== 6a. Judge the rendered pixels, not the engine's own report ==="
  node scripts/check_render.mjs out/arena_1080p_beauty.png --matches out/arena_1080p_beauty_sw_sdf.png 8
  node scripts/check_render.mjs out/arena_1080p_sunken_mire.png --differs out/arena_1080p_beauty.png 10
  node scripts/check_render.mjs out/arena_1080p_catacombs_2026.png --differs out/arena_1080p_beauty.png 10
  node scripts/check_render.mjs out/arena_1080p_catacombs_9001.png --differs out/arena_1080p_catacombs_2026.png 3
  node scripts/check_render.mjs out/arena_1080p_competitive.png
  node scripts/check_lights.mjs

  ./out/pora capture-grid out/arena_1080p_diag_grid.png 1920 1080 beauty,tris,nanite_rast,motion 90 metal

  PERF_JSON="$(./out/pora perf 10 1920 1080 beauty metal)"
  echo "$PERF_JSON"
  node -e '
    const p = JSON.parse(process.argv[1]);
    const flagsOk = (p.rt_mode === 2 && p.render_flags > 0 && p.rt_blas_count > 0 && p.rt_tlas_instances > 0)
      || (p.rt_mode === 1 && p.render_flags > 0 && p.mesh_count > 0);
    if (!p.ok || !flagsOk || (p.pcg_instances_emitted||0) <= 0 || p.vsm_cache_hit_pct < 95 || p.clusters_culled <= 0 || p.passes_sum_us <= 0 || (p.pass_rt_us||0) <= 0 || (p.nanite_tris_drawn||0) <= 0 || p.nb_svt_vram_kb <= 0 || (p.foot_ik_err_m ?? 1) > 0.01 || (p.world_ppak_hits||0) <= 0 || (p.mt_worker_threads||0) < 2) {
      console.error("Wave 10 Metal perf profiler gate failed:", p);
      process.exit(1);
    }
    console.log(`PERF_PROFILER_PASS: flags=${p.render_flags} pcg=${p.pcg_instances_emitted} rt_mode=${p.rt_mode} blas=${p.rt_blas_count} vsm_hit=${p.vsm_cache_hit_pct}% tris=${p.nanite_tris_drawn} mt=${p.mt_worker_threads}T`);
  ' "$PERF_JSON"

  ZOOM_JSON="$(./out/pora zoom-audit out/zoom_audit_verify 16 640 360 metal beauty)"
  echo "$ZOOM_JSON"
  rm -rf out/zoom_audit_verify
  node -e '
    const z = JSON.parse(process.argv[1]);
    if (!z.ok || z.location !== "ashen_highlands" || !z.gpu_nanite_active || z.telemetry_source !== "gpu_visbuf" || !z.monotonic_tri_drop || z.discrete_lod_jumps !== 0 || !z.hybrid_sw_hw_active || z.pso_compiles !== 0 || z.stutter_frames !== 0 || z.teleport_count !== 0 || !(z.mesh_count > 0) || z.nb_svt_vram_kb <= 0 || (z.foot_ik_err_m ?? 1) > 0.01 || (z.world_ppak_hits||0) <= 0 || z.mt_worker_threads < 2) {
      console.error("Wave 9 GPU Nanite zoom-audit Ashen Highlands 1m->500m gate failed:", z);
      process.exit(1);
    }
    console.log(`WAVE9_ZOOM_AUDIT_HIGHLANDS_PASS: src=${z.telemetry_source} near=${z.near_tris} peak=${z.peak_tris}@${z.peak_dist_m.toFixed(1)}m far=${z.far_tris} sw_peak=${z.sw_clusters_peak} hw_peak=${z.hw_clusters_peak} pso=0 stutter=0 teleports=0`);
  ' "$ZOOM_JSON"

  ZOOM_MIRE_JSON="$(./out/pora zoom-audit out/zoom_audit_mire 16 640 360 metal beauty --location sunken_mire)"
  echo "$ZOOM_MIRE_JSON"
  rm -rf out/zoom_audit_mire
  node -e '
    const z = JSON.parse(process.argv[1]);
    if (!z.ok || z.location !== "sunken_mire" || !z.gpu_nanite_active || z.telemetry_source !== "gpu_visbuf" || !z.monotonic_tri_drop || z.discrete_lod_jumps !== 0 || !z.hybrid_sw_hw_active || z.pso_compiles !== 0 || z.stutter_frames !== 0 || z.teleport_count !== 0 || !(z.mesh_count > 0) || z.nb_svt_vram_kb <= 0 || (z.foot_ik_err_m ?? 1) > 0.01 || (z.world_ppak_hits||0) <= 0 || z.mt_worker_threads < 2) {
      console.error("Wave 9 GPU Nanite zoom-audit Sunken Mire 1m->500m gate failed:", z);
      process.exit(1);
    }
    console.log(`WAVE9_ZOOM_AUDIT_MIRE_PASS: src=${z.telemetry_source} near=${z.near_tris} peak=${z.peak_tris}@${z.peak_dist_m.toFixed(1)}m far=${z.far_tris} sw_peak=${z.sw_clusters_peak} hw_peak=${z.hw_clusters_peak} pso=0 stutter=0 teleports=0`);
  ' "$ZOOM_MIRE_JSON"

  rm -rf out/motion
  ./out/pora sequence out/motion 16 1920 1080

  # GPU time is measured without showing the frames. A shown window reads about 5.5 ms whatever the frame costs: the GPU
  # slows its clock to fit the refresh, and the system compositor's own work is counted in. Unshown, repeats agree
  # within about 1% (Highlands 3.5 ms, Mire 3.8, competitive 0.4 on an M5 Pro). Other programs using the GPU also spoil
  # the reading, so wait for them to finish first.
  scripts/wait_gpu_idle.sh
  PLAY_JSON="$(./out/pora play 960 540 240 beauty --present off)"
  echo "$PLAY_JSON"
  node -e '
    const p = JSON.parse(process.argv[1]);
    const flagsOk = (p.rt_mode === 2 && p.render_flags > 0 && p.rt_blas_count > 0 && p.rt_tlas_instances > 0)
      || (p.rt_mode === 1 && p.render_flags > 0 && p.mesh_count > 0);
    if (!p.ok || p.location !== "ashen_highlands" || !flagsOk || (p.pcg_instances_emitted||0) <= 0 || p.nb_svt_vram_kb <= 0 || (p.foot_ik_err_m ?? 1) > 0.01 || (p.world_ppak_hits||0) <= 0 || p.frames !== 240 || p.avg_gpu_us <= 0 || p.avg_gpu_us > 4500 || (p.nanite_tris_drawn||0) <= 0 || (p.mt_worker_threads||0) < 2) {
      console.error("Wave 10 1080p Retina live window UltraAAA <= 4.5ms GPU gate failed:", p);
      process.exit(1);
    }
    console.log(`LIVE_1080P_ULTRA_NANITE_PASS: frames=${p.frames} flags=${p.render_flags} pcg=${p.pcg_instances_emitted} rt_mode=${p.rt_mode} avg_gpu_ms=${(p.avg_gpu_us/1000).toFixed(2)}ms (${Math.round(1e6/p.avg_gpu_us)} FPS)`);
  ' "$PLAY_JSON"

  scripts/wait_gpu_idle.sh
  PLAY_COMP_JSON="$(./out/pora play 960 540 240 beauty --present off --preset competitive)"
  echo "$PLAY_COMP_JSON"
  node -e '
    const p = JSON.parse(process.argv[1]);
    if (!p.ok || p.preset !== "competitive_esports" || p.rt_mode !== 0 || p.pass_rt_us !== 0 || (p.render_flags & 8192) === 0 || (p.pcg_instances_emitted||0) !== 0 || !(p.mesh_count > 0) || p.nb_svt_vram_kb <= 0 || p.frames !== 240 || p.avg_gpu_us <= 0 || p.avg_gpu_us > 1000) {
      console.error("Wave 10 1080p Retina CompetitiveEsports <= 1.0ms GPU gate failed:", p);
      process.exit(1);
    }
    console.log(`LIVE_1080P_ESPORTS_PASS: frames=${p.frames} flags=${p.render_flags} pcg=${p.pcg_instances_emitted} avg_gpu_ms=${(p.avg_gpu_us/1000).toFixed(2)}ms (${Math.round(1e6/p.avg_gpu_us)} FPS)`);
  ' "$PLAY_COMP_JSON"

  scripts/wait_gpu_idle.sh
  PLAY_MIRE_JSON="$(./out/pora play 960 540 240 beauty --present off --location sunken_mire)"
  echo "$PLAY_MIRE_JSON"
  node -e '
    const p = JSON.parse(process.argv[1]);
    const flagsOk = (p.rt_mode === 2 && p.render_flags > 0 && p.rt_blas_count > 0 && p.rt_tlas_instances > 0)
      || (p.rt_mode === 1 && p.render_flags > 0 && p.mesh_count > 0);
    if (!p.ok || p.biome !== "sunken_mire" || p.location !== "sunken_mire" || !flagsOk || (p.pcg_instances_emitted||0) <= 0 || p.nb_svt_vram_kb <= 0 || (p.foot_ik_err_m ?? 1) > 0.01 || (p.world_ppak_hits||0) <= 0 || p.reloads !== 0 || p.frames !== 240 || p.avg_gpu_us <= 0 || p.avg_gpu_us > 4500 || (p.nanite_tris_drawn||0) <= 0) {
      console.error("Wave 10 1080p Retina Sunken Mire live window gate failed:", p);
      process.exit(1);
    }
    console.log(`LIVE_1080P_MIRE_NANITE_PASS: loc=${p.location} frames=${p.frames} flags=${p.render_flags} pcg=${p.pcg_instances_emitted} avg_gpu_ms=${(p.avg_gpu_us/1000).toFixed(2)}ms (${Math.round(1e6/p.avg_gpu_us)} FPS)`);
  ' "$PLAY_MIRE_JSON"

  if command -v uidiff >/dev/null 2>&1; then
    echo "=== 6b. Visual & 16-Frame 1080p Motion QA via uidiff (assert stutter_frames=0 & teleport_count=0) ==="
    MOTION_JSON="$(uidiff motion out/motion --fps 60 --fg-thresh 1 --max-jump 45 --out out/motion_audit --format json)"
    echo "$MOTION_JSON"
    node -e '
      const m = JSON.parse(process.argv[1]);
      const maes = (m.frames || []).slice(1).map((f) => f.mae);
      const minMae = maes.length ? Math.min(...maes) : 0;
      const maxMae = maes.length ? Math.max(...maes) : 0;
      let maxDeltaMae = 0;
      for (let i = 1; i < maes.length; i++) maxDeltaMae = Math.max(maxDeltaMae, Math.abs(maes[i] - maes[i - 1]));
      const continuityOk = minMae >= 2.0 && maxMae / Math.max(minMae, 1e-6) <= 2.0 && maxDeltaMae <= 4.0;
      if (m.status !== "PASS" || m.total_frames !== 16 || m.stutter_frames !== 0 || m.teleport_count !== 0 || !continuityOk) {
        console.error("Motion QA gate failed:", { status: m.status, total_frames: m.total_frames, stutter_frames: m.stutter_frames, teleport_count: m.teleport_count, minMae, maxMae, maxDeltaMae, max_step_dist: m.max_step_dist });
        process.exit(1);
      }
      console.log(`MOTION_QA_PASS: frames=${m.total_frames} moving=${m.moving_frames} stutter=${m.stutter_frames} teleports=${m.teleport_count} max_step_dist=${m.max_step_dist.toFixed(2)}px min_mae=${minMae.toFixed(2)} max_mae=${maxMae.toFixed(2)} max_delta_mae=${maxDeltaMae.toFixed(2)}`);
    ' "$MOTION_JSON"
  fi
elif [ "$(uname -s)" = "Linux" ]; then
  VK_JSON="$(PORA_RT_POLICY=sw_sdf ./out/pora render out/arena_1080p_vulkan_beauty.png 1920 1080 beauty 90 vulkan)" || true
  # Skip only when this host has no Vulkan device; every other failure must fail the gate
  if echo "$VK_JSON" | grep -Eq 'VulkanError\.Unavailable|code: -1[12]\b'; then
    echo "SKIPPED: no Vulkan device on this host: $VK_JSON"
  else
    echo "$VK_JSON"
    node -e '
      const r = JSON.parse(process.argv[1]);
      if (!r.ok || r.location !== "ashen_highlands" || r.render_flags <= 0 || r.rt_mode !== 1 || !(r.mesh_count > 0) || r.nb_svt_vram_kb <= 0 || (r.foot_ik_err_m ?? 1) > 0.01 || (r.world_ppak_hits||0) <= 0) {
        console.error("Wave 10 Vulkan Ashen Highlands gate failed:", r);
        process.exit(1);
      }
    ' "$VK_JSON"
    VK_MIRE_JSON="$(PORA_RT_POLICY=sw_sdf ./out/pora render out/arena_1080p_vulkan_mire.png 1920 1080 beauty 90 vulkan --location sunken_mire)"
    echo "$VK_MIRE_JSON"
    node -e '
      const r = JSON.parse(process.argv[1]);
      if (!r.ok || r.biome !== "sunken_mire" || r.location !== "sunken_mire" || r.render_flags <= 0 || r.rt_mode !== 1 || !(r.mesh_count > 0) || r.nb_svt_vram_kb <= 0 || (r.foot_ik_err_m ?? 1) > 0.01 || (r.world_ppak_hits||0) <= 0) {
        console.error("Wave 10 Vulkan Sunken Mire gate failed:", r);
        process.exit(1);
      }
    ' "$VK_MIRE_JSON"
    VK_COMP_JSON="$(./out/pora render out/arena_1080p_vulkan_comp.png 1920 1080 beauty 90 vulkan --preset competitive)"
    echo "$VK_COMP_JSON"
    echo "$VK_COMP_JSON" | grep -q '"preset":"competitive_esports"'
    echo "$VK_COMP_JSON" | grep -q '"rt_mode":0'
    VK_PLAY_JSON="$(PORA_HEADLESS=1 ./out/pora play 640 360 5 beauty --backend vulkan)"
    echo "$VK_PLAY_JSON" | grep -q '"ok":true'
  fi
fi

echo "=== 7. Persistent-pipe streaming MCP JSON-RPC 2.0 test (all 21 tools, top-level boss, pora_import_glb, live GPU Nanite + PCG + NB-SVT) ==="
node packages/pora_cli/test_mcp_streaming.mjs ./out/pora

echo "=== 8. Compact Browser WASM32 cdylib build (<= 248,000 B macOS / <= 262,144 B Linux) & Wave 9 wave9_assets.ppak + live Multi-Biome WASM smoke ==="
blood build pora_web --target wasm32-unknown-unknown --emit cdylib --release --opt z --lto full -o web/pora_web.wasm
WASM_BYTES=$(wc -c < web/pora_web.wasm | tr -d ' ')
if [ "$(uname -s)" = "Darwin" ]; then
  WASM_CAP=248000
else
  WASM_CAP=262144
fi
echo "WASM32 binary size: ${WASM_BYTES} bytes (budget <= ${WASM_CAP} bytes)"
if [ "$WASM_BYTES" -gt "$WASM_CAP" ]; then
  echo "ERROR: web/pora_web.wasm (${WASM_BYTES} B) exceeds ${WASM_CAP} B budget!" >&2
  exit 1
fi
if [ ! -s web/wave9_assets.ppak ]; then
  ./out/pora cook-web-assets web/wave9_assets.ppak
fi
test -s web/wave9_assets.ppak
node --check web/lobby_server.mjs
node --check web/net_client.js
node --check web/pora_webgpu.js
node --check web/pora_renderer.js
node --check web/pora_game.js
node --check web/pora_sound.js
node scripts/test_fixed_step.mjs
node scripts/test_skills.mjs
node scripts/test_blind_review.mjs
node scripts/test_new_game.mjs
node scripts/test_rays.mjs
node scripts/test_live_game.mjs
node -e '
import fs from "node:fs";

const FNV_OFFSET = 0xcbf29ce484222325n;
const FNV_PRIME = 0x100000001b3n;
const MASK64 = 0xffffffffffffffffn;
function fnv1a64(bytes) {
  let h = FNV_OFFSET;
  for (let i = 0; i < bytes.length; i++) {
    h = ((h ^ BigInt(bytes[i])) * FNV_PRIME) & MASK64;
  }
  return h;
}
function lz4Decompress(src, expectedLen) {
  const dst = new Uint8Array(expectedLen);
  let ip = 0, op = 0;
  while (ip < src.length) {
    const token = src[ip++];
    let litLen = token >>> 4;
    if (litLen === 15) {
      while (true) {
        if (ip >= src.length) throw new Error("LZ4 truncated literal length");
        const ext = src[ip++];
        litLen += ext;
        if (ext < 255) break;
      }
    }
    if (ip + litLen > src.length || op + litLen > expectedLen) throw new Error("LZ4 literal OOB");
    dst.set(src.subarray(ip, ip + litLen), op);
    ip += litLen;
    op += litLen;
    if (ip === src.length) break;
    if (ip + 2 > src.length) throw new Error("LZ4 truncated offset");
    const offset = src[ip] | (src[ip + 1] << 8);
    ip += 2;
    if (offset === 0 || offset > op) throw new Error(`LZ4 bad offset ${offset} at op=${op}`);
    let matchLen = (token & 0x0f) + 4;
    if ((token & 0x0f) === 15) {
      while (true) {
        if (ip >= src.length) throw new Error("LZ4 truncated match length");
        const ext = src[ip++];
        matchLen += ext;
        if (ext < 255) break;
      }
    }
    if (op + matchLen > expectedLen) throw new Error("LZ4 match OOB");
    for (let k = 0; k < matchLen; k++) dst[op + k] = dst[op - offset + k];
    op += matchLen;
  }
  if (op !== expectedLen) throw new Error(`LZ4 length mismatch: got ${op}, expected ${expectedLen}`);
  return dst;
}

// 1. Parse & validate web/wave9_assets.ppak (4096B NVMe aligned, FNV-1a protected, 11 entries)
const ppakBuf = fs.readFileSync("web/wave9_assets.ppak");
const ppakU8 = new Uint8Array(ppakBuf.buffer, ppakBuf.byteOffset, ppakBuf.byteLength);
const dv = new DataView(ppakBuf.buffer, ppakBuf.byteOffset, ppakBuf.byteLength);
if (ppakU8.length < 4096 || (ppakU8.length & 4095) !== 0) {
  throw new Error(`Bad wave9_assets.ppak size: ${ppakU8.length}`);
}
const magic = dv.getUint32(0, true);
const version = dv.getUint32(4, true);
const pageSize = dv.getUint32(8, true);
const entryCount = dv.getUint32(12, true);
const dirOffset = Number(dv.getBigUint64(16, true));
const dataOffset = Number(dv.getBigUint64(24, true));
const tocFnv = dv.getBigUint64(32, true);
const dirSlots = dv.getUint32(40, true);
const totalBytes = Number(dv.getBigUint64(48, true));
const hdrFnv = dv.getBigUint64(56, true);
if (magic !== 0x4b415050 || version !== 1 || pageSize !== 4096 || entryCount !== 11 || totalBytes !== ppakU8.length || (dataOffset & 4095) !== 0) {
  throw new Error("Invalid wave9_assets.ppak header", { magic, version, pageSize, entryCount, totalBytes, fileLen: ppakU8.length });
}
if (fnv1a64(ppakU8.subarray(0, 56)) !== hdrFnv) throw new Error("wave9_assets.ppak header FNV-1a mismatch");
const dirBytes = dirSlots * 64;
if (fnv1a64(ppakU8.subarray(dirOffset, dirOffset + dirBytes)) !== tocFnv) throw new Error("wave9_assets.ppak TOC FNV-1a mismatch");
const entries = [];
for (let s = 0; s < dirSlots; s++) {
  const eOff = dirOffset + s * 64;
  const hash = dv.getBigUint64(eOff, true);
  const flags = dv.getUint16(eOff + 26, true);
  if (hash === 0n && (flags & 1) === 0) continue;
  const alignedOffset = Number(dv.getBigUint64(eOff + 8, true));
  const storedBytes = dv.getUint32(eOff + 16, true);
  const rawBytes = dv.getUint32(eOff + 20, true);
  const codec = dv.getUint16(eOff + 24, true);
  const alignedDiskBytes = dv.getUint32(eOff + 28, true);
  const payloadFnv = dv.getBigUint64(eOff + 32, true);
  const storedFnv = dv.getBigUint64(eOff + 40, true);
  if ((flags & 1) === 0 || (alignedOffset & 4095) !== 0 || (alignedDiskBytes & 4095) !== 0 || alignedOffset + alignedDiskBytes > ppakU8.length) {
    throw new Error(`Invalid .ppak entry bounds at slot ${s}`);
  }
  const storedSlice = ppakU8.subarray(alignedOffset, alignedOffset + storedBytes);
  if (fnv1a64(storedSlice) !== storedFnv) throw new Error(`Stored FNV-1a mismatch at slot ${s}`);
  const payload = codec === 0 ? storedSlice : codec === 1 ? lz4Decompress(storedSlice, rawBytes) : (() => { throw new Error(`Bad codec ${codec}`); })();
  if (payload.length !== rawBytes || fnv1a64(payload) !== payloadFnv) throw new Error(`Payload FNV-1a mismatch at slot ${s}`);
  entries.push({ hash, codec, rawBytes, payload });
}
if (entries.length !== 11) throw new Error(`Expected 11 decoded .ppak entries, got ${entries.length}`);
const cntEntry = entries.find((e) => e.rawBytes === 24);
const svtInfoEntry = entries.find((e) => e.rawBytes === 16);
const wtEntry = entries.find((e) => e.rawBytes === 260 * 4);
const blkEntry = entries.find((e) => e.rawBytes === 256 * 128 * 16);
if (!cntEntry || !svtInfoEntry || !wtEntry || !blkEntry) {
  throw new Error(`Missing core Wave 9 entries in wave9_assets.ppak; sizes=${entries.map((e) => e.rawBytes).join(",")}`);
}
const cnts = new Uint32Array(cntEntry.payload.slice().buffer);
const [meshVerts, meshIndices, meshClusters, meshCount, naniteClusters, naniteTris] = cnts;
const svtInfo = new Uint32Array(svtInfoEntry.payload.slice().buffer);
const [svtW, svtH, blocksW, blocksH] = svtInfo;
const nbWt = new Uint32Array(wtEntry.payload.slice().buffer);
const nbSvtVramKb = Math.floor((blkEntry.rawBytes + wtEntry.rawBytes) / 1024);
if (!(meshCount > 0) || !(naniteClusters > 0) || !(naniteTris > 0) || svtW !== 1024 || svtH !== 512 || blocksW !== 256 || blocksH !== 128 || nbWt.length !== 260 || nbWt[256] !== 256 || nbWt[257] !== 128 || nbWt[258] !== 16 || nbWt[259] !== 1 || nbSvtVramKb !== 513) {
  console.error("wave9_assets.ppak semantic validation failed:", { meshVerts, meshIndices, meshClusters, meshCount, naniteClusters, naniteTris, svtW, svtH, blocksW, blocksH, wtTail: Array.from(nbWt.subarray(256)), nbSvtVramKb });
  process.exit(1);
}
const expectedSizes = [16, 24, 260 * 4, 256 * 128 * 16, meshCount * 32, meshVerts * 32, meshVerts * 32, meshIndices * 4, meshClusters * 64, naniteClusters * 96, naniteTris * 4].sort((a, b) => a - b);
const actualSizes = entries.map((e) => e.rawBytes).sort((a, b) => a - b);
if (JSON.stringify(actualSizes) !== JSON.stringify(expectedSizes)) {
  throw new Error(`wave9_assets.ppak entry size set mismatch: actual=${actualSizes} expected=${expectedSizes}`);
}

// 2. Instantiate web/pora_web.wasm using ONLY surviving multiplexed Wave 9 exports
const bytes = fs.readFileSync("web/pora_web.wasm");
const { instance } = await WebAssembly.instantiate(bytes, {});
const ex = instance.exports;
if (typeof ex.__wasm_call_ctors === "function") ex.__wasm_call_ctors();
const game = ex.pora_web_create(2026, 260);
const uPtr = ex.blood_alloc(100 * 4, 16) >>> 0;
const iPtr = ex.blood_alloc(4096 * 16 * 4, 16) >>> 0;
const lPtr = ex.blood_alloc(1024 * 8 * 4, 16) >>> 0;
const sPtr = ex.blood_alloc(8 * 4, 16) >>> 0;
const aPtr = ex.blood_alloc(64 * 4 * 4, 16) >>> 0;
const dPtr = ex.blood_alloc(544 * 8 * 4, 16) >>> 0;
const ePtr = ex.blood_alloc(16 * 8 * 4, 16) >>> 0;
const bPtr = ex.blood_alloc(4096 * 12 * 4, 16) >>> 0;
const oPtr = ex.blood_alloc(128 * 8 * 4, 16) >>> 0;
const t0 = performance.now();
let totalAudioCues = 0;
for (let i = 0; i < 300; i++) {
  ex.pora_web_step(game, 1 / 60, Math.cos(i * 0.05), Math.sin(i * 0.05), i % 60 === 0 ? 1 : 0, 1920, 1080, 0);
  totalAudioCues += ex.pora_web_copy_buf_f32(game, 0, 3, aPtr, 64 * 4) >>> 0;
}
const ms = performance.now() - t0;
const uLen = ex.pora_web_copy_buf_f32(game, 0, 0, uPtr, 100) >>> 0;
const iLen = ex.pora_web_copy_buf_f32(game, 0, 1, iPtr, 4096 * 16) >>> 0;
const lLen = ex.pora_web_copy_buf_f32(game, 0, 2, lPtr, 1024 * 8) >>> 0;
const dynV = ex.pora_web_copy_buf_f32(game, 0, 4, dPtr, 544 * 8) >>> 0;
const emCnt = ex.pora_web_copy_buf_f32(game, 0, 5, ePtr, 16 * 8) >>> 0;
const boneCnt = ex.pora_web_copy_buf_f32(game, 0, 6, bPtr, 4096 * 12) >>> 0;
const sdfCnt = ex.pora_web_copy_buf_f32(game, 0, 7, oPtr, 128 * 8) >>> 0;
ex.pora_web_copy_buf_u32(game, 3, 0, sPtr, 8);
const stats = new Uint32Array(ex.memory.buffer, sPtr, 8);
const enemies = stats[4], hp = stats[7];
// Live zero-alloc switch to SunkenMire + CompetitiveEsports (pack_web_mode_flags: bit 4 = quality_preset=1, bit 5 = biome_id=1 -> 48)
ex.pora_web_step(game, 1 / 60, 0, 0, 0, 1920, 1080, (1 << 4) | (1 << 5));
ex.pora_web_copy_buf_f32(game, 0, 0, uPtr, 100);
const uMire = new Float32Array(ex.memory.buffer, uPtr, 100);
const zCompInt = Math.floor(uMire[78]);
const qualityBit = (zCompInt >> 2) & 1;
const mireHorizonTeal = uMire[49] > uMire[48];
const arpg = ex.pora_web_create(2026, 0x40000000);
const hudPtr = ex.blood_alloc(40 * 4, 16) >>> 0;
const arpgTick = ex.pora_web_step(arpg, -3.0, 0.5, 0.0, 1, 128, 5, 0) >>> 0;
const hudLen = ex.pora_web_copy_buf_u32(arpg, 4, 0, hudPtr, 40) >>> 0;
const hud = new Uint32Array(ex.memory.buffer, hudPtr, 40);
const hudF = new Float32Array(ex.memory.buffer, hudPtr, 40);
const arpgAlive = hud[29];
const bossHp = hudF[35], bossMaxHp = hudF[36], bossPhase = hud[37], bossFlags = hud[38], worldSeedLo = hud[39];
ex.pora_web_free(arpg, 5);
ex.pora_web_free(game, 0);
if (dynV !== 544 || boneCnt <= 0 || sdfCnt <= 0 || emCnt < 1 || uLen !== 100 || iLen <= 100 || lLen <= 10 || totalAudioCues <= 0 || enemies === 0 || hp === 0 || qualityBit !== 1 || !mireHorizonTeal || arpgTick !== 5 || hudLen !== 40 || arpgAlive === 0 || bossMaxHp !== 1200 || bossHp !== 1200 || bossPhase !== 1 || (bossFlags & 1) !== 1 || worldSeedLo !== 2026) {
  console.error("WASM validation failed", { dynV, boneCnt, sdfCnt, emCnt, uLen, iLen, lLen, totalAudioCues, enemies, hp, qualityBit, mireHorizonTeal, arpgTick, hudLen, arpgAlive, bossHp, bossMaxHp, bossPhase, bossFlags, worldSeedLo });
  process.exit(1);
}
console.log(JSON.stringify({ wasm_bytes: bytes.byteLength, ppak_bytes: ppakU8.length, ppak_entries: entries.length, meshes: meshCount, verts: meshVerts, nanite_clusters: naniteClusters, nanite_tris: naniteTris, nb_svt_blocks: `${blocksW}x${blocksH}`, nb_svt_vram_kb: nbSvtVramKb, bones: boneCnt, sdf_occluders: sdfCnt, emitters: emCnt, dyn_verts: dynV, ticks_300_ms: Number(ms.toFixed(2)), us_per_tick: Number(((ms * 1000) / 300).toFixed(1)), instances: iLen, lights: lLen, enemies, arpg_tick: arpgTick, arpg_enemies: arpgAlive, boss_hp: bossHp, boss_phase: bossPhase, world_seed_lo: worldSeedLo, audio_cues: totalAudioCues, wave10_ppak_wasm_ok: true }));
'

echo "=== 8b. Live pora import-glb -> 11-entry .ppak + PSNR >= 28 dB + >= 7.5x compression smoke test ==="
node -e '
import fs from "node:fs";
import zlib from "node:zlib";
import { execFileSync } from "node:child_process";

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (c & 1 ? 0xedb88320 : 0);
  }
  return (c ^ 0xffffffff) >>> 0;
}
function chunk(type, data) {
  const t = Buffer.from(type, "ascii");
  const len = Buffer.alloc(4); len.writeUInt32BE(data.length, 0);
  const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(Buffer.concat([t, data])), 0);
  return Buffer.concat([len, t, data, crc]);
}
function makePng(w, h) {
  const raw = Buffer.alloc(h * (1 + w * 4));
  for (let y = 0; y < h; y++) {
    const row = y * (1 + w * 4);
    for (let x = 0; x < w; x++) {
      const i = row + 1 + x * 4;
      raw[i] = 90 + ((x * 5 + y * 3) & 63);
      raw[i + 1] = 84 + ((x * 3 + y * 5) & 63);
      raw[i + 2] = 78 + ((x + y * 7) & 47);
      raw[i + 3] = 255;
    }
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = 6;
  return Buffer.concat([Buffer.from([137,80,78,71,13,10,26,10]), chunk("IHDR", ihdr), chunk("IDAT", zlib.deflateSync(raw)), chunk("IEND", Buffer.alloc(0))]);
}
const pos = new Float32Array([-1,0,-1, 1,0,-1, 1,0,1, -1,0,1]);
const nrm = new Float32Array([0,1,0, 0,1,0, 0,1,0, 0,1,0]);
const uv = new Float32Array([0,0, 1,0, 1,1, 0,1]);
const idx = new Uint16Array([0,2,1, 0,3,2]);
const png = makePng(64, 64);
const parts = [Buffer.from(pos.buffer), Buffer.from(nrm.buffer), Buffer.from(uv.buffer), Buffer.from(idx.buffer), png];
const offs = []; let cur = 0;
for (const p of parts) { offs.push(cur); cur += p.length; }
const binPad = (4 - (cur & 3)) & 3;
const bin = Buffer.concat([...parts, Buffer.alloc(binPad)]);
const gltf = {
  asset: { version: "2.0" },
  buffers: [{ byteLength: bin.length }],
  bufferViews: [
    { buffer: 0, byteOffset: offs[0], byteLength: parts[0].length },
    { buffer: 0, byteOffset: offs[1], byteLength: parts[1].length },
    { buffer: 0, byteOffset: offs[2], byteLength: parts[2].length },
    { buffer: 0, byteOffset: offs[3], byteLength: parts[3].length },
    { buffer: 0, byteOffset: offs[4], byteLength: parts[4].length },
  ],
  accessors: [
    { bufferView: 0, componentType: 5126, count: 4, type: "VEC3", min: [-1,0,-1], max: [1,0,1] },
    { bufferView: 1, componentType: 5126, count: 4, type: "VEC3" },
    { bufferView: 2, componentType: 5126, count: 4, type: "VEC2" },
    { bufferView: 3, componentType: 5123, count: 6, type: "SCALAR" },
  ],
  images: [{ bufferView: 4, mimeType: "image/png" }],
  textures: [{ source: 0 }],
  materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 }, roughnessFactor: 0.45, metallicFactor: 0.2 } }],
  meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, material: 0 }] }],
  nodes: [{ mesh: 0 }],
  scenes: [{ nodes: [0] }],
};
const jRaw = Buffer.from(JSON.stringify(gltf), "utf8");
const jPad = (4 - (jRaw.length & 3)) & 3;
const jBuf = Buffer.concat([jRaw, Buffer.alloc(jPad, 0x20)]);
const hdr = Buffer.alloc(12);
hdr.writeUInt32LE(0x46546c67, 0); hdr.writeUInt32LE(2, 4); hdr.writeUInt32LE(12 + 8 + jBuf.length + 8 + bin.length, 8);
const jc = Buffer.alloc(8); jc.writeUInt32LE(jBuf.length, 0); jc.writeUInt32LE(0x4e4f534a, 4);
const bc = Buffer.alloc(8); bc.writeUInt32LE(bin.length, 0); bc.writeUInt32LE(0x004e4942, 4);
fs.writeFileSync("/tmp/w10_smoke.glb", Buffer.concat([hdr, jc, jBuf, bc, bin]));
const out = execFileSync("./out/pora", ["import-glb", "/tmp/w10_smoke.glb", "/tmp/w10_smoke.ppak", "--tile-res", "256"], { encoding: "utf8" }).trim();
console.log(out);
const r = JSON.parse(out);
if (!r.ok || r.compression_ratio < 7.5 || r.min_albedo_psnr_db < 28 || !fs.existsSync("/tmp/w10_smoke.ppak")) {
  console.error("Wave 10 import-glb smoke failed:", r);
  process.exit(1);
}
fs.rmSync("/tmp/w10_smoke.glb", { force: true });
fs.rmSync("/tmp/w10_smoke.ppak", { force: true });
console.log(`WAVE10_IMPORT_GLB_PASS: ratio=${r.compression_ratio.toFixed(2)}x psnr=${r.min_albedo_psnr_db.toFixed(2)}dB ppak=${r.ppak_bytes}B`);
'

if [ "$(uname -s)" = "Darwin" ] && command -v node >/dev/null 2>&1 && command -v uidiff >/dev/null 2>&1; then
  echo "=== 9. Wave 10 Live Nanite VisBuffer + GPU PCG + 513 KiB NB-SVT + TSR Browser WebGPU 1080p vs macOS Metal 4 1080p Zero-Variance Parity Gate (Beauty, Clusters, SW-vs-HW: boxes=[], fg_iou >= 0.999) ==="
  PORA_PARITY_ASSERT_ZERO_BOXES=1 PORA_PARITY_MIN_IOU=0.999 node scripts/verify_webgpu_parity.mjs
  PORA_PARITY_MODE=5 PORA_PARITY_ASSERT_ZERO_BOXES=1 PORA_PARITY_MIN_IOU=0.999 node scripts/verify_webgpu_parity.mjs
  PORA_PARITY_MODE=12 PORA_PARITY_ASSERT_ZERO_BOXES=1 PORA_PARITY_MIN_IOU=0.999 node scripts/verify_webgpu_parity.mjs

  echo "=== 9b. Real browser page runs 60 ticks/s at 30/60/144/240 Hz ==="
  node scripts/verify_browser_speed.mjs

  echo "=== 9c. Lobby security, browser net client and two real native co-op clients ==="
  node scripts/test_lobby_security.mjs
  node scripts/test_net_client.mjs
  node scripts/test_native_coop.mjs
  node scripts/test_coop_leave.mjs

  echo "=== 10. 3-Gate Multiplayer Zero-Desync Verification (2-Browser Ashen Highlands Harsh-Network + WebRTC P2P + Native RFC-6455 Cross-Play) ==="
  node scripts/verify_multiplayer_desync.mjs

  echo "=== 11. Live Native Metal (pora play --room) <-> Browser WebGPU Playwright Cross-Play Soak (120ms RTT, 25ms jitter, 15% loss, 15% reorder) ==="
  node scripts/verify_native_browser_crossplay.mjs
fi

echo "=== 12. Prove the checks can fail: every deliberately broken build must be caught ==="
node scripts/prove_gates.mjs

echo "=== ALL PORA ENGINE WAVE 10 CHECKS PASSED ==="
