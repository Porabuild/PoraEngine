#!/usr/bin/env node
// Proves the checks can fail. Each entry breaks a throwaway copy of the engine on purpose and requires the named
// check to go from passing to failing. A check that stays green on a broken build is not a check.
// Usage: node scripts/prove_gates.mjs [pattern for names]
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { PLAYWRIGHT } from "./playwright.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const bloodTest = (pkg, name) => ["blood", "test", pkg, "-k", name, "--guard"];
const SIM = "packages/pora_rpg/rpg_sim.blood";
// The shaders of the copy are broken, so they are compiled there
const WINDOWS = process.platform === "win32", EXE = WINDOWS ? ".exe" : "";
// On Windows plain `bash` may be the one of the Linux subsystem
const BASH = WINDOWS ? "C:\\Program Files\\Git\\bin\\bash.exe" : "bash";
const SHADERS = [BASH, "-c", "bash scripts/compile_shaders.sh > /dev/null"];
const RAYS = [BASH, "-c", "bash scripts/compile_shaders.sh > /dev/null && node scripts/test_rays.mjs"];
// Needs pictures of the healthy build: node scripts/game_pictures.mjs draw out/new_games look
const LOOK = ["node", "scripts/game_pictures.mjs", "against", path.join(ROOT, "out", "new_games"), "look"];
const WINDOW = ["node", "scripts/test_window.mjs"];
// One part of the ray test: without a graphics card the whole one takes half an hour
const RAY_PART = (part) => ["node", "scripts/test_rays.mjs", "out/rays", part];
const DX12 = "packages/pora_dx12/win/pora_dx12_";

const BREAKS = [
  { name: "attacks play backwards", file: "packages/pora_rpg/rpg_abi.blood",
    find: "std.f32.clamp(1.0f32 - timer / dur, 0.0f32, 1.0f32)", put: "std.f32.clamp(timer / dur, 0.0f32, 1.0f32)",
    check: bloodTest("pora_game_survivors", "plays forward once") },
  { name: "enemies never leave the attack pose", file: SIM,
    find: "if s.enemies[ei].action_timer <= 0.0f32 { s.enemies[ei].action_tag = ACTION_TAG_LOCOMOTION }", put: "",
    check: bloodTest("pora_game_survivors", "plays forward once") },
  { name: "enemies slide without walking", file: SIM,
    find: "advance_enemy_gait(mut s, ei, std.f32.min(covered, intent), dt)", put: "advance_enemy_gait(mut s, ei, 0.0f32, dt)",
    check: bloodTest("pora_game_survivors", "walking enemy") },
  { name: "feet skate", file: SIM,
    find: "+ speed * dt / stride_m", put: "+ speed * dt / (stride_m * 2.0f32)",
    check: bloodTest("pora_game_survivors", "walking enemy") },
  { name: "co-op partner legs frozen", file: SIM,
    find: "        advance_hero_gait(mut s, hi, dt)\n", put: "",
    check: bloodTest("pora_game_survivors", "co-op partner") },
  { name: "parallel animation differs from serial", file: "packages/pora_jobs/c/pora_jobs.c",
    find: "float slam = u < 0.45f ? (u / 0.45f)", put: "float slam = u < 0.45f ? (u / 0.46f)",
    check: ["blood", "test", "pora_jobs", "--guard"] },
  { name: "browser game speed follows the display", file: "web/fixed_step.js",
    find: "      return steps;", put: "      return 1;",
    check: ["node", "scripts/test_fixed_step.mjs"] },
  { name: "MCP tools write outside the project", file: "packages/pora_cli/mcp.blood",
    find: "if mcp_path_args_error(a) is .Some(why) {", put: "if mcp_path_args_error(a) is .Some(why) && false {",
    check: bloodTest("pora_cli", "refuse paths") },
  { name: "MCP path guard ignores symlinks", file: "packages/pora_cli/path_guard.blood",
    find: "if !real.starts_with(inside) {", put: "if false {",
    check: bloodTest("pora_cli", "refuse paths") },
  { name: "any player can reroll the world", file: SIM,
    find: "op == pora_net.RPG_CMD_REROLL_SEED && hi == WORLD_OWNER_SLOT", put: "op == pora_net.RPG_CMD_REROLL_SEED",
    check: bloodTest("pora_rpg", "only player slot 0") },
  { name: "a peer can rewrite confirmed inputs", file: "packages/pora_rpg/arpg_rollback.blood",
    find: "if f.tick < peer.confirmed_tick || peer.confirmed_ring[ix] == f.tick { continue }", put: "",
    check: bloodTest("pora_rpg", "keeps confirmed inputs") },
  { name: "a player can send another player's inputs", file: "web/lobby_server.mjs",
    find: "buf.length >= 12 && buf[1] === client.slot &&", put: "buf.length >= 12 &&",
    check: ["node", "scripts/test_lobby_security.mjs"] },
  { name: "a player runs past inputs others still need", file: "packages/pora_rpg/arpg_rollback.blood",
    find: "        && peer.current_tick < peer.min_remote_ack_tick() + pora_net.MAX_PREDICTION_TICKS\n", put: "",
    check: bloodTest("pora_rpg", "goes unheard") },
  { name: "the match hangs when a player leaves", file: "packages/pora_rpg/coop_leave.blood",
    find: "    if everybody { settle(", put: "    if everybody && false { settle(",
    check: bloodTest("pora_rpg", "in step, when a player leaves") },
  { name: "a leaver's last inputs are not shared", file: "packages/pora_rpg/coop_leave.blood",
    find: "if t < cut && reported.tick == t { reported }", put: "if t < cut && reported.tick == t && false { reported }",
    check: bloodTest("pora_rpg", "in step, when a player leaves") },
  { name: "a leaver's checksum counts as a desync", file: "packages/pora_rpg/arpg_rollback.blood",
    find: " || !peer.present[sender.to_u64()] { return .None }", put: " { return .None }",
    check: bloodTest("pora_rpg", "late checksum from a player who left") },
  { name: "empty slots are waited for", file: "packages/pora_rpg/arpg_rollback.blood",
    find: "        peer.idle_from[p.to_u64()] = 0u32\n", put: "",
    check: bloodTest("pora_rpg", "empty slot in the middle") },
  { name: "a quick key tap is lost between steps", file: "packages/pora_game/input.blood",
    find: "hit: f.next.hit | (seen.down & ~f.last)", put: "hit: seen.down & ~f.last",
    check: bloodTest("pora_game", "quick tap reaches") },
  { name: "a game loads another game's save", file: "packages/pora_game/game.blood",
    find: "if file.game != Game.title<G>() {", put: "if file.game != Game.title<G>() && false {",
    check: bloodTest("pora_game", "a save restores") },
  { name: "a guess is reported as a desync", file: "packages/pora_rpg/arpg_rollback.blood",
    find: "    if tick > peer.confirmed_tick { return .None }\n", put: "",
    check: bloodTest("pora_rpg", "never compared with a predicted") },
  { name: "debris ignores the terrain", file: "packages/pora_physics/destruction.blood",
    find: "pora_math.terrain_height_seeded(biome_id, seed, pos.x, pos.z)", put: "w.floor_y",
    check: bloodTest("pora_cli", "native and browser games match") },
  { name: "a missing asset pack is ignored", file: "packages/pora_cli/cli_args.blood",
    find: ".Err(_) => .Err(\"asset pack not found: $p\")", put: ".Err(_) => .Ok(Vec.new<u8>())",
    check: bloodTest("pora_cli", "commands refuse unknown options") },
  { name: "playtest ignores the enemy count", file: "packages/pora_rpg/encounter.blood",
    find: "let goal = std.num.min(want, ARPG_ENEMY_CAP)", put: "let goal = 35u32",
    check: bloodTest("pora_cli", "playtest honours") },
  { name: "a playtest where nothing happens passes", file: "packages/pora_cli/playtest.blood",
    find: "    if still && a.ticks >= 10u64 {", put: "    if false {",
    check: bloodTest("pora_cli", "nothing happened") },
  { name: "MCP ignores misspelt arguments", file: "packages/pora_mcp/schema.blood",
    find: "if key_err != \"\" { return .Some(key_err) }", put: "",
    check: bloodTest("pora_cli", "unknown or mistyped") },
  { name: "a level's enemy count is ignored", file: "packages/pora_game_survivors/arena.blood",
    find: "    if spec.initial_enemies is .Some(n) {", put: "    if spec.initial_enemies is .Some(n) && n > 999u32 {",
    check: bloodTest("pora_cli", "level keys decide") },
  { name: "a level's hero start is ignored", file: "packages/pora_game_survivors/arena.blood",
    find: "    let camp_x = spec.hero_spawn_x - ox", put: "    let camp_x = 0.0f32",
    check: bloodTest("pora_cli", "level keys decide") },
  { name: "a level's lights are ignored", file: "packages/pora_cli/level_tools.blood",
    find: "    for i in 0..spec.lights.len() {", put: "    for i in 0..0u64 {",
    check: bloodTest("pora_cli", "level keys decide") },
  { name: "lights that matter are not put first", file: "packages/pora_rhi/rhi.blood",
    find: "            if gap < best_gap { best = k; best_gap = gap }", put: "            if gap < -1.0e9f32 { best = k; best_gap = gap }",
    check: bloodTest("pora_rhi", "lights that reach") },
  { name: "malformed models crash the importer", file: "packages/pora_assets/glb.blood",
    find: "if off > bin_len || len > bin_len - off {", put: "if off + len > bin_len {",
    check: bloodTest("pora_assets", "malformed glb") },
  { name: "a missing shader is not reported", file: "packages/pora_metal/mac/pora_metal.m", only: "darwin",
    find: "        pora_gpu_error_set(\"shader missing: %s\", msl.UTF8String);\n", put: "",
    check: bloodTest("pora_metal", "missing or broken shader") },
  { name: "a new game ignores the mouse in the browser", file: "web/pora_game.js", only: "darwin",
    find: "{ mouse.dx += e.movementX; mouse.dy += e.movementY; }", put: "{}",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "a new game ignores the gamepad in the browser", file: "web/pora_game.js", only: "darwin",
    find: "held |= keyBits.get(name);", put: "",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "a new game draws no sprites or text in the browser", file: "web/pora_renderer.js", only: "darwin",
    find: "pass.draw(6, end - first, 0, first);", put: "",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "a code change resets the running game", file: "packages/pora_game_native/mcp.blood", only: "darwin",
    find: "let (state, gone) = overlay(base, old)", put: "let (state, gone) = overlay(base, base)",
    check: ["node", "scripts/test_live_game.mjs"] },
  { name: "a mistake in pixel art is not reported", file: "packages/pora_game/flat.blood",
    find: "if !wrong.is_empty() && s.problem.is_empty() { s.problem = wrong }", put: "",
    check: bloodTest("pora_game", "mistake in a picture") },
  { name: "a sound starts again in every frame", file: "packages/pora_game/sound.blood",
    find: "if count > f.count {", put: "if count >= f.count {",
    check: bloodTest("pora_game", "a sound plays when its number grows") },
  { name: "music stops at the end of the tune", file: "packages/pora_audio/c/pora_clips.c",
    find: "p->music_at = 0u;\n    }", put: "p->music_now = NO_CLIP;\n    }",
    check: bloodTest("pora_audio", "clips mix, pan, loop") },
  { name: "turned boxes are drawn unturned", file: "packages/pora_game/scene.blood", only: "darwin",
    find: "s.instances[before] = s.instances[before].turned(turn)", put: "s.instances[before] = s.instances[before]",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "colors of a new game are washed out", file: "packages/pora_game/scene.blood", only: "darwin",
    find: "if rich { 31.0f32 } else { 15.0f32 }", put: "if rich { 23.0f32 } else { 7.0f32 }",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "an old pipeline cache crashes the game", file: "packages/pora_metal/mac/pora_metal.m", only: "darwin",
    find: "ctx.archive_loaded = (ctx.bin_archive != nil && archive_existed);", put: "",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "characters cast no shadow", file: "packages/pora_metal/mac/pora_metal.m", only: "darwin",
    find: "const bool small_shadows = is_esports && !is_smooth;", put: "const bool small_shadows = is_esports;",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "fire is seen through walls", file: "web/pora_renderer.js", only: "darwin",
    find: "if (!isCompetitive || isRich || flatLayer?.needsDepth()) {", put: "if (!isCompetitive) {",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "lamps cast no shadow", file: "packages/pora_game/scene.blood", only: "darwin",
    find: "[2048.0f32, 0.0002f32, lamps.to_f32(), 0.5f32]", put: "[2048.0f32, 0.0018f32, 0.0f32, 0.5f32]",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "lamps cast no shadow in the browser", file: "web/pora_renderer.js", only: "darwin",
    find: "if (isRich) rich.drawLamps(vsmPass);", put: "",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "corners are not darker in the browser", file: "web/pora_renderer.js", only: "darwin",
    find: "if (isRich) rich.findOpen(enc);", put: "",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "bright things do not glow", file: "packages/pora_game/scene.blood", only: "darwin",
    find: "1.0f32), 0.35f32]", put: "1.0f32), 0.0f32]",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "wet ground is dry in the browser", file: "web/pora_renderer.js", only: "darwin",
    find: "if ((zInt & 8) === 0) uCopy[66] = 0.0;", put: "uCopy[66] = 0.0;",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "moonlight leaks through walls", file: "out/shaders/arena_pbr.slang.wgsl", only: "darwin",
    find: "return saturate((lit_0 - 0.34000000357627869f) / 0.6600000262260437f);", put: "return lit_0;",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "statues lose their paint", file: "packages/pora_game/scene.blood", only: "darwin",
    find: "const SCULPTED: f32 = 15.5f32", put: "const SCULPTED: f32 = 0.5f32",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "the sky has no moon", file: "packages/pora_game/scene.blood", only: "darwin",
    find: "if s.clouds { 0.0f32 } else { -1.0f32 }", put: "-1.0f32",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "lamps lose sight of tall things", file: "packages/pora_game/lamps.blood",
    find: "(at, s.reach_of(size[3].to_u32()) * size[1])", put: "(at, 0.5f32 * size[1])",
    check: bloodTest("pora_game", "whole height") },
  { name: "characters slide on their feet", file: "packages/pora_actor/actor.blood",
    find: "if foot.held && stands && gap.len() < HOLD_REACH {", put: "if false && gap.len() < HOLD_REACH {",
    check: bloodTest("pora_actor", "feet stay on the ground") },
  { name: "the recorded run of an example does not win", file: "examples/acorn-moon/win.txt",
    find: "wait*100 D*102 ", put: "wait*100 D*60 ",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "the shooter example cannot be won", file: "examples/dead-orbit/game.blood",
    find: "const CORE_HP: f32 = 650.0f32", put: "const CORE_HP: f32 = 65000.0f32",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "light does not bounce", file: "packages/pora_metal/mac/pora_metal.m", only: "darwin",
    find: "[ce dispatchThreadgroups:MTLSizeMake(1, PORA_BOUNCE_TILES, 1)", put: "[ce dispatchThreadgroups:MTLSizeMake(1, 1, 1)",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "light does not bounce in the browser", file: "web/pora_renderer.js", only: "darwin",
    find: "pass.dispatchWorkgroups(1, BOUNCE_TILES, 1);", put: "",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "sunlight does not bounce", file: "packages/pora_metal/mac/pora_metal.m", only: "darwin",
    find: "[ce dispatchThreadgroups:MTLSizeMake(1, PORA_BOUNCE_TILES, 1)", put: "[ce dispatchThreadgroups:MTLSizeMake(1, PORA_LAMP_TILES, 1)",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "sunlight does not bounce in the browser", file: "web/pora_renderer.js", only: "darwin",
    find: "pass.dispatchWorkgroups(1, BOUNCE_TILES, 1);", put: "pass.dispatchWorkgroups(1, LAMP_COLS * LAMP_ROWS, 1);",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "the sun shines through thin walls", file: "packages/pora_game/scene.blood", only: "darwin",
    find: "[2048.0f32, 0.0002f32, lamps", put: "[2048.0f32, 0.0018f32, lamps",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "sunlight bounces in the color of what is hidden", file: "packages/pora_game/lamps.blood",
    find: "free[i] -= part", put: "free[i] -= 0.0f32 * part",
    check: bloodTest("pora_game", "each square of the sun") },
  { name: "the blind review shows which game a picture is from", file: "scripts/blind_review.mjs",
    find: "shots.push({ n, src:", put: "shots.push({ n, game, src:",
    check: ["node", "scripts/test_blind_review.mjs"] },
  { name: "bounced light has no color of its own", file: "packages/pora_game/lamps.blood",
    find: "if nearest[q] < 1.0e6f32 { colors[q] }", put: "if nearest[q] < 0.0f32 { colors[q] }",
    check: bloodTest("pora_game", "each quarter of a lamp") },
  { name: "the camera loses the hero at a wall", file: ".agents/skills/pora-engine/starters/action/game.blood",
    find: "const RAISE_MOST: f32 = 0.93f32", put: "const RAISE_MOST: f32 = 0.0f32",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "blood vanishes from the ground", file: ".agents/skills/pora-engine/starters/action/game.blood",
    find: "if many && g.stains[0].size <= 0.02f32", put: "if g.stains.len() > 0u64",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "a sword trail ends in a hard edge", file: "packages/pora_game/effects.blood",
    find: "color, [from, 0.0f32], [to, 0.0f32], 0.8f32)", put: "color, [from, from], [to, to], 0.8f32)",
    check: bloodTest("pora_game", "effects come first") },
  { name: "the steps of a sword swing do not move the character", file: "packages/pora_actor/actor.blood",
    find: "let next = if c.travels && !over {", put: "let next = if false && !over {",
    check: bloodTest("pora_actor", "stays under its body") },
  { name: "feet sink into the ground", file: "packages/pora_actor/actor.blood",
    find: "off.y += std.f32.max(-p.pos[17u64 + s * 4u64].y, 0.0f32)", put: "off.y += 0.0f32",
    check: bloodTest("pora_actor", "stays under its body") },
  { name: "a life bar shrinks towards its middle", file: "packages/pora_game/flat.blood",
    find: "off_x: room * (k - 1.0f32) * 0.5f32", put: "off_x: 0.0f32",
    check: bloodTest("pora_game", "a gauge empties") },
  { name: "a broken pillar hides the hero", file: ".agents/skills/pora-engine/starters/action/game.blood",
    find: " || covered(belt, p) {", put: " {",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "carved letters have no smooth edge", file: "packages/pora_game/carved.blood",
    find: "0.5f32 - d / (CARVED_REACH * 2.0f32)", put: "0.5f32 - d * 100.0f32",
    check: bloodTest("pora_game", "carved letters are smooth") },
  { name: "loot stays on the ground", file: ".agents/skills/pora-engine/starters/action/powers.blood",
    find: "const GRASP: f32 = 1.1f32", put: "const GRASP: f32 = 0.0f32",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "the hero's fire burns nobody", file: ".agents/skills/pora-engine/starters/action/powers.blood",
    find: "d > before && d <= r.far { g.wound(", put: "d > before && d <= before { g.wound(",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "the gate to the hall stays shut", file: ".agents/skills/pora-engine/starters/action/game.blood",
    find: "g.gate + DT / 3.0f32", put: "g.gate + DT * 0.0f32",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "blood is built in the middle of a fight", file: ".agents/skills/pora-engine/starters/action/game.blood",
    find: `        let _ = s.figure("blood", blood)\n`, put: "",
    check: ["node", "scripts/test_new_game.mjs"] },
  { name: "walkers do not see walls", file: "packages/pora_game/paths.blood",
    find: "if !g.open_cell(cx, cz) { return false }", put: "if false { return false }",
    check: bloodTest("pora_game", "around a wall by a short way") },
  { name: "one strike hits again and again", file: "packages/pora_actor/actor.blood",
    find: "a.landed = !c.loops && before <= c.hit.to_f32() &&", put: "a.landed = !c.loops &&",
    check: bloodTest("pora_actor", "a strike lands once") },
  { name: "the legs of a character grow together", file: "packages/pora_actor/figure_mesh.blood",
    find: "{ 0.012f32 + l.melt * 0.4f32", put: "{ -0.05f32 + l.melt * 0.4f32",
    check: bloodTest("pora_actor", "legs do not grow together") },
  { name: "a late player never catches up", file: "packages/pora_net/net_session.blood",
    find: "let most = std.f32.min(0.1f32, 0.02f32 + far_ms * 0.0005f32)", put: "let most = 0.02f32",
    check: bloodTest("pora_net", "quarter of a second") },
  { name: "a stack forgets what it carries", file: "packages/pora_game/physics.blood",
    find: "{ c.push = w.touches[t].push;", put: "{",
    check: bloodTest("pora_game", "tower") },
  { name: "traced light bounces only once", file: "shaders/scene_traced.slang", only: "darwin",
    find: "if (par.turn.y == 2u && par.turn.x == 0u && par.turn.w == RENEWALS) return", put: "if (par.turn.w <= RENEWALS) return",
    check: RAYS },
  { name: "traced light comes through walls", file: "shaders/scene_traced.slang", only: "darwin",
    find: "if (w[k] > 0.0 && !blocked(p, to / max(far, 1e-4), far)) {", put: "if (w[k] > 0.0) {",
    check: RAYS },
  { name: "glowing things light nothing", file: "shaders/scene_traced.slang", only: "darwin",
    find: "float3 bounce = glow_by_chance(p, s.n, seed);", put: "float3 bounce = float3(0.0, 0.0, 0.0);",
    check: RAYS },
  { name: "the traced sun has hard shadows", file: "shaders/scene_traced.slang", only: "darwin",
    find: "SUN_SIZE = 0.012;", put: "SUN_SIZE = 0.0;",
    check: RAYS },
  { name: "traced lamps have hard shadows", file: "shaders/scene_traced.slang", only: "darwin",
    find: "LAMP_SIZE_M = 0.10;", put: "LAMP_SIZE_M = 0.001;",
    check: RAYS },
  { name: "mirrored things have no color of their own", file: "shaders/scene_traced.slang", only: "darwin",
    find: "float3 light = o.albedo * (direct_by_chance", put: "float3 light = luma(o.albedo) * (direct_by_chance",
    check: RAYS },
  { name: "rays meet characters in their rest pose", file: "shaders/scene_traced.slang", only: "darwin",
    find: "o.pos = float4(p, 1.0);", put: "o.pos = float4(v.pos_u.xyz, 1.0);",
    check: RAYS },
  { name: "a running game loses traced light", file: "shaders/scene_traced.slang", only: "darwin",
    find: "            // What this texel did not ask for, its neighbours know\n", put: "            if (na > 0.0h) o.bounce = min(o.bounce, (float4)a1);\n",
    check: RAYS },
  { name: "still traced light flickers", file: "shaders/scene_traced.slang", only: "darwin",
    find: "LONG_BOUNCE = 16.0", put: "LONG_BOUNCE = 1.0",
    check: RAYS },
  { name: "single pixels flash at outlines", file: "shaders/arena_pbr.slang", only: "darwin",
    find: "struct VSOut {\n", put: "#define centroid\nstruct VSOut {\n",
    check: RAYS },
  { name: "corners are darkened twice", file: "shaders/arena_pbr.slang", only: "darwin",
    find: "+ bounce * (has_rays() ? 1.0 : open);", put: "+ bounce * open;",
    check: RAYS },
  { name: "the game hides that it does not trace rays", file: "packages/pora_game_native/run.blood", only: "darwin",
    find: "if scene.is_rich() { \"\\\"rich\\\"\" }", put: "if scene.is_rich() { \"\\\"traced\\\"\" }",
    check: RAYS },
  { name: "the game hides which denoiser it uses", file: "packages/pora_game_native/run.blood", only: "darwin",
    find: "\\\"denoiser\\\":\\\"$denoiser\\\"", put: "\\\"denoiser\\\":\\\"own\\\"",
    check: RAYS },
  { name: "MetalFX does not know how characters move", file: "packages/pora_metal/mac/pora_denoise.h", only: "darwin",
    find: "*to = found ? *found : *n;", put: "found = NULL; *to = *n;",
    check: RAYS },
  { name: "MetalFX gets pictures that are too dark", file: "shaders/arena_traced.slang", only: "darwin",
    find: "o.color = float4(flat_light(inp.seen, look), 0.0);", put: "o.color = float4(flat_light(inp.seen, look) * 0.7, 0.0);",
    check: RAYS },
  { name: "frames are timed at another size than asked for", file: "packages/pora_metal/mac/pora_metal.m", only: "darwin",
    find: ": box->unshown_w;", put: ": box->unshown_w * 2u;",
    check: RAYS },
  { name: "characters cast no shadow on Windows", file: `${DX12}game.c`, only: "win32",
    find: "    see_skin(s, f);\n    read_piece(s, 2u", put: "    read_piece(s, 2u",
    check: LOOK },
  { name: "lamps cast no shadow on Windows", file: `${DX12}game.c`, only: "win32",
    find: "if (rich && g.lamp_draw_count > 0u) {", put: "if (false) {",
    check: LOOK },
  { name: "light does not bounce on Windows", file: `${DX12}game.c`, only: "win32",
    find: "    run(C_BOUNCE, s, f->uniforms, 1u, BOUNCE_TILES, 1u);\n", put: "",
    check: LOOK },
  { name: "cells disagree about a shared corner on Windows", file: "shaders/arena_pbr.slang", only: "win32",
    find: "precise float2 q = frac(p * float2(127.1, 311.7));\n    q += dot(q, q + 34.23);\n    precise float h", put: "float2 q = frac(p * float2(127.1, 311.7));\n    q += dot(q, q + 34.23);\n    float h",
    check: SHADERS },
  { name: "a short press of a key is lost on Windows", file: `${DX12}window.h`, only: "win32",
    find: "w->tapped[key] |= down;", put: "",
    check: WINDOW },
  { name: "the mouse does not turn the player on Windows", file: `${DX12}window.h`, only: "win32",
    find: "        w->dx += (float)m->lLastX;\n", put: "",
    check: WINDOW },
  { name: "the mute key moves the player on Windows", file: `${DX12}window.h`, only: "win32",
    find: ">> 16u) & 0x1FFu;", put: ">> 16u) & 0xFFu;",
    check: WINDOW },
  { name: "closing the window does not end the game on Windows", file: `${DX12}window.h`, only: "win32",
    find: "case WM_CLOSE: w->quit = true; return 0;", put: "case WM_CLOSE: return 0;",
    check: WINDOW },
  { name: "rays meet every character in the pose of the first on Windows", file: `${DX12}trace.h`, only: "win32",
    find: "((bits >> 12u) & 0xFFFu) - 1u, actor_add[a] };", put: "0u, actor_add[a] };",
    check: RAY_PART("shapes") },
  { name: "glowing things light nothing on Windows", file: `${DX12}trace.h`, only: "win32",
    find: "chosen, glowing);\n", put: "chosen, glowing) * 0u;\n",
    check: RAY_PART("rooms") },
  { name: "traced light is not smoothed on Windows", file: `${DX12}trace.h`, only: "win32",
    find: "const uint32_t gap[4] = { 1u << k,", put: "const uint32_t gap[4] = { 0u,",
    check: RAY_PART("sun running") },
];

const onlyMatch = process.argv[2] === "--match"; // only look whether each break still fits the code: seconds
const filter = onlyMatch ? "" : process.argv[2] || "";
const todo = BREAKS.filter((b) => new RegExp(filter).test(b.name) && (!b.only || b.only === process.platform));
if (todo.length === 0) { console.error(`no break matches "${filter}"`); process.exit(2); }

// Before the slow part: every break must still match the code it breaks
const stale = todo.filter((b) => {
  const file = path.join(ROOT, b.file);
  return !fs.existsSync(file) || fs.readFileSync(file, "utf8").split(b.find).length !== 2;
});
if (stale.length) {
  for (const b of stale) console.log(`FAIL    ${b.name}\n        no longer matches ${b.file}; update prove_gates.mjs`);
  process.exit(1);
}

if (onlyMatch) { console.log(`ok: all ${todo.length} breaks still match the code`); process.exit(0); }

// Nested one level down so a break that escapes the project still lands in our own folder
const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pora-gates-"));
const tmp = path.join(tmpRoot, "engine");
fs.mkdirSync(tmp);
const NOT_COPIED = new Set([".git", "out", "node_modules"]);
const env = { ...process.env, PLAYWRIGHT_PATH: PLAYWRIGHT };
function run(cmd) {
  const r = spawnSync(cmd[0], cmd.slice(1), { cwd: tmp, env, encoding: "utf8", timeout: 600000 });
  const out = `${r.stdout || ""}${r.stderr || ""}`;
  // Tests that did not run prove nothing, in either direction
  const c = /picked=(\d+) executed=(\d+).*refused=(\d+)/.exec(out);
  const built = !r.error && !r.signal && !/Command failed: blood build|does not build:|native link failed/.test(out);
  const ran = built && (cmd[0] !== "blood" || (c !== null && +c[1] > 0 && c[1] === c[2] && c[3] === "0"));
  return { pass: r.status === 0 && ran, ran, out };
}

let missed = 0;
try {
  for (const e of fs.readdirSync(ROOT)) {
    if (!NOT_COPIED.has(e)) fs.cpSync(path.join(ROOT, e), path.join(tmp, e), { recursive: true, mode: fs.constants.COPYFILE_FICLONE });
  }
  // The shader check needs the compiled shaders (step 1 of verify_all.sh)
  const shaders = path.join(ROOT, "out", "shaders");
  if (fs.existsSync(shaders)) fs.cpSync(shaders, path.join(tmp, "out", "shaders"), { recursive: true, mode: fs.constants.COPYFILE_FICLONE });
  const pora = path.join(ROOT, "out", `pora${EXE}`);
  if (fs.existsSync(pora)) fs.cpSync(pora, path.join(tmp, "out", `pora${EXE}`), { mode: fs.constants.COPYFILE_FICLONE });
  const clean = new Map();
  for (const b of todo) {
    const key = b.check.join(" ");
    if (!clean.has(key)) clean.set(key, run(b.check));
    const base = clean.get(key);
    const file = path.join(tmp, b.file);
    const src = fs.readFileSync(file, "utf8");
    let verdict, why = "";
    if (!base.pass) verdict = `check fails on the healthy build: ${key}\n${base.out.slice(-600)}`;
    else {
      fs.writeFileSync(file, src.replace(b.find, () => b.put));
      const broken = run(b.check);
      fs.writeFileSync(file, src);
      why = (/^.*(Error|FAIL|panicked)\b.*$/m.exec(broken.out)?.[0] ?? broken.out.trim().split("\n").at(-1)).trim().slice(0, 200);
      if (!broken.ran) verdict = `broken build did not run, so nothing was proven:\n${broken.out.slice(-600)}`;
      else if (broken.pass) verdict = `NOT CAUGHT by: ${key}`;
    }
    if (verdict) missed++;
    if (!verdict) console.log(`        ${why}`);
    console.log(`${verdict ? "FAIL  " : "caught"}  ${b.name}${verdict ? `\n        ${verdict}` : ""}`);
  }
} finally {
  fs.rmSync(tmpRoot, { recursive: true, force: true });
}
console.log(missed ? `${missed} of ${todo.length} broken builds were not proven caught` : `ok: all ${todo.length} broken builds caught`);
process.exit(missed ? 1 : 0);
