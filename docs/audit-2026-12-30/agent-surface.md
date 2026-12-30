# Can an AI agent build ANY game with Pora Engine? Evidence report

Clone at 45a39c4, Apple M5 Pro (18 cores), Blood 0.0.25, load average 6-9 from unrelated builds. Date 2026-12-30.
Paths are relative to `scratchpad/engine-clone` unless noted. Evidence images and MCP logs: `scratchpad/reports/evidence/`.
**[RAN]** = executed here. **[READ]** = source inspection only.

## 1. Verdict

There is a reusable renderer and a fast compiler, but no general-purpose game engine above them. The CLI, all gameplay-facing MCP tools, hot reload and the web build are bound to `ArenaGame`.

| Genre | Through CLI/MCP | By writing Blood against `pora_rhi` + `pora_metal` | Basis |
|---|---|---|---|
| 2D platformer | Impossible | Works as a prototype: sprites are voxels, no textures/text/alpha | RAN |
| FPS | Impossible | Works as a prototype: gun cannot pitch, no mouse-look input, no overlay | RAN |
| TPS | Only by re-aiming the ARPG camera | Camera is easy; character/animation/controller are ARPG-specific | ARPG re-aim RAN; rest READ |
| ARPG | Only the bundled one, lightly re-dressed | Edit `pora_rpg`/`pora_game_survivors` directly | RAN |

No engine source was modified for either experiment. The entire `ArenaGame`/CLI/MCP layer was bypassed.

## 2. Experiment A: 2D platformer [RAN]

Files: `packages/xp_kit/kit.blood` (126 lines of scene/camera/cube glue the engine lacks), `packages/xp_platformer/{game,main}.blood` (233 lines).
It has a tile map, gravity, jump, camera follow, coins, scripted input (`".20 R20 RJ34"`), PNG output, JSON state and one passing unit test.
Result: `evidence/platformer_final.png` (tick 94, landed on the platform, 1 coin collected).
Command, from the repo root: `../exp/plat out.png ".20 R20 RJ34 .20" 40 0 1 1`.

What the engine forced (`evidence/gridA.png`: top-left naive, top-right 40 slots + Nanite, bottom-left mesh id 0 without Nanite, bottom-right working config):

1. **The renderer injects ARPG scenery into every game that uses the Nanite path.** The naive render has boulders and bushes made from *my* cube mesh; stats report 246 injected instances. `use_pcg` is on whenever Nanite is on (`pora_metal.m:1874`), `pcg_flags = 1u` is hardcoded (`:241`), and ids fall back to meshes 0/1/2 for small pools (`:226-228`). The shader has a disable bit (`pcg_scatter.slang`, `mesh_ids.w & 2`) that no API sets. The same code is in `pora_vulkan.c:273-286` and `pora_dx12.c:269-282` [READ].
2. **Mesh ids are semantic.** Ids 0-2 are shaded as terrain, 3 as water, 4 as hero, and so on (`nanite_shade.slang:510-511, 868-1027`; `arena_pbr.slang:439`). My mesh at id 0 rendered as grey rock, ignoring its color. `is_dynamic_mesh_id` / `is_vsm_skip_mesh_id` hardcode more ids (`pora_metal.m:269-277`). Workaround: burn 40 dummy mesh slots of the 64 available (`rhi.blood:8`).
3. **Orthographic projection works, but Nanite culling assumes perspective.** With ortho + Nanite the hero vanished: small clusters are dropped by `proj_diam_px < 2.4`, computed from camera distance (`nanite_cull.slang:206-208`). The same scene in perspective + Nanite shows the hero. Cause inferred from code plus that comparison, not from a shader patch.
4. **No sprite, tilemap, 2D, text, font or UI path** [READ: repo grep]. `ortho_rh_zo` exists for shadows (`math.blood:195`). A 5x7 glyph table exists only for contact-sheet labels (`png_grid.blood`). The ARPG HUD is web-only. I drew each sprite pixel as a cube, against a 4,096-instance cap (`rhi.blood:9`).
5. **No unlit/flat mode.** The sky always draws clouds and a sun; colors go through lighting and tonemapping.
6. **Textures**: a 16-material atlas (`rhi.blood:18`) whose material slots override albedo with ARPG constants (`nanite_shade.slang:843-935`).

Configuration that works: 40 reserved slots, no Nanite upload, "esports" preset.

## 3. Experiment B: minimal FPS [RAN]

File: `packages/xp_fps/main.blood` (179 lines). Box room, gun, muzzle flash and light, crosshair, 3 targets, hitscan through `pora_physics.PhysicsWorld.raycast`. The scripted test hits 3/3. Result: `evidence/F_fire.png`, variants in `evidence/gridF.png`. Not blocked, but limited:

- **Instances rotate about Y only** (`DrawInstance.pos_yaw`, `rhi.blood:655-667`; the RT transform in `pora_metal.m` also uses yaw only). At 30 degrees pitch the gun visibly detaches from the view. Bone palettes might work around this; not tried.
- **No mouse-look input.** `WindowInput` has move_x/z, dash, absolute cursor NDC and RPG commands (`metal.blood:84-100`): no mouse delta, pointer lock, raw key state or gamepad. Number keys switch debug views and Tab sends an RPG command (`pora_metal.m`, `pora_metal_win_poll`). An interactive FPS needs changes here. [READ; no window opened]
- **No overlay or view-model pass**, so gun and crosshair are world geometry.
- `PhysicsWorld`: all shapes collide as AABBs, one flat floor, O(n^2) pairs, no remove_body, raycast has no ignore filter, `layer_mask` is never read, no character controller (`physics.blood:59-235`) [READ, partly hit in use]. Jolt has bindings but no package depends on it.
- The Nanite path shows a hard horizontal color break across the floor that the forward path does not. Cause not determined.

## 4. Failure found on the way: wrong working directory silently degrades rendering [RAN]

Shaders load from cwd-relative `out/shaders` (`pora_metal.m:821, 1074-1093`). From any other directory the renderer drops to a fallback pipeline and still reports `"ok":true`. For `out/pora render`, `render_flags` went from 253855 to 32768 and `nanite_*` to 0 (`evidence/pora_other_cwd.png`). A shipped game would hit this, and an agent would not be told.

## 5. Agent surface

### 5.1 MCP: 21 tools (README and AGENT_FIRST_DESIGN say 17) [RAN, all 21 called]

| Tool | What it really does | Arbitrary game? |
|---|---|---|
| pora_scene_lint | Lints a fixed 5-node scene. Same answer before and after spawns and level loads, even when `export_scene` said `lint_passed:false` (`main.blood:23-24`) | No, **misleading** |
| pora_playtest | Runs a fresh ArenaGame walking in circles. `enemies` is discarded (`arena.blood:618`): 5 and 200 gave identical results. No input script | No, **dead parameter** |
| pora_render_frame | Real render of ArenaGame + session level. No camera arguments. Returns a path, not an image | No |
| pora_capture_grid | Real 4-pass contact sheet of a fresh ArenaGame | No |
| pora_query_spatial | Queries a new ArenaGame each call (`agent_tools.blood:1165`). A wall just spawned at (5,5) was not found | No, **misleading** |
| pora_scene_mutate | Weather, sun, fog, camera offsets, undo. Works | ARPG only |
| pora_load_level | Real, but always adds to an ARPG biome (218 base props). Unknown keys are ignored: `"prefabs"` instead of `"placements"` returned ok with 0 placements | ARPG only |
| pora_spawn_prefab | 11 fixed kinds. Placements are appended to draw instances (`level_tools.blood:779-810`); I found no collision or AI hookup. `cover_wall` draws a boulder, `banner_standard` a pillar (`level_api.blood:308-321`) | ARPG only, visual |
| pora_export_scene | Real JSON export of the level session | ARPG only |
| pora_arpg_inspect / pora_arpg_action | Real, deterministic, good state JSON; separate world from the other tools | ARPG only |
| pora_reload | Real (section 6), hardcoded to `pora_hot_tick` + ArenaGame (`hot_session.blood:6-15`) | ARPG only |
| pora_net_inspect | Real two-peer rollback simulation. Unknown transport silently becomes WebRTC; asked for 15% loss, reported 0.0 | ARPG only |
| pora_perf_report | Real multi-frame timings | ARPG only |
| pora_streaming_stats | Measured and fixed-workload numbers mixed, not tied to user content | No |
| pora_zoom_audit | Real sweep; but `crack_pixels` is a hardcoded 0 (see note) | ARPG only |
| pora_import_glb | Real cook of my GLB. Using a single-mesh pack **replaces the ruined pillar** (`arena.blood`, `load_asset_pack_bytes`), and tinted other props sharing the material (`evidence/gridL.png`, bottom-left) | Cooking yes, use no |
| pora_visual_audit / pora_compare_renders | Real `uidiff` calls on any PNG. A missing file gives an empty message | **Yes** |
| pora_shader_check | Real slangc compile | **Yes** |
| pora_emit_abi | Real | Yes (engine dev) |

Note: `crack_pixels` is the literal `0` in the output string at `wave8_tools.blood:524` [READ]. It is not a measurement, so it can never report a crack.

There is no single "live game": lint, playtest, spatial query, ARPG state, reload state and level session are separate worlds. An agent cannot act in one tool and observe the result in the others.

### 5.2 CLI [RAN in part]
- `--help` returns "unknown command"; `render --help` ignores the flag and runs a full default render.
- Unknown flags and unknown modes are accepted (`nosuchmode` rendered beauty and returned ok).
- `--cam-dist/yaw/pitch` give a usable third-person framing of the demo (`evidence/fpcam.png`); pitch and distance are clamped, so no first person (`location_lighting.blood`, `apply_camera_mutation_on_terrain_seeded`).

### 5.3 Missing tools
Create project; define entity/component/script; import texture, audio, or animation into a chosen slot; input script; step/pause/inspect/set state of a user game; screenshot from an arbitrary camera, returned as an image; UI/text authoring; build, package and share.

Supporting gaps [READ]: `SfxKind` is 9 fixed sounds with no audio file loading (`audio.blood:8-18`); GLB skins parse, but I found no glTF animation import; skeletons are 16-joint ARPG archetypes (`skeleton.blood:585-620`); `pora_ecs` is used outside its package only for `FixedClock`; the web build constructs ArenaGame (`web.blood:124`).

A project outside the repo cannot depend on engine packages by path: "does not resolve to a workspace member" [RAN]. Git dependencies were not tried. The docs have no "make a new game" guide.

## 6. Inner loop [RAN]

| Step | Wall time |
|---|---|
| `blood check`, whole workspace, fresh store | 1.5-2.0 s |
| `blood check`, nothing changed / after one-line edit | 0.03 s / 0.05-0.08 s |
| Platformer: dev rebuild after one-line edit | 0.6-0.9 s |
| Platformer: `blood test --guard` after edit | 3.2-3.5 s |
| Platformer: start to written 720p PNG | 0.18-0.28 s |
| Platformer: release build / binary size | 1.9 s / 440 KB |
| Engine CLI: release build, fresh store and cache | 4.7 s |
| Engine CLI: after one-line gameplay edit, dev / release | 1.7 s / 1.7 s |
| `pora render`, start to PNG: 720p 5 ticks / 1080p 90 ticks | 0.61 s / 0.72 s |
| MCP `pora_reload`, total | 0.7-0.9 s (first 1.2-1.6 s); compile 0.6-0.9 s, swap 0.06-0.18 s |

Single runs on a loaded machine. Edit to new frame is about 1 s without hot reload.

Hot reload:
- **Works for edited ARPG code.** Tripling hero speed mid-session moved the hero 8.4 m in 30 ticks versus 2.9 m in the control, with state kept.
- Compile errors come back with file:line and the session survives.
- Changing the state struct returns `ok:false, state_preserved:false` with no reason; reverting recovers.
- **Does not work for a user's game**: package, entry point and state type are hardcoded, and the step signature is fixed to `(state, dt, move_x, move_z, dash)` (`hot.blood:13`).
- The "~30 ms reload" in the docs matches an incremental `blood check`, not a reload.

## 7. Blood as the scripting language

Compile rounds: platformer + kit (359 lines) clean on the 3rd check; FPS (179 lines) on the 2nd. Mistakes: byte literals (`b'x'`), an unhandled `NotFound` from `Vec.remove`, and storing closures in variables. No runtime crashes; both game tests passed first time. This followed reading `blood guide` and engine code, so a cold start would be worse.

Good: errors give file:line, the rule and usually the fix; `blood guide <topic>` is offline and compact; checks are near-instant; tests are built in; determinism is easy.
Weak: numeric suffixes everywhere (`0.5f32`); capturing closures cannot be stored, which hurts callbacks and event handlers; `needs`/`fails` add ceremony; no ecosystem.

Judgment, not measured:

| | LLM prior knowledge | Edit loop | Catches errors early | Game ecosystem |
|---|---|---|---|---|
| TypeScript | Excellent | Excellent | Good | Large (web) |
| Lua | Good | Excellent | Poor | Good |
| C# | Excellent | Good | Good | Largest (Unity, Godot) |
| Rust | Good | Slow | Excellent | Moderate |
| Blood | Little; relies on the guide | Excellent | Excellent | None |

Blood is a sound engine language and tolerable for gameplay. For fast LLM-written gameplay, TypeScript or C# would need fewer rounds and less text. The missing game API is a much bigger problem than the language.

## 8. Ranked blockers

1. No game abstraction: CLI, MCP, reload and web all hardcode ArenaGame.
2. ARPG content inside the renderer: forced scatter, semantic mesh ids, material overrides.
3. Agent tools that mislead: fixed lint, ignored parameters, disconnected worlds, `ok:true` on degraded or mistyped input.
4. No 2D, text, UI or overlay path.
5. Input is ARPG-shaped: no raw keys, mouse delta or gamepad.
6. No route from imported assets (mesh, texture, audio, animation) to a user's game.
7. Yaw-only instance transforms.
8. cwd-relative shaders; no packaging or export.

## 9. Worth keeping

- The compile/check/test loop.
- `render_frame_png(uniforms, instances, lights)`: generic, headless, quick to start, returns timings.
- `GpuMeshPool` and the GLB cooker.
- The lit 3D look: the FPS room had shadows, point lights and bloom with little setup.
- State-preserving reload, once made generic.
- Deterministic stepping, `pora_arpg_inspect`-style state JSON, `uidiff` integration, diagnostic modes.

## 10. Smallest changes that would alter the verdict

1. A `Game` interface (init, step(input), draw(scene), inspect) that CLI, MCP, reload and web all accept.
2. Per-mesh/material flags instead of mesh-id checks; scatter off by default.
3. A full transform per instance, plus an unlit sprite/text overlay pass.
4. Raw input state plus a script format shared by playtest and render.
5. One persistent session behind all MCP tools; reject unknown keys, flags and modes; return images.
6. Shaders embedded or located relative to the executable, and a hard error if missing.

## 11. Not tested

Interactive windows, Vulkan, DX12, browser runtime, audio output, a TPS prototype, `verify_all.sh`. Known ARPG animation, model and video issues were excluded as instructed.
