# Pora Engine runtime audit (non-rendering)

Scope: ECS, jobs, IO, world, physics, animation, audio, net, RPG, hot reload, web, MCP, tests.
Machine: Apple M5 Pro, 18 cores, 48 GB. Release build. Load average was about 5-8 during benchmarks, so treat tails as indicative.
Tags: **[RAN]** = I executed it and measured. **[READ]** = from source only.

## 1. Verdict

There is one real, playable, deterministic Diablo-like (4 heroes, 48 enemy slots, one 512 m basin) with real rollback co-op in the browser. There is no general engine under it. The ECS, Jolt and NVMe IO are not connected to the game, and asset import is limited to swapping one prop. Several headline claims are renamed simple techniques, and the main gate mostly checks numbers the engine reports about itself.

## 2. Subsystems

| Package | Verdict | Live? | Hard caps | Reusable for other genres |
|---|---|---|---|---|
| pora_ecs | SIMPLIFIED: entity pool, one hard-coded `Body` sparse set. No archetypes, queries or systems | Only `FixedClock` (play.blood) | One component type | Clock yes; ECS needs writing |
| pora_jobs | REAL work-stealing pool (C11 atomics, pthreads) with 3-5 fixed C kernels | Yes, but slows the game | Fixed kernels; no user jobs | Pool core yes; API no |
| pora_io (.ppak, LZ4) | REAL, well bounds-checked | Yes, on RAM bytes | - | Yes |
| pora_io_native (NVMe) | REAL uncached pread / io_uring, synchronous. MTLIO only probed | Orphaned: one 8 KB stats probe | - | Yes, once wired |
| pora_world | MISLABELLED: sector paging of synthetic clusters; output is telemetry, never drawn | Ticks, no visible effect | Hero clamped to +/-256 m | Little |
| pora_physics | SIMPLIFIED: box chunks, cape XPBD, ragdoll/VFX | Yes | 24 props, 96 chunks, one flat floor plane | Cape/XPBD perhaps |
| pora_physics_jolt | REAL wrapper, 5 tests | Orphaned: no importer | - | Yes: best physics route |
| pora_anim | Matching algorithm REAL; data is 224 synthesised frames, 16 joints | Yes | 224 frames, 13 action tags, 1 skeleton | Matcher and IK yes; needs clip import |
| pora_audio | SIMPLIFIED: 9 synthesised effects, segment occlusion, FDN reverb. `MA_NO_DECODING`, so it cannot play files | Yes (browser has separate JS code) | 9 sounds | Mixer path only |
| pora_net | REAL codec, RFC 6455 frames, clock sync | Yes | 4 players | Mostly |
| pora_net_native | REAL ws client; no TLS | Connects, but peers are not drawn | - | Yes |
| pora_rpg | REAL game rules and real GGPO-style rollback | Yes | 4 heroes, 48 enemies, 32 hazards, 32 loot, 16 inventory | Rollback pattern yes; rules no |
| pora_game_survivors | REAL monolith (`ArenaGame`, 29 KB struct) | Yes | 4096 draw instances, 1024 bones, 64 audio events | No |
| pora_hot / pora_hot_tick | REAL dylib swap, lossy ABI | Yes (key R) | State layout must match | Mechanism yes |
| pora_web | REAL WASM build | Yes | u32 seed | Shell only |
| sim_fuzz | REAL property fuzz, 23 tests pass | Tests only | - | Yes |

## 3. Claims against reality

- **500+ FPS**: false here. [RAN] Offscreen 1080p beauty GPU p50 11.84 ms, p99 15.88 ms, about 84 FPS. Browser 1080p in headless Chrome: 46-48 FPS.
- **Zero stutter**: false. [RAN] Location swap and seed reroll each block the frame thread about 16-17 ms. The multi-threaded path adds 4-10 ms spikes. In-game reload runs `blood build` synchronously on the frame thread [READ].
- **NVMe streaming**: mislabelled. [READ] `ArenaGame.new` synthesises a pack in RAM for the 3x3 centre sectors and "streams" from it.
- **16 km world**: mislabelled. [READ] A 64x64 table of 256 m sectors; play is clamped to a 512 m basin.
- **Jolt**: not used by the game. [READ]
- **Motion matching**: real search over 224 procedurally generated frames; no captured or imported motion. [READ]
- **Voronoi destruction**: jittered 2x3x2 to 2x4x2 box grid. [READ]
- **Ray-traced acoustics**: one segment test per occluder per sound. No reflections or paths. Occluders are built once and stay stale after a location change. [READ]
- **Rollback, zero desync**: mechanism works. [RAN] 73 rollbacks at 90 ms RTT, checksums equal (I requested 12% loss, but the tool reported 0.0, so loss handling is not confirmed). But native and browser seeds differ in width (section 7), and desync is only counted, never repaired. [READ]
- **Instant respawn**: true. [RAN] 0.008 ms.
- **Hot reload**: state survives, but the new code path loses most input (section 7). [READ]

## 4. General architecture

| Need | State |
|---|---|
| Entities, components, systems | Unused one-component ECS. Game state is fixed arrays in `CoopArpgState` (7,304 B) |
| Scenes, prefabs | JSON levels and 11 prefab kinds. Placements only append draw instances and lights (level_tools.blood:778-808): no collision, no enemy spawning |
| `initial_enemies` | Ignored (arena.blood:618). [RAN] Request 260, get 35 |
| Asset import | `import-glb` then `pora render --asset-pack` works, but only one imported mesh and texture, always replacing the ruined shrine pillar (arena.blood:1802-1830). [RAN] A triangle GLB cooked and rendered. `pora play --asset-pack` accepts the flag and never loads the pack: the loader's only caller is the render command (main.blood:433). Skins are parsed but unused; animation clips are not parsed |
| Events | One 64-entry audio event list |
| Save/load | None. Only in-memory checkpoints |
| UI | Hard-coded ARPG HUD, written separately for native and browser |
| Input mapping | Hard-coded keys, no gamepad, no rebinding |
| Audio files | Not possible (decoding compiled out) |
| Scripting | None; the hot dylib is the nearest thing |
| Collision, navigation | Walkability test on analytic terrain. No navmesh. No enemy-enemy or prop collision |

**What several games would need**
1. A game interface: `init / step(inputs, dt) / extract(render world) / snapshot / restore`, with `play.blood`, `web.blood`, hot reload, rollback and MCP all using it instead of `ArenaGame`.
2. A real component store with queries and stable serialisation. That also provides save/load and rollback.
3. An asset registry: glTF meshes, skeletons, clips, textures and audio files, by ID, at run time.
4. Jolt behind a physics interface with characters, triggers and queries; then navigation.
5. Data-driven input, UI and audio, and scenes that create entities rather than draw calls.
6. A second, unlike game (for example a small platformer) as the acceptance test.

## 5. CPU cost [RAN]

| Item | Result |
|---|---|
| Serial `step` | mean 133 us, p99 169, max 225 |
| Serial extract | mean 78 us, p99 154, max 364 |
| ARPG rules tick (default game) | 5.8 us; checksum 0.35 us; state copy 0.08 us |
| Cape cloth | 33.5 us |
| Foot IK / motion match | 3.3 us / 0.69 us |
| Rollback, depth 8 | mean 80 us, p99 116 us |
| ECS 100k spawn+insert / get | 493 us / 134 us |

**Live game by thread count** (mean step / extract, us): 1: 135/74. 2: 153/72. 4: 151/76. 6: 155/80. 8: 166/89. 12: 181/116. Threads make this game slower, with isolated 4-10 ms spikes.

**Pose+IK kernel** (us, serial / 4 / 16 threads): 128 actors 406/135/188; 512: 1695/493/300; 2048: 6855/1853/936; 16384: 51157/13694/5656. Parallelism pays from roughly 128 actors; the game has at most 52. Sim, extract and present run in sequence; nothing is pipelined [READ].

**Beyond the 48-enemy cap.** I raised the cap in a separate copy, all enemies active near 4 attacking heroes, 600 ticks, rules tick only:

| Enemies | State | Tick mean | Tick p99 | Checksum |
|---|---|---|---|---|
| 48 | 7.3 KB | 25 us | 30 us | 0.46 us |
| 256 | 19.8 KB | 121 us | 132 us | 1.9 us |
| 1000 | 64.4 KB | 452 us | 548 us | 7.0 us |
| 4000 | 244 KB | 1335 us | 2284 us | 27.7 us |

The rules scale about linearly, so the cap is a design choice and not a CPU limit. A 48-tick rollback at 1000 enemies would cost about 22 ms (calculated), so rollback bounds crowd size. Enemies do not separate: 24 pairs were within 0.3 m after 10 s at N=48, 20,299 pairs at N=1000.

## 6. Startup, load and stutter

- [RAN] Native offscreen process to PNG: 2.25 s first run, 0.66 s warm. About 530-540 ms of construction is procedural mesh/texture cooking on every launch.
- [RAN] Browser, local server, headless Chrome: first canvas frame 430 ms, then 244 ms. Longest frame gap 283 ms on the first run.
- [RAN] Browser payload: about 4.99 MB raw, 2.9 MB gzipped. WASM is 239 KB (107 KB gzipped); the asset pack is 3.87 MB.
- [RAN] WASM step+extract in Node: mean 0.275 ms, p99 0.367 ms.
- [READ] `FixedClock.alpha()` is unused, so a 60 Hz simulation will judder on a 120 Hz display.
- Not run: `pora play`. It opens a visible window, which my instructions excluded. Native in-window frame pacing is therefore unmeasured.

## 7. Bugs, ranked

**Critical**
1. **Browser solo speed follows frame rate.** web/pora_webgpu.js:4653 steps once per animation frame and each call advances a fixed 1/60 s. [RAN] WASM ticks in 3 s: 90 at 30 Hz, 180 at 60, 432 at 144, 720 at 240. [RAN] In headless Chrome at 1080p the sim ran 46-48 steps/s, about 20% slow. Fix: use the accumulator the co-op path already has.
2. **Native online play is not visible.** play.blood:1142 always joins as slot 1; :1333 ignores the lobby's text messages (slot, seed, biome); the drawn `game` advances from local input only. Remote players never appear. [READ]

**High**
3. **MCP and CLI file access is unrestricted.** `out_path`, `level_path`, `in_path` are used as given (level_tools.blood:1240-1273, arpg_tools.blood:510-537). [RAN] `pora_export_scene` with a `../` path created directories and wrote a file outside the repo. An injected prompt could overwrite any file the user can write.
4. **Lobby server memory exhaustion.** Fragmented messages have no total limit (lobby_server.mjs:242-257). [RAN] One unauthenticated client took RSS from 52 MB to 630 MB with 400 MB of fragments.
5. **Lobby has no Origin check, and room codes are predictable.** [RAN] It accepted `Origin: http://evil.example`; after a restart the first code was again `24ND-GPM9` (seed 1337, line 70). The default bind is localhost, which limits exposure until deployed.
6. **`wss://` silently becomes plaintext.** play.blood:307. [READ]
7. **Peers are trusted.** arpg_rollback.blood:207-234 overwrites already-confirmed inputs and trusts `sender_player`; the relay does not stamp the slot. A peer can rewrite history or act as another player. Any peer can also reroll the seed or switch location (rpg_sim.blood:815, 819). [READ]
8. **Native/browser seed mismatch.** Native room seeds are 64-bit FNV, the browser API takes u32 (web.blood:234). Cross-play would diverge unless the seed fits 32 bits; gates use 1337. [READ]
9. **Hot reload drops input.** `pora_hot_step` takes only dt, move and dash (pora_hot_tick/tick.blood:13). After R the player cannot attack, aim or cast. [READ]

**Medium**
10. About half of native inventory/skill clicks are lost at 120 Hz: the command is consumed on every poll but applied only when a sim step runs (play.blood:1279-1388). [READ]
11. Native debris omits terrain-box, prop and chunk collisions that the web version has. [RAN] After 180 ticks, positions differ by up to 3.99 m, with up to 4.10 m height error against the terrain. The "bit-exact" claim is false.
12. Non-default seeds use unseeded terrain height for co-op heroes' foot IK, respawn and level placements (arena.blood ~1590-1600, level_tools.blood:792). [READ]
13. Event kinds 10-19 (weapon swings, spells, loot, level-up) all play the "hero hurt" sound (play.blood:1400-1409). [READ]
14. A malformed GLB aborts the process: integer overflow trap at glb.blood:378. [RAN] exit 101 with a huge accessor count. In `pora mcp` this would end the server. It is a safe trap, not memory corruption. Six other malformed files were rejected cleanly.
15. `pora play --asset-pack` is silently ignored: parsed at play.blood:150, never loaded. [READ]
16. Soak output fills missing telemetry with the exact values the gates expect (play.blood:800, 513 KB). [READ]

## 8. Determinism

Method: fixed 1/60 s tick, fixed arrays, quantised inputs, per-tick checksum over full state. Cost is trivial (0.35 us). Limits: aim is about 1.4 degrees per step, every collection has a hard cap, and cosmetic systems sit outside the checked state. Animation kernels use custom trig, but `pora_rpg` and terrain use `std.f32` trig, so cross-platform equality depends on Blood's library. I did not verify that across CPU architectures.

## 9. Test honesty

[RAN] `blood test --guard`: 142 passed. VM fuzz: 23 passed in 6 min 47 s. These are real tests, and the parser, codec and rollback ones are useful. Not run: full `verify_all.sh`, ThreadSanitizer, Linux, Windows.

Gates that would pass with a visibly broken game:
- verify_all.sh compares self-reported constants: `render_flags === 253855`, `rt_blas_count === 27`, `nb_svt_vram_kb === 513`.
- `world_ppak_hits > 0` passes because the game writes that pack for itself at start.
- `mt_worker_threads >= 2` checks thread count, not benefit. The speedup test uses 4096 actors.
- `uidiff inspect ... || true` (lines 237-238) cannot fail.
- `pora playtest` checks that the hero is finite, in bounds and near the ground.
- Any run with `max_frames > 0` forces one step per frame, so pacing bugs are hidden.
- `pora perf 200` silently runs 30 frames (agent_tools.blood:641).
- The hot reload gate scripts only move and dash, so lost attacks go unnoticed.
- No gate covers browser solo speed, native remote players, or requested enemy count.

## 10. Keep

.ppak and LZ4 readers; WebSocket and input codecs; the rollback design; the job pool core; the Jolt wrapper; motion matcher and IK maths; GLB parser (after the overflow fix); fuzz suite; headless CLI/MCP render and inspect tools; `CoopArpgState` as a sample game.

## 11. Reproduction and side effects

Benchmarks, logs and probes: `scratchpad/rt` and `scratchpad/sec`. Cap experiment: `scratchpad/clone-scale`. In `clone-runtime` I added `packages/audit_bench` and wrote `out/a.png`. The original repo was not modified. All servers and browsers I started are stopped.
