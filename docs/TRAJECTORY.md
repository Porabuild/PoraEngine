# Pora Engine: audit verdict and new trajectory

**Date:** 2026-12-30. **Audited commit:** `45a39c4` (`wave10/integration`).
**Status:** approved by the owner on 2026-12-30. Phase 0 exit test met: all deliberately broken builds are caught (43 as of Phase 1). Vulkan, DX12 and Linux are still untested. It replaces the roadmap in `BLEEDING_EDGE_2026_AUDIT.md`. Decisions are in section 10.

**Evidence tags**

| Tag | Meaning |
|---|---|
| [V] | Reproduced or confirmed in source by the lead reviewer |
| [R] | Run and measured by an audit agent |
| [S] | Read in source by an audit agent, not run |
| [W] | Web source, cited in the research reports |
| [J] | Judgement |

Full reports are in `docs/audit-2026-12-30/`: `agent-surface.md`, `renderer.md`, `runtime.md`, `research-rendering.md`, `research-agents-assets.md`.

---

## 1. Verdict

**The goal:** a person describes any game in conversation, and an AI agent builds it, from pixel art to Path of Exile 2 or Gears-class 3D, with no human work in an editor.

**Where we are:** Pora is one playable ARPG demo with a real renderer inside it. It is not yet a game engine that agents can use.

1. **Agents can't make another game through our tools.** The CLI, gameplay MCP tools, hot reload and web build are all written against `ArenaGame` [R].
2. **Good art can't get in.** Import merges meshes and materials, drops animation clips, and squeezes textures to 256x128 with no filtering [R].
3. **Our checks don't detect a bad game.** Wave 10 passed every gate with broken attack animations and a 4.4-second video [V].

**The encouraging part:** a test agent built a 2D platformer and an FPS room with no engine source changes, by calling the lower layers directly. Each compiled within three tries [R]. The foundation is usable; the layer above it is missing.

**The change of direction:** ten waves went mostly into rendering techniques. The next work goes into making games, getting content in, and proving results. Rendering resumes once good content can be displayed.

---

## 2. What the audit found

### 2.1 Claims against reality

| Claim in our docs | Reality | Tag |
|---|---|---|
| Nanite-class geometry | Real cluster DAG and visibility buffer. No hierarchy culling and no streaming; the full DAG is uploaded | [R][S] |
| Neural texture compression | Block compression plus a sine term. No neural network | [V] |
| ReSTIR lighting | Skipped whenever Nanite is on, which is the normal path | [V] |
| 1,024 lights | Shades about 12 and scales their brightness up. No local shadows | [V] |
| Radiance Cascades GI | Half-resolution screen-space samples. No cascades or probes | [S] |
| Virtual shadow maps | One 2048 sun shadow map with caching | [S] |
| Temporal super resolution | Good anti-aliasing at native size. No upscaling | [S] |
| Hardware ray tracing | Real, half resolution. Reflected surfaces are untextured | [S] |
| Render graph | Called only by its own tests | [V] |
| ECS | One hardcoded component. The game uses only its clock | [S] |
| Jolt physics | Real wrapper that no other package depends on | [V] |
| Multithreaded core | Real pool, but it slows the current game: 133+78 µs on one thread, 181+116 µs on 12 | [R] |
| 16 km streamed world | Play is clamped to 512 m. The game reads a pack it just built in memory | [S] |
| Motion matching | Real search over 224 synthesised sine-wave frames | [V] |
| Ray-traced acoustics | One occlusion test per sound. Cannot play audio files | [S] |
| Rollback multiplayer | Works in the browser. Loss handling is unconfirmed | [R] |
| Instant respawn | True, 0.008 ms | [R] |
| Hot reload | State survives [R], but the reloaded step drops attack, aim and cast input [S] | mixed |

### 2.2 Can an agent build each genre today?

| Genre | Through our tools | By writing engine-level code |
|---|---|---|
| 2D platformer | No | Yes, but each sprite pixel is a 3D cube |
| FPS | No | Partly. Objects rotate around one axis only, and there is no mouse-look input |
| TPS | No | Not tested. Character and controller are ARPG-specific |
| ARPG | Only the bundled one | Yes, by editing the bundled game |

### 2.3 Defects to fix first

| Severity | Defect | Where | Tag |
|---|---|---|---|
| Critical | Browser solo play runs at the display's speed: 180 ticks in 3 s at 60 Hz, 432 at 144 Hz | `web/pora_webgpu.js:4653` | [R] |
| Critical | MCP file paths are unrestricted. A `../` write outside the repo succeeded, so a prompt-injected agent could overwrite the user's files | `pora_export_scene` and other path arguments | [R] |
| Critical | Attack timers count down but are read as elapsed time, and enemies never leave the attack state | `rpg_sim.blood`, `batch.blood` | [V], source only |
| High | Native online play always joins as player slot 1 | `play.blood:1142` | [V], source only |
| High | `wss://` addresses silently connect without encryption | `play.blood:307` | [V], source only |
| High | One unauthenticated client can exhaust lobby memory (52 to 630 MB) | lobby server | [R] |
| High | Running outside the repo folder loses most lighting but reports `ok:true` | `pora_metal.m:821` | [V] |
| High | Cluster offsets are packed into 16 bits with no overflow check, risking corrupt geometry with large assets | `rhi.blood:414` | [V], source only |
| High | A malformed GLB aborts the process | `glb.blood:378` | [R] |
| High | Peers are trusted to rewrite inputs or reset the world | `arpg_rollback.blood:207` | [S] |

### 2.4 Tools that mislead agents

An agent can only be as good as its feedback. These currently report success or data that isn't real:

- `pora perf --asset-pack` returns `ok:true` for a file that doesn't exist [V].
- `pora playtest` ignores the enemy count: 5 and 200 both gave 34 [V].
- `pora_zoom_audit` returns a hardcoded `crack_pixels: 0` [V].
- `pora_scene_lint` always checks the same built-in five-node scene [R].
- Unknown options, level keys and render modes are accepted [R].
- `verify_all.sh` checks fixed constants such as `rt_blas_count === 27` and `nb_svt_vram_kb === 513` [V]. A game with different content would fail, while a broken-looking demo passes.

### 2.5 Performance, stated fairly

| Measure (M5 Pro) | Result | Tag |
|---|---|---|
| GPU frame, 1080p, kept busy | About 4.2 ms | [R] |
| GPU frame, 1080p, isolated offscreen frames | About 12 ms; likely the GPU lowering its clock between frames | [R] |
| Scene behind those numbers | 36-48k triangles, 513 KiB of material textures | [R] |
| Location change or world reroll | Blocks for 16-17 ms, a visible hitch at 60 fps | [R] |
| Startup, native | 0.66 s warm, of which 0.53 s is rebuilding assets every launch | [R] |
| Browser | First frame 244-430 ms from a local server, 5.0 MB; 46-48 fps in headless Chrome | [R] |
| Rules tick, 4,000 enemies with the cap removed | 1.3 ms | [R] |

**Reading:** the CPU is not our limit, and raw speed is promising. But the scene is far too light to support claims about AAA performance. Native frame pacing in a window has not been measured.

---

## 3. The market has moved

- **Unreal 5.9 (2026-12-10)** connects Claude Code, Codex, Cursor and OpenCode to its editor, with experimental MCP and browser export [W].
- **Talos Engine (2026-12-15)** is the closest rival: TypeScript gameplay, MCP, scene critic, playtester agent, deterministic replay. It is closed and invite-only [W].
- **Open Engine** is MIT-licensed, alpha, and also ships MCP [W].
- **Three.js** remains the common choice for casual AI-made games [W, secondary].

"Agent-first" and "has MCP" are no longer advantages. **The gap is still large, though:** the best agent scored 41.46% on 140 Godot game tasks, and Unity results averaged 80.9% on easy tasks but 35.2% on hard ones [W]. Nobody has solved reliable game creation.

### Where we can win [J]

1. **Reliability:** the highest share of requests that become a working game, measured in public.
2. **No editor and no install:** conversation to a shareable browser link.
3. **One engine for 2D and 3D**, with tuned starting kits.
4. **Permissive licence** and first-class Mac and web support.
5. **Speed of iteration.** This is already a strength: checks under 0.1 s after an edit, small-game rebuilds under 1 s [R].

We should not try to match Unreal feature for feature. We should beat it on the path from request to finished game.

---

## 4. Rule changes

The first three rows (tiers, perceptual match, adopting libraries) are approved and in `AGENTS.md`. The WASM budget change is still only a proposal, so the 256 KB limit stands.

| Current rule | Problem | Proposed rule |
|---|---|---|
| Never fall back to a simpler technique | Browsers, phones and older GPUs can't run everything | **Quality tiers** (section 5.3). Each tier is designed, tested and reported, never silent |
| Pixel-identical output on four backends | Forces every platform down to browser limits. Research found no support for guaranteeing it | **Perceptual match within a tier**, plus feature tests per backend |
| Pure Blood first | We rebuilt weaker versions of solved problems | **Adopt proven permissive libraries.** Write only what makes us different |
| WASM at most 256 KB | It limits engine features, while the real download is already 5.0 MB | **Budget what players feel:** time to first frame and total download |
| Everything ships live-wired | Good rule, not followed (ECS, Jolt, render graph) | Keep, and enforce: unused packages get wired in or deleted |
| Zero backwards compatibility | Right for now | Keep until the first public release, then version the game API |
| Gates check telemetry values | They pass on broken games | **Every gate must be shown to fail** on a deliberately broken build |

**Naming rule:** a feature may only use an industry name (neural, ReSTIR, virtual shadow maps) if it does what that name means. Rename or remove the others.

---

## 5. Target architecture

### 5.1 Layers

```
Conversation
  -> Requirement ledger      each user request becomes a check that must keep passing
  -> Agent server            one live session: edit, run, inspect, see, test, share
  -> Genre kits              2D platformer | ARPG | FPS/TPS
  -> Game contract           init, step, draw, inspect, save, load
  -> World data              entities, components, scenes, prefabs, events (text files)
  -> Systems                 physics, navigation, animation, audio, input, UI
  -> Renderer                2D and 3D, quality tiers, render graph
  -> Asset gate              import, validate, record licence, cook
```

### 5.2 Game contract and world data

- `ArenaGame` becomes one game among several, using the same contract as any user's game.
- The CLI, MCP, hot reload and web build accept any project. `pora new` works outside this repo.
- Scenes, prefabs, materials and tuning are readable, validated text. Unknown fields are errors with a suggested fix.
- Entities have full position, rotation and scale. Physics is our own, in Blood (changed from Jolt and Box2D, see Phase 1).
- Input covers keyboard, mouse movement, pointer lock and gamepad, with recordable scripts.

### 5.3 Quality tiers

| Tier | Runs on | Look to aim for |
|---|---|---|
| T0 Portable | All WebGPU browsers, older GPUs | Excellent 2D, stylised 3D, isometric ARPG |
| T1 GPU-driven | Modern native GPUs, capable browsers | Rich ARPG scenes with many lights and dense detail |
| T2 Ray traced | M3 or newer, RTX and RX class | Ray-traced lighting and reflections, cinematic TPS |
| T3 Frontier | Newest hardware only | Experiments that must earn their place |

In new games, T2 exists on Macs with M3 or newer. `--rays auto` (the default) uses it where the hardware is, `off` draws what everything else gets, and `on` fails with a message where there is no hardware. `render`, `film`, `play` and the browser's `pora.status()` name the lighting in use: `traced`, `rich` or `fast`.

Four thin GPU backends are fine. Four copies of the renderer (about 18,100 lines) are not: passes move into one render graph, and backends only execute it.

### 5.4 Language: Blood, taught by skills

Decided: Blood is the only language, for engine, gameplay and tools. The planned TypeScript comparison is cancelled.

The risk is that models know little Blood: it is 18 days old and early pre-alpha [V]. In one study a 2,146-token syntax reference raised GPT-5 from 4.8% to 50.4% on another unfamiliar language [W]. So the engine ships that knowledge as agent skills:

- `.agents/skills/blood-language`: a short language card plus the traps agents really hit.
- `.agents/skills/pora-engine`: how to build, run, inspect and test with the engine, and what it can't do yet.
- **Every Blood example is compiled and tested** by `scripts/test_skills.mjs`, so the skills can't drift from the toolchain.
- The internal benchmark records correction rounds per task. If agents still struggle with Blood, we improve the skills, diagnostics and APIs.

---

## 6. Technology: keep, adopt, build, drop

| Decision | Items |
|---|---|
| **Keep** | Visibility buffer, cluster format, Slang shaders, temporal anti-aliasing, AgX and bloom, ray tracing plumbing, headless rendering, fast compile and reload loop, rollback design, snapshot and restore, `.ppak`, Jolt wrapper, fuzz tests |
| **Adopt** (permissive) | meshoptimizer, KTX2/Basis, ACL and ozz-animation, Recast/Detour, SDL3, MetalFX on Mac, FSR3 source, Steam Audio |
| **Build** (our difference) | Agent server, requirement ledger, scene diff, asset gate, genre kits, render graph, GI cache, benchmark |
| **Drop** | "Neural-block" textures as the only format, sine-wave animation, tube characters, in-house ray acoustics, the fixed 64 KB per frame streaming cap, demo rules inside shaders, constant-matching gates |
| **Defer** | Work graphs, online neural radiance cache, strand hair, relightable splats, server meshing, 16 km worlds |

Compare meshoptimizer with our own mesh cooker on the same assets before deleting ours.

### Selection rule: easiest for an agent to drive

Owner's rule: at similar quality, pick the system an agent can build, change and check without hand-tuning.

| Area | Choose | Instead of | Why it suits agents |
|---|---|---|---|
| Character motion | Motion matching over tagged clips | Hand-keyed animation, transition graphs | Add a clip and a tag; no transitions to tune. Foot sliding and jumps are measurable |
| Creatures without clips | Generated gaits with IK and physics | Hand-keyed cycles | A few parameters per body |
| Characters and props | Parametric builders in code | Manual sculpting | Readable, repeatable, variations are cheap |
| Materials | Layered recipes in text | Node graphs in an editor | Easy to diff and explain |
| Levels | Rules and constraints with a checker | Hand-placed coordinates | Agents are weak at raw 3D coordinates |
| Lighting | One dynamic system with mood presets | Baked lighting and hand-placed fill lights | Correct after any edit, nothing to rebake |
| Enemy behaviour | Goals and scored actions in Blood | Visual behaviour trees | Testable by replay |
| Effects | Small particle recipes in text | Timeline editors | Parameters can be compared side by side |

### Frontier bets, in order

These are the "nobody ships it yet" candidates. The first three concern how games get made, where I think our lead can come from. Novelty is my reading of the research, not proven.

| # | Bet | Why us | Proof required |
|---|---|---|---|
| 1 | **Forkable time.** The agent rewinds a live game to any moment, branches it, tries several fixes in parallel and compares outcomes | We already have deterministic stepping and 0.008 ms restore | Fixes more seeded bugs than edit-and-rerun |
| 2 | **Requirement ledger.** "The jump should feel heavier" becomes a measurable check that later edits can't silently break | Research shows edits often change unrelated things | Fewer regressions over a 20-turn conversation |
| 3 | **Edits that explain themselves.** Every change returns what moved, what else changed and what now overlaps | Scene construction is where agents are weakest | Higher pass rate on hard scene tasks |
| 4 | **World-space lighting cache** that scales from browser to ray tracing | Open references exist (Bevy Solari, AMD GI-1.2) | Correct light from off-screen sources, within budget |
| 5 | **Many shadowed lights** through finished, enabled ReSTIR | Partly built, currently off | 500 shadowed lights in a real scene |
| 6 | **Neural texture transcoding** at install time | Intel's MIT compressor is Windows-only today | Smaller download at equal measured quality |
| 7 | **Clustered ray-tracing geometry** | Our cluster format can prepare for it | Only after the API is stable |

---

## 7. The asset plan

This decides whether we reach the look you want. No open pipeline was found that produces Diablo IV or PoE2-class animated heroes unattended [W]. Props and environments are feasible.

**Decided: no purchased models. Agents build characters in the engine with code.**

Three.js and Godot don't supply game characters either. Games made with them mostly use free downloads (Quaternius, Kenney, Mixamo), AI-generated meshes or simple shapes. A built-in character builder would be a real difference [J].

1. **Character builder (code):**
   - *Body:* a parametric skeleton and a smooth body surface built from blended shapes, with proportions, muscle, age and creature variations as parameters.
   - *Mesh:* clean animation-friendly topology with loops at the joints, automatic skin weights, corrective shapes for elbows, shoulders and knees.
   - *Armour and clothing:* plates, straps, cloth, fur and trim generated on the body surface, so they fit every body.
   - *Detail:* sculpt-style layers (wrinkles, dents, engraving, stitching) baked to normal, height and occlusion maps.
   - *Agent loop:* front, side, back and close-up renders plus mesh checks after each edit, so the agent can see and correct its work.
   - *Honest limit:* armoured heroes and monsters at ARPG camera distance are the realistic first target. Close-up human faces are the hardest case and are not promised [J].
2. **Motion matching on real motion (required by the owner):**
   - *Data:* free motion clips retargeted to our skeleton. 100STYLE (CC BY 4.0, credit required) supplies walking and running in many styles, Quaternius (CC0) supplies attacks, hits and deaths [W]. The 224 generated sine-wave frames are deleted.
   - *Matching:* each character searches the clips several times a second for the frame that best fits its feet, hips, velocity and the path it is about to take. Transitions blend by inertialization, not crossfades.
   - *Who:* every hero, including co-op partners, and human-shaped enemies. Creatures with other body shapes get their own small motion sets or generated gaits.
   - *Actions:* attacks, dodges, hits and deaths are tagged clips. Matching picks the entry and exit frame, so a swing flows out of a run and back into it.
   - *Contact:* feet lock to the ground with IK, and stride follows distance moved.
   - *Scale:* compressed clips and a fast search, with learned motion matching later if memory becomes the limit.
   - *Rollback:* animation reads the game state and never changes it, so multiplayer stays in sync.
3. **Environment library:** Poly Haven and ambientCG materials (CC0) [W].
4. **Generation on the user's side:** for example TRELLIS.2 or a paid service for props and concepts.
5. **Asset gate:** every import is checked for scale, pivot, mesh quality, textures, rig and foot sliding, and its licence is recorded. Unlicensed assets block release.

**Licence risks**
- **TRELLIS.2:** `LICENSING_AND_STACK.md` lists it as approved, but its default pipeline includes non-commercial parts. Correct the doc and clear or replace those parts before any use [W].
- **Do not use:** Hunyuan3D 2.1 and HY-Motion (licences exclude the EU, UK and South Korea), and LAFAN1, Bandai Namco and AMASS motion data (non-commercial) [W].
- **Never commit** Mixamo or Megascans files to this repo.
- **Patents:** clean-room code does not remove patent risk. The "patent clearance" column in our docs needs legal review.

---

## 8. The plan

Work is ordered by dependency. Each phase ends with a test that a broken engine would fail. No dates are given, because this work is unlike the waves done so far.

### Phase 0: Make it true and safe
- Fix every defect in 2.3 and the remaining bugs in `audit-2026-12-30/runtime.md` section 7, each with a failing test first.
- Make the tools in 2.4 honest: reject unknown input, fail on missing files, remove hardcoded results.
- Replace constant-matching gates. Measure performance with continuous frames.
- Correct the README and docs to match section 2.1.

**Exit:** ten deliberately broken builds (reversed attack, missing shaders, wrong game speed and so on) are all caught by the gates.

### Phase 1: Any game, not one game
- Game contract, world data, project creation outside the repo, save and load.
- One live agent session behind every tool, returning state first and images second.
- 2D sprites, text and UI; full rotation; raw input; physics for any game.
- Remove demo rules from shaders: scenery, mesh ids, lava cracks.
- Extend the skills with the game contract, one checked example per genre.

Done so far: level keys `hero_spawn`, `initial_enemies` and `lights` work, placed enemies are real, one fuzzed level parser instead of two, and every light in view is shaded (more than 12 used to leave most of them dark). GPU timing checks now draw without showing the frames: in a shown window the GPU slows its clock to fit the refresh and the compositor's work is counted in, so a frame with a quarter of the pixels read the same 5.9 ms. Co-op no longer hangs after a long gap in the connection or when a player leaves: the others agree on the leaver's last input and play on, and the host role moves on. A player who starts late now catches up within four seconds instead of about ten.

**A new game from an empty folder works on Mac and in the browser** (`scripts/test_new_game.mjs`): `pora new FOLDER --kind platformer|fps|action` writes a self-contained project. A game is one struct with four functions (`packages/pora_game/game.blood`); from that come `run`, `render`, `check` and `play`, scripted input, exact saves and mouse look (`packages/pora_game_native`). In Chrome the same script gives the same state and nearly the same picture, from a file of 356 to 1,372 KB depending on the starter (`packages/pora_game_web`, `web/pora_game.js`). Safari and Firefox are untested. Still open: `ArenaGame` on the same contract, a smooth font, flat shapes on Vulkan and DX12, and the demo's reserved mesh numbers in the shaders.

**Sprites, panels and text work on Mac and in the browser** (`packages/pora_game/flat.blood`, `shaders/flat_layer.slang`). Pixel art is written as text in the game's code, so an agent can draw and animate it without files. Mistakes in it are errors with the row and letter.

**An agent and a person work on one running game** (`packages/pora_game_native/mcp.blood`, `scripts/test_live_game.mjs`). `./out/game mcp` offers 11 tools: play, look, listen, change the state, reload changed code, save, load, check and test. A code change reaches the running game in about 1.3 seconds and keeps its state, also when fields were added. `./out/game live` shows the same game in a window and takes over new code by itself. A crash or an endless loop in the game is an answer and never ends the session.

**Sound and music work on Mac and in the browser** (`packages/pora_game/sound.blood`). Both are written as text, like the pixel art, and made by the engine, so there are no files to find or license. A sound follows a number in the state and plays when it grows, which keeps saves and replays exact. Agents cannot hear, so `./out/game sound OUT.wav` lists every sound with its step, loudness and side, and the peak level.

**Physics works for any new game** (`packages/pora_game/physics.blood`): crates, balls, walls, characters, pushes, explosions, rays and a flat 2D mode. This replaces the plan to connect Jolt and Box2D. Those keep their state outside the save, while here a game's whole state is one text that can be saved, replayed, changed by an agent and carried to the browser; and Jolt would put C++ into every browser build. In exchange we own the solver. It is checked for towers of 10, friction, momentum, fast objects and exact replay, and Mac and Chrome agree to the last bit. One step takes 1.6 ms for 400 moving bodies and 4.8 ms for 1,000 on an M5 Pro. Joints, vehicles, terrain meshes and steps are missing. If a game needs thousands of moving bodies, Jolt is still the answer.

**Gamepad and menus work** (`packages/pora_game/menu.blood`). One menu follows the pointer, the keys and the pad. The browser side is tested with a simulated pad; on the Mac nobody has tried a real one yet.

**Objects turn freely, and colors are the ones the game asked for.** Turned boxes and their shadows match equal unturned boxes on Mac and in Chrome. New games used the demo's film look, which made them pale and blue; they now keep colors as given and have smooth shadow edges. The browser picture is 0.05 levels from the Mac's, before it was 1.6. Vulkan and DX12 got the same shader and rotation code, but nobody has run it. Edges are smooth (4 samples a pixel) on Mac and in the browser; on Vulkan and DX12 this lighting still has jagged edges.

**The exit test is met on Mac and in Chrome (2026-12-30).** Two agents got a fresh `pora new` project each, one paragraph of what the user wants, and the instruction not to look at this repository. In about 17 minutes each they made a three-level pixel art platformer (2,100 lines) and a shooter with robots that hunt around corners (2,200 lines), without touching `engine/`. Scripts play both from start to win; replayed in Chrome, the 3,963 and 3,764 steps end in exactly the same state as on the Mac. No person has played or heard them yet. What they missed most, for the next phases: shadows from lamps, soft particles and glow, a floor-plan helper with pathfinding for 3D levels, squash and grouping for sprites, and pictures from a chosen place.

**Exit:** starting from an empty folder and using only public tools, an agent builds a playable platformer and an FPS room with no engine edits. Both run on Mac and in the browser.

### Phase 2: Real content
- Complete glTF import: separate meshes, materials, skeletons, animation clips. Failures are loud.
- Normal filtered, compressed textures, and a material system agents can extend without editing engine shaders.
- Audio files.
- Clip import, retargeting and compression, then motion matching for all heroes and human-shaped enemies (section 7).
- Character builder (section 7), asset gate, licence records and motion library.

**Exit:** a hero and three enemies, all generated by an agent in the engine, walk, run, turn, dodge, attack, get hit and die through motion matching on real clips, with foot sliding and transition jumps under agreed limits. A 60-90 second video, reviewed frame by frame, shows it.

**Exit test met (2026-12-30).** `pora new FOLDER --kind action` makes a third-person fight: a knight against ghouls, cultists and brutes, on Mac and in Chrome with the same state and nearly the same picture.
- Motion matching on 42 clips cooked from Quaternius (CC0) and 100STYLE (CC BY 4.0, credit required): `packages/pora_actor`. Limits on foot sliding and jumps are in `actor_tests.blood`.
- Characters are built with code (`figure.blood`, `looks.blood`): shapes on joints become one skinned mesh with skin, cloth, leather and metal.
- Stone, wood and earth surfaces, fog, fire, smoke, shines and blade trails for all new games; `film` saves a run of pictures so an agent can judge movement.
- Not done from the list above: glTF import with materials, own textures and materials, audio files, the ARPG demo on the new characters, more than 7 kinds of characters in one game, other bodies than two arms and two legs.

### Phase 3: Path of Exile-class slice
- Render graph, clustered lights with shadows, transparency, decals, smoke, water, dense ground detail.
- World-space lighting cache, then upscaling.
- ARPG kit: closer camera behind the hero, hit reactions, skills, loot, navigation, one boss.

Done so far: **lamps cast shadows, corners are dark and bright things glow in new 3D games**, on Mac and in the browser with the same picture (`packages/pora_game/lamps.blood`, `shaders/scene_rich.slang`). The four lamps that matter most cast shadows, and a shadow fades out before another lamp takes over. A game picks the tier with `s.quality`; `.Fast` leaves all of it out, and every rendered picture names the tier in use. An early version of the action game took 6.9 ms rich and 3.8 ms fast on an M5 Pro; the finished one takes about 11.4 ms rich at 1080p. Slower Macs are not measured. Vulkan and DX12 do not have it yet.

**A place can be filled without any files.** Statues, rubble, bones, braziers, dead trees and banners are sculpted with the same shapes as characters (`packages/pora_actor/props.blood`), grass moves in the wind, wet ground has puddles that mirror lamps, and the sky has clouds, stars and a moon where the light comes from. A game can now hold 70 figures instead of 7. The action game with all of this takes about 8 ms per frame on the same Mac.

**The action game keeps the hero in the picture.** Beside a pillar, at the wall or with an enemy behind the hero, the camera swings up like in an isometric game instead of moving into the helmet; before, the hero was lost in 125 of 384 tested tight spots. Blood stays on the ground and mirrors the lamps.

**Lamp light bounces and lamp shadows are soft.** Each of the four main lamps lights 96 points on the first surfaces it hits, and those points light the room in their own color. It is computed once per frame without a history, so nothing smears or flickers. In a test room it matches a traced reference of one bounce within about 8%, except above the roof of a lamp, where it is a third too bright.

**Characters move with their moves.** Before, the body left its place in the game by up to 2 m during a sword swing and slid back afterwards. The recordings of all 19 whole-body moves now carry the character along, and feet no longer sink into the ground.

**The action game has a beginning and an end:** two skills paid with fury, loot under beams of light, and the Warden, a boss with a charge, a ring of fire to roll through and helpers at half life. Its body is code like all others. The boss fight takes about 12 ms per frame at 1080p on the same Mac, measured while other programs used it.

**Foes find their way.** `Ground` and `Ways` (`packages/pora_game/paths.blood`) lead any number of walkers around walls with one search per step.

**The area is larger.** After the fifth wave a gate opens into a passage and a pillared hall, where the Warden waits (`place.blood` of the starter). Near walls the camera looks at most 50° down.

**Fire, letters and cloth no longer look like placeholders.** Flames tear into tongues, `s.font = .Carved` writes smooth capitals that are drawn with code and stay sharp at every size, and the carpet is a woven, worn figure (`pora_actor.carpet`). The camera now knows how high broken pillars really are: before, one could cover the hero from every side.

**The frame-time run is met on the reference Mac (2026-12-30).** 36,000 frames at 1080p, 10 minutes of game time with a scripted player: 11.3 ms on average, slowest 18.9 ms, none over 33 ms, 18 over 16.7 ms. The first picture takes 1.7 s because it builds the characters. `play --frames N` draws without showing a window and as fast as it can, so waiting for the screen is not measured. Any game reports these numbers under `frame_ms`.

**Sunlight and moonlight bounce too.** The sun's shadow picture is split into 16 × 16 squares of 3 m; each shines back from two places in the color of what lies there. In a test room it is within 14% of a traced reference of one bounce, it costs about 0.1 ms, and nothing is kept between frames. Sun shadows are also exact to about 5 cm now; before, thin walls let light through along their edges.

**Walls and floors are built like old masonry:** courses of different heights, stones of many sizes, piers, a band, fallen stones, cut and cracked slabs, pebbles and ivy (`place.blood` of the starter, `Scene.ivy`). Stone has chipped edges, warm and cold veins, dark streaks, and moss where it is wet.

**The blind comparison is ready to run** (`scripts/blind_review.mjs`). Reviewers judge numbered pictures without names. Proposed rule: at least 5 reviewers and 6 pictures per game; ours must get at least 70% as many "could be a big-budget action RPG" answers as each other game and be rated at most 1 point of 10 lower; answers from people who recognise a game do not count. The websites of Blizzard and Grinding Gear Games allow their pictures only for personal use, so nothing of theirs is downloaded or stored here; the pictures come from whoever runs the review.

Still to do here: agree on that rule, collect the pictures and run the comparison.

**Exit:** one finished area. In a blind side-by-side with PoE2 and Diablo IV screenshots, reviewers rate it "same class" at a threshold agreed beforehand. It holds 60 fps at 1080p on the reference Mac, with no frame over 33 ms in a short run of a fight (`play --frames 700`).

### Phase 4: Cinematic third-person slice
- Hierarchy culling and true geometry and texture streaming.
- Skin and hair shading, foliage, destruction using real physics.
- **Done for Metal: ray traced lighting in new games** (`shaders/scene_traced.slang`, `pora_traced.h`), proven in the action game.
  - Soft shadows of the sun or moon and of every lamp. Light bounces without a limit, glowing things light their surroundings, and shiny or wet surfaces mirror what the camera does not see, in its real material. Characters are traced in their current pose, with their simpler mesh.
  - Two rays for light and one for a mirror are asked at half the picture's size. Further bounces come from two grids of light probes, 0.8 m and 2 m apart. Every lookup sends a ray to the probe, so nothing leaks through walls.
  - Against a path tracer that shares nothing with the engine (`scripts/room_reference.mjs`), 27 places in three closed rooms are within 14%, all bounces counted. The `rich` lighting has one bounce, so in the same white rooms it is at least 35% too dark.
  - Reference Mac (M5 Pro), `play --frames 700`: 5.3 to 5.7 ms on average at 1920 × 1080 (slowest 8.9 ms) and 11.6 ms at 3456 × 2104 (slowest 15.2 ms), no frame over 16.7 ms. Until 2026-12-31 `play` doubled the asked size on Retina screens, so older "1080p" frame times in this file, the 10 minute run included, were measured at up to 3456 × 2104.
  - `scripts/test_rays.mjs` checks all of this; 12 broken builds in `prove_gates.mjs` show that it can fail.
  - **AI upscaler and denoiser, optional: MetalFX** (`--denoiser metalfx`, macOS 26, `pora_denoise.h`). It draws at two thirds of the size with the motion of every limb. The game reports the denoiser in use, and a Mac without it gets an error, never the other one silently. On the reference Mac our own denoiser stays the default: at 1080p MetalFX takes 7.7 ms instead of 5.5, keeps less fine detail, and has more noise (1.69 against 1.05 levels) and trail (1.52 against 0.55) in the same run. It takes about 4 ms by itself with a real picture; an empty one, 2 ms, misled us at first.
  - **DirectX 12 draws new games too** (`packages/pora_dx12/win/pora_dx12_game.c`, chosen by `packages/pora_gpu`): window, keys, mouse, gamepad, sound, HUD, `rich` and `traced` lighting with our own denoiser.
    - CI proves it on Windows without a graphics card: 15 pictures of the starters, example games and the look probe are the same as on a Mac (`scripts/game_pictures.mjs`, less than 1 of 255 levels apart, and less than 5 in every 32 × 32 pixels), a real window is played with keys and mouse, resized and closed (`scripts/test_window.mjs`), and `scripts/test_rays.mjs` passes. 10 broken builds show that these can fail. Every DirectX call is checked by Windows (`PORA_DX12_DEBUG=1`; `=2` also checks what the shaders read and write).
    - `--rays auto` never traces without a graphics card. With `--rays on` the software renderer (WARP) in Windows Server 2025, 10.0.26100, makes bounced light about 35% too dark: it runs our optimised probe shader wrongly. WARP 1.0.23 is right, and the tests use it.
    - While somebody holds the title bar or the border of the window, the game stands still: Windows keeps the thread. A thread of its own for the window would solve it.
    - Not known yet: speed, real drivers, slow integrated cards under `--rays auto`, gamepad and sound by hand. DirectX shaders are compiled only on Windows, so a project made on a Mac needs them built there. `./out/game live` and the MCP tools were not run on Windows; taking over new code replaces a running program, which Windows normally refuses.
  - **Next: AMD FSR behind the same choice.** Each step has broken builds that its tests must catch, and needs a PC with a Radeon card.
    1. `--denoiser fsr`: FSR Upscaling after our own denoiser, with the motion made for MetalFX. AMD's library switches to FSR 3.1 by itself on cards without the AI version, so the game reports the version that runs.
    2. `--denoiser fsr-rr`: FSR Ray Regeneration on raw light. Only Radeon RX 9000 and Windows 11; an error everywhere else.
    3. Measure speed, noise, trails and sharpness as for MetalFX, and choose the default.
  - NVIDIA DLSS and Intel XeSS only as plugins that a studio supplies (`LICENSING_AND_STACK.md`).
  - Not done: Vulkan, games with a side view, and light through glass or mist. A lamp that is switched on lights a place at once, but its later bounces take about two seconds to settle.
- FPS/TPS kit: cover, aiming, weapon feel, enemy behaviour.

**Exit:** a Gears-style combat space that passes the same blind review and frame-time test on T2 hardware.

### Phase 5: Prove it in public
- Publish the benchmark: same agents and prompts on Three.js, Godot, Unreal and Pora, including our failures.
- One-command sharing to a browser link, plus desktop builds.

**Exit:** Pora has the highest rate of prompts that become working games, or we publish why not.

**Runs in every phase:** a small internal version of that benchmark (about 12 prompts across genres, unattended). This number, not a feature list, shows whether we're progressing.

**Can run in parallel:** asset sourcing and licence review can start with Phase 0. Import work can start once the world data format is settled. Phase 3 rendering depends on Phase 2 textures and materials.

---

## 9. What we should not promise

- **"Any game, instantly."** Kits make a few genres excellent first. Others will work but need more turns.
- **Better than Unreal 5.9 everywhere.** A realistic aim is matching the look of a chosen scene type, and winning on creation speed and reliability.
- **Gears-class visuals in a browser.** Browsers have no ray tracing or mesh shader support today [W]. Isometric ARPG quality there is realistic [J].
- **AAA characters made entirely by AI.** Not demonstrated by any open tool found.
- **Zero stutter by design.** We can promise a measured limit, not zero.

---

## 10. Owner decisions (2026-12-30)

1. **Rules:** approved: quality tiers, adopting permissive libraries, perceptual match between backends.
2. **Language:** Blood only. No TypeScript. The engine ships skills for Blood and for itself.
3. **Characters:** nothing purchased. Agents build them in the engine with code.
4. **Start Phase 0:** approved. Work stays local on `wave10/integration` until the owner asks for a commit.

5. **Motion:** motion matching is required, driven by free motion clips: Quaternius (CC0) and 100STYLE (CC BY 4.0, credit required). Check each licence at download time and record it in `LICENSING_AND_STACK.md`.

---

## 11. Not verified

- **Competitive preset looks unfinished:** it drops all surface textures and turns enemies plain red (seen 2026-12-30). Decide in Phase 3 what this tier should look like.
- Windows was run only in CI, where the processor draws: speed, real drivers, a gamepad and sound are untested there. Vulkan and Linux were read; CI draws the demo with them. Browser rendering was run only in Chrome.
- Native play in a visible window, including frame pacing.
- The Unreal 5.9 licence text and Mixamo's current terms (pages refused access).
- Quality of any asset generator, rigging tool or motion library. None was run.
- Rival engines were researched, not tested.
