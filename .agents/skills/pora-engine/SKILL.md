---
name: pora-engine
description: Build, run, inspect and test games with Pora Engine. Read before making a game, adding gameplay, rendering a frame, or using the `pora` CLI or MCP tools in this repository. States what works today and what does not.
---

# Building games with Pora Engine

Also read [`blood-language`](../blood-language/SKILL.md). The plan is `docs/TRAJECTORY.md`.

## Know what exists today

| You want | Status |
|---|---|
| Change the bundled action RPG | Works: `packages/pora_rpg` (rules), `packages/pora_game_survivors` (game and drawing) |
| A new game of another kind | Works: `pora new`, below. 2D side view and 3D, in a window on Mac and Windows and in the browser. Solids of stone, wood and earth, lights, fire, smoke, pixel art, text, sound, music, physics |
| People and monsters that walk, run, fight and die | Works: `pora_actor`, below. Built with code, moved by motion matching |
| Save, load, replay, scripted input for your own game | Works, comes with the contract |
| Mouse look, all keys | Works on Mac, Windows and in the browser. Gamepad too, but nobody has tried a real one on Mac or Windows |
| MCP and code reload in your own running game | Works on Mac, below |
| A window for your own game on Linux | Not yet (Phase 1) |
| Windows | Works with DirectX 12, tested without a graphics card only. Build the game on Windows: its shaders (`out/shaders/*.dxil`) are made there |
| Sound files, your own meshes and textures, smooth (not pixel) fonts in a new game | Not yet (Phase 1) |
| Animals and other bodies than two arms and two legs, importing models | Not yet. Don't buy or download models |
| Shadows from lamps, dark corners and glow in a new 3D game | Works on Mac, Windows and in the browser. Not on Linux yet |
| Light bouncing off walls, foliage, large outdoor worlds in a new game | Not yet (Phase 3) |

Say so plainly when a request needs something in the "not yet" rows. Never present a stand-in as the real thing.

## Conventions

Right-handed, Y up, **-Z forward**, 1 unit = 1 metre, angles in radians, 60 fixed steps per second. Yaw 0 faces +Z in the ARPG code (`atan2(dx, dz)`).

## Start a new game

```bash
out/pora new ../my_game --kind platformer   # or fps, or action (third person melee with a knight, three enemies and a boss)
                                            # or a finished game to change: acorn-moon (pixel art platformer), dead-orbit (shooter)
cd ../my_game
blood test game --guard
blood build game.main --dev -o out/game
```

The folder is self-contained: `game/` is yours, `engine/` is a copy of the engine packages. Work in `game/game.blood`.

A game is one struct with four functions (`engine/pora_game/game.blood`):

| Function | Does |
|---|---|
| `title()` | Window title, also marks saves |
| `start(seed)` | A new game; the same seed gives the same game |
| `step(mut g, inp)` | One fixed step of 1/60 s. No clock, no randomness from outside |
| `draw(g, mut s)` | Fills the scene from the state. Changes nothing |

Put **everything that changes** in the struct and give it `@derive(std.Json)` and `@std.Json(deny_unknown_fields)`. Every game then has these commands, each printing one JSON object with the full `state`:

```bash
./out/game run    --script "wait*30 D*40 D+Space D*30"     # play without drawing, print the state
./out/game render out/a.png --script "D*40" --size 1280x720
./out/game film out/run --script "W*120"                    # a picture of every second step, to judge movement
# --hud off leaves out text and bars (render, film)
# --rays off draws the lighting of browsers and older hardware (render, film, play); `lighting` in the answer names the one in use
# --denoiser metalfx (with traced lighting, macOS 26): Apple's AI denoiser enlarges a picture of 2/3 size. Default `own` is sharper and faster on an M5 Pro; `denoiser` in the answer names the one in use
./out/game sound out/a.wav --script "D*40"                  # list every sound with its step, and the peak level
./out/game check  --script "D*60 Space A*30"               # same input = same game; a save holds everything
./out/game run    --script "D*40" --save a.json            # go on later with --load a.json
./out/game play                                            # a window; Escape closes it
./out/game play   --frames 60 --size 1920x1080             # draws without showing: a test without a person; `frame_ms` tells the average and slowest frame
```

**Work on the running game through MCP.** `.mcp.json` in the project starts `./out/game mcp` (build once first). The loop: `game_state`, `game_play` with a script, `game_look`, edit `game/game.blood`, `game_reload`. A reload takes a second or two and keeps the state; fields you add start as in a new game. `game_set_state` puts you straight into a situation, `game_save` and `game_load` bring you back to it. Compiler errors, crashes and endless loops come back as answers and leave the game as it was. Ask the user to run `./out/game live`: a window on the same game, where they can play while you change it.

For the browser, build and serve the project folder, then open <http://localhost:8000/web/>:

```bash
blood build game --target wasm32-unknown-unknown --emit cdylib --release --opt 3 --lto full -o out/game.wasm
python3 -m http.server 8000 --bind 127.0.0.1
```

`game/web.blood` and `web/` work for any game; leave them alone. In the page, `pora.save()`, `pora.load(text)`, `pora.play(script)` and `pora.status()` do what the commands above do, and saves move between Mac and browser. `?script=D*40&w=640&h=360` plays a script and stands still, for a screenshot. To publish, upload only `web/`, `out/game.wasm` and `out/shaders/*.wgsl`.

Script parts are `what*steps`, joined by spaces: keys (`D`, `Space`, `MouseLeft`, `Num1`, `Up`...), `mouse:DX,DY` per step, `at:X,Y` for the pointer and `stick:X,Y`, `look:X,Y` for the gamepad sticks (all -1 to 1), `wait`. Join with `+`: `W+mouse:4,0*30`.

In `step`: `inp.axis(.A, .D)`, `inp.held(.W)`, `inp.pressed(.Space)` (only the step it goes down), `inp.mouse_dx`.
`inp.go()` is where the player wants to go, `(right, up)`: W A S D, arrows, gamepad and stick together. The gamepad's buttons are keys (`.PadA`, `.PadR2`, `.PadStart`...) and its right stick is `inp.look_x`, `inp.look_y`. Support it in every game: it costs one `||`.

Menus: keep a `pora_game.Menu` in the state and use the same rectangles in `step` and `draw`. Pointer, arrows, Enter and gamepad work by themselves.

```text
priv fn menu_rects(screen_w: f32) -> Vec<pora_game.Rect> { pora_game.column(2u32, screen_w * 0.5f32, 400.0f32, 320.0f32, 64.0f32, 18.0f32) }
if g.menu.step(inp, menu_rects(inp.screen_w).view_of()) is .Some(i) { if i == 0u32 { g.begin() } else { g.help = true } }   // step
s.buttons(g.menu, menu_rects(s.screen_w).view_of(), ["PLAY", "HOW TO PLAY"], pora_game.rgb(0x2f6fd0))                        // draw
```

For single buttons there are `inp.over(rect)` and `inp.clicked(rect)`.
In `draw`: `s.camera = .Flat { x, y, height }` or `.Look { eye, target, fov_deg }`, `s.cube(center, size, color)`, `s.cube_with(center, size, yaw, color, glow)`, `s.cube_turned(center, size, turn, color, glow)` with a `Quat`, `s.ball(center, radius, color, glow)`, `s.tube(center, radius, length, turn, color, glow)`, `s.light(pos, radius, color, strength)`, `s.sky`, `s.sun`, `s.ambient`, `s.capture_pointer = true` for mouse look.

Flat shapes are drawn over the 3D picture, each one over those before it, so draw the background first:

```text
s.picture(HERO, COLORS, .World { at: pos }, 1.0f32, pora_game.AS_DRAWN)      // pixel art, 1 m high, centred on pos
s.panel(.Screen { x: 92.0f32, y: 44.0f32 }, 136.0f32, 48.0f32, 12.0f32, [0.0f32; 3], 0.45f32)  // width, height, corner radius, color, opacity
s.gauge(.Screen { x: 92.0f32, y: 80.0f32 }, 136.0f32, 14.0f32, g.life / 10.0f32, pora_game.rgb(0xd82020))  // a bar for life or energy: width, height, how full (0 to 1), color
s.font = .Carved                                            // smooth stone capitals, sharp at every size; without this line text is pixel art
s.text("COINS 3", .Screen { x: 24.0f32, y: 44.0f32 }, 21.0f32, .Left, pora_game.WHITE)
```

- Pixel art is a constant list of equally long rows, one letter per pixel, '.' empty, with colors `"R=d82020 K=101010"`. Letters without a color and uneven rows are errors. Draw your own characters; never copy one from an existing game.
- `.Screen` is always 720 high and `s.screen_w` wide, (0, 0) top left. `.World` works in both cameras; in 3D it is a label over everything.
- For a flipped, turned, tinted or faded picture, copy `AS_DRAWN` and change its fields.
- `pora_game.rgb(0xd82020)` turns a web color into the linear color all of these take. Pictures, panels, text and the plain sky show exactly that color; the top of a box in the sun comes close to it. At most 32 lights reach a surface. The sun casts shadows, and so do the 4 lamps that matter most for the picture (wide and close to what the camera looks at); the shadow fades before another lamp takes over. All other lamps shine through walls, so leave out lights in rooms the player cannot see. Put a lamp a little above or beside its holder, or the holder shades the room. For the dark, set `s.sun_strength = 0.0f32` and a small `s.ambient`.
- `s.clouds = true` makes a sky with clouds and a sun where `s.sun` points. When `s.sky` is dark, it is a moon with stars.

What solids are made of stays set until you change it: `s.surface = .Stone` (`.Wood`, `.Earth`, `.Metal`, `.Plain`) before `s.cube`, `s.ball`, `s.tube`. Edges of boxes look worn. Build walls and floors from single blocks with slightly different colors and sizes; one large box looks fake. Put a dark box just behind the joints, or light shines out of them. `draw_masonry`, `draw_pier` and `draw_slab` in the action starter's `place.blood` do this with courses, broken tops and cracked slabs. Light from lamps and from the sun bounces off what it hits, in its color, by itself. Solids with a `glow` above about 1 shine into the air around them and cast no lamp shadow. `s.quality = .Fast` switches lamp shadows, dark corners and glow off and takes about half the time per frame; `./out/game render` answers with the `lighting` in use.

There are three kinds of lighting, and a game needs no code for them:

| `lighting` | Where | What it does |
|---|---|---|
| `traced` | Macs with M3 or newer and Windows PCs with DirectX Raytracing 1.1, by itself | Soft shadows of the sun and all lamps, light that bounces on and on, light from everything with a `glow`, and mirrors of what is off the screen in puddles and metal |
| `rich` | Browsers, older Macs and graphics cards, `--rays off` | Shadows of the sun and 4 lamps, one bounce, puddles that mirror lamps |
| `fast` | `s.quality = .Fast`, `.Flat` cameras | Sun shadows only |

Look at a place in both: `render out/a.png` and `render out/b.png --rays off`. Closed bright rooms are clearly darker in `rich`, so add a little `s.ambient` or a lamp there instead of trusting the bounces. In `traced`, all lamps cast shadows, so a lamp inside its holder is dark.

`s.fog = 0.016f32` makes haze in the color of `s.sky`, `s.sun_color` turns the sun into a moon. `s.wet = 0.6f32` is rain on stone and earth: darker, shinier, with puddles that mirror lamps.

A place needs things in it. They are sculpted with code like characters, and there are ready ones:

```text
s.prop("statue", pora_actor.statue, pos, pora_math.Quat.from_yaw(1.2f32), 1.0f32, pora_game.WHITE)  // also rubble, pebbles, bones, brazier, dead_tree
fn blood() -> pora_actor.Figure { pora_actor.splash([0.026f32, 0.001f32, 0.0008f32]) }              // flat and shiny: blood, oil; let one grow under a body
s.grass(pos, 0.3f32, [0.24f32, 0.23f32, 0.09f32], time)                                            // one tuft 0.3 m high; set hundreds
s.ivy(top, away_from_wall, 2.0f32, [0.075f32, 0.105f32, 0.030f32])                                     // hangs 2 m down a wall from `top`
fn runner() -> pora_actor.Figure { pora_actor.carpet([0.085f32, 0.008f32, 0.008f32], [0.16f32, 0.085f32, 0.022f32]) }  // worn, 1.9 by 3 m, lay them end to end along Z
fn flag() -> pora_actor.Figure { pora_actor.banner([0.13f32, 0.012f32, 0.01f32]) }                 // hangs down from pos
```

- A new thing is a function that returns a `Figure` with all shapes on `.Ground`, in metres from the point it stands on. Copy the nearest one from `engine/pora_actor/props.blood`. `f.rocky(0.02f32, 0.15f32)` breaks the surface like old stone or bark, `f.folds(0.01f32)` folds cloth.
- Give each one many places with other turns and sizes. A prop has no collision, so keep walkers out yourself, or add a wall to the `World`.

See-through things in the world, hidden by what stands in front of them. `time` is seconds from your state:

```text
s.flame(foot, 0.6f32, [1.0f32, 0.34f32, 0.05f32], time)       // add s.light, or it lights nothing
s.glow(at, 0.4f32, [0.42f32, 0.1f32, 1.0f32], 0.9f32)          // sparks, spells, halos
s.smoke(at, 2.6f32, [0.1f32, 0.12f32, 0.16f32], 0.16f32, time) // large, faint and low: mist
s.trail(g.trail.view_of(), color, 0.7f32)                      // the last eight places of a blade, as pora_game.Edge
s.sheet(edge_a, edge_b, color, [0.0f32, 1.0f32], [0.0f32, 1.0f32], 1.0f32)  // beams, shock waves
```

## Characters

A `pora_actor.Actor` in the state is a body that moves like a recorded person. You say where it should go; motion matching picks the recording and keeps the feet on the ground:

```text
let hero = pora_actor.Actor.new(pos)              // .style = .Free .Armed .Crouched .Zombie .Heavy; .height in metres
g.hero.step(want, .None)                          // each step; want is a velocity, .Some(yaw) looks somewhere else
g.hero.play(.Slash)                               // a whole body move, its steps move `pos`; play_upper(.Block) lets the legs walk on
if g.hero.landed { }                              // true in the one step in which the strike hits
g.hero.busy(), g.hero.doing(.Roll), g.hero.forward(), g.hero.joint(.Head), g.hero.on(.RHand, off)
s.actor(g.hero, "knight", pora_actor.knight, g.flash)   // in draw; flash 0 to 1 after a hit
```

- Never move the body with your own animation code, and never set `vel`. Change `pos` only to keep it out of walls and others.
- `blood show pora_actor.Move` lists the moves: strikes, shooting, magic, rolls, hits, deaths, daily life. Speeds that look right: walk 1.4, run 3 to 5.5, zombie 0.6 to 1.5, heavy 1.3 m/s.
- Ready looks: `knight`, `ghoul`, `brute`, `cultist`. A new character is a function that returns a `Figure`; copy the nearest one from `engine/pora_actor/looks.blood` and change it. Its places are metres in the T-pose of a 1.8 m person who looks along -Z, and `engine/pora_actor/rig.blood` says where each joint is.
- A figure is layers from the skin outwards: `f.body(build, Paint.skin(c))`, `f.head(..)`, then `f.layer(Paint.metal(c), .Stiff, 0.004f32)` and shapes: `ball`, `limb`, `slab`, `ring`, `blade`, `cover(joints, grow)` for clothes over the body; `cutting = true` takes away. Left shapes appear on the right too unless `one_side`.
- Building one takes 0.1 to 0.4 s, so call `s.figure("ghoul", pora_actor.ghoul)` in every `draw` for all that may appear later. At most 70 figures in a game, props included, and about 180 characters at once.
- Look at each new figure from the front, the side and behind, and in motion, before you call it done.
- Foes that walk around walls: `let ground = pora_game.Ground.new(middle, half_m, 0.5f32)`, `ground.close_round(pillar, radius)` and `ground.close_box(center, size, yaw, room)` (add the walker's width), then once per step `let ways = ground.ways_to(hero)` and for each foe `ways.dir(ground, foe)`: the direction to walk, zero when there is no way. For rooms joined by doors start with `ground.close_all()` and open the floors with `ground.open_box(...)` and `ground.open_round(...)`.
- Call `s.figure(name, build)` for everything the game can ever show in the first picture, also for things that appear later. A shape built in the middle of a fight stops the game for about 40 ms. Test it: `s.meshes_version` must not change after the first picture.
- The `action` starter shows a full fight: strikes in a row, blocking, rolling, waves, a boss, skills, loot (these three in its `powers.blood`), a gate that opens into a second area (`place.blood`), blood that stays, and a third person camera that swings up over walls and foes instead of losing the hero. Copy its `move_camera` for any game seen from behind.
- The recordings are free to use with credit: a published game must show the line in `engine/pora_actor/MOTION_CREDITS.md`.

Physics is a `pora_game.World` in the game's struct, so saves, replays and the browser get it for free:

```text
g.world = pora_game.World.new()                       // new_flat() for 2D: everything stays in the plane z = 0
let id = g.world.add(pora_game.Body.crate(pos, size)) // also .ball(pos, radius), .wall(pos, size), .walker(pos, radius, height)
g.world.walk(g.hero, speed, jump)                     // before step; true while it stands on something
g.world.step()                                        // once in each step of the game
g.world.push(id, push)                                // kg m/s; push_at(id, push, at) also turns it; blast(at, radius, speed)
if g.world.ray(eye, dir, 100.0f32, g.hero) is .Some(hit) { }   // hit.id, .distance, .at, .normal
s.body(g.world.bodies[i], color)                      // in draw: the body in its shape
```

- `blast` also throws walkers; they walk again after a third of a second (`thrown_s`). Doors and lifts are walls with `kind = .Driven` and a `vel`.
- Keep ids, never indexes: `find(id)` gives the index now. `tag` is yours, for "crate" or "enemy".
- Set `density`, `friction`, `bounce`, `ghost` (touches without stopping, for pickups and triggers) before `add`. `touching(id)` lists what it touches; `hits` holds the impacts of the last step, for sounds and damage.
- `add_tiles(rows, 'X')` turns rows of text into solid ground.
- Up to about 400 moving bodies fit in a step (1.6 ms on an M5 Pro); resting ones cost almost nothing. There are no joints, ropes, vehicles or terrain meshes yet, and walkers do not climb steps.

Sound and music are text too, called in `draw` in every frame:

```text
const COIN_SOUND: str = "square 988 0.06 0.35 | square 1319 0.22 0.35"   // WAVE HZ[-HZ] SECONDS [VOLUME]
const TUNE: str = "bpm 132 | square 0.16 E5 - G5 . | triangle 0.4 C3 . G3 . | drums 0.35 k h s h"
s.sound(COIN_SOUND, g.collected, 0.7f32)              // plays each time the number grows
s.sound_at(STEP_SOUND, e.steps, 0.5f32, e.pos)        // comes from a place in the world
s.music(TUNE, 0.45f32)                                // loops for as long as it is called
```

- Waves: `square`, `triangle`, `saw`, `sine`, `noise` (high is hiss, low is rumble). `|` puts parts one after another, `+` on top of each other, `880-440` glides.
- A sound needs a number in the state, so count what should be heard: `jumps`, `shots`. Never call it only sometimes.
- In a tune each step is half a beat: `-` holds the note, `.` is silence, drums are `k` `s` `h`. Shorter tracks repeat. Write your own melodies; never copy a known one.
- You cannot hear it, so read the list from `./out/game sound` or `game_listen`: right steps, right number in `totals` (`heard` stops after 200), `peak` between 0.1 and 0.95. Then ask the user to listen.

`blood show pora_game.Body` (or any name) prints a definition with its comments, and `blood show pora_game.World.walk` a function: quicker than reading `engine/`.

**Open the PNG and look at it** before saying it works.

Limits you will meet: at most 4,096 solid shapes (boxes, balls, tubes), and 16,384 flat shapes (each letter is one). `dropped` in the output counts what did not fit. Vulkan does not draw flat shapes yet.

## Keep rules and drawing apart

```blood
namespace skill_examples.rules

@derive(Copy, Eq)
pub struct Input { pub move_x: f32, pub jump: bool }

@derive(Copy, Eq)
pub struct Player { pub x: f32, pub y: f32, pub vy: f32, pub stride: f32 }

const DT: f32 = 1.0f32 / 60.0f32
const STRIDE_M: f32 = 1.6f32

/// One fixed step. The same inputs always give the same result, so replays and tests are exact.
pub fn Player.step(mut p: Player, inp: Input) {
    let dx = inp.move_x * 5.0f32 * DT
    p.x += dx
    if inp.jump && p.y <= 0.0f32 { p.vy = 7.0f32 }
    p.vy -= 20.0f32 * DT
    p.y = std.f32.max(0.0f32, p.y + p.vy * DT)
    if p.y <= 0.0f32 { p.vy = 0.0f32 }
    // Legs advance by distance walked, never by time, or the feet slide
    let ph = p.stride + std.f32.abs(dx) / STRIDE_M
    p.stride = ph - std.f32.floor(ph)
}

test "running covers ground and moves the legs" {
    let p = Player { x: 0.0f32, y: 0.0f32, vy: 0.0f32, stride: 0.0f32 }
    for _ in 0u32..60u32 { p.step(Input { move_x: 1.0f32, jump: false }) }
    assert std.f32.abs(p.x - 5.0f32) < 0.01f32
    assert p.stride > 0.0f32
    p.step(Input { move_x: 0.0f32, jump: true })
    assert p.y > 0.0f32
}
```

## Drive the bundled ARPG

```bash
blood build pora_cli.main --export-rt --release -o out/pora
./out/pora render out/a.png 1920 1080 beauty 90 metal --location sunken_mire
./out/pora playtest 600 40
./out/pora capture-grid out/grid.png 1920 1080
./out/pora mcp
```

- Locations: `ashen_highlands`, `sunken_mire`, `obsidian_catacombs`. Diagnostic modes include `albedo`, `normals`, `depth`, `tris`, `motion`.
- MCP file arguments must stay inside the project folder. Outputs end in `.png`, `.json` or `.ppak`; put them under `out/`.
- Unknown options, misspelt level keys and wrongly typed MCP arguments are errors that suggest the right name.
- `playtest` takes 0 to 48 enemies and fails when nothing happened. Read its `warnings` too.
- Level keys that set up the fight: `hero_spawn` `[x, z]` (also where the party comes back after dying), `initial_enemies` (roaming enemies; leave it out for the location's own 35, `0` for none), enemy placements (`blight_swarm`, `magma_brute`: real enemies), and `lights`: `{"pos": [x, metres above ground, z], "color": [r, g, b], "intensity": 0-250, "radius": 0-64}`. At most 48 enemies in total.
- Not real yet: props placed in a level have no collision, and `arena_half_m` only limits where things may be placed.
- A pixel is lit by the 48 lights that reach the view best. Check lighting with `node scripts/check_lights.mjs`, not with the `lights` count.
- Tools print one JSON object. Check `ok`, then check that the numbers make sense for what you asked.

## Animation rules learned the hard way

- `action_timer` counts **down**. Poses take a forward 0 to 1 phase: `HeroArpgState.anim_time`, `EnemyArpgState.anim_time`.
- Set `action_dur` wherever you set `action_timer`, and return to `ACTION_TAG_LOCOMOTION` when it ends.
- Leg speed comes from ground actually covered (`gait_speed`, `stride_phase`), not from `vx`/`vz`, which hold only knockback for enemies.

## Before saying "done"

1. A test that failed before your change now passes.
2. You looked at the picture. For motion, look at several frames in a row: legs move while walking, attacks wind up, strike and recover, feet don't slide.
3. `blood lint` is clean, then `bash scripts/verify_all.sh` once at the end.
4. Report what you did not check.

## Co-op

To measure what a frame costs, run `out/pora play 960 540 240 beauty --present off` and read `avg_gpu_us` (sizes are window points; Retina doubles them). It draws without showing anything. In a shown window every frame looks equally expensive, because the GPU slows down to fit the refresh and the system compositor's work is counted in. Close other programs that use the GPU first.

The bundled ARPG supports 2-4 players. When one leaves, their hero stands still and the others play on. Start the lobby with `node web/lobby_server.mjs`, then join with `out/pora play --room ABCD-EFGH` or in the browser.

- Seeds are 32-bit: a room uses only the low 32 bits of `--seed`. `--room` cannot be combined with `--level`.
- Only player slot 0 can switch location or reroll the seed.
- `--allow-origin https://example.com` lets a page on another site connect. `--max-clients N` limits connections (default 256).
- Limits: the native client has no TLS, so use it only on a trusted network. If player 1 leaves, nobody can switch location until a new match starts. Hot reload does not affect a running co-op match.
