# Pora Engine

A game engine built for AI coding agents, written in [Blood](https://github.com/anomalyco/blood). The goal: describe any game in conversation, and an agent builds it without a human opening an editor.

Dual-licensed under **MIT OR Apache-2.0**. Targets macOS (Metal), Linux (Vulkan), Windows (DirectX 12) and the browser (WebAssembly + WebGPU).

## Status: early, not ready for general use

Today Pora is one playable action-RPG demo on top of a real renderer. It is being turned into an engine for any game. The plan is [`docs/TRAJECTORY.md`](docs/TRAJECTORY.md); the evidence behind this page is [`docs/audit-2026-12-30/`](docs/audit-2026-12-30/).

| Area | Works today | Not there yet |
|---|---|---|
| Making games | Editing the bundled ARPG. New games with `pora new`, made of pixel art, text, boxes, balls, lights, physics, menus, gamepad, sound and music, on Mac and in the browser. MCP and code reload in the running game | Your own meshes and textures, a smooth font |
| Geometry | Cluster detail levels, visibility buffer, software and hardware rasterizing | Hierarchy culling, geometry streaming |
| Lighting | Sun shadows, screen-space ambient light, half-resolution ray tracing on supported hardware, filmic tone mapping, bloom | Many shadowed lights (about 12 are shaded), real global illumination |
| Textures | A compact block-compressed material atlas | High-resolution filtered textures. The "neural block" format is not neural |
| Characters | Skinned heroes and enemies with walk and attack motion made by code | Good-looking models. A character builder that agents drive with code is planned |
| Anti-aliasing | Temporal, at native size | Upscaling |
| Multiplayer | Rollback co-op, 2-4 players, native and browser, through a lobby with per-client limits | Encryption in the native client, moving the host role when player 1 leaves |
| Physics | Rigid bodies, characters and rays for new games, in 3D and 2D, the same on Mac and in the browser. The demo has its own | Joints, vehicles, terrain meshes. A Jolt wrapper exists but no game uses it |
| Agent tools | 21 MCP tools, headless rendering, deterministic playtests, sub-second checks after an edit | The ARPG's tools do not share one live session; new games do |

Measured on an Apple M5 Pro at 1080p: about 4.2 ms of GPU time per frame in the demo scene (36,000 to 48,000 triangles, a light load). On Windows, new games run on DirectX 12 and are checked in CI without a graphics card, so nothing is known about speed there. Linux draws only the demo.

## Quickstart

Requires Blood `0.0.28`, Khronos Slang `2026.24.2` in `.tools/slang/bin/slangc`, Clang 16+, CMake 3.16+, Node.js, and on macOS the Xcode Command Line Tools. Visual comparison uses [`uidiff`](https://github.com/Porabuild/uidiff).

```sh
bash scripts/build_joltc.sh
bash scripts/fetch_miniaudio.sh
bash scripts/compile_shaders.sh

blood check --all-errors
blood build pora_cli.main --export-rt --release -o out/pora
./out/pora render out/arena.png 1920 1080 beauty 90 metal
./out/pora play

# Browser build
blood build pora_web --target wasm32-unknown-unknown --emit cdylib --release --opt z --lto full -o web/pora_web.wasm
./out/pora cook-web-assets web/wave9_assets.ppak
python3 web/serve.py

# MCP server for coding agents, and the full verification gate
./out/pora mcp
bash scripts/verify_all.sh
```

## For AI agents

Start with [`AGENTS.md`](AGENTS.md), then the skills. Their Blood examples are compiled and run by `scripts/test_skills.mjs`.

- [`blood-language`](.agents/skills/blood-language/SKILL.md): how to write Blood.
- [`pora-engine`](.agents/skills/pora-engine/SKILL.md): how to build, run and check a game, with [starter games](.agents/skills/pora-engine/starters) that `pora new` turns into a project of your own.
- [`examples`](examples/README.md): two finished games, a pixel art platformer and a shooter. Start from one with `pora new FOLDER --kind acorn-moon` or `dead-orbit`.

## Documentation

- [`docs/TRAJECTORY.md`](docs/TRAJECTORY.md): current plan and decisions
- [`docs/LICENSING_AND_STACK.md`](docs/LICENSING_AND_STACK.md): licences
- The other files in `docs/` are earlier design notes and wave contracts. Where they disagree with the plan or the audit, the plan and audit are right.

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
