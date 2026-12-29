# Vibe-Coder Market Research (2025–2026) & Pora Engine Vertical-Slice Strategy

## 1. What Vibe Coders Actually Build Most Often

Empirical analysis of 2025–2026 vibe-coding game jams (Vibe Jam, VibeTopList, Claude Code / Cursor / Codex / Bolt / Lovable showcases) reveals a clear hierarchy of genres users ask AI agents to build:

| Rank | Genre | Why Vibe Coders Love It | Where Existing Engines Fail Them |
|---|---|---|---|
| **1** | **Survivors-likes & 3D/2.5D Arena Horde Shooters** (*Vampire Survivors*, *Brotato*, *Risk of Rain*-style waves) | Tight, addictive loop; clear numeric upgrades; easy to prompt new weapons/enemies/bosses in one turn; instantly fun to play and share. | Three.js/Canvas chokes at 500–2,000 enemies + dynamic spell lights + shadows; looks flat without manual post-FX; naive physics tunnels. |
| **2** | **Idle / Incremental RPGs, Management & Tycoon Sims** | Rich state graphs, upgrade trees, inventories, economy dashboards—AI coding agents excel at data-driven logic & UI. | Godot/Unity/UE5 UI layout is painful for text-only agents; Three.js forces mixing DOM overlays with 3D scenes clumsily. |
| **3** | **3D Stylized Exploration / Arcade Sandboxes & Mini-Sims** (flight sims, rolling-ball physics, cozy isometric dioramas, FPS maze crawlers) | High visual wow-factor on social feeds; users want "build me a 3D game that actually looks gorgeous and runs in my browser." | Agents suffer severe **spatial blindness** (floating trees, clipping walls), broken cameras, pitch-black shaders, and zero visual verification. |
| **4** | **Instant-Share Browser Puzzles & Arcade Classics** | Viral 1-click URL sharing (zero Steam download friction) drives 90%+ of player traffic for vibe-coded games. | Unreal dropped Web export; Unity/Godot web builds are heavy (20–100 MB) and slow to boot. |

---

## 2. Why **Pora Arena** (3D Stylized Survivors-Like Horde Arena) Is Our Ideal Vertical Slice

To prove Pora Engine beats Unreal, Unity, Godot, Bevy, and Three.js for AI coding agents, our first vertical-slice benchmark game (**`packages/pora_game_survivors`**) directly targets **#1 + #3 + #4 simultaneously**:

1. **Massive Entity Throughput (`@derive(std.SoA)`):** 500–1,024+ simultaneous enemies, projectiles, hit flashes, and XP gems updating at **120 Hz** with **0 heap allocations per tick** (enforced by `@budget(max_heap_allocs: 0)`).
2. **"AAA by Default" Look in 1080p:** Physically based Cook-Torrance GGX shading, glowing dynamic point lights on braziers/projectiles/player aura, hemisphere sky + directional sun + soft contact shadows, volumetric distance haze, and **AgX filmic tonemapping**—so even a 30-line agent game looks polished immediately.
3. **Zero Spatial Bugs:** Courtyard floor, 12 ringed marble pillars, central obelisk, and corner braziers are placed via **`pora_scene` Semantic Constraints** (`.OnTopOf`, `.OnRing`, `.Beside`) and validated by `pora lint` (zero overlaps, zero floating objects, verified player navigability).
4. **Cross-Platform Native + Instant Browser Share:** Exact same Blood game code renders at **120 FPS on macOS Metal** AND compiles to a tiny **WASM32 + WebGPU** bundle playable in Chrome/Safari with zero install!
5. **Closed-Loop Agent QA:** Agents can prompt new enemy archetypes, weapons, arena layouts, or lighting presets, then verify via `pora mcp` (`pora_scene_lint` -> `pora_playtest` -> `pora_render_frame` -> `uidiff` visual & motion teleport audit) in seconds!
