# AI-Agent-First Game Engine Design: How Claude, Codex & Antigravity Build Frontier Games Faster Than Any Engine

> **Core Thesis (+ Law #0):** Existing engines (Unreal 5, Unity, Godot 4, Bevy, Three.js) were built for human GUI editors and carry decades of legacy compatibility debt. When AI coding agents use them, they hit the **Multimodal Cliff** (spatial blindness, ugly/broken shaders, GUI-hidden state, slow compiles, zero automated playtesting). **Pora Engine** eliminates all 5 failure modes structurally in **Blood (`v0.0.25`)** while enforcing **Law #0 (`AGENTS.md`): Zero Legacy, Zero Backwards Compatibility, Pure 2026–2030 Bleeding-Edge Frontier**.

---

## 1. The 5 AI-Agent Failure Modes — Structurally Eliminated

| # | AI-Agent Failure Mode | Why Legacy Engines Fail Agents | How Pora Engine Eliminates It Structurally |
| --- | --- | --- | --- |
| **1** | **Spatial Blindness** (floating props, clipping, out-of-frustum spawns, axis confusion) | Raw `Vec3` literal guesswork across inconsistent axes/units | **Semantic 3D Constraint Scene IR** (`.OnTopOf`, `.Beside`, `.OnRing`, `.Facing`) + global invariant (**RH, Y-up, -Z forward, 1u = 1m**) + **`pora_scene_lint`** exact `fix_hint`s + **`pora_query_spatial`** oracle |
| **2** | **Ugly Prototypes & Black-Screen Shaders** | Manual lighting, shadow bias, tonemapping, PBR & shader permutation setup | **"AAA by Default" Look-Dev** (OpenPBR + 8:1 Neural-Block SVT + VSM PCSS + ReSTIR MegaLights + HW/SW RT + GI/GTAO + AgX + TSR) + **13 Diagnostic Buffers** (incl. authentic Nanite Clusters, Triangles & SW/HW Raster Split!) |
| **3** | **Broken Gameplay on WASD** (tunneling, camera clipping, dt bugs, frame hitches) | Ad-hoc `pos += vel * dt` without deterministic automated testing | **Swept-Capsule CCD + Fixed-Timestep Sim + `@budget(max_heap_allocs: 0)`** + **Blood VM `std.Tape` deterministic fuzzing/shrinking** + **`< 0.1 ms` `RespawnSnapshotRing`** |
| **4** | **No Eyes / Slow Multimodal QA** | 30–120s rebuilds; raw screenshots hide AA/motion/depth defects | **~30 ms `blood check` + live `dylib` hot-reload (`pora_reload`)** + **17-tool native streaming MCP** + **`uidiff` OKLab parity (`boxes=[]`) & `uidiff motion` (`stutter=0, teleports=0`)** + **`pora zoom-audit`** (`1m -> 500m`) |
| **5** | **Performance Cliffs & Legacy Regression** | 50 lights tank FPS; agents fall back to naive LOD0/HLOD hacks when bugs appear | **1,024-light constant-cost ReSTIR MegaLights**, **True Nanite QEM DAG + Hybrid SW/HW VisBuffer**, **Live `pora_jobs` parallelism**, **`CompetitiveEsports <= 2.0 ms`**, and **Law #0 Frontier Audit Gate** banning legacy shortcuts! |

---

## 2. Mandatory Pre-Wave AI Agent & Researcher Protocol (Law #0)

Before any AI architect, researcher, or coder freezes a wave (`Phase X.0`) or proposes a design:
1. **Audit against [`docs/BLEEDING_EDGE_2026_AUDIT.md`](BLEEDING_EDGE_2026_AUDIT.md):** Identify which legacy shortcuts are being **deleted** in this wave and verify no legacy fallback is being preserved.
2. **Never Downgrade Under Pressure:** If a bleeding-edge algorithm hits a bug (Z-fighting, seam crack, atomic race, cross-backend diff), diagnose and fix the mathematical root cause — **never revert to `lod == 0`, discrete HLOD rings, raw `RGBA8` textures, or un-wired synthetic probes**.
3. **Empirically Verify 4-Target Slang & Core WebGPU Portability Up Front:** Test new Slang intrinsics across SPIR-V 1.6 (`caps <= {1, 50, 4427}`), Metal 4 MSL, Core WebGPU WGSL (`<= 8` storage buffers/stage), and HLSL SM 6.6 BEFORE freezing the ABI contract!

---

## 3. Declarative Scene IR, `LevelSpec v1` & Dual Asset Authoring

- **Zero Opaque State:** Every arena, biome (`eday_courtyard`, `sunken_crypt`, open-world sectors), prefab, OpenPBR material, and GPU POD lives in strongly typed Blood or validated declarative **`LevelSpec v1` JSON** (`packages/pora_scene/level_api.blood`, `level_loader.blood`).
- **Dual Asset Pipeline:**
  1. **Deterministic Shape-as-Code (`pora_assets/mesh_cooker.blood`):** Multi-part procedural `.glb` sculpting with outward-CCW guarantees, analytical UVs, vertex AO, and skeletal weights.
  2. **glTF 2.0 `.glb` + KTX2 / 8:1 Neural-Block SVT + Nanite `.ppak` Cooker (`pora_geometry/nanite_dag.blood`, `pora_assets/neural_block_svt.blood`, `pora_io/nanite_ppak.blood`):** Automatic boundary-locked QEM Cluster Group DAG construction with mathematical 0-crack verification + 4096B NVMe `.ppak` packaging.

---

## 4. Closed-Loop Multimodal QA: 17-Tool Streaming MCP + `uidiff` + Nanite Diagnostics

```mermaid
flowchart TD
    A["Claude / Codex / Antigravity edits Blood, LevelSpec v1, or Slang"] --> B["pora_reload (~30ms blood check + state-preserving dylib swap)"]
    B --> C["pora_scene_lint + pora_shader_check (smoothstep + SPIR-V cap isolation + 4-target compile)"]
    C --> D["pora_playtest (Fixed-step headless input script -> Wave 10: 1,000x multi-threaded batch RL)"]
    D --> E["pora_render_frame / pora_capture_grid (Beauty, Normals, VSM, GI, RT, Clusters, NaniteTriangles, NaniteRasterSplit)"]
    E --> F["pora_visual_audit + pora_compare_renders (uidiff OKLab boxes=[] + uidiff motion stutter=0, teleports=0 + 1m->500m zoom-audit)"]
    F --> G["pora_perf_report + pora_streaming_stats (GPU pass us, SW/HW cluster split, NB-SVT VRAM, NVMe .ppak us)"]
```

### Canonical Streaming MCP Tool Surface (`packages/pora_cli/mcp.blood`, stdio JSON-RPC 2.0)

| Tool Group | MCP Tools (All 17 Shipped, Persistent-Pipe Zero-Deadlock) | Structured Output for Agents |
| --- | --- | --- |
| **Code & Hot-Reload (3)** | `pora_reload`, `pora_shader_check`, `pora_emit_abi` | ~30ms check diagnostics, live state-preserving dylib swap, 4-target Slang + ABI byte-parity |
| **Declarative Level Authoring (6)** | `pora_load_level`, `pora_spawn_prefab`, `pora_export_scene`, `pora_scene_lint`, `pora_query_spatial`, `pora_scene_mutate` | Live biome/JSON level loading, ground-snapped overlap-checked prefab spawning, live scene mutation + undo, JSON export, exact geometric `fix_hint`s |
| **Multimodal Visual & Motion QA (4)** | `pora_render_frame`, `pora_capture_grid`, `pora_visual_audit`, `pora_compare_renders` | 1080p Beauty + **13 Diagnostic Modes** (`0=beauty .. 10=rt`, **`5=clusters`**, **`11=nanite_triangles`**, **`12=nanite_raster_split`**), 2×2 contact sheets, `uidiff` OKLab parity & motion verdicts |
| **Performance, Streaming & Netcode (4)** | `pora_playtest`, `pora_perf_report`, `pora_streaming_stats`, `pora_net_inspect` | Per-pass GPU µs, SW vs HW Nanite cluster telemetry, NB-SVT VRAM, NVMe `.ppak` read µs, `<0.1ms` respawn µs, live `pora_jobs` speedup, rollback desync = 0 |

### Authentic UE 5.9 Nanite Diagnostic Modes (Wave 8)
When debugging micropolygon geometry or LOD cuts, agents never guess from Beauty RGB alone:
- **Mode `5` (`clusters`):** True Visibility Buffer per-cluster hash (`cluster_id, instance_id, lod_level`) — immediately reveals DAG LOD refinement across distance.
- **Mode `11` (`nanite_triangles`):** True Visibility Buffer per-triangle hash (`vis_slot_id, tri_id`) — verifies sub-pixel / micropolygon triangle density & zero Z-fighting.
- **Mode `12` (`nanite_raster_split`):** **Cyan** (GPU Software Micro-Triangle Compute Rasterizer) vs **Amber** (Hardware Meshlet VisBuffer Rasterizer) — proves hybrid SW/HW routing is active across the zoom curve!

---

## 5. Pillar 5: 1,000× Headless Accelerated AI-Agent Simulation (Wave 10 Frontier)

Because Pora Engine's entire gameplay simulation (`pora_ecs`, `pora_physics`, `pora_anim`, `pora_world`, `pora_game_survivors`) is **100% Pure Blood, zero-alloc, deterministic, and decoupled from GPU presentation**:
- **Wave 7–8 Foundation:** Deterministic `pora playtest` + Blood VM `std.Tape` fuzzing/shrinking (`--replay bt1_...`) + live `pora_jobs` multi-threaded stepping + `< 0.1 ms` `RespawnSnapshotRing` checkpoint resets.
- **Wave 10 Frontier (`1,000×` Accelerated Headless Batch Sim):** Fan out hundreds of parallel seeded headless worlds across `pora_jobs` worker threads with zero GPU stalls (`~1,000×` faster than real-time!), enabling AI coding agents and RL playtesters to evaluate thousands of balance/pathing/combat episodes in seconds, auto-shrink edge-case bugs, and render `uidiff` video proof only for failing trajectories!
