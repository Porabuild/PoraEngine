# Pora Engine — Wave 10 Frozen ABI Contract (`docs/WAVE10_ABI_CONTRACT.md`)

**Status:** Frozen in Phase 10.0 (`main`)  
**Scope:** glTF `.glb` + 4K PBR Cook Pipeline -> Nanite QEM DAG / NB-SVT / `.ppak`, Deterministic GPU-Driven Procedural Biome/Dungeon Synthesis (3 Biomes, 4P Co-Op Zero Desync), PoE2 ~55° Top-Down Isometric Camera, Exact Boss HP/3-Phase HUD Contract, Zero `blood lint` Advice.

---

## 1. Non-Negotiable Laws & Invariants

1. **Law #0 — Zero Legacy / Zero Backwards-Compatibility:** Delete obsolete duplicate code and split-brain paths outright rather than wrapping them behind shims.
2. **100% Permissive Open Stack (`MIT OR Apache-2.0` / `MIT-0` / `BSD-3`):** Zero proprietary SDKs, zero GPL/LGPL.
3. **Cross-Backend Parity & Size Budgets:**
   - `web/pora_web.wasm` (`--release --opt z --lto full`): **`<= 248,000 B` macOS**, **`<= 262,144 B` (`256 KB`) Linux CI**. Zero `@derive(Show)` and zero `std.json` in WASM-linked packages (`pora_math`, `pora_rpg`, `pora_net`, `pora_assets`, `pora_web`, `pora_game_survivors`).
   - **Core WebGPU storage buffers strictly `<= 8` per shader stage.** (`nanite_sw_vis_cs` and `nanite_shade_cs` are **8/8 AT CAP**; zero new storage buffers may be added to them.)
   - **Core `.spv` modules strictly `<= {1, 50, 4427}`** (`rt_hw_query.spv` isolated at `[1, 50, 4472]`). Zero inverted `smoothstep(edge0 >= edge1)`. Zero Dawn/Tint WGSL warnings.
   - **Live 1080p Retina Apple M5 Pro:** `UltraAAA <= 5.5 ms` (`pso_compiles == 0`), `CompetitiveEsports <= 2.0 ms`.
   - **4-Backend Visual Parity:** Literal `boxes=[]` (`fg_iou >= 0.999` Metal vs WebGPU; `missing=extra=shifted=changed=0` across Metal 4, Vulkan 1.4 Lavapipe, DX12 SM 6.6 WARP, and Browser WebGPU).
   - **Zero `blood lint` findings** (0 errors, 0 warnings, 0 advice).
   - **Zero symlinks inside `packages/`** (`cp -cR` APFS copy-on-write for worktrees).

---

## 2. Law #0 Deletion Ledger (Wave 10)

| Item | Location | Action |
| --- | --- | --- |
| Split-brain standalone `arpgHandle` | `web/pora_webgpu.js` | **DELETE**; unify solo `ArenaGame` (group `3`) and co-op `WebCoopHost` (group `2`) with full `PlayerInput` + 40-word `ArpgHudSnapshot`. |
| 2-player hardcodes (`slotVal & 1`, `player_count=2`, single `pc`/`dc`) | `web/net_client.js`, `web/pora_webgpu.js`, `packages/pora_web/web.blood`, `packages/pora_cli/play.blood` | **DELETE**; upgrade to full 4-player co-op (`slot 0..3`, `player_count 1..4`). |
| Duplicate PNG decoder | `packages/pora_cli/png_grid.blood` | **DELETE** duplicate inflate decoder; route through `packages/pora_cook/`. |
| Shallow `32.2°` behind-the-back ARPG camera | Native `arena.blood`, `web/pora_webgpu.js`, CLI mouse ray-pick | **DELETE**; replace with single-source PoE2-style `~55°` isometric camera (`W10_CAM_*`). |
| Unseeded hardcoded terrain & encounters | `terrain_field.blood`, `rpg_sim.blood`, biome builders | **UPGRADE** to bit-deterministic `world_seed: u64` everywhere (`seed == 2026` preserves Wave 9 baseline bit-exact!). |

---

## 3. PoE2-Style Top-Down Isometric Camera (`~55°` Pitch)

Single-source constants exported from `packages/pora_rhi/rhi.blood` (mirrored in `web/pora_webgpu.js` & mouse ray-pick):

| Constant | Value | Meaning |
| --- | ---: | --- |
| `W10_CAM_OFFSET_Y` | `16.8 m` | Vertical eye offset above hero (`max(hy + 16.8, floor + 4.0)`) |
| `W10_CAM_OFFSET_Z` | `11.8 m` | Southward eye offset (`+Z`, ~54.9° depression angle) |
| `W10_CAM_TARGET_Y` | `0.85 m` | Look-at chest offset above hero feet |
| `W10_CAM_FOV_RAD` | `0.60 rad` | Tighter isometric FOV (~34.4°) eliminating behind-back distortion |
| `W10_VSM_ORTHO_HALF` | `20.0 m` | Directional VSM shadow frustum half-extent |

---

## 4. Three-Biome Seeded Terrain & Deterministic WFC Dungeon (`pora_math`)

| Constant | Value | Description |
| --- | ---: | --- |
| `BIOME_ASHEN_HIGHLANDS` | `0u32` | Sweeping rolling hills, creek, trails, escarpments (`WATER_LEVEL = -1.65 m`) |
| `BIOME_SUNKEN_MIRE` | `1u32` | Flooded mirror-water basins, mossy islands, causeways (`WATER_LEVEL = 0.0 m`) |
| `BIOME_OBSIDIAN_CATACOMBS` | `2u32` | Deterministic 16×16 WFC subterranean vaulted dungeon (`WATER_LEVEL = -0.35 m`) |
| `W10_BIOME_COUNT` | `3u32` | Total playable biomes |
| `W10_DEFAULT_WORLD_SEED` | `2026u64` | Baseline seed (bit-exact match with Wave 9 Highlands/Mire noise seeds) |
| `WFC_GRID_DIM` | `16u32` | `16 × 16 = 256` dungeon cells (`32m × 32m` cell pitch across `512m × 512m` basin) |

- **Seeded Public API (`packages/pora_math/terrain_field.blood`):**
  - `terrain_height_seeded(biome_id: u32, world_seed: u64, x_in: f32, z_in: f32) -> f32`
  - `terrain_normal_seeded(biome_id: u32, world_seed: u64, x_in: f32, z_in: f32) -> Vec3`
  - `terrain_splat_weights_seeded(biome_id: u32, world_seed: u64, x_in: f32, z_in: f32) -> Vec4`
  - `terrain_is_walkable_seeded(biome_id: u32, world_seed: u64, x: f32, z: f32) -> bool`
  - Unseeded `terrain_height` / `terrain_normal` / `terrain_splat_weights` / `terrain_is_walkable` delegate to `W10_DEFAULT_WORLD_SEED`.
  - Noise seed mixer returns `base_seed` verbatim when `world_seed == W10_DEFAULT_WORLD_SEED`.
- **WFC Solver (`packages/pora_math/dungeon_wfc.blood`):**
  - Pure Blood (`caps: []`), zero `@derive(Show)`, zero heap allocations inside cell propagation loop.
  - 4-bit cardinal doorway masks (`N=1, E=2, S=4, W=8`), tile kinds (`SOLID=0, CORRIDOR=1, CHAMBER=2, SPAWN=3, BOSS_SANCTUM=4, SHRINE_WING=5`).
  - Deterministic guarantee: connected **Spawn -> Wing -> Boss Sanctum** path with loop edge on every seed (`u64`), carved smoothly into `BIOME_OBSIDIAN_CATACOMBS` heightfield so foot IK, collision, and visuals share one exact surface.

---

## 5. GPU-Driven Procedural Scatter (`PORA_FLAG_GPU_PCG`, Pass N-1)

| Constant | Value | Meaning |
| --- | ---: | --- |
| `PORA_FLAG_GPU_PCG` | `131072u32` | Bit 17 in `render_flags` |
| `PORA_FLAG_WAVE10_SW_ALL` | `249855u32` | `PORA_FLAG_WAVE8_SW_ALL \| PORA_FLAG_GPU_PCG` (`118783 \| 131072`) |
| `PORA_FLAG_WAVE10_HW_ALL` | `253951u32` | `PORA_FLAG_WAVE8_HW_ALL \| PORA_FLAG_GPU_PCG` (`122879 \| 131072`) |
| Live backend expected flags | `253855` (HW) / `249759` (SW) | Same bits without legacy `SVT_ATLAS\|SVT_NORMAL` (`96`) |
| `W10_PCG_GRID_DIM` | `24u32` | Fixed `24 × 24` scatter grid |
| `W10_PCG_MAX_INSTANCES` | `576u32` | Fixed-slot capacity (`slot = base_inst_count + tid.x`, ZERO `atomicAdd` reordering!) |
| `counters_and_args[144]` | `u32` | Atomic/telemetry slot for emitted PCG prop count |

- **`PcgScatterParams` (64 B, `@repr(C, nopad) @derive(Copy, abi.C, abi.Metal, abi.Wgsl, abi.Hlsl)`, MSVC x86_64 safe — scalar `u32` fields, ZERO `blood_u32x4`):**
  - `origin_cell_seed: simd<f32, 4>` — `(cam_snap_x, cam_snap_z, cell_size_m, world_seed_lo_f32)`
  - `biome_water_density: simd<f32, 4>` — `(biome_id_f32, water_level_m, density_01, max_slope_ny)`
  - `grid_dim, base_inst_count, world_seed_lo, world_seed_hi: u32` (matches Slang `uint4 grid_counts`)
  - `reeds_mesh_id, boulder_mesh_id, pillar_mesh_id, pcg_flags: u32` (matches Slang `uint4 mesh_ids`)
- **Backend Stats (`152 B`):** `RenderStats` / `PoraRenderStats` / `VulkanRenderStats` / `Dx12RenderStats` add `pcg_instances_emitted: u32` + `pcg_pad0: u32` (`144 B -> 152 B`).
- **Catacombs Terrain Mesh Reuse:** `BIOME_OBSIDIAN_CATACOMBS` (`2`) reuses `W9_MESH_ID_TERRAIN_MIRE_CORE` (`2`) tagged with `NB_MAT_BIOLUM_OBSIDIAN` (`12`) so `W9_MESH_ASSET_COUNT` and `rt_blas_count` remain `27`.
- **`NaniteCullParams.reserved_pad`:** Reinterpreted cleanly as `(inst_offset_f, cl_stride_override_f, 0.0, 0.0)` for the 2nd `nanite_cull_cs` dispatch covering the `576` small/mid PCG slots (`8..80` clusters/mesh).
- **DX12 Requirement:** `nanite_inst_buf` & `nanite_prev_inst_buf` MUST be `D3D12_HEAP_TYPE_DEFAULT` with `ALLOW_UNORDERED_ACCESS` + upload staging copy (`HEAP_TYPE_UPLOAD` forbids UAVs!).
- **Shader Gate:** Run Pass N-1 `pcg_scatter.slang` ONLY when `use_nanite && !is_esports` (keeps `CompetitiveEsports <= 2.0 ms`). Pure integer `pcg_hash` (no `sin`/`cos` RNG), `{1}` SPIR-V cap, 4/8 storage buffers.

---

## 6. `ArpgHudSnapshot` (`160 B` / `40 × u32`) & Boss Phase Contract

- `CoopArpgState` gains immutable **`pub world_seed: u64`**, mixed into `checksum_u64()`.
- **`ArpgHudSnapshot` (`160 B`, `@repr(C) @derive(Eq)`, 40 words):**
  - `[0..34]`: Unchanged from Wave 9 (`tick .. checksum_hi`).
  - `[35] boss_hp: f32` (current HP of active World Boss, `0.0` when defeated/absent)
  - `[36] boss_max_hp: f32` (max HP of World Boss, `1200.0` baseline)
  - `[37] boss_phase: u32` (`0` = dead/none, `1` = `>= 50%` HP, `2` = `20%..50%` Enraged, `3` = `< 20%` Cataclysm)
  - `[38] boss_flags: u32` (`bit 0` = alive/active, `bit 1` = enraged, `bit 2` = cataclysm, `bit 3` = telegraphing slam)
  - `[39] world_seed_lo: u32` (low 32 bits of `CoopArpgState.world_seed`)
- **`RPG_CMD_REROLL_SEED: u8 = 8u8`** (piggybacked over rollback; arg = biome selector or `255` to keep current biome; deterministically mixes new `world_seed` and re-seeds terrain/encounters across all peers!).
- **`LOBBY_PROTOCOL_VERSION: u16 = 5u16`:**
  - `HelloPacket` (`18 B`): adds `biome_id: u8` (`0..2`).
  - `HelloAckPacket` (`16 B`): adds `biome_id: u8` (`0..2`).
  - `LobbyWireEvent`: upgrades `seed` to **`u64`** and adds **`biome: u8`**.
  - `ws_build_{join,create}_room_json` & `ws_build_start_match_json`: carry 64-bit `seed: u64` + `biome: u8`.

---

## 7. `packages/pora_cook/` & `.glb` + 4K PBR -> `.ppak` Pipeline

- **Strict WASM32 Isolation:**
  - NEW `packages/pora_cook/` (`caps: []`, deps: `[pora_math, pora_rhi, pora_assets, pora_io]`).
  - Depended on **ONLY by `packages/pora_cli/`** — NEVER by `pora_web`, `pora_game_survivors`, or `pora_hot_tick`.
- **11-Entry `.ppak` Bundle Schema:** Preserves exact Wave 9 11-entry contract (`w9_mesh_header`, `w9_vertices`, `w9_indices`, `w9_descriptors`, `w9_clusters`, `w9_skin_weights`, `w9_nanite_clusters`, `w9_nanite_tris`, `w9_nb_svt_header` 16 B, `w9_nb_svt_blocks`, `w9_nb_svt_weights` 1040 B) hydrated at runtime by `packages/pora_io/asset_pack.blood`.
- **CLI & MCP:**
  - `pora import-glb <in.glb> <out.ppak> [--tile-res 256|512]`
  - `pora render|play|perf|zoom-audit --seed <u64> --asset-pack <path.ppak> --location ashen_highlands|sunken_mire|obsidian_catacombs`
  - **MCP #21 `pora_import_glb`** + fix `pora_arpg_inspect` to emit top-level `"boss":{hp,max_hp,phase,flags,active,x,y,z}`.

---

## 8. Disjoint 4-Workstream Ownership Matrix

| Workstream | Branch | Exclusive Owned Paths |
| --- | --- | --- |
| **WS-10A (`glb-4k-pbr-cook`)** | `wave10/glb-4k-pbr-cook` | `packages/pora_cook/**`, `packages/pora_assets/**` (`glb.blood`, `mesh_cooker.blood`, `nanite_qem.blood`, `nb_svt.blood`, `organic_sculptor.blood`), `packages/pora_io/asset_pack.blood` |
| **WS-10B (`gpu-pcg-4backends`)** | `wave10/gpu-pcg-4backends` | `shaders/pcg_scatter.slang`, `shaders/nanite_cull.slang`, `shaders/nanite_shade.slang`, `scripts/compile_shaders.sh`, `packages/pora_metal/**`, `packages/pora_vulkan/**`, `packages/pora_dx12/**` |
| **WS-10C (`worlds-4p-arpg-camera`)** | `wave10/worlds-4p-arpg-camera` | `packages/pora_scene/**`, `packages/pora_rpg/{rpg_sim,rpg_skills,rpg_loot,arpg_rollback,rpg_tests}.blood`, `packages/pora_anim/**`, `packages/pora_physics/**`, `packages/pora_world/**`, `packages/pora_jobs/**`, `packages/pora_net_native/ws_client.blood`, `sim_fuzz/**` |
| **WS-10D (`hud-web-cli-mcp`)** | `wave10/hud-web-cli-mcp` | `packages/pora_web/**`, `web/**`, `packages/pora_cli/**`, `scripts/verify_webgpu_parity.mjs` |
| **Phase 10.5 (Integration)** | `main` (post-merge) | `packages/pora_game_survivors/**`, `packages/pora_hot_tick/**`, `scripts/verify_all.sh`, `.github/workflows/ci.yml` |
