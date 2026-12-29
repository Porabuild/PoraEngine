# Pora Engine — Wave 9 Frozen ABI & Shared Contracts (`docs/WAVE9_ABI_CONTRACT.md`)

**Phase 9.0 Clean-Slate Freeze (Law #0: Zero Legacy / Zero Backwards-Compat / Bleeding-Edge 2026–2030 Frontier)** — Single source of truth for **Wave 9: AAAA Organic Sculpted Geometry & Materials, Motion Matching + Rolling-Terrain 2-Bone IK, Two Vast `512m × 512m` Open-World Survival Biomes (`Ashen Highlands` & `Sunken Obsidian Mire`), and Original-IP Zero-Desync Co-Op Action-RPG ("Diabloid") Gameplay**.

---

## 1. Law #0 Zero-Legacy Deletion Ledger & Hard Architectural Guards

1. **Mandatory Legacy Deletions (reclaiming ~52 KB of WASM32 before Wave 9 feature growth):**
   - **DELETE** boxy `add_beveled_box` / `add_box_flat` hero, enemy, cover, and flat-slab builders in `packages/pora_assets/mesh_cooker.blood` -> replaced by smooth parametric subdivision/loft/lathe/Voronoi sculpting in `packages/pora_assets/organic_sculptor.blood`.
   - **DELETE** legacy 5-clip animation FSM (`packages/pora_anim/clips.blood`) & flat `courtyard_ground_height` -> replaced by Pure-Blood Motion Matching + Inertialization (`motion_matching.blood`) + Rolling-Terrain 2-Bone IK (`terrain_ik.blood`).
   - **DELETE** boxed `44m × 44m` shrine-defense arena layouts (`arena_architecture.blood`, `sunken_crypt.blood`) & legacy auto-shooter `CoopState` drones -> replaced by TWO vast `512m × 512m` open-world survival locations (`ashen_highlands.blood`, `sunken_mire.blood`) inside `16 km` `WorldPos64` + original-IP `packages/pora_rpg` `CoopArpgState`.
2. **WASM32 Size Guard (`<= 248,000 B` macOS / `<= 262,144 B` Linux CI):**
   - **FORBIDDEN** in `packages/pora_rpg`, `organic_sculptor.blood`, `motion_matching.blood`, and `terrain_field.blood`: `@derive(Show)` and `std.json` imports. Keep all human-readable item/skill/node display strings strictly in `web/index.html` / `web/pora_webgpu.js` and native-only `packages/pora_cli`.
3. **Core WebGPU Storage-Buffer & SPIR-V Capability Guard:**
   - `shaders/nanite_shade.slang` remains strictly at **`<= 8` storage buffers per shader stage** (zero new storage buffers!). All Wave 9 PBR shading models decode from existing `NbSvtBlockGpu[]` + `NbSvtWeightsUbo` (`16` slots) + `rt_shadow_refl_tex` + VisBuffer analytical derivatives.
   - All core `.spv` modules remain strictly within `{1, 50, 4427}` (`rt_hw_query.spv` isolated at `[1, 50, 4472]`) with strict `smoothstep(edge0 < edge1)`.
4. **Metal Vertex Ring Hardening (from `verifier-8` `#214`):**
   - `packages/pora_metal/mac/pora_metal.m` uses a **3-slot** `pool_vbuf_ring[3]` (`(idx + 1) % 3`) eliminating any CPU `memcpy` vs in-flight GPU overlap under uncapped FPS.

---

## 2. Acyclic Shared Terrain Field Contract (`packages/pora_math/terrain_field.blood`, `caps: []`)

Placed in root package `pora_math` so `pora_assets` (terrain mesh sculpting), `pora_anim` (2-bone terrain foot-locking IK), `pora_scene` (open-world prop/landmark grounding), `pora_rpg` (movement, projectiles, loot drops, water checks), and `pora_cli` / `pora_web` (mouse ray-terrain picking) share **one bit-identical `< 0.1 mm` elevation & normal kernel** with zero dependency cycles:

- **Frozen Biome & Basin Constants:**
  - `BIOME_ASHEN_HIGHLANDS: u32 = 0u32` (`"ashen_highlands"`)
  - `BIOME_SUNKEN_MIRE: u32 = 1u32` (`"sunken_mire"`)
  - `PLAYABLE_BASIN_HALF_M: f32 = 256.0f32` (`512m × 512m` active playable basin inside `16 km × 16 km` `WorldPos64`)
  - `TERRAIN_CHUNK_SIZE_M: f32 = 64.0f32` (8×8 seamless Nanite terrain chunks with hard-locked shared outer borders -> 0 cracks across all LOD cuts!)
  - `WATER_LEVEL_HIGHLANDS: f32 = -1.65f32`
  - `WATER_LEVEL_MIRE: f32 = 0.0f32`
- **Frozen Functions (`@budget(max_heap_allocs: 0)`):**
  - `terrain_water_level(biome_id: u32) -> f32`
  - `terrain_height(biome_id: u32, x: f32, z: f32) -> f32`
  - `terrain_normal(biome_id: u32, x: f32, z: f32) -> Vec3` (unit vector, `y > 0`)
  - `terrain_splat_weights(biome_id: u32, x: f32, z: f32) -> Vec4` (`x=grass, y=rock, z=mud, w=water_depth`, `x+y+z == 1.0`)
  - `terrain_is_walkable(biome_id: u32, x: f32, z: f32) -> bool`

---

## 3. Frozen 27 Organic `MESH_ID_*` Roster, 16 `NB-SVT` Material Slots & Shading Model Bits

Frozen in `packages/pora_rhi/rhi.blood` and mirrored 1:1 in `shaders/pora_common.slang` (`0..26 << MAX_MESH_ASSETS = 64`).

### 3.1 27 Organic Sculpted Mesh Asset IDs (`W9_MESH_ID_*`)

| ID | Constant | Role |
| ---: | --- | --- |
| `0` | `W9_MESH_ID_TERRAIN_HIGHLANDS_CORE` | Rolling highland valley terrain chunk (smooth heightfield, zero flat slab) |
| `1` | `W9_MESH_ID_TERRAIN_HIGHLANDS_OUTER` | Sweeping distant mountain ridge escarpment chunk |
| `2` | `W9_MESH_ID_TERRAIN_MIRE_CORE` | Flooded obsidian wetland & mossy hummock terrain chunk |
| `3` | `W9_MESH_ID_WATER_SURFACE_PLANE` | Rippled mirror water surface (`y = WATER_LEVEL`, HW Metal RT / SW SDF reflections) |
| `4` | `W9_MESH_ID_HERO_BODY` | 16-joint skinned dark-fantasy hero (Catmull-Clark curved plate, zero boxes) |
| `5` | `W9_MESH_ID_HERO_CAPE_XPBD` | Dynamic double-sided shoulder-anchored flowing XPBD cloak |
| `6` | `W9_MESH_ID_WEAPON_GREATSWORD` | Runed Greatsword (rigidly attached to `JOINT_R_WEAPON_SOCKET`) |
| `7` | `W9_MESH_ID_WEAPON_TWIN_DAGGERS` | Twin Curved Daggers (`JOINT_R_WEAPON_SOCKET` + `JOINT_L_WEAPON_SOCKET`) |
| `8` | `W9_MESH_ID_WEAPON_ARCANE_STAFF` | Gnarled Arcane Staff with levitating crystal core |
| `9` | `W9_MESH_ID_WEAPON_WAR_HAMMER` | Sculpted 6-Flanged Gothic War Hammer |
| `10` | `W9_MESH_ID_HERO_ARMOR_HEAVY_OVERLAY` | Epic/Legendary curved horned helm crest & winged pauldrons overlay |
| `11` | `W9_MESH_ID_HERO_AURA_RUNE_RING` | Ground telegraph / Frost Nova / Meteor / Warcry Aegis rune ring |
| `12` | `W9_MESH_ID_ENEMY_ASH_STALKER` | 12-joint skinned sinewy Ash Stalker predator (SSS flesh) |
| `13` | `W9_MESH_ID_ENEMY_DREAD_RAVAGER` | 12-joint skinned horned Dread Ravager berserker |
| `14` | `W9_MESH_ID_BOSS_BRIMSTONE_COLOSSUS` | 12-joint skinned 4.2m volcanic Brimstone Colossus World Boss |
| `15` | `W9_MESH_ID_ENEMY_MIRE_WRAITH` | 12-joint skinned hooded Sunken Mire Wraith revenant |
| `16` | `W9_MESH_ID_CLIFF_CRAG_LARGE` | Voronoi-eroded stratified cliff crag (`subdiv=3`) |
| `17` | `W9_MESH_ID_BOULDER_CLUSTER` | Nestled smooth-eroded mossy boulders with crevice AO |
| `18` | `W9_MESH_ID_GNARLED_PINE_TREE` | Twisted spline-lofted dead/highland pine + exposed roots + needle clusters |
| `19` | `W9_MESH_ID_SWAMP_CYPRESS_TREE` | Buttressed wetland cypress + weeping curved limbs + hanging moss |
| `20` | `W9_MESH_ID_SWAYING_GRASS_REEDS` | Dynamic wind-swayed organic highland grass & wetland reed tufts |
| `21` | `W9_MESH_ID_ERODED_AQUEDUCT_ARCH` | Catmull-Clark eroded curved Gothic stone viaduct arch |
| `22` | `W9_MESH_ID_RUINED_SHRINE_PILLAR` | Weather-worn curved fluted ruin fragment + rubble mound |
| `23` | `W9_MESH_ID_CAMPFIRE_HEARTH` | Rounded river-stone campfire ring + charred logs + glowing ember bed |
| `24` | `W9_MESH_ID_BIOLUM_MONOLITH` | Eroded obsidian mire spire veined with glowing turquoise-jade crystals |
| `25` | `W9_MESH_ID_LOOT_DROP_RELIC` | Ground dropped relic + vertical rarity light-beam pillar |
| `26` | `W9_MESH_ID_PROJECTILE_SPELL_ORB` | Swirling arcane bolt / frost shard / meteor core orb |

### 3.2 16-Slot 8:1 `NB-SVT` Material Library & Shading-Model Bit Packing

| Slot | Constant | Default Shading Model Flags |
| ---: | --- | --- |
| `0` | `NB_MAT_HIGHLAND_GRASS` | `MAT_SHADE_TERRAIN_TRIPLANAR` |
| `1` | `NB_MAT_CLIFF_ROCK` | `MAT_SHADE_TERRAIN_TRIPLANAR \| MAT_SHADE_CLEARCOAT_RAIN` |
| `2` | `NB_MAT_MUDDY_TRAIL` | `MAT_SHADE_TERRAIN_TRIPLANAR \| MAT_SHADE_CLEARCOAT_RAIN` |
| `3` | `NB_MAT_MIRROR_WATER` | `MAT_SHADE_WATER_MIRROR \| MAT_SHADE_CLEARCOAT_RAIN` |
| `4` | `NB_MAT_MOSSY_RUIN_STONE` | `MAT_SHADE_CLEARCOAT_RAIN` |
| `5` | `NB_MAT_GNARLED_BARK` | `0` |
| `6` | `NB_MAT_ORGANIC_FOLIAGE` | `MAT_SHADE_SSS_ORGANIC` |
| `7` | `NB_MAT_ANISO_STEEL` | `MAT_SHADE_ANISO_STEEL \| MAT_SHADE_CLEARCOAT_RAIN` |
| `8` | `NB_MAT_HERO_PLATE` | `MAT_SHADE_ANISO_STEEL \| MAT_SHADE_CLEARCOAT_RAIN` |
| `9` | `NB_MAT_WOVEN_CLOAK` | `MAT_SHADE_SSS_ORGANIC` |
| `10` | `NB_MAT_CREATURE_FLESH` | `MAT_SHADE_SSS_ORGANIC` |
| `11` | `NB_MAT_VOLCANIC_CRUST` | `MAT_SHADE_SSS_ORGANIC` |
| `12` | `NB_MAT_BIOLUM_OBSIDIAN` | `MAT_SHADE_CLEARCOAT_RAIN` |
| `13` | `NB_MAT_CAMPFIRE_EMBER` | `0` |
| `14` | `NB_MAT_RUNIC_ALLOY` | `MAT_SHADE_ANISO_STEEL` |
| `15` | `NB_MAT_SPELL_VFX` | `MAT_SHADE_LOOT_BEAM` |

- **Zero-Drift `NbSvtWeightsGpu.layer0_bias.w` Shading Flag Encoding:**
  - `MAT_SHADE_TERRAIN_TRIPLANAR = 1u`, `MAT_SHADE_SSS_ORGANIC = 2u`, `MAT_SHADE_ANISO_STEEL = 4u`, `MAT_SHADE_CLEARCOAT_RAIN = 8u`, `MAT_SHADE_WATER_MIRROR = 16u`, `MAT_SHADE_LOOT_BEAM = 32u`.
  - When `shade_flags == 0`: `layer0_bias.w = clamp(bias_w, -0.18, 0.18)` (100% bit-identical to Wave 8!).
  - When `shade_flags in [1..63]`: `layer0_bias.w = float(shade_flags) + (clamp(bias_w, -0.18, 0.18) + 0.25)` (`unpack_nb_shade_flags` extracts `floor(w)` when `w >= 0.5`, else `0`; `unpack_nb_bias_w` extracts `frac(w) - 0.25` when `w >= 0.5`, else `w`).

### 3.3 Frozen `WeaponKind` (`0..3`) & Motion Matching `ActionTag` (`0..12`)
- `WEAPON_KIND_GREATSWORD = 0`, `WEAPON_KIND_TWIN_DAGGERS = 1`, `WEAPON_KIND_ARCANE_STAFF = 2`, `WEAPON_KIND_WAR_HAMMER = 3`.
- `ACTION_TAG_LOCOMOTION = 0`, `ACTION_TAG_DODGE = 1`, `ACTION_TAG_COMBO_1 = 2`, `ACTION_TAG_COMBO_2 = 3`, `ACTION_TAG_COMBO_3 = 4`, `ACTION_TAG_HEAVY_RMB = 5`, `ACTION_TAG_SKILL_DASH = 6`, `ACTION_TAG_SKILL_FROST_NOVA = 7`, `ACTION_TAG_SKILL_METEOR = 8`, `ACTION_TAG_SKILL_WARCRY = 9`, `ACTION_TAG_HIT_FLINCH = 10`, `ACTION_TAG_REVIVE = 11`, `ACTION_TAG_DEATH = 12`.

### 3.4 Phase 9.0.1 Frozen Rig Joints, Dynamic Nanite Aliasing & `rpg_sim.blood` Ownership
- **16-Joint Hero Rig (`pora_rhi.W9_HERO_JOINT_COUNT = 16`):** `0=PELVIS, 1=SPINE_LOWER, 2=SPINE_UPPER, 3=HEAD, 4=L_UPPER_ARM, 5=L_FOREARM, 6=R_UPPER_ARM, 7=R_FOREARM, 8=L_THIGH, 9=L_SHIN, 10=L_FOOT, 11=R_THIGH, 12=R_SHIN, 13=R_FOOT, 14=R_WEAPON_SOCKET, 15=L_WEAPON_SOCKET`. Canonical meter bounds: `W9_HERO_SCALE_X=1.10, Y=1.92, Z=0.90, CENTER_Y=0.96, FOOT_SOLE_Y=0.10`.
- **12-Joint Enemy Rig (`pora_rhi.W9_ENEMY_JOINT_COUNT = 12`):** `0=PELVIS, 1=SPINE, 2=HEAD, 3=L_UPPER_ARM, 4=L_FOREARM, 5=R_UPPER_ARM, 6=R_FOREARM, 7=L_THIGH, 8=L_SHIN, 9=R_THIGH, 10=R_SHIN, 11=JAW_TAIL`.
- **Dynamic Mesh Aliasing (`GpuMeshPool.set_mesh_nanite_dag_inplace`):** `W9_MESH_ID_HERO_CAPE_XPBD (5)` (`6×8`, `96` double-sided verts, 2× `48v/70t` clusters) and `W9_MESH_ID_SWAYING_GRASS_REEDS (20)` (`64` tufts, `448` verts, 8× `56v/40t` clusters) alias `meshes[id].first_vertex` directly so one zero-alloc vertex write drives both VSM shadows and Nanite VisBuffer.
- **`packages/pora_rpg/rpg_sim.blood` (WS-9C):** `CoopArpgState.initial_seeded` and `CoopArpgState.step_tick` live in non-frozen `rpg_sim.blood` (exclusive WS-9C ownership); `rpg_abi.blood` freezes POD layouts, `@repr(C)` `ArpgHudSnapshot` (`140 B`), full-state `checksum_u64()` (covering `hazards[32]` and all deterministic fields), and `armor_visual_tier()` (slots `1..4`, excluding Amulet `5`).

---

## 4. Modernized `NetInputFrame` (`12 B` Struct / `8 B` Wire) & Extended `PoraWindowInput` (`52 B`)

### 4.1 `pora_net.NetInputFrame` (`12 B` struct, `8 B`/frame wire -> `REDUNDANT_WIRE_MAX_BYTES = 76 B`)
- Struct fields (`@derive(Copy, Eq)`): `tick: u32, move_x_q: i8, move_z_q: i8, aim_yaw_q: i8, aim_dist_q: u8, buttons: u16, rpg_cmd_op: u8, rpg_cmd_arg: u8`.
- **8-byte wire frame layout** (`12 B` bundle header + `8 * 8 B` = `76 B` max):
  - `[0] delta (base_tick - tick)`, `[1] move_x_q`, `[2] move_z_q`, `[3] aim_yaw_q`, `[4] aim_dist_q`, `[5] buttons[7:0]`, `[6] buttons[11:8] | (rpg_cmd_op[3:0] << 4)`, `[7] rpg_cmd_arg`.
- **Button Bitmask (`u16`):** `BTN_LMB_ATTACK=1`, `BTN_RMB_HEAVY=2`, `BTN_SKILL_1=4` (Shadow Dash), `BTN_SKILL_2=8` (Frost Nova), `BTN_SKILL_3=16` (Meteor Call), `BTN_SKILL_4=32` (Warcry Aegis), `BTN_FLASK=64` (Vitality Flask `F`), `BTN_INTERACT=128` (Loot Pickup / Ally Revive).
- **RPG Command Opcodes (`u8`, never hold-predicted across unconfirmed rollback ticks!):**
  - `0: RPG_CMD_NONE`, `1: RPG_CMD_ALLOC_STAT (0..3 STR/DEX/INT/VIT)`, `2: RPG_CMD_UNLOCK_SKILL_NODE (0..11)`, `3: RPG_CMD_EQUIP_INV_SLOT (0..15)`, `4: RPG_CMD_UNEQUIP_GEAR_SLOT (0..5)`, `5: RPG_CMD_SALVAGE_INV_SLOT (0..15)`, `6: RPG_CMD_SWITCH_LOCATION (0|1)`, `7: RPG_CMD_QUICK_SWAP_WEAPON (0..3)`.

### 4.2 Extended Cross-OS `PoraWindowInput` (`52 B`, `_Static_assert` on Metal, Vulkan, DX12)
`float move_x, move_z; uint32_t dash, diag_mode, reload_requested, quit_requested, width, height; float cursor_ndc_x, cursor_ndc_y; uint32_t buttons, rpg_cmd_op, rpg_cmd_arg;`

---

## 5. Frozen `packages/pora_rpg/rpg_abi.blood` POD Contract (`caps: []`, deps: `[pora_math, pora_net]`)

Registered automatically via `workspace.blood` (`packages/*`), with `Dep { name: "pora_rpg" }` pre-wired in `pora_game_survivors`, `pora_web`, `pora_cli`, and `sim_fuzz`. Zero `@derive(Show)`, zero `std.json`:
- `EquipSlot` (`0..5`: `Weapon, Helm, Chest, Gauntlets, Greaves, Amulet`), `StatKind` (`0..3`: `Str, Dex, Int, Vit`), `SkillId` (`0..3`: `ShadowDash, FrostNova, MeteorCall, WarcryAegis`), `Rarity` (`0..3`: `Common, Rare, Epic, Legendary`).
- `ArpgItem` (`16 B`, `@derive(Copy, Eq)`), `GroundLoot`, `HeroArpgState` (`equip[6]`, `inv[16]`, `skill_nodes_mask: u16`, `STR/DEX/INT/VIT`, `cd_skill[4]`), `EnemyArpgState`, `SpellHazardState`, `CoopArpgState` (`heroes[4]`, `enemies[48]`, `hazards[32]`, `loot[32]`, `.duplicate()`, `.checksum_u64()`, `.step_tick(...)`, `.extract_hud_snapshot(...)`), and flat `140 B` non-Copy `ArpgHudSnapshot` (`@derive(Eq)`).

---

## 6. Wave 9 CLI & MCP Tools #19–#20 (`WS-9D`)

- **CLI Flags (`pora play` / `pora render` / `pora perf`):** `--location ashen_highlands|sunken_mire`, `--weapon greatsword|daggers|staff|hammer`.
- **MCP Tool #19 (`pora_arpg_inspect`):** `{ ticks?: integer, location?: string, player_id?: integer }` -> returns deterministic JSON snapshot of `CoopArpgState` (location, hero level/XP/HP/mana/stats/gear/weapon/skill_nodes_mask, active enemies/bosses, ground loot drops, motion-matching action tag, foot-IK error, 64-bit FNV-1a checksum).
- **MCP Tool #20 (`pora_arpg_action`):** `{ action: "equip"|"alloc_stat"|"unlock_node"|"cast_skill"|"swap_weapon"|"switch_location"|"spawn_loot", arg?: integer|string, aim_yaw_deg?: number, aim_dist_m?: number, ticks?: integer, render_preview?: boolean, out_path?: string, width?: integer, height?: integer, backend?: string }`.

---

## 7. Strictly Disjoint Wave 9 Workstream Ownership Matrix & Visual Director Gates

> **Phase 9.0 Freeze Rule:** No parallel Wave 9 workstream modifies `docs/WAVE9_ABI_CONTRACT.md`, `packages/pora_math/terrain_field.blood`, `packages/pora_rhi/rhi.blood`, `shaders/pora_common.slang`, `shaders/pora_abi_gen.*`, `packages/pora_net/net_codec.blood`, `packages/pora_net/net_coop_api.blood`, `packages/pora_metal/mac/pora_metal.h`, or `packages/pora_rpg/rpg_abi.blood` without an explicit `@arpg-art-director` ABI rev.

| Workstream | Branch | Exclusive Owned Files / Directories |
| --- | --- | --- |
| **WS-9A (`organic-sculpt-materials`)** | `wave9/organic-sculpt-materials` | `packages/pora_assets/**` (NEW `organic_sculptor.blood`), `packages/pora_geometry/**`, `shaders/nanite_shade.slang`, `shaders/nanite_raster.slang`, `shaders/post_agx_bloom.slang`, `shaders/rt_hw_query.slang`, `shaders/rt_sdf_trace.slang`, `packages/pora_metal/**` (excl. frozen `pora_metal.h`), `packages/pora_vulkan/**`, `packages/pora_dx12/**` |
| **WS-9B (`motion-matching-terrain`)** | `wave9/motion-matching-terrain` | `packages/pora_anim/**` (DELETE `clips.blood` FSM; NEW `motion_matching.blood`, `terrain_ik.blood`), `packages/pora_physics/**` (NEW `hero_cape_xpbd.blood`), `packages/pora_scene/**` (NEW `ashen_highlands.blood`, `sunken_mire.blood`), `packages/pora_world/**` |
| **WS-9C (`arpg-coop-systems`)** | `wave9/arpg-coop-systems` | `packages/pora_rpg/**` (excl. frozen `rpg_abi.blood`), `packages/pora_net/net_session.blood`, `packages/pora_net/net_lobby.blood`, `packages/pora_net/net_ws_codec.blood`, `packages/pora_net/net_tests.blood`, `packages/pora_net_native/**`, `sim_fuzz/**` |
| **WS-9D (`arpg-ui-web-mcp`)** | `wave9/arpg-ui-web-mcp` | `web/*`, `packages/pora_web/**`, `packages/pora_cli/**`, `scripts/verify_webgpu_parity.mjs`, `scripts/verify_multiplayer_desync.mjs`, `scripts/verify_native_browser_crossplay.mjs` |
| **Phase 9.5 (Integration & Gates)** | `main` (post-merge) | `packages/pora_game_survivors/**`, `packages/pora_hot_tick/**`, `scripts/verify_all.sh`, `.github/workflows/ci.yml`, `README.md` |

### Quantitative & 1080p Visual Director Exit Gates
- **Perf (Apple M5 Pro 1080p Retina live window):** `UltraAAA <= 5.5 ms` (`0` PSO compiles); `CompetitiveEsports <= 2.0 ms`.
- **WASM32 & Parity:** `web/pora_web.wasm <= 248,000 B` macOS / `<= 262,144 B` Linux CI; 4-backend `uidiff` literal **`boxes=[]` (`fg_iou >= 0.999`)**; 300-tick `120ms/15%-loss` Native↔Browser ARPG co-op soak **`desync == 0`**; 3-OS CI **4/4 GREEN**.
- **Visual Director Gates (`1920×1080`):**
  - **V1 (Zero-Boxy Sculpted Characters & Weapons):** 2×2 close-up contact sheet of Hero (+ all 4 weapons & XPBD cape), Ash Stalker, Dread Ravager, and Brimstone Colossus Boss — smooth organic silhouettes, zero cubic/blocky primitives.
  - **V2 (Ashen Highlands Open Vista):** Continuous undulating highland hills to horizon ridges, triplanar grass/mud/cliff blending, gnarled pines, Voronoi crags, eroded curved aqueduct, campfire light, storm-twilight shafts.
  - **V3 (Sunken Obsidian Mire RT Mirror-Water Vista):** Expansive mirror water basins with crisp Hardware Metal RT reflections of bioluminescent jade monoliths & buttressed swamp cypresses, wet mossy boulders, rain ripples, wetland fog.
  - **V4 (Active ARPG Combat, Loot & HUD):** Motion-matched combo/skill VFX, colored Common/Rare/Epic/Legendary loot pillars, visible gear swap tint, `?capture=1` pure 3D + interactive dark-fantasy HUD screenshot.
