# AI-agent game engines and AI assets: state of the field, 29 Dec 2026

Evidence tags: **[P]** primary source read directly (paper, licence file, repo, vendor page). **[S]** secondary source or search-result summary only. **[U]** unverified. "Inference" marks my own judgement. Licence notes are engineering reading, not legal advice.

## 0. Bottom line

1. "Engine built for agents" is no longer a unique position. Talos Engine, Open Engine and Arcane occupy it, two other Blood engines exist, and Unreal 5.9 ships agent integration.
2. Agents already compile code well in known languages. They fail at scene assembly, spatial accuracy, runtime behaviour, content depth and feel. Those are engine-solvable.
3. Blood is the largest self-inflicted risk. Without help, models score near zero in languages they have not seen. A short grammar reference plus a compiler loop recovers much of it, mostly for strong models.
4. Assets are solvable for props and environments with permissive tools. Animated hero characters at Diablo IV / PoE2 quality are not solved by any open pipeline I found.
5. The open gap is a verified loop: conversation -> working, tested, good-looking game, with legally clean assets, on a Mac, under a permissive licence.

## 1. What people use, and competitors

### Usage signals
- Vibe Jam 2026: 945 entries (1,083 in 2025). About 65% named Three.js; Phaser, PixiJS, Godot, Babylon.js trail far behind. Publisher's tally of a self-reported field. [S] https://vibeloadout.com/vibe-coded-games/ (checked Oct-Dec 2026)
- Roblox: 44% of the top 1,000 creators use Assistant or third-party AI over MCP (6 Mar - 7 Apr 2026). Top creators only, not all developers. [P] https://about.roblox.com/newsroom/2026/04/roblox-studio-going-agentic (15 Apr 2026)
- GitHub stars, queried 29 Dec 2026 [P, GitHub API]: mcp-for-blender 42,427 (GPL-3.0); CoplayDev/unity-mcp 17,183; Coding-Solo/godot-mcp 7,438 (no push since 16 Apr 2026); hi-godot/godot-ai 4,442; playcanvas/editor-mcp-server 159. Stars show interest, not production use.
- Steam: one unofficial analysis says 49.9% of October 2026 releases disclosed AI content; other trackers give about 20%. Figures conflict. [S] https://mezha.ua/en/news/ai-used-in-half-of-new-games-on-steam-316829/ , https://tech-insider.org/steam-ai-disclosure-2026
- Valve's January 2026 form covers AI content players consume, not development tools. Games using generated assets need disclosure. [S] https://www.pcgamer.com/software/ai/steam-updates-ai-disclosure-form-to-specify-that-its-focused-on-ai-generated-content-that-is-consumed-by-players-not-efficiency-tools-used-behind-the-scenes/

### Established tools

| Tool | Agent support | Price | Strength | Weakness |
|---|---|---|---|---|
| Three.js | Plain code, no editor | Free, MIT | Most-used at Vibe Jam; huge training corpus; URL sharing | A library: physics, animation, tooling are assembled per game |
| Unreal 5.9 (10 Dec 2026) | Unreal Assistant runs Claude Code, Codex, Cursor or OpenCode in-editor; MCP auto-starts, takes viewport screenshots, profiles, builds levels. MCP is Experimental [P] | Seat-free company threshold now $10M [S] | AAA renderer; Fab search by agent [S]; experimental WebAssembly/WebGPU export [P] | Tool calls run one at a time on the game thread; no auth layer; web export needs source build and C++ project [P] |
| Unity AI | In-editor assistant plus MCP server | Beta. MCP free; assistant in Pro, or $10/mo Personal after trial [P] | Large ecosystem | Assistant uses credits; editor state |
| Godot | Community MCP only, no official server [S] | Free, MIT | Text scenes, open, most-benchmarked | Agents mis-parent nodes and miss references (section 2) |
| Roblox Studio | Assistant, built-in MCP, beta playtesting agent [P] | Studio free | Distribution, multiplayer | Platform lock-in |
| Rosebud | Prompt to browser game | Free tier, $15/mo up [S] | Zero setup; vendor claims 1M+ creators, 2.5M+ games [S, vendor claim] | Browser-scale games |
| Bezi | Unity and Unreal assistant | Trial, $20/mo up [S] | Existing projects | Depends on host engine |
| Summer Engine | Godot 4 compatible, AI edits and playtests | Free editor; MIT CLI/MCP; paid AI [S, vendor] | Closest "chat to real project" product | Tied to Godot; repo 137 stars [P] |
| Bevy | Third-party `bevy_brp_mcp` [S] | Free | Code-first, no editor | 0.19 (19 Jun 2026) has breaking moves and renames [S] |
| Phaser, PlayCanvas | Phaser: code only; PlayCanvas: own MCP server | Phaser MIT | Good for 2D / web 3D | Agent-specific details for Phaser not researched [U] |

Sources: https://forums.unrealengine.com/t/unreal-engine-5-9-released/2880274 ; https://dev.epicgames.com/documentation/unreal-engine/unreal-mcp-in-unreal-editor ; https://www.unrealengine.com/news/whats-changing-in-the-unreal-engine-eula-with-5-9 (page returned 403 to me; read through search summary) ; https://unity.com/products/ai ; https://www.aigamer.gg/guides/best-ai-game-makers (prices 5 Dec 2026) ; https://www.summerengine.com/ai-game-engine-free.md ; https://bevy.org/news/bevy-0-19/

### Engines explicitly built for agents

| Engine | Facts | Threat |
|---|---|---|
| **Talos Engine** (Cadarn) | Announced 15 Dec 2026. Rust, TypeScript gameplay, MCP, scene/script critic, playtester agent, deterministic replay, parallel headless instances, rollback netcode. Closed source, invite-only, Windows editor only. Planned: free up to $1M revenue and $3M funding, then $150/dev/month. Speed claims are the company's and untested. [S] | **Most direct competitor** |
| **Open Engine** | MIT, C++20 + C#, Vulkan/Metal/WebGPU, MCP + CLI, alpha, 318 stars [P] | Direct on licence and platforms |
| **Arcane** | Apache-2.0, Rust + TypeScript, 2D, MCP, replay, headless tests, 12 stars. Its own pilot found plain TypeScript used fewer tokens with no more mistakes than its engine [P] | 2D; very useful negative result |
| **Bloody** | Blood, "agent-first", ECS, wgpu-native + WebGPU, JSON-RPC for agents, 11 stars; no licence seen [P] | Same language and pitch |
| **Rakt** | Blood, MIT, replay, headless scenarios, MCP, pre-alpha, 1 star [P] | Same language and pitch |
| nAIVE, Mirror | Reported March 2026 [S] | Not checked further |

Sources: https://www.aigamer.gg/news/talos-engine-rust-game-engine-ai-agents (17-23 Dec 2026) ; https://github.com/Game-Crafters-Guild/OpenEngine ; https://github.com/jsvd/arcane ; https://github.com/devteapot/bloody ; https://github.com/notakshayp/rakt ; https://app.cinevva.com/signals/2026-03-24-ai-native-engines-are-shipping

I found no permissive engine that has publicly shown PoE2 / Diablo IV-class results from conversation alone. That is absence of evidence from my search, not proof.

## 2. How agents fail

### Benchmarks (all [P], read from paper or abstract)

| Benchmark | Setup | Best result | Main finding |
|---|---|---|---|
| GameDevBench, arXiv 2602.11103 (Feb, rev. Jun 2026; ICML) | 333 Godot tasks | 53.8% | Gameplay 51.4%, 3D graphics 38.4%, 2D graphics/animation 33.0%, UI 32.0% |
| GameCraft-Bench, 2606.17861 (16 Jun 2026) | 140 full Godot games | 41.46% (Opus 4.7) | Mechanics beat content and presentation |
| GameEngineBench, 2607.03525 (Jul 2026) | 110 Unreal C++ tasks | 46.4% | 43 tasks unsolved by all; compiling overstates ability |
| GameXpert-Bench, 2608.21833 (22 Aug 2026) | generate / repair / refine | n/a | Good at first build, poor at finding defects and avoiding regressions |
| GameASG-Bench, 2609.21293 (18 Sep 2026) | 47 browser games | 55.3% strict | 93.2% of checks pass, yet barely half the games fully comply |
| CraftBench-UE, 2609.23142 (19 Sep 2026) | 70 Unreal tasks | n/a | C++ beats Blueprint by 30.0 and 42.9 points on paired tasks |
| Code4Scene, 2609.36777 (29 Sep 2026) | 170 Unreal scene cases | n/a | Spatial composition weakest for every agent; 34.2% of fully successful edits also changed something else |
| A2Z GameSpec-Bench, 2609.39564 (30 Sep 2026) | 100 long design docs | n/a | High runnability does not mean fidelity to the design |
| OpenGameEval (Roblox), 2610.02563 (1 Oct 2026) | 84 Roblox tasks | 51.7% | Inspecting relevant objects first: +13.4 points on scene tasks |
| UnityBench-Mini3D, 2610.35980 (26 Oct 2026) | 77 Unity 3D tasks | about 72% | Average 80.9% easy, 35.2% hard; scene construction weakest at 44.3% |
| 3D GameDev Arena, 2611.24073 (18 Nov 2026) | 108 browser 3D games | 64.7/100 functional | Live testing, not static tests, tracks player preference |
| UniGameBench, 2612.10323 (7 Dec 2026) | 100 tasks, 7 technologies | n/a | 99% launch success can mean <60% of checkpoints passed |

URLs: `https://arxiv.org/abs/<id>`.

### Failure categories
- **GameDevBench Appendix I** (share of failures, overlapping): missing or mis-parented nodes 63.4%; missing method/property/signal 36.2%; unset exported reference 35.9%; physics setup 32.1%; asset instantiation 28.2%; UI tree 25.1%; shader/material assignment 22.6%; animation state/direction 17.8%; camera framing 17.1%; wrong spritesheet region 15.3%.
- **UnityBench**: compile failures are only 2.27% of runs. Weak setups omit work (Antigravity: 42.5% missing/incomplete). Strong setups build it but place or size it wrongly (Grok Build: 36.5% spatial/numeric).
- **3D GameDev Arena**: menus and stage flow beat responsive 3D controls in 86% of games. More 3D objects did not mean better games. Imported meshes bring inconsistent scale, orientation and framing. Only one of four configurations got AI-generated models into playable builds, and only rarely.

### Does visual feedback help? The evidence conflicts
- Yes: GPT-5.4 rose from 41.1% to 52.0% with editor screenshots plus video (GameDevBench). GameCraft-Bench reports the same direction qualitatively.
- No: disabling image input in UnityBench changed scores by +0.97 to +1.89 points, i.e. slightly better without images. One of those runs was not a clean ablation.
- Inference: images help for look, framing, sprites and animation. Structured state is better for placement and hierarchy. Provide both, state first.

### Language evidence
- **No-resource languages** (Gleam, MoonBit): average pass@1 79% high-resource, 62% low-resource, **9% no-resource**. Few-shot slightly beats doc retrieval, reducing syntax errors by 15.4% vs 8.9%; further pre-training helps most. [P] https://arxiv.org/abs/2606.16827 (15 Jun 2026)
- **Cangjie**: GPT-5 went from 4.8% to **50.4%** when given a **2,146-token grammar reference**; doc retrieval reached 26.2%; an agent loop (Codex CLI) 66.9%. Agent loops did not rescue weak models. [P] https://arxiv.org/abs/2603.14501 (Mar, rev. Aug 2026; text-to-code averages)
- **Esoteric languages with an interpreter loop**: GPT-5.4 xhigh 99.7%, Opus 4.6 86.9%, Sonnet 4.6 66.3%, Haiku 4.5 24.7%, although the same models are close on SWE-Bench. Written strategy advice did little; **working helper code** sharply lifted Sonnet 4.6 and GPT-5.4 mini. [P] https://arxiv.org/abs/2606.10933 (9 Jun 2026)
- **Token cost**: agents are most efficient in Python; OCaml cost 1.44-1.69x in the three model results I read. Agents repeatedly submit non-compiling code in unfamiliar languages and prototype in Python first. [P] https://arxiv.org/abs/2607.22807 (rev. 21 Oct 2026)
- **Types**: type-constrained decoding cut compile errors 70.9% on average and raised functional correctness 16.2% in one study; a 2026 paper reports the opposite for correctness in TypeScript. [S] https://arxiv.org/abs/2504.09246 , https://arxiv.org/abs/2606.21619

**Blood specifically** [P, https://github.com/anomalyco/blood, 29 Dec 2026]: repository created 12 Dec 2026; 23,061 stars; MIT; four releases on 25-28 Dec (0.0.23 to 0.0.26). The README says early pre-alpha, no backward compatibility before 1.0, known ownership-checker gaps, not for production. It ships an agent skill. A corpus is starting to form, but any future training data may describe obsolete syntax.

I found no benchmark of agents writing Blood, or of Blood against TypeScript for games.

### Language recommendation (inference)
1. Keep Blood for the engine core; moving it is not justified by this evidence.
2. Do not make Blood the only gameplay language yet. Put as much as possible in validated data (levels, stats, abilities, state machines), then offer **TypeScript** as the likely default for user gameplay code. Talos and Arcane both chose it.
3. Costs: a second runtime, a binding surface, GC pauses, non-deterministic `Math.*` functions across engines unless replaced, and conflict with the pure-Blood rule and native size goals. In the browser the JS runtime is already present.
4. **Test before committing**: 30 gameplay tasks, Blood vs TypeScript, one frontier and one cheap model, 3+ runs each; measure success, tokens, time. If Blood is within about 5 points and 1.5x tokens on both models, keep one language. (Threshold is my suggestion.)
5. If Blood stays: a 2-4k-token grammar card always in context, compile-checked examples for each API, working helper code over prose, compiler errors that contain the fix, one pinned version per project, and a small stable gameplay API.

## 3. Assets

### Rules for reading the tables
- **Bundle**: may sit in an MIT repo (keep its own licence and notices). **User-run**: optional tool the end user installs or subscribes to. **Avoid**: incompatible with a commercial or worldwide default.
- A model's code, weights, dependencies and outputs can carry four different licences.

### 3D generation

| Tool | Licence | Hardware / quality | Verdict |
|---|---|---|---|
| **TRELLIS.2-4B** | Code and weights MIT. Default pipeline pulls **nvdiffrast / nvdiffrec: non-commercial**, **RMBG-2.0: non-commercial without a BRIA licence**, DINOv3: Meta custom, manually gated [P] | Official: Linux, 24 GB NVIDIA. PBR base colour, roughness, metallic, opacity | User-run, only with the non-commercial parts replaced |
| TRELLIS.2 on Mac (`trellis-mac`) | Port MIT; replaces nvdiffrast with mtldiffrast (MIT) [P] | 24 GB+ advised, about 18 GB peak; about 5 min on M4 Pro; no hole filling. An M1 Max test (Apr-May 2026) took 75-229 min with the Python texture baker and got unusable textures | Fits 48 GB. Prototype it; do not promise quality |
| **Pixal3D** (TencentARC) | MIT, third-party parts under own terms (NOTICE) [P] | Low-VRAM mode; MLX port partial [S] | Evaluate; audit NOTICE |
| TripoSG | MIT [P] | Geometry only, 8 GB [S] | User-run |
| Step1X-3D | Apache-2.0 [P] | Mac support unknown [U] | User-run |
| SAM 3D Objects | Custom SAM licence [P] | 32 GB+ NVIDIA; splat-first [S] | Low priority |
| **Hunyuan3D 2.1** | **Excludes EU, UK, South Korea. Bars using or distributing the works *and output* outside the territory.** >1M monthly users needs a licence; output may not improve other models [P] | Strong quality reported | **Avoid**: a globally sold game would ship output into excluded regions |
| Meshy | Free output CC BY 4.0; paid about $20/mo [S] | Bundled rigging [S] | User subscription |
| Tripo | Free tier non-commercial; paid about $20/mo [S] | API rigging [S] | User subscription, paid plan |
| Rodin | About $24-30/mo; free-tier terms conflict across sources [S] | No auto-rigging found [S] | User subscription after checking terms |

Sources: https://github.com/microsoft/TRELLIS.2 ; https://raw.githubusercontent.com/NVlabs/nvdiffrast/main/LICENSE.txt ; https://github.com/shivampkumar/trellis-mac ; https://lilting.ch/en/articles/trellis2-m1-max-hands-on ; https://huggingface.co/TencentARC/Pixal3D ; https://pypi.org/project/mlx-spatial/ ; https://raw.githubusercontent.com/Tencent-Hunyuan/Hunyuan3D-2.1/main/LICENSE (13 Jun 2025) ; https://quickmatch.si/guides/meshy-vs-tripo/ ; https://picoberry.ai/ai-3d-generator-pricing-comparison . Meshy and Tripo terms pages could not be opened (404, 403).

**Topology.** Generators output dense triangles; `trellis-mac` reduces about 800K to 200K faces. Static props suit a virtualised-geometry renderer. Deforming characters need edge flow at joints. AutoRemesher is MIT [P]; SQuadGen is MIT [P] but reportedly needs CUDA [S]; MeshAnything V2 is non-commercial [P] and reportedly capped at 1,600 faces [S]. I found no evidence that any of these gives production-ready character topology unattended.

**Background removal:** use BiRefNet (MIT) [P] in place of RMBG-2.0. https://huggingface.co/ZhengPeng7/BiRefNet

### Rigging

| Tool | Licence | Verdict |
|---|---|---|
| **SkinTokens** (UniRig successor), **UniRig** | MIT code and weights [P] | User-run; first choice. Apple Silicon support [U] |
| Puppeteer (Seed3D) | Apache-2.0 repo [P]; weights and dependencies unchecked [U] | Alternative |
| RigAnything | Reported non-commercial [S] | Avoid |
| AccuRIG 2 | Commercial use of tool reported allowed; motion licensing reports conflict [S] | Manual user option |
| Mixamo | Games allowed; raw file redistribution, engine packs and AI training reported prohibited [S; Adobe FAQ returned 403] | User-run only. **Never bundle or proxy** |
| Anything World | Commercial terms not confirmed [U] | Skip |

### Motion

| Source | Licence | Verdict |
|---|---|---|
| **Quaternius Universal Animation Library 1 and 2** | CC0; 120+ and 130+ clips, free edition holds only part [P for 2, S for 1] | **Bundle** the free edition |
| **100STYLE** | CC BY 4.0 [P] | Bundle with attribution, as separately licensed data |
| CMU mocap | Commercial use widely reported; official wording not reachable [U] | Hold until read. The 4TU FBX conversion is CC BY-NC [S] |
| **Kimodo SOMA** (NVIDIA; v1.2, 15 Oct 2026) | Code Apache-2.0; weights NVIDIA Open Model License: commercial use allowed, no claim on outputs [P] | **User-run, best text-to-motion option.** About 17 GB VRAM, or <3 GB with text encoder on CPU; tested on NVIDIA. Mac [U] |
| Kimodo SMPL-X | NVIDIA R&D licence, non-commercial [P licence name, S terms] | Avoid |
| BONES-SEED (142,220 clips) | Gated licence, not read [U] | Hold |
| **HY-Motion 1.0** | Same EU/UK/Korea exclusion, covering output [P] | **Avoid** |
| LAFAN1 | CC BY-NC-ND 4.0 [P] | **Unusable** |
| Bandai Namco 1 and 2 | CC BY-NC 4.0 [P] | **Unusable** |
| AMASS | Non-commercial [S] | **Unusable** |

Sources: https://quaternius.com/packs/universalanimationlibrary2.html ; https://www.ianxmason.com/100style/ ; https://github.com/nv-tlabs/kimodo ; https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/ ; https://github.com/Tencent-Hunyuan/HY-Motion-1.0/blob/master/License.txt (30 Dec 2025) ; https://github.com/ubisoft/ubisoft-laforge-animation-dataset ; https://github.com/BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset ; https://amass.is.tue.mpg.de/license.html ; https://github.com/VAST-AI-Research/SkinTokens ; https://github.com/VAST-AI-Research/UniRig ; https://github.com/Seed3D/Puppeteer

### Realistic libraries
- **ambientCG**: CC0 [P] https://docs.ambientcg.com/license/ . **Poly Haven**: CC0 [P] https://polyhaven.com/license . Both **bundle**; ship a small set and fetch the rest.
- **Megascans on Fab**: reported free again from November 2026 under the Fab Standard License. Fab says use is not limited to Unreal, but assets may not be redistributed on their own. **User-run only, never in the repo.** [P] https://www.fab.com/eula , [S] https://digitalproduction.com/2026/11/13/quixel-megascans-free-again (13 Nov 2026)

### 2D, audio, voice (model-card licence tags read 29 Dec 2026 [P]; quality not tested)

| Need | Permissive, user-run | Restricted |
|---|---|---|
| Images, textures, sprites | FLUX.2 klein **4B**, Z-Image-Turbo, Qwen-Image-Edit-2511, Qwen-Image-Layered: Apache-2.0 | Some pixel-art models: code Apache, weights CC BY-NC [S] |
| Music | ACE-Step 1.5: MIT | Suno: terms not checked [U] |
| Sound effects | MOSS-SoundEffect v2.0: Apache-2.0 tag, reported to have no LICENSE file [S] | Stable Audio: community licence, revenue cap reported at $1M [S] |
| Voice | Chatterbox: MIT; Kokoro-82M: Apache-2.0, but its espeak-ng dependency is GPLv3 [S] | |

Sprite animation remains weak: agents choose wrong spritesheet frames (section 2), and I found no permissive model with demonstrated reliable multi-frame consistency. Safer route: generate a 3D or layered character, animate it, and render to sprites with palette and pixel-grid snapping in the engine (inference).

### Recommended pipeline
1. **Bundle a starter kit**: Quaternius free animations, selected ambientCG / Poly Haven materials, 100STYLE as an attributed optional pack.
2. **Search before generating**: CC0 library lookup first.
3. **Generate through replaceable providers**: Z-Image or FLUX.2 klein 4B -> BiRefNet -> TRELLIS.2 or Pixal3D without NVIDIA non-commercial parts -> remesh -> SkinTokens -> Kimodo SOMA or library clips -> retarget. Paid Meshy or Tripo as user-keyed options.
4. **Import gate**: normalise scale, up-axis, pivot and facing; check holes, UVs, material ranges, joint limits, foot sliding; render a turntable; reject on failure. This directly targets the integration bottleneck in 3D GameDev Arena.
5. **Licence ledger per asset**: source, licence, model version, prompt, attribution, territory. Block release builds on non-commercial or territory-limited items; generate credits and the Steam disclosure draft.
6. **Characters**: use a few high-quality base bodies on one skeleton with modular armour, rather than unconstrained generation. PoE2 / Diablo IV heroes will still need artist-made or commissioned bases (inference).

Repo action: `docs/LICENSING_AND_STACK.md` lists TRELLIS.2 as an optional build-time tool. Its default dependencies include non-commercial components, so that entry needs a caveat.

## 4. World models

- **Genie 4** announced 27 Oct 2026: real-time, native audio, steerable by text. [P] https://blog.google/innovation-and-ai/models-and-research/google-deepmind/introducing-genie-4/
- DeepMind states "around a minute of continuous interaction"; details and object permanence can drift, multi-agent interaction is an open problem, and text is unreliable. [P] https://deepmind.google/models/genie/
- Reported rollout to AI Ultra and the Gemini API in November 2026, hosted only, no weights. [S] https://genie4.space/

**Judgement (inference), 1-2 years:** a tool, not a replacement. Games need persistent state, exact rules, saves, fair multiplayer, low cost per player and offline play. The nearer threat is to disposable prompt-to-play toys. Useful now for concept exploration and mood video. Worth tracking: neural rendering driven by engine depth, normals and motion vectors. Expose those buffers; do not build a world model.

## 5. What raises success rates

| Practice | Evidence | Strength |
|---|---|---|
| Run the game, not only static checks | GameASG: 18 strict successes with full tools vs 6-9 with limited tools (one model). Arena: the two preferred setups spent about 90% of debugging on builds, integration and browser checks | Strong |
| Native engine tools | Removing them cost 2.0-7.4 points (UnityBench) | Good |
| Programmatic control over GUI control | GUI agents kept at most about a third of the score (UnityBench) | Strong |
| Code/text over visual graphs | C++ beat Blueprint by 30-43 points (CraftBench-UE) | Good |
| Inspect before editing | +13.4 points on scene tasks, association not proof (OpenGameEval) | Moderate |
| Requirement-specific playtest feedback | +10.9% relative over self-revision (A2Z) | Good |
| Short curated skills | 33.9% -> 50.5%; at most three modules beat large bundles [P] https://arxiv.org/abs/2602.12670 (Feb 2026) | Strong |
| Doc index always in context | New Next.js APIs: 53% none, 53% default skill, 79% prompted skill, 100% index in AGENTS.md; small vendor test [P] https://vercel.com/blog/agents-md-outperforms-skills-in-our-agent-evals (27 Jan 2026) | Moderate, very relevant to a new API |
| Long repository overviews | No general success gain, >20% more cost; specific rules are followed [P] https://arxiv.org/abs/2602.11988 (Feb 2026) | Strong caution |
| Screenshots | Mixed, see section 2 | Conflicting |
| More tool calls | No correlation with score (GameCraft-Bench, one model: r = +0.016) | Do not optimise for this |

Tool design [P] https://www.anthropic.com/engineering/writing-tools-for-agents (11 Sep 2025): few workflow-level tools, readable names, concise/detailed response modes, truncated output, errors that say how to fix the problem. Unreal hides its full tool list behind search by default.

`llms.txt`, deterministic replay as an isolated factor, and genre templates: no controlled evidence found [U]. Replay is still justified because it makes failures reproducible (inference).

**Design consequences**
1. One `verify` call returning structured results: build, scene lint, scripted playtest, assertions, frames, performance.
2. Every edit returns a scene diff, including unintended changes. This answers the 34.2% collateral-edit finding.
3. Placement by relation (on, beside, facing, inside) with solved transforms and collision checks.
4. Compile-time errors for missing references, wrong parents and unset assets: the top GameDevBench failures.
5. Tuned defaults for camera, movement, hit feedback and input buffering per genre, since control feel is the weakest area.
6. Turn each user requirement into an executable check that later turns must keep passing.
7. Bots that play to a goal, not only smoke tests.

## 6. Check of the repository's own documents

| Claim | Verdict |
|---|---|
| Spatial blindness is a top failure | **Confirmed** by UnityBench and Code4Scene |
| "No eyes" is a core failure | **Partly**: evidence conflicts; structured state may matter more |
| Slow compile is a main blocker | Not shown; compile failures are rare in known languages. In Blood they may return |
| "Unreal dropped Web export" | **Outdated**: 5.9 has experimental web export |
| Existing engines were built for GUIs, so agents fail | Weakening: Unreal, Unity and Roblox all ship agent interfaces |
| Browser sharing "drives 90%+ of player traffic" | No source given or found |
| Genre ranking | No method given; I could not confirm it |
| Assets | Under-addressed; it is the main limit on AAA looks |

## 7. What would make this engine truly different

Not "agent-first", MCP, replay or rendering features: competitors have or claim them. A defensible combination (inference):
1. **Published proof.** Run GameCraft-Bench-style tasks across Three.js, Godot, Unreal and this engine with the same agents, and publish failures. Talos shares its method only on request.
2. **Impossible-by-construction errors** for the measured top failures: hierarchy, references, scale, placement, collateral edits.
3. **Conversation becomes tests**, so the game does not regress at turn 50.
4. **Licence-clean asset pipeline** with provenance and an import gate. I found no competitor offering this.
5. **Good feel and look by default** through a few excellent genre kits instead of claiming "any game".
6. **Permissive, Mac-native and web**, where Talos is closed and Windows-only.

Suggested order: Blood vs TypeScript test -> `verify` loop and scene diff -> asset gate and ledger -> one polished ARPG kit and one 2D platformer kit -> public benchmark. More renderer work should wait for those.

## 8. Not verified
- Unreal 5.9 EULA text (403), current Mixamo FAQ (403), CMU and BONES-SEED terms, Meshy/Tripo/Rodin first-party terms, Suno terms.
- Apple Silicon support for SkinTokens, UniRig, Kimodo, Step1X-3D and the audio models.
- No generator, rigger or competitor engine was run. Quality statements are from sources.
- Many papers are recent preprints; two come from engine vendors (Unity China, Roblox). Models and harnesses differ, so scores are not comparable across benchmarks.
