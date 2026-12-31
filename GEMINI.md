# Gemini / Antigravity Agent Instructions — Pora Engine

Read and follow [`AGENTS.md`](AGENTS.md) and [`docs/TRAJECTORY.md`](docs/TRAJECTORY.md), plus the skills in [`.agents/skills/`](.agents/skills/), before proposing architecture, conducting research, writing code, or verifying changes.

## Non-Negotiable Summary

- **Zero legacy:** no users to keep compatible. Delete obsolete code and change ABIs cleanly.
- **Blood only** for engine, gameplay and tools. Adopt proven permissive libraries where they measurably beat ours.
- **Quality tiers, never silent fallbacks.** Fix root causes; report the tier in use.
- **Characters and art are generated in the engine with code.** No purchased models.
- **Follow the plan** in [`docs/TRAJECTORY.md`](docs/TRAJECTORY.md). Licences: [`docs/LICENSING_AND_STACK.md`](docs/LICENSING_AND_STACK.md).
- **Prove it:** every fix starts with a failing test, every gate must catch a broken build, backends match perceptually. Full gate: `scripts/verify_all.sh`.
