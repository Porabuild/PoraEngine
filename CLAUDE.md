# Claude Code Instructions — Pora Engine

Read and follow [`AGENTS.md`](AGENTS.md) and [`docs/BLEEDING_EDGE_2026_AUDIT.md`](docs/BLEEDING_EDGE_2026_AUDIT.md) in full before proposing architecture, writing code, or reviewing changes.

## Non-Negotiable Summary (Zero-Legacy Frontier Mandate)

- **Law #0 (Zero Legacy / Zero Backwards Compatibility):** Pora Engine has ZERO legacy users and NEVER keeps backwards-compatibility shims, discrete LODs, discrete open-world HLOD rings, raw uncompressed `RGBA8` final textures, single-threaded hot loops, or probe-only un-wired packages. Delete obsolete code outright and modernize ABIs cleanly.
- **2026–2030 Bleeding Edge Only:** If a SIGGRAPH-frontier algorithm hits an issue (e.g., seam cracks, Z-fighting, atomic contention, cross-backend divergence), fix the mathematical root cause—NEVER downgrade to a legacy fallback.
- **Audit First:** Before planning or freezing any wave (`Phase X.0`), inspect [`docs/BLEEDING_EDGE_2026_AUDIT.md`](docs/BLEEDING_EDGE_2026_AUDIT.md) and [`docs/LICENSING_AND_STACK.md`](docs/LICENSING_AND_STACK.md) (100% open MIT/Apache-2.0 core, Pure-Blood-First, zero symlinks, `web/pora_web.wasm <= 256 KB`).
- **Verify Everything:** Follow the verification gate in [`AGENTS.md`](AGENTS.md) (`scripts/verify_all.sh`, 4-target Slang compile + SPIR-V cap isolation, `blood test --guard`, VM fuzz, `uidiff` 4-backend `boxes=[]` parity).
