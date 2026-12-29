# Gemini / Antigravity Agent Instructions — Pora Engine

Read and follow [`AGENTS.md`](AGENTS.md) and [`docs/BLEEDING_EDGE_2026_AUDIT.md`](docs/BLEEDING_EDGE_2026_AUDIT.md) in full before proposing architecture, conducting research, writing code, or verifying changes.

## Non-Negotiable Summary (Zero-Legacy Frontier Mandate)

- **Law #0 (Zero Legacy / Zero Backwards Compatibility):** Pora Engine has ZERO legacy users and NEVER preserves backwards-compatibility shims, discrete mesh LODs, discrete open-world HLOD rings, raw uncompressed `RGBA8` final texture atlases, single-threaded hot loops, or un-wired benchmark-only packages. Delete obsolete code outright and cleanly break/modernize ABIs whenever a bleeding-edge algorithm benefits.
- **2026–2030 Bleeding Edge Only ("What Others Only Write SIGGRAPH Papers About, Pora Engine Ships"):** Fix the mathematical root cause of any frontier algorithm bug—NEVER fall back to a 2012-era shortcut (`lod == 0`, stride-2 decimation, proxy HLOD cubes, uniform box fracture, 5-clip FSMs, 1st-order LOS-only audio).
- **Mandatory Pre-Wave Audit:** Every researcher, architect, and implementer MUST check [`docs/BLEEDING_EDGE_2026_AUDIT.md`](docs/BLEEDING_EDGE_2026_AUDIT.md) and [`docs/LICENSING_AND_STACK.md`](docs/LICENSING_AND_STACK.md) (100% MIT/Apache-2.0 open core, Pure-Blood-First, zero symlinks, `web/pora_web.wasm <= 256 KB`).
- **Verify Everything:** Run the full gate defined in [`AGENTS.md`](AGENTS.md) (`scripts/verify_all.sh`, 4-target Slang + SPIR-V cap isolation, `blood test --guard`, VM fuzz, `uidiff` 4-backend `boxes=[]` parity).
