# CLAUDE.md (before)

# Project: local hybrid code+prose context tool

specs_root: .kiro/specs/

This repo started as a fork of **veles** (`kundeng/Veles`) and is **growing into a larger product**:
one local, CPU-only tool for **code AND prose** search — hybrid grep+semantic, CLI+MCP, with a
**distill** preprocessing step and (planned) an append-only **failure-memory** store. Spec-driven-dev
governs the work.

## Read first (session start)
1. `docs/steering/product.md` — north star, attempts log, owner guidance, build-vs-adopt.
2. `docs/steering/pillars.md` — health dimensions.
3. `docs/design/data-architecture.md` — the anchor every state-touching spec binds to (tiers,
   data-lifecycle, store reproducibility).
4. `.kiro/specs/` — current sprint(s). Active: `01-prose-retrieval-foundation`.
5. `docs/history/` — research survey (build-vs-adopt) + the CPU-embedding benchmark.

## Key facts (verify against code before asserting)
- veles fork is at **v0.6.1**: distill jsonl→md shadow works; CLI-only search fixed
  (`ingest::prepare_for_read` — one shared core path with MCP, no dual code); generic value-shape
  distill noise filter.
- **Open engine decision (spec 01 D1):** adopt **BeaconBay/ck** (already does fastembed transformer
  hybrid + CLI/MCP) vs extend veles with a transformer embedder. Bake-off in progress.
- Transformer embedding is proven the relevance lever (benchmark: 0.58–0.78 vs static 0.018).

## Dev config (read it, don't re-ask — Rule 18)
- Build veles: `cargo build --release -p veles-cli --features dashboard`; tests `cargo test`.
- `target/` is Dropbox-ignored (this repo lives under ~/Dropbox/Projects but build artifacts must
  not sync). Keep new heavy dirs (`.veles/`, model caches) Dropbox-ignored too.
- This project's own session-history search: use veles, not grep.
</content>
