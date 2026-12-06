# Veles

## What this is

A local, CPU-only context and memory tool: hybrid grep plus semantic search over both code and prose, usable as CLI and MCP, with a distill step that turns verbose sources (agent transcripts, exports) into clean high-signal records before indexing. It began as a fork of veles (upstream `https://github.com/julymetodiev/Veles`) and is growing into its own product, governed by specs.

## Decided: do not substitute

These are the owner's decisions. They are constraints, not defaults. If one proves blocked, stop that piece, record the failing command and say so; never swap in something else.

| Part | The choice | Decision |
| --- | --- | --- |
| Product constraints | Fully local and offline at query time — no cloud embedding API; CPU-only; shippable as one self-contained binary | `docs/steering/product.md` |
| Retrieval design | Distill before indexing (structured, high-signal records, not raw lines); stay hybrid (BM25 + vector, RRF, rerank); general-language embeddings, not code-specific; embeddable storage, no server | `docs/steering/product.md`, `.kiro/specs/01-prose-retrieval-foundation/spec.md` |
| Coordinator process model | Out-of-process daemon; the MCP process self-spawns a detached coordinator; discovery via a runtime file; reader leases with idle exit | `docs/design/coordination-and-pipeline-model.md` |

## Read first

1. `docs/steering/product.md`: the north star, hard constraints, the attempts log, and the owner's design guidance.
2. `docs/steering/pillars.md`: the health dimensions.
3. `docs/design/data-architecture.md`: the anchor every state-touching spec binds to (tiers, data lifecycle, store reproducibility).
4. `.kiro/specs/`: the active sprint. Its frontmatter carries `status`.
5. `docs/history/`: the build-vs-adopt survey and the CPU-embedding benchmark.

## Where the work stands

Look here; this file does not say.

- Specs: `.kiro/specs/NN-slug/spec.md`; `status: ACTIVE` in the frontmatter marks the active one.
- Open decision: the engine — adopt BeaconBay/ck versus extend veles with a transformer embedder. It is spec 01's D1, pending a head-to-head bake-off.
- Design anchors and rationale: `docs/design/`, indexed in `docs/README.md`.
- Research, benchmarks and the attempts log: `docs/history/`, `docs/steering/product.md`.

## Rules for this project

- Load `house-rules`, `work-discipline`, `house-facts`, `spec-driven-dev` before the first tool call.
- `spec-driven-dev` governs: plan, go, review; specs live in `.kiro/specs/`.
- Build: `cargo build --release -p veles-cli --features dashboard`; test: `cargo test`.
- Build output (target) and `.veles/`, plus model caches, must stay ignored by Dropbox — this checkout lives under the projects folder and build artifacts must not sync.
- For this project's own session-history search, use veles, not grep.
- Do not re-evaluate a dead end in `docs/steering/product.md`'s attempts log without new evidence.

## Layout and commands

- `crates/veles-cli`, `crates/veles-core`, `crates/veles-grpc`, `crates/veles-mcp`: the workspace members.
- `docs/steering/`, `docs/design/`, `docs/guides/`, `docs/history/`: the documentation set, indexed in `docs/README.md`.
- `pipelines/`: the session memory and distill pipelines. `.kiro/specs/`: the specs.
- `Cargo.toml`: the workspace. `RELEASING.md`: the release workflow. `USAGE.md`: CLI and MCP reference.

```bash
cargo build --release -p veles-cli --features dashboard
cargo test
```
