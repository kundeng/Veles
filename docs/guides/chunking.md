# Chunking

A "chunk" is the unit Veles indexes, embeds, and returns as a search hit. Chunk
size is a genuine trade-off: too large and a hit drags in irrelevant text (and
overflows the embedding model's context); too small and it loses the surrounding
context that makes it meaningful. Veles uses **two regimes**, chosen by file
type. Implementation: [`crates/veles-core/src/chunker.rs`](../../crates/veles-core/src/chunker.rs).

## Code and structured files → line windows

`.rs`, `.py`, `.ts`, `.json`, `.yaml`, … chunk by **line windows**: `MAX_LINES = 50`
with `OVERLAP_LINES = 5`. Lines are the right unit for code — a function or block
is a contiguous run of lines, and `file:line` navigation depends on line numbers.
A per-chunk **hard cap of `CODE_HARD_CAP_CHARS = 6000`** is a safety net: a
pathological single line (minified JS, an embedded blob) is force-split so one
line can never become a multi-megabyte chunk.

## Prose → character budget

`.md`, `.txt`, `.rst`, `.qmd`, `.rmd`, and unrecognised text chunk by a
**character budget**, breaking on line boundaries near the target:

| Parameter | Value | ≈ tokens | Why |
|---|---|---|---|
| `PROSE_TARGET_CHARS` | 1200 | ~300 | Mainstream RAG default is 250–512 tokens; 1200 chars sits safely under bge-small's 512-token (~2000-char) context. |
| `PROSE_OVERLAP_CHARS` | 200 | ~50 | ~15% overlap — the common 10–20% industry range — so a passage split across a boundary is still recoverable. |

**Why not line windows for prose?** Prose lines are unbounded. A Markdown
document or a chat transcript can hold an entire section — or the whole file — in
a handful of very long lines. With a 50-line window, that returned the *entire
document* as a single chunk (the "search a transcript, get the transcript back"
bug). A character budget makes prose hits passage-sized regardless of how the
text is wrapped. A single line longer than the target is hard-split on UTF-8
character boundaries.

## Tuning

The constants live at the top of `chunker.rs`. Guidance grounded in current
practice (see Sources): smaller chunks (~128–256 tokens) favour precise
fact-lookup; larger chunks (~512 tokens) favour context/summarisation. If you
change the target, keep overlap at ~15% of it. There is no per-file-type CLI
flag today — chunking is a compile-time policy — because the two-regime split
already covers the code-vs-prose divide that matters.

For prose *relevance* (not just size), the lever is the transformer reranker
(`search --rerank`), not the chunk size — see
[`search-quickstart.md`](search-quickstart.md).

## Sources

- Databricks — [The Ultimate Guide to Chunking Strategies for RAG](https://community.databricks.com/t5/technical-blog/the-ultimate-guide-to-chunking-strategies-for-rag-applications/ba-p/113089)
- Milvus — [What is the optimal chunk size for RAG applications?](https://milvus.io/ai-quick-reference/what-is-the-optimal-chunk-size-for-rag-applications)
- Unstructured — [Chunking for RAG: best practices](https://unstructured.io/blog/chunking-for-rag-best-practices)
- Weaviate — [Chunking strategies to improve RAG performance](https://weaviate.io/blog/chunking-strategies-for-rag)
