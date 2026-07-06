//! `veles-mcp` — Model Context Protocol server for [Veles] code search.
//!
//! Speaks JSON-RPC 2.0 over stdio so AI agents (Claude Desktop, Cursor,
//! anything else MCP-aware) can search a codebase without leaving their
//! tool-call loop. Indexes are cached in process across calls, so
//! repeat queries against the same repo skip the re-index cost.
//!
//! # Tools exposed to the agent
//!
//! - `search` — natural-language or code query against a local
//!   directory or `https://` git URL. Optional `lang` / `path` /
//!   `exclude` glob filters and a `min_score` threshold narrow
//!   noisy queries.
//! - `defs` — every tree-sitter definition with the given name
//!   (Rust, Python, JavaScript, TypeScript, Go). More precise than
//!   `search` when the symbol name is known.
//! - `symbols` — the tree-sitter outline of a single file. A cheap
//!   alternative to reading the whole file when only the structure
//!   matters.
//! - `list_symbols` — every tree-sitter definition in the index with
//!   optional kind / language / path-glob filters. Exploration tool
//!   for "every struct in crates/foo/" kind of questions.
//! - `refs` — definitions plus BM25 hits for a symbol name. One call
//!   to answer both "where is X defined" and "where is X used".
//! - `find_related` — semantically similar chunks for a `(file, line)`
//!   pair returned by an earlier `search`.
//! - `scope_at` — innermost tree-sitter symbol containing a given
//!   `file:line`. Cheaper than scanning the file's full symbol list.
//! - `files` — distinct file paths in the index with optional
//!   language / path / exclude filters. Orientation tool.
//! - `read` — read a line range from an indexed file (capped at 500
//!   lines, refuses absolute / `..`-escaping paths).
//! - `stats` — file count, chunk count, model metadata, and per-language
//!   chunk breakdown for the indexed repo.
//! - `status` — non-mutating drift check: compare the persisted
//!   manifest against current disk state. Useful before deciding
//!   whether to call `update`.
//! - `update` — incrementally refresh the index against the current
//!   state of disk (re-embed only files whose BLAKE3 content hash
//!   changed; mtime drift on unchanged bytes is a manifest-only
//!   refresh) and persist to `<repo>/.veles/`. Local repos only.
//!
//! The supported transport is line-delimited JSON-RPC on stdin/stdout
//! per the [MCP 2024-11-05] revision, with `tools/list` and
//! `tools/call` as the only entry points beyond `initialize`.
//!
//! # Running the server
//!
//! From code:
//!
//! ```no_run
//! # async fn run() -> anyhow::Result<()> {
//! let model = veles_core::model::load_model(None)?;
//! veles_mcp::McpServer::new(model).run().await?;
//! # Ok(())
//! # }
//! ```
//!
//! From the CLI (the default if no subcommand is given):
//!
//! ```sh
//! veles serve-mcp
//! veles            # equivalent — bare `veles` starts MCP on a piped stdin
//! ```
//!
//! [Veles]: https://github.com/julymetodiev/Veles
//! [MCP 2024-11-05]: https://modelcontextprotocol.io/specification/2024-11-05

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

use veles_core::filter;
use veles_core::lease::{self, ReaderLease};
use veles_core::lock;
use veles_core::symbols::Symbol;
use veles_core::types::SearchMode;

pub mod coordinator;
#[cfg(feature = "dashboard")]
mod dashboard;
mod watch;

/// Returned in the MCP `initialize` result. This is how an agent learns *when*
/// and *how* to reach for veles, so keep it concrete and decision-oriented.
const SERVER_INSTRUCTIONS: &str = "\
veles is a local hybrid search + symbol-navigation index over a codebase OR a prose corpus \
(Markdown, plain text, .rst, Quarto/.qmd, R Markdown/.rmd; subtitle/caption files .srt/.vtt index as plain text). \
It is offline and CPU-only; the index is cached per repo after the first call, so repeated queries are fast.

WHICH TOOL:
- `search` — find code or prose by meaning or keyword. Your default for 'where is X', 'how is Y done', or any content lookup.
- `defs` — jump to the definition of a symbol you already know by name (functions, structs, classes...). Precise; prefer over `search` when you have the exact name.
- `refs` — find references/call-sites of a symbol.
- `symbols` — outline one file (its definitions) instead of reading the whole file.
- `find_related` — given a (file, line) from a prior `search` hit, find semantically similar chunks.
- `stats` — file/chunk counts and per-language breakdown for a repo.

SEARCH MODE (the `mode` arg):
- 'hybrid' (default) — BM25 + semantic, RRF-fused. Best for most queries.
- 'bm25' — exact identifiers/tokens (snake_case, error codes, API names).
- 'regex' (alias 'grep') — literal/regex substring over raw text, case-insensitive; use when you need grep-exact matches or morphological variants BM25 misses.
- 'semantic' — dense only; rarely needed given hybrid.

PROSE / NATURAL-LANGUAGE QUERIES (docs, transcripts, notes): set `rerank: true`. \
The static index alone is weak on prose; rerank re-scores the top candidates with a real transformer served \
by a local /v1/embeddings server (LM Studio :1234 or ollama :11434 — auto-detected; must be running with an embedding model). \
Rerank is a bi-encoder over chunk text: it ranks passages by semantic similarity, so a short punchy line may rank below a richer passage on the same topic — if a specific phrase matters, also try `mode: 'regex'`.

RULE OF THUMB for choosing how to search: if you (or the user) recall the exact words the source used, prefer `mode: 'bm25'` (tokens) or `mode: 'regex'` (literal phrase) — they find it directly. If you only have the gist, use `rerank: true` and phrase the query in the SOURCE's vocabulary, not an abstract paraphrase (an abstract summary can miss a terse line the source actually contains).

EFFICIENCY:
- Narrow noisy queries: `path` globs (e.g. ['**/*.srt', 'src/**/*.rs']), `exclude` globs, `lang` (code languages only; do NOT filter prose by a made-up language — narrow prose by `path`), and `min_score`.
- Token-cheap output: `format: 'locations'` (path:line only) or `format: 'paths'` (unique files, best-first) to scan before pulling full snippets; use 'compact' for one-line hits, 'json'/'jsonl' for programmatic use.
- `repo` is a local directory path or an https:// git URL; pass the project root.";

// ── JSON-RPC Types ────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    #[allow(dead_code)]
    jsonrpc: String,
    id: Option<Value>,
    method: String,
    params: Option<Value>,
}

#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    jsonrpc: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcError>,
}

#[derive(Debug, Serialize)]
struct JsonRpcError {
    code: i32,
    message: String,
}

// ── MCP Tool Definitions ─────────────────────────────────────────────────

#[derive(Debug, Serialize)]
struct Tool {
    name: String,
    description: String,
    #[serde(rename = "inputSchema")]
    input_schema: Value,
}

fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "search".into(),
            description: "Search a codebase OR a prose corpus (Markdown, plain text, .rst, Quarto/.qmd, R Markdown/.rmd; subtitle/caption files .srt/.vtt are indexed as plain text) with a natural-language or code query. Pass `repo` as a local directory path or an https:// git URL. The index is cached after the first call, so repeat queries are fast. Use `lang`, `path`, `exclude`, and `min_score` to narrow noisy queries (narrow to a text format with a `path` glob like '**/*.srt', not `lang`). For prose relevance set `rerank: true`.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language or code query."
                    },
                    "repo": {
                        "type": "string",
                        "description": "Local directory path or https:// git URL to index and search."
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["hybrid", "semantic", "bm25", "regex"],
                        "description": "Search mode. 'hybrid' (BM25 + semantic, RRF-fused) is best for most queries; 'semantic' for fuzzy/concept; 'bm25' for exact identifiers/tokens; 'regex' (alias 'grep') for literal/regex substring over raw text (case-insensitive). For prose relevance, prefer 'hybrid' with rerank: true."
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results to return.",
                        "default": 5
                    },
                    "lang": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Restrict results to these languages (e.g. ['rust', 'python'])."
                    },
                    "path": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Glob patterns of paths to include (e.g. ['src/**/*.rs'])."
                    },
                    "exclude": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Glob patterns of paths to exclude (e.g. ['tests/**', '**/legacy/**'])."
                    },
                    "min_score": {
                        "type": "number",
                        "description": "Drop results whose score is below this threshold."
                    },
                    "rerank": {
                        "type": "boolean",
                        "description": "Re-rank the recall set with a transformer for higher precision on fuzzy natural-language queries. Delegates embedding to a local OpenAI-compatible /v1/embeddings server (LM Studio, ollama, TEI). Requires that server running with an embedding model loaded.",
                        "default": false
                    },
                    "rerank_url": {
                        "type": "string",
                        "description": "Override the /v1/embeddings endpoint for rerank (default LM Studio http://localhost:1234/v1/embeddings; ollama is http://localhost:11434/v1/embeddings)."
                    },
                    "rerank_model": {
                        "type": "string",
                        "description": "Embedding model the rerank server should use (must be loaded there; default nomic-embed-text)."
                    },
                    "format": {
                        "type": "string",
                        "enum": veles_core::format::advertised_format_names(),
                        "description": "Shared with the CLI's --format. 'pretty' (default): scored, fenced code blocks with the enclosing scope. 'compact': one `path:start-end [score] snippet` line per hit. 'locations': just `path:start-end` per hit — token-cheap. 'paths' (alias 'unique_paths'): one line per unique file, best-scoring first — a shortlist of *which files* matter. 'json'/'jsonl': structured records for programmatic use."
                    }
                },
                "required": ["query"]
            }),
        },
        Tool {
            name: "defs".into(),
            description: "Find every tree-sitter definition with the given name (functions, structs, classes, ...) across the indexed repo. More precise than `search` when you already know the symbol name. Supported languages: Rust, Python, JavaScript, TypeScript, Go.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Exact symbol name to look up."
                    },
                    "repo": {
                        "type": "string",
                        "description": "Local directory path or https:// git URL."
                    },
                    "lang": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Restrict results to these languages."
                    },
                    "kind": {
                        "type": "string",
                        "description": "Restrict to a single symbol kind (e.g. 'function', 'struct', 'class', 'enum', 'trait', 'method')."
                    }
                },
                "required": ["name"]
            }),
        },
        Tool {
            name: "symbols".into(),
            description: "List every tree-sitter definition in a single file (functions, structs, classes, methods, ...). Cheap alternative to reading a whole file when you only need its outline. Supported languages: Rust, Python, JavaScript, TypeScript, Go.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to the file as stored in the index (relative to `repo`)."
                    },
                    "repo": {
                        "type": "string",
                        "description": "Local directory path or https:// git URL."
                    }
                },
                "required": ["file_path"]
            }),
        },
        Tool {
            name: "refs".into(),
            description: "Find references to a symbol — its tree-sitter definitions plus BM25 hits in chunks that mention the name. Use when you want both 'where is X defined' and 'where is X used' in one call.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Symbol name to look up."
                    },
                    "repo": {
                        "type": "string",
                        "description": "Local directory path or https:// git URL."
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of BM25 hits to return (definitions are always included).",
                        "default": 10
                    },
                    "format": {
                        "type": "string",
                        "enum": veles_core::format::advertised_format_names(),
                        "description": "Shared with the CLI's --format. 'pretty' (default): a Definitions section and a BM25 section with code blocks. 'locations' flattens to `path:start-end` per hit; 'paths' (alias 'unique_paths') to one line per unique file; 'compact'/'json'/'jsonl' as elsewhere."
                    }
                },
                "required": ["name"]
            }),
        },
        Tool {
            name: "stats".into(),
            description: "Show what the index knows about a repo: total files and chunks, model and embedding dim, plus a per-language chunk breakdown. Useful for self-diagnosis when search results look thin.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "repo": {
                        "type": "string",
                        "description": "Local directory path or https:// git URL."
                    }
                }
            }),
        },
        Tool {
            name: "update".into(),
            description: "Refresh the index for `repo` against the current state of disk: re-embed only files whose content actually changed, drop removed files, pick up new ones, and persist under `<repo>/.veles/`. Files whose mtime drifted but content (BLAKE3) still matches do a manifest-only refresh — no re-embed. Cheap after small edits. Not supported for https:// git URLs (re-run `search` to re-clone instead).".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "repo": {
                        "type": "string",
                        "description": "Local directory path."
                    }
                }
            }),
        },
        Tool {
            name: "find_related".into(),
            description: "Find code chunks semantically similar to a specific location in a file. Use after `search` to explore related implementations or callers. Defaults to the source chunk's language; pass `lang` / `path` / `exclude` to override.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to the file as stored in the index (use file_path from a search result)."
                    },
                    "line": {
                        "type": "integer",
                        "description": "Line number (1-indexed)."
                    },
                    "repo": {
                        "type": "string",
                        "description": "Local directory path or https:// git URL."
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of similar chunks to return.",
                        "default": 5
                    },
                    "lang": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Restrict results to these languages. Overrides the default (same language as the source chunk)."
                    },
                    "path": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Glob patterns of paths to include (e.g. ['src/**/*.rs'])."
                    },
                    "exclude": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Glob patterns of paths to exclude (e.g. ['tests/**'])."
                    },
                    "format": {
                        "type": "string",
                        "enum": veles_core::format::advertised_format_names(),
                        "description": "Shared with the CLI's --format. 'pretty' (default): scored code blocks with the enclosing scope; 'locations': `path:start-end` per hit; 'paths' (alias 'unique_paths'): one line per unique file; 'compact'/'json'/'jsonl' as elsewhere."
                    }
                },
                "required": ["file_path", "line"]
            }),
        },
        Tool {
            name: "list_symbols".into(),
            description: "List tree-sitter definitions across the index with optional filters by kind, language, and path globs. Unlike `defs` (which requires an exact name) this is the exploration tool — answer questions like 'every struct in crates/foo/' or 'all public functions in Python files'. Returns `kind name (lang) — file:line` per match, sorted by path then start line.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "repo": {
                        "type": "string",
                        "description": "Local directory path or https:// git URL."
                    },
                    "kind": {
                        "type": "string",
                        "description": "Restrict to a single symbol kind (e.g. 'function', 'struct', 'class', 'enum', 'trait', 'method', 'const')."
                    },
                    "lang": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Restrict to these languages (e.g. ['rust', 'python'])."
                    },
                    "path": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Glob patterns of paths to include (e.g. ['crates/**/src/**/*.rs'])."
                    },
                    "exclude": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Glob patterns of paths to exclude (e.g. ['tests/**'])."
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of symbols to return. Default 200; raise for full-repo enumerations.",
                        "default": 200
                    }
                }
            }),
        },
        Tool {
            name: "files".into(),
            description: "List distinct file paths known to the index, with optional language and path-glob filters. Use to orient yourself in an unfamiliar repo or to feed downstream tools that expect a file shortlist. Returns one path per line, sorted alphabetically.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "repo": {
                        "type": "string",
                        "description": "Local directory path or https:// git URL."
                    },
                    "lang": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Restrict to files in these languages (matched against the chunk's tree-sitter language tag — 'rust', 'python', 'javascript', 'typescript', 'go', etc.)."
                    },
                    "path": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Glob patterns of paths to include (e.g. ['src/**/*.rs'])."
                    },
                    "exclude": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Glob patterns of paths to exclude."
                    }
                }
            }),
        },
        Tool {
            name: "scope_at".into(),
            description: "Return the innermost tree-sitter symbol whose range contains the given file:line. Use to answer 'which function / struct does this line live in?' without scanning the whole file's symbol list. Returns symbol kind, name, language, and start/end lines.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to the file as stored in the index (relative to `repo`)."
                    },
                    "line": {
                        "type": "integer",
                        "description": "Line number (1-indexed)."
                    },
                    "repo": {
                        "type": "string",
                        "description": "Local directory path or https:// git URL."
                    }
                },
                "required": ["file_path", "line"]
            }),
        },
        Tool {
            name: "read".into(),
            description: "Read a line range from a file in the indexed repo. Resolves `file_path` against the repo root, refuses paths that escape the repo (no '..' or absolute paths), and caps each call at 500 lines. Use when you already know the location (e.g. from `defs`, `search`, or `scope_at`) and want the actual source bytes. Local repos only.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to the file relative to the repo root (no leading '/' or '..')."
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "First line to include (1-indexed)."
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Last line to include (1-indexed, inclusive). Capped at start_line + 499."
                    },
                    "repo": {
                        "type": "string",
                        "description": "Local directory path. Git URLs are not supported — clone locally and pass the path."
                    }
                },
                "required": ["file_path", "start_line", "end_line"]
            }),
        },
        Tool {
            name: "status".into(),
            description: "Non-mutating drift check: compare the persisted `.veles/manifest.json` against the current state of disk and report file counts (added / modified / removed). Useful before deciding whether to call `update`. Local repos only.".into(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "repo": {
                        "type": "string",
                        "description": "Local directory path."
                    }
                }
            }),
        },
    ]
}

// ── MCP Server ───────────────────────────────────────────────────────────

/// Open `url` in the user's default browser, best-effort. Used by the owner
/// when `--dashboard-open` is set. Spawns the platform opener and returns
/// immediately; any failure is logged, never fatal.
#[cfg(feature = "dashboard")]
pub(crate) fn open_browser(url: &str) {
    let mut cmd = if cfg!(target_os = "macos") {
        let mut c = std::process::Command::new("open");
        c.arg(url);
        c
    } else if cfg!(target_os = "windows") {
        let mut c = std::process::Command::new("cmd");
        c.args(["/C", "start", "", url]);
        c
    } else {
        let mut c = std::process::Command::new("xdg-open");
        c.arg(url);
        c
    };
    match cmd.spawn() {
        Ok(_) => eprintln!("veles dashboard: opening {url}"),
        Err(e) => eprintln!("veles dashboard: could not open browser ({e}); visit {url}"),
    }
}

pub struct McpServer {
    cache: Arc<veles_core::cache::IndexCache>,
    server_info: Value,
    /// Canonical local workspace used whenever a tool call omits `repo`.
    /// It is also loaded after MCP initialization so the dashboard identifies
    /// the active project before the first search.
    default_repo: String,
    include_text_files: bool,
    /// Dashboard preferences forwarded to coordinators this MCP spawns
    /// (enabled, preferred port, auto-open). The dashboard is owned by the
    /// coordinator daemon, never by this reader process.
    dashboard: (bool, u16, bool),
    /// Reader leases this process holds, one per repo it reads. Kept alive so
    /// the owning coordinator knows a reader is present; dropped on shutdown.
    leases: Mutex<HashMap<String, ReaderLease>>,
    /// Stable lease id for this reader process (one filename per repo).
    reader_id: String,
    /// Additional repositories searched alongside `default_repo` when a tool
    /// omits `repo`. Loaded from `<default_repo>/.veles/config.toml [related]`
    /// and **re-read live** whenever that file changes (see
    /// [`McpServer::reload_related_if_changed`]) — so adding a repo from the
    /// dashboard, `veles add`, or a hand edit takes effect without a restart.
    /// Empty by default — an MCP reads only its own workspace unless the user
    /// explicitly declares related repos.
    related: std::sync::RwLock<Vec<String>>,
    /// mtime of the read-set config last loaded, to skip re-parsing when
    /// unchanged. `None` until first checked.
    related_mtime: Mutex<Option<std::time::SystemTime>>,
    /// Live activity feed; retained for `emit` call sites (best-effort no-op
    /// now that the dashboard lives in the coordinator).
    events: tokio::sync::broadcast::Sender<String>,
}

impl McpServer {
    pub fn new(model: model2vec_rs::model::StaticModel) -> Self {
        let (events, _) = tokio::sync::broadcast::channel(256);
        let cache = Arc::new(veles_core::cache::IndexCache::new(model));
        Self {
            cache,
            server_info: json!({
                "name": "veles",
                "version": env!("CARGO_PKG_VERSION"),
            }),
            default_repo: ".".to_string(),
            include_text_files: false,
            dashboard: (false, 0, false),
            leases: Mutex::new(HashMap::new()),
            reader_id: format!("mcp-{}", std::process::id()),
            related: std::sync::RwLock::new(Vec::new()),
            related_mtime: Mutex::new(None),
            events,
        }
    }

    /// Set the workspace used by tool calls that omit `repo`, and load its
    /// `[related]` read-set from `<repo>/.veles/config.toml`.
    pub fn with_default_repo(mut self, repo: impl Into<String>) -> Self {
        self.default_repo = repo.into();
        let related = load_related_repos(&self.default_repo);
        if !related.is_empty() {
            eprintln!(
                "veles: read-set includes {} related repo(s): {}",
                related.len(),
                related.join(", ")
            );
        }
        *self.related_mtime.get_mut().unwrap() = related_config_mtime(&self.default_repo);
        *self.related.get_mut().unwrap() = related;
        self
    }

    /// Re-read the `[related]` read-set if `<default_repo>/.veles/config.toml`
    /// changed since we last loaded it. Cheap (one `stat`) on the hot path;
    /// makes dashboard / `veles add` / hand edits live without a restart.
    fn reload_related_if_changed(&self) {
        let current = related_config_mtime(&self.default_repo);
        {
            let mut last = self.related_mtime.lock().unwrap();
            if *last == current {
                return;
            }
            *last = current;
        }
        let related = load_related_repos(&self.default_repo);
        eprintln!(
            "veles: read-set reloaded — {} related repo(s){}",
            related.len(),
            if related.is_empty() {
                String::new()
            } else {
                format!(": {}", related.join(", "))
            }
        );
        *self.related.write().unwrap() = related;
    }

    pub fn with_include_text_files(mut self, enabled: bool) -> Self {
        self.include_text_files = enabled;
        self
    }

    /// Retained for CLI compatibility. Automatic workspace freshness is
    /// always enabled when the host supports filesystem watching.
    pub fn with_watch(self, _enabled: bool) -> Self {
        self
    }

    /// Record dashboard preferences to forward to coordinators this MCP
    /// spawns. The dashboard is served by the coordinator daemon (one per
    /// repo), not by this reader process — so we only remember the choice.
    pub fn with_dashboard(mut self, enabled: bool, port: u16, open: bool) -> Self {
        self.dashboard = (enabled, port, open);
        self
    }

    /// Publish a one-line activity event to the dashboard feed (best-effort).
    fn emit(&self, msg: impl Into<String>) {
        let _ = self.events.send(msg.into());
    }

    fn repo_arg<'a>(&'a self, args: &'a Value) -> &'a str {
        args["repo"].as_str().unwrap_or(&self.default_repo)
    }

    /// The set of repositories a `repo`-less tool call should cover: an
    /// explicit `repo` argument wins (single repo); otherwise the workspace
    /// plus its configured `[related]` repos.
    fn read_set(&self, args: &Value) -> Vec<String> {
        if let Some(r) = args.get("repo").and_then(|v| v.as_str()) {
            return vec![r.to_string()];
        }
        self.reload_related_if_changed();
        let related = self.related.read().unwrap();
        let mut set = Vec::with_capacity(1 + related.len());
        set.push(self.default_repo.clone());
        set.extend(related.iter().cloned());
        set
    }

    /// Load the committed index for `repo` as a **reader**.
    ///
    /// This process never writes: it ensures a coordinator daemon owns the
    /// repo (spawning a detached one if no writer lock is held), records a
    /// reader lease so that daemon knows it is needed, then reads the
    /// committed generation — reloading when it advances. It never indexes,
    /// watches, or acquires the writer lock itself.
    async fn load_repo(
        &self,
        repo: &str,
    ) -> Result<Arc<tokio::sync::RwLock<veles_core::VelesIndex>>> {
        let repo_key = if repo.starts_with("http://") || repo.starts_with("https://") {
            repo.to_string()
        } else {
            std::fs::canonicalize(repo)?.to_string_lossy().into_owned()
        };
        // Remote git URLs have no coordinator: clone-and-read in-process.
        if repo_key.starts_with("http://") || repo_key.starts_with("https://") {
            return self
                .cache
                .get_or_load(&repo_key, self.include_text_files)
                .await;
        }

        self.ensure_reader(&repo_key);

        // Wait briefly for the coordinator to publish a first generation. The
        // index may live in a veles-owned shadow (verbose-JSON folders are
        // distilled), so read through `index_root` — recomputed each tick
        // because the resolution sharpens once the coordinator persists a plan.
        for _ in 0..100 {
            let idx_root = veles_core::ingest::index_root(Path::new(&repo_key));
            let idx_key = idx_root.to_string_lossy().into_owned();
            if veles_core::persist::index_exists(&idx_root) {
                self.cache.refresh_if_stale(&idx_key);
                return self
                    .cache
                    .get_or_load(&idx_key, self.include_text_files)
                    .await;
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
        anyhow::bail!("Veles is still preparing the index for {repo}; retry the request shortly")
    }

    /// Ensure this process is a registered reader of `repo_key`: hold a fresh
    /// lease, and make sure a coordinator daemon is running for it.
    ///
    /// The lease and writer-lock probe target the **index root** (the shadow
    /// dir for a distilled folder, the folder itself otherwise) so a distill
    /// coordinator — which owns the lock on the shadow, not the source — is
    /// seen as live and its idle-exit counts this reader. The coordinator is
    /// still spawned on the *source* path; it resolves the plan itself.
    fn ensure_reader(&self, repo_key: &str) {
        let idx_root = veles_core::ingest::index_root(Path::new(repo_key));
        let lease_key = idx_root.to_string_lossy().into_owned();
        {
            let mut leases = self.leases.lock().unwrap();
            match leases.get(&lease_key) {
                Some(lease) => {
                    let _ = lease.refresh();
                }
                None => match ReaderLease::acquire(&idx_root, &self.reader_id) {
                    Ok(lease) => {
                        leases.insert(lease_key, lease);
                    }
                    Err(e) => eprintln!("veles: could not create reader lease for {repo_key}: {e}"),
                },
            }
        }
        // Spawn a coordinator only if none is currently writing. A racing
        // double-spawn is harmless — both daemons contend on the writer lock
        // and the loser stands down.
        if !lock::is_writer_active(&idx_root) {
            self.spawn_coordinator(repo_key);
        }
    }

    /// Spawn a detached coordinator using this server's preferences.
    fn spawn_coordinator(&self, repo_key: &str) {
        spawn_coordinator_detached(repo_key, self.include_text_files, self.dashboard);
    }

    /// Run the MCP server, reading JSON-RPC from stdin and writing to stdout.
    ///
    /// Uses tokio's async stdin/stdout so the runtime stays responsive
    /// while we await the parse / dispatch of each request (§4.3 of the
    /// perf plan). The previous sync `BufRead.lines()` loop pinned a
    /// worker thread on `read(2)`; with async I/O the worker is free to
    /// run other tasks while we wait for input.
    pub async fn run(self) -> Result<()> {
        let server = Arc::new(self);
        let preload = server.clone();
        tokio::spawn(async move {
            if let Err(e) = preload.load_repo(&preload.default_repo).await {
                eprintln!(
                    "veles: could not prepare workspace {}: {e}",
                    preload.default_repo
                );
            } else {
                preload.emit(format!("workspace ready: {}", preload.default_repo));
            }
        });

        // Keep our reader leases fresh so the repositories' coordinators know
        // we are still here and don't idle-exit out from under us.
        let keeper = server.clone();
        tokio::spawn(async move {
            let interval = lease::refresh_interval();
            loop {
                tokio::time::sleep(interval).await;
                let leases = keeper.leases.lock().unwrap();
                for lease in leases.values() {
                    let _ = lease.refresh();
                }
            }
        });
        let stdin = tokio::io::stdin();
        let mut reader = BufReader::new(stdin).lines();
        let mut stdout = tokio::io::stdout();

        while let Some(line) = reader.next_line().await? {
            if line.trim().is_empty() {
                continue;
            }

            let request: JsonRpcRequest = match serde_json::from_str(&line) {
                Ok(r) => r,
                Err(e) => {
                    let resp = JsonRpcResponse {
                        jsonrpc: "2.0".into(),
                        id: None,
                        result: None,
                        error: Some(JsonRpcError {
                            code: -32700,
                            message: format!("Parse error: {e}"),
                        }),
                    };
                    let line = serde_json::to_string(&resp)?;
                    stdout.write_all(line.as_bytes()).await?;
                    stdout.write_all(b"\n").await?;
                    stdout.flush().await?;
                    continue;
                }
            };

            let Some(response) = server.handle_request(request).await else {
                continue;
            };
            let response_str = serde_json::to_string(&response)?;
            stdout.write_all(response_str.as_bytes()).await?;
            stdout.write_all(b"\n").await?;
            stdout.flush().await?;
        }

        Ok(())
    }

    async fn handle_request(&self, request: JsonRpcRequest) -> Option<JsonRpcResponse> {
        let id = request.id.clone();

        let result = match request.method.as_str() {
            "initialize" => self.handle_initialize(request.params),
            "notifications/initialized" => {
                return None;
            }
            "tools/list" => self.handle_tools_list(),
            "tools/call" => self.handle_tools_call(request.params).await,
            _ => Err(JsonRpcError {
                code: -32601,
                message: format!("Method not found: {}", request.method),
            }),
        };

        Some(match result {
            Ok(value) => JsonRpcResponse {
                jsonrpc: "2.0".into(),
                id,
                result: Some(value),
                error: None,
            },
            Err(error) => JsonRpcResponse {
                jsonrpc: "2.0".into(),
                id,
                result: None,
                error: Some(error),
            },
        })
    }

    fn handle_initialize(&self, _params: Option<Value>) -> Result<Value, JsonRpcError> {
        Ok(json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "tools": {}
            },
            "serverInfo": self.server_info,
            "instructions": SERVER_INSTRUCTIONS,
        }))
    }

    fn handle_tools_list(&self) -> Result<Value, JsonRpcError> {
        Ok(json!({
            "tools": tools()
        }))
    }

    async fn handle_tools_call(&self, params: Option<Value>) -> Result<Value, JsonRpcError> {
        let params = params.ok_or_else(|| JsonRpcError {
            code: -32602,
            message: "Missing params".into(),
        })?;

        let tool_name = params["name"].as_str().ok_or_else(|| JsonRpcError {
            code: -32602,
            message: "Missing tool name".into(),
        })?;

        let arguments = params.get("arguments").cloned().unwrap_or(json!({}));

        match tool_name {
            "search" => self.handle_search(arguments).await,
            "find_related" => self.handle_find_related(arguments).await,
            "defs" => self.handle_defs(arguments).await,
            "symbols" => self.handle_symbols(arguments).await,
            "refs" => self.handle_refs(arguments).await,
            "stats" => self.handle_stats(arguments).await,
            "update" => self.handle_update(arguments).await,
            "list_symbols" => self.handle_list_symbols(arguments).await,
            "files" => self.handle_files(arguments).await,
            "scope_at" => self.handle_scope_at(arguments).await,
            "read" => self.handle_read(arguments).await,
            "status" => self.handle_status(arguments).await,
            _ => Err(JsonRpcError {
                code: -32602,
                message: format!("Unknown tool: {tool_name}"),
            }),
        }
    }

    async fn handle_search(&self, args: Value) -> Result<Value, JsonRpcError> {
        let query = args["query"].as_str().ok_or_else(|| JsonRpcError {
            code: -32602,
            message: "Missing 'query' parameter".into(),
        })?;

        let repos = self.read_set(&args);
        self.emit(format!("search: {query:?} in {}", repos.join(", ")));

        let mode_str = args["mode"].as_str().unwrap_or("hybrid");
        let mode = mode_str.parse::<SearchMode>().unwrap_or(SearchMode::Hybrid);

        let top_k = args["top_k"].as_u64().unwrap_or(5) as usize;

        let lang = string_array(&args, "lang");
        let path_globs = string_array(&args, "path");
        let exclude_globs = string_array(&args, "exclude");
        let min_score = args["min_score"].as_f64();
        let format = args["format"].as_str().unwrap_or("default");
        let lang_slice: Option<&[String]> = if lang.is_empty() { None } else { Some(&lang) };

        // Optional transformer rerank (same core fn the CLI uses), delegated to
        // a local /v1/embeddings server. Built once per request, shared across
        // repos in the multi-repo read-set.
        let rerank = args["rerank"].as_bool().unwrap_or(false);
        let reranker = if rerank {
            Some(
                veles_core::rerank::HttpReranker::resolve(
                    args["rerank_url"].as_str(),
                    args["rerank_model"].as_str(),
                )
                .map_err(|e| JsonRpcError {
                    code: -32000,
                    message: e.to_string(),
                })?,
            )
        } else {
            None
        };

        // Single-repo path: unchanged, and keeps tree-sitter scope labels.
        if repos.len() == 1 {
            let index_arc = self.load_repo(&repos[0]).await.map_err(|e| JsonRpcError {
                code: -32000,
                message: e.to_string(),
            })?;
            let index = index_arc.read().await;
            let glob_paths = filter::resolve_path_filter(&index, &path_globs, &exclude_globs)
                .map_err(|e| JsonRpcError {
                    code: -32000,
                    message: e.to_string(),
                })?;
            let mut results = index
                .search_with_rerank(
                    query,
                    top_k,
                    veles_core::rerank::DEFAULT_RERANK_RECALL,
                    mode,
                    None,
                    lang_slice,
                    glob_paths.as_deref(),
                    reranker.as_ref(),
                )
                .map_err(|e| JsonRpcError {
                    code: -32000,
                    message: e.to_string(),
                })?;
            if let Some(threshold) = min_score {
                results.retain(|r| r.score >= threshold);
            }
            if results.is_empty() {
                return Ok(json!({"content": [{"type": "text", "text": "No results found."}]}));
            }
            let header = format!("Search results for: {query:?} (mode={mode_str})");
            let text = render_results(format, &header, &results, Some(index.symbols()));
            return Ok(json!({"content": [{"type": "text", "text": text}]}));
        }

        // Multi-repo read-set: query each repo, qualify hit paths with the repo
        // name so they stay unambiguous, then merge by score. Scope labels are
        // omitted (they would need a single index's symbol table).
        let mut merged: Vec<veles_core::types::SearchResult> = Vec::new();
        for repo in &repos {
            let index_arc = match self.load_repo(repo).await {
                Ok(a) => a,
                Err(e) => {
                    eprintln!("veles: read-set skipping {repo}: {e}");
                    continue;
                }
            };
            let index = index_arc.read().await;
            let glob_paths = match filter::resolve_path_filter(&index, &path_globs, &exclude_globs)
            {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("veles: read-set skipping {repo}: {e}");
                    continue;
                }
            };
            let mut results = index
                .search_with_rerank(
                    query,
                    top_k,
                    veles_core::rerank::DEFAULT_RERANK_RECALL,
                    mode,
                    None,
                    lang_slice,
                    glob_paths.as_deref(),
                    reranker.as_ref(),
                )
                .map_err(|e| JsonRpcError {
                    code: -32000,
                    message: e.to_string(),
                })?;
            if let Some(threshold) = min_score {
                results.retain(|r| r.score >= threshold);
            }
            let label = repo_display(repo);
            for r in results.iter_mut() {
                r.chunk.file_path = format!("{label}/{}", r.chunk.file_path);
            }
            merged.extend(results);
        }

        if merged.is_empty() {
            return Ok(json!({"content": [{"type": "text", "text": "No results found."}]}));
        }
        merged.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        merged.truncate(top_k);

        let header = format!(
            "Search results for: {query:?} (mode={mode_str}, {} repos)",
            repos.len()
        );
        let text = render_results(format, &header, &merged, None);
        Ok(json!({"content": [{"type": "text", "text": text}]}))
    }

    async fn handle_defs(&self, args: Value) -> Result<Value, JsonRpcError> {
        let name = args["name"].as_str().ok_or_else(|| JsonRpcError {
            code: -32602,
            message: "Missing 'name' parameter".into(),
        })?;

        let repo = self.repo_arg(&args);
        let lang = string_array(&args, "lang");
        let kind_filter = args["kind"].as_str().map(|s| s.to_ascii_lowercase());

        let index_arc = self.load_repo(repo).await.map_err(|e| JsonRpcError {
            code: -32000,
            message: e.to_string(),
        })?;
        let index = index_arc.read().await;

        let mut hits: Vec<&Symbol> = index
            .symbols()
            .iter()
            .filter(|s| s.name == name)
            .filter(|s| lang.is_empty() || lang.iter().any(|l| l == &s.language))
            .filter(|s| match &kind_filter {
                Some(k) => s.kind.as_str() == k,
                None => true,
            })
            .collect();
        hits.sort_by(|a, b| {
            a.file_path
                .cmp(&b.file_path)
                .then(a.start_line.cmp(&b.start_line))
        });

        if hits.is_empty() {
            return Ok(json!({
                "content": [{"type": "text", "text": format!("No definitions named {name:?} found.")}]
            }));
        }

        let header = format!("Definitions of {name:?}");
        let text = format_symbols(&header, &hits);

        Ok(json!({
            "content": [{"type": "text", "text": text}]
        }))
    }

    async fn handle_symbols(&self, args: Value) -> Result<Value, JsonRpcError> {
        let file_path = args["file_path"].as_str().ok_or_else(|| JsonRpcError {
            code: -32602,
            message: "Missing 'file_path' parameter".into(),
        })?;
        let repo = self.repo_arg(&args);

        let index_arc = self.load_repo(repo).await.map_err(|e| JsonRpcError {
            code: -32000,
            message: e.to_string(),
        })?;
        let index = index_arc.read().await;

        let mut hits = index.symbols_for_file(file_path);
        hits.sort_by_key(|s| s.start_line);

        if hits.is_empty() {
            return Ok(json!({
                "content": [{"type": "text", "text": format!("No tree-sitter symbols found in {file_path}. The file may be in an unsupported language (supported: rust, python, javascript, typescript, go) or not part of the indexed repo.")}]
            }));
        }

        let header = format!("Symbols in {file_path}");
        let text = format_symbols(&header, &hits);

        Ok(json!({
            "content": [{"type": "text", "text": text}]
        }))
    }

    async fn handle_refs(&self, args: Value) -> Result<Value, JsonRpcError> {
        let name = args["name"].as_str().ok_or_else(|| JsonRpcError {
            code: -32602,
            message: "Missing 'name' parameter".into(),
        })?;
        let repo = self.repo_arg(&args);
        let top_k = args["top_k"].as_u64().unwrap_or(10) as usize;
        let format = args["format"].as_str().unwrap_or("default");

        let index_arc = self.load_repo(repo).await.map_err(|e| JsonRpcError {
            code: -32000,
            message: e.to_string(),
        })?;
        let index = index_arc.read().await;

        let mut defs: Vec<&Symbol> = index.symbols().iter().filter(|s| s.name == name).collect();
        defs.sort_by(|a, b| {
            a.file_path
                .cmp(&b.file_path)
                .then(a.start_line.cmp(&b.start_line))
        });

        // Pull a few extra BM25 hits so that dropping chunks that overlap a
        // definition site still leaves the caller with roughly the requested
        // count. Two-thirds extra is enough for most realistic queries
        // without ballooning the round-trip.
        let bm25_overshoot = top_k + (top_k / 2).max(1);
        let bm25_hits: Vec<veles_core::types::SearchResult> = index
            .search(name, bm25_overshoot, SearchMode::Bm25, None, None, None)
            .into_iter()
            .filter(|hit| {
                // Drop hits whose chunk *contains* a definition's start line —
                // those are the same code the def section already pointed at.
                !defs.iter().any(|d| {
                    d.file_path == hit.chunk.file_path
                        && d.start_line >= hit.chunk.start_line
                        && d.start_line <= hit.chunk.end_line
                })
            })
            .take(top_k)
            .collect();

        if defs.is_empty() && bm25_hits.is_empty() {
            return Ok(json!({
                "content": [{"type": "text", "text": format!("No definitions or BM25 hits found for {name:?}.")}]
            }));
        }

        let text = if format == "paths" {
            // Flat list, line-precise: defs at their start line, BM25 hits
            // expanded to one `path:line` per word-boundary occurrence of
            // the symbol inside the chunk. Falls back to the chunk range
            // if no word-boundary match lands inside (BM25 sometimes picks
            // chunks via path tokens or partial-stem hits).
            let needle = regex::Regex::new(&format!(r"\b{}\b", regex::escape(name))).ok();
            let mut lines: Vec<String> = Vec::with_capacity(defs.len() + bm25_hits.len());
            for s in &defs {
                lines.push(format!("{}:{}", s.file_path, s.start_line));
            }
            for r in &bm25_hits {
                let mut emitted = 0usize;
                if let Some(ref re) = needle {
                    for (i, line) in r.chunk.content.lines().enumerate() {
                        if re.is_match(line) {
                            lines.push(format!("{}:{}", r.chunk.file_path, r.chunk.start_line + i));
                            emitted += 1;
                        }
                    }
                }
                if emitted == 0 {
                    lines.push(r.chunk.location());
                }
            }
            lines.join("\n")
        } else if format == "unique_paths" {
            // Collapse defs + BM25 hits to one path per file. Defs come
            // first since they're authoritative; BM25 hits then add any
            // additional files where the symbol is referenced.
            let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
            let mut out: Vec<String> = Vec::new();
            for s in &defs {
                if seen.insert(s.file_path.as_str()) {
                    out.push(s.file_path.clone());
                }
            }
            for r in &bm25_hits {
                if seen.insert(r.chunk.file_path.as_str()) {
                    out.push(r.chunk.file_path.clone());
                }
            }
            out.join("\n")
        } else {
            let mut lines: Vec<String> = vec![format!("References to {name:?}"), String::new()];
            if defs.is_empty() {
                lines.push("## Definitions".to_string());
                lines.push("(none)".to_string());
            } else {
                lines.push("## Definitions".to_string());
                for s in &defs {
                    lines.push(format!(
                        "- {kind} {name} ({lang}) — {file}:{line}",
                        kind = s.kind.as_str(),
                        name = s.name,
                        lang = s.language,
                        file = s.file_path,
                        line = s.start_line,
                    ));
                }
            }
            lines.push(String::new());
            if bm25_hits.is_empty() {
                lines.push("## Other matches (BM25)".to_string());
                lines.push("(none)".to_string());
            } else {
                let header = format!("## Other matches (BM25) — {} hit(s)", bm25_hits.len());
                lines.push(format_results(&header, &bm25_hits, Some(index.symbols())));
            }
            lines.join("\n")
        };

        Ok(json!({
            "content": [{"type": "text", "text": text}]
        }))
    }

    async fn handle_stats(&self, args: Value) -> Result<Value, JsonRpcError> {
        let repo = self.repo_arg(&args);

        let index_arc = self.load_repo(repo).await.map_err(|e| JsonRpcError {
            code: -32000,
            message: e.to_string(),
        })?;
        let index = index_arc.read().await;

        let stats = index.stats();
        let manifest = index.manifest();

        let mut lines: Vec<String> = vec![format!("Index for {repo}"), String::new()];
        lines.push(format!("Files:         {}", stats.indexed_files));
        lines.push(format!("Chunks:        {}", stats.total_chunks));
        if let Some(m) = manifest {
            lines.push(format!("Model:         {}", m.model_name));
            lines.push(format!("Embedding dim: {}", m.embedding_dim));
            lines.push(format!("Format:        v{}", m.format_version));
            lines.push(format!("Text files:    {}", m.include_text_files));
        }

        if !stats.languages.is_empty() {
            lines.push(String::new());
            lines.push("Languages (chunks):".to_string());
            let mut langs: Vec<(&String, &usize)> = stats.languages.iter().collect();
            langs.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
            let width = langs.iter().map(|(l, _)| l.len()).max().unwrap_or(0);
            for (lang, count) in langs {
                lines.push(format!("  {lang:<width$}  {count}"));
            }
        }

        Ok(json!({
            "content": [{"type": "text", "text": lines.join("\n")}]
        }))
    }

    async fn handle_update(&self, args: Value) -> Result<Value, JsonRpcError> {
        let repo = self.repo_arg(&args);
        if repo.starts_with("https://") || repo.starts_with("http://") {
            return Err(JsonRpcError {
                code: -32000,
                message: "Cannot update a remote git URL — re-run `search` against it to re-clone."
                    .into(),
            });
        }
        let path = Path::new(repo);
        if !path.is_dir() {
            return Err(JsonRpcError {
                code: -32000,
                message: format!("Path is not a directory: {repo}"),
            });
        }
        // Reader model: this process never writes. The repository's coordinator
        // daemon watches and republishes automatically; `update` just ensures a
        // coordinator exists and reloads the latest committed generation.
        let index_arc = self.load_repo(repo).await.map_err(|e| JsonRpcError {
            code: -32000,
            message: e.to_string(),
        })?;
        let chunks = index_arc.read().await.stats().total_chunks;
        let generation = veles_core::persist::current_generation(path)
            .map(|g| g.to_string())
            .unwrap_or_else(|| "none".into());
        Ok(json!({
            "content": [{"type": "text", "text": format!(
                "This workspace is indexed automatically by its Veles coordinator; \
                 manual update is unnecessary. Serving committed generation {generation} \
                 ({chunks} chunks). Edits are picked up within ~1.5s and reloaded on the \
                 next request."
            )}]
        }))
    }

    async fn handle_list_symbols(&self, args: Value) -> Result<Value, JsonRpcError> {
        let repo = self.repo_arg(&args);
        let kind_filter = args["kind"].as_str().map(|s| s.to_ascii_lowercase());
        let lang = string_array(&args, "lang");
        let path_globs = string_array(&args, "path");
        let exclude_globs = string_array(&args, "exclude");
        let limit = args["limit"].as_u64().unwrap_or(200) as usize;

        let index_arc = self.load_repo(repo).await.map_err(|e| JsonRpcError {
            code: -32000,
            message: e.to_string(),
        })?;
        let index = index_arc.read().await;

        // Resolve globs against the index's known file set. None means
        // no glob filter; Some(empty) is impossible since `resolve_path_filter`
        // errors when nothing matches.
        let glob_paths =
            filter::resolve_path_filter(&index, &path_globs, &exclude_globs).map_err(|e| {
                JsonRpcError {
                    code: -32000,
                    message: e.to_string(),
                }
            })?;
        let path_set: Option<std::collections::HashSet<&str>> = glob_paths
            .as_ref()
            .map(|v| v.iter().map(|s| s.as_str()).collect());

        let mut hits: Vec<&Symbol> = index
            .symbols()
            .iter()
            .filter(|s| match &kind_filter {
                Some(k) => s.kind.as_str() == k,
                None => true,
            })
            .filter(|s| lang.is_empty() || lang.iter().any(|l| l == &s.language))
            .filter(|s| match &path_set {
                Some(set) => set.contains(s.file_path.as_str()),
                None => true,
            })
            .collect();
        hits.sort_by(|a, b| {
            a.file_path
                .cmp(&b.file_path)
                .then(a.start_line.cmp(&b.start_line))
        });

        if hits.is_empty() {
            return Ok(json!({
                "content": [{"type": "text", "text": "No symbols matched the given filters."}]
            }));
        }

        let total = hits.len();
        let truncated = total > limit;
        let shown: Vec<&Symbol> = hits.into_iter().take(limit).collect();

        let header = if truncated {
            format!("Symbols ({} shown of {total})", shown.len())
        } else {
            format!("Symbols ({total})")
        };
        let mut text = format_symbols(&header, &shown);
        if truncated {
            text.push_str(&format!(
                "\n\n(Showing first {limit}. Raise `limit` to see more.)"
            ));
        }

        Ok(json!({
            "content": [{"type": "text", "text": text}]
        }))
    }

    async fn handle_files(&self, args: Value) -> Result<Value, JsonRpcError> {
        let repo = self.repo_arg(&args);
        let lang = string_array(&args, "lang");
        let path_globs = string_array(&args, "path");
        let exclude_globs = string_array(&args, "exclude");

        let index_arc = self.load_repo(repo).await.map_err(|e| JsonRpcError {
            code: -32000,
            message: e.to_string(),
        })?;
        let index = index_arc.read().await;

        let glob_paths =
            filter::resolve_path_filter(&index, &path_globs, &exclude_globs).map_err(|e| {
                JsonRpcError {
                    code: -32000,
                    message: e.to_string(),
                }
            })?;

        // Collect distinct file paths + their dominant language tag. A file
        // can technically have chunks with no language (text fallback), so
        // we keep the first non-empty tag seen.
        let mut seen: std::collections::HashMap<&str, Option<&str>> =
            std::collections::HashMap::new();
        for chunk in index.chunks() {
            let entry = seen.entry(chunk.file_path.as_str()).or_insert(None);
            if entry.is_none() {
                *entry = chunk.language.as_deref();
            }
        }

        let allowed: Option<std::collections::HashSet<&str>> = glob_paths
            .as_ref()
            .map(|v| v.iter().map(|s| s.as_str()).collect());

        let mut files: Vec<&str> = seen
            .iter()
            .filter(|(path, _)| match &allowed {
                Some(set) => set.contains(*path),
                None => true,
            })
            .filter(|(_, lang_opt)| {
                if lang.is_empty() {
                    return true;
                }
                match lang_opt {
                    Some(l) => lang.iter().any(|wanted| wanted == l),
                    None => false,
                }
            })
            .map(|(p, _)| *p)
            .collect();
        files.sort();

        if files.is_empty() {
            return Ok(json!({
                "content": [{"type": "text", "text": "No files matched the given filters."}]
            }));
        }

        Ok(json!({
            "content": [{"type": "text", "text": files.join("\n")}]
        }))
    }

    async fn handle_scope_at(&self, args: Value) -> Result<Value, JsonRpcError> {
        let file_path = args["file_path"].as_str().ok_or_else(|| JsonRpcError {
            code: -32602,
            message: "Missing 'file_path' parameter".into(),
        })?;
        let line = args["line"].as_u64().ok_or_else(|| JsonRpcError {
            code: -32602,
            message: "Missing 'line' parameter".into(),
        })? as usize;
        let repo = self.repo_arg(&args);

        let index_arc = self.load_repo(repo).await.map_err(|e| JsonRpcError {
            code: -32000,
            message: e.to_string(),
        })?;
        let index = index_arc.read().await;

        // Innermost = symbol with the smallest range that still contains `line`.
        // Ties broken by the later start_line (more specific). Both `start_line`
        // and `end_line` are 1-indexed and inclusive.
        let innermost = index
            .symbols()
            .iter()
            .filter(|s| s.file_path == file_path)
            .filter(|s| s.start_line <= line && line <= s.end_line)
            .min_by(|a, b| {
                let a_span = a.end_line.saturating_sub(a.start_line);
                let b_span = b.end_line.saturating_sub(b.start_line);
                a_span.cmp(&b_span).then(b.start_line.cmp(&a.start_line))
            });

        let text = match innermost {
            Some(s) => format!(
                "{kind} {name} ({lang}) — {file}:{start}-{end}\n  query line {line} is inside this scope.",
                kind = s.kind.as_str(),
                name = s.name,
                lang = s.language,
                file = s.file_path,
                start = s.start_line,
                end = s.end_line,
            ),
            None => format!(
                "No tree-sitter symbol contains {file_path}:{line}. Either the file is in an unsupported language, the line is module-level prelude before the first definition, or the path is not in the index."
            ),
        };

        Ok(json!({
            "content": [{"type": "text", "text": text}]
        }))
    }

    async fn handle_read(&self, args: Value) -> Result<Value, JsonRpcError> {
        const MAX_LINES_PER_CALL: usize = 500;

        let file_path = args["file_path"].as_str().ok_or_else(|| JsonRpcError {
            code: -32602,
            message: "Missing 'file_path' parameter".into(),
        })?;
        let start_line = args["start_line"].as_u64().ok_or_else(|| JsonRpcError {
            code: -32602,
            message: "Missing 'start_line' parameter".into(),
        })? as usize;
        let end_line = args["end_line"].as_u64().ok_or_else(|| JsonRpcError {
            code: -32602,
            message: "Missing 'end_line' parameter".into(),
        })? as usize;
        let repo = self.repo_arg(&args);

        if start_line == 0 {
            return Err(JsonRpcError {
                code: -32602,
                message: "start_line must be >= 1 (1-indexed).".into(),
            });
        }
        if end_line < start_line {
            return Err(JsonRpcError {
                code: -32602,
                message: format!("end_line ({end_line}) must be >= start_line ({start_line})."),
            });
        }
        if repo.starts_with("https://") || repo.starts_with("http://") {
            return Err(JsonRpcError {
                code: -32000,
                message: "`read` is not supported for git URLs — clone locally and pass the path."
                    .into(),
            });
        }

        // Reject any path that could escape the repo. We check the raw
        // string before joining: absolute paths, parent traversal, and
        // backslash separators (Windows-style) are all rejected.
        let rejected = file_path.starts_with('/')
            || file_path.starts_with('\\')
            || file_path.contains("..")
            || file_path.contains('\0');
        if rejected {
            return Err(JsonRpcError {
                code: -32602,
                message: format!(
                    "Refusing unsafe file_path {file_path:?} — must be relative, no '..', no leading '/'."
                ),
            });
        }

        let repo_path = Path::new(repo);
        if !repo_path.is_dir() {
            return Err(JsonRpcError {
                code: -32000,
                message: format!("Repo path is not a directory: {repo}"),
            });
        }
        let abs = repo_path.join(file_path);

        // Cap the range before reading so a 5000-line request doesn't
        // pull the whole file into memory.
        let effective_end = end_line.min(start_line + MAX_LINES_PER_CALL - 1);
        let truncated = effective_end < end_line;

        let raw = std::fs::read_to_string(&abs).map_err(|e| JsonRpcError {
            code: -32000,
            message: format!("read {}: {e}", abs.display()),
        })?;
        let lines: Vec<&str> = raw.lines().collect();
        let total = lines.len();
        if start_line > total {
            return Err(JsonRpcError {
                code: -32602,
                message: format!(
                    "start_line {start_line} is past end of file (total lines: {total})."
                ),
            });
        }
        let end_clamped = effective_end.min(total);
        let slice = &lines[start_line - 1..end_clamped];

        let body = slice
            .iter()
            .enumerate()
            .map(|(i, ln)| format!("{:>5}  {}", start_line + i, ln))
            .collect::<Vec<_>>()
            .join("\n");

        let mut header_parts = vec![format!("{file_path}:{start_line}-{end_clamped}")];
        if truncated {
            header_parts.push(format!(
                "(capped at {MAX_LINES_PER_CALL} lines; requested up to {end_line})"
            ));
        }
        let text = format!("{}\n```\n{body}\n```", header_parts.join("  "));

        Ok(json!({
            "content": [{"type": "text", "text": text}]
        }))
    }

    async fn handle_status(&self, args: Value) -> Result<Value, JsonRpcError> {
        let repo = self.repo_arg(&args);
        if repo.starts_with("https://") || repo.starts_with("http://") {
            return Err(JsonRpcError {
                code: -32000,
                message: "`status` is not supported for git URLs — they don't have a persisted on-disk index to compare against."
                    .into(),
            });
        }
        let repo_path = Path::new(repo);
        if !repo_path.is_dir() {
            return Err(JsonRpcError {
                code: -32000,
                message: format!("Repo path is not a directory: {repo}"),
            });
        }

        if !veles_core::persist::index_exists(repo_path) {
            return Ok(json!({
                "content": [{"type": "text", "text": format!("No index found at {}/.veles. Run `search` once to create it.", repo_path.display())}]
            }));
        }

        let manifest = veles_core::persist::load_manifest(repo_path).map_err(|e| JsonRpcError {
            code: -32000,
            message: format!("load manifest: {e}"),
        })?;

        let exts = veles_core::walker::filter_extensions(None, manifest.include_text_files);
        // Shared classification (§3.3) — same code path as
        // VelesIndex::update_from_path, so `status` and `update` are
        // guaranteed to agree on counts.
        let state = veles_core::persist::classify_disk(repo_path, &manifest, &exts);

        let added = state.count_added();
        let modified = state.count_modified();
        let mtime_only = state.count_mtime_only();
        let removed = state.count_removed();

        let mut lines: Vec<String> = vec![
            format!("Index at {}/.veles", repo_path.display()),
            format!("  veles version    : {}", manifest.veles_version),
            format!("  format version   : {}", manifest.format_version),
            format!("  model            : {}", manifest.model_name),
            format!("  embedding dim    : {}", manifest.embedding_dim),
            format!("  text files       : {}", manifest.include_text_files),
            format!("  files in manifest: {}", manifest.files.len()),
            format!("  total chunks     : {}", manifest.total_chunks),
            String::new(),
            "On-disk diff:".to_string(),
            format!("  files seen now   : {}", state.seen_now()),
            format!("  added            : {added}"),
            format!("  modified         : {modified}"),
            format!("  removed          : {removed}"),
            format!("  mtime-only       : {mtime_only}"),
        ];
        if added + modified + removed + mtime_only == 0 {
            lines.push(String::new());
            lines.push("Up to date.".to_string());
        } else if added + modified + removed == 0 {
            lines.push(String::new());
            lines.push(format!(
                "{mtime_only} file(s) had mtime drift but unchanged content. \
                 Run `update` (repo={repo}) to refresh fingerprints (no re-embed)."
            ));
        } else {
            lines.push(String::new());
            lines.push(format!("Run `update` (repo={repo}) to refresh."));
        }

        Ok(json!({
            "content": [{"type": "text", "text": lines.join("\n")}]
        }))
    }

    async fn handle_find_related(&self, args: Value) -> Result<Value, JsonRpcError> {
        let file_path = args["file_path"].as_str().ok_or_else(|| JsonRpcError {
            code: -32602,
            message: "Missing 'file_path' parameter".into(),
        })?;

        let line = args["line"].as_u64().ok_or_else(|| JsonRpcError {
            code: -32602,
            message: "Missing 'line' parameter".into(),
        })? as usize;

        let repo = self.repo_arg(&args);
        let top_k = args["top_k"].as_u64().unwrap_or(5) as usize;
        let format = args["format"].as_str().unwrap_or("default");
        let lang = string_array(&args, "lang");
        let path_globs = string_array(&args, "path");
        let exclude_globs = string_array(&args, "exclude");

        let index_arc = self.load_repo(repo).await.map_err(|e| JsonRpcError {
            code: -32000,
            message: e.to_string(),
        })?;
        let index = index_arc.read().await;

        let chunk = index
            .resolve_chunk(file_path, line)
            .ok_or_else(|| JsonRpcError {
                code: -32000,
                message: format!("No chunk found at {file_path}:{line}"),
            })?
            .clone();

        let glob_paths =
            filter::resolve_path_filter(&index, &path_globs, &exclude_globs).map_err(|e| {
                JsonRpcError {
                    code: -32000,
                    message: e.to_string(),
                }
            })?;
        let lang_slice: Option<&[String]> = if lang.is_empty() { None } else { Some(&lang) };
        let path_slice: Option<&[String]> = glob_paths.as_deref();

        let results = index.find_related(&chunk, top_k, lang_slice, path_slice);

        if results.is_empty() {
            return Ok(json!({
                "content": [{"type": "text", "text": format!("No related chunks found for {file_path}:{line}")}]
            }));
        }

        let header = format!("Chunks related to {file_path}:{line}");
        let text = render_results(format, &header, &results, Some(index.symbols()));

        Ok(json!({
            "content": [{"type": "text", "text": text}]
        }))
    }
}

/// `[related]` section of `<workspace>/.veles/config.toml`.
#[derive(Debug, Default, Deserialize)]
struct WorkspaceConfig {
    #[serde(default)]
    related: RelatedConfig,
}

#[derive(Debug, Default, Deserialize)]
struct RelatedConfig {
    #[serde(default)]
    repos: Vec<String>,
}

/// mtime of `<workspace>/.veles/config.toml`, or `None` if it doesn't exist.
/// Used to detect read-set edits without re-parsing the file every request.
fn related_config_mtime(workspace: &str) -> Option<std::time::SystemTime> {
    let cfg_path = veles_core::persist::index_dir_for(Path::new(workspace)).join("config.toml");
    std::fs::metadata(&cfg_path).and_then(|m| m.modified()).ok()
}

/// Load and canonicalize the `[related]` read-set from
/// `<workspace>/.veles/config.toml`. Relative repo paths resolve against the
/// workspace. An absent/unreadable/invalid config, or an unresolvable repo, is
/// skipped (with a warning for malformed input) — never fatal.
pub(crate) fn load_related_repos(workspace: &str) -> Vec<String> {
    let ws = Path::new(workspace);
    let cfg_path = veles_core::persist::index_dir_for(ws).join("config.toml");
    let Ok(text) = std::fs::read_to_string(&cfg_path) else {
        return Vec::new();
    };
    let cfg: WorkspaceConfig = match toml::from_str(&text) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("veles: ignoring {} ({e})", cfg_path.display());
            return Vec::new();
        }
    };
    let mut out = Vec::new();
    for r in cfg.related.repos {
        let p = if Path::new(&r).is_absolute() {
            PathBuf::from(&r)
        } else {
            ws.join(&r)
        };
        match std::fs::canonicalize(&p) {
            Ok(c) => {
                let key = c.to_string_lossy().into_owned();
                if key != workspace && !out.contains(&key) {
                    out.push(key);
                }
            }
            Err(e) => eprintln!("veles: related repo {r:?} unresolved ({e})"),
        }
    }
    out
}

/// Append `repo_path` to the `[related].repos` array of
/// `<workspace>/.veles/config.toml`, preserving the file's comments and layout.
///
/// Resolves `repo_path` (absolute, or relative to `workspace`), validates it is
/// a directory distinct from the workspace, and dedupes by canonical path.
/// Idempotent: an already-listed repo is a no-op success. This is the single
/// persistence path shared by the dashboard's "add repo" button and the
/// `veles add` CLI; because the server re-reads the config when it changes, the
/// addition is live. Returns a human-readable status message.
pub fn persist_related_repo(workspace: &str, repo_path: &str) -> Result<String, String> {
    let repo_path = repo_path.trim();
    if repo_path.is_empty() {
        return Err("enter a repository path".into());
    }
    let ws = Path::new(workspace);
    let candidate = if Path::new(repo_path).is_absolute() {
        PathBuf::from(repo_path)
    } else {
        ws.join(repo_path)
    };
    let canonical = std::fs::canonicalize(&candidate)
        .map_err(|e| format!("cannot resolve {repo_path:?}: {e}"))?;
    if !canonical.is_dir() {
        return Err(format!("{} is not a directory", canonical.display()));
    }
    let canonical_str = canonical.to_string_lossy().into_owned();
    if canonical_str == workspace {
        return Err("that is the current workspace, not a related repo".into());
    }

    let cfg_dir = veles_core::persist::index_dir_for(ws);
    std::fs::create_dir_all(&cfg_dir)
        .map_err(|e| format!("cannot create {}: {e}", cfg_dir.display()))?;
    let cfg_path = cfg_dir.join("config.toml");
    let text = std::fs::read_to_string(&cfg_path).unwrap_or_default();
    let mut doc = text
        .parse::<toml_edit::DocumentMut>()
        .map_err(|e| format!("{} is malformed: {e}", cfg_path.display()))?;

    let related = doc
        .entry("related")
        .or_insert(toml_edit::Item::Table(toml_edit::Table::new()));
    let related_tbl = related
        .as_table_mut()
        .ok_or("`related` in config.toml is not a table")?;
    let repos_item =
        related_tbl
            .entry("repos")
            .or_insert(toml_edit::Item::Value(toml_edit::Value::Array(
                toml_edit::Array::new(),
            )));
    let arr = repos_item
        .as_array_mut()
        .ok_or("`related.repos` in config.toml is not an array")?;

    // Dedupe by canonical path, resolving existing entries the same way the
    // loader (`load_related_repos`) does so relative/absolute forms collapse.
    for v in arr.iter() {
        if let Some(s) = v.as_str() {
            let existing = if Path::new(s).is_absolute() {
                PathBuf::from(s)
            } else {
                ws.join(s)
            };
            if std::fs::canonicalize(&existing)
                .ok()
                .map(|c| c.to_string_lossy().into_owned())
                .as_deref()
                == Some(canonical_str.as_str())
            {
                return Ok(format!("{canonical_str} is already in the read-set"));
            }
        }
    }
    arr.push(canonical_str.as_str());

    std::fs::write(&cfg_path, doc.to_string())
        .map_err(|e| format!("cannot write {}: {e}", cfg_path.display()))?;

    Ok(format!(
        "added {canonical_str} to the read-set — it will be indexed and searchable shortly"
    ))
}

/// Spawn a detached `veles coordinator <repo>` subprocess. It outlives the
/// caller (its own process group), logs to `<index-root>/.veles/coordinator.log`
/// (the shadow for a distilled folder, so a non-owned source dir never gets a
/// stray `.veles/`), and stands down if another coordinator already owns the
/// repo. Shared by the MCP reader's lazy spawn and the `veles add` CLI.
pub fn spawn_coordinator_detached(
    repo_key: &str,
    include_text_files: bool,
    dashboard: (bool, u16, bool),
) {
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("veles: cannot locate veles binary to spawn coordinator: {e}");
            return;
        }
    };
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("coordinator").arg(repo_key);
    if include_text_files {
        cmd.arg("--include-text-files");
    }
    // Translate the dashboard preference into the coordinator's flag vocabulary
    // (dashboard + auto-open are on by default in a `--features dashboard`
    // coordinator, so we only pass the negations and an explicit port).
    let (dash, port, open) = dashboard;
    if dash {
        cmd.arg("--dashboard");
        if port != 0 {
            cmd.arg("--dashboard-port").arg(port.to_string());
        }
        if !open {
            cmd.arg("--no-dashboard-open");
        }
    } else {
        cmd.arg("--no-dashboard");
    }
    cmd.stdin(std::process::Stdio::null());
    let idx_root = veles_core::ingest::index_root(Path::new(repo_key));
    let log = veles_core::persist::index_dir_for(&idx_root).join("coordinator.log");
    if let Some(dir) = log.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log)
    {
        Ok(f) => match f.try_clone() {
            Ok(err) => {
                cmd.stdout(std::process::Stdio::from(f));
                cmd.stderr(std::process::Stdio::from(err));
            }
            Err(_) => {
                cmd.stdout(std::process::Stdio::from(f));
                cmd.stderr(std::process::Stdio::null());
            }
        },
        Err(_) => {
            cmd.stdout(std::process::Stdio::null());
            cmd.stderr(std::process::Stdio::null());
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    match cmd.spawn() {
        Ok(_) => eprintln!("veles: spawned coordinator for {repo_key}"),
        Err(e) => eprintln!("veles: failed to spawn coordinator for {repo_key}: {e}"),
    }
}

/// Short label for a repo path (its final component), used to qualify hit
/// paths when searching a multi-repo read-set.
fn repo_display(repo: &str) -> String {
    Path::new(repo)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| repo.to_string())
}

/// Pull a `Vec<String>` from a JSON arg that's either an array of strings or absent.
/// A single string value is also accepted and wrapped in a one-element vec, so
/// callers that send `"lang": "rust"` instead of `"lang": ["rust"]` still work.
fn string_array(args: &Value, key: &str) -> Vec<String> {
    match args.get(key) {
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect(),
        Some(Value::String(s)) => vec![s.clone()],
        _ => Vec::new(),
    }
}

/// Format symbol hits as `kind name (lang) — file:line` lines under a header.
fn format_symbols(header: &str, symbols: &[&Symbol]) -> String {
    let mut lines: Vec<String> = vec![header.to_string(), String::new()];
    for s in symbols {
        lines.push(format!(
            "- {kind} {name} ({lang}) — {file}:{line}",
            kind = s.kind.as_str(),
            name = s.name,
            lang = s.language,
            file = s.file_path,
            line = s.start_line,
        ));
    }
    lines.join("\n")
}

/// Render results for an MCP/JSON caller through the **shared canonical
/// renderer** (`veles_core::format`) — the single point where the MCP surface
/// maps onto the exact same formatter the CLI uses, so the two vocabularies
/// can never drift. Accepts every canonical format name + alias
/// (`pretty`/`default`, `compact`, `ripgrep`, `locations`, `paths`/
/// `unique_paths`, `json`, `jsonl`); an unknown name falls back to `pretty`.
fn render_results(
    format_str: &str,
    header: &str,
    results: &[veles_core::types::SearchResult],
    symbols: Option<&[veles_core::symbols::Symbol]>,
) -> String {
    let fmt = format_str
        .parse::<veles_core::format::OutputFormat>()
        .unwrap_or(veles_core::format::OutputFormat::Pretty);
    veles_core::format::render(fmt, header, results, symbols)
}

/// Pretty-only convenience used by the `refs` handler's BM25 section, which
/// composes several rendered fragments by hand.
fn format_results(
    header: &str,
    results: &[veles_core::types::SearchResult],
    symbols: Option<&[veles_core::symbols::Symbol]>,
) -> String {
    veles_core::format::render(
        veles_core::format::OutputFormat::Pretty,
        header,
        results,
        symbols,
    )
}

#[cfg(test)]
mod protocol_tests {
    use super::*;

    #[tokio::test]
    async fn initialized_notification_has_no_response() {
        let model = veles_core::model::load_model(None).expect("test model");
        let server = McpServer::new(model);
        let response = server
            .handle_request(JsonRpcRequest {
                jsonrpc: "2.0".into(),
                id: None,
                method: "notifications/initialized".into(),
                params: None,
            })
            .await;
        assert!(response.is_none());
    }

    /// Reader model: the MCP serves an already-committed generation and
    /// registers a reader lease, without writing the index itself. (The
    /// coordinator daemon is exercised end-to-end in the integration tests;
    /// here we pre-publish a generation to stand in for it.)
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn reader_serves_committed_index_and_holds_a_lease() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("notes.md"), "# searchable workspace note\n").unwrap();
        let key = dir.path().to_string_lossy().into_owned();

        // Stand in for a coordinator: build + publish one generation.
        let model = veles_core::model::load_model(None).expect("test model");
        let cache = veles_core::cache::IndexCache::new(model);
        let built = cache.get_or_load(&key, true).await.expect("build");
        built.write().await.save(dir.path()).expect("publish");
        assert!(veles_core::persist::current_generation(dir.path()).is_some());

        // A reader server reads it and never writes.
        let model = veles_core::model::load_model(None).expect("test model");
        let server = McpServer::new(model)
            .with_default_repo(key.clone())
            .with_include_text_files(true);
        let index = server.load_repo(&key).await.expect("read committed index");
        assert!(
            index
                .read()
                .await
                .chunks()
                .iter()
                .any(|chunk| chunk.file_path == "notes.md")
        );

        // The reader registered a lease so the coordinator knows it is needed.
        assert_eq!(veles_core::lease::count_fresh(dir.path()), 1);
    }

    #[test]
    fn read_set_loads_related_repos_from_config() {
        let ws = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        // No config -> read-set is just the workspace.
        assert!(super::load_related_repos(ws.path().to_str().unwrap()).is_empty());

        // Declare the sibling repo as related (absolute path).
        std::fs::create_dir_all(ws.path().join(".veles")).unwrap();
        std::fs::write(
            ws.path().join(".veles").join("config.toml"),
            format!("[related]\nrepos = [\"{}\"]\n", other.path().display()),
        )
        .unwrap();

        let related = super::load_related_repos(ws.path().to_str().unwrap());
        let expect = std::fs::canonicalize(other.path())
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert_eq!(related, vec![expect]);
    }

    #[test]
    fn repo_display_is_the_final_path_component() {
        assert_eq!(
            super::repo_display("/home/me/projects/agent-notes"),
            "agent-notes"
        );
    }
}
