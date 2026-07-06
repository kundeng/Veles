//! Source chunker — splits files into indexable units.
//!
//! Two regimes, chosen by language:
//!
//! - **Code / structured** (`rust`, `python`, `json`, …) — line windows
//!   (`MAX_LINES` with `OVERLAP_LINES`), because a function or block is the
//!   natural unit and line numbers matter for navigation. A per-chunk
//!   character cap ([`CODE_HARD_CAP_CHARS`]) is a safety net that force-splits
//!   pathological giant lines (minified JS, embedded blobs) so one line can
//!   never become a multi-megabyte chunk.
//! - **Prose** (`text`, `markdown`, `rst`, `quarto`, `rmarkdown`, unknown) —
//!   a **character budget** ([`PROSE_TARGET_CHARS`] with [`PROSE_OVERLAP_CHARS`]
//!   overlap), breaking on line boundaries near the target. Line-count windows
//!   are wrong for prose: a transcript or a Markdown doc can hold a whole
//!   section in a handful of very long lines, so 50-line windows returned the
//!   *entire document* as one chunk. A char budget keeps prose chunks the size
//!   embedding/rerank models actually want.
//!
//! Defaults follow mainstream RAG practice: ~250–300 tokens per chunk
//! (~1000–1200 characters) with ~15% overlap. See `docs/guides/chunking.md`.

use crate::types::Chunk;

/// Maximum number of lines per code/structured chunk.
const MAX_LINES: usize = 50;
/// Overlapping lines between consecutive code/structured chunks.
const OVERLAP_LINES: usize = 5;

/// Target characters per **prose** chunk (~300 tokens). A sensible mainstream
/// default; safely under bge-small's 512-token (~2000-char) context.
const PROSE_TARGET_CHARS: usize = 1200;
/// Character overlap between consecutive prose chunks (~15% of the target).
const PROSE_OVERLAP_CHARS: usize = 200;
/// Hard per-chunk character cap for the **code/structured** path. Only trips on
/// pathological long lines; normal 50-line code chunks are well under it.
const CODE_HARD_CAP_CHARS: usize = 6000;

/// Languages chunked as prose (character budget) rather than line windows.
///
/// `None` (unrecognised extension) is treated as prose so its chunks stay
/// bounded. Quarto (`.qmd`) and R Markdown (`.rmd`) are Markdown supersets and
/// belong here.
pub fn is_prose_language(language: Option<&str>) -> bool {
    matches!(
        language,
        None | Some("text")
            | Some("markdown")
            | Some("rst")
            | Some("quarto")
            | Some("rmarkdown")
            | Some("srt")
            | Some("vtt")
    )
}

/// Split pre-read source text into chunks, routing by language.
pub fn chunk_source(source: &str, file_path: &str, language: Option<&str>) -> Vec<Chunk> {
    if source.trim().is_empty() {
        return Vec::new();
    }
    if is_prose_language(language) {
        chunk_prose(
            source,
            file_path,
            language,
            PROSE_TARGET_CHARS,
            PROSE_OVERLAP_CHARS,
        )
    } else {
        let chunks = chunk_lines_default(source, file_path, language);
        split_oversized(chunks, CODE_HARD_CAP_CHARS, PROSE_OVERLAP_CHARS)
    }
}

/// Split source by line count with overlap (code/structured regime).
pub fn chunk_lines(
    source: &str,
    file_path: &str,
    language: Option<&str>,
    max_lines: usize,
    overlap_lines: usize,
) -> Vec<Chunk> {
    let lines: Vec<&str> = source.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    let mut start = 0;

    while start < lines.len() {
        let end = std::cmp::min(start + max_lines, lines.len());
        let content = lines[start..end].join("\n");

        if !content.trim().is_empty() {
            chunks.push(Chunk {
                content,
                file_path: file_path.to_string(),
                start_line: start + 1, // 1-indexed
                end_line: end,         // inclusive
                language: language.map(|l| l.to_string()),
            });
        }

        if end < lines.len() {
            start = end - overlap_lines;
        } else {
            break;
        }
    }

    chunks
}

/// Convenience: line chunking with default parameters.
pub fn chunk_lines_default(source: &str, file_path: &str, language: Option<&str>) -> Vec<Chunk> {
    chunk_lines(source, file_path, language, MAX_LINES, OVERLAP_LINES)
}

/// Split prose by a character budget, preferring line boundaries.
///
/// Greedily fills a buffer of whole lines until the next line would exceed
/// `target_chars`, emits it, then seeds the following chunk with a trailing
/// overlap (~`overlap_chars`) so context spans boundaries. A single line longer
/// than the target is hard-split by characters on UTF-8 boundaries.
pub fn chunk_prose(
    source: &str,
    file_path: &str,
    language: Option<&str>,
    target_chars: usize,
    overlap_chars: usize,
) -> Vec<Chunk> {
    let lines: Vec<&str> = source.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let mut chunks: Vec<Chunk> = Vec::new();
    // (1-indexed line number, text) for the lines in the current chunk.
    let mut buf: Vec<(usize, &str)> = Vec::new();
    let mut buf_chars = 0usize;

    for (i, &line) in lines.iter().enumerate() {
        let ln = i + 1;
        let lc = line.chars().count();

        // A single line larger than the target can't fit any chunk: flush what
        // we have, then hard-split the line into character windows.
        if lc > target_chars {
            if let Some(ch) = emit_prose_chunk(&buf, file_path, language) {
                chunks.push(ch);
            }
            buf.clear();
            buf_chars = 0;
            for piece in split_by_chars(line, target_chars, overlap_chars) {
                if piece.trim().is_empty() {
                    continue;
                }
                chunks.push(Chunk {
                    content: piece,
                    file_path: file_path.to_string(),
                    start_line: ln,
                    end_line: ln,
                    language: language.map(|l| l.to_string()),
                });
            }
            continue;
        }

        // Adding this line would overflow the target: emit and seed overlap.
        if !buf.is_empty() && buf_chars + lc + 1 > target_chars {
            if let Some(ch) = emit_prose_chunk(&buf, file_path, language) {
                chunks.push(ch);
            }
            buf = overlap_tail(&buf, overlap_chars);
            buf_chars = buf.iter().map(|(_, t)| t.chars().count() + 1).sum();
        }

        buf.push((ln, line));
        buf_chars += lc + 1;
    }

    if let Some(ch) = emit_prose_chunk(&buf, file_path, language) {
        chunks.push(ch);
    }
    chunks
}

/// Build a chunk from buffered prose lines, or `None` if they are blank.
fn emit_prose_chunk(buf: &[(usize, &str)], file_path: &str, language: Option<&str>) -> Option<Chunk> {
    if buf.is_empty() {
        return None;
    }
    let content = buf
        .iter()
        .map(|(_, t)| *t)
        .collect::<Vec<_>>()
        .join("\n");
    if content.trim().is_empty() {
        return None;
    }
    Some(Chunk {
        content,
        file_path: file_path.to_string(),
        start_line: buf[0].0,
        end_line: buf[buf.len() - 1].0,
        language: language.map(|l| l.to_string()),
    })
}

/// Trailing lines of a just-emitted chunk to carry into the next one, up to
/// ~`overlap_chars` (always at least the final line).
fn overlap_tail<'a>(buf: &[(usize, &'a str)], overlap_chars: usize) -> Vec<(usize, &'a str)> {
    let mut tail: Vec<(usize, &'a str)> = Vec::new();
    let mut count = 0usize;
    for &(ln, t) in buf.iter().rev() {
        let tc = t.chars().count() + 1;
        if count + tc > overlap_chars && !tail.is_empty() {
            break;
        }
        count += tc;
        tail.push((ln, t));
    }
    tail.reverse();
    tail
}

/// Split a string into overlapping character windows on UTF-8 boundaries.
fn split_by_chars(s: &str, target: usize, overlap: usize) -> Vec<String> {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= target {
        return vec![s.to_string()];
    }
    let step = target.saturating_sub(overlap).max(1);
    let mut out = Vec::new();
    let mut start = 0;
    while start < chars.len() {
        let end = (start + target).min(chars.len());
        out.push(chars[start..end].iter().collect::<String>());
        if end == chars.len() {
            break;
        }
        start += step;
    }
    out
}

/// Force-split any chunk whose content exceeds `cap` characters (code path
/// safety net for pathological long lines).
fn split_oversized(chunks: Vec<Chunk>, cap: usize, overlap: usize) -> Vec<Chunk> {
    let mut out = Vec::with_capacity(chunks.len());
    for ch in chunks {
        if ch.content.chars().count() <= cap {
            out.push(ch);
            continue;
        }
        for piece in split_by_chars(&ch.content, cap, overlap) {
            if piece.trim().is_empty() {
                continue;
            }
            out.push(Chunk {
                content: piece,
                file_path: ch.file_path.clone(),
                start_line: ch.start_line,
                end_line: ch.end_line,
                language: ch.language.clone(),
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty_source() {
        let chunks = chunk_source("", "test.py", Some("python"));
        assert!(chunks.is_empty());
    }

    #[test]
    fn test_whitespace_only() {
        let chunks = chunk_source("   \n  \n  ", "test.py", Some("python"));
        assert!(chunks.is_empty());
    }

    #[test]
    fn test_short_file() {
        let source = "fn main() {\n    println!(\"hello\");\n}\n";
        let chunks = chunk_source(source, "main.rs", Some("rust"));
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].start_line, 1);
        assert_eq!(chunks[0].end_line, 3);
    }

    #[test]
    fn test_long_file_splits() {
        let source: String = (0..120).map(|i| format!("line {i}\n")).collect();
        let chunks = chunk_lines_default(&source, "big.rs", Some("rust"));
        assert!(chunks.len() > 1);
        // Chunks should have overlap
        assert!(chunks[0].end_line > chunks[1].start_line);
    }

    #[test]
    fn prose_splits_by_char_budget_not_lines() {
        // 10 lines, each ~400 chars → 4000 chars total. Line windows (50 lines)
        // would make ONE chunk; the char budget must make several.
        let line = "word ".repeat(80); // ~400 chars
        let source = std::iter::repeat(line.trim())
            .take(10)
            .collect::<Vec<_>>()
            .join("\n");
        let chunks = chunk_source(&source, "notes.md", Some("markdown"));
        assert!(
            chunks.len() > 1,
            "expected multiple prose chunks, got {}",
            chunks.len()
        );
        for c in &chunks {
            assert!(
                c.content.chars().count() <= PROSE_TARGET_CHARS + 10,
                "chunk exceeded budget: {} chars",
                c.content.chars().count()
            );
        }
    }

    #[test]
    fn prose_giant_single_line_is_hard_split() {
        // One 10k-char line (a transcript on a single line) must not become one
        // giant chunk.
        let source = "x".repeat(10_000);
        let chunks = chunk_source(&source, "transcript.txt", Some("text"));
        assert!(chunks.len() > 1);
        for c in &chunks {
            assert!(c.content.chars().count() <= PROSE_TARGET_CHARS);
        }
    }

    #[test]
    fn prose_chunks_overlap() {
        let src: String = (0..60).map(|i| format!("sentence number {i} here\n")).collect();
        let chunks = chunk_source(&src, "doc.md", Some("markdown"));
        assert!(chunks.len() > 1);
        // Consecutive chunks share at least one line (start of #2 <= end of #1).
        assert!(chunks[1].start_line <= chunks[0].end_line);
    }

    #[test]
    fn code_path_unchanged_for_normal_files() {
        let source: String = (0..120).map(|i| format!("let x{i} = {i};\n")).collect();
        let chunks = chunk_source(&source, "a.rs", Some("rust"));
        // Still line-windowed (multiple 50-line chunks), not char-budgeted.
        assert!(chunks.len() > 1);
        assert_eq!(chunks[0].start_line, 1);
    }

    #[test]
    fn quarto_and_rmarkdown_are_prose() {
        assert!(is_prose_language(Some("quarto")));
        assert!(is_prose_language(Some("rmarkdown")));
        assert!(is_prose_language(Some("markdown")));
        assert!(is_prose_language(Some("srt")));
        assert!(is_prose_language(Some("vtt")));
        assert!(is_prose_language(None));
        assert!(!is_prose_language(Some("rust")));
    }
}
