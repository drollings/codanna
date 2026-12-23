//! Source excerpts and call sites for served rows.
//!
//! The one home for reading live bytes into renderable evidence: a row's
//! own body (`source_snippet`) and the places that call it (`call_sites`).
//! Everything here reads the working tree at answer time, so a served
//! excerpt is what the file says now, never what the index remembered.
//!
//! Two rules keep the output honest: a snippet is only produced when the
//! symbol's own name is visible in the bytes we serve (drifted ranges fall
//! back to a name-anchored window, and a row whose name is nowhere in the
//! file gets no snippet at all), and every truncation is reported through
//! a flag the renderer labels rather than a silent cut.
//!
//! A body longer than the cap serves the part that answers the question:
//! the declaration, then the window grounding the most query terms, with
//! the elided span marked in place. A body with no query term anywhere
//! serves its head, which is what a reader would open anyway.

use std::path::Path;

use crate::indexing::IndexFacade;
use crate::query::{GroundedHit, live_bytes_for, word_grounded_atoms};
use crate::types::Range;

/// One verified excerpt of a symbol's own source.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceSnippet {
    /// Dedented source text, newline separated; elided spans carry a
    /// comment marker line in place.
    pub text: String,
    /// 1-based first line in the live file.
    pub start_line: u32,
    /// 1-based last line in the live file.
    pub end_line: u32,
    /// Live line spans actually served, in order; more than one span means
    /// the middle of the body was elided.
    pub spans: Vec<(u32, u32)>,
    /// Lines the symbol spans in the live file, before the cap.
    pub total_lines: u32,
    /// More lines existed than the cap allowed.
    pub truncated: bool,
    /// The indexed range no longer framed the symbol; the window was
    /// re-anchored on the name found in live bytes.
    pub reanchored: bool,
    /// The served window was chosen by query-term coverage rather than by
    /// position: the reader is looking at the part that answers, not at
    /// the top of a long body.
    pub focused: bool,
}

/// One place that calls a symbol, with the calling line's text.
#[derive(Debug, Clone, PartialEq)]
pub struct CallSite {
    /// Workspace-relative file of the caller.
    pub file: String,
    /// Caller symbol name.
    pub symbol: String,
    /// 1-based line of the call in the caller's file.
    pub line: u32,
    /// Trimmed source of that line; empty when live bytes are missing.
    pub text: String,
}

/// Declaration keywords that anchor a name search in live bytes.
const DECLARATION_MARKERS: &[&str] = &[
    "fn ",
    "struct ",
    "enum ",
    "trait ",
    "impl ",
    "const ",
    "static ",
    "type ",
    "class ",
    "interface ",
    "def ",
    "function ",
    "module ",
    "macro_rules! ",
    "let ",
    "var ",
    "val ",
    "func ",
    "sub ",
    "procedure ",
];

/// Fence language for a path; unknown extensions render unlabelled.
#[must_use]
pub fn fence_language(file: &str) -> &'static str {
    match file.rsplit('.').next().unwrap_or_default() {
        "rs" => "rust",
        "py" => "python",
        "ts" | "mts" | "cts" => "typescript",
        "tsx" => "tsx",
        "js" | "mjs" | "cjs" => "javascript",
        "jsx" => "jsx",
        "go" => "go",
        "java" => "java",
        "kt" | "kts" => "kotlin",
        "php" => "php",
        "c" | "h" => "c",
        "cpp" | "hpp" | "cc" | "cxx" | "hxx" => "cpp",
        "cs" => "csharp",
        "swift" => "swift",
        "lua" => "lua",
        "clj" | "cljc" | "cljs" => "clojure",
        "gd" => "gdscript",
        "sh" | "bash" => "bash",
        "md" => "markdown",
        "toml" => "toml",
        "json" => "json",
        _ => "",
    }
}

/// Line-comment prefix for a path; empty when the language has none, in
/// which case the elision marker renders bare.
#[must_use]
fn comment_prefix(file: &str) -> &'static str {
    match fence_language(file) {
        "python" | "bash" | "toml" | "gdscript" => "#",
        "lua" => "--",
        "clojure" => ";",
        "markdown" | "json" | "" => "",
        _ => "//",
    }
}

/// Remove the common leading indentation of non-empty lines.
fn dedent(lines: &[&str]) -> Vec<String> {
    let indent = lines
        .iter()
        .filter(|line| !line.trim().is_empty())
        .map(|line| line.len() - line.trim_start().len())
        .min()
        .unwrap_or(0);
    lines
        .iter()
        .map(|line| {
            if line.len() >= indent {
                line[indent..].to_string()
            } else {
                line.trim_start().to_string()
            }
        })
        .collect()
}

/// Leading whitespace width of one line.
fn indent_of(line: &str) -> usize {
    line.len() - line.trim_start().len()
}

/// Last line of the block a declaration opens, by indentation.
///
/// A body is indented deeper than the line that declares it, so the block
/// ends at the first following line that is not deeper. Two details keep
/// it honest across languages: a signature that spans lines stays open
/// until a line actually opens a body (`{` or `:`), and a sibling
/// declaration at the same indentation ends the block without being
/// included. Blank lines never end a block.
fn block_end(lines: &[&str], anchor: usize) -> usize {
    let base = indent_of(lines[anchor]);
    let opens_body = |line: &str| {
        let trimmed = line.trim_end();
        trimmed.ends_with('{') || trimmed.ends_with(':')
    };
    let mut end = anchor;
    let mut opened = opens_body(lines[anchor]);
    for index in anchor + 1..lines.len() {
        let line = lines[index];
        if line.trim().is_empty() {
            continue;
        }
        if indent_of(line) > base {
            end = index;
            opened |= opens_body(line);
            continue;
        }
        if !opened {
            // Still inside a multi-line signature: the body opens on a
            // later line at this indentation.
            if opens_body(line) {
                end = index;
                opened = true;
                continue;
            }
            break;
        }
        let trimmed = line.trim_start();
        if trimmed.starts_with('}') || trimmed.starts_with(')') || trimmed.starts_with(']') {
            end = index;
        }
        break;
    }
    end
}

/// True when one line reads as `name`'s own declaration rather than a
/// passing mention. A stale index range often frames a neighbour that
/// happens to name the symbol in a comment; the declaration test is what
/// tells the two apart.
fn declares(line: &str, name: &str) -> bool {
    line.contains(name)
        && DECLARATION_MARKERS
            .iter()
            .any(|marker| line.contains(marker))
}

/// True when one line calls `name`: the name immediately followed by an
/// argument list. A comment that merely mentions the symbol is not a call
/// site, and a drifted index points at exactly such lines.
fn calls(line: &str, name: &str) -> bool {
    line.contains(&format!("{name}("))
}

/// First line whose text frames `name` as a declaration; falls back to
/// the first line mentioning the name at all.
fn anchor_line(lines: &[&str], name: &str) -> Option<usize> {
    let mentions: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, line)| line.contains(name))
        .map(|(index, _)| index)
        .collect();
    mentions
        .iter()
        .copied()
        .find(|index| declares(lines[*index], name))
        .or_else(|| mentions.first().copied())
}

/// Lines of a declaration kept ahead of a focused window: the signature
/// is what the reader needs to read the window at all.
const DECLARATION_HEAD_LINES: usize = 5;
/// Body lines scanned for a focus window; longer bodies are searched from
/// the top, which bounds the work on a generated file.
const FOCUS_SCAN_LINES: usize = 2_000;
/// A body at most this many caps long serves from the top: eliding a few
/// lines to reach a window costs more than it saves.
const FOCUS_BODY_FACTOR: usize = 2;

/// Leading lines that frame the declaration: from the anchor through the
/// line that opens the body, capped. A multi-line signature stays open
/// until a line actually opens a body.
fn declaration_head(lines: &[&str], anchor: usize, end: usize) -> usize {
    let opens_body = |line: &str| {
        let trimmed = line.trim_end();
        trimmed.ends_with('{') || trimmed.ends_with(':')
    };
    let mut head = 1;
    while anchor + head < end && head < DECLARATION_HEAD_LINES {
        if opens_body(lines[anchor + head - 1]) {
            break;
        }
        head += 1;
    }
    head
}

/// The `width`-line window in `lines[start..=end]` grounding the most
/// query terms; ties keep the earliest. Returns `(start, end, coverage)`.
fn best_window(
    lines: &[&str],
    start: usize,
    end: usize,
    width: usize,
    terms: &[String],
) -> (usize, usize, usize) {
    let span = end.saturating_sub(start) + 1;
    let width = width.clamp(1, span);
    let last_start = end + 1 - width;
    let mut best = (start, start + width - 1, 0usize);
    for window_start in start..=last_start {
        let window_end = window_start + width - 1;
        let score = word_grounded_atoms(
            terms,
            &GroundedHit {
                id: String::new(),
                name: String::new(),
                content: lines[window_start..=window_end].join("\n"),
                doc: String::new(),
                vector_score: None,
                edge_names: Vec::new(),
            },
        );
        if score > best.2 {
            best = (window_start, window_end, score);
        }
    }
    best
}

/// Read a symbol's own source from live bytes.
///
/// The indexed range frames the excerpt only when it still holds the
/// symbol's declaration; otherwise the window re-anchors on the
/// declaration found in live bytes and ends where its block ends. A body
/// longer than `max_lines` serves its declaration plus the window that
/// grounds the most `focus` terms, with the elided span marked in place;
/// a body with no query term anywhere serves its head. Returns `None`
/// when the file is unreadable or the name is absent, so a row never
/// serves bytes that do not contain what it claims to show.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn source_snippet(
    root: Option<&Path>,
    file: &str,
    name: &str,
    range: Range,
    max_lines: usize,
    max_chars: usize,
    focus: &[String],
) -> Option<SourceSnippet> {
    if name.is_empty() || max_lines == 0 {
        return None;
    }
    let body = live_bytes_for(root, file)?;
    let lines: Vec<&str> = body.lines().collect();
    if lines.is_empty() {
        return None;
    }
    let start = range.start_line as usize;
    let end = range.end_line as usize;
    let framed = start < lines.len() && end >= start;
    // The indexed range is a hint, never a promise: it may start before
    // the declaration (a stale row) or frame a neighbour entirely. The
    // declaration line in live bytes is the only anchor worth trusting.
    let declaration = if framed {
        lines[start..=end.min(lines.len() - 1)]
            .iter()
            .position(|line| declares(line, name))
            .map(|offset| start + offset)
    } else {
        None
    };
    let anchor = declaration.or_else(|| anchor_line(&lines, name))?;
    let reanchored = declaration != Some(start);
    let from = anchor;
    let to = block_end(&lines, anchor);
    let total_lines = to.saturating_sub(from) as u32 + 1;

    let mut focused = false;
    let mut segments: Vec<(usize, usize)> = Vec::new();
    let body_len = to.saturating_sub(from) + 1;
    if body_len <= max_lines {
        segments.push((from, to));
    } else if body_len <= max_lines * FOCUS_BODY_FACTOR || focus.is_empty() {
        // A body that nearly fits is read whole from the top: eliding five
        // lines of a struct to reach a window costs more than it saves.
        segments.push((from, from + max_lines - 1));
    } else {
        let head = declaration_head(&lines, from, to).min(max_lines);
        let budget = max_lines.saturating_sub(head + 1).max(4);
        let scan_end = to.min(from + head + FOCUS_SCAN_LINES);
        let (window_start, window_end, score) =
            best_window(&lines, from + head, scan_end, budget, focus);
        if score > 0 && window_start > from + head {
            focused = true;
            segments.push((from, from + head - 1));
            segments.push((window_start, window_end));
        } else if score > 0 {
            focused = true;
            segments.push((from, window_end));
        } else {
            segments.push((from, from + max_lines - 1));
        }
    }

    let truncated = segments.last().is_some_and(|(_, end)| *end < to);
    let mut window: Vec<String> = Vec::new();
    let mut previous_end: Option<usize> = None;
    for (segment_start, segment_end) in &segments {
        if let Some(previous) = previous_end {
            if *segment_start > previous + 1 {
                let elided = segment_start - previous - 1;
                let prefix = comment_prefix(file);
                let marker = format!("{prefix} … {elided} lines elided …");
                window.push(marker.trim_start().to_string());
            }
        }
        for line in &lines[*segment_start..=*segment_end] {
            window.push((*line).to_string());
        }
        previous_end = Some(*segment_end);
    }
    while window.last().is_some_and(|line| line.trim().is_empty()) {
        window.pop();
    }
    if window.is_empty() {
        return None;
    }
    let borrowed: Vec<&str> = window.iter().map(String::as_str).collect();
    let text = crate::decision::truncate_excerpt(&dedent(&borrowed).join("\n"), max_chars);
    if text.trim().is_empty() {
        return None;
    }
    Some(SourceSnippet {
        text,
        start_line: segments.first().map_or(0, |(start, _)| *start as u32 + 1),
        end_line: segments.last().map_or(0, |(_, end)| *end as u32 + 1),
        spans: segments
            .iter()
            .map(|(start, end)| (*start as u32 + 1, *end as u32 + 1))
            .collect(),
        total_lines,
        truncated,
        reanchored,
        focused,
    })
}

/// Call sites of one symbol: caller identity, line, and that line's text.
///
/// Sorted by file then line, deduplicated, capped. The recorded call line
/// is checked against live bytes: an index that drifted points at a line
/// that no longer mentions the callee, so the text is re-anchored on the
/// nearest line that does, and a caller with no such line serves its
/// identity with no text rather than an invented one.
#[must_use]
pub fn call_sites(
    facade: &IndexFacade,
    root: Option<&Path>,
    symbol_id: crate::SymbolId,
    callee: &str,
    cap: usize,
    max_chars: usize,
) -> Vec<CallSite> {
    if cap == 0 {
        return Vec::new();
    }
    /// How far from the recorded line a drifted call may have moved.
    const WINDOW: usize = 60;
    let mut out: Vec<CallSite> = Vec::new();
    for (caller, metadata) in facade.get_calling_functions_with_metadata(symbol_id) {
        let file = caller.file_path.to_string();
        let recorded = metadata.as_ref().and_then(|meta| meta.line);
        let compiler_resolved = metadata
            .as_ref()
            .is_some_and(|meta| meta.provenance == Some(crate::RelationProvenance::Scip));
        let body = live_bytes_for(root, &file);
        let lines: Vec<&str> = body
            .as_deref()
            .map(|body| body.lines().collect())
            .unwrap_or_default();
        let (line, text) = match recorded {
            Some(recorded) if !lines.is_empty() => {
                let index = recorded as usize;
                let exact = lines.get(index).copied().unwrap_or_default();
                if calls(exact, callee) || (compiler_resolved && !exact.trim().is_empty()) {
                    (Some(recorded), exact.to_string())
                } else {
                    // The caller's own block in live bytes is the precise
                    // place to look; a window around a drifted line is the
                    // fallback when the caller cannot be located.
                    let in_block = anchor_line(&lines, &caller.name).and_then(|anchor| {
                        let end = block_end(&lines, anchor);
                        (anchor..=end).find(|candidate| calls(lines[*candidate], callee))
                    });
                    let near = in_block.or_else(|| {
                        (index.saturating_sub(WINDOW)..=(index + WINDOW).min(lines.len() - 1))
                            .filter(|candidate| calls(lines[*candidate], callee))
                            .min_by_key(|candidate| candidate.abs_diff(index))
                    });
                    match near {
                        Some(found) => (Some(found as u32), lines[found].to_string()),
                        None => (Some(recorded), String::new()),
                    }
                }
            }
            Some(recorded) => (Some(recorded), String::new()),
            None => (None, String::new()),
        };
        out.push(CallSite {
            file,
            symbol: caller.name.to_string(),
            line: line.map_or(0, |line| line + 1),
            text: crate::decision::truncate_excerpt(text.trim(), max_chars),
        });
    }
    out.sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)));
    out.dedup_by(|a, b| a.file == b.file && a.line == b.line && a.symbol == b.symbol);
    out.truncate(cap);
    out
}
