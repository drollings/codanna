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
//! file gets no snippet at all), and the served excerpt is the symbol's
//! whole declaration block — never a limited set of lines. `start_line` /
//! `end_line` cite the full span in the live file, so a reader who wants
//! the code in place of the excerpt always has its exact location.

use std::path::Path;

use crate::indexing::IndexFacade;
use crate::query::live_bytes_for;
use crate::types::Range;

/// One verified excerpt of a symbol's own source.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceSnippet {
    /// Dedented source text: the symbol's whole declaration block,
    /// newline separated, with no lines withheld.
    pub text: String,
    /// 1-based first line in the live file (the declaration line).
    pub start_line: u32,
    /// 1-based last line in the live file (the block's closing line).
    pub end_line: u32,
    /// Live line spans actually served, in order. Always one span now:
    /// the whole block serves as a single span.
    pub spans: Vec<(u32, u32)>,
    /// Lines the symbol spans in the live file.
    pub total_lines: u32,
    /// Retained for JSON compatibility; always `false` because the whole
    /// block serves (no cap is applied).
    pub truncated: bool,
    /// The indexed range no longer framed the symbol; the window was
    /// re-anchored on the name found in live bytes.
    pub reanchored: bool,
    /// Retained for JSON compatibility; always `false` because no
    /// query-focused window is chosen — the whole block serves.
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
    for (index, line) in lines.iter().enumerate().skip(anchor + 1) {
        let line = *line;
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

/// Read a symbol's own source from live bytes: the whole declaration
/// block, uncapped.
///
/// The indexed range frames the excerpt only when it still holds the
/// symbol's declaration; otherwise the window re-anchors on the
/// declaration found in live bytes and ends where its block ends. The
/// full block from the declaration line through its closing line always
/// serves — no line or char cap is applied, so nothing is elided and the
/// `start_line`/`end_line` citation always spans the code shown. The
/// `max_lines`/`max_chars`/`focus` parameters are retained for call-site
/// compatibility and ignored. Returns `None` when the file is unreadable
/// or the name is absent, so a row never serves bytes that do not contain
/// what it claims to show.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn source_snippet(
    root: Option<&Path>,
    file: &str,
    name: &str,
    range: Range,
    max_lines: usize,
    _max_chars: usize,
    _focus: &[String],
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

    let mut window: Vec<String> = lines[from..=to]
        .iter()
        .map(|line| (*line).to_string())
        .collect();
    while window.last().is_some_and(|line| line.trim().is_empty()) {
        window.pop();
    }
    if window.is_empty() {
        return None;
    }
    let borrowed: Vec<&str> = window.iter().map(String::as_str).collect();
    let text = dedent(&borrowed).join("\n");
    if text.trim().is_empty() {
        return None;
    }
    Some(SourceSnippet {
        text,
        start_line: from as u32 + 1,
        end_line: to as u32 + 1,
        spans: vec![(from as u32 + 1, to as u32 + 1)],
        total_lines,
        truncated: false,
        reanchored,
        focused: false,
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
        let body = live_bytes_for(root, &file);
        let lines: Vec<&str> = body
            .as_deref()
            .map(|body| body.lines().collect())
            .unwrap_or_default();
        let (line, text) = match recorded {
            Some(recorded) if !lines.is_empty() => {
                let index = recorded as usize;
                let exact = lines.get(index).copied().unwrap_or_default();
                if calls(exact, callee) {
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
