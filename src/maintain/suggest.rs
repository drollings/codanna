//! Deterministic rewrites: clippy suggestion parsing and application,
//! plus small shape-checked recipes. `cargo fix` is never invoked: it
//! rewrites tests and prose-adjacent ranges the loop must not touch.

/// One machine-applicable replacement; byte offsets are file-local.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Suggestion {
    /// Package-relative file name as reported by clippy.
    pub file: String,
    /// Byte start of the replaced span.
    pub start: u64,
    /// Byte end (exclusive) of the replaced span.
    pub end: u64,
    /// Replacement text.
    pub replacement: String,
}

/// One span object to a suggestion: only byte-spanned,
/// `MachineApplicable` replacements convert; everything else is `None`.
#[must_use]
pub fn parse_clippy_span(span: &serde_json::Value, file: &str) -> Option<Suggestion> {
    let applicable = span
        .get("suggestion_applicability")
        .and_then(|applicability| applicability.as_str())
        == Some("MachineApplicable");
    if !applicable {
        return None;
    }
    let (Some(start), Some(end), Some(replacement)) = (
        span.get("byte_start").and_then(serde_json::Value::as_u64),
        span.get("byte_end").and_then(serde_json::Value::as_u64),
        span.get("suggested_replacement")
            .and_then(|replacement| replacement.as_str()),
    ) else {
        return None;
    };
    if end < start || file.is_empty() {
        return None;
    }
    Some(Suggestion {
        file: file.to_string(),
        start,
        end,
        replacement: replacement.to_string(),
    })
}

/// Parse `MachineApplicable` suggestions from `cargo clippy
/// --message-format=json` output (one JSON object per line, `rendered`
/// lines ignored). Only byte-spanned, applicable suggestions parse;
// everything else is skipped without error.
#[must_use]
pub fn parse_clippy_suggestions(json_lines: &str) -> Vec<Suggestion> {
    let mut out = Vec::new();
    for line in json_lines.lines() {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        let is_message = value.get("reason").and_then(|r| r.as_str()) == Some("compiler-message");
        if !is_message {
            continue;
        }
        let spans = value
            .get("message")
            .and_then(|message| message.get("spans"))
            .and_then(|spans| spans.as_array())
            .cloned()
            .unwrap_or_default();
        for span in &spans {
            let file = span
                .get("file_name")
                .and_then(|name| name.as_str())
                .unwrap_or("");
            if let Some(suggestion) = parse_clippy_span(span, file) {
                out.push(suggestion);
            }
        }
    }
    out
}

/// Outcome of suggestion application.
#[derive(Debug, Clone)]
pub struct ApplyOutcome {
    /// Patched text.
    pub text: String,
    /// Suggestions applied.
    pub applied: usize,
    /// Overlapping or excluded suggestions deferred to the next wave.
    pub deferred: usize,
}

/// Suggestion application: range-filtered, reverse-offset order,
/// overlaps deferred. Excluded spans (tests, prose) never apply.
#[must_use]
pub fn apply_suggestions(
    text: &str,
    suggestions: &[Suggestion],
    excluded: &[(u64, u64)],
) -> ApplyOutcome {
    let mut ordered: Vec<&Suggestion> = suggestions.iter().collect();
    ordered.sort_by(|a, b| b.start.cmp(&a.start).then(b.end.cmp(&a.end)));
    let mut bytes = text.as_bytes().to_vec();
    let mut applied = 0usize;
    let mut deferred = 0usize;
    let mut taken: Vec<(u64, u64)> = Vec::new();
    for suggestion in ordered {
        let in_excluded = excluded
            .iter()
            .any(|(start, end)| suggestion.start < *end && *start < suggestion.end);
        let overlaps = taken
            .iter()
            .any(|(start, end)| suggestion.start < *end && *start < suggestion.end);
        if in_excluded || overlaps {
            deferred += 1;
            continue;
        }
        let (Some(head), Some(tail)) = (
            bytes.get(..suggestion.start as usize),
            bytes.get(suggestion.end as usize..),
        ) else {
            deferred += 1;
            continue;
        };
        // Stale offsets from a moved tree resolve against nothing: a
        // suggestion whose span text is absent applies blindly, so the
        // gate's parse and diagnostics-shrink checks certify every keep.
        let mut next = Vec::with_capacity(bytes.len());
        next.extend_from_slice(head);
        next.extend_from_slice(suggestion.replacement.as_bytes());
        next.extend_from_slice(tail);
        bytes = next;
        taken.push((suggestion.start, suggestion.end));
        applied += 1;
    }
    ApplyOutcome {
        text: String::from_utf8(bytes).unwrap_or_else(|_| text.to_string()),
        applied,
        deferred,
    }
}

/// Byte spans of `#[cfg(test)] mod tests` bodies: the loop never edits
/// tests, so suggestion ranges intersecting these always defer.
#[must_use]
pub fn test_spans(text: &str) -> Vec<(u64, u64)> {
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut search = 0usize;
    while let Some(anchor) = find_mod_tests(bytes, search) {
        // The opening brace owns the module body; declarations without
        // one (`mod tests;`) have no inline spans to protect.
        let Some(open) = bytes[anchor..]
            .iter()
            .position(|b| *b == b'{')
            .map(|i| anchor + i)
        else {
            search = anchor + 1;
            continue;
        };
        let mut depth = 0usize;
        let mut i = open;
        while i < bytes.len() {
            match bytes[i] {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        spans.push((open as u64, (i + 1) as u64));
                        break;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        search = open + 1;
    }
    spans
}

/// Anchor scan for `mod tests` with a body: skips `mod tests;`
/// declarations (no inline spans to protect) by requiring the opening
/// brace before any statement terminator, and skips matches inside
/// line comments (doc prose names the pattern without declaring it).
fn find_mod_tests(bytes: &[u8], from: usize) -> Option<usize> {
    let text = std::str::from_utf8(bytes).ok()?;
    let mut search = from;
    while let Some(pos) = text[search..].find("mod tests") {
        let anchor = search + pos;
        let head = &text[search.max(anchor.saturating_sub(200))..anchor];
        search = anchor + 1;
        if line_is_comment(text, anchor) {
            continue;
        }
        if !head.contains("cfg(test)") {
            continue;
        }
        let rest = &text[anchor..];
        let brace = rest.find('{');
        let semi = rest.find(';');
        if brace.is_some_and(|b| semi.is_none_or(|s| b < s)) {
            return Some(anchor);
        }
    }
    None
}

/// True when the `mod tests` match sits inside a `//` line comment.
fn line_is_comment(text: &str, anchor: usize) -> bool {
    let line_start = text[..anchor].rfind('\n').map(|i| i + 1).unwrap_or(0);
    text[line_start..anchor].contains("//")
}

/// D3 missing-`mut` recipe: inserts `mut` after the `let` binding that
/// owns the byte offset. Out-of-range offsets return `None`.
#[must_use]
pub fn recipe_mut(text: &str, name_offset: u64) -> Option<String> {
    let offset = name_offset as usize;
    if offset >= text.len() || !text.is_char_boundary(offset) {
        return None;
    }
    let head = &text[..offset];
    let let_at = head.rfind("let ")?;
    if text[let_at..offset]
        .trim_start_matches("let ")
        .contains([';', '{', '}', '\n'])
    {
        return None;
    }
    let mut patched = String::with_capacity(text.len() + 4);
    patched.push_str(&text[..let_at + 4]);
    patched.push_str("mut ");
    patched.push_str(&text[let_at + 4..]);
    Some(patched)
}

/// D3 unambiguous-import recipe: exactly one index candidate drafts one
/// `use` line. Ambiguous or empty inputs return `None`; the insertion
/// point (after the last top-level `use`) is the caller's job.
#[must_use]
pub fn recipe_import(candidates: &[String]) -> Option<String> {
    if candidates.len() != 1 {
        return None;
    }
    Some(format!("use {};\n", candidates[0]))
}

/// Insert one `use` line after the last top-level `use` statement.
/// Header lines (blank, comments, attributes, `use`) scan from the top;
/// the first other line ends the block the recipe targets.
#[must_use]
pub fn insert_use_line(text: &str, use_line: &str) -> String {
    let mut insert_at = 0usize;
    let mut offset = 0usize;
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim_start();
        let header = trimmed.is_empty()
            || trimmed.starts_with("//")
            || trimmed.starts_with('#')
            || trimmed.starts_with("use ");
        if !header {
            break;
        }
        offset += line.len();
        if trimmed.starts_with("use ") {
            insert_at = offset;
        }
    }
    let mut out = String::with_capacity(text.len() + use_line.len());
    out.push_str(&text[..insert_at.min(text.len())]);
    out.push_str(use_line);
    if !use_line.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(&text[insert_at.min(text.len())..]);
    out
}
