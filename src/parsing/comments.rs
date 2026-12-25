//! Shared comment-span extraction over live source text.
//!
//! One scanner family per language shape (slash comments, Python-family
//! docstrings, Clojure forms, Lua long brackets) returning exact byte
//! and line spans with normalized text. This is capability-tree input
//! only: production `Symbol.doc_comment` extraction, parsing output,
//! BM25 text, vectors, and purpose derivation are untouched. Spans
//! inside string/char literals are never reported.

use super::language::Language;

/// Shape of one comment span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CommentKind {
    /// Plain line comment (`//`, `#`, `;`, `--`).
    Line,
    /// Plain block comment (`/* ... */`, `--[[ ... ]]`).
    Block,
    /// Documentation line comment (`///`, `//!`, `##`, `---`).
    DocLine,
    /// Documentation block comment (`/** ... */`, `/*! ... */`).
    DocBlock,
    /// Docstring literal (Python-family triple-quoted, Clojure strings).
    DocString,
}

/// One exact comment span in source text. Lines are 0-based, matching
/// `Symbol.range` conventions. `raw_text` is the exact source slice;
/// `normalized_text` has comment markers stripped per line.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CommentSpan {
    /// Byte offset of the first comment byte.
    pub start_byte: usize,
    /// Byte offset just past the last comment byte.
    pub end_byte: usize,
    /// 0-based first line.
    pub start_line: u32,
    /// 0-based last line containing comment bytes.
    pub end_line: u32,
    /// Comment shape.
    pub kind: CommentKind,
    /// Exact source slice.
    pub raw_text: String,
    /// Marker-stripped text (lines trimmed, block `*` gutters removed).
    pub normalized_text: String,
}

/// Whether comment extraction supports this language. Every language in
/// the closed vocabulary has a scanner here; unsupported syntax still
/// yields an empty span list, never fabricated spans.
#[must_use]
pub const fn comment_support(language: Language) -> bool {
    match language {
        Language::Rust
        | Language::Python
        | Language::JavaScript
        | Language::TypeScript
        | Language::Php
        | Language::Go
        | Language::C
        | Language::Clojure
        | Language::Cpp
        | Language::CSharp
        | Language::Gdscript
        | Language::Java
        | Language::Kotlin
        | Language::Lua
        | Language::Swift => true,
    }
}

/// Extract every comment/docstring span from one source text.
#[must_use]
pub fn extract_comment_spans(language: Language, code: &str) -> Vec<CommentSpan> {
    match language {
        Language::Python => scan_python_family(code, false),
        Language::Gdscript => scan_python_family(code, true),
        Language::Clojure => scan_clojure(code),
        Language::Lua => scan_lua(code),
        Language::Rust
        | Language::JavaScript
        | Language::TypeScript
        | Language::Php
        | Language::Go
        | Language::C
        | Language::Cpp
        | Language::CSharp
        | Language::Java
        | Language::Kotlin
        | Language::Swift => scan_slash_family(language, code),
    }
}

fn line_of(code: &str, byte: usize) -> u32 {
    let end = byte.min(code.len());
    code.as_bytes()[..end]
        .iter()
        .filter(|b| **b == b'\n')
        .count() as u32
}

fn make_span(
    code: &str,
    start: usize,
    end: usize,
    kind: CommentKind,
    normalized: String,
) -> CommentSpan {
    CommentSpan {
        start_byte: start,
        end_byte: end,
        start_line: line_of(code, start),
        end_line: line_of(code, end.saturating_sub(1).max(start)),
        kind,
        raw_text: code[start..end].to_string(),
        normalized_text: normalized,
    }
}

fn next_char(code: &str, at: usize) -> Option<char> {
    code.get(at..)?.chars().next()
}

/// Consume a quoted string starting at `at` (the quote byte). Returns
/// the byte just past the closing quote (or EOF). `raw` strings have no
/// escapes; otherwise a backslash escapes the next char.
fn consume_string(code: &str, at: usize, quote: char, raw: bool) -> usize {
    let mut cursor = at + quote.len_utf8();
    while cursor < code.len() {
        let Some(c) = next_char(code, cursor) else {
            break;
        };
        if !raw && c == '\\' {
            cursor += c.len_utf8();
            if let Some(escaped) = next_char(code, cursor) {
                cursor += escaped.len_utf8();
            }
            continue;
        }
        cursor += c.len_utf8();
        if c == quote {
            break;
        }
        if c == '\n' && quote != '`' {
            // Unterminated single-line string: stop at the line end so
            // following lines are scanned as code again.
            break;
        }
    }
    cursor
}

/// Rust raw string opener at `at` (`r"..."`, `r#"..."#`, ...): returns
/// the end when the full raw string is consumed.
fn consume_rust_raw_string(code: &str, at: usize) -> Option<usize> {
    let bytes = code.as_bytes();
    if bytes.get(at) != Some(&b'r') {
        return None;
    }
    let mut cursor = at + 1;
    let mut hashes = 0usize;
    while bytes.get(cursor) == Some(&b'#') {
        hashes += 1;
        cursor += 1;
    }
    if bytes.get(cursor) != Some(&b'"') {
        return None;
    }
    let closer = format!("\"{}", "#".repeat(hashes));
    match code[cursor + 1..].find(&closer) {
        Some(offset) => Some(cursor + 1 + offset + closer.len()),
        None => Some(code.len()),
    }
}

/// Char-literal lookahead for C-family languages (`'x'`, `'\n'`,
/// `'\u{...}'`): returns the end when a complete char literal starts
/// at `at`, so lifetimes/apostrophes are never read as strings.
fn consume_char_literal(code: &str, at: usize) -> Option<usize> {
    if next_char(code, at) != Some('\'') {
        return None;
    }
    let mut cursor = at + 1;
    let first = next_char(code, cursor)?;
    if first == '\\' {
        cursor += 1;
        // Escape sequence: consume until the closing quote on this line.
        while let Some(c) = next_char(code, cursor) {
            if c == '\'' {
                return Some(cursor + 1);
            }
            if c == '\n' {
                return None;
            }
            cursor += c.len_utf8();
        }
        return None;
    }
    cursor += first.len_utf8();
    if next_char(code, cursor) == Some('\'') {
        Some(cursor + 1)
    } else {
        None
    }
}

fn normalize_lines(lines: impl Iterator<Item = String>) -> String {
    lines.collect::<Vec<_>>().join("\n").trim().to_string()
}

fn normalize_block_inner(inner: &str) -> String {
    normalize_lines(inner.lines().map(|line| {
        let trimmed = line.trim_start();
        let trimmed = trimmed.strip_prefix('*').unwrap_or(trimmed);
        let trimmed = trimmed.strip_prefix(' ').unwrap_or(trimmed);
        trimmed.trim_end().to_string()
    }))
}

fn scan_slash_family(language: Language, code: &str) -> Vec<CommentSpan> {
    let is_rust = language == Language::Rust;
    let is_go = language == Language::Go;
    let single_quote_string = matches!(
        language,
        Language::JavaScript | Language::TypeScript | Language::Php
    );
    let mut spans = Vec::new();
    let mut cursor = 0usize;
    while cursor < code.len() {
        if is_rust && let Some(end) = consume_rust_raw_string(code, cursor) {
            cursor = end;
            continue;
        }
        let rest = &code[cursor..];
        // Line comments (longest prefixes first).
        let line_prefix: Option<(CommentKind, usize)> = if (rest.starts_with("///")
            && !rest.starts_with("////"))
            || (is_rust && rest.starts_with("//!"))
        {
            Some((CommentKind::DocLine, 3))
        } else if rest.starts_with("//") {
            Some((CommentKind::Line, 2))
        } else if language == Language::Php && rest.starts_with('#') && !rest.starts_with("#[") {
            Some((CommentKind::Line, 1))
        } else {
            None
        };
        if let Some((kind, prefix_len)) = line_prefix {
            let end = rest.find('\n').map_or(code.len(), |offset| cursor + offset);
            let normalized = code[cursor + prefix_len..end]
                .trim_start()
                .trim_end()
                .to_string();
            spans.push(make_span(code, cursor, end, kind, normalized));
            cursor = end;
            continue;
        }
        // Block comments.
        let block_prefix: Option<(CommentKind, usize)> = if rest.starts_with("/**")
            && !rest.starts_with("/**/")
            || (is_rust && rest.starts_with("/*!"))
        {
            Some((CommentKind::DocBlock, 3))
        } else if rest.starts_with("/*") {
            Some((CommentKind::Block, 2))
        } else {
            None
        };
        if let Some((kind, opener_len)) = block_prefix {
            let close = code[cursor + opener_len..]
                .find("*/")
                .map_or(code.len(), |offset| cursor + opener_len + offset + 2);
            let inner_end = close.saturating_sub(2).max(cursor + opener_len);
            let normalized = normalize_block_inner(&code[cursor + opener_len..inner_end]);
            spans.push(make_span(code, cursor, close, kind, normalized));
            cursor = close;
            continue;
        }
        let Some(c) = next_char(code, cursor) else {
            break;
        };
        // Strings and char literals are skipped, never scanned inside.
        if c == '"' {
            cursor = consume_string(code, cursor, '"', false);
        } else if c == '`' {
            cursor = consume_string(code, cursor, '`', is_go);
        } else if c == '\'' {
            if let Some(end) = consume_char_literal(code, cursor) {
                cursor = end;
            } else if single_quote_string {
                cursor = consume_string(code, cursor, '\'', false);
            } else {
                cursor += c.len_utf8();
            }
        } else {
            cursor += c.len_utf8();
        }
    }
    spans
}

fn scan_lua(code: &str) -> Vec<CommentSpan> {
    let mut spans = Vec::new();
    let mut cursor = 0usize;
    while cursor < code.len() {
        let rest = &code[cursor..];
        if let Some(stripped) = rest.strip_prefix("--[[") {
            let _ = stripped;
            let close = code[cursor + 4..]
                .find("]]")
                .map_or(code.len(), |offset| cursor + 4 + offset + 2);
            let inner_end = close.saturating_sub(2).max(cursor + 4);
            let normalized = normalize_block_inner(&code[cursor + 4..inner_end]);
            spans.push(make_span(
                code,
                cursor,
                close,
                CommentKind::Block,
                normalized,
            ));
            cursor = close;
            continue;
        }
        if rest.starts_with("---") {
            let end = rest.find('\n').map_or(code.len(), |offset| cursor + offset);
            let normalized = code[cursor + 3..end].trim_start().trim_end().to_string();
            spans.push(make_span(
                code,
                cursor,
                end,
                CommentKind::DocLine,
                normalized,
            ));
            cursor = end;
            continue;
        }
        if rest.starts_with("--") {
            let end = rest.find('\n').map_or(code.len(), |offset| cursor + offset);
            let normalized = code[cursor + 2..end].trim_start().trim_end().to_string();
            spans.push(make_span(code, cursor, end, CommentKind::Line, normalized));
            cursor = end;
            continue;
        }
        let Some(c) = next_char(code, cursor) else {
            break;
        };
        if c == '"' || c == '\'' {
            cursor = consume_string(code, cursor, c, false);
        } else if c == '[' && rest.starts_with("[[") {
            // Long string: skip to the closing bracket pair.
            cursor = code[cursor + 2..]
                .find("]]")
                .map_or(code.len(), |offset| cursor + 2 + offset + 2);
        } else {
            cursor += c.len_utf8();
        }
    }
    spans
}

/// Consume a Python-family string at `at`; returns (end, is_triple).
fn consume_python_string(code: &str, at: usize, quote: char) -> (usize, bool) {
    let rest = &code[at..];
    let triple = rest.starts_with(&format!("{quote}{quote}{quote}"));
    if triple {
        let opener_len = 3 * quote.len_utf8();
        let mut cursor = at + opener_len;
        while cursor < code.len() {
            let Some(c) = next_char(code, cursor) else {
                break;
            };
            if c == '\\' {
                cursor += c.len_utf8();
                if let Some(escaped) = next_char(code, cursor) {
                    cursor += escaped.len_utf8();
                }
                continue;
            }
            if code[cursor..].starts_with(&format!("{quote}{quote}{quote}")) {
                return (cursor + opener_len, true);
            }
            cursor += c.len_utf8();
        }
        (code.len(), true)
    } else {
        (consume_string(code, at, quote, false), false)
    }
}

fn scan_python_family(code: &str, gdscript: bool) -> Vec<CommentSpan> {
    let mut spans = Vec::new();
    let mut cursor = 0usize;
    let mut seen_code = false;
    let mut line_has_code = false;
    let mut line_last_char: Option<char> = None;
    let mut prev_line_ended_colon = false;
    while cursor < code.len() {
        let Some(c) = next_char(code, cursor) else {
            break;
        };
        if c == '\n' {
            prev_line_ended_colon = line_has_code && line_last_char == Some(':');
            line_has_code = false;
            line_last_char = None;
            cursor += 1;
            continue;
        }
        let rest = &code[cursor..];
        if c == '#' {
            let (kind, prefix_len) = if gdscript && rest.starts_with("##") {
                (CommentKind::DocLine, 2)
            } else {
                (CommentKind::Line, 1)
            };
            let end = rest.find('\n').map_or(code.len(), |offset| cursor + offset);
            let normalized = code[cursor + prefix_len..end]
                .trim_start()
                .trim_end()
                .to_string();
            spans.push(make_span(code, cursor, end, kind, normalized));
            cursor = end;
            continue;
        }
        if c == '"' || c == '\'' {
            let at_statement_start = !seen_code || prev_line_ended_colon;
            let (end, triple) = consume_python_string(code, cursor, c);
            if triple && at_statement_start {
                let opener_len = 3 * c.len_utf8();
                let inner_end = end.saturating_sub(opener_len).max(cursor + opener_len);
                let inner = &code[cursor + opener_len..inner_end];
                let normalized =
                    normalize_lines(inner.lines().map(|line| line.trim_end().to_string()));
                spans.push(make_span(
                    code,
                    cursor,
                    end,
                    CommentKind::DocString,
                    normalized,
                ));
            }
            line_has_code = true;
            line_last_char = Some(c);
            seen_code = true;
            cursor = end;
            continue;
        }
        if !c.is_whitespace() {
            seen_code = true;
            line_has_code = true;
            line_last_char = Some(c);
        }
        cursor += c.len_utf8();
    }
    spans
}

fn scan_clojure(code: &str) -> Vec<CommentSpan> {
    let mut spans = Vec::new();
    let mut cursor = 0usize;
    let mut depth: i32 = 0;
    let mut pending_doc_depth: Option<i32> = None;
    let mut discard_next = false;
    while cursor < code.len() {
        let Some(c) = next_char(code, cursor) else {
            break;
        };
        let rest = &code[cursor..];
        if rest.starts_with("#_") {
            discard_next = true;
            cursor += 2;
            continue;
        }
        if c == ';' {
            let end = rest.find('\n').map_or(code.len(), |offset| cursor + offset);
            let normalized = code[cursor + 1..end]
                .trim_start_matches(';')
                .trim_start()
                .trim_end()
                .to_string();
            spans.push(make_span(code, cursor, end, CommentKind::Line, normalized));
            cursor = end;
            continue;
        }
        if c == '"' {
            let end = consume_string(code, cursor, '"', false);
            let is_doc = pending_doc_depth.is_some() && !discard_next;
            if is_doc {
                let inner_end = end.saturating_sub(1).max(cursor + 1);
                let normalized = code[cursor + 1..inner_end].to_string();
                spans.push(make_span(
                    code,
                    cursor,
                    end,
                    CommentKind::DocString,
                    normalized,
                ));
            }
            pending_doc_depth = None;
            discard_next = false;
            cursor = end;
            continue;
        }
        if c == '\\' {
            // Character literal: skip the escaped char.
            cursor += 1;
            if let Some(escaped) = next_char(code, cursor) {
                cursor += escaped.len_utf8();
            }
            continue;
        }
        if c == '(' {
            depth += 1;
            cursor += 1;
            continue;
        }
        if c == ')' {
            depth -= 1;
            if pending_doc_depth.is_some_and(|pending| depth < pending) {
                pending_doc_depth = None;
            }
            cursor += 1;
            continue;
        }
        if c.is_whitespace() {
            cursor += c.len_utf8();
            continue;
        }
        // Atom: read the symbol token.
        let start = cursor;
        while let Some(ac) = next_char(code, cursor) {
            if ac.is_whitespace() || "()[]{}\";".contains(ac) {
                break;
            }
            cursor += ac.len_utf8();
        }
        if start == cursor {
            cursor += c.len_utf8();
            continue;
        }
        let atom = &code[start..cursor];
        if matches!(atom, "defn" | "def" | "defmacro" | "ns" | "fn") {
            pending_doc_depth = Some(depth);
        }
        if discard_next {
            discard_next = false;
            pending_doc_depth = None;
        }
    }
    spans
}

#[cfg(test)]
mod tests {
    use super::*;

    fn only(spans: &[CommentSpan], kind: CommentKind) -> Vec<&CommentSpan> {
        spans.iter().filter(|span| span.kind == kind).collect()
    }

    #[test]
    fn rust_spans_cover_outer_inner_and_block_forms_with_exact_lines() {
        let code = "//! Crate docs.\n//! More crate.\n\n/// Engine docs.\n/// Second line.\npub fn engine() {}\n/** Block docs.\n * Continued. */\nfn helper() { let u = \"http://not-a-comment\"; }\n// plain note\n";
        let spans = extract_comment_spans(Language::Rust, code);
        let docs = only(&spans, CommentKind::DocLine);
        assert_eq!(docs.len(), 4, "{spans:?}");
        assert_eq!(docs[0].normalized_text, "Crate docs.");
        assert_eq!((docs[0].start_line, docs[0].end_line), (0, 0));
        assert_eq!(docs[2].start_line, 3);
        let blocks = only(&spans, CommentKind::DocBlock);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].normalized_text, "Block docs.\nContinued.");
        assert_eq!((blocks[0].start_line, blocks[0].end_line), (6, 7));
        assert_eq!(only(&spans, CommentKind::Line).len(), 1);
        assert!(
            !spans
                .iter()
                .any(|span| span.raw_text.contains("not-a-comment")),
            "string contents are never comments"
        );
        // Byte spans slice back to the raw text exactly.
        for span in &spans {
            assert_eq!(&code[span.start_byte..span.end_byte], span.raw_text);
        }
    }

    #[test]
    fn python_module_and_function_docstrings_are_found() {
        let code = "\"\"\"Module docs.\n\nDetails here.\n\"\"\"\n\n# a note\ndef engine():\n    \"\"\"Engine docs.\"\"\"\n    return \"not a docstring\"\n\n'''Second module-ish string is skipped.'''\n";
        let spans = extract_comment_spans(Language::Python, code);
        let docs = only(&spans, CommentKind::DocString);
        assert_eq!(docs.len(), 2, "{spans:?}");
        assert!(docs[0].normalized_text.starts_with("Module docs."));
        assert_eq!(docs[0].start_line, 0);
        assert_eq!(docs[1].normalized_text, "Engine docs.");
        assert_eq!(only(&spans, CommentKind::Line).len(), 1);
    }

    #[test]
    fn c_doxygen_and_jsdoc_blocks_are_doc_blocks() {
        let c_code = "/**\n * Worker docs.\n */\nstruct worker;\n/* plain */ int x;\n";
        let c_spans = extract_comment_spans(Language::C, c_code);
        let doc = only(&c_spans, CommentKind::DocBlock);
        assert_eq!(doc.len(), 1);
        assert_eq!(doc[0].normalized_text, "Worker docs.");
        assert_eq!(only(&c_spans, CommentKind::Block).len(), 1);

        let js_code = "/** Engine docs. */\nfunction engine() { return 'http://x'; }\n// note\n";
        let js_spans = extract_comment_spans(Language::JavaScript, js_code);
        assert_eq!(only(&js_spans, CommentKind::DocBlock).len(), 1);
        assert_eq!(only(&js_spans, CommentKind::Line).len(), 1);
        assert!(!js_spans.iter().any(|s| s.raw_text.contains("http://x")));
    }

    #[test]
    fn clojure_defn_docstrings_and_lua_blocks_are_found() {
        let clj = "(ns example.core \"Ns docs.\")\n(defn engine\n  \"Engine docs.\"\n  [x] x)\n;; trailing note\n";
        let spans = extract_comment_spans(Language::Clojure, clj);
        let docs = only(&spans, CommentKind::DocString);
        assert_eq!(docs.len(), 2, "{spans:?}");
        assert_eq!(docs[0].normalized_text, "Ns docs.");
        assert_eq!(docs[1].normalized_text, "Engine docs.");

        let lua = "--[[Block docs.]]\n--- LuaCATS line\nlocal x = 1 -- trailing\n";
        let spans = extract_comment_spans(Language::Lua, lua);
        assert_eq!(only(&spans, CommentKind::Block).len(), 1);
        assert_eq!(only(&spans, CommentKind::DocLine).len(), 1);
        assert_eq!(only(&spans, CommentKind::Line).len(), 1);
    }

    #[test]
    fn go_comments_and_gdscript_doc_lines_are_found() {
        let go = "// Engine runs.\npackage x\n/* block */\n";
        let spans = extract_comment_spans(Language::Go, go);
        assert_eq!(only(&spans, CommentKind::Line).len(), 1);
        assert_eq!(only(&spans, CommentKind::Block).len(), 1);
        assert!(comment_support(Language::Go));

        let gd = "## Engine docs.\n# plain\nfunc engine():\n\tpass\n";
        let spans = extract_comment_spans(Language::Gdscript, gd);
        assert_eq!(only(&spans, CommentKind::DocLine).len(), 1);
        assert_eq!(only(&spans, CommentKind::Line).len(), 1);
    }
}

#[cfg(test)]
mod boundary_tests {
    use super::*;

    #[test]
    fn multibyte_line_endings_do_not_panic() {
        let code = "// Docs with an em dash —\nfn engine() {}\n";
        let spans = extract_comment_spans(Language::Rust, code);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].end_line, 0);
        assert!(spans[0].normalized_text.contains("em dash"));
    }
}
