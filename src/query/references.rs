//! Shared code-reference parsing for documentation text.
//!
//! One deliberate reference grammar for investigation link-following and
//! capability-tree doc mapping: backticked quoted spans and bare tokens
//! with code spelling, plus the file-qualified `path :: name` form.
//! Parsing only — resolution stays with the shared symbol resolver and
//! path-containment checks at each call site.

/// One parsed documentation reference: optional file qualification plus
/// the referenced name within it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DocumentReference<'a> {
    /// File qualification when the token carried one (`path :: name`).
    pub file: Option<&'a str>,
    /// Referenced symbol/heading name.
    pub name: &'a str,
}

/// Classification for a parsed code reference in prose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodeReferenceKind {
    /// Path-shaped reference (contains a separator or doc extension).
    Path,
    /// Bare symbol/identifier reference.
    Symbol,
    /// Qualified `Owner::member` or `path::name` reference.
    Qualified,
}

/// One code reference found in documentation text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeReference {
    /// Reference text as written.
    pub text: String,
    /// Shape classification.
    pub kind: CodeReferenceKind,
}

/// Characters allowed inside a reference token.
#[must_use]
pub fn reference_char(c: char) -> bool {
    c.is_alphanumeric() || "_:./-".contains(c)
}

/// Whether a token reads as an identifier/reference spelling.
#[must_use]
pub fn reference_identifier(token: &str) -> bool {
    token.len() <= 256
        && token.chars().any(|c| c.is_alphabetic())
        && token.chars().all(reference_char)
}

/// Whether a token carries code spelling (snake_case, qualified, dotted,
/// interior-capital, or path-shaped) rather than ordinary prose words.
#[must_use]
pub fn code_spelling(token: &str) -> bool {
    let has_interior_upper = token.chars().skip(1).any(|c| c.is_uppercase());
    let all_upper = token
        .chars()
        .filter(|c| c.is_alphabetic())
        .all(|c| c.is_uppercase());
    token.contains('_')
        || token.contains("::")
        || token.contains('.')
        || (has_interior_upper && !all_upper)
        || crate::query::is_path_query(token)
}

/// Backticked spans in order, trimmed.
#[must_use]
pub fn quoted_spans(text: &str) -> Vec<&str> {
    let mut pieces = text.split('`');
    pieces.next();
    let mut out = Vec::new();
    while let Some(piece) = pieces.next() {
        if pieces.next().is_none() {
            break;
        }
        out.push(piece.trim());
    }
    out
}

/// Whitespace tokens with surrounding punctuation trimmed.
#[must_use]
pub fn bare_tokens(text: &str) -> Vec<&str> {
    text.split_whitespace()
        .map(|token| token.trim_matches(|c: char| "?!.,;'\"`()[]{}".contains(c)))
        .collect()
}

/// Parse the deliberate reference forms allowed in documentation. A file
/// qualification is structural evidence, so it also permits generic
/// names such as `new`; an unqualified name keeps the ordinary
/// code-spelling bar.
#[must_use]
pub fn document_reference(token: &str) -> Option<DocumentReference<'_>> {
    let token = token.trim();
    if let Some((file, name)) = token.split_once("::") {
        let file = file.trim();
        let name = name.trim();
        let path_like = file.contains('/') || file.contains('.') || file.contains('\\');
        if path_like && reference_identifier(file) && reference_identifier(name) {
            return Some(DocumentReference {
                file: Some(file),
                name,
            });
        }
    }
    (reference_identifier(token) && code_spelling(token)).then_some(DocumentReference {
        file: None,
        name: token,
    })
}

fn classify(token: &str) -> Option<CodeReferenceKind> {
    if let Some(reference) = document_reference(token) {
        return Some(match reference.file {
            Some(file) if file.contains('/') || file.contains('.') || file.contains('\\') => {
                CodeReferenceKind::Path
            }
            Some(_) => CodeReferenceKind::Qualified,
            None if crate::query::is_path_query(token) => CodeReferenceKind::Path,
            None if token.contains("::") || token.contains('.') => CodeReferenceKind::Qualified,
            None => CodeReferenceKind::Symbol,
        });
    }
    None
}

/// Extract code references from documentation text: quoted spans first
/// (deliberate citations), then bare code-spelled tokens, deduplicated
/// in first-seen order.
#[must_use]
pub fn parse_code_references(text: &str) -> Vec<CodeReference> {
    let mut out: Vec<CodeReference> = Vec::new();
    let mut push = |token: &str| {
        let token = token.trim();
        if token.is_empty() || out.iter().any(|seen| seen.text == token) {
            return;
        }
        if let Some(kind) = classify(token) {
            out.push(CodeReference {
                text: token.to_string(),
                kind,
            });
        }
    };
    for span in quoted_spans(text) {
        push(span);
    }
    for token in bare_tokens(text) {
        push(token);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_parsing_classifies_paths_symbols_and_qualified_names() {
        let refs = parse_code_references(
            "See `src/engine.rs :: alpha_engine` and `alpha_step` plus plain prose words here.",
        );
        assert!(
            refs.iter()
                .any(|r| r.kind == CodeReferenceKind::Path && r.text.contains("alpha_engine")),
            "file-qualified path reference parsed: {refs:?}"
        );
        assert!(
            refs.iter()
                .any(|r| r.kind == CodeReferenceKind::Symbol && r.text == "alpha_step"),
            "bare symbol reference parsed: {refs:?}"
        );

        let qualified = parse_code_references("Call `Engine::run` when ready.");
        assert_eq!(qualified[0].kind, CodeReferenceKind::Qualified);

        let reference = document_reference("src/lib.rs :: foo").expect("file reference parses");
        assert_eq!(reference.file, Some("src/lib.rs"));
        assert_eq!(reference.name, "foo");
        assert!(document_reference("ordinary prose").is_none());
    }
}
