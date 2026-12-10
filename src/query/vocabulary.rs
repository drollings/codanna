//! One shared query vocabulary for intent, gate, and cards.
//!
//! Significant terms ignore filler; camel subtokens ground identifiers.

/// Filler atoms carry no grounding: articles, forms of question, light verbs.
/// `pub(super)`: the one filler list serves intent steering too.
pub(super) const FILLER: &[&str] = &[
    "the", "a", "an", "to", "of", "in", "on", "for", "with", "and", "or", "is", "are", "was",
    "were", "be", "do", "does", "did", "how", "what", "where", "which", "who", "whom", "whose",
    "why", "when", "me", "my", "you", "your", "it", "its", "this", "that", "those", "show", "find",
    "get", "give", "list", "see", "tell", "code", "repo", "please", "kind",
];

/// Cap to bound downstream matching work.
pub const TERM_CAP: usize = 48;

/// True for filler atoms, digits, and short fragments.
#[must_use]
pub fn is_filler(term: &str) -> bool {
    term.len() < 3 || term.chars().all(|c| c.is_ascii_digit()) || FILLER.contains(&term)
}

/// Significant query terms: lowercased, filler-blind, first-seen, capped.
#[must_use]
pub fn significant_terms(text: &str) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for token in tokens_with_camel_subtokens(text) {
        if out.len() >= TERM_CAP {
            break;
        }
        if !is_filler(&token) && seen.insert(token.clone()) {
            out.push(token);
        }
    }
    out
}

/// Split one token on case boundaries, keeping acronym runs together.
#[must_use]
pub fn split_camel_token(token: &str) -> Vec<String> {
    let chars: Vec<char> = token.chars().collect();
    let mut parts = Vec::new();
    let mut start = 0;
    for i in 1..chars.len() {
        let prev = chars[i - 1];
        let cur = chars[i];
        let next = chars.get(i + 1).copied();
        let boundary = cur.is_uppercase()
            && (prev.is_lowercase()
                || prev.is_ascii_digit()
                || next.is_some_and(|n| n.is_lowercase()));
        if boundary {
            parts.push(chars[start..i].iter().collect::<String>());
            start = i;
        }
    }
    parts.push(chars[start..].iter().collect::<String>());
    parts.into_iter().filter(|p| !p.is_empty()).collect()
}

/// Lowercase word tokens plus camel subtoken parts, in first-seen order.
///
/// Snake compounds survive whole (they name symbols); camelCase splits
/// into words only, since the glued lowercase never occurs in code.
#[must_use]
pub fn tokens_with_camel_subtokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '-')) {
        if raw.is_empty() {
            continue;
        }
        if raw.contains('_') {
            let compound = raw.to_lowercase().replace('-', " ");
            let compound = compound.split_whitespace().collect::<Vec<_>>().join(" ");
            if !compound.is_empty() {
                out.push(compound.replace(' ', "_"));
            }
        }
        let word = raw.replace(['_', '-'], " ");
        for piece in word.split_whitespace() {
            let lower = piece.to_lowercase();
            if !lower.is_empty() {
                out.push(lower.clone());
            }
            for sub in split_camel_token(piece) {
                let sub = sub.to_lowercase();
                if sub != lower && !sub.is_empty() {
                    out.push(sub);
                }
            }
        }
    }
    out
}

/// True when the trimmed query is an exact id lookup.
#[must_use]
pub fn is_exact_id_query(query: &str) -> bool {
    let q = query.trim();
    !q.is_empty() && q.starts_with("symbol_id:")
}
