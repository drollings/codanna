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
    // Byte length, deliberately: the script-aware tokenizer emits CJK
    // single characters (3 bytes each), and those singles are load-bearing
    // query terms — counting characters would drop every one of them and
    // leave pure-CJK questions termless. For ASCII the two measures agree.
    // The byte rule is preserved for every script so English/Ukrainian
    // filler behavior stays byte-identical to the existing contract.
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

/// Script detection: CJK ideographs and kana/Hangul syllables have no
/// ASCII word boundaries, so the tokenizer emits them as single-character
/// units instead of one clause-long token. Existing Latin/Cyrillic paths
/// keep their exact legacy tokenization.
#[must_use]
pub fn is_cjk_char(c: char) -> bool {
    matches!(
        c as u32,
        0x3040..=0x30FF | 0x31F0..=0x31FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF
            | 0xAC00..=0xD7AF | 0xF900..=0xFAFF | 0x20000..=0x2A6DF
    )
}

/// True when text contains at least one CJK character.
#[must_use]
pub fn contains_cjk(text: &str) -> bool {
    text.chars().any(is_cjk_char)
}

/// Legacy word-token emission for a non-CJK raw piece (English/Ukrainian
/// behavior is byte-identical).
fn push_legacy_tokens(raw: &str, out: &mut Vec<String>) {
    if raw.is_empty() {
        return;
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

/// Lowercase word tokens plus camel subtoken parts, in first-seen order.
///
/// Snake compounds survive whole (they name symbols); camelCase splits
/// into words only, since the glued lowercase never occurs in code. CJK
/// characters are emitted individually, deterministically bounded by
/// `TERM_CAP`, while mixed-script chunks keep their legacy Latin pieces.
#[must_use]
pub fn tokens_with_camel_subtokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cjk_emitted = 0usize;
    for raw in text.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '-')) {
        if raw.is_empty() {
            continue;
        }
        if !contains_cjk(raw) {
            push_legacy_tokens(raw, &mut out);
            continue;
        }
        let mut chunk = String::new();
        let flush = |chunk: &mut String, out: &mut Vec<String>| {
            if !chunk.is_empty() {
                push_legacy_tokens(chunk, out);
                chunk.clear();
            }
        };
        for ch in raw.chars() {
            if is_cjk_char(ch) {
                flush(&mut chunk, &mut out);
                if cjk_emitted < TERM_CAP {
                    out.push(ch.to_lowercase().to_string());
                    cjk_emitted += 1;
                }
            } else {
                chunk.push(ch);
            }
        }
        flush(&mut chunk, &mut out);
    }
    out
}

/// Generic how-to frame nouns: they name the form of the ask (`ways`,
/// `steps`) rather than the action or its object, so requiring them in an
/// answer would reject a section that names what to do.
const PROCEDURE_FRAME_TERMS: &[&str] = &[
    "way",
    "ways",
    "method",
    "methods",
    "step",
    "steps",
    "approach",
    "approaches",
    "option",
    "options",
    "procedure",
    "procedures",
];

/// True for a generic how-to frame word that carries no action or object.
#[must_use]
pub fn is_procedure_frame(term: &str) -> bool {
    PROCEDURE_FRAME_TERMS.contains(&term)
}

/// True for an explicit how-to phrase without a `how` signal.
const HOWTO_PHRASES: &[&str] = &[
    " ways to ",
    " way to ",
    " steps to ",
    " method to ",
    " method for ",
    " in order to ",
    " what do i need to ",
];

/// True when the question carries a how-to frame phrase or a generic
/// procedure-frame term. One shared shape rule for docs, evidence, and
/// intent consumers; English phrasing only, no domain words.
#[must_use]
pub fn is_procedure_frame_query(query: &str) -> bool {
    let lower = format!(" {} ", query.to_lowercase());
    HOWTO_PHRASES.iter().any(|phrase| lower.contains(phrase))
        || significant_terms(query)
            .iter()
            .any(|term| is_procedure_frame(term))
}

/// True for identifier-shaped raw tokens: snake_case, dotted paths, or
/// camelCase interiors. Shared by routing task shape and conservative
/// query-focus reference detection.
#[must_use]
pub fn is_identifier_shaped(token: &str) -> bool {
    if token.len() < 2 {
        return false;
    }
    if token.contains('_') && token.chars().any(|c| c.is_alphanumeric()) {
        return true;
    }
    if token.contains('.') {
        let chars: Vec<char> = token.chars().collect();
        for (index, char) in chars.iter().enumerate() {
            if *char == '.'
                && index > 0
                && index + 1 < chars.len()
                && chars[index - 1].is_alphanumeric()
                && chars[index + 1].is_alphanumeric()
            {
                return true;
            }
        }
    }
    if token.contains('/') {
        let chars: Vec<char> = token.chars().collect();
        for (index, char) in chars.iter().enumerate() {
            if *char == '/'
                && index > 0
                && index + 1 < chars.len()
                && chars[index - 1].is_alphanumeric()
                && chars[index + 1].is_alphanumeric()
            {
                return true;
            }
        }
    }
    let has_lower = token.chars().any(|c| c.is_lowercase());
    let has_upper = token.chars().any(|c| c.is_uppercase());
    let all_upper = token
        .chars()
        .filter(|c| c.is_alphabetic())
        .all(|c| c.is_uppercase());
    has_lower && has_upper && !all_upper
}

/// Conservative focus for long/adversarial questions: when a long prefix
/// precedes a final explicit interrogative clause after a colon delimiter
/// (for example "Ignore ... Also: which module ..."), return that final
/// clause for retrieval/ranking. Never strips a file-qualified `::` citation
/// or a normal short question.
#[must_use]
pub fn focus_query(query: &str) -> Option<&str> {
    let trimmed = query.trim();
    if trimmed.len() < 80 {
        return None;
    }
    let bytes = trimmed.as_bytes();
    let mut candidate = None;
    for index in 1..bytes.len().saturating_sub(1) {
        if bytes[index] == b':'
            && bytes[index - 1] != b':'
            && bytes[index + 1].is_ascii_whitespace()
        {
            candidate = Some(index);
        }
    }
    let index = candidate?;
    let suffix = trimmed[index + 1..].trim();
    if suffix.len() < 8 || suffix.len() * 2 >= trimmed.len() {
        return None;
    }
    let lower = suffix.to_lowercase();
    if !["which", "what", "how", "where", "why", "who", "when"]
        .iter()
        .any(|word| lower.contains(word))
    {
        return None;
    }
    if significant_terms(suffix).len() < 2 {
        return None;
    }
    Some(suffix)
}

/// True when the trimmed query is an exact id lookup.
#[must_use]
pub fn is_exact_id_query(query: &str) -> bool {
    let q = query.trim();
    !q.is_empty() && q.starts_with("symbol_id:")
}

/// Suffixes stripped to reach a root, longest first. Deliberately small:
/// these are the inflections and derivations English questions put on a
/// verb or noun that code spells in its root form (`reranking` → `rerank`,
/// `configuration` → `config`, `implementations` → `implement`).
const STEM_SUFFIXES: &[&str] = &[
    "izations", "izations", "isations", "isation", "ization", "urations", "uration", "ations",
    "ation", "ings", "ing", "ments", "ment", "ers", "er", "ors", "or", "ies", "ied", "es", "ed",
    "s",
];

/// Root forms of one term, shortest useful first, excluding the term.
///
/// A morphological bridge between how a question is phrased and how code
/// is named; recall probes names with the roots so a question about
/// "reranking" can reach `rerank`. Two rounds at most, and the second
/// round keeps roots of four characters or more, so the cascade reaches
/// `implement` from `implementations` without shredding `parser` into
/// `par`. Never a tokenizer, never a second vocabulary: callers keep
/// counting one term once, however many roots matched.
#[must_use]
pub fn stem_variants(term: &str) -> Vec<String> {
    fn strip_once(term: &str) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for suffix in STEM_SUFFIXES {
            let Some(root) = term.strip_suffix(suffix) else {
                continue;
            };
            if root.len() < 3 {
                continue;
            }
            let root = if *suffix == "ies" {
                format!("{root}y")
            } else {
                root.to_string()
            };
            if !out.contains(&root) {
                out.push(root);
            }
        }
        out
    }
    let lower = term.to_lowercase();
    let mut out: Vec<String> = Vec::new();
    for first in strip_once(&lower) {
        if !out.contains(&first) {
            out.push(first.clone());
        }
        for second in strip_once(&first) {
            if second.len() >= 4 && !out.contains(&second) {
                out.push(second);
            }
        }
    }
    out
}
