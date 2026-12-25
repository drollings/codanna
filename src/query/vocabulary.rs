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

/// Extended generic-noun filter for the calibrated structural witness tiers
/// and rank-local weighted coverage: adds generic container/action ordinals
/// such as `file`/`files`/`used`/`change` without changing the legacy
/// `subject_matches` field's compatibility stoplist. Provisional task-value
/// heuristic.
#[must_use]
pub fn is_generic_structural_term(term: &str) -> bool {
    is_generic_subject_term(term)
        || matches!(
            term,
            "file" | "files" | "used" | "change" | "changes" | "changed" | "changing"
        )
}

/// True for a generic how-to frame word that carries no action or object.
#[must_use]
pub fn is_procedure_frame(term: &str) -> bool {
    PROCEDURE_FRAME_TERMS.contains(&term)
}

/// Generic code nouns name the kind of thing being asked about rather than
/// a distinctive target. Provisional task-value heuristic subject to
/// calibration: counting them as structured subject witnesses lets generic
/// rows displace the actual mechanism witness. One shared predicate; no
/// per-module stop-list copies.
#[must_use]
pub fn is_generic_subject_term(term: &str) -> bool {
    matches!(
        term,
        "new"
            | "disk"
            | "query"
            | "index"
            | "indices"
            | "read"
            | "reads"
            | "write"
            | "writes"
            | "code"
            | "data"
            | "path"
            | "paths"
            | "use"
            | "line"
            | "lines"
            | "name"
            | "names"
            | "type"
            | "types"
            | "value"
            | "values"
            | "module"
            | "modules"
            | "function"
            | "functions"
            | "method"
            | "methods"
            | "struct"
            | "structs"
            | "class"
            | "classes"
    )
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

/// True only for an explicit how-to phrase (no generic-term arm).
/// Stricter than [`is_procedure_frame_query`]: gates that must never
/// fire on a bare procedure term (for example "what does X do") use
/// this shape instead.
#[must_use]
pub fn has_howto_phrase(query: &str) -> bool {
    let lower = format!(" {} ", query.to_lowercase());
    HOWTO_PHRASES.iter().any(|phrase| lower.contains(phrase))
}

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

/// True when any term is an exact test/fixture ask word. Whole-term
/// matching only: `bound`, `inbound`, and `testing` are not asks. The
/// one owner shared by production-preference ranking and loop admission.
#[must_use]
pub fn query_asks_for_tests(terms: &[String]) -> bool {
    terms.iter().any(|term| {
        matches!(
            term.to_lowercase().as_str(),
            "test"
                | "tests"
                | "fixture"
                | "fixtures"
                | "example"
                | "examples"
                | "benchmark"
                | "benchmarks"
                | "generated"
        )
    })
}

/// True when the trimmed query is an exact id lookup.
#[must_use]
pub fn is_exact_id_query(query: &str) -> bool {
    let q = query.trim();
    !q.is_empty() && q.starts_with("symbol_id:")
}

/// Byte spans that focus extraction must never split: backticked code,
/// double/single-quoted identifiers, and URLs. Spans cover the delimiters.
fn protected_spans(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'`' {
            if let Some(rel) = text[i + 1..].find('`') {
                let end = i + 1 + rel + 1;
                spans.push((i, end));
                i = end;
                continue;
            }
            spans.push((i, text.len()));
            break;
        }
        if b == b'"' {
            let mut j = i + 1;
            let mut escaped = false;
            while j < bytes.len() {
                if escaped {
                    escaped = false;
                    j += 1;
                    continue;
                }
                if bytes[j] == b'\\' {
                    escaped = true;
                    j += 1;
                    continue;
                }
                if bytes[j] == b'"' {
                    j += 1;
                    break;
                }
                j += 1;
            }
            spans.push((i, j));
            i = j;
            continue;
        }
        if b == b'\'' {
            let prev_alnum = i > 0
                && text[..i]
                    .chars()
                    .next_back()
                    .is_some_and(char::is_alphanumeric);
            let next_alnum = text[i + 1..]
                .chars()
                .next()
                .is_some_and(char::is_alphanumeric);
            if !prev_alnum && !next_alnum {
                if let Some(rel) = text[i + 1..].find('\'') {
                    let end = i + 1 + rel + 1;
                    spans.push((i, end));
                    i = end;
                    continue;
                }
            }
        }
        if text[i..].starts_with("http://") || text[i..].starts_with("https://") {
            let mut j = i;
            while j < bytes.len()
                && !bytes[j].is_ascii_whitespace()
                && !matches!(bytes[j], b'"' | b'\'' | b'<' | b'>')
            {
                j += 1;
            }
            spans.push((i, j));
            i = j;
            continue;
        }
        i += text[i..].chars().next().map_or(1, char::len_utf8);
    }
    spans
}

fn inside_spans(spans: &[(usize, usize)], index: usize) -> bool {
    spans
        .iter()
        .any(|(start, end)| index >= *start && index < *end)
}

/// True when a clause carries an explicit interrogative shape: a question
/// mark or a whole-word interrogative token. Pure and script-safe.
pub(crate) fn is_explicit_interrogative(text: &str) -> bool {
    if text.contains('?') || text.contains('？') {
        return true;
    }
    let tokens = tokens_with_camel_subtokens(&text.to_lowercase());
    tokens.iter().any(|token| {
        matches!(
            token.as_str(),
            "which" | "what" | "how" | "where" | "why" | "who" | "whom" | "whose" | "when"
        )
    })
}

/// Interrogative/relative tokens that can open a narrow final clause.
const CLAUSE_INTERROGATIVE_TOKENS: &[&str] =
    &["where", "what", "which", "how", "who", "why", "when"];

/// True when the interrogative token at `start` is preceded by a clause
/// delimiter: punctuation, a sentence boundary, or a nearby `and`/`of`
/// conjunction (at most four intervening words). Pure over the prefix text.
fn interrogative_boundary_allowed(prefix: &str) -> bool {
    let trimmed = prefix.trim_end();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.ends_with(|c: char| {
        matches!(
            c,
            ',' | ';' | ':' | '.' | '!' | '?' | '—' | '–' | '-' | '\n'
        )
    }) {
        return true;
    }
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    let start = words.len().saturating_sub(5);
    for word in &words[start..] {
        let cleaned = word.trim_matches(|c: char| !c.is_alphanumeric());
        if cleaned.eq_ignore_ascii_case("and")
            || cleaned.eq_ignore_ascii_case("of")
            || word.ends_with(',')
            || word.ends_with(';')
            || word.ends_with(':')
        {
            return true;
        }
    }
    false
}

/// Generalized focus extraction: a long/instruction-like preamble can hide
/// a final explicit interrogative clause after a sentence, dash, or colon
/// boundary. Never splits inside `::` citations, URLs, quoted identifiers,
/// or backticked code, and never focuses short queries. Unlike
/// [`focus_query`], boundaries include sentence and dash delimiters and the
/// final clause is chosen from the right. Pure over the query text.
#[must_use]
pub fn focus_clause(query: &str) -> Option<&str> {
    focus_clause_with_interrogative(query, false)
}

/// Focus extraction with the optional interrogative-token boundary
/// extension (disabled reproduces [`focus_clause`] exactly).
#[must_use]
pub fn focus_clause_with_interrogative(query: &str, interrogative_enabled: bool) -> Option<&str> {
    let trimmed = query.trim();
    if trimmed.len() < 80 {
        return None;
    }
    let protected = protected_spans(trimmed);
    let mut boundaries: Vec<usize> = Vec::new();
    let chars: Vec<(usize, char)> = trimmed.char_indices().collect();
    for (position, (index, ch)) in chars.iter().copied().enumerate() {
        if inside_spans(&protected, index) {
            continue;
        }
        let next = chars.get(position + 1).map(|(_, c)| *c);
        if matches!(ch, '.' | '!' | '?') && next.is_none_or(char::is_whitespace) {
            boundaries.push(index + ch.len_utf8());
            continue;
        }
        if ch == ':' {
            let prev = trimmed[..index].chars().next_back();
            if prev == Some(':') || next == Some(':') {
                continue;
            }
            if next.is_some_and(char::is_whitespace) {
                boundaries.push(index + 1);
            }
            continue;
        }
        if matches!(ch, '—' | '–') {
            boundaries.push(index + ch.len_utf8());
            continue;
        }
        if ch == '-' {
            let prev = trimmed[..index].chars().next_back();
            let spaced_dash = prev.is_some_and(char::is_whitespace)
                && next.is_some_and(|c| c.is_whitespace() || c == '-');
            let double_dash = prev == Some('-')
                && trimmed[..index - 1]
                    .chars()
                    .next_back()
                    .is_some_and(char::is_whitespace);
            if spaced_dash || double_dash {
                boundaries.push(index + 1);
            }
            continue;
        }
        if ch == '\n' {
            boundaries.push(index + 1);
        }
    }
    if interrogative_enabled {
        let mut index = 0usize;
        while index < trimmed.len() {
            let Some(ch) = trimmed[index..].chars().next() else {
                break;
            };
            if ch.is_alphanumeric() || ch == '_' {
                let start = index;
                let mut end = index + ch.len_utf8();
                while end < trimmed.len() {
                    let Some(next) = trimmed[end..].chars().next() else {
                        break;
                    };
                    if next.is_alphanumeric() || next == '_' {
                        end += next.len_utf8();
                    } else {
                        break;
                    }
                }
                if !inside_spans(&protected, start) {
                    let token = trimmed[start..end].to_lowercase();
                    let prev = trimmed[..start].chars().next_back();
                    let next = trimmed[end..].chars().next();
                    let token_boundary =
                        |c: char| !(c.is_alphanumeric() || matches!(c, '_' | '.' | '/' | ':'));
                    if CLAUSE_INTERROGATIVE_TOKENS.contains(&token.as_str())
                        && prev.is_none_or(token_boundary)
                        && next.is_none_or(token_boundary)
                        && interrogative_boundary_allowed(&trimmed[..start])
                    {
                        boundaries.push(start);
                    }
                }
                index = end;
            } else {
                index += ch.len_utf8();
            }
        }
    }
    for boundary in boundaries.into_iter().rev() {
        let suffix = trimmed[boundary..].trim();
        if suffix.len() < 8 || suffix.len() * 2 >= trimmed.len() {
            continue;
        }
        if !is_explicit_interrogative(suffix) {
            continue;
        }
        if significant_terms(suffix).len() < 2 {
            continue;
        }
        return Some(suffix);
    }
    None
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

/// All whole-token match forms of one term: the lowercased term itself plus
/// its stem roots, first-seen order and deduplicated. One derivation serves
/// docs scoring, rank grouping, and row matching; the shared gate keeps its
/// own contract untouched.
#[must_use]
pub fn term_forms(term: &str) -> Vec<String> {
    let lower = term.to_lowercase();
    let mut forms = vec![lower];
    for stem in stem_variants(term) {
        if stem.len() >= 3 && !forms.contains(&stem) {
            forms.push(stem);
        }
    }
    forms
}

/// Alias of [`term_forms`] for code/prose tokens; both sides use the same
/// morphological derivation.
#[must_use]
pub fn token_forms(token: &str) -> Vec<String> {
    term_forms(token)
}

/// Whole-word token forms of a text: camel/snake-aware tokens plus their
/// stem aliases. Row-side stems let inflected code tokens match root terms
/// without any substring matching.
#[must_use]
pub fn text_token_forms(text: &str) -> std::collections::HashSet<String> {
    let base = tokens_with_camel_subtokens(text);
    let mut tokens: std::collections::HashSet<String> = base.iter().cloned().collect();
    for token in &base {
        tokens.extend(stem_variants(token));
    }
    tokens
}

/// True when a lowercased term is present as an already-expanded whole
/// token: no query-side stem expansion and never a substring.
#[must_use]
pub fn whole_token_match(term: &str, tokens: &std::collections::HashSet<String>) -> bool {
    tokens.contains(&term.to_lowercase())
}

/// True when any form of `term` (term or stem alias) is in an expanded token
/// set. Used by docs coverage and heading focus.
#[must_use]
pub fn term_grounded_in_forms(term: &str, tokens: &std::collections::HashSet<String>) -> bool {
    term_forms(term).iter().any(|form| tokens.contains(form))
}

/// Group query terms whose form sets overlap by stem. Each group is counted
/// at most once by coverage, so one word (`settings`) never inflates atoms
/// as several (`settings`, `setting`, `sett`).
#[must_use]
pub fn query_term_groups(terms: &[String]) -> Vec<std::collections::HashSet<String>> {
    let mut groups: Vec<std::collections::HashSet<String>> = Vec::new();
    for term in terms {
        let forms: std::collections::HashSet<String> = term_forms(term).into_iter().collect();
        if let Some(group) = groups.iter_mut().find(|group| !group.is_disjoint(&forms)) {
            group.extend(forms);
        } else {
            groups.push(forms);
        }
    }
    groups
}

/// Whole-word morphological matching between one term and one token.
///
/// Exact tokens, plural/inflection stems, and derivational prefixes only:
/// substring containment would let `blast` match the parser tag `ast` and
/// `client` match the CLI tag `cli`. Short roots require an exact stem match
/// so their prefixes cannot fire on unrelated words.
#[must_use]
pub fn term_matches_token(term: &str, token: &str) -> bool {
    let token = token.to_lowercase();
    let term = term.to_lowercase();
    if token == term {
        return true;
    }
    let term_stems = stem_variants(&term);
    if term_stems.iter().any(|stem| stem == &token) {
        return true;
    }
    let token_stems = stem_variants(&token);
    if token_stems.iter().any(|stem| stem == &term) {
        return true;
    }
    const MIN_PREFIX: usize = 4;
    if term.chars().count() >= MIN_PREFIX && token.starts_with(&term) {
        return true;
    }
    if token.chars().count() >= MIN_PREFIX && term.starts_with(&token) {
        return true;
    }
    for token_form in std::iter::once(&token).chain(token_stems.iter()) {
        for term_form in std::iter::once(&term).chain(term_stems.iter()) {
            if token_form == term_form {
                return true;
            }
            let token_len = token_form.chars().count();
            let term_len = term_form.chars().count();
            if token_len >= MIN_PREFIX
                && term_len >= MIN_PREFIX
                && (token_form.starts_with(term_form.as_str())
                    || term_form.starts_with(token_form.as_str()))
            {
                return true;
            }
        }
    }
    false
}

/// Minimum character length of a materialized identifier segment.
pub const MIN_IDENTIFIER_SEGMENT_CHARS: usize = 2;
/// Maximum character length of one identifier segment.
pub const MAX_IDENTIFIER_SEGMENT_CHARS: usize = 32;
/// Maximum distinct segments emitted for one symbol/file name.
pub const MAX_IDENTIFIER_SEGMENTS: usize = 12;

/// True for Unicode combining marks stripped during search normalization.
fn is_combining_mark(c: char) -> bool {
    matches!(
        c as u32,
        0x0300..=0x036F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE20..=0xFE2F
    )
}

/// Fold common precomposed Latin diacritics to their base letter so
/// normalization works without an external Unicode-normalization crate.
fn fold_latin_diacritic(c: char) -> char {
    match c {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => 'a',
        'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' => 'c',
        'ď' | 'đ' => 'd',
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => 'e',
        'ğ' => 'g',
        'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' | 'ı' => 'i',
        'ł' => 'l',
        'ñ' | 'ń' | 'ņ' | 'ň' | 'ŉ' => 'n',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'ō' | 'ŏ' | 'ő' => 'o',
        'ř' => 'r',
        'ś' | 'ŝ' | 'ş' | 'š' => 's',
        'ţ' | 'ť' | 'ț' => 't',
        'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => 'u',
        'ý' | 'ÿ' | 'ŷ' => 'y',
        'ź' | 'ż' | 'ž' => 'z',
        other => other,
    }
}

/// Normalize one search token for case/diacritic-insensitive matching.
///
/// Applies Unicode-aware lowercasing, strips combining marks, and folds
/// common precomposed Latin diacritics while preserving identifier
/// separators (`_`, `-`, `.`) for exact/prefix channels. Never panics on
/// short or multi-byte input.
#[must_use]
pub fn normalize_search_token(token: &str) -> String {
    token
        .trim()
        .chars()
        .flat_map(char::to_lowercase)
        .filter(|c| !is_combining_mark(*c))
        .map(fold_latin_diacritic)
        .collect()
}

/// Split a symbol/file/path name into lowercased identifier segments.
///
/// Handles camelCase/PascalCase, acronym runs, snake/kebab/dotted/slashed
/// names, and keeps digits glued to their word. Segments are bounded and
/// deduplicated in first-seen order; digit-only and too-short/too-long
/// fragments are dropped. One owner for index materialization, search,
/// and vocabulary tests.
#[must_use]
pub fn split_identifier_segments(name: &str) -> Vec<String> {
    use std::collections::HashSet;

    if name.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for run in name.split(|c: char| !c.is_alphanumeric()) {
        if run.is_empty() {
            continue;
        }
        for part in split_camel_token(run) {
            let segment = normalize_search_token(&part);
            let length = segment.chars().count();
            if !(MIN_IDENTIFIER_SEGMENT_CHARS..=MAX_IDENTIFIER_SEGMENT_CHARS).contains(&length) {
                continue;
            }
            if segment.chars().all(|c| c.is_numeric()) {
                continue;
            }
            if seen.insert(segment.clone()) {
                out.push(segment);
                if out.len() >= MAX_IDENTIFIER_SEGMENTS {
                    return out;
                }
            }
        }
    }
    out
}

/// Candidate lookup keys for a normalized prose/identifier word.
///
/// The word itself is always first; light English plural folding adds the
/// singular candidate(s). Unambiguous `-es` clusters strip two characters,
/// ambiguous `-ches/-ses/-zes/-oes` emit both strips, and bare `-s`
/// plurals strip one; singletons ending `-ss` never strip. Pure and
/// bounded by the input length.
#[must_use]
pub fn segment_lookup_variants(word: &str) -> Vec<String> {
    let normalized = normalize_search_token(word);
    let chars: Vec<char> = normalized.chars().collect();
    let length = chars.len();
    let mut out = vec![normalized.clone()];
    let mut push = |end: usize| {
        let candidate: String = chars.iter().take(end).collect();
        if !candidate.is_empty() && !out.contains(&candidate) {
            out.push(candidate);
        }
    };
    if normalized.ends_with("xes")
        || normalized.ends_with("shes")
        || normalized.ends_with("sses")
        || normalized.ends_with("zzes")
    {
        if length >= 5 {
            push(length - 2);
        }
    } else if normalized.ends_with("ches")
        || normalized.ends_with("ses")
        || normalized.ends_with("zes")
        || normalized.ends_with("oes")
    {
        if length >= 5 {
            push(length - 2);
        }
        if length >= 5 {
            push(length - 1);
        }
    } else if normalized.ends_with('s') && !normalized.ends_with("ss") && length >= 5 {
        push(length - 1);
    }
    out
}

/// True when a token as typed looks like a deliberate code identifier
/// (snake_case, embedded digit, or an internal/acronym uppercase) rather
/// than a plain dictionary word. Leading-capital-only prose is not
/// distinctive.
#[must_use]
pub fn is_distinctive_identifier(token: &str) -> bool {
    let mut chars = token.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if first == '_' || first.is_numeric() {
        return true;
    }
    chars.any(|c| c == '_' || c.is_numeric() || c.is_uppercase())
}

/// Extract bounded search terms from a natural-language/code query.
///
/// Preserves compound identifiers alongside camel/snake splits, filters
/// fillers through [`is_filler`], and adds shared morphological forms via
/// [`term_forms`]. First-seen order, deduplicated, capped by [`TERM_CAP`].
#[must_use]
pub fn extract_search_terms(query: &str) -> Vec<String> {
    use std::collections::HashSet;

    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for token in tokens_with_camel_subtokens(query) {
        let normalized = normalize_search_token(&token);
        if normalized.is_empty() || is_filler(&normalized) {
            continue;
        }
        for form in term_forms(&normalized) {
            if is_filler(&form) {
                continue;
            }
            if seen.insert(form.clone()) {
                out.push(form);
                if out.len() >= TERM_CAP {
                    return out;
                }
            }
        }
    }
    out
}
