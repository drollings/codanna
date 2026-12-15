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

/// Rule-based English lemmas for one term (trial): verb/noun/adjective
/// readings from spacy-rs's embedded tables — no model, no downloads,
/// no dials. ASCII-alphabetic terms only: non-English text never reaches
/// the English tables and keeps the stem path. Returns distinct lemmas
/// of three or more characters that differ from the surface form; empty
/// when nothing fires, and callers keep the stem variants regardless, so
/// a silent lemmatizer degrades to today's behaviour, never worse.
#[must_use]
pub fn lemma_variants(term: &str) -> Vec<String> {
    if term.len() > 32 || !term.bytes().all(|b| b.is_ascii_alphabetic()) {
        return Vec::new();
    }
    static LEMMATIZER: std::sync::OnceLock<spacy_rs::lemmatizer::Lemmatizer> =
        std::sync::OnceLock::new();
    let lemmatizer =
        LEMMATIZER.get_or_init(spacy_rs::lemmatizer::Lemmatizer::english_rule);
    let lower = term.to_lowercase();
    let mut out = Vec::new();
    for pos in [
        spacy_rs::labels::Upos::Verb,
        spacy_rs::labels::Upos::Noun,
        spacy_rs::labels::Upos::Adj,
    ] {
        for lemma in lemmatizer.lemmatize(&lower, pos, 0) {
            let lemma = lemma.to_lowercase();
            if lemma.len() >= 3 && lemma != lower && !out.contains(&lemma) {
                out.push(lemma);
            }
        }
    }
    out
}

/// True for filler atoms, digits, and short fragments.
#[must_use]
pub fn is_filler(term: &str) -> bool {
    // Byte length, deliberately: for CJK scripts the tokenizer emits
    // single characters (3 bytes each), and those singles are load-bearing
    // query terms — counting characters would drop every one of them and
    // leave pure-CJK questions termless. For ASCII the two measures agree.
    // Measured on the bench (batch9): char-counting changed nothing on the
    // deterministic arm and cost a rank on a Russian paraphrase, so the
    // byte rule stands until CJK gets real multi-char tokenization.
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


#[cfg(test)]
mod lemma_trial_tests {
    use super::lemma_variants;

    #[test]
    fn lemmas_fire_on_english_verbs_and_nouns() {
        let indexing = lemma_variants("indexing");
        assert!(
            indexing.contains(&"index".to_string()),
            "indexing -> index, got {indexing:?}"
        );
        let decisions = lemma_variants("decisions");
        assert!(
            decisions.contains(&"decision".to_string()),
            "decisions -> decision, got {decisions:?}"
        );
    }

    #[test]
    fn lemmas_stay_silent_off_english() {
        assert!(lemma_variants("конфигурации").is_empty());
        assert!(lemma_variants("設定").is_empty());
        assert!(lemma_variants("resolve_symbol_or_id").is_empty());
        assert!(lemma_variants("reinventing").iter().all(|l| l.len() >= 3));
    }
}
