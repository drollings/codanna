//! Verbatim grounding of model-suggested search terms.
//!
//! A model reply proposing identifiers or phrases keeps only terms
//! that occur verbatim in the context it was shown, so suggestions can
//! never steer recall toward unseen vocabulary. Nothing here caches,
//! judges relevance, or steers routing.

use crate::query::significant_terms;

use super::evidence::EXPLAIN_NAME_TERMS;
use super::synthesize::split_terms;

/// Keep response terms that occur verbatim in the cited context.
/// Significant terms minus routing noise, plus case-carrying short
/// tokens the vocabulary drops; every survivor names something the
/// retriever actually showed the model.
#[must_use]
pub fn ground_terms(reply: &str, context: &str) -> Vec<String> {
    let lower = context.to_lowercase();
    let mut out: Vec<String> = split_terms(reply)
        .into_iter()
        .flat_map(|token| {
            let mut atoms = significant_terms(&token);
            // Path identities keep their whole shape when shown verbatim;
            // atoms still serve recall, the whole serves routing.
            if token.contains('/') && lower.contains(&token.to_lowercase()) {
                atoms.push(token.to_lowercase());
            }
            atoms
        })
        .filter(|term| term.len() >= 2 && lower.contains(term.as_str()))
        .collect();
    for token in reply.split(|c: char| !(c.is_alphanumeric() || c == '_')) {
        let lowered = token.to_lowercase();
        if token.len() >= 2
            && token != lowered.as_str()
            && !out.iter().any(|kept| kept == &lowered)
            && lower.contains(&lowered)
        {
            out.push(lowered);
        }
    }
    out.sort();
    out.dedup();
    out.truncate(EXPLAIN_NAME_TERMS);
    out
}

/// Keep suggested phrases that occur verbatim in the cited context,
/// plus their significant atoms.
#[must_use]
pub fn ground_phrases(reply: &str, context: &str) -> Vec<String> {
    let lower = context.to_lowercase();
    let mut out = Vec::new();
    for piece in reply.split([',', '\n']) {
        let phrase = piece.split_whitespace().collect::<Vec<_>>().join(" ");
        if phrase.len() < 2
            || phrase.len() > 64
            || !phrase
                .chars()
                .all(|c| c.is_alphanumeric() || matches!(c, ' ' | '_' | '-' | '.' | '/'))
        {
            continue;
        }
        if !lower.contains(phrase.to_lowercase().as_str()) {
            continue;
        }
        if phrase.contains('/') {
            out.push(phrase.to_lowercase());
        }
        out.extend(
            significant_terms(&phrase)
                .into_iter()
                .filter(|term| term.len() >= 2),
        );
    }
    out.sort();
    out.dedup();
    out.truncate(EXPLAIN_NAME_TERMS);
    out
}
