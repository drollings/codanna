//! Dormant rerank seam: Codanna prompt/listing dialect and route gate.
//!
//! Live serving keeps reranking structurally disabled:
//! `adapter::live::build_engine` always calls `.without_chat_reranker()`.
//! This module owns the single Codanna keep-all rerank policy over the
//! shared [`ChatTransport`] for direct/calibration callers: a 1-based
//! listing, strict full/partial position parsing, keep-all gaps, and the
//! route-eligibility gate. Enabling rerank on the live path requires a
//! separate calibration and authorization milestone; no confidence score
//! or model label authorizes a rerank dial here.

use fluent_grounding::grounded::{
    EvidenceRecord, Gap, GapKind, Plan, Query, RerankFuture, RerankGate,
};
use fluent_llm::chat_transport::ChatTransport;

use crate::explain::adapter::payload::CodannaPayloadCodec;
use crate::explain::adapter::prompts::PromptFacts;
use crate::explain::evidence::EvidenceItem;

/// System prompt for keep-all rerank: positions only.
pub const RERANK_SYSTEM: &str = "You rank code search results. Reply with ONLY a comma-separated list of the given numbers, most relevant first. No other text.";

/// Rerank listing over served rows: positions with citation identity and
/// deterministic signals (judge label, rung, freshness) so the model
/// orchestrates them instead of guessing from names alone.
#[must_use]
pub fn rerank_listing(items: &[EvidenceItem]) -> String {
    let mut listing = String::new();
    for (index, item) in items.iter().enumerate() {
        let head = item
            .signature
            .lines()
            .next()
            .filter(|line| !line.trim().is_empty())
            .map(str::trim)
            .unwrap_or_else(|| {
                item.doc
                    .lines()
                    .next()
                    .map(str::trim)
                    .unwrap_or("(no summary indexed)")
            });
        let (label, rung) = match &item.judge {
            Some(mark) => (mark.label.as_str(), mark.rung.as_str()),
            None => ("unjudged", "deterministic"),
        };
        listing.push_str(&format!(
            "{}. `{} :: {}` — {} [judge: {}, rung: {}, {}]\n",
            index + 1,
            item.file,
            item.symbol,
            head,
            label,
            rung,
            item.freshness.as_str()
        ));
    }
    listing
}

/// Rerank user message: intent-scoped relevance over the listing, capped
/// to the evidence budget like serving.
#[must_use]
pub fn rerank_user_message(query: &str, intent_label: &str, listing: &str) -> String {
    crate::decision::truncate_excerpt(
        &format!(
            "Question: {query}\nIntent: {intent_label}\nResults:\n{listing}\nRank all numbers by relevance to the intent."
        ),
        crate::explain::synthesize::EXPLAIN_EVIDENCE_BUDGET_CHARS,
    )
}

/// Full rerank prompt over generic evidence records: native listing plus
/// system instruction in one user message.
#[must_use]
pub fn rerank_prompt(query: &str, intent_label: &str, records: &[EvidenceRecord]) -> String {
    let items: Vec<EvidenceItem> = records
        .iter()
        .map(CodannaPayloadCodec::item_for_rank)
        .collect();
    format!(
        "{RERANK_SYSTEM}\n\n{}",
        rerank_user_message(query, intent_label, &rerank_listing(&items))
    )
}

/// Parse a ranking reply into zero-based positions. Valid only when the
/// reply names exactly the positions 1..=count, each once, in some order.
/// Anything else (prose, missing or duplicate positions) declines: an
/// unconstrained reply must never move evidence.
#[must_use]
pub fn parse_ranking(reply: &str, count: usize) -> Option<Vec<usize>> {
    if count == 0 {
        return None;
    }
    let mut seen = vec![false; count];
    let mut order = Vec::with_capacity(count);
    let mut current = String::new();
    let flush = |num: &str, seen: &mut [bool], order: &mut Vec<usize>| -> bool {
        if num.is_empty() {
            return true;
        }
        let Ok(position) = num.parse::<usize>() else {
            return false;
        };
        if position < 1 || position > seen.len() || seen[position - 1] {
            return false;
        }
        seen[position - 1] = true;
        order.push(position - 1);
        true
    };
    for ch in reply.chars() {
        if ch.is_ascii_digit() {
            current.push(ch);
        } else if !flush(&current, &mut seen, &mut order) {
            return None;
        } else {
            current.clear();
        }
    }
    if !flush(&current, &mut seen, &mut order) {
        return None;
    }
    if order.len() != count || seen.iter().any(|used| !used) {
        return None;
    }
    Some(order)
}

/// Partial ranking: a shape-pure reply (digits, commas, whitespace only)
/// naming a distinct in-range subset, in order. Models commonly omit rows
/// they judge irrelevant; the unmentioned tail keeps its deterministic
/// order. Prose-shaped replies never qualify — a number mentioned in a
/// sentence is not a ranking.
#[must_use]
pub fn parse_ranking_partial(reply: &str, count: usize) -> Option<Vec<usize>> {
    if count == 0 {
        return None;
    }
    let trimmed = reply.trim().trim_end_matches('.');
    if trimmed.is_empty()
        || !trimmed
            .chars()
            .all(|c| c.is_ascii_digit() || c == ',' || c.is_whitespace())
    {
        return None;
    }
    let mut order: Vec<usize> = Vec::new();
    let mut seen = vec![false; count];
    for piece in trimmed.split(',') {
        let piece = piece.trim();
        if piece.is_empty() {
            continue;
        }
        let position: usize = piece.parse().ok()?;
        if position < 1 || position > count || seen[position - 1] {
            return None;
        }
        seen[position - 1] = true;
        order.push(position - 1);
    }
    if order.is_empty() {
        return None;
    }
    // Unmentioned rows keep deterministic relative order at the tail.
    order.extend((0..count).filter(|index| !seen[*index]));
    Some(order)
}

/// Optional rerank gate: the native route eligibility.
///
/// One governed rerank dial is earned only for recall (`recall_rung`) or
/// list-only pools with more than one row, and only when chat is enabled.
/// Mirrors the native finish gate exactly; no hidden rerank dials, and no
/// producer confidence or judge label participates in the decision.
pub struct CodannaRerankGate {
    disabled: bool,
    recall_rung: Option<String>,
    list_only: bool,
}

impl CodannaRerankGate {
    /// Build from the request route facts (test/calibration seam; live
    /// serving keeps reranking structurally disabled via
    /// `GroundedEngine::builder().without_chat_reranker()`).
    #[must_use]
    pub fn new(disabled: bool, recall_rung: Option<String>, list_only: bool) -> Self {
        Self {
            disabled,
            recall_rung,
            list_only,
        }
    }
}

impl RerankGate for CodannaRerankGate {
    fn allow(&self, _query: &Query, _plan: &Plan, records: &[EvidenceRecord]) -> bool {
        !self.disabled && (self.recall_rung.is_some() || self.list_only) && records.len() > 1
    }
}

/// Run one bounded keep-all rerank turn over the shared transport.
///
/// Fewer than two rows make zero dials. Invalid replies preserve
/// deterministic order with a named model-fault gap; transport faults are
/// named without retrying beyond the shared transport's own policy.
pub(crate) fn rerank<'a>(
    transport: &'a ChatTransport,
    query: &str,
    intent_label: &str,
    records: &[EvidenceRecord],
    budget_chars: usize,
    abort: fluent_concurrency::stream::StreamAbort,
) -> RerankFuture<'a> {
    if records.len() < 2 {
        return Box::pin(async move { (None, Vec::new()) });
    }
    let prompt = rerank_prompt(query, intent_label, records);
    let messages = vec![fluent_llm::protocol::ChatMessage {
        role: "user".to_string(),
        content: prompt,
    }];
    let len = records.len();
    Box::pin(async move {
        match transport
            .send_capped_messages_with_abort(&messages, budget_chars, abort)
            .await
        {
            Ok((reply, _)) => {
                if let Some(order) =
                    parse_ranking(&reply, len).or_else(|| parse_ranking_partial(&reply, len))
                {
                    (Some(order), Vec::new())
                } else {
                    (
                        None,
                        vec![Gap::new(
                            GapKind::new(GapKind::MODEL_FAULT),
                            "invalid rerank reply; deterministic order kept",
                        )],
                    )
                }
            }
            Err(_) => (
                None,
                vec![Gap::new(
                    GapKind::new(GapKind::MODEL_FAULT),
                    "rerank transport fault; deterministic order kept",
                )],
            ),
        }
    })
}

/// Convenience adapter for the governed chat stage: rerank over its
/// immutable request facts and transport.
pub(crate) fn rerank_for_stage<'a>(
    transport: &'a ChatTransport,
    facts: &PromptFacts,
    records: &[EvidenceRecord],
    budget_chars: usize,
    abort: fluent_concurrency::stream::StreamAbort,
) -> RerankFuture<'a> {
    rerank(
        transport,
        facts.query(),
        facts.intent_label(),
        records,
        budget_chars,
        abort,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranking_parser_is_one_based_while_generic_is_zero_based() {
        assert_eq!(parse_ranking("3, 1, 2", 3), Some(vec![2, 0, 1]));
        assert_eq!(parse_ranking("2,1", 2), Some(vec![1, 0]));
        assert_eq!(parse_ranking("the first one", 2), None);
        assert_eq!(parse_ranking("1, 3", 3), None);
        assert_eq!(parse_ranking("1, 1, 2", 3), None);
        assert_eq!(parse_ranking("1, 5", 2), None);
        assert_eq!(parse_ranking("", 2), None);
        assert_eq!(parse_ranking("1", 0), None);
        assert_eq!(
            fluent_llm::pack::parse_permutation("3, 1, 2", 3),
            None,
            "generic zero-based parser rejects the one-based dialect"
        );

        assert_eq!(parse_ranking_partial("2, 1", 3), Some(vec![1, 0, 2]));
        assert_eq!(parse_ranking_partial("3,1,2.", 3), Some(vec![2, 0, 1]));
        assert_eq!(parse_ranking_partial("1,2,3,5,9", 8), None);
        assert_eq!(parse_ranking_partial("items 1 and 3 look best", 3), None);
        assert_eq!(parse_ranking_partial("1,1,2", 3), None);
        assert_eq!(parse_ranking_partial("9", 3), None);
        assert_eq!(parse_ranking_partial("", 3), None);
    }
}
