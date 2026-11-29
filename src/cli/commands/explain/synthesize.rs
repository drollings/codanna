//! Answer synthesis: local-chat prose over cited evidence, digest fallback.
//!
//! The only serving caller of the chat transport besides the probe.
//! Evidence-only contract: uncited or failed replies degrade to the
//! deterministic digest with a named gap, never to silence.

use crate::config::Settings;
use crate::decision::{ChatClient, ChatFault};
use crate::query::Gap;

use super::evidence::{EvidenceItem, EXPLAIN_ITEM_CHARS};

/// Evidence block cap for one prompt; overflow is labelled, never cut silent.
pub const EXPLAIN_EVIDENCE_BUDGET_CHARS: usize = 2_500;

/// Audit metadata for one model turn; prompts never enter this record.
#[derive(Debug, Clone)]
pub struct ModelAudit {
    /// Model sent to the endpoint.
    pub model: String,
    /// Endpoint host.
    pub host: String,
    /// Fingerprint of the model string.
    pub fingerprint: String,
    /// Redacted, capped chars sent.
    pub sent_chars: usize,
    /// The anonymize hook always applies.
    pub redacted: bool,
}

/// One synthesized answer plus how it was reached.
#[derive(Debug, Clone)]
pub struct Synthesis {
    /// Markdown answer body.
    pub body: String,
    /// Present only when the model composed the body.
    pub model: Option<ModelAudit>,
    /// Degradation note when the digest served instead.
    pub gap: Option<Gap>,
}

/// Compact one item for the prompt; headers carry the citation identity.
fn item_prompt_text(item: &EvidenceItem) -> String {
    let mut out = format!(
        "[{} :: {}] ({}, {})",
        item.file,
        item.symbol,
        item.kind,
        item.freshness.as_str()
    );
    if !item.signature.is_empty() {
        out.push('\n');
        out.push_str(&item.signature);
    }
    if !item.doc.is_empty() {
        let head: Vec<&str> = item.doc.lines().take(3).collect();
        out.push('\n');
        out.push_str(&head.join("\n"));
    }
    if !item.callers.is_empty() {
        out.push_str(&format!("\ncallers: {}", item.callers.join(", ")));
    }
    if !item.callees.is_empty() {
        out.push_str(&format!("\ncallees: {}", item.callees.join(", ")));
    }
    out
}

/// Fit items into the prompt budget; dropped rows count as a gap upstream.
#[must_use]
pub fn prompt_evidence(items: &[EvidenceItem]) -> (String, usize) {
    let mut acc = String::new();
    let mut dropped = 0usize;
    for item in items {
        let text = item_prompt_text(item);
        if !acc.is_empty() && acc.len() + text.len() + 1 > EXPLAIN_EVIDENCE_BUDGET_CHARS {
            dropped += 1;
            continue;
        }
        if !acc.is_empty() {
            acc.push('\n');
        }
        acc.push_str(&text);
    }
    (acc, dropped)
}

/// True when the reply names at least one evidence key.
#[must_use]
pub fn reply_cites_evidence(reply: &str, keys: &[String]) -> bool {
    let lower = reply.to_lowercase();
    keys.iter()
        .filter(|key| !key.trim().is_empty())
        .any(|key| lower.contains(key.to_lowercase().as_str()))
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

/// Advisory rerank over served rows: the chat model orders positions,
/// never content. A valid permutation reorders; anything else serves
/// the deterministic order with a named gap. Keep-all by construction.
#[must_use]
pub fn rerank(
    config: &Settings,
    query: &str,
    items: &[EvidenceItem],
) -> (Option<Vec<usize>>, Option<Gap>) {
    if items.len() < 2 {
        return (None, None);
    }
    let Some(client) = ChatClient::for_settings(config) else {
        return (None, None);
    };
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
        listing.push_str(&format!("{}. `{} :: {}` — {}\n", index + 1, item.file, item.symbol, head));
    }
    let messages = vec![
        fluent_llm::ChatMessage {
            role: "system".to_string(),
            content: "You rank code search results. Reply with ONLY a comma-separated list of the given numbers, most relevant first. No other text.".to_string(),
        },
        fluent_llm::ChatMessage {
            role: "user".to_string(),
            content: crate::decision::truncate_excerpt(
                &format!("Question: {query}\nResults:\n{listing}\nRank all numbers by relevance."),
                EXPLAIN_EVIDENCE_BUDGET_CHARS,
            ),
        },
    ];
    match client.send(&messages) {
        Ok((reply, _audit)) => match parse_ranking(&reply, items.len()) {
            Some(order) => (Some(order), None),
            None => (
                None,
                Some(Gap {
                    kind: "rerank-ignored".to_string(),
                    detail: "model reply was not a valid ranking; serving deterministic order"
                        .to_string(),
                }),
            ),
        },
        Err(fault) => (
            None,
            Some(Gap {
                kind: "chat-degraded".to_string(),
                detail: match fault {
                    ChatFault::Unavailable(_) => "rerank unavailable; serving deterministic order",
                    ChatFault::Rejected(_) => "rerank rejected; serving deterministic order",
                    ChatFault::Timeout(_) => "rerank timed out; serving deterministic order",
                }
                .to_string(),
            }),
        ),
    }
}
/// Deterministic digest over evidence; always available, never dials.
#[must_use]
pub fn deterministic_digest(items: &[EvidenceItem]) -> String {
    let mut out = String::new();
    for item in items {
        out.push_str(&format!("### `{} :: {}`\n", item.file, item.symbol));
        out.push_str(&format!("*{}, {}*", item.kind, item.freshness.as_str()));
        // Unjudged rows carry no verdict; display stays silent about them.
        if let Some(mark) = &item.judge {
            if mark.label != "unjudged" {
                out.push_str(&format!(", judge: {} {:.2}", mark.label, mark.confidence));
            }
        }
        if let Some(domain) = &item.domain {
            out.push_str(&format!(", domain: {domain}"));
        }
        out.push('\n');
        if item.signature.is_empty() && item.doc.is_empty() {
            out.push_str("(no signature or docstring indexed)\n");
        } else {
            if !item.signature.is_empty() {
                out.push_str(&format!("```\n{}\n```\n", item.signature));
            }
            if !item.doc.is_empty() {
                out.push_str(&format!("{}\n", item.doc));
            }
        }
        if !item.callers.is_empty() {
            out.push_str(&format!("callers: {}\n", item.callers.join(", ")));
        }
        if !item.callees.is_empty() {
            out.push_str(&format!("callees: {}\n", item.callees.join(", ")));
        }
        out.push('\n');
    }
    out
}

/// Compose the answer: model prose when configured and cited, else digest.
#[must_use]
pub fn synthesize(
    config: &Settings,
    query: &str,
    evidence_text: &str,
    keys: &[String],
    fallback: &str,
) -> Synthesis {
    let Some(client) = ChatClient::for_settings(config) else {
        return Synthesis {
            body: fallback.to_string(),
            model: None,
            gap: Some(Gap {
                kind: "chat-unconfigured".to_string(),
                detail: "no [models.chat] endpoint; answering from deterministic digest"
                    .to_string(),
            }),
        };
    };
    let messages = vec![
        fluent_llm::ChatMessage {
            role: "system".to_string(),
            content: "You explain code from the shown evidence only. Every claim cites `file :: symbol`. If evidence is thin, say what is missing. Never invent names, APIs, or behavior.".to_string(),
        },
        fluent_llm::ChatMessage {
            role: "user".to_string(),
            content: crate::decision::truncate_excerpt(
                &format!(
                    "Question: {query}\n\nEvidence:\n{evidence_text}\n\nAnswer in Markdown: a short summary, then key points with citations."
                ),
                EXPLAIN_EVIDENCE_BUDGET_CHARS + EXPLAIN_ITEM_CHARS,
            ),
        },
    ];
    match client.send(&messages) {
        Ok((reply, audit)) => {
            let model = ModelAudit {
                model: audit.model,
                host: audit.host,
                fingerprint: audit.model_fingerprint,
                sent_chars: audit.sent_chars,
                redacted: audit.redacted,
            };
            if reply_cites_evidence(&reply, keys) {
                Synthesis { body: reply, model: Some(model), gap: None }
            } else {
                Synthesis {
                    body: fallback.to_string(),
                    model: None,
                    gap: Some(Gap {
                        kind: "synthesis-uncited".to_string(),
                        detail: "model reply cited no evidence; serving deterministic digest".to_string(),
                    }),
                }
            }
        }
        Err(fault) => Synthesis {
            body: fallback.to_string(),
            model: None,
            gap: Some(Gap {
                kind: "chat-degraded".to_string(),
                detail: match fault {
                    ChatFault::Unavailable(_) => "chat unavailable; serving deterministic digest",
                    ChatFault::Rejected(_) => "chat rejected the prompt; serving deterministic digest",
                    ChatFault::Timeout(_) => "chat timed out; serving deterministic digest",
                }
                .to_string(),
            }),
        },
    }
}
