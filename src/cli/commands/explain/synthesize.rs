//! Answer synthesis: local-chat prose over cited evidence, digest fallback.
//!
//! The only serving caller of the chat transport besides the probe.
//! Evidence-only contract: uncited or failed replies degrade to the
//! deterministic digest with a named gap, never to silence.

use crate::config::Settings;
use crate::decision::{ChatClient, ChatFault};
use crate::query::{Gap, debug_emit};

use super::evidence::{EXPLAIN_ITEM_CHARS, EvidenceItem};

/// Redacted + capped prompt text for --debug triage. Stderr only, never
/// persisted; audit records stay metadata-only. Single redaction hook.
fn debug_prompt(text: &str, cap: usize) -> String {
    let hook = fluent_llm::decision::anonymize_hook();
    crate::decision::truncate_excerpt(&hook(text), cap)
}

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
/// Judge label and rung travel so prose focuses on relevant rows for the
/// intent instead of treating every row as equal; numeric confidence is
/// self-doubt display only and never enters the prompt.
fn item_prompt_text(item: &EvidenceItem) -> String {
    let mut out = format!(
        "[{} :: {}] ({}, {})",
        item.file,
        item.symbol,
        item.kind,
        item.freshness.as_str()
    );
    if let Some(mark) = &item.judge {
        out.push_str(&format!("\njudge: {} ({})", mark.label, mark.rung));
    }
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

/// True when the reply looks like a tool invocation rather than prose.
/// Tool-tuned models emit `[bash(...)]`/`[tool(...)]` when asked "who
/// calls"; the citation bar would still pass on the symbol substring,
/// so this deterministic guard declines before any claim is served.
#[must_use]
pub fn is_tool_call_hallucination(reply: &str) -> bool {
    let t = reply.trim_start().to_lowercase();
    t.starts_with("[bash")
        || t.starts_with("[tool")
        || t.starts_with("[function")
        || (t.starts_with("[") && (t.contains("command=") || t.contains("command =")))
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

/// Partial ranking: a shape-pure reply (digits, commas, whitespace
/// only) naming a distinct in-range subset, in order. Models commonly
/// omit rows they judge irrelevant; the unmentioned tail keeps its
/// deterministic order. Prose-shaped replies never qualify — a number
/// mentioned in a sentence is not a ranking.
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

/// Advisory rerank over served rows: the chat model orders positions,
/// never content. A valid permutation reorders; anything else serves
/// the deterministic order with a named gap. Keep-all by construction.
/// The listing carries deterministic signals (judge label, rung,
/// freshness) so the model orchestrates them instead of guessing from
/// names alone; intent scopes the relevance criterion.
#[must_use]
pub fn rerank(
    config: &Settings,
    query: &str,
    intent_label: &str,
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
    let messages = vec![
        fluent_llm::ChatMessage {
            role: "system".to_string(),
            content: "You rank code search results. Reply with ONLY a comma-separated list of the given numbers, most relevant first. No other text.".to_string(),
        },
        fluent_llm::ChatMessage {
            role: "user".to_string(),
            content: crate::decision::truncate_excerpt(
                &format!("Question: {query}\nIntent: {intent_label}\nResults:\n{listing}\nRank all numbers by relevance to the intent."),
                EXPLAIN_EVIDENCE_BUDGET_CHARS,
            ),
        },
    ];
    if config.recall.debug_flow {
        debug_emit(
            true,
            "chat.rerank.prompt",
            query,
            &[
                ("system", debug_prompt(&messages[0].content, 500)),
                ("user", debug_prompt(&messages[1].content, 1000)),
            ],
        );
    }
    match client.send(&messages) {
        Ok((reply, _audit)) => {
            if config.recall.debug_flow {
                debug_emit(
                    true,
                    "chat.rerank.reply",
                    query,
                    &[("reply_head", debug_prompt(&reply, 300))],
                );
            }
            match parse_ranking(&reply, items.len())
                .or_else(|| parse_ranking_partial(&reply, items.len()))
            {
                Some(order) => (Some(order), None),
                None => (
                    None,
                    Some(Gap {
                        kind: "rerank-ignored".to_string(),
                        detail:
                            "model reply was not a valid ranking; serving deterministic order"
                                .to_string(),
                    }),
                ),
            }
        }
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
/// Interpret a thin result set through project docs: ask the chat model
/// for search terms drawn verbatim from the supplied context. Returns the
/// raw reply; grounding (verbatim containment) happens at the call site,
/// which drops anything the retriever never showed the model.
///
/// One dial returns two labeled sections: IDENTIFIERS (single code
/// identifiers, grounded against verbatim code) and PHRASES (short
/// natural-language phrases, grounded against the project card and
/// docs). Sections ground separately and merge downstream; a single
/// dial preserves the one-dial-per-thin-run budget.
#[must_use]
pub fn interpret_terms(config: &Settings, query: &str, context: &str) -> (String, Option<Gap>) {
    if query.trim().is_empty() || context.trim().is_empty() {
        return (String::new(), None);
    }
    let Some(client) = ChatClient::for_settings(config) else {
        return (String::new(), None);
    };
    let messages = vec![
        fluent_llm::ChatMessage {
            role: "system".to_string(),
            content: "You expand a failed code search. Reply with EXACTLY two labeled sections and no other text. Section IDENTIFIERS: a comma-separated list of single code identifiers drawn VERBATIM from the Code context below. Section PHRASES: a comma-separated list of short phrases drawn VERBATIM from the Project context below. Ledger lines orient the choice and must never be emitted as terms. Example:\nIDENTIFIERS: foo_bar, BazQux\nPHRASES: hot reload, index watcher".to_string(),
        },
        fluent_llm::ChatMessage {
            role: "user".to_string(),
            content: crate::decision::truncate_excerpt(
                &format!("Question: {query}\n\nContext:\n{context}\n\nList search terms."),
                EXPLAIN_EVIDENCE_BUDGET_CHARS,
            ),
        },
    ];
    if config.recall.debug_flow {
        debug_emit(
            true,
            "chat.interpret.prompt",
            query,
            &[
                ("system", debug_prompt(&messages[0].content, 500)),
                ("user", debug_prompt(&messages[1].content, 1000)),
            ],
        );
    }
    match client.send(&messages) {
        Ok((reply, _audit)) => (reply, None),
        Err(fault) => (
            String::new(),
            Some(Gap {
                kind: "chat-degraded".to_string(),
                detail: match fault {
                    ChatFault::Unavailable(_) => {
                        "interpretation unavailable; serving first-pass results"
                    }
                    ChatFault::Rejected(_) => "interpretation rejected; serving first-pass results",
                    ChatFault::Timeout(_) => "interpretation timed out; serving first-pass results",
                }
                .to_string(),
            }),
        ),
    }
}

/// Split a comma-separated reply into cleaned single tokens. Path
/// separators survive the split so file identities stay whole for the
/// verbatim grounding below; the shredder still atoms them for recall.
pub(crate) fn split_terms(reply: &str) -> Vec<String> {
    reply
        .split(',')
        .map(|piece| piece.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|term| {
            !term.is_empty()
                && term.len() <= 64
                && term
                    .chars()
                    .all(|c| c.is_alphanumeric() || c == '_' || c == '-' || c == '.' || c == '/')
        })
        .collect()
}

/// Split one two-section reply into its raw section texts. Lines before
/// any label (and replies with no labels at all) count as IDENTIFIERS,
/// so pre-section stubs keep working; unknown labels never become
/// terms. The phrases charset admits `/` so file-identity terms route
/// through this same machinery later instead of a second splitter.
/// Make the splitter reachable from integration tests.
pub fn split_sections(reply: &str) -> (String, String) {
    fn label_rest<'a>(line: &'a str, label: &str) -> Option<&'a str> {
        let trimmed = line.trim_start();
        if trimmed.len() < label.len() || !trimmed[..label.len()].eq_ignore_ascii_case(label) {
            return None;
        }
        let rest = &trimmed[label.len()..];
        if rest.is_empty() {
            return Some("");
        }
        let head = rest.chars().next().unwrap();
        if head == ':' || head.is_whitespace() {
            return Some(rest.trim_start_matches([':', ' ', '\t']));
        }
        None
    }
    let mut ident = String::new();
    let mut phrases = String::new();
    let mut current: Option<usize> = None;
    for line in reply.lines() {
        if let Some(rest) = label_rest(line, "identifiers") {
            current = Some(0);
            if !rest.is_empty() {
                ident.push_str(rest);
                ident.push('\n');
            }
            continue;
        }
        if let Some(rest) = label_rest(line, "phrases") {
            current = Some(1);
            if !rest.is_empty() {
                phrases.push_str(rest);
                phrases.push('\n');
            }
            continue;
        }
        if is_unknown_label(line) {
            continue;
        }
        match current {
            Some(0) => {
                ident.push_str(line);
                ident.push('\n');
            }
            Some(1) => {
                phrases.push_str(line);
                phrases.push('\n');
            }
            _ => {
                ident.push_str(line);
                ident.push('\n');
            }
        }
    }
    (ident, phrases)
}

/// A label-looking line (`Word:`) that names no known section is
/// structural noise, never term content. Lines without that shape keep
/// flowing to the current section (backward-compat preamble included).
fn is_unknown_label(line: &str) -> bool {
    let trimmed = line.trim_start();
    let mut chars = trimmed.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() => {}
        _ => return false,
    }
    let word_len = trimmed
        .char_indices()
        .find(|(_, c)| !(c.is_ascii_alphanumeric() || *c == '_'))
        .map(|(i, _)| i)
        .unwrap_or(trimmed.len());
    trimmed[word_len..].trim_start().starts_with(':')
}

/// One-line row summary: citation, head line, edges when present.
/// Shared by the digest tail, the file listing, and uncited-evidence
/// rendering so the one-line shape exists exactly once.
#[must_use]
pub fn one_line(item: &EvidenceItem) -> String {
    let citation = format!("{} :: {}", item.file, item.symbol);
    let head = item
        .signature
        .lines()
        .next()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .or_else(|| {
            item.doc
                .lines()
                .next()
                .map(str::trim)
                .filter(|line| !line.is_empty())
        })
        .unwrap_or("(no summary indexed)");
    let head = crate::decision::truncate_excerpt(head, 140);
    let mut line = format!("- `{citation}` — {head}");
    // Stale is verified against live bytes (high confidence); fresh and
    // unverified stay silent on one-liners.
    if item.freshness.as_str() == "stale" {
        line.push_str(" [stale excerpt]");
    }
    if !item.callers.is_empty() {
        line.push_str(&format!(" [callers: {}]", item.callers.join(", ")));
    }
    if !item.callees.is_empty() {
        line.push_str(&format!(" [callees: {}]", item.callees.join(", ")));
    }
    line
}

/// Merge exact-content duplicate rows (same file, symbol, kind,
/// signature, and doc under distinct index ids — a re-index artifact)
/// into one representative row: first occurrence wins the position and
/// identity, caller/callee edges union (sorted, deduped), and staleness
/// wins over fresh. The returned count is how many rows merged into the
/// representative, rendered as an explicit annotation — duplicates are
/// de-duplicated, never silently vanished. Distinct overloads sharing
/// a name carry different signatures/docs and survive unmerged.
/// Presentation-side only: the JSON twin keeps every served row.
#[must_use]
pub fn dedup_evidence(items: &[EvidenceItem]) -> Vec<(EvidenceItem, usize)> {
    type Key<'a> = (&'a str, &'a str, &'a str, &'a str, &'a str);
    let mut keys: Vec<Key<'_>> = Vec::new();
    let mut out: Vec<(EvidenceItem, usize)> = Vec::new();
    for item in items {
        let key = (
            item.file.as_str(),
            item.symbol.as_str(),
            item.kind.as_str(),
            item.signature.as_str(),
            item.doc.as_str(),
        );
        match keys.iter().position(|seen| *seen == key) {
            Some(index) => {
                let (merged, count) = &mut out[index];
                *count += 1;
                let mut callers = merged.callers.clone();
                callers.extend(item.callers.iter().cloned());
                callers.sort();
                callers.dedup();
                merged.callers = callers;
                let mut callees = merged.callees.clone();
                callees.extend(item.callees.iter().cloned());
                callees.sort();
                callees.dedup();
                merged.callees = callees;
                if item.freshness.as_str() == "stale" {
                    merged.freshness = crate::query::Freshness::Stale;
                }
            }
            None => {
                keys.push(key);
                out.push((item.clone(), 1));
            }
        }
    }
    out
}

/// One-line row with merge annotation when `count` identical rows
/// collapsed into it; plain [`one_line`] otherwise.
#[must_use]
pub fn one_line_merged(item: &EvidenceItem, count: usize) -> String {
    let line = one_line(item);
    if count > 1 {
        format!("{line} [×{count} identical rows merged]")
    } else {
        line
    }
}

/// Deterministic digest over evidence; always available, never dials.
/// Tiered for token efficiency: the first (best-ranked) row carries the
/// snippet — signature head, doc head, and usage edges — while the rest
/// serve as one-line candidates. Judge/domain/confidence metadata stays
/// in the JSON twin and `--trace` provenance, never in prose rows.
#[must_use]
pub fn deterministic_digest(items: &[EvidenceItem]) -> String {
    let mut out = String::new();
    let deduped = dedup_evidence(items);
    for (index, (item, count)) in deduped.iter().enumerate() {
        if index > 0 {
            out.push_str(&one_line_merged(item, *count));
            out.push('\n');
            continue;
        }
        out.push_str(&format!("### `{} :: {}`\n", item.file, item.symbol));
        // Only non-fresh rows pay for a freshness label; fresh is default.
        // Merged duplicates are annotated, never silently dropped.
        let merged_note = if *count > 1 {
            format!(", ×{count} identical rows merged")
        } else {
            String::new()
        };
        if item.freshness.as_str() == "fresh" {
            out.push_str(&format!("*{kind}{merged_note}*\n", kind = item.kind));
        } else {
            out.push_str(&format!(
                "*{}, {}{merged_note}*\n",
                item.kind,
                item.freshness.as_str()
            ));
        }
        if item.signature.is_empty() && item.doc.is_empty() {
            out.push_str("(no signature or docstring indexed)\n");
        } else {
            if !item.signature.is_empty() {
                let sig: Vec<&str> = item.signature.lines().take(8).collect();
                let sig = crate::decision::truncate_excerpt(&sig.join("\n"), 400);
                out.push_str(&format!("```\n{sig}\n```\n"));
            }
            if !item.doc.is_empty() {
                let doc: Vec<&str> = item.doc.lines().take(4).collect();
                let doc = crate::decision::truncate_excerpt(&doc.join("\n"), 320);
                out.push_str(&format!("{doc}\n"));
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

/// File-scope listing: every member as one line. A listing is an index,
/// not a narrative — no primary row, no prose, no per-member blocks.
#[must_use]
pub fn file_digest(items: &[EvidenceItem]) -> String {
    let mut out = String::new();
    for (item, count) in dedup_evidence(items) {
        out.push_str(&one_line_merged(&item, count));
        out.push('\n');
    }
    out
}

/// Compose the answer: model prose when configured and cited, else digest.
/// Intent/scope/domain scope the prose so claims stay relevant to what was
/// asked; the citation bar still binds every claim to evidence keys.
#[must_use]
pub fn synthesize(
    config: &Settings,
    query: &str,
    intent_label: &str,
    scope: &str,
    domain: &str,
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
            content: "You explain code from the shown evidence only. Reply in Markdown only, concisely (at most ~150 words): lead with the direct answer, then only supporting points. Omit rows that do not answer the question. Every claim cites `file :: symbol`. Prefer judge: relevant rows for the stated intent; say what is missing in one line when evidence is thin. Never invent names, APIs, or behavior. Never emit tool calls, bracket commands, bash, or function-call syntax.".to_string(),
        },
        fluent_llm::ChatMessage {
            role: "user".to_string(),
            content: crate::decision::truncate_excerpt(
                &format!(
                    "Question: {query}\nIntent: {intent_label}\nScope: {scope}\nDomain: {domain}\n\nEvidence:\n{evidence_text}\n\nAnswer in Markdown, at most ~150 words: lead with the direct answer, then key points with citations. One line on missing evidence if thin."
                ),
                EXPLAIN_EVIDENCE_BUDGET_CHARS + EXPLAIN_ITEM_CHARS,
            ),
        },
    ];
    if config.recall.debug_flow {
        debug_emit(
            true,
            "chat.synthesize.prompt",
            query,
            &[
                ("system", debug_prompt(&messages[0].content, 500)),
                ("user", debug_prompt(&messages[1].content, 1500)),
            ],
        );
    }
    match client.send(&messages) {
        Ok((reply, audit)) => {
            let model = ModelAudit {
                model: audit.model,
                host: audit.host,
                fingerprint: audit.model_fingerprint,
                sent_chars: audit.sent_chars,
                redacted: audit.redacted,
            };
            if is_tool_call_hallucination(&reply) {
                Synthesis {
                    body: fallback.to_string(),
                    model: None,
                    gap: Some(Gap {
                        kind: "synthesis-toolcall".to_string(),
                        detail: "model emitted tool-call syntax instead of prose; serving deterministic digest"
                            .to_string(),
                    }),
                }
            } else if reply_cites_evidence(&reply, keys) {
                Synthesis {
                    body: reply,
                    model: Some(model),
                    gap: None,
                }
            } else {
                Synthesis {
                    body: fallback.to_string(),
                    model: None,
                    gap: Some(Gap {
                        kind: "synthesis-uncited".to_string(),
                        detail: "model reply cited no evidence; serving deterministic digest"
                            .to_string(),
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
                    ChatFault::Rejected(_) => {
                        "chat rejected the prompt; serving deterministic digest"
                    }
                    ChatFault::Timeout(_) => "chat timed out; serving deterministic digest",
                }
                .to_string(),
            }),
        },
    }
}
